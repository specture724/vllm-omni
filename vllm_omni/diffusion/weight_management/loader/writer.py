# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Native tensor binding and observed write coverage for final materialization.

Native model loaders keep their mappings and TP slicing. Completeness comes
from writes into bound destinations, never from their returned name sets.
"""

from __future__ import annotations

import fnmatch
import logging
import math
import traceback
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field, replace
from itertools import product
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal, NoReturn

import torch
from torch import nn
from torch.distributed.tensor import DTensor
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten

from vllm_omni.diffusion.model_loader.construct import BufferSource, WeightDeclaration
from vllm_omni.diffusion.weight_management.errors import FinalizeError, LifecycleError, WeightStackError, WriteError
from vllm_omni.diffusion.weight_management.interfaces import (
    HostStorage,
    LoadTransaction,
    StartupContext,
    WritePartition,
)
from vllm_omni.diffusion.weight_management.loader.catalog import _resolve
from vllm_omni.diffusion.weight_management.loader.manifest import FinalEntry, FinalManifest, ManifestEntry
from vllm_omni.diffusion.weight_management.loader.quant import QuantInputWrite, QuantizationPlan, QuantLayer
from vllm_omni.diffusion.weight_management.loader.reader import Preflight
from vllm_omni.diffusion.weight_management.loader.rules.types import Initializer
from vllm_omni.diffusion.weight_management.loader.transient import WriteTransientPeak
from vllm_omni.diffusion.weight_management.observability import log_event

if TYPE_CHECKING:
    from vllm_omni.diffusion.weight_management.loader.finalize import FinalizationPlan
    from vllm_omni.diffusion.weight_management.loader.hsdp import HSDPPlan
    from vllm_omni.diffusion.weight_management.loader.overlay import OverlayPlan

_MAX_INFLIGHT_SHARDED_TENSORS = 2
logger = logging.getLogger(__name__)


def _storage(tensor: torch.Tensor) -> tuple[int, int]:
    """Identify the backing storage and byte offset, including .data aliases."""
    if isinstance(tensor, DTensor):
        tensor = tensor.to_local()
    return tensor.untyped_storage()._cdata, tensor.storage_offset() * tensor.element_size()


def _layout(tensor: torch.Tensor) -> tuple[tuple[int, ...], torch.dtype, tuple[int, ...]]:
    """Return final tensor metadata without touching its values."""
    return tuple(tensor.shape), tensor.dtype, tuple(tensor.stride())


def _parent(model: nn.Module, path: str) -> tuple[nn.Module, str]:
    """Resolve a registered parameter/buffer owner through ordinary object roots."""
    prefix, _, name = path.rpartition(".")
    owner = _resolve(model, prefix) if prefix else model
    if not isinstance(owner, nn.Module):
        raise WriteError("tensor owner is not a module", where=path)
    return owner, name


def _parameter_like(parameter: nn.Parameter, target: torch.Tensor) -> nn.Parameter:
    """Share target storage while preserving subclass, loader metadata, and grad flags."""
    if type(parameter) is nn.Parameter:
        replacement = nn.Parameter(target, requires_grad=parameter.requires_grad)
    else:
        replacement = parameter.__class__.__new__(parameter.__class__, target, requires_grad=parameter.requires_grad)
        replacement.requires_grad_(parameter.requires_grad)
    replacement.__dict__.update(parameter.__dict__)
    return replacement


@dataclass
class _Binding:
    """One canonical destination, its immutable layout, and observed write regions."""

    entry: ManifestEntry
    tensor: torch.Tensor
    host: bool
    storage: tuple[int, int]
    provenance: Literal["self", "shared", "out_of_range"]
    regions: list[tuple[int, int]] = field(default_factory=list)
    written: int = 0
    unallocated: bool = False
    partition: WritePartition | None = None
    sources: list[QuantInputWrite] | None = None

    @property
    def elements(self) -> int:
        """Return semantic elements, excluding gaps in strided storage."""
        return math.prod(self.entry.shape)

    @property
    def required_elements(self) -> int:
        """Count physical owned writes or ordinary complete logical coverage."""
        if self.partition is None:
            return self.elements
        return (self.partition.stop - self.partition.start) // self.tensor.element_size()


class _WriteCoverage(TorchDispatchMode):
    """Observe supported native writes and reject duplicates or sealed mutations."""

    def __init__(
        self,
        bindings: Mapping[str, _Binding],
        storage: HostStorage,
        *,
        sealed: bool = False,
        sharded_names: frozenset[str] = frozenset(),
    ) -> None:
        """Index destinations and retain violations until verification.

        Planned real host shards admit at most two incomplete or in-flight
        destinations, including fully owned tensors. Reject a third before its
        write executes, even when that write would complete the whole tensor.
        Meta targets and transient quantization preweights do not count.
        """
        super().__init__()
        self.bindings = bindings
        self.storage = storage
        self.sealed = sealed
        self._sharded_names = sharded_names
        self._incomplete_shards: set[str] = set()
        self.violations: list[WeightStackError] = []
        self.by_storage: dict[int, list[_Binding]] = {}
        self.refresh()

    def refresh(self) -> None:
        """Reindex after a layer allocates or releases its bounded preweights."""
        self.by_storage.clear()
        for binding in self.bindings.values():
            self.by_storage.setdefault(binding.storage[0], []).append(binding)

    def _fail(self, message: str, name: str) -> NoReturn:
        """Retain errors even if native model code catches the raised exception."""
        error = FinalizeError(message, where=name) if self.sealed else WriteError(message, where=name)
        self.violations.append(error)
        raise error

    def _region(self, tensor: torch.Tensor) -> tuple[_Binding, int, int] | None:
        """Map a full or contiguous packed slice to exactly one destination region."""
        identity, offset = _storage(tensor)
        candidates = [(binding, binding.storage) for binding in self.by_storage.get(identity, ())]
        if self.sealed:
            candidates.extend(
                (binding, current)
                for binding in self.bindings.values()
                if (current := _storage(binding.tensor))[0] == identity and current != binding.storage
            )
        for binding, (_, begin) in candidates:
            if tensor.numel() == 0:
                if offset == begin and _layout(tensor) == _layout(binding.tensor):
                    return binding, 0, 0
                continue
            extent = 1 + sum((size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride()))
            end = offset + extent * tensor.element_size()
            if offset < begin or end > begin + binding.entry.nbytes:
                continue
            if tensor.dtype != binding.entry.dtype:
                self._fail("write changes the destination element dtype", binding.entry.name)
            if binding.partition is not None:
                first = (offset - begin) // tensor.element_size()
                last = first + tensor.numel()
                lower = binding.partition.start // tensor.element_size()
                upper = binding.partition.stop // tensor.element_size()
                if not tensor.is_contiguous() or first < lower or last > upper:
                    self._fail("write escapes owned physical shard interval", binding.entry.name)
                return binding, first, last
            if offset == begin and _layout(tensor) == _layout(binding.tensor):
                return binding, 0, binding.elements
            if not tensor.is_contiguous() or not binding.tensor.is_contiguous():
                self._fail(
                    "native writer does not support partial noncontiguous destination writes", binding.entry.name
                )
            first = (offset - begin) // tensor.element_size()
            return binding, first, first + tensor.numel()
        if candidates:
            self._fail("write escapes the declared tensor storage extent", candidates[0][0].entry.name)
        return None

    def __torch_dispatch__(self, func: Any, types: Any, args: tuple = (), kwargs: dict | None = None) -> Any:
        """Validate write regions before the op and credit only successful byte writes."""
        kwargs = kwargs or {}
        writes: list[torch.Tensor] = []
        for index, argument in enumerate(func._schema.arguments):
            if argument.alias_info is not None and argument.alias_info.is_write:
                value = args[index] if index < len(args) else kwargs.get(argument.name)
                writes.extend(item for item in tree_flatten(value)[0] if isinstance(item, torch.Tensor))
        regions = []
        for tensor in writes:
            region = self._region(tensor)
            if region is None:
                continue
            binding, begin, end = region
            if binding.unallocated:
                self._fail("quantized preweight write bypassed its parameter loader", binding.entry.name)
            if self.sealed:
                self._fail("final tensor bytes are immutable after sealing", binding.entry.name)
            for first, last in self._regions(func, tensor, args, kwargs, binding, begin, end):
                if any(first < old_end and old_begin < last for old_begin, old_end in binding.regions):
                    self._fail("duplicate or overlapping tensor write", binding.entry.name)
                regions.append((binding, first, last))
        inflight = self._incomplete_shards | {
            binding.entry.name
            for binding, _, _ in regions
            if binding.entry.name in self._sharded_names and binding.host and not binding.tensor.is_meta
        }
        if len(inflight) > _MAX_INFLIGHT_SHARDED_TENSORS:
            self._fail(
                f"native writer supports at most {_MAX_INFLIGHT_SHARDED_TENSORS} in-flight sharded tensors",
                ", ".join(sorted(inflight)),
            )
        for binding, begin, end in regions:
            if binding.sources is not None:
                source = args[1] if len(args) > 1 else kwargs.get("src")
                if (
                    str(func) != "aten.copy_.default"
                    or not isinstance(source, torch.Tensor)
                    or source.numel() != end - begin
                ):
                    self._fail("partial quantization requires contiguous source copies", binding.entry.name)
        try:
            result = func(*args, **kwargs)
        except BaseException as exc:
            if regions:
                error = WriteError(f"destination write failed: {exc}", where=regions[0][0].entry.name)
                error.__cause__ = exc
                self.violations.append(error)
            raise
        for binding, begin, end in regions:
            if binding.sources is not None:
                source = args[1] if len(args) > 1 else kwargs["src"]
                binding.sources.append(QuantInputWrite(begin, source))
            binding.regions.append((begin, end))
            binding.written += end - begin
            name = binding.entry.name
            if name in inflight:
                if binding.written < binding.required_elements:
                    self._incomplete_shards.add(name)
                else:
                    self._incomplete_shards.discard(name)
            if binding.written == binding.required_elements and binding.required_elements and binding.host:
                self.storage.note_written(binding.entry.name)
        return result

    def _regions(
        self,
        func: Any,
        tensor: torch.Tensor,
        args: tuple,
        kwargs: dict,
        binding: _Binding,
        begin: int,
        end: int,
    ) -> list[tuple[int, int]]:
        """Resolve indexed writes to exact contiguous semantic intervals before mutation."""
        op = str(func)
        if op in ("aten.copy_.default", "aten.fill_.Scalar", "aten.fill_.Tensor", "aten.zero_.default"):
            return [(begin, end)]
        if not tensor.is_contiguous():
            self._fail("indexed native writes require contiguous destinations", binding.entry.name)

        def argument(index: int, name: str, default: object = None) -> Any:
            """Read either the positional or keyword spelling of a Torch argument."""
            return args[index] if len(args) > index else kwargs.get(name, default)

        def integer_indices(value: torch.Tensor, size: int) -> list[int]:
            """Validate concrete integral indices without touching checkpoint payloads."""
            if value.is_meta or value.dtype not in (torch.int32, torch.int64):
                self._fail("indexed write requires concrete integer indices", binding.entry.name)
            values = value.reshape(-1).tolist()
            if any(index < -size or index >= size for index in values):
                self._fail("indexed write escapes destination bounds", binding.entry.name)
            return [index % size for index in values]

        intervals: list[tuple[int, int]] = []
        if op == "aten.index_copy_.default":
            dim = argument(1, "dim") % tensor.ndim
            indices = integer_indices(argument(2, "index"), tensor.shape[dim])
            width = math.prod(tensor.shape[dim + 1 :])
            for outer in range(math.prod(tensor.shape[:dim])):
                intervals.extend(
                    (
                        begin + (outer * tensor.shape[dim] + index) * width,
                        begin + (outer * tensor.shape[dim] + index + 1) * width,
                    )
                    for index in indices
                )
        elif op in ("aten.masked_fill_.Scalar", "aten.masked_fill_.Tensor"):
            mask = argument(1, "mask")
            if mask.is_meta or mask.dtype != torch.bool:
                self._fail("masked write requires a concrete boolean mask", binding.entry.name)
            positions = mask.expand(tensor.shape).reshape(-1).nonzero().reshape(-1).tolist()
            intervals = [(begin + position, begin + position + 1) for position in positions]
        elif op in ("aten.scatter_.src", "aten.scatter_.value"):
            dim = argument(1, "dim") % tensor.ndim
            index = argument(2, "index")
            selected = integer_indices(index, tensor.shape[dim])
            for coordinate, value in zip(product(*(range(size) for size in index.shape)), selected):
                coordinate = tuple(value if axis == dim else item for axis, item in enumerate(coordinate))
                if len(coordinate) != tensor.ndim or any(item >= size for item, size in zip(coordinate, tensor.shape)):
                    self._fail("scatter write escapes destination bounds", binding.entry.name)
                position = sum(item * stride for item, stride in zip(coordinate, tensor.stride()))
                intervals.append((begin + position, begin + position + 1))
        elif op == "aten.index_put_.default":
            if argument(3, "accumulate", False):
                self._fail("accumulating writes cannot initialize a destination", binding.entry.name)
            index_tensors: list[torch.Tensor | None] = list(argument(1, "indices"))
            if len(index_tensors) == 1 and index_tensors[0] is not None and index_tensors[0].dtype == torch.bool:
                mask = index_tensors[0]
                if mask.is_meta or tuple(mask.shape) != tuple(tensor.shape):
                    self._fail("boolean indexed writes require a concrete full-shape mask", binding.entry.name)
                positions = mask.reshape(-1).nonzero().reshape(-1).tolist()
                intervals = [(begin + position, begin + position + 1) for position in positions]
            else:
                index_tensors.extend([None] * (tensor.ndim - len(index_tensors)))
                axes = [axis for axis, index in enumerate(index_tensors) if index is not None]
                expanded = torch.broadcast_tensors(*(index for index in index_tensors if index is not None))
                selected_axes = [integer_indices(index, tensor.shape[axis]) for axis, index in zip(axes, expanded)]
                for values in zip(*selected_axes):
                    choices: list[Iterable[int]] = [range(size) for size in tensor.shape]
                    for axis, value in zip(axes, values):
                        choices[axis] = (value,)
                    for coordinate in product(*choices):
                        position = sum(item * stride for item, stride in zip(coordinate, tensor.stride()))
                        intervals.append((begin + position, begin + position + 1))
        else:
            self._fail(f"unsupported native destination write: {func}", binding.entry.name)
        merged: list[tuple[int, int]] = []
        for first, last in sorted(intervals):
            if first == last:
                continue
            if merged and first < merged[-1][1]:
                self._fail("duplicate or overlapping indexed tensor write", binding.entry.name)
            if merged and first == merged[-1][1]:
                merged[-1] = merged[-1][0], last
            else:
                merged.append((first, last))
        return merged

    def verify(self, *, complete: bool = True) -> None:
        """Reject retained errors and every partially written canonical destination."""
        if self.violations:
            raise self.violations[0]
        if complete:
            missing = [
                binding.entry.name for binding in self.bindings.values() if binding.written != binding.required_elements
            ]
            if missing:
                raise WriteError("incomplete native tensor writes: " + ", ".join(missing), where=", ".join(missing))


class NativeWriter:
    """Own reversible bindings until finalization hands final bytes to storage."""

    def __init__(
        self,
        ctx: StartupContext,
        preflight: Preflight,
        model: nn.Module,
        declarations: Mapping[int, WeightDeclaration],
        quantization: QuantizationPlan | None = None,
        *,
        quant_layer_bytes: int,
        overlay: OverlayPlan | None = None,
        finalization: FinalizationPlan | None = None,
        hsdp: HSDPPlan | None = None,
    ) -> None:
        """Retain the actual native model and ordered construction declarations."""
        self.ctx = ctx
        self.overlay = overlay
        self.finalization = finalization
        self.hsdp = hsdp
        self._preserved_buffers: set[str] = set()
        self.preflight = preflight
        self.model: nn.Module | None = model
        self.declarations = declarations
        self.bindings: dict[str, _Binding] = {}
        self._parameters: list[tuple[nn.Parameter, nn.Parameter]] = []
        self._parameter_slots: list[tuple[nn.Module, str, nn.Parameter]] = []
        self._buffers: list[tuple[nn.Module, str, torch.Tensor]] = []
        self._storage: HostStorage | None = None
        self._written = False
        self._finalized = False
        self.quantization = quantization
        self._quant_layer_bytes = quant_layer_bytes
        self._transients: WriteTransientPeak | None = None
        self._quant_slots: list[tuple[nn.Module, str, nn.Parameter | None]] = []
        self._preweights: dict[str, dict[str, _Binding]] = {}
        self._partitions: dict[str, WritePartition] = {}
        self._tracker: _WriteCoverage | None = None

    def _bind(self, transaction: LoadTransaction, storage: HostStorage) -> None:
        """Bind every final destination once, preserving parameter identities and ties."""
        assert self.model is not None
        with self.ctx.memory_pools.weights():
            for entry in self.preflight.expected_manifest.entries:
                if entry.kind == "quant_output":
                    self._bind_quant_output(entry, transaction)
                    continue
                target = transaction.target(entry.name)
                host = target is not None
                managed = self.hsdp is not None and entry.component in self.hsdp.components
                if managed and host:
                    raise WriteError("HSDP tensors cannot use host-manager storage", where=entry.name)
                original = _resolve(self.model, entry.name)
                if not isinstance(original, torch.Tensor):
                    raise WriteError("canonical destination is not a tensor", where=entry.name)
                preserve_buffer = managed and not isinstance(original, nn.Parameter) and not original.is_meta
                if managed and self.hsdp is not None and self.hsdp.presharded:
                    slots = set()
                    for name in (entry.name, *entry.aliases):
                        owner, key = _parent(self.model, name)
                        if _resolve(self.model, name) is not original:
                            raise WriteError("declared HSDP alias no longer shares object identity", where=name)
                        if (id(owner), key) not in slots:
                            slots.add((id(owner), key))
                            if isinstance(original, nn.Parameter):
                                self._parameter_slots.append((owner, key, original))
                            else:
                                self._buffers.append((owner, key, original))
                    if isinstance(original, nn.Parameter):
                        self._parameters.append(
                            (original, _parameter_like(original, torch.empty_like(original, device="meta")))
                        )
                    continue
                if target is None:
                    target = (
                        original
                        if preserve_buffer
                        else torch.empty_strided(
                            entry.shape, entry.stride, dtype=entry.dtype, device="cpu" if managed else self.ctx.device
                        )
                    )
                if _layout(target) != (entry.shape, entry.dtype, entry.stride):
                    raise WriteError("transaction target has an invalid final layout", where=entry.name)
                if host and target.device.type not in ("cpu", "meta"):
                    raise WriteError("host transaction target must be on CPU or meta", where=entry.name)
                for alias in entry.aliases:
                    if _resolve(self.model, alias) is not original:
                        raise WriteError("declared tensor alias no longer shares object identity", where=alias)
                if isinstance(original, nn.Parameter):
                    slots = set()
                    for name in (entry.name, *entry.aliases):
                        owner, key = _parent(self.model, name)
                        if (id(owner), key) not in slots:
                            slots.add((id(owner), key))
                            self._parameter_slots.append((owner, key, original))
                    replacement = _parameter_like(original, target)
                    torch.utils.swap_tensors(original, replacement)
                    self._parameters.append((original, replacement))
                    bound = original
                else:
                    bound = target if preserve_buffer else target.detach()
                    if preserve_buffer:
                        self._preserved_buffers.add(entry.name)
                    seen = set()
                    for name in (entry.name, *entry.aliases):
                        owner, key = _parent(self.model, name)
                        if (id(owner), key) not in seen:
                            seen.add((id(owner), key))
                            self._buffers.append((owner, key, owner._buffers[key]))
                            owner._buffers[key] = bound
                provenance: Literal["self", "shared", "out_of_range"] = "self"
                if host and target.is_meta:
                    provenance = "out_of_range" if entry.name in self.preflight.sharded_names else "shared"
                self.bindings[entry.name] = _Binding(entry, bound, host, _storage(bound), provenance)
                if host and math.prod(entry.shape) == 0:
                    storage.note_written(entry.name)
        self._verify_storage_ranges()

    def _bind_hsdp_shards(self) -> None:
        """Track physical DCP destinations while retaining actual logical module objects."""
        assert self.model is not None and self.hsdp is not None
        for entry in self.preflight.expected_manifest.entries:
            if entry.component not in self.hsdp.components:
                continue
            tensor = _resolve(self.model, entry.name)
            if not isinstance(tensor, torch.Tensor):
                raise WriteError("HSDP destination is not a tensor", where=entry.name)
            local = tensor.to_local() if isinstance(tensor, DTensor) else tensor
            span = (
                0
                if 0 in local.shape
                else 1 + sum((size - 1) * stride for size, stride in zip(local.shape, local.stride()))
            )
            physical = replace(
                entry,
                shape=tuple(local.shape),
                dtype=local.dtype,
                stride=tuple(local.stride()),
                nbytes=span * local.element_size(),
            )
            binding = _Binding(physical, tensor, False, _storage(tensor), "self")
            if entry.name in self.hsdp.initialized_buffers and entry.name not in self.hsdp.checkpoint_names:
                binding.written = binding.elements
                binding.regions = [(0, binding.elements)]
            self.bindings[entry.name] = binding
        self._verify_storage_ranges()

    def _bind_quant_output(self, entry: ManifestEntry, transaction: LoadTransaction) -> None:
        """Allocate only final output storage; keep original module preweights meta."""
        assert self.model is not None
        target = transaction.target(entry.name)
        host = target is not None
        managed = self.hsdp is not None and entry.component in self.hsdp.components
        if managed and host:
            raise WriteError("HSDP tensors cannot use host-manager storage", where=entry.name)
        if target is None:
            target = torch.empty_strided(
                entry.shape, entry.stride, dtype=entry.dtype, device="cpu" if managed else self.ctx.device
            )
        if _layout(target) != (entry.shape, entry.dtype, entry.stride):
            raise WriteError("transaction target has an invalid final layout", where=entry.name)
        if host and target.device.type not in ("cpu", "meta"):
            raise WriteError("host transaction target must be on CPU or meta", where=entry.name)
        provenance: Literal["self", "shared", "out_of_range"] = "self"
        if host and target.is_meta:
            provenance = "out_of_range" if entry.name in self.preflight.sharded_names else "shared"
        self.bindings[entry.name] = _Binding(entry, target, host, _storage(target), provenance)
        partition = transaction.write_partition(entry.name)
        if partition is not None:
            if not host or entry.name not in self.preflight.sharded_names:
                raise WriteError("partial quantization requires planned host shards", where=entry.name)
            if not 0 <= partition.start <= partition.stop <= entry.nbytes or any(
                value % entry.dtype.itemsize for value in (partition.start, partition.stop)
            ):
                raise WriteError("invalid physical shard interval", where=entry.name)
            self._partitions[entry.name] = partition

    def _partial_quant(self, layer: QuantLayer) -> bool:
        """Use one partial protocol for every member of a supported thin shard group."""
        return layer.spec.partial is not None and all(
            layer.name(output.name) in self._partitions for output in layer.spec.outputs
        )

    def _quant_producer(self, layer: QuantLayer) -> bool:
        """Require real preweights for any real output, allowing mixed planned host shards."""
        outputs = [self.bindings[layer.name(output.name)] for output in layer.spec.outputs]
        producer = any(not binding.tensor.is_meta for binding in outputs)
        if producer and any(binding.tensor.is_meta for binding in outputs):
            if not all(binding.host and binding.entry.name in self.preflight.sharded_names for binding in outputs):
                raise WriteError("quantization outputs require one producer or complete host shards", where=layer.path)
        return producer

    def _wrap_quant_loaders(self, tracker: _WriteCoverage, coverage: dict[str, _Binding]) -> None:
        """Intercept original loaders without altering their TP or packed-slice arguments."""
        if self.quantization is None:
            return
        for layer in self.quantization.layers:
            self._quant_producer(layer)
            if self._partial_quant(layer):
                for output in layer.spec.outputs:
                    name = layer.name(output.name)
                    self.bindings[name].partition = self._partitions[name]
            for name, parameter in layer.parameters.items():
                self._quant_slots.append((layer.module, name, parameter))
                backup = _parameter_like(parameter, torch.empty_like(parameter, device="meta"))
                self._parameters.append((parameter, backup))
                parameter.weight_loader = self._quant_loader(layer, name, tracker, coverage)
                entry = ManifestEntry(
                    layer.name(name),
                    "",
                    "parameter",
                    tuple(parameter.shape),
                    parameter.dtype,
                    tuple(parameter.stride()),
                    parameter.nbytes,
                    (),
                    False,
                )
                coverage[f"preweight:{layer.name(name)}"] = _Binding(
                    entry,
                    parameter,
                    False,
                    _storage(parameter),
                    "self",
                    unallocated=True,
                )
            for output in layer.spec.outputs:
                if output.name not in layer.parameters:
                    self._quant_slots.append((layer.module, output.name, layer.module._parameters.get(output.name)))
        tracker.refresh()

    def _quant_loader(
        self, layer: QuantLayer, name: str, tracker: _WriteCoverage, coverage: dict[str, _Binding]
    ) -> Callable[..., object]:
        """Build one original-loader hook with synchronous layer completion."""
        original = layer.loaders[name]

        def load(*args: object, **kwargs: object) -> object:
            """Capture partial inputs and process complete producers after their final write."""
            assert self.quantization is not None
            if layer.complete:
                raise WriteError("quantized layer received duplicate preweights", where=layer.path)
            assert self._transients is not None
            component = self.bindings[layer.name(layer.spec.outputs[0].name)].entry.component
            with self._transients.scope(component, (args, kwargs)):
                if not layer.started:
                    if any(
                        other.started and not other.complete and not self._partial_quant(other)
                        for other in self.quantization.layers
                    ):
                        raise WriteError("checkpoint interleaves incomplete quantized layers", where=layer.path)
                    self._start_quant_layer(layer, tracker, coverage)
                result = original(*args, **kwargs)
                if not self._partial_quant(layer) and all(
                    binding.written == binding.elements for binding in self._preweights[layer.path].values()
                ):
                    self._finish_quant_layer(layer, tracker, coverage)
            return result

        return load

    def _validate_quant_producers(self) -> None:
        """Reject mixed real/dummy statistics using the method's actual TP group."""
        if self.quantization is None:
            return
        layers = [layer for layer in self.quantization.layers if layer.spec.tp_collective]
        if not layers:
            return
        from vllm.distributed import get_tp_group

        from vllm_omni.diffusion.distributed.parallel_state import get_world_group

        group = get_tp_group()
        world = get_world_group()
        ranks = tuple(world.ranks.index(rank) for rank in group.ranks)
        if self.ctx.rank not in ranks or ranks[group.rank_in_group] != self.ctx.rank:
            raise WriteError("quantization TP group does not match replica rank coordinates")
        vector = tuple((layer.path, self._partial_quant(layer) or self._quant_producer(layer)) for layer in layers)
        gathered: list[object] = [None] * group.world_size
        torch.distributed.all_gather_object(gathered, (ranks, vector), group=group.cpu_group)
        if any(value != (ranks, vector) for value in gathered):
            raise WriteError("quantization producer ownership or processing order differs within the actual TP group")

    def _start_quant_layer(self, layer: QuantLayer, tracker: _WriteCoverage, coverage: dict[str, _Binding]) -> None:
        """Materialize one layer outside permanent pools, retaining meta on nonproducers."""
        partial = self._partial_quant(layer)
        meta = partial or not self._quant_producer(layer)
        component = self.bindings[layer.name(layer.spec.outputs[0].name)].entry.component
        log_event(
            logger, "quantization_work", component=component, layer=layer.path, mode="owned" if partial else "complete"
        )
        inputs = {}
        for name, parameter in layer.parameters.items():
            target = torch.empty_like(parameter, device="meta" if meta else self.ctx.device)
            replacement = _parameter_like(parameter, target)
            torch.utils.swap_tensors(parameter, replacement)
            entry = ManifestEntry(
                layer.name(name),
                "",
                "parameter",
                tuple(parameter.shape),
                parameter.dtype,
                tuple(parameter.stride()),
                parameter.nbytes,
                (),
                False,
            )
            binding = _Binding(entry, parameter, False, _storage(parameter), "self", sources=[] if partial else None)
            inputs[name] = binding
            coverage[f"preweight:{layer.name(name)}"] = binding
        self._preweights[layer.path] = inputs
        layer.started = True
        tracker.refresh()

    def _finish_quant_layer(self, layer: QuantLayer, tracker: _WriteCoverage, coverage: dict[str, _Binding]) -> None:
        """Run the real method, copy validated final bytes, and discard layer temporaries."""
        meta = not self._quant_producer(layer)
        for name in layer.spec.inputs:
            coverage.pop(f"preweight:{layer.name(name)}")
        tracker.refresh()
        for name, parameter in layer.parameters.items():
            parameter.weight_loader = layer.loaders[name]
        partial = self._partial_quant(layer)
        outputs = None
        if partial:
            assert layer.spec.partial is not None
            outputs = layer.spec.partial(
                layer,
                {name: binding.sources or () for name, binding in self._preweights[layer.path].items()},
                {output.name: self._partitions[layer.name(output.name)] for output in layer.spec.outputs},
                self.ctx.device,
            )
        elif meta:
            for parameter in layer.parameters.values():
                replacement = _parameter_like(parameter, torch.zeros_like(parameter, device=self.ctx.device))
                torch.utils.swap_tensors(parameter, replacement)
        if not partial:
            layer.method.process_weights_after_loading(layer.module)
        for output in layer.spec.outputs:
            binding = self.bindings[layer.name(output.name)]
            result = outputs[output.name] if outputs is not None else getattr(layer.module, output.name, None)
            if partial:
                if (
                    not isinstance(result, torch.Tensor)
                    or result.shape != (binding.required_elements,)
                    or result.dtype != output.dtype
                ):
                    raise WriteError(
                        "partial quantization output does not match owned interval", where=binding.entry.name
                    )
                partition = binding.partition
                assert partition is not None
                if binding.required_elements:
                    target = binding.tensor.as_strided((binding.entry.nbytes // output.dtype.itemsize,), (1,))
                    target.narrow(0, partition.start // output.dtype.itemsize, binding.required_elements).copy_(result)
            else:
                if not isinstance(result, torch.Tensor) or _layout(result) != (
                    output.shape,
                    output.dtype,
                    output.stride,
                ):
                    raise WriteError("quantization output does not match declared layout", where=binding.entry.name)
                binding.tensor.copy_(result)
            if binding.host and binding.required_elements == 0:
                assert self._storage is not None
                self._storage.note_written(binding.entry.name)
            original = layer.parameters.get(output.name)
            if original is not None:
                parameter = original
            elif partial:
                parameter = nn.Parameter(binding.tensor, requires_grad=False)
            elif isinstance(result, nn.Parameter):
                parameter = result
            else:
                raise WriteError("quantization output must be a registered parameter", where=binding.entry.name)
            replacement = _parameter_like(parameter, binding.tensor)
            torch.utils.swap_tensors(parameter, replacement)
            for path in (binding.entry.name, *binding.entry.aliases):
                owner, key = _parent(self.model, path)
                owner._parameters[key] = parameter
            binding.tensor = parameter
        layer.complete = True
        self._preweights.pop(layer.path)
        tracker.refresh()

    def _verify_storage_ranges(self) -> None:
        """Reject overlapping canonical targets both before writing and after seal."""
        extents: dict[int, list[tuple[int, int, str]]] = {}
        for binding in self.bindings.values():
            identity, offset = binding.storage
            tensor = binding.tensor.to_local() if isinstance(binding.tensor, DTensor) else binding.tensor
            nbytes = (
                0
                if 0 in tensor.shape
                else (1 + sum((size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride())))
                * tensor.element_size()
            )
            if nbytes:
                extents.setdefault(identity, []).append((offset, offset + nbytes, binding.entry.name))
        for ranges in extents.values():
            previous_end = 0
            for begin, end, name in sorted(ranges):
                if begin < previous_end:
                    error = FinalizeError if self._written else WriteError
                    raise error("transaction targets overlap across canonical tensors", where=name)
                previous_end = end

    def _verify_bindings(self, *, resnapshot: bool = False) -> None:
        """Reject post-load replacement, movement, dtype/layout changes, or broken ties."""
        assert self.model is not None
        for binding in self.bindings.values():
            entry = binding.entry
            for name in (entry.name, *entry.aliases):
                tensor = _resolve(self.model, name)
                if (
                    tensor is not binding.tensor
                    or _layout(tensor) != (entry.shape, entry.dtype, entry.stride)
                    or (not (resnapshot and binding.host) and _storage(tensor) != binding.storage)
                ):
                    error = FinalizeError if self._written else WriteError
                    raise error("native writer changed a bound tensor or alias", where=name)
            if resnapshot and binding.host:
                expected_device = "meta" if binding.provenance == "out_of_range" else "cpu"
                if binding.tensor.device.type != expected_device:
                    raise FinalizeError("sealed host tensor has an invalid device", where=entry.name)
                binding.storage = _storage(binding.tensor)
        if resnapshot:
            self._verify_storage_ranges()

    def write(self, storage: HostStorage, transaction: LoadTransaction) -> None:
        """Stream native declarations and pipeline writers under actual write coverage.

        Clear unwound cause/context and retained-violation traceback locals before
        rollback so destination views cannot prevent restoring parameter bindings.
        Keep active frames and exception diagnostics intact, including cycles.
        """
        if self._storage is not None or self.model is None:
            raise LifecycleError("native writer can write only once")
        self._storage = storage
        try:
            if self.hsdp is not None and self.hsdp.presharded:
                self.hsdp.check_sources()
            self._bind(transaction, storage)
            if self.quantization is not None and self.quantization.layers:
                self._transients = WriteTransientPeak(
                    self.ctx.device, (value.tensor for value in self.bindings.values())
                )
            if self.hsdp is not None and self.hsdp.presharded:
                self.hsdp.materialize_presharded(self.model, self.preflight.reader_state)
                self._bind_hsdp_shards()
            coverage = dict(self.bindings)
            tracker = self._tracker = _WriteCoverage(coverage, storage, sharded_names=self.preflight.sharded_names)
            self._wrap_quant_loaders(tracker, coverage)
            self._validate_quant_producers()
            with torch.no_grad(), tracker:
                if self.hsdp is not None and self.hsdp.presharded:
                    self.hsdp.read_presharded(self.model, self.preflight.reader_state)
                for declaration in self.declarations.values():
                    streams = [
                        stream
                        for stream in self.preflight.reader_state.streams
                        if not stream.pipeline and (declaration.module is _resolve(self.model, stream.binding))
                    ]
                    if not streams:
                        continue
                    binding = streams[0].binding
                    if (
                        self.hsdp is not None
                        and self.hsdp.presharded
                        and all(
                            self.hsdp.owns_checkpoint(f"{binding}.{header.name}" if binding else header.name)
                            for stream in streams
                            for file in stream.files
                            for header in file.tensors
                        )
                    ):
                        continue
                    for stream in streams:
                        if isinstance(stream.source, BufferSource):
                            target = declaration.module.get_buffer(stream.source.buffer)
                            for file in stream.files:
                                for header in file.tensors:
                                    planned = self.preflight.reader_state.rule_metadata.get(binding, {}).get(
                                        header.name
                                    )
                                    dtype = planned.dtype if planned is not None else header.dtype
                                    if dtype != target.dtype:
                                        path = f"{binding}.{header.name}" if binding else header.name
                                        raise WriteError(
                                            f"buffer source dtype mismatch: {dtype} != {target.dtype}",
                                            where=path,
                                        )
                    tensors = self._rule_stream(binding, declaration)
                    if declaration.writer is not None:
                        result = declaration.writer(declaration.module, tensors)
                    elif callable(getattr(declaration.module, "load_weights", None)):
                        result = declaration.module.load_weights(tensors)
                    else:
                        from vllm.model_executor.model_loader.weight_utils import default_weight_loader

                        targets = dict(declaration.module.named_parameters(remove_duplicate=False))
                        targets.update(dict(declaration.module.named_buffers(remove_duplicate=False)))
                        for name, tensor in tensors:
                            target = targets.get(name)
                            if target is None:
                                raise WriteError("unexpected native checkpoint key", where=f"{binding}.{name}")
                            getattr(target, "weight_loader", default_weight_loader)(target, tensor)
                        result = None
                    if result is not None:
                        for _name in result:
                            pass
                if any(
                    stream.pipeline
                    and any(
                        self.hsdp is None or not self.hsdp.owns_checkpoint(header.name)
                        for file in stream.files
                        for header in file.tensors
                    )
                    for stream in self.preflight.reader_state.streams
                ):
                    load = getattr(self.model, "load_weights", None)
                    if not callable(load):
                        raise WriteError("native pipeline sources require pipeline.load_weights")
                    result = load(
                        (name, tensor)
                        for name, tensor in self.preflight.reader_state.iter_tensors(pipeline=True)
                        if self.hsdp is None or not self.hsdp.owns_checkpoint(name)
                    )
                    if result is not None:
                        for _name in result:
                            pass
                if self.overlay is not None:
                    self.overlay.write_fixed(self.preflight.reader_state)
                if self.quantization is not None:
                    for layer in self.quantization.layers:
                        if self._partial_quant(layer):
                            if not layer.started or any(
                                binding.written != binding.elements for binding in self._preweights[layer.path].values()
                            ):
                                raise WriteError("incomplete quantized preweights", where=layer.path)
                            assert self._transients is not None
                            component = self.bindings[layer.name(layer.spec.outputs[0].name)].entry.component
                            with self._transients.scope(component, ()):
                                self._finish_quant_layer(layer, tracker, coverage)
            if self.quantization is not None:
                missing = [layer.path for layer in self.quantization.layers if not layer.complete]
                if missing:
                    raise WriteError("incomplete quantized layers: " + ", ".join(missing))
            for name in self._preserved_buffers:
                preserved = self.bindings[name]
                if preserved.written == 0:
                    preserved.written = preserved.elements
            tracker.verify(complete=False)
            if self.hsdp is not None and self.hsdp.presharded:
                missing_dcp = [
                    name
                    for name in self.hsdp.checkpoint_names
                    if self.bindings[name].written != self.bindings[name].elements
                ]
                if missing_dcp:
                    raise WriteError("incomplete DCP tensor writes: " + ", ".join(sorted(missing_dcp)))
                self._refresh_hsdp()
                for state in self.bindings.values():
                    if state.entry.component in self.hsdp.components:
                        state.written = state.elements
            initializers = self._initializers()
            missing = [
                name
                for name, binding in self.bindings.items()
                if binding.written != binding.required_elements and name not in initializers
            ]
            if missing:
                raise WriteError("incomplete native tensor writes: " + ", ".join(missing))
            self._verify_bindings()
            self.preflight.reader_state.trap.check_violations()
            self._written = True
            if self._transients is not None:
                for component, peak in self._transients.peaks.items():
                    log_event(
                        logger,
                        "write_transient_peak",
                        component=component,
                        peak_bytes=peak,
                        quant_layer_bytes=self._quant_layer_bytes,
                    )
                self._transients = None
        except BaseException as exc:
            pending = [exc]
            if self._tracker is not None:
                pending.extend(self._tracker.violations)
            seen: set[int] = set()
            while pending:
                error = pending.pop()
                if id(error) in seen:
                    continue
                seen.add(id(error))
                traceback.clear_frames(error.__traceback__)
                pending.extend(parent for parent in (error.__cause__, error.__context__) if parent is not None)
            try:
                self.abort()
            except BaseException as cleanup_error:
                if note := getattr(exc, "add_note", None):
                    note(f"native binding rollback failed: {cleanup_error}")
            if isinstance(exc, Exception) and not isinstance(exc, WeightStackError):
                raise WriteError(f"native model writer failed: {exc}") from exc
            raise

    def _rule_stream(self, binding: str, declaration: WeightDeclaration) -> Iterator[tuple[str, torch.Tensor]]:
        """Transform final values while keeping shared/meta targets free of payload reads."""
        reader = self.preflight.reader_state
        tensors = reader.iter_tensors(binding)
        if self.hsdp is not None and self.hsdp.presharded:
            tensors = (
                (name, tensor)
                for name, tensor in tensors
                if not self.hsdp.owns_checkpoint(f"{binding}.{name}" if binding else name)
            )
        if declaration.rules is None:
            yield from tensors
            return
        from vllm_omni.diffusion.weight_management.loader.rules.execution import transform_values, value_dtype

        table, stage = reader.rules[binding]
        if not table.write_transforms:
            yield from tensors
            return
        prefix = binding + "." if binding else ""
        meta_targets = {
            name[len(prefix) :]: reader.rule_metadata[binding][name[len(prefix) :]]
            for name, state in self.bindings.items()
            if name.startswith(prefix) and state.tensor.is_meta and name[len(prefix) :] in reader.rule_metadata[binding]
        }
        values = transform_values(table, dict(tensors), self.ctx.device, meta_targets)
        for name, value in values.items():
            if value.is_floating_point():
                dtype, rounding = value_dtype(table, name, stage, self.ctx.device.type)
                if rounding == "stage_rounded":
                    value = value.to(dtype=stage)
                value = value.to(dtype=dtype)
            yield name, value

    def _initializers(self) -> dict[str, tuple[Initializer, nn.Module]]:
        """Resolve initializer patterns to canonical destinations for finalization."""
        from vllm_omni.diffusion.weight_management.loader.rules import resolve_table

        result: dict[str, tuple[Initializer, nn.Module]] = {}
        names = {id(binding.tensor): name for name, binding in self.bindings.items()}
        for declaration in self.declarations.values():
            if declaration.rules is None:
                continue
            table = resolve_table(declaration.rules)
            if not table.initializers:
                continue
            subtree = {id(module) for module in declaration.module.modules()}
            carved = {
                id(child)
                for other in self.declarations.values()
                if other is not declaration and id(other.module) in subtree
                for child in other.module.modules()
            }
            for path, parameter in declaration.module.named_parameters(remove_duplicate=False):
                if id(declaration.module.get_submodule(path.rpartition(".")[0])) in carved:
                    continue
                name = names.get(id(parameter))
                if name is None:
                    continue
                for rule in table.initializers:
                    if fnmatch.fnmatchcase(path, rule.parameter):
                        if name in result and result[name][0] != rule:
                            raise WriteError("conflicting initializers for aliased parameter", where=name)
                        result[name] = (rule, declaration.module)
        return result

    def _initialize_unwritten(self) -> None:
        """Write declared missing parameters once under the same byte coverage tracker."""
        from vllm.utils.import_utils import resolve_obj_by_qualname

        assert self._tracker is not None
        with torch.no_grad(), self._tracker:
            for name, (rule, module) in self._initializers().items():
                binding = self.bindings[name]
                if binding.written == binding.elements:
                    continue
                if binding.written:
                    raise WriteError("initializer cannot overwrite partially written parameter", where=name)
                target = binding.tensor
                if target.is_meta:
                    value = torch.empty_like(target)
                elif rule.kind == "from_config":
                    value = resolve_obj_by_qualname(rule.fn)(module.config)
                else:
                    constant = 1.0 if rule.kind == "ones" else rule.value if rule.kind == "constant" else 0.0
                    value = torch.full_like(target, constant)
                target.copy_(value)
        self._tracker.verify()

    def finalize(self, storage: HostStorage) -> FinalManifest:
        """Verify live final tensors, seal storage, then enter eval without byte writes."""
        if not self._written or self._finalized or self.model is None or storage is not self._storage:
            raise LifecycleError("native finalization requires one successful write with the same storage")
        try:
            self._initialize_unwritten()
            self._verify_bindings()
            if self.hsdp is not None and self.hsdp.components:
                self.hsdp.finalize(quantized=bool(self.quantization is not None and self.quantization.layers))
                self._refresh_hsdp()
            if self.finalization is not None and self.finalization.operations:
                guard = _WriteCoverage(
                    {
                        name: binding
                        for name, binding in self.bindings.items()
                        if not binding.entry.replaced_at_finalize
                    },
                    storage,
                    sealed=True,
                )
                with torch.no_grad(), guard:
                    self.finalization.run(self.model, self.ctx)
                guard.verify(complete=False)
                self._refresh_replacements()
            self._verify_bindings()
            entries = []
            live = {}
            for binding in self.bindings.values():
                entry, tensor = binding.entry, binding.tensor
                tensors = tuple(
                    {
                        id(item): item for item in (_resolve(self.model, name) for name in (entry.name, *entry.aliases))
                    }.values()
                )
                for name in (entry.name, *entry.aliases):
                    live[name] = tensors
                entries.append(
                    FinalEntry(
                        entry.name,
                        entry.component,
                        tuple(tensor.shape),
                        tensor.dtype,
                        tuple(tensor.stride()),
                        "host"
                        if binding.host
                        else "hsdp"
                        if self.hsdp is not None and entry.component in self.hsdp.components
                        else "device",
                        entry.name if binding.host else None,
                        entry.aliases,
                        binding.provenance,
                    )
                )
            manifest = FinalManifest(
                1,
                self.preflight.expected_manifest.digest(),
                tuple(entries),
                _live=MappingProxyType(live),
            )
            seal_guard = _WriteCoverage(self.bindings, storage, sealed=True)
            with torch.no_grad(), seal_guard:
                storage.seal(manifest)
            seal_guard.verify(complete=False)
            self._verify_bindings(resnapshot=True)
            if self.overlay is not None:
                self.overlay.restore_wrappers()
            guard = _WriteCoverage(self.bindings, storage, sealed=True)
            self._eval(guard)
            guard.verify(complete=False)
            self._verify_bindings()
            self.preflight.reader_state.trap.check_violations()
            self._finalized = True
            return manifest
        except BaseException as exc:
            try:
                self.abort()
            except BaseException as cleanup_error:
                if note := getattr(exc, "add_note", None):
                    note(f"native binding rollback failed: {cleanup_error}")
            if isinstance(exc, Exception) and not isinstance(exc, WeightStackError):
                raise FinalizeError(f"native finalization failed: {exc}") from exc
            raise

    def _refresh_hsdp(self) -> None:
        """Snapshot actual logical DTensors after existing FSDP replaces loaded parameters."""
        assert self.model is not None and self.hsdp is not None
        for binding in self.bindings.values():
            entry = binding.entry
            if entry.component not in self.hsdp.components:
                continue
            tensor = _resolve(self.model, entry.name)
            if not isinstance(tensor, torch.Tensor):
                raise FinalizeError("HSDP removed a bound tensor", where=entry.name)
            for name in entry.aliases:
                owner, key = _parent(self.model, name)
                if isinstance(tensor, nn.Parameter):
                    owner._parameters[key] = tensor
                else:
                    owner._buffers[key] = tensor
            binding.tensor = tensor
            span = (
                0
                if 0 in tensor.shape
                else 1 + sum((size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride()))
            )
            binding.entry = replace(
                entry,
                shape=tuple(tensor.shape),
                dtype=tensor.dtype,
                stride=tuple(tensor.stride()),
                nbytes=span * tensor.element_size(),
            )
            binding.storage = _storage(tensor)

    def _refresh_replacements(self) -> None:
        """Repair declared aliases and copy equal-layout results into original targets."""
        assert self.model is not None
        for binding in self.bindings.values():
            entry = binding.entry
            if not entry.replaced_at_finalize:
                continue
            result = _resolve(self.model, entry.name)
            if not isinstance(result, torch.Tensor):
                raise FinalizeError("finalizer removed a declared tensor", where=entry.name)
            if _layout(result) == (entry.shape, entry.dtype, entry.stride):
                if not binding.tensor.is_meta and result is not binding.tensor:
                    with torch.no_grad():
                        binding.tensor.copy_(result)
                result = binding.tensor
            elif result.is_meta:
                raise FinalizeError("finalizer left a replacement on meta", where=entry.name)
            if isinstance(binding.tensor, nn.Parameter) != isinstance(result, nn.Parameter):
                raise FinalizeError("finalizer changed tensor registration kind", where=entry.name)
            for name in (entry.name, *entry.aliases):
                owner, key = _parent(self.model, name)
                if isinstance(result, nn.Parameter):
                    owner._parameters[key] = result
                else:
                    owner._buffers[key] = result
            binding.tensor = result
            span = (
                0
                if 0 in result.shape
                else 1 + sum((size - 1) * stride for size, stride in zip(result.shape, result.stride()))
            )
            binding.entry = replace(
                entry,
                shape=tuple(result.shape),
                dtype=result.dtype,
                stride=tuple(result.stride()),
                nbytes=span * result.element_size(),
            )
            binding.storage = _storage(result)

    def _eval(self, guard: _WriteCoverage) -> None:
        """Hide sharded parameters during evaluation and always restore sealed bindings."""
        assert self.model is not None
        placeholders = []
        try:
            for name in self.preflight.sharded_names:
                binding = self.bindings[name]
                if not isinstance(binding.tensor, nn.Parameter):
                    continue
                parameter = binding.tensor
                placeholder = _parameter_like(parameter, torch.empty(0, dtype=parameter.dtype, device=self.ctx.device))
                torch.utils.swap_tensors(parameter, placeholder)
                placeholders.append((binding, placeholder, _storage(parameter)))
            with torch.no_grad(), guard:
                from vllm_omni.diffusion.attention.backends.trtllm_calibration import apply_skip_softmax_calibration

                apply_skip_softmax_calibration(
                    getattr(self.ctx.od_config, "diffusion_attention_config", None),
                    self.model,
                    schedule=getattr(self.ctx.od_config, "diffusion_attention_schedule", None),
                )
                self.model.eval()
            for binding, _, storage in placeholders:
                parameter = binding.tensor
                if _layout(parameter) != ((0,), binding.entry.dtype, (1,)) or _storage(parameter) != storage:
                    raise FinalizeError("evaluation changed a sharded placeholder", where=binding.entry.name)
        finally:
            for binding, original, _ in reversed(placeholders):
                torch.utils.swap_tensors(binding.tensor, original)

    def abort(self) -> None:
        """Restore original meta/CPU bindings locally after any pre-finalization failure."""
        if self._finalized:
            return
        for parameter, original in reversed(self._parameters):
            torch.utils.swap_tensors(parameter, original)
        for owner, key, original_parameter in reversed(self._parameter_slots):
            owner._parameters[key] = original_parameter
        for owner, key, original in reversed(self._buffers):
            owner._buffers[key] = original
        for owner, key, original in reversed(self._quant_slots):
            if original is None:
                owner._parameters.pop(key, None)
            else:
                owner._parameters[key] = original
        self._quant_slots.clear()
        self._parameters.clear()
        self._parameter_slots.clear()
        self._buffers.clear()
        self.bindings.clear()
        self._written = False
        self._tracker = None
        self._transients = None
        if self.overlay is not None:
            self.overlay.restore_wrappers()

    def close(self) -> None:
        """Release transient bindings, preserving successfully finalized model tensors."""
        self.abort()
        self._parameters.clear()
        self._parameter_slots.clear()
        self._buffers.clear()
        self.bindings.clear()
        self.model = None
        self._quant_slots.clear()
        self._preweights.clear()
        self._partitions.clear()
        self.quantization = None
        self.hsdp = None
        self.overlay = None
        self._tracker = None
        self._transients = None
