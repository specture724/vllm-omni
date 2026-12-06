# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Header-only native safetensors preflight and bounded, trusted tensor streams.

Sources retain declaration order. Native model writers retain responsibility for
packed names and intentionally ignored keys; ordinary state dictionaries are
checked against their declared destination names before allocation.
"""

from __future__ import annotations

import fnmatch
import hashlib
import inspect
import json
import math
from collections.abc import Callable, Iterator, Mapping
from dataclasses import asdict, dataclass, replace
from functools import partial
from pathlib import Path
from types import FunctionType
from typing import TYPE_CHECKING, Any

import safetensors
import torch
from torch import nn
from torch.utils._pytree import tree_flatten, tree_map, tree_unflatten

from vllm_omni.diffusion.model_loader.construct import BufferSource, WeightDeclaration, WeightSource
from vllm_omni.diffusion.weight_management.components import ComponentCatalog
from vllm_omni.diffusion.weight_management.errors import LifecycleError, PreflightError
from vllm_omni.diffusion.weight_management.loader.manifest import ExpectedManifest, metadata_digest
from vllm_omni.diffusion.weight_management.loader.rules.types import RuleTable

if TYPE_CHECKING:
    from vllm_omni.diffusion.weight_management.interfaces import StartupContext
    from vllm_omni.diffusion.weight_management.loader.adapters.types import PreparedAdapters, TensorRef
    from vllm_omni.diffusion.weight_management.loader.trap import ReadTrap

_DTYPES = {
    "BOOL": torch.bool,
    "U8": torch.uint8,
    "I8": torch.int8,
    "I16": torch.int16,
    "I32": torch.int32,
    "I64": torch.int64,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "F32": torch.float32,
    "F64": torch.float64,
}
_VIEW_OPS = frozenset(
    {
        "aten.alias.default",
        "aten.detach.default",
        "aten.slice.Tensor",
        "aten.select.int",
        "aten.view.default",
        "aten._unsafe_view.default",
        "aten.reshape.default",
        "aten.t.default",
        "aten.transpose.int",
        "aten.permute.default",
        "aten.split.Tensor",
        "aten.split_with_sizes.default",
        "aten.squeeze.default",
        "aten.squeeze.dim",
        "aten.unsqueeze.default",
        "aten._to_copy.default",
        "aten.clone.default",
    }
)


@dataclass(frozen=True)
class TensorHeader:
    """A selected checkpoint tensor described without reading its payload."""

    key: str
    name: str
    shape: tuple[int, ...]
    dtype: torch.dtype


@dataclass(frozen=True)
class ResolvedFile:
    """Validated file identity plus selected header entries in deterministic order."""

    path: str
    relative: str
    size: int
    stamp: tuple[int, int, int]
    header_digest: str
    tensors: tuple[TensorHeader, ...]
    revision: str | None = None


@dataclass(frozen=True)
class ResolvedStream:
    """One ordered source stream; binding is the destination module's root path."""

    binding: str
    source: WeightSource | BufferSource
    files: tuple[ResolvedFile, ...]
    pipeline: bool = False


@dataclass(frozen=True)
class Preflight:
    """Public allocation metadata and Loader-owned native reader state."""

    expected_manifest: ExpectedManifest
    content_identities: Mapping[str, str]
    reader_state: NativeReader
    sharded_names: frozenset[str] = frozenset()


def _natural_key(value: str) -> tuple[tuple[int, str | int], ...]:
    """Sort shard suffixes numerically without introducing another regex import."""
    chunks: list[tuple[int, str | int]] = []
    start = 0
    for index in range(1, len(value) + 1):
        if index == len(value) or value[index].isdigit() != value[start].isdigit():
            part = value[start:index]
            if part.isdigit():
                chunks.append((1, int(part)))
            else:
                chunks.append((0, part))
            start = index
    return tuple(chunks)


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Reject repeated safetensors header keys instead of silently losing entries."""
    result: dict[str, Any] = {}
    for name, value in pairs:
        if name in result:
            raise ValueError(f"duplicate header key {name!r}")
        result[name] = value
    return result


def _headers(path: Path) -> tuple[dict[str, TensorHeader], int, tuple[int, int, int], str]:
    """Read only the length prefix and JSON header, validating its complete extent."""
    try:
        with path.open("rb") as handle:
            stat = path.stat()
            length_bytes = handle.read(8)
            if len(length_bytes) != 8:
                raise ValueError("missing safetensors length prefix")
            length = int.from_bytes(length_bytes, "little")
            if length > 100_000_000 or length > stat.st_size - 8:
                raise ValueError("invalid safetensors header length")
            raw = handle.read(length)
        header = json.loads(raw, object_pairs_hook=_unique_object)
        if not isinstance(header, dict):
            raise ValueError("safetensors header must be an object")
        result = {}
        extents = []
        for key, info in header.items():
            if key == "__metadata__":
                if not isinstance(info, dict) or any(not isinstance(value, str) for value in info.values()):
                    raise ValueError("invalid safetensors metadata")
                continue
            if not isinstance(info, dict):
                raise ValueError(f"invalid tensor header {key!r}")
            shape, offsets = info.get("shape"), info.get("data_offsets")
            dtype_name = info.get("dtype")
            dtype = _DTYPES.get(dtype_name) if isinstance(dtype_name, str) else None
            if (
                dtype is None
                or not isinstance(shape, list)
                or any(type(size) is not int or size < 0 for size in shape)
                or not isinstance(offsets, list)
                or len(offsets) != 2
                or any(type(offset) is not int or offset < 0 for offset in offsets)
            ):
                raise ValueError(f"unsupported or malformed tensor header {key!r}")
            element_size = torch.empty((), device="meta", dtype=dtype).element_size()
            if offsets[1] - offsets[0] != math.prod(shape) * element_size:
                raise ValueError(f"invalid tensor byte extent {key!r}")
            extents.append(tuple(offsets))
            result[key] = TensorHeader(key, key, tuple(shape), dtype)
        cursor = 0
        for begin, end in sorted(extents):
            if begin != cursor:
                raise ValueError("overlapping or incomplete tensor payload extents")
            cursor = end
        if cursor != stat.st_size - 8 - length:
            raise ValueError("tensor payload size does not match file extent")
        return result, stat.st_size, (stat.st_ino, stat.st_mtime_ns, stat.st_size), hashlib.sha256(raw).hexdigest()
    except (OSError, ValueError, TypeError) as exc:
        raise PreflightError(f"cannot read safetensors header: {exc}", where=str(path)) from exc


@dataclass(frozen=True)
class _ViewStep:
    """Map output logical indices back through one metadata operation."""

    before: torch.Tensor
    after: torch.Tensor
    logical_identity: bool = False


@dataclass(frozen=True)
class _SlicePlan:
    """Retain view metadata and elementwise conversions, never checkpoint values."""

    meta: torch.Tensor
    layout: torch.Tensor | None
    steps: tuple[_ViewStep, ...] = ()
    dtypes: tuple[torch.dtype, ...] = ()


def _physical_dims(meta: torch.Tensor) -> list[int]:
    """Order dimensions by source-storage traversal, including singleton axes."""
    return sorted(range(meta.ndim), key=lambda dim: meta.stride(dim), reverse=True)


def _address_blocks(shape: tuple[int, ...], stride: tuple[int, ...]) -> list[tuple[int, int]]:
    """Canonicalize the element-address set of a nonoverlapping strided view."""
    blocks: list[tuple[int, int]] = []
    for step, size in sorted((step, size) for size, step in zip(shape, stride) if size > 1):
        if blocks and step == blocks[-1][0] * blocks[-1][1]:
            previous_step, previous_size = blocks.pop()
            blocks.append((previous_step, previous_size * size))
        else:
            blocks.append((step, size))
    return blocks


def _rectangle(layout: torch.Tensor, shape: tuple[int, ...]) -> tuple[slice, ...] | None:
    """Prove a source rectangle covers exactly the affine view's address set."""
    first = layout.storage_offset()
    last = first + sum((size - 1) * step for size, step in zip(layout.shape, layout.stride()))
    source_stride = torch.empty(shape, device="meta").stride()
    selection = []
    lengths = []
    for size, step in zip(shape, source_stride):
        start, stop = first // step % size, last // step % size + 1
        if stop <= start:
            return None
        selection.append(slice(start, stop))
        lengths.append(stop - start)
    if _address_blocks(tuple(lengths), source_stride) != _address_blocks(tuple(layout.shape), layout.stride()):
        return None
    return tuple(selection)


def _source_indices(plan: _SlicePlan, start: int, stop: int) -> torch.Tensor:
    """Invert a bounded logical-output tile without constructing a source mask."""
    indices = torch.arange(start, stop, dtype=torch.int64)
    for step in reversed(plan.steps):
        if step.logical_identity:
            continue
        remaining = indices
        offsets = torch.full_like(indices, step.after.storage_offset() - step.before.storage_offset())
        for size, stride in reversed(tuple(zip(step.after.shape, step.after.stride()))):
            offsets += remaining.remainder(size) * stride
            remaining = torch.div(remaining, size, rounding_mode="floor")
        indices = torch.zeros_like(indices)
        logical_strides = torch.empty(step.before.shape, device="meta").stride()
        for dim in _physical_dims(step.before):
            if step.before.shape[dim] > 1:
                coordinate = torch.div(offsets, step.before.stride(dim), rounding_mode="floor")
                offsets = offsets.remainder(step.before.stride(dim))
                indices += coordinate * logical_strides[dim]
    return indices


def _regular_intervals(plan: _SlicePlan) -> list[tuple[int, int]] | None:
    """Return selected source spans, or None when composition needs the element-index fallback."""
    intervals = [(0, plan.meta.numel())]
    for step in reversed(plan.steps):
        if step.logical_identity:
            continue
        before, after = step.before, step.after
        if (
            before.shape == after.shape
            and before.stride() == after.stride()
            and before.storage_offset() == after.storage_offset()
        ):
            continue
        if not before.is_contiguous():
            return None
        block = 1
        for size, stride in reversed(tuple(zip(after.shape, after.stride()))):
            if size > 1 and stride != block:
                break
            block *= size
        logical_strides = torch.empty(after.shape, device="meta").stride()
        mapped: list[tuple[int, int]] = []
        for start, stop in intervals:
            while start < stop:
                offset = after.storage_offset() - before.storage_offset()
                offset += sum(
                    (start // logical_stride % size) * stride
                    for size, stride, logical_stride in zip(after.shape, after.stride(), logical_strides)
                )
                length = min(stop - start, block - start % block)
                if mapped and mapped[-1][1] == offset:
                    mapped[-1] = (mapped[-1][0], offset + length)
                else:
                    mapped.append((offset, offset + length))
                    if len(mapped) > 4096:
                        return None
                start += length
        intervals = mapped
    return intervals


def _interval_selections(
    start: int, stop: int, shape: tuple[int, ...]
) -> Iterator[tuple[tuple[int | slice, ...], int]]:
    """Decompose one contiguous source interval into maximal aligned rectangles."""
    strides = torch.empty(shape, device="meta").stride()
    while start < stop:
        coordinates = [start // stride % size for size, stride in zip(shape, strides)]
        for dim, stride in enumerate(strides):
            if start % stride == 0 and stop - start >= stride:
                count = min(shape[dim] - coordinates[dim], (stop - start) // stride)
                selection = tuple(coordinates[:dim]) + (slice(coordinates[dim], coordinates[dim] + count),)
                selection += (slice(None),) * (len(shape) - dim - 1)
                length = count * stride
                yield selection, length
                start += length
                break


def _convert(value: torch.Tensor, dtypes: tuple[torch.dtype, ...]) -> torch.Tensor:
    """Preserve intermediate dtype rounding on only the selected elements."""
    for dtype in dtypes:
        value = value.to(dtype=dtype)
    return value


class LazyTensor(torch.Tensor):
    """Header-backed tensor whose native view operations defer checkpoint reads.

    Materialized values are not cached, so retaining a stream does not retain a
    component's payload. Meta-target copies consume no payload at all.
    """

    @staticmethod
    def __new__(cls, plan: _SlicePlan, read: Callable[[_SlicePlan], torch.Tensor]) -> LazyTensor:
        """Create a wrapper with the declared metadata and no backing storage."""
        return torch.Tensor._make_wrapper_subclass(
            cls,
            plan.meta.shape,
            strides=plan.meta.stride(),
            storage_offset=plan.meta.storage_offset(),
            dtype=plan.meta.dtype,
            device="cpu",
            requires_grad=False,
        )

    def __init__(self, plan: _SlicePlan, read: Callable[[_SlicePlan], torch.Tensor]) -> None:
        """Retain only a meta view and a Loader-owned materialization callback."""
        self._plan = plan
        self._meta = plan.meta
        self._read = read

    @classmethod
    def __torch_dispatch__(cls, func: Any, types: Any, args: tuple = (), kwargs: dict | None = None) -> Any:
        """Defer supported view/conversion ops and read before all other operations."""
        kwargs = kwargs or {}
        if str(func) in ("aten.cat.default", "aten.stack.default"):
            operands = tuple(args[0])
            dim = args[1] if len(args) > 1 else kwargs.get("dim", 0)
            if str(func) == "aten.stack.default":
                operands = tuple(value.unsqueeze(dim) for value in operands)
            return _lazy_cat(operands, dim)
        if str(func) == "aten.as_strided.default":
            raise PreflightError("native lazy tensors do not support storage-based as_strided views")
        if str(func) == "aten.copy_.default" and args[0].is_meta:
            meta_args = tree_map(lambda value: value._meta if isinstance(value, LazyTensor) else value, args)
            func(*meta_args, **kwargs)
            return args[0]
        if str(func) in _VIEW_OPS and (
            str(func) != "aten._to_copy.default" or torch.device(kwargs.get("device") or "cpu").type == "cpu"
        ):
            meta_args = tree_map(lambda value: value._meta if isinstance(value, LazyTensor) else value, args)
            meta_kwargs = tree_map(lambda value: value._meta if isinstance(value, LazyTensor) else value, kwargs)
            if str(func) == "aten._to_copy.default":
                meta_kwargs = {**meta_kwargs, "device": torch.device("meta")}
            meta_result = func(*meta_args, **meta_kwargs)
            leaves, spec = tree_flatten(meta_result)
            parent = next(value for value in tree_flatten(args)[0] if isinstance(value, LazyTensor))
            identity = str(func) in {"aten._to_copy.default", "aten.clone.default"}
            layouts: list[torch.Tensor | None] = [None] * len(leaves)
            parent_layout = parent._plan.layout
            if parent_layout is not None:
                if identity:
                    layouts = [parent_layout]
                else:
                    layout_args = tree_map(
                        lambda value: value._plan.layout if isinstance(value, LazyTensor) else value, args
                    )
                    try:
                        layouts = tree_flatten(func(*layout_args, **meta_kwargs))[0]
                    except RuntimeError:
                        pass
            wrapped = []
            for value, layout in zip(leaves, layouts):
                if not isinstance(value, torch.Tensor):
                    wrapped.append(value)
                    continue
                if (
                    layout is not None
                    and parent_layout is not None
                    and layout.untyped_storage()._cdata != parent_layout.untyped_storage()._cdata
                ):
                    layout = None
                plan = _SlicePlan(
                    value,
                    layout,
                    parent._plan.steps + (_ViewStep(parent._meta, value, identity),),
                    parent._plan.dtypes + ((value.dtype,) if str(func) == "aten._to_copy.default" else ()),
                )
                wrapped.append(LazyTensor(plan, parent._read))
            return tree_unflatten(wrapped, spec)
        real_args, real_kwargs = _materialize((args, kwargs))
        return func(*real_args, **real_kwargs)


def _materialize(value: Any) -> Any:
    """Read each lazy input once for one concrete operation, without retaining it."""
    materialized: dict[int, torch.Tensor] = {}

    def read(item: Any) -> Any:
        """Reuse repeated input references only during this operation."""
        if isinstance(item, LazyTensor):
            if id(item) not in materialized:
                materialized[id(item)] = item._read(item._plan)
            return materialized[id(item)]
        return item

    return tree_map(read, value)


def _lazy_cat(values: tuple[torch.Tensor, ...], dim: int) -> LazyTensor:
    """Concatenate metadata and read only selected parent runs after downstream views."""
    metas = tuple(value._meta if isinstance(value, LazyTensor) else value.to(device="meta") for value in values)
    meta = torch.cat(metas, dim=dim)
    dim %= meta.ndim
    inner = math.prod(meta.shape[dim + 1 :])
    widths = tuple(value.shape[dim] for value in values)

    def read(plan: _SlicePlan) -> torch.Tensor:
        """Invert one output tile and coalesce exact logical intervals per input."""
        result = torch.empty(plan.meta.numel(), dtype=plan.meta.dtype)
        for start in range(0, result.numel(), 65536):
            stop = min(start + 65536, result.numel())
            indices = _source_indices(plan, start, stop)
            coordinate = indices.div(inner, rounding_mode="floor").remainder(sum(widths))
            base = 0
            for value, width in zip(values, widths):
                mask = (coordinate >= base) & (coordinate < base + width)
                positions = mask.nonzero().flatten()
                selected = indices[mask]
                source_indices = (
                    selected.div(sum(widths) * inner, rounding_mode="floor") * width * inner
                    + (coordinate[mask] - base) * inner
                    + selected.remainder(inner)
                )
                ordered, permutation = source_indices.sort()
                boundaries = (
                    [0, *((ordered[1:] - ordered[:-1]) != 1).nonzero().flatten().add(1).tolist(), len(ordered)]
                    if len(ordered)
                    else [0]
                )
                for begin, end in zip(boundaries, boundaries[1:]):
                    first, length = int(ordered[begin]), end - begin
                    if isinstance(value, LazyTensor):
                        flat = value._meta.reshape(-1)
                        region = flat.narrow(0, first, length)
                        selected_plan = _SlicePlan(
                            region,
                            None,
                            value._plan.steps
                            + (
                                _ViewStep(value._meta, flat, False),
                                _ViewStep(flat, region, False),
                            ),
                            value._plan.dtypes,
                        )
                        part = value._read(selected_plan)
                    else:
                        part = value.reshape(-1).narrow(0, first, length)
                    result[start + positions[permutation[begin:end]]] = _convert(part, plan.dtypes).to(
                        dtype=plan.meta.dtype
                    )
                base += width
        return result.reshape(plan.meta.shape)

    return LazyTensor(_SlicePlan(meta, meta), read)


def lazy_transform(
    operation: Callable[..., torch.Tensor], inputs: tuple[torch.Tensor, ...], device: torch.device | None = None
) -> torch.Tensor:
    """Defer an indivisible final transform so only one target's payload is live."""
    if not any(isinstance(value, LazyTensor) for value in inputs):
        return operation(*(value.to(device) if device is not None else value for value in inputs))
    metas = tuple(value._meta if isinstance(value, LazyTensor) else value.to(device="meta") for value in inputs)
    meta = operation(*metas)

    def read(plan: _SlicePlan) -> torch.Tensor:
        """Transform one target, then select only the consumer's requested output view."""
        values = _materialize(inputs)
        output = operation(*(value.to(device) if device is not None else value for value in values))
        flat = output.reshape(-1)
        result = torch.empty(plan.meta.numel(), dtype=plan.meta.dtype, device=output.device)
        for start in range(0, result.numel(), 65536):
            stop = min(start + 65536, result.numel())
            indices = _source_indices(plan, start, stop).to(device=output.device)
            result[start:stop] = _convert(flat[indices], plan.dtypes)
        return result.reshape(plan.meta.shape)

    return LazyTensor(_SlicePlan(meta, meta), read)


def _assignment_shape(module: nn.Module, target: torch.Tensor, name: str, tp_size: int) -> tuple[int, ...]:
    """Derive exact source dimensions from existing native linear and shard loaders."""
    from vllm.model_executor.layers.linear import LinearBase
    from vllm.model_executor.model_loader.weight_utils import sharded_weight_loader

    if isinstance(module, LinearBase):
        if name == "weight":
            return module.output_size, module.input_size
        if name == "bias":
            return (module.output_size,)
    shape = list(target.shape)
    loader = getattr(target, "weight_loader", None)
    if isinstance(loader, FunctionType) and loader.__code__ is sharded_weight_loader(0).__code__:
        axis = inspect.getclosurevars(loader).nonlocals["shard_axis"]
        shape[axis] *= tp_size
    return tuple(shape)


class NativeReader:
    """Own resolved native streams and short-lived file handles until Loader close."""

    def __init__(self, ctx: StartupContext, trap: ReadTrap, *, adapters: PreparedAdapters | None = None) -> None:
        """Retain configuration and the existing read trap without opening files."""
        self.ctx = ctx
        self.trap = trap
        self.adapters = adapters
        self.streams: tuple[ResolvedStream, ...] = ()
        self._closed = False
        self.rules: dict[str, tuple[RuleTable, torch.dtype]] = {}
        self.stage_dtypes: dict[str, torch.dtype] = {}
        self.rule_metadata: dict[str, dict[str, torch.Tensor]] = {}
        self._unit_order: dict[str, int] = {}
        self._resolver: Any = None

    def _files(self, source: WeightSource | BufferSource) -> tuple[Path, tuple[Path, ...]]:
        """Use the existing project resolver, selecting only safetensors files."""
        if source.format != "safetensors" or isinstance(source, WeightSource) and source.nested_key is not None:
            raise PreflightError("native reader supports safetensors only", where=source.location)
        location = Path(source.location)
        if location.is_file():
            if location.suffix != ".safetensors":
                raise PreflightError("native reader supports safetensors only", where=source.location)
            if isinstance(source, WeightSource) and (source.subfolder or source.files):
                raise PreflightError("file source cannot also select subfolder/files", where=source.location)
            if isinstance(source, BufferSource) and source.file != location.name:
                raise PreflightError("buffer file does not match source location", where=source.location)
            return location.parent, (location,)
        if self._resolver is None:
            from vllm.config.load import LoadConfig

            from vllm_omni.diffusion.model_loader.diffusers_loader import DiffusersPipelineLoader

            self._resolver = DiffusersPipelineLoader(LoadConfig(), self.ctx.od_config)
        folder = source.subfolder if isinstance(source, WeightSource) else None
        patterns = source.files if isinstance(source, WeightSource) else (source.file,)
        try:
            paths = []
            for pattern in patterns or (None,):
                root, matched, safe = self._resolver._prepare_weights(
                    source.location,
                    folder,
                    source.revision if isinstance(source, WeightSource) else None,
                    False,
                    [pattern] if pattern is not None else None,
                )
                if not safe or any(not path.endswith(".safetensors") for path in matched):
                    raise PreflightError("native reader supports safetensors only", where=source.location)
                paths.extend(matched)
            paths = list(dict.fromkeys(paths))
            return Path(root), tuple(sorted((Path(path) for path in paths), key=lambda path: _natural_key(str(path))))
        except PreflightError:
            raise
        except Exception as exc:
            raise PreflightError(f"cannot resolve checkpoint source: {exc}", where=source.location) from exc

    def resolve(self, binding: str, source: WeightSource | BufferSource, *, pipeline: bool = False) -> ResolvedStream:
        """Validate selected files/keys and apply filters before name conversion."""
        root, paths = self._files(source)
        files = []
        seen: set[str] = set()
        for path in paths:
            headers, size, stamp, digest = _headers(path)
            selected = []
            if isinstance(source, BufferSource):
                key = source.key or (
                    source.buffer if source.buffer in headers else next(iter(headers)) if len(headers) == 1 else None
                )
                if key not in headers:
                    raise PreflightError("buffer source key is missing or ambiguous", where=f"{path}:{source.key}")
                header = headers[key]
                selected.append(TensorHeader(header.key, source.buffer, header.shape, header.dtype))
            else:
                for key in sorted(headers, key=_natural_key):
                    if source.include and not any(fnmatch.fnmatchcase(key, pattern) for pattern in source.include):
                        continue
                    if any(fnmatch.fnmatchcase(key, pattern) for pattern in source.exclude):
                        continue
                    if source.strip_prefix and not key.startswith(source.strip_prefix):
                        raise PreflightError("selected key lacks strip_prefix", where=f"{path}:{key}")
                    name = source.add_prefix + key[len(source.strip_prefix) :]
                    header = headers[key]
                    selected.append(TensorHeader(key, name, header.shape, header.dtype))
            for header in selected:
                if header.name in seen:
                    raise PreflightError("duplicate selected checkpoint key", where=f"{path}:{header.name}")
                seen.add(header.name)
            revision = None
            for index, part in enumerate(root.parts[:-1]):
                if part == "snapshots":
                    revision = root.parts[index + 1]
            files.append(
                ResolvedFile(
                    str(path.absolute()),
                    str(path.relative_to(root)),
                    size,
                    stamp,
                    digest,
                    tuple(selected),
                    revision,
                )
            )
        if not seen:
            raise PreflightError("source selects no checkpoint tensors", where=source.location)
        return ResolvedStream(binding, source, tuple(files), pipeline)

    def prepare(
        self,
        model: nn.Module,
        catalog: ComponentCatalog,
        declarations: Mapping[int, WeightDeclaration],
        modules: Mapping[str, nn.Module],
        manifest: ExpectedManifest,
        quantization: Mapping[str, object] | None = None,
        *,
        unit_roots: tuple[tuple[str, ...], ...] = (),
    ) -> Mapping[str, str]:
        """Resolve headers and identities, raising PreflightError for invalid sources.

        Optional Unit roots order lazy streams after source precedence and rules.
        Roots use pipeline paths; declared stream names remain module-relative.
        """
        self._unit_order = {root: index for index, roots in enumerate(unit_roots) for root in roots}
        canonical: dict[int, str] = {}
        for path, module in modules.items():
            canonical.setdefault(id(module), path)
        sources_by_name = {
            tensor.name: tensor.source for component in catalog.entries.values() for tensor in component.tensors
        }
        streams = []
        rule_configs: dict[str, object] = {}
        for declaration in declarations.values():
            binding = canonical[id(declaration.module)]
            self.stage_dtypes[binding] = declaration.stage_dtype
            own = [self.resolve(binding, source) for source in declaration.sources]
            table = None
            if declaration.rules is not None:
                from vllm_omni.diffusion.weight_management.loader.rules import resolve_table
                from vllm_omni.diffusion.weight_management.loader.rules.execution import configuration

                table = resolve_table(declaration.rules)
                rule_configs[binding] = {
                    "configuration": configuration(declaration.module),
                    "stage_dtype": str(declaration.stage_dtype),
                }
                self.rules[binding] = (table, declaration.stage_dtype)
                metadata = self._rule_values(binding, own, meta=True)
                self.rule_metadata[binding] = metadata
            selected: set[str] = set()
            for stream in own:
                for file in stream.files:
                    for header in file.tensors:
                        if table is None and header.name in selected:
                            raise PreflightError(
                                "duplicate selected checkpoint key across sources", where=f"{binding}:{header.name}"
                            )
                        selected.add(header.name)
            if table is not None:
                selected = set(metadata)
            if declaration.writer is None and not callable(getattr(declaration.module, "load_weights", None)):
                prefix = binding + "." if binding else ""
                for tensor_entry in manifest.entries:
                    if sources_by_name.get(tensor_entry.name) == f"declared:{binding}":
                        if tensor_entry.kind == "quant_output":
                            continue
                        relative = tensor_entry.name[len(prefix) :]
                        if table is not None and any(
                            fnmatch.fnmatchcase(relative, rule.parameter) for rule in table.initializers
                        ):
                            continue
                        if not any(
                            name[len(prefix) :] in selected
                            for name in (tensor_entry.name, *tensor_entry.aliases)
                            if name.startswith(prefix)
                        ):
                            raise PreflightError(
                                "required checkpoint key is missing",
                                where=tensor_entry.name,
                                component=tensor_entry.component,
                            )
            streams.extend(own)
        for source in getattr(model, "weights_sources", ()):
            streams.append(
                self.resolve(
                    "",
                    WeightSource(
                        source.model_or_path,
                        files=tuple(source.allow_patterns_overrides or ()),
                        subfolder=source.subfolder,
                        revision=source.revision,
                        add_prefix=source.prefix,
                        include=source.weight_name_patterns or (),
                    ),
                    pipeline=True,
                )
            )
        streams = self._adapter_sources(streams, modules)
        pipeline_names: set[str] = set()
        for stream in streams:
            if stream.pipeline:
                for file in stream.files:
                    for header in file.tensors:
                        if header.name in pipeline_names:
                            raise PreflightError("duplicate pipeline checkpoint key", where=header.name)
                        pipeline_names.add(header.name)
        if manifest.entries and not streams:
            raise PreflightError("nonempty native catalog has no checkpoint sources")
        self.streams = tuple(streams)
        parallel = self.ctx.od_config.parallel_config
        tp_size = getattr(parallel, "tensor_parallel_size", 1)
        tp_rank = 0
        if tp_size > 1:
            from vllm.distributed import get_tensor_model_parallel_rank

            tp_rank = get_tensor_model_parallel_rank()
        if getattr(parallel, "enable_expert_parallel", False):
            raise PreflightError("native reader does not support expert-parallel checkpoints")
        from vllm_omni.diffusion.weight_management.loader.adapters.types import manifest_identity

        identities = {}
        for component, entry in catalog.entries.items():
            if entry.hsdp_managed:
                raise PreflightError("native reader does not support HSDP materialization", component=component)
            relevant = [
                stream
                for stream in streams
                if (
                    stream.pipeline
                    and any(
                        header.name == root or header.name.startswith(root + ".")
                        for file in stream.files
                        for header in file.tensors
                        for root in entry.roots
                    )
                )
                or any(tensor.source == f"declared:{stream.binding}" for tensor in entry.tensors)
            ]
            if entry.tensors and not relevant:
                raise PreflightError("component has no native checkpoint stream", component=component)
            component_rule_configs = {
                stream.binding: rule_configs[stream.binding] for stream in relevant if stream.binding in rule_configs
            }
            component_adapters = (
                []
                if self.adapters is None
                else [
                    manifest_identity(adapter)
                    for adapter in self.adapters.manifests
                    if any(
                        item.checkpoint_name == root or item.checkpoint_name.startswith(root + ".")
                        for item in adapter.entries
                        for root in entry.roots
                    )
                ]
            )
            identities[component] = metadata_digest(
                {
                    "schema": 1,
                    "component": component,
                    "model": self.ctx.od_config.model,
                    "revision": self.ctx.od_config.revision,
                    "roots": entry.roots,
                    "carved": entry.carved,
                    "tensors": manifest.digest(tensor.name for tensor in entry.tensors),
                    "stage_dtype": str(self.ctx.od_config.dtype),
                    "tp": (tp_size, tp_rank),
                    "ep": None,
                    "rules": entry.rule_tables,
                    **({"rule_configs": component_rule_configs} if component_rule_configs else {}),
                    "quantization": None if quantization is None else quantization.get(component),
                    "shard_group": asdict(entry.decl.shard_group) if entry.decl.shard_group is not None else None,
                    "loader_rules_version": 1,
                    **({"adapters": component_adapters} if component_adapters else {}),
                    "sources": [
                        {
                            "binding": stream.binding,
                            "declaration": asdict(stream.source),
                            "files": [
                                {
                                    "relative": file.relative,
                                    "size": file.size,
                                    "header": file.header_digest,
                                    "revision": file.revision,
                                    "selected": [(header.key, header.name) for header in file.tensors],
                                }
                                for file in stream.files
                            ],
                        }
                        for stream in relevant
                    ],
                }
            )
        return identities

    def iter_tensors(self, binding: str = "", *, pipeline: bool = False) -> Iterator[tuple[str, torch.Tensor]]:
        """Yield lazy values in source order or bounded Unit/key order.

        Bounded ordering spans files and sources using metadata only. Rules keep
        their later-source winners before sorting converted names. Closed readers
        raise LifecycleError.
        """
        if self._closed:
            raise LifecycleError("native reader is closed")
        if binding in self.rules and not pipeline:
            values = self._rule_values(binding, self.streams)
            names = sorted(values, key=partial(self._order_key, binding)) if self._unit_order else values.keys()
            for name in names:
                yield name, values[name]
            return
        headers: Iterator[tuple[ResolvedFile, TensorHeader]] = (
            (file, header)
            for stream in self.streams
            if stream.binding == binding and stream.pipeline == pipeline
            for file in stream.files
            for header in file.tensors
        )
        if self._unit_order or (pipeline and self.adapters is not None and self.adapters.assignments):
            headers = iter(sorted(headers, key=lambda item: self._order_key(binding, item[1].name)))
        for file, header in headers:
            if self._closed:
                raise LifecycleError("native reader is closed")
            yield header.name, self._source_value(file, header, binding=binding)

    def _order_key(self, binding: str, name: str) -> tuple[int, tuple[tuple[int, str | int], ...]]:
        """Assign a prefixed name to its longest dot-delimited Unit root.

        Return Unit position then natural checkpoint-name order, with unmatched
        names after every planned Unit. An empty root matches the whole model.
        """
        path = f"{binding}.{name}" if binding else name
        while path not in self._unit_order and path:
            path = path.rpartition(".")[0]
        return self._unit_order.get(path, len(self._unit_order)), _natural_key(name)

    def _rule_values(
        self, binding: str, streams: tuple[ResolvedStream, ...] | list[ResolvedStream], *, meta: bool = False
    ) -> dict[str, torch.Tensor]:
        """Apply rules to source winners using only meta/lazy values until a final copy."""
        from vllm_omni.diffusion.weight_management.loader.rules.execution import (
            convert_keys,
            transform_values,
            value_dtype,
        )

        table, stage = self.rules[binding]
        values: dict[str, torch.Tensor] = {}
        for stream in streams:
            if stream.pipeline or stream.binding != binding:
                continue
            for file in stream.files:
                for header in file.tensors:
                    values[header.name] = self._source_value(file, header, binding=binding, meta=meta)
        values = convert_keys(table, values.items())
        if meta:
            values = transform_values(table, values, torch.device("meta"))
        for name, tensor in values.items():
            if tensor.is_floating_point() and (meta or not table.write_transforms):
                dtype, rounding = value_dtype(table, name, stage, self.ctx.device.type)
                if rounding == "stage_rounded":
                    tensor = tensor.to(dtype=stage)
                values[name] = tensor.to(dtype=dtype)
        return values

    def _adapter_sources(self, streams: list[ResolvedStream], modules: Mapping[str, nn.Module]) -> list[ResolvedStream]:
        """Validate every target and merge assignment headers before any writing."""
        if self.adapters is None or not self.adapters.manifests:
            return streams
        from vllm_omni.diffusion.weight_management.loader.adapters.types import Difference, LowRank, TensorRef

        headers = {}
        for stream in streams:
            for file in stream.files:
                for header in file.tensors:
                    name = f"{stream.binding}.{header.name}" if stream.binding else header.name
                    headers[name] = (stream, file, header)
        errors = []
        checked_files = set()
        for manifest in self.adapters.manifests:
            for entry in manifest.entries:
                for term in entry.terms:
                    refs = (term.a, term.b) if isinstance(term, LowRank) else (term.value,)
                    if isinstance(term, LowRank) and isinstance(term.scale, TensorRef):
                        refs += (term.scale,)
                    for ref in refs:
                        if ref.file.path in checked_files:
                            continue
                        checked_files.add(ref.file.path)
                        try:
                            stat = Path(ref.file.path).stat()
                            stamp = stat.st_ino, stat.st_mtime_ns, stat.st_size
                        except OSError as exc:
                            raise PreflightError(f"cannot stat adapter source: {exc}", where=ref.file.path) from exc
                        if stamp != ref.file.stamp:
                            errors.append(f"{ref.file.relative}: adapter file changed after header preparation")
        for name, operations in self.adapters.operations.items():
            if name not in headers:
                errors.append(f"{name}: required adapter checkpoint key is missing")
                continue
            stream, file, header = headers[name]
            quantized = not header.dtype.is_floating_point or any(
                candidate in headers
                for candidate in (
                    name.removesuffix("weight") + "weight_scale",
                    name.removesuffix("weight") + "weight_scale_inv",
                    name.removesuffix("weight") + "qweight",
                    name.removesuffix("weight") + "qzeros",
                )
            )
            config_file = Path(file.path).parent / "config.json"
            if config_file.is_file():
                config = json.loads(config_file.read_text(encoding="utf-8"))
                source_quant = config.get("quantization_config") or {}
                if isinstance(source_quant, dict):
                    quantized = quantized or any(
                        source_quant.get(key) is True
                        for key in (
                            "is_checkpoint_fp8_serialized",
                            "is_checkpoint_nvfp4_serialized",
                            "load_in_8bit",
                            "load_in_4bit",
                        )
                    )
            if quantized:
                errors.append(f"{name}: cannot fuse into an already quantized source")
            for operation in operations:
                if operation.entry.shape != header.shape:
                    errors.append(
                        f"{name}: adapter shape {operation.entry.shape} differs from checkpoint {header.shape}"
                    )
        tensors = {
            f"{path}.{name}" if path else name: tensor
            for path, module in modules.items()
            for name, tensor in module.named_parameters(recurse=False)
        }
        tensors.update(
            {
                f"{path}.{name}" if path else name: tensor
                for path, module in modules.items()
                for name, tensor in module.named_buffers(recurse=False)
            }
        )
        tp = getattr(getattr(self.ctx.od_config, "parallel_config", None), "tensor_parallel_size", 1)
        for entry in self.adapters.assignments:
            name = entry.checkpoint_name
            if name in headers or name in self.adapters.operations:
                errors.append(f"{name}: adapter assignment collides with checkpoint content")
                continue
            target = tensors.get(name)
            if target is None:
                errors.append(f"{name}: assigned adapter key has no destination")
            else:
                module_name, _, parameter_name = name.rpartition(".")
                expected_shape = _assignment_shape(modules[module_name], target, parameter_name, tp)
                if entry.shape != expected_shape:
                    errors.append(f"{name}: assignment shape {entry.shape} differs from source shape {expected_shape}")
            term = entry.terms[0]
            assert isinstance(term, Difference)
            owners = [
                stream
                for stream in streams
                if (
                    stream.pipeline
                    and any(
                        name.startswith(header.name.partition(".")[0] + ".")
                        for file in stream.files
                        for header in file.tensors
                    )
                )
                or (stream.binding and name.startswith(stream.binding + "."))
            ]
            if not owners:
                errors.append(f"{name}: adapter assignment has no component source")
                continue
            owner = owners[0]
            header = replace(term.value.header, name=name[len(owner.binding) + 1 :] if owner.binding else name)
            file = replace(term.value.file, tensors=(header,))
            # A declarative origin keeps resolved cache paths out of component identity.
            manifest = next(manifest for manifest in self.adapters.manifests if entry in manifest.entries)
            origin = manifest.location
            source = (
                manifest.extra_sources[0]
                if manifest.extra_sources
                else WeightSource(origin.location, files=(origin.filename,) if origin.filename else ())
            )
            streams.append(ResolvedStream(owner.binding, source, (file,), owner.pipeline))

        for manifest in self.adapters.manifests:
            if manifest.format == "vdn":
                expected = {name for name in tensors if ".attn.vdn." in name}
                actual = {entry.checkpoint_name for entry in manifest.entries if entry.assignment}
                if expected != actual:
                    errors.append(
                        f"VDN branch mismatch: missing={sorted(expected - actual)}, "
                        f"unexpected={sorted(actual - expected)}"
                    )
            elif manifest.format == "fasth3" and any(entry.assignment for entry in manifest.entries):
                expected_gates = {name for name in tensors if ".attn.to_gate_compress." in name}
                actual_gates = {entry.checkpoint_name for entry in manifest.entries if entry.assignment}
                if expected_gates != actual_gates:
                    errors.append(
                        f"FastH3 gate mismatch: missing={sorted(expected_gates - actual_gates)}, "
                        f"unexpected={sorted(actual_gates - expected_gates)}"
                    )
        if errors:
            raise PreflightError("invalid adapter targets:\n" + "\n".join(errors))
        return streams

    def _source_value(
        self, file: ResolvedFile, header: TensorHeader, *, binding: str = "", meta: bool = False
    ) -> torch.Tensor:
        """Attach pending fusion at the shared source seam, before rules and TP views."""
        name = f"{binding}.{header.name}" if binding else header.name
        operations = () if self.adapters is None else self.adapters.operations.get(name, ())
        stage = self.stage_dtypes.get(binding, self.ctx.od_config.dtype) if operations else header.dtype
        dtype = (
            stage if any(operation.format.name in ("diffusers", "kohya") for operation in operations) else header.dtype
        )
        tensor = torch.empty(header.shape, device="meta", dtype=dtype)
        return (
            tensor
            if meta
            else LazyTensor(_SlicePlan(tensor, tensor), partial(self._read_source, file, header, name, stage=stage))
        )

    def read_adapter(self, reference: TensorRef, device: torch.device) -> torch.Tensor:
        """Materialize one header reference under the existing trusted-reader scope."""
        meta = torch.empty(reference.header.shape, dtype=reference.header.dtype, device="meta")
        return self._read(reference.file, reference.header, _SlicePlan(meta, meta)).to(device=device)

    def _read_source(
        self, file: ResolvedFile, header: TensorHeader, name: str, plan: _SlicePlan, *, stage: torch.dtype
    ) -> torch.Tensor:
        """Fuse only consumed views and preserve format rounding before lazy conversions."""
        operations = () if self.adapters is None else self.adapters.operations.get(name, ())
        if self._closed:
            raise LifecycleError("native reader is closed")
        if not operations:
            return self._read(file, header, plan)
        if plan.meta.numel() == 0:
            return torch.empty(plan.meta.shape, dtype=plan.meta.dtype)
        from vllm_omni.diffusion.weight_management.loader.adapters.types import LowRank

        raw = replace(plan, meta=plan.meta.to(dtype=header.dtype), dtypes=())
        weight = self._read(file, header, raw).to(device=self.ctx.device)
        for operation in operations:
            delta = operation.format.delta(operation.entry, self, self.ctx.device)
            mask = None
            term = operation.entry.terms[0]
            if operation.format.name == "vdn" and isinstance(term, LowRank) and term.layout in ("q", "k", "v"):
                mask = torch.empty(plan.meta.numel(), dtype=torch.bool, device=delta.device)
            if mask is None and plan.layout is not None:
                # Compact selection must not retain unused full-delta storage.
                selected = delta.as_strided(plan.meta.shape, plan.layout.stride(), plan.layout.storage_offset()).clone(
                    memory_format=torch.contiguous_format
                )
            else:
                selected = torch.empty(plan.meta.numel(), dtype=delta.dtype, device=delta.device)
                for start in range(0, selected.numel(), 65536):
                    stop = min(start + 65536, selected.numel())
                    indices = _source_indices(plan, start, stop).to(device=delta.device)
                    selected[start:stop] = delta.reshape(-1)[indices]
                    if mask is not None:
                        assert isinstance(term, LowRank)
                        slot = indices.div(
                            header.shape[-1] * operation.entry.head_dim, rounding_mode="floor"
                        ).remainder(3)
                        mask[start:stop] = slot == "qkv".index(term.layout)
            del delta
            if mask is None:
                weight = operation.format.combine(weight, selected.reshape(plan.meta.shape), stage)
            else:
                weight = weight.contiguous()
                flat = weight.view(-1)
                flat[mask] = operation.format.combine(flat[mask], selected[mask], stage)
            del selected
        return _convert(weight, plan.dtypes)

    def _read(self, file: ResolvedFile, header: TensorHeader, plan: _SlicePlan) -> torch.Tensor:
        """Read only the view-covered source values before converting selected data."""
        if self._closed:
            raise LifecycleError("native reader is closed")
        try:
            stat = Path(file.path).stat()
            if (stat.st_ino, stat.st_mtime_ns, stat.st_size) != file.stamp:
                raise PreflightError("checkpoint file changed after preflight", where=file.path)
            if plan.meta.numel() == 0:
                return torch.empty(plan.meta.shape, dtype=plan.meta.dtype)
            with safetensors.safe_open(file.path, framework="pt", device="cpu") as handle, self.trap.trusted():
                source = handle.get_slice(header.key)
                layout = plan.layout
                selection = _rectangle(layout, header.shape) if layout is not None else None
                if selection is not None and layout is not None:
                    value = _convert(source[selection], plan.dtypes).contiguous()
                    order = _physical_dims(layout)
                    value = value.reshape(tuple(plan.meta.shape[dim] for dim in order))
                    return value.permute(tuple(order.index(dim) for dim in range(value.ndim)))
                result = torch.empty(plan.meta.numel(), dtype=plan.meta.dtype)
                intervals = _regular_intervals(plan)
                if intervals is not None:
                    cursor = 0
                    for begin, end in intervals:
                        for region, length in _interval_selections(begin, end, header.shape):
                            result[cursor : cursor + length] = _convert(source[region], plan.dtypes).reshape(-1)
                            cursor += length
                    return result.reshape(plan.meta.shape)
                for start in range(0, result.numel(), 65536):
                    stop = min(start + 65536, result.numel())
                    indices, permutation = _source_indices(plan, start, stop).sort()
                    boundaries = [
                        0,
                        *((indices[1:] - indices[:-1]) != 1).nonzero().flatten().add(1).tolist(),
                        len(indices),
                    ]
                    tile = torch.empty(stop - start, dtype=plan.meta.dtype)
                    for begin, end in zip(boundaries, boundaries[1:]):
                        cursor = begin
                        for region, length in _interval_selections(
                            int(indices[begin]), int(indices[end - 1]) + 1, header.shape
                        ):
                            tile[cursor : cursor + length] = _convert(source[region], plan.dtypes).reshape(-1)
                            cursor += length
                    result[start + permutation] = tile
                return result.reshape(plan.meta.shape)
        except PreflightError:
            raise
        except Exception as exc:
            raise PreflightError(f"cannot read checkpoint tensor: {exc}", where=f"{file.path}:{header.key}") from exc

    def close(self) -> None:
        """Invalidate lazy callbacks; every materialization already closes its handle."""
        self._closed = True
        self.streams = ()
        self.rules.clear()
        self.stage_dtypes.clear()
        self.rule_metadata.clear()
        self._unit_order.clear()
        self._resolver = None
        self.adapters = None
