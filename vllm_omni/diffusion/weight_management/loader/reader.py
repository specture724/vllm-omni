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
import json
import math
from collections.abc import Iterator, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import safetensors
import torch
from torch import nn
from torch.utils._pytree import tree_flatten, tree_map, tree_unflatten

from vllm_omni.diffusion.model_loader.construct import BufferSource, WeightDeclaration, WeightSource
from vllm_omni.diffusion.weight_management.components import ComponentCatalog
from vllm_omni.diffusion.weight_management.errors import LifecycleError, PreflightError
from vllm_omni.diffusion.weight_management.loader.manifest import ExpectedManifest, metadata_digest

if TYPE_CHECKING:
    from vllm_omni.diffusion.weight_management.interfaces import StartupContext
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


class LazyTensor(torch.Tensor):
    """Header-backed tensor whose native view operations defer checkpoint reads.

    Materialized values are not cached, so retaining a stream does not retain a
    component's payload. Meta-target copies consume no payload at all.
    """

    @staticmethod
    def __new__(cls, meta: torch.Tensor, read: Any) -> LazyTensor:
        """Create a wrapper with the declared metadata and no backing storage."""
        return torch.Tensor._make_wrapper_subclass(
            cls, meta.shape, strides=meta.stride(), dtype=meta.dtype, device="cpu", requires_grad=False
        )

    def __init__(self, meta: torch.Tensor, read: Any) -> None:
        """Retain only a meta view and a Loader-owned materialization callback."""
        self._meta = meta
        self._read = read

    @classmethod
    def __torch_dispatch__(cls, func: Any, types: Any, args: tuple = (), kwargs: dict | None = None) -> Any:
        """Defer supported view/conversion ops and read before all other operations."""
        kwargs = kwargs or {}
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

            def read_leaf(index: int) -> torch.Tensor:
                """Replay the deferred operation against real checkpoint tensors."""
                real_args, real_kwargs = _materialize((args, kwargs))
                return tree_flatten(func(*real_args, **real_kwargs))[0][index]

            return tree_unflatten(
                [
                    LazyTensor(value, lambda index=index: read_leaf(index))
                    if isinstance(value, torch.Tensor)
                    else value
                    for index, value in enumerate(leaves)
                ],
                spec,
            )
        real_args, real_kwargs = _materialize((args, kwargs))
        return func(*real_args, **real_kwargs)


def _materialize(value: Any) -> Any:
    """Read each lazy input once for one concrete operation, without retaining it."""
    materialized: dict[int, torch.Tensor] = {}

    def read(item: Any) -> Any:
        """Reuse repeated input references only during this operation."""
        if isinstance(item, LazyTensor):
            if id(item) not in materialized:
                materialized[id(item)] = item._read()
            return materialized[id(item)]
        return item

    return tree_map(read, value)


class NativeReader:
    """Own resolved native streams and short-lived file handles until Loader close."""

    def __init__(self, ctx: StartupContext, trap: ReadTrap) -> None:
        """Retain configuration and the existing read trap without opening files."""
        self.ctx = ctx
        self.trap = trap
        self.streams: tuple[ResolvedStream, ...] = ()
        self._closed = False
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
            # The legacy resolver takes the first matching pattern, so resolve each explicit selection separately.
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
    ) -> Mapping[str, str]:
        """Resolve declared and native pipeline streams, checking ordinary mappings."""
        canonical: dict[int, str] = {}
        for path, module in modules.items():
            canonical.setdefault(id(module), path)
        sources_by_name = {
            tensor.name: tensor.source for component in catalog.entries.values() for tensor in component.tensors
        }
        streams = []
        for declaration in declarations.values():
            if declaration.rules is not None:
                raise PreflightError("native reader does not support rule conversion tables")
            binding = canonical[id(declaration.module)]
            own = [self.resolve(binding, source) for source in declaration.sources]
            selected: set[str] = set()
            for stream in own:
                for file in stream.files:
                    for header in file.tensors:
                        if header.name in selected:
                            raise PreflightError(
                                "duplicate selected checkpoint key across sources", where=f"{binding}:{header.name}"
                            )
                        selected.add(header.name)
            if (
                declaration.writer is None
                and not callable(getattr(declaration.module, "load_weights", None))
                and declaration.rules is None
            ):
                prefix = binding + "." if binding else ""
                for tensor_entry in manifest.entries:
                    if sources_by_name.get(tensor_entry.name) == f"declared:{binding}":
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
                    "shard_group": asdict(entry.decl.shard_group) if entry.decl.shard_group is not None else None,
                    "loader_rules_version": 1,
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
        """Yield lazy tensors without retaining a component's payload or open handles."""
        if self._closed:
            raise LifecycleError("native reader is closed")
        for stream in self.streams:
            if stream.binding != binding or stream.pipeline != pipeline:
                continue
            for file in stream.files:
                for header in file.tensors:
                    if self._closed:
                        raise LifecycleError("native reader is closed")
                    meta = torch.empty(header.shape, device="meta", dtype=header.dtype)
                    yield header.name, LazyTensor(meta, lambda file=file, header=header: self._read(file, header))

    def _read(self, file: ResolvedFile, header: TensorHeader) -> torch.Tensor:
        """Materialize one selected tensor inside a scope that ends before model code."""
        if self._closed:
            raise LifecycleError("native reader is closed")
        try:
            stat = Path(file.path).stat()
            if (stat.st_ino, stat.st_mtime_ns, stat.st_size) != file.stamp:
                raise PreflightError("checkpoint file changed after preflight", where=file.path)
            with safetensors.safe_open(file.path, framework="pt", device="cpu") as handle, self.trap.trusted():
                return handle.get_tensor(header.key)
        except PreflightError:
            raise
        except Exception as exc:
            raise PreflightError(f"cannot read checkpoint tensor: {exc}", where=f"{file.path}:{header.key}") from exc

    def close(self) -> None:
        """Invalidate lazy callbacks; every materialization already closes its handle."""
        self._closed = True
        self.streams = ()
        self._resolver = None
