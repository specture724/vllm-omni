# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Deterministic private host layouts and picklable capacity demand."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol

import torch

from ..errors import LifecycleError, PreflightError

if TYPE_CHECKING:
    from ..interfaces import AllGatherGroups
    from ..loader import ExpectedManifest


class HostUnitRequest(Protocol):
    """Canonical local tensor partition supplied by the Offloader."""

    @property
    def unit_id(self) -> str:
        """Return the stable Unit identity."""
        ...

    @property
    def component(self) -> str:
        """Return the owning component."""
        ...

    @property
    def backend(self) -> str:
        """Return the requested local or sharded backend."""
        ...

    @property
    def tensors(self) -> tuple[str, ...]:
        """Return canonical tensor names in this Unit."""
        ...


class HostRequest(Protocol):
    """Host allocations and bounded transient demand of a placement plan."""

    @property
    def units(self) -> Sequence[HostUnitRequest]:
        """Return host partitions in plan order."""
        ...

    @property
    def sharded(self) -> Mapping[str, object]:
        """Return any host-sharded component requests."""
        ...

    @property
    def staging_bytes(self) -> int:
        """Return bounded transfer staging demand."""
        ...

    @property
    def transient_bytes(self) -> int:
        """Return the write-time host transient bound."""
        ...

    @property
    def shapes_final(self) -> bool:
        """Return whether preflight describes final tensor layouts."""
        ...


@dataclass(frozen=True)
class HostDemand:
    """Per-rank committed and transient bytes exchanged before allocation."""

    local_bytes: int
    shard_bytes: int
    cold_extra_bytes: int
    staging_bytes: int
    transient_bytes: int


@dataclass(frozen=True)
class TensorLayout:
    """One canonical tensor extent relative to its private mapping."""

    name: str
    component: str
    shape: tuple[int, ...]
    dtype: torch.dtype
    stride: tuple[int, ...]
    nbytes: int
    aliases: tuple[str, ...]
    offset: int
    replaced_at_finalize: bool


@dataclass(frozen=True)
class LocalFileLayout:
    """A component/dtype mapping with a fixed safetensors-compatible header."""

    key: str
    header: bytes
    tensors: tuple[TensorLayout, ...]
    size: int


@dataclass(frozen=True)
class HostLayout:
    """Pure layout snapshot, confirmed once before private allocation."""

    plan_fingerprint: str
    local_files: tuple[LocalFileLayout, ...]
    staging_bytes: int
    transient_bytes: int
    shareable: bool = False
    not_shareable_reason: str = "basic profile uses private host storage"
    sharded: tuple[()] = ()
    _bound: bool = field(default=False, init=False, repr=False)

    def demand(self) -> HostDemand:
        """Return picklable capacity terms without reading machine state."""
        return HostDemand(sum(file.size for file in self.local_files), 0, 0, self.staging_bytes, self.transient_bytes)

    def bind_groups(self, groups: AllGatherGroups) -> None:
        """Confirm a private layout once; no collective groups are required."""
        if self._bound:
            raise LifecycleError("host layout groups already bound")
        object.__setattr__(self, "_bound", True)


_DTYPES = {
    torch.bfloat16: "BF16",
    torch.float16: "F16",
    torch.float32: "F32",
    torch.float64: "F64",
    torch.int8: "I8",
    torch.uint8: "U8",
    torch.int16: "I16",
    torch.int32: "I32",
    torch.int64: "I64",
    torch.bool: "BOOL",
    torch.float8_e4m3fn: "F8_E4M3",
    torch.float8_e5m2: "F8_E5M2",
}


def _json(value: object) -> bytes:
    """Encode canonical layout metadata independent of insertion order."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()


def build_layout(request: HostRequest, expected: ExpectedManifest) -> HostLayout:
    """Validate local requests and pack exact extents; reject unsupported shards."""
    if request.sharded or any(unit.backend != "local" for unit in request.units):
        raise PreflightError("basic host profile supports only rank-local Units")
    entries = {entry.name: entry for entry in expected.entries}
    if len(entries) != len(expected.entries):
        raise PreflightError("duplicate expected manifest tensor")
    aliases: set[str] = set(entries)
    for entry in expected.entries:
        for alias in entry.aliases:
            if alias in aliases:
                raise PreflightError("duplicate manifest alias", where=alias)
            aliases.add(alias)
    grouped: dict[str, list[TensorLayout]] = {}
    selected: set[str] = set()
    for unit in request.units:
        for name in unit.tensors:
            if name in selected or name not in entries:
                raise PreflightError("missing or multiply requested host tensor", where=name)
            selected.add(name)
            entry = entries[name]
            if entry.component != unit.component:
                raise PreflightError("host Unit component mismatch", where=name)
            if entry.replaced_at_finalize:
                raise PreflightError("basic private profile requires final tensor shapes and dtypes", where=name)
            if len(entry.shape) != len(entry.stride) or any(x < 0 for x in (*entry.shape, *entry.stride)):
                raise PreflightError("invalid host shape/stride", where=name)
            span = 0 if 0 in entry.shape else (1 + sum((s - 1) * d for s, d in zip(entry.shape, entry.stride)))
            if entry.dtype not in _DTYPES or entry.nbytes != span * entry.dtype.itemsize:
                raise PreflightError("invalid host dtype or storage extent", where=name)
            key = f"{entry.component}/{str(entry.dtype).removeprefix('torch.')}"
            grouped.setdefault(key, []).append(
                TensorLayout(
                    entry.name,
                    entry.component,
                    entry.shape,
                    entry.dtype,
                    entry.stride,
                    entry.nbytes,
                    entry.aliases,
                    0,
                    entry.replaced_at_finalize,
                )
            )
    files = []
    fingerprint = []
    for key, tensors in sorted(grouped.items()):
        tensors.sort(key=lambda tensor: tensor.name)
        cursor = 0
        header: dict[str, object] = {}
        for tensor in tensors:
            header[tensor.name] = {
                "dtype": _DTYPES[tensor.dtype],
                "shape": tensor.shape,
                "data_offsets": (cursor, cursor + tensor.nbytes),
            }
            cursor += tensor.nbytes
        header["__metadata__"] = {
            "format": "vllm-omni-hwm",
            "version": "1",
            "component": tensors[0].component,
            "dtype": str(tensors[0].dtype),
            "expected_digest": expected.digest(t.name for t in tensors),
            "aliases": _json({t.name: t.aliases for t in tensors if t.aliases}).decode(),
            "strides": _json({t.name: t.stride for t in tensors}).decode(),
        }
        raw = _json(header)
        raw += b" " * (-len(raw) % 8)
        data_start = 8 + len(raw)
        packed = []
        cursor = data_start
        for tensor in tensors:
            packed.append(
                TensorLayout(
                    tensor.name,
                    tensor.component,
                    tensor.shape,
                    tensor.dtype,
                    tensor.stride,
                    tensor.nbytes,
                    tensor.aliases,
                    cursor,
                    tensor.replaced_at_finalize,
                )
            )
            cursor += tensor.nbytes
        files.append(LocalFileLayout(key, raw, tuple(packed), cursor))
        fingerprint.append((key, raw.decode(), [(t.name, t.offset, t.nbytes) for t in packed]))
    digest = hashlib.blake2b(_json(fingerprint), digest_size=16).hexdigest() + "/private" if files else ""
    staging = max(request.staging_bytes, 512 * 1024**2) if files else 0
    transient = max(request.transient_bytes, max((t.nbytes for f in files for t in f.tensors), default=0))
    return HostLayout(digest, tuple(files), staging, transient)
