# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Anonymous private host mappings with checked write, seal and range lifecycles."""

from __future__ import annotations

import ctypes
import mmap
import os
import struct
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import torch

from ..errors import AllocationError, FinalizeError, LifecycleError, WriteError
from .layout import HostLayout

if TYPE_CHECKING:
    from ..loader import FinalManifest
    from ..offload import Unit


@dataclass(frozen=True)
class Mapping:
    """Page-aligned private mapping identity and address bounds."""

    mapping_id: str
    address: int
    length: int
    kind: Literal["private"] = "private"


@dataclass(frozen=True)
class MemoryRange:
    """A sealed Unit's byte interval within one mapping."""

    address: int
    length: int
    mapping: Mapping
    read_only: bool = False


class PrivateHostStorage:
    """Own writable CPU weights until runtime drops its last live tensor binding."""

    def __init__(self, layout: HostLayout) -> None:
        """Allocate a confirmed layout; unwind partial mappings on any failure."""
        if not layout._bound:
            raise LifecycleError("host layout must be bound before allocation")
        self._layout = layout
        self._pid = os.getpid()
        self._closed = False
        self._connected = False
        self._sealed = False
        self._maps: list[mmap.mmap] = []
        self._views: dict[str, torch.Tensor] = {}
        self._ranges: dict[str, MemoryRange] = {}
        self._written: set[str] = set()
        base = flat = view = None
        try:
            for file in layout.local_files:
                length = (file.size + mmap.PAGESIZE - 1) // mmap.PAGESIZE * mmap.PAGESIZE
                base = mmap.mmap(-1, length, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
                self._maps.append(base)
                base.madvise(mmap.MADV_DONTFORK)
                base[:8] = struct.pack("<Q", len(file.header))
                base[8 : 8 + len(file.header)] = file.header
                address = ctypes.addressof(ctypes.c_char.from_buffer(base))
                mapping = Mapping(f"private:{file.key}", address, length)
                for tensor in file.tensors:
                    if tensor.nbytes:
                        flat = torch.frombuffer(
                            base, dtype=tensor.dtype, count=tensor.nbytes // tensor.dtype.itemsize, offset=tensor.offset
                        )
                        view = flat.as_strided(tensor.shape, tensor.stride)
                    else:
                        view = torch.empty_strided(tensor.shape, tensor.stride, dtype=tensor.dtype)
                    self._views[tensor.name] = view
                    self._ranges[tensor.name] = MemoryRange(address + tensor.offset, tensor.nbytes, mapping)
        except BaseException as exc:
            base = flat = view = None
            self.close()
            if not isinstance(exc, Exception):
                raise
            raise AllocationError("private host mapping allocation failed") from exc

    def _require_live(self) -> None:
        """Reject use after close or across fork, where DONTFORK mappings are absent."""
        if self._closed or self._pid != os.getpid():
            raise LifecycleError("private host storage is closed or belongs to another process")

    def _require_writable(self) -> None:
        """Require writer connection and the unsealed write phase."""
        self._require_live()
        if not self._connected or self._sealed:
            raise LifecycleError("host writes require a connected, unsealed storage")

    def connect_writer(self) -> None:
        """Enter the private write phase without sockets or collective operations."""
        self._require_live()
        if self._connected:
            raise LifecycleError("host writer already connected")
        self._connected = True

    def view(self, tensor_key: str) -> torch.Tensor:
        """Return one canonical writable view, failing on unknown names or phase."""
        self._require_writable()
        try:
            return self._views[tensor_key]
        except KeyError as exc:
            raise WriteError("unknown host tensor", where=tensor_key) from exc

    def note_written(self, tensor_key: str) -> None:
        """Record a completed Loader write; this does not infer partial write coverage."""
        self.view(tensor_key)
        self._written.add(tensor_key)

    def seal(self, final_manifest: FinalManifest) -> None:
        """Verify all final host metadata and live aliases before publishing ranges."""
        self._require_writable()
        entries = {entry.name: entry for entry in final_manifest.entries}
        if len(entries) != len(final_manifest.entries):
            raise FinalizeError("duplicate final manifest tensor")
        declared = {t.name: t for file in self._layout.local_files for t in file.tensors}
        if {entry.name for entry in final_manifest.entries if entry.residency == "host"} != set(declared):
            raise FinalizeError("final host tensor names differ from allocated layout")
        if self._written != set(declared):
            raise FinalizeError(f"host tensors not fully written: {sorted(set(declared) - self._written)}")
        for name, tensor in declared.items():
            entry = entries.get(name)
            if entry is None:
                raise FinalizeError("host tensor missing from final manifest", where=name)
            expected = {
                "component": tensor.component,
                "shape": tensor.shape,
                "dtype": tensor.dtype,
                "stride": tensor.stride,
                "aliases": tensor.aliases,
                "residency": "host",
                "storage_key": name,
            }
            for field, value in expected.items():
                if getattr(entry, field) != value:
                    raise FinalizeError(f"host final {field} mismatch", where=name)
            view = self._views[name]
            for alias in (name, *tensor.aliases):
                live = final_manifest.live(alias)
                if not live:
                    raise FinalizeError("host live references are empty", where=alias)
                for obj in live:
                    if (
                        obj.is_meta
                        or obj.device.type != "cpu"
                        or obj.dtype != tensor.dtype
                        or tuple(obj.shape) != tensor.shape
                        or tuple(obj.stride()) != tensor.stride
                        or obj.data_ptr() != view.data_ptr()
                    ):
                        raise FinalizeError("host live binding mismatch", where=alias)
        self._sealed = True

    def ranges(self, unit: Unit) -> list[MemoryRange]:
        """Return sorted merged Unit extents without crossing mapping boundaries."""
        self._require_live()
        if not self._sealed:
            raise LifecycleError("host ranges require sealed storage")
        try:
            ranges = sorted((self._ranges[name] for name in unit.tensors), key=lambda r: r.address)
        except KeyError as exc:
            raise LifecycleError("Unit contains an unknown host tensor", where=str(exc)) from exc
        merged: list[MemoryRange] = []
        for current in ranges:
            if not current.length:
                continue
            if (
                merged
                and merged[-1].mapping == current.mapping
                and merged[-1].address + merged[-1].length == current.address
            ):
                previous = merged.pop()
                current = MemoryRange(previous.address, previous.length + current.length, previous.mapping)
            merged.append(current)
        return merged

    def close(self) -> None:
        """Drop local views; live model tensors retain mappings until their own release."""
        if self._closed:
            return
        self._closed = True
        self._views.clear()
        self._ranges.clear()
        self._written.clear()
        self._maps.clear()
