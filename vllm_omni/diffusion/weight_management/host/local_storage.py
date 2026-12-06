# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Anonymous private host mappings with checked write, seal and range lifecycles."""

from __future__ import annotations

import mmap
import os
import struct
import warnings
from collections.abc import Iterable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal

import torch

from ..errors import AllocationError, FinalizeError, LifecycleError, WriteError
from ..observability import record_host_mapping
from .layout import HostLayout, LocalFileLayout, TensorLayout, pack_local_file
from .sysapi import HostMapping

if TYPE_CHECKING:
    from ..loader import FinalManifest
    from ..offload import Unit


@dataclass(frozen=True)
class Mapping:
    """Page-aligned private mapping identity and address bounds."""

    mapping_id: str
    address: int
    length: int
    kind: Literal["private", "shared", "shard"] = "private"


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
        self._maps: list[HostMapping] = []
        self._views: dict[str, torch.Tensor] = {}
        self._ranges: dict[str, MemoryRange] = {}
        self._written: set[str] = set()
        base = None
        views: dict[str, torch.Tensor] = {}
        try:
            for file in layout.local_files:
                length = (file.size + mmap.PAGESIZE - 1) // mmap.PAGESIZE * mmap.PAGESIZE
                base = HostMapping(-1, length)
                self._maps.append(base)
                base[:8] = struct.pack("<Q", len(file.header))
                base[8 : 8 + len(file.header)] = file.header
                views, ranges = mapping_views(file, base, "private")
                self._views.update(views)
                self._ranges.update(ranges)
        except BaseException as exc:
            base = None
            views.clear()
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

    def owned_interval(self, tensor_key: str) -> tuple[int, int] | None:
        """Private storage owns each complete tensor."""
        self.view(tensor_key)
        return None

    def note_written(self, tensor_key: str) -> None:
        """Record a completed Loader write; this does not infer partial write coverage."""
        self.view(tensor_key)
        self._written.add(tensor_key)

    def seal(self, final_manifest: FinalManifest) -> None:
        """Verify all final host metadata and live aliases before publishing ranges."""
        self._require_writable()
        validate_host_names(self._layout, final_manifest)
        self._relayout(final_manifest)
        validate_final(self._layout, final_manifest, self._views, self._written)
        self._sealed = True

    def _relayout(self, manifest: FinalManifest) -> None:
        """Move declared changed-layout replacements into final anonymous storage."""
        old = {tensor.name: tensor for file in self._layout.local_files for tensor in file.tensors}
        final = {entry.name: entry for entry in manifest.entries}
        changed = [
            name
            for name, tensor in old.items()
            if (tensor.shape, tensor.dtype, tensor.stride) != (final[name].shape, final[name].dtype, final[name].stride)
        ]
        if not changed:
            return
        if any(not old[name].replaced_at_finalize for name in changed):
            raise FinalizeError("undeclared host finalization replacement", where=", ".join(changed))
        grouped: dict[str, list[TensorLayout]] = {}
        for name, tensor in old.items():
            entry = final[name]
            if len(entry.shape) != len(entry.stride) or any(x < 0 for x in (*entry.shape, *entry.stride)):
                raise FinalizeError("invalid final host tensor layout", where=name)
            span = (
                0
                if 0 in entry.shape
                else 1 + sum((size - 1) * stride for size, stride in zip(entry.shape, entry.stride))
            )
            tensor = replace(
                tensor,
                shape=entry.shape,
                dtype=entry.dtype,
                stride=entry.stride,
                nbytes=span * entry.dtype.itemsize,
                aliases=entry.aliases,
            )
            grouped.setdefault(f"{tensor.component}/{str(tensor.dtype).removeprefix('torch.')}", []).append(tensor)
        files = tuple(
            pack_local_file(key, tensors, manifest.digest(tensor.name for tensor in tensors))
            for key, tensors in sorted(grouped.items())
        )
        layout = replace(self._layout, local_files=files)
        object.__setattr__(layout, "_bound", True)
        replacement = PrivateHostStorage(layout)
        try:
            replacement.connect_writer()
            with torch.no_grad():
                for name in old:
                    replacement.view(name).copy_(manifest.live(name)[0])
                    replacement.note_written(name)
                for name in old:
                    for alias in (name, *final[name].aliases):
                        for tensor in manifest.live(alias):
                            rebind_to_view(tensor, replacement.view(name), alias)
            self._views.clear()
            self._ranges.clear()
            for mapping in self._maps:
                try:
                    mapping.close()
                except BufferError:
                    pass
            self._layout = layout
            self._maps, replacement._maps = replacement._maps, []
            self._views, replacement._views = replacement._views, {}
            self._ranges, replacement._ranges = replacement._ranges, {}
        finally:
            replacement.close()

    def ranges(self, unit: Unit) -> list[MemoryRange]:
        """Return sorted merged Unit extents without crossing mapping boundaries."""
        self._require_live()
        if not self._sealed:
            raise LifecycleError("host ranges require sealed storage")
        return merged_ranges(self._ranges, unit.tensors)

    def close(self) -> None:
        """Drop local views; live model tensors retain mappings until their own release."""
        if self._closed:
            return
        self._closed = True
        self._views.clear()
        self._ranges.clear()
        self._written.clear()
        for mapping in self._maps:
            try:
                mapping.close()
            except BufferError:
                pass
        self._maps.clear()


def mapping_views(
    file: LocalFileLayout,
    mapping: HostMapping,
    kind: Literal["private", "shared", "shard"],
    *,
    read_only: bool = False,
    names: frozenset[str] | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, MemoryRange]]:
    """Build strided views whose exported memoryview keeps their mapping alive."""
    base = view = None
    views: dict[str, torch.Tensor] = {}
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="The given buffer is not writable")
            base = torch.frombuffer(mapping.buffer, dtype=torch.uint8)
        address = base.data_ptr()
        length = (len(mapping) + mmap.PAGESIZE - 1) // mmap.PAGESIZE * mmap.PAGESIZE
        identity = Mapping(f"{kind}:{file.key}", address, length, kind)
        record_host_mapping(identity)
        views = {}
        ranges = {}
        for tensor in file.tensors:
            if names is not None and tensor.name not in names:
                continue
            if tensor.nbytes:
                view = base[tensor.offset : tensor.offset + tensor.nbytes].view(tensor.dtype)
                view = view.as_strided(tensor.shape, tensor.stride)
            else:
                view = torch.empty_strided(tensor.shape, tensor.stride, dtype=tensor.dtype)
            views[tensor.name] = view
            ranges[tensor.name] = MemoryRange(address + tensor.offset, tensor.nbytes, identity, read_only)
        return views, ranges
    except BaseException:
        base = view = None
        views.clear()
        del mapping
        raise


def validate_final(
    layout: HostLayout, final_manifest: FinalManifest, views: dict[str, torch.Tensor], written: set[str]
) -> None:
    """Check complete writes, final metadata and every canonical/alias binding."""
    declared = {t.name: t for file in layout.local_files for t in file.tensors}
    if written != set(declared):
        raise FinalizeError(f"host tensors not fully written: {sorted(set(declared) - written)}")
    validate_bindings(declared, final_manifest, views)


def validate_host_names(layout: HostLayout, final_manifest: FinalManifest) -> None:
    """Check the complete host partition once before any backend publishes bindings."""
    names = {t.name for file in layout.local_files for t in file.tensors}
    names.update(t.name for component in layout.sharded for t in component.tensors)
    entries = {entry.name: entry for entry in final_manifest.entries}
    if len(entries) != len(final_manifest.entries):
        raise FinalizeError("duplicate final manifest tensor")
    if {entry.name for entry in final_manifest.entries if entry.residency == "host"} != names:
        raise FinalizeError("final host tensor names differ from allocated layout")


def validate_bindings(
    declared: dict[str, TensorLayout], final_manifest: FinalManifest, views: dict[str, torch.Tensor]
) -> None:
    """Check one backend's metadata and canonical/alias live bindings."""
    entries = {entry.name: entry for entry in final_manifest.entries}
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
        view = views[name]
        for alias in (name, *tensor.aliases):
            live = final_manifest.live(alias)
            if not live:
                raise FinalizeError("host live references are empty", where=alias)
            for obj in live:
                if (
                    obj.is_meta != view.is_meta
                    or obj.device.type != view.device.type
                    or obj.dtype != tensor.dtype
                    or tuple(obj.shape) != tensor.shape
                    or tuple(obj.stride()) != tensor.stride
                    or (not obj.is_meta and obj.data_ptr() != view.data_ptr())
                ):
                    raise FinalizeError("host live binding mismatch", where=alias)


def merged_ranges(by_name: dict[str, MemoryRange], names: Iterable[str]) -> list[MemoryRange]:
    """Merge adjacent Unit extents without crossing mapping or access boundaries."""
    try:
        ranges = sorted((by_name[name] for name in names), key=lambda r: r.address)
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
            current = MemoryRange(
                previous.address, previous.length + current.length, previous.mapping, previous.read_only
            )
        merged.append(current)
    return merged


def rebind_to_view(obj: torch.Tensor, target: torch.Tensor, name: str) -> None:
    """Swap backing storage while retaining the live object's class and metadata."""
    try:
        if isinstance(obj, torch.nn.Parameter):
            if type(obj) is torch.nn.Parameter:
                replacement = torch.nn.Parameter(target, requires_grad=obj.requires_grad)
            else:
                replacement = obj.__class__.__new__(obj.__class__, target, requires_grad=obj.requires_grad)
                replacement.requires_grad_(obj.requires_grad)
        else:
            replacement = target.detach() if type(obj) is torch.Tensor else target.as_subclass(type(obj))
            replacement.requires_grad_(obj.requires_grad)
        replacement.__dict__.update(obj.__dict__)
        torch.utils.swap_tensors(obj, replacement)
    except Exception as error:
        raise FinalizeError("host live object cannot be rebound", where=name) from error
