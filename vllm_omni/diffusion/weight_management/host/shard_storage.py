# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Reserve and seal process-local shards with ShardHostStorage.

Page reclamation and final relayout preserve owned intervals; Reader ordering
and device transport remain outside this module.
"""

from __future__ import annotations

import os
from dataclasses import replace
from typing import TYPE_CHECKING

import torch

from ..errors import AllocationError, FinalizeError, LifecycleError, WriteError
from .layout import (
    _PAGE_SIZE,
    HostLayout,
    LocalFileLayout,
    ShardComponentLayout,
    ShardGroupPlacement,
    ShardUnitPlacement,
    TensorLayout,
    _round_page,
    flatten_shard_unit,
)
from .local_storage import Mapping, MemoryRange, mapping_views, rebind_to_view, validate_bindings
from .sysapi import HostMapping, SysApi

if TYPE_CHECKING:
    from ..loader import FinalManifest
    from ..offload import Unit


def _outside_pages(start: int, end: int, group: ShardGroupPlacement) -> list[tuple[int, int]]:
    """Select extent-covering pages without owned bytes in an isolated dtype group."""
    start = start // _PAGE_SIZE * _PAGE_SIZE
    end = _round_page(end)
    if not group.owned_bytes:
        return [(start, end - start)] if end > start else []
    owned_start = group.owned_offset // _PAGE_SIZE * _PAGE_SIZE
    owned_end = _round_page(group.owned_offset + group.owned_bytes)
    return [(a, b - a) for a, b in ((start, min(end, owned_start)), (max(start, owned_end), end)) if b > a]


class ShardHostStorage:
    """Own anonymous component reservations, views and one global thin pending list."""

    def __init__(self, layout: HostLayout, sysapi: SysApi) -> None:
        """Reserve confirmed shard layouts without touching tensor payload pages."""
        if not layout._bound:
            raise LifecycleError("host layout must be bound before allocation")
        self._sysapi = sysapi
        self._transient_bytes = layout.transient_bytes
        self._pid = os.getpid()
        self._closed = self._connected = self._sealed = False
        self._components = {component.component: component for component in layout.sharded}
        self._maps: dict[str, HostMapping] = {}
        self._identities: dict[str, Mapping] = {}
        self._views: dict[str, torch.Tensor] = {}
        self._tensors: dict[str, TensorLayout] = {}
        self._boundaries: dict[str, tuple[str, int, list[tuple[int, int]]]] = {}
        self._notified: set[str] = set()
        self._pending: list[tuple[str, int, int]] = []
        self._pending_bytes = 0
        self._threshold = max(
            (u.layout.nbytes for c in layout.sharded if c.cold_start == "thin" for u in c.units), default=0
        )
        views: dict[str, torch.Tensor] = {}
        try:
            for component in layout.sharded:
                mapping = sysapi.reserve(component.size) if component.size else None
                if mapping is not None:
                    self._maps[component.component] = mapping
                views, identity = self._component_views(component, mapping)
                self._views.update(views)
                if identity is not None:
                    self._identities[component.component] = identity
                self._tensors.update((tensor.name, tensor) for tensor in component.tensors)
                if component.cold_start == "thin":
                    tensors = {tensor.name: tensor for tensor in component.tensors}
                    for unit in component.units:
                        for group in unit.groups:
                            for extent in group.layout.tensors:
                                tensor = tensors[extent.name]
                                overlap = max(
                                    0,
                                    min(tensor.offset + tensor.nbytes, group.owned_offset + group.owned_bytes)
                                    - max(tensor.offset, group.owned_offset),
                                )
                                if 0 < overlap < tensor.nbytes:
                                    intervals = _outside_pages(tensor.offset, tensor.offset + tensor.nbytes, group)
                                    self._boundaries[tensor.name] = (
                                        component.component,
                                        sum(length for _, length in intervals),
                                        intervals,
                                    )
        except BaseException as error:
            views.clear()
            self.close()
            if not isinstance(error, Exception):
                raise
            raise AllocationError("shard reservation allocation failed") from error

    @staticmethod
    def _component_views(
        component: ShardComponentLayout, mapping: HostMapping | None
    ) -> tuple[dict[str, torch.Tensor], Mapping | None]:
        """Build full strided views, replacing thin wholly outside extents with meta."""
        views: dict[str, torch.Tensor] = {}
        identity = None
        if mapping is not None:
            file = LocalFileLayout(component.component, b"", component.tensors, component.size)
            views, ranges = mapping_views(file, mapping, "shard")
            identity = next(iter(ranges.values())).mapping
        real = {
            extent.name
            for unit in component.units
            for group in unit.groups
            for extent in group.layout.tensors
            if max(group.offset + extent.offset, group.owned_offset)
            < min(group.offset + extent.offset + extent.nbytes, group.owned_offset + group.owned_bytes)
        }
        try:
            for tensor in component.tensors:
                if tensor.name not in views or (component.cold_start == "thin" and tensor.name not in real):
                    device = "meta" if component.cold_start == "thin" else "cpu"
                    views[tensor.name] = torch.empty_strided(
                        tensor.shape, tensor.stride, dtype=tensor.dtype, device=device
                    )
        except BaseException:
            views.clear()
            raise
        return views, identity

    def _require_live(self) -> None:
        """Raise LifecycleError after close or across fork, before accessing mappings."""
        if self._closed or self._pid != os.getpid():
            raise LifecycleError("shard storage is closed or belongs to another process")

    def _require_writable(self) -> None:
        """Raise LifecycleError unless this process has connected unsealed storage."""
        self._require_live()
        if not self._connected or self._sealed:
            raise LifecycleError("host writes require connected unsealed storage")

    def connect_writer(self) -> None:
        """Enter the local shard write phase without communication."""
        self._require_live()
        if self._connected:
            raise LifecycleError("host writer already connected")
        self._connected = True

    def view(self, tensor_key: str) -> torch.Tensor:
        """Return a canonical full-span or wholly outside meta target."""
        self._require_writable()
        try:
            return self._views[tensor_key]
        except KeyError as error:
            raise WriteError("unknown shard tensor", where=tensor_key) from error

    def owned_interval(self, tensor_key: str) -> tuple[int, int] | None:
        """Expose authoritative thin ownership before sealing, including empty intervals."""
        self._require_writable()
        try:
            tensor = self._tensors[tensor_key]
        except KeyError as error:
            raise WriteError("unknown shard tensor", where=tensor_key) from error
        component = self._components[tensor.component]
        if component.cold_start != "thin":
            return None
        for unit in component.units:
            for group in unit.groups:
                if any(extent.name == tensor_key for extent in group.layout.tensors):
                    first = max(0, min(tensor.nbytes, group.owned_offset - tensor.offset))
                    last = max(first, min(tensor.nbytes, group.owned_offset + group.owned_bytes - tensor.offset))
                    return first, last
        raise WriteError("shard tensor has no planned interval", where=tensor_key)

    def note_written(self, tensor_key: str) -> None:
        """Credit completion once and reclaim synchronously at threshold.

        Native Loader write coverage limits real sharded destinations in flight
        to two globally; arbitrary callers must enforce that bound themselves.
        """
        self.view(tensor_key)
        if tensor_key in self._notified:
            return
        self._notified.add(tensor_key)
        if tensor_key in self._boundaries:
            component, credit, intervals = self._boundaries[tensor_key]
            self._pending_bytes += credit
            self._pending.extend((component, offset, length) for offset, length in intervals)
            if self._pending_bytes >= self._threshold:
                self._flush()

    def _flush(self) -> None:
        """Discard queued completed pages before allowing the Loader to continue."""
        try:
            for component, offset, length in self._pending:
                self._sysapi.discard(self._maps[component], offset, length)
        except Exception as error:
            self.close()
            raise WriteError("shard page reclamation failed") from error
        self._pending.clear()
        self._pending_bytes = 0

    @staticmethod
    def _relayout(component: ShardComponentLayout, tensors: tuple[TensorLayout, ...]) -> ShardComponentLayout:
        """Repack final layouts with the same flattening and admission limits as planning."""
        by_name = {tensor.name: tensor for tensor in tensors}
        cursor = 0
        units = []
        placed: list[TensorLayout] = []
        for original in component.units:
            names = [tensor.name for group in original.layout.groups for tensor in group.tensors]
            flat = flatten_shard_unit([by_name[name] for name in names], component.group_size)
            groups = []
            for group in flat.groups:
                groups.append(
                    ShardGroupPlacement(
                        group, cursor, cursor + component.group_index * group.segment_bytes, group.segment_bytes
                    )
                )
                placed.extend(replace(by_name[t.name], offset=cursor + t.offset) for t in group.tensors)
                cursor += _round_page(group.padded_bytes)
            unit = ShardUnitPlacement(original.unit_id, flat, tuple(groups))
            old_pages = sum(
                _round_page(g.owned_offset + g.owned_bytes) - g.owned_offset // _PAGE_SIZE * _PAGE_SIZE
                for g in original.groups
                if g.owned_bytes
            )
            new_pages = sum(
                _round_page(g.owned_offset + g.owned_bytes) - g.owned_offset // _PAGE_SIZE * _PAGE_SIZE
                for g in unit.groups
                if g.owned_bytes
            )
            old_slots = sum((g.layout.segment_bytes + 255) // 256 * 256 for g in original.groups)
            new_slots = sum((g.layout.segment_bytes + 255) // 256 * 256 for g in unit.groups)
            if flat.nbytes > original.layout.nbytes or new_pages > old_pages or new_slots > old_slots:
                raise FinalizeError("final shard Unit exceeds admitted bounds", where=original.unit_id)
            units.append(unit)
        if cursor > component.size:
            raise FinalizeError("final shard reservation exceeds admitted bounds", component=component.component)
        return replace(component, units=tuple(units), tensors=tuple(placed), size=cursor)

    def _replace_component(
        self, old: ShardComponentLayout, final: ShardComponentLayout, manifest: FinalManifest
    ) -> None:
        """Copy only owned final intervals, then rebind before releasing the old reservation."""
        mapping = self._sysapi.reserve(final.size) if final.size else None
        views: dict[str, torch.Tensor] = {}
        target = source = source_bytes = None
        try:
            views, identity = self._component_views(final, mapping)
            if mapping is not None:
                target = torch.frombuffer(mapping.buffer, dtype=torch.uint8)
                for unit in final.units:
                    for group in unit.groups:
                        for extent in group.layout.tensors:
                            start = max(group.offset + extent.offset, group.owned_offset)
                            end = min(
                                group.offset + extent.offset + extent.nbytes, group.owned_offset + group.owned_bytes
                            )
                            if end > start:
                                source = manifest.live(extent.name)[0]
                                source_bytes = source.as_strided((extent.nbytes // source.element_size(),), (1,))
                                source_bytes = source_bytes.view(torch.uint8)
                                offset = start - group.offset - extent.offset
                                target[start:end].copy_(source_bytes[offset : offset + end - start])
                target = source = source_bytes = None
            rebound: set[int] = set()
            for tensor in final.tensors:
                for name in (tensor.name, *tensor.aliases):
                    for obj in manifest.live(name):
                        if id(obj) not in rebound:
                            rebind_to_view(obj, views[tensor.name], name)
                            rebound.add(id(obj))
            old_mapping = self._maps.pop(old.component, None)
            self._views.update(views)
            if mapping is not None:
                self._maps[final.component] = mapping
            if identity is not None:
                self._identities[final.component] = identity
            else:
                self._identities.pop(final.component, None)
            self._components[final.component] = final
            self._tensors.update((tensor.name, tensor) for tensor in final.tensors)
            if old_mapping is not None:
                self._sysapi.discard(old_mapping, 0, old.size)
                try:
                    old_mapping.close()
                except BufferError:
                    pass
        except BaseException:
            target = source = source_bytes = None
            views.clear()
            if mapping is not None:
                try:
                    mapping.close()
                except BufferError:
                    pass
            raise

    def seal(self, final_manifest: FinalManifest) -> None:
        """Validate Loader-approved final bindings and retain only owned-covering pages."""
        self._require_writable()
        try:
            entries = {entry.name: entry for entry in final_manifest.entries}
            for component in tuple(self._components.values()):
                final_tensors = []
                changed = False
                for tensor in component.tensors:
                    entry = entries.get(tensor.name)
                    if entry is None:
                        raise FinalizeError("shard tensor missing from final manifest", where=tensor.name)
                    metadata = (entry.shape, entry.dtype, entry.stride)
                    if metadata != (tensor.shape, tensor.dtype, tensor.stride):
                        if component.cold_start != "full_then_trim" or not tensor.replaced_at_finalize:
                            raise FinalizeError("undeclared shard replacement", where=tensor.name)
                        if len(entry.shape) != len(entry.stride) or any(x < 0 for x in (*entry.shape, *entry.stride)):
                            raise FinalizeError("invalid final shard shape/stride", where=tensor.name)
                        span = (
                            0 if 0 in entry.shape else 1 + sum((s - 1) * d for s, d in zip(entry.shape, entry.stride))
                        )
                        nbytes = span * entry.dtype.itemsize
                        if nbytes > self._transient_bytes:
                            raise FinalizeError(
                                "final shard tensor exceeds admitted transient bytes", where=tensor.name
                            )
                        tensor = replace(
                            tensor, shape=entry.shape, dtype=entry.dtype, stride=entry.stride, nbytes=nbytes
                        )
                        changed = True
                    final_tensors.append(tensor)
                if changed:
                    final = self._relayout(component, tuple(final_tensors))
                    live = {t.name: final_manifest.live(t.name)[0] for t in final.tensors}
                    validate_bindings({t.name: t for t in final.tensors}, final_manifest, live)
                    self._replace_component(component, final, final_manifest)
            validate_bindings(self._tensors, final_manifest, self._views)
            self._flush()
            for component in self._components.values():
                for unit in component.units:
                    for group in unit.groups:
                        for offset, length in _outside_pages(
                            group.offset, group.offset + _round_page(group.layout.padded_bytes), group
                        ):
                            self._sysapi.discard(self._maps[component.component], offset, length)
            self._sealed = True
        except Exception as error:
            self.close()
            if isinstance(error, FinalizeError):
                raise
            raise FinalizeError("shard host sealing failed") from error

    def ranges(self, unit: Unit) -> list[MemoryRange]:
        """Expose exactly each planned Unit's owned dtype-group interval in flatten order."""
        self._require_live()
        if not self._sealed:
            raise LifecycleError("host ranges require sealed storage")
        names = tuple(unit.tensors)
        for component in self._components.values():
            for planned in component.units:
                expected = {t.name for group in planned.layout.groups for t in group.tensors}
                if unit.unit_id == planned.unit_id and len(names) == len(expected) and set(names) == expected:
                    identity = self._identities.get(component.component)
                    return [
                        MemoryRange(identity.address + group.owned_offset, group.owned_bytes, identity)
                        for group in planned.groups
                        if identity is not None and group.owned_bytes
                    ]
        raise LifecycleError("Unit differs from planned shard partition")

    def close(self) -> None:
        """Drop local reservation owners; live tensor exporters keep their bytes mapped."""
        if self._closed:
            return
        self._closed = True
        if self._pid != os.getpid():
            return
        self._views.clear()
        self._pending.clear()
        self._pending_bytes = 0
        self._boundaries.clear()
        self._notified.clear()
        self._identities.clear()
        for mapping in self._maps.values():
            try:
                mapping.close()
            except BufferError:
                pass
        self._maps.clear()
