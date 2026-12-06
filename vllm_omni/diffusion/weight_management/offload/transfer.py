# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Fixed Unit records, ring resources and bounded host copies owned by UnitTransfer."""

from __future__ import annotations

import ctypes
import hashlib
import logging
import weakref
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from functools import partial
from typing import TYPE_CHECKING

import torch

from vllm_omni.diffusion.weight_management.errors import CommitError, LifecycleError, RuntimeFault
from vllm_omni.diffusion.weight_management.interfaces import StartupContext
from vllm_omni.diffusion.weight_management.offload.layout import plan_rings
from vllm_omni.diffusion.weight_management.offload.plan import (
    PlacementPlan,
    TensorExtent,
    Transport,
    Trigger,
    Unit,
    unit_layout,
)
from vllm_omni.diffusion.weight_management.offload.registration import validate_ranges
from vllm_omni.diffusion.weight_management.startup import ResourceKind, ResourceLedger, fail_weight_runtime
from vllm_omni.platforms import current_omni_platform

if TYPE_CHECKING:
    from vllm_omni.diffusion.weight_management.components import TensorDecl
    from vllm_omni.diffusion.weight_management.host.local_storage import MemoryRange

logger = logging.getLogger(__name__)


@dataclass
class _Stage:
    """One reusable CPU chunk and the completion event protecting its contents."""

    buffer: torch.Tensor | None = None
    event: torch.Event | None = None

    def wait(self) -> None:
        """Wait before CPU overwrite and release the completed event reference."""
        event, self.event = self.event, None
        try:
            if event is not None:
                event.synchronize()
        finally:
            event = None

    def close(self) -> None:
        """Drain the chunk before dropping its pinned allocation, even on failure."""
        try:
            self.wait()
        finally:
            self.buffer = None


@dataclass
class _Binding:
    """Independent host storage plus the stable canonical/alias tensor objects."""

    source: torch.Tensor | None
    targets: tuple[torch.Tensor, ...]
    placeholder: torch.Tensor

    def empty(self) -> None:
        """Detach every live alias from device or host storage without replacement."""
        for target in self.targets:
            if target.is_meta:
                replacement = (
                    target.__class__.__new__(target.__class__, self.placeholder, requires_grad=target.requires_grad)
                    if isinstance(target, torch.nn.Parameter)
                    else self.placeholder.detach().requires_grad_(target.requires_grad)
                )
                replacement.__dict__.update(target.__dict__)
                torch.utils.swap_tensors(target, replacement)
            else:
                target.data = self.placeholder

    def close(self) -> None:
        """Detach live aliases before dropping this Unit's final host view."""
        try:
            self.empty()
        finally:
            self.source = None
            self.targets = ()


@dataclass(frozen=True)
class ShardGroup:
    """One flattened dtype group's offsets in assembled weights and shard slots."""

    dtype: torch.dtype
    segment_bytes: int
    assembled_offset: int
    padded_bytes: int
    slot_offset: int


@dataclass
class RingResources:
    """One Transport's fixed backing, copy stream and two position event pairs."""

    buffer: torch.Tensor | None = None
    copy_stream: torch.Stream | None = None
    ready: tuple[torch.Event, ...] = ()
    done: tuple[torch.Event, ...] = ()


@dataclass
class ShardSlot:
    """One fixed shard input protected by H2D and assembly completion events."""

    buffer: torch.Tensor | None = None
    h2d: torch.Event | None = None
    assembled: torch.Event | None = None


@dataclass
class UnitRecord:
    """Final Unit layout, sources and fixed or use-triggered device views.

    Positions and assembled views follow HEAD/TAIL order; shard views follow slot
    order. Sources follow final layout for rank-local Units and positive dtype
    groups for AllGather. Sources remain owned until placeholder cleanup.
    """

    unit: Unit
    layout: tuple[tuple[TensorExtent, int], ...]
    buffer: torch.Tensor | None = None
    views: dict[str, torch.Tensor] = field(default_factory=dict)
    positions: tuple[dict[str, torch.Tensor], ...] = ()
    groups: tuple[ShardGroup, ...] = ()
    sources: tuple[torch.Tensor, ...] = ()
    shard_views: tuple[tuple[torch.Tensor, ...], ...] = ()
    assembled_views: tuple[tuple[torch.Tensor, ...], ...] = ()
    order: torch.Tensor | None = None

    def close(self) -> None:
        """Release retained typed views before their backing allocation."""
        self.views.clear()
        self.positions = ()
        self.shard_views = ()
        self.assembled_views = ()
        self.buffer = None


class UnitTransfer:
    """Own fixed ring/shard resources and shared staging without host writeback."""

    def __init__(
        self,
        ctx: StartupContext,
        plan: PlacementPlan,
        *,
        ledger: ResourceLedger | None = None,
    ) -> None:
        """Create the resource owner; ordered preparation phases acquire allocations."""
        self._ctx = ctx
        self._plan = plan
        self._owns_ledger = ledger is None
        self._ledger = ResourceLedger() if ledger is None else ledger
        self._closed = False
        self._bound = False
        self._registered_units: frozenset[str] = frozenset()
        self._position = 0
        self._staging: list[_Stage] = []
        self._bindings: dict[str, _Binding] = {}
        self._units: dict[str, UnitRecord] = {}
        self._rings: dict[Transport, RingResources] = {}
        self.shard_slots: list[ShardSlot] = []
        self.order_receives: dict[str, torch.Tensor] = {}
        self.assembly_stream: torch.Stream | None = None
        self._placeholders: dict[torch.dtype, torch.Tensor] = {}
        self._device_tensors: list[weakref.ReferenceType[torch.Tensor]] = []
        self.collective_count = 0
        self.unsafe_assembly = False
        self._last_assembly: torch.Event | None = None
        self._shard_position = 0
        self._shard_used = [False, False]
        self._ledger.register(self, ResourceKind.INFLIGHT, self.drain)
        self._ledger.register(self._units, ResourceKind.PLACEHOLDER, self._clear)

    def memory_resources(self) -> tuple[int, dict[str, int]]:
        """Return fixed allocation sizes without entering execution or synchronizing."""

        def size(tensor: torch.Tensor | None) -> int:
            return 0 if tensor is None else tensor.numel() * tensor.element_size()

        return sum(size(stage.buffer) for stage in self._staging), {
            "ring_rank_local": size(self._rings[Transport.RANK_LOCAL].buffer)
            if Transport.RANK_LOCAL in self._rings
            else 0,
            "ring_allgather": size(self._rings[Transport.ALLGATHER].buffer)
            if Transport.ALLGATHER in self._rings
            else 0,
            "shard": sum(size(slot.buffer) for slot in self.shard_slots),
        }

    def prepare_fixed(self) -> None:
        """Acquire present Transport rings, shard slots and order receives in slots()."""
        ctx, plan = self._ctx, self._plan
        with (
            torch.inference_mode(False),
            torch.enable_grad(),
            (
                ctx.memory_pools.slots()
                if plan.rings or any(unit.transport is Transport.ALLGATHER for unit in plan.units.values())
                else nullcontext()
            ),
        ):
            for transport, ring in plan.rings.items():
                resources = RingResources()
                self._rings[transport] = resources
                self._allocate(resources, "buffer", ring.buffer_bytes)
            shard_size = max((self._layout(unit)[2] for unit in plan.units.values()), default=0)
            if any(unit.transport is Transport.ALLGATHER for unit in plan.units.values()):
                for _ in range(2):
                    slot = ShardSlot()
                    self.shard_slots.append(slot)
                    self._allocate(slot, "buffer", shard_size)
                for component in plan.components.values():
                    if component.group_size is not None:
                        tensor = torch.empty(component.group_size, dtype=torch.int64, device=ctx.device)
                        self.order_receives[component.name] = tensor
                        self._ledger.register(
                            tensor,
                            ResourceKind.DEVICE,
                            partial(self.order_receives.pop, component.name, None),
                        )

    def prepare_copies(self, *, staging: bool) -> None:
        """Create streams/events and planned staging after overlays are allocated."""
        self._require_live()
        for resources in self._rings.values():
            self._stream(resources, "copy_stream")
            self._events(resources, "ready", 2)
            self._events(resources, "done", 2)
        if self.shard_slots:
            self._stream(self, "assembly_stream")
            if Transport.ALLGATHER not in self._rings:
                resources = RingResources()
                self._rings[Transport.ALLGATHER] = resources
                self._stream(resources, "copy_stream")
            for slot in self.shard_slots:
                self._events(slot, "h2d", 1)
                self._events(slot, "assembled", 1)
        if staging:
            self.ensure_staging()

    def prepare_views(self) -> None:
        """Create normal typed views/placeholders and weights-pool order tensors.

        Call after unsourced buffers move, outside inference/no-grad modes.
        Fixed slots must already exist. Allocation failures remain ledger-owned.
        """
        self._require_live()
        ctx, plan = self._ctx, self._plan
        with torch.inference_mode(False), torch.enable_grad():
            for unit in plan.units.values():
                layout, size, _, groups = self._layout(unit)
                if size != unit.device_bytes:
                    raise LifecycleError("Unit layout differs from its admitted allocation", where=unit.unit_id)
                state = UnitRecord(unit, layout, groups=groups)
                self._units[unit.unit_id] = state
                self._ledger.register(state, ResourceKind.DEVICE, state.close)
                self._views(state)
                for extent, _ in layout:
                    if extent.dtype not in self._placeholders:
                        placeholder = torch.empty(0, dtype=extent.dtype, device=ctx.device)
                        self._placeholders[extent.dtype] = placeholder
                        self._ledger.register(
                            placeholder,
                            ResourceKind.PLACEHOLDER,
                            partial(self._placeholders.pop, extent.dtype, None),
                        )
            identities: dict[int, str] = {}
            with ctx.memory_pools.weights() if self.shard_slots else nullcontext():
                for state in self._units.values():
                    if state.unit.transport is Transport.ALLGATHER:
                        identity = int.from_bytes(
                            hashlib.blake2b(state.unit.unit_id.encode(), digest_size=8).digest(), "little", signed=True
                        )
                        if identity in identities:
                            raise LifecycleError(
                                f"AllGather Unit identity collision with {identities[identity]}",
                                where=state.unit.unit_id,
                            )
                        identities[identity] = state.unit.unit_id
                        state.order = torch.tensor([identity], dtype=torch.int64, device=ctx.device)
                        self._ledger.register(state.order, ResourceKind.DEVICE, partial(setattr, state, "order", None))

    def track_device_tensors(self, tensors: Iterable[torch.Tensor]) -> None:
        """Observe permanent bindings without retaining model graphs or host mappings."""
        self._device_tensors.extend(weakref.ref(tensor) for tensor in tensors)

    def quarantine(self, reason: str) -> None:
        """Keep every possible device target before ledger callbacks detach its views."""
        if self.unsafe_assembly:
            return
        self.unsafe_assembly = True
        tensors = [tensor for ref in self._device_tensors if (tensor := ref()) is not None]
        tensors.extend(value for resources in self._rings.values() if (value := resources.buffer) is not None)
        tensors.extend(value for slot in self.shard_slots if (value := slot.buffer) is not None)
        tensors.extend(self.order_receives.values())
        tensors.extend(
            value for state in self._units.values() for value in (state.buffer, state.order) if value is not None
        )
        owners: list[object] = [tensor.untyped_storage() for tensor in tensors if tensor.device == self._ctx.device]
        owners.append(self._ctx.memory_pools)
        owners.extend(getattr(self._ctx.memory_pools, "_native_pool_owners", ()))
        for resources in self._rings.values():
            owners.extend((resources.copy_stream, *resources.ready, *resources.done))
        for slot in self.shard_slots:
            owners.extend((slot.h2d, slot.assembled))
        owners.extend((self.assembly_stream, self._last_assembly))
        owners.extend(
            self._plan.group(name) for name, item in self._plan.components.items() if item.group_size is not None
        )
        fail_weight_runtime(reason, tuple(owners))

    def prepare_failure(self, reason: str) -> None:
        """Classify incomplete assembly without waiting on a potentially stuck collective."""
        if self.collective_count and not self.unsafe_assembly:
            try:
                complete = self._last_assembly is not None and self._last_assembly.query()
            except BaseException:
                self.quarantine(reason)
                raise
            if not complete:
                self.quarantine(reason)

    def finish_assembly(self) -> None:
        """Surface asynchronous collective assertions before an execution returns outputs."""
        if self._last_assembly is not None:
            try:
                self._last_assembly.synchronize()
            except BaseException as exc:
                self.quarantine(str(exc))
                raise

    def gather_into(self, unit_id: str, position: int, *, wait_done: bool) -> None:
        """Assemble one Unit from alternating H2D slots on the ordered assembly stream."""
        state = self._unit(unit_id)
        resources = self._rings[Transport.ALLGATHER]
        stream = self.assembly_stream
        assert stream is not None and resources.copy_stream is not None and state.order is not None
        slot_index = self._shard_position
        slot = self.shard_slots[slot_index]
        assert slot.buffer is not None and slot.h2d is not None and slot.assembled is not None
        if self._shard_used[slot_index]:
            try:
                slot.assembled.synchronize()
            except BaseException as exc:
                self.quarantine(str(exc))
                raise
        self._shard_position = 1 - slot_index
        self.copy_into(unit_id, slot.buffer, stream=resources.copy_stream)
        slot.h2d.record(resources.copy_stream)
        group = self._plan.group(state.unit.component)
        receive = self.order_receives[state.unit.component]
        try:
            stream.wait_event(slot.h2d)
            if wait_done:
                stream.wait_event(resources.done[position])
            with current_omni_platform.stream(stream):
                if self._ctx.faults is not None:
                    self._ctx.faults.hit("offload_runtime_gather", self._ctx.rank)
                self.collective_count += 1
                self._last_assembly = None
                torch.distributed.all_gather_into_tensor(receive, state.order, group=group)
                torch._assert_async((receive == state.order).all(), "AllGather Unit order mismatch")
                for source, destination in zip(state.shard_views[slot_index], state.assembled_views[position]):
                    if source.numel():
                        torch.distributed.all_gather_into_tensor(destination, source, group=group)
                resources.ready[position].record(stream)
                slot.assembled.record(stream)
                self._last_assembly = slot.assembled
                self._shard_used[slot_index] = True
        except BaseException as exc:
            if self._last_assembly is None and self.collective_count:
                self.quarantine(str(exc))
            raise

    def _allocate(self, owner: RingResources | ShardSlot, field: str, size: int) -> None:
        """Allocate one fixed uint8 slot and register its single release callback."""
        if self._ctx.faults is not None:
            self._ctx.faults.hit("offload_prepare_slots", self._ctx.rank)
        tensor = torch.empty(size, dtype=torch.uint8, device=self._ctx.device)
        setattr(owner, field, tensor)
        self._ledger.register(tensor, ResourceKind.DEVICE, lambda: setattr(owner, field, None))

    def _stream(self, owner: RingResources | UnitTransfer, field: str) -> None:
        """Create one platform stream and keep its lifetime in the resource ledger."""
        stream = current_omni_platform.Stream()
        setattr(owner, field, stream)
        self._ledger.register(stream, ResourceKind.DEVICE, lambda: setattr(owner, field, None))

    def _events(self, owner: RingResources | ShardSlot, field: str, count: int) -> None:
        """Create an owned event group, releasing partial groups on preparation failure."""
        events: list[torch.Event] = []

        def close() -> None:
            """Release even an incompletely constructed event group exactly once."""
            setattr(owner, field, () if count == 2 else None)
            events.clear()

        self._ledger.register(events, ResourceKind.DEVICE, close)
        for _ in range(count):
            events.append(current_omni_platform.Event())
        setattr(owner, field, tuple(events) if count == 2 else events[0])

    def _layout(
        self, unit: Unit, tensors: Mapping[str, TensorDecl] | None = None
    ) -> tuple[tuple[tuple[TensorExtent, int], ...], int, int, tuple[ShardGroup, ...]]:
        """Build one rank-local or shared flattened AllGather layout from metadata."""
        source = self._plan._tensors if tensors is None else tensors
        layout, size = unit_layout([source[name] for name in unit.tensors])
        if unit.transport is Transport.RANK_LOCAL:
            return layout, size, 0, ()
        from vllm_omni.diffusion.weight_management.host.layout import flatten_shard_unit

        component = self._plan.components[unit.component]
        assert component.group_size is not None
        flat = flatten_shard_unit([extent for extent, _ in layout], component.group_size)
        extents = {extent.name: extent for extent, _ in layout}
        assembled = slot = 0
        result: list[tuple[TensorExtent, int]] = []
        groups = []
        for group in flat.groups:
            groups.append(ShardGroup(group.dtype, group.segment_bytes, assembled, group.padded_bytes, slot))
            result.extend((extents[tensor.name], assembled + tensor.offset) for tensor in group.tensors)
            assembled += (group.padded_bytes + 255) // 256 * 256
            slot += (group.segment_bytes + 255) // 256 * 256
        return tuple(result), assembled, slot, tuple(groups)

    def _views(self, state: UnitRecord) -> None:
        """Build both ring positions without allocating per-Unit device storage."""
        state.shard_views = (
            tuple(
                tuple(slot.buffer.narrow(0, group.slot_offset, group.segment_bytes) for group in state.groups)
                for slot in self.shard_slots
                if slot.buffer is not None
            )
            if state.groups
            else ()
        )
        if state.unit.trigger is not Trigger.RING:
            return
        buffer = self._rings[state.unit.transport].buffer
        assert buffer is not None
        starts = (0, buffer.numel() - state.unit.device_bytes)
        state.assembled_views = (
            tuple(
                tuple(buffer.narrow(0, start + group.assembled_offset, group.padded_bytes) for group in state.groups)
                for start in starts
            )
            if state.groups
            else ()
        )
        state.positions = tuple(
            {
                extent.name: buffer.narrow(0, start + offset, extent.nbytes)
                .view(extent.dtype)
                .as_strided(extent.shape, extent.stride)
                for extent, offset in state.layout
            }
            for start in starts
        )

    def rebuild(self, tensors: Mapping[str, TensorDecl]) -> None:
        """Validate final admission, then rebuild views using the original fixed addresses.

        Raises CommitError before replacing records when rings, shards or service
        use exceed preparation's admission.
        """
        layouts = {key: self._layout(state.unit, tensors) for key, state in self._units.items()}
        units = {
            key: replace(
                state.unit,
                device_bytes=layouts[key][1],
                tensors=tuple(extent.name for extent, _ in layouts[key][0]),
                nbytes=sum(extent.nbytes for extent, _ in layouts[key][0]),
            )
            for key, state in self._units.items()
        }
        rings = plan_rings(units, {key: value[2] for key, value in layouts.items()})
        for transport, ring in rings.items():
            if ring.buffer_bytes > self._plan.rings[transport].buffer_bytes:
                raise CommitError("final ring demand exceeds admission", where=transport.value)
        if max((value[2] for value in layouts.values()), default=0) > (
            self.shard_slots[0].buffer.numel() if self.shard_slots and self.shard_slots[0].buffer is not None else 0
        ):
            raise CommitError("final shard-slot demand exceeds admission")
        uses = {
            component: sum(
                unit.device_bytes
                for unit in units.values()
                if unit.component == component and unit.trigger is Trigger.USE
            )
            for component in self._plan.components
        }
        roles = self._plan.components
        peak = max(
            max((size for name, size in uses.items() if roles[name].role == "dit"), default=0),
            sum(
                size
                for name, size in uses.items()
                if roles[name].role in {"text_encoder", "image_encoder", "audio_encoder"}
            )
            + max((size for name, size in uses.items() if roles[name].role == "vae"), default=0),
        )
        if peak > self._plan.device_demand.service_use_bytes:
            raise CommitError("final use demand exceeds admission")
        with torch.inference_mode(False), torch.enable_grad():
            for key, state in self._units.items():
                state.unit = units[key]
                state.layout, _, _, state.groups = layouts[key]
                self._views(state)
                for extent, _ in state.layout:
                    if extent.dtype not in self._placeholders:
                        placeholder = torch.empty(0, dtype=extent.dtype, device=self._ctx.device)
                        self._placeholders[extent.dtype] = placeholder
                        self._ledger.register(
                            placeholder,
                            ResourceKind.PLACEHOLDER,
                            partial(self._placeholders.pop, extent.dtype, None),
                        )

    def ring(self, transport: Transport) -> RingResources:
        """Return the owned Transport resources, raising LifecycleError after close."""
        self._require_live()
        return self._rings[transport]

    @property
    def registered_units(self) -> frozenset[str]:
        """Return final whole-Unit direct-copy decisions while resources are live."""
        self._require_live()
        return self._registered_units

    def record(self, unit_id: str) -> UnitRecord:
        """Return a committed final Unit record for the later runtime scheduler."""
        return self._unit(unit_id)

    def shard_sources(self, ranges: Mapping[str, Sequence[MemoryRange]]) -> dict[str, tuple[torch.Tensor, ...]]:
        """Validate owned segment counts/bounds before creating zero-copy uint8 views.

        No full tensor or out-of-range shard payload is read. Raises CommitError
        for an invalid flattened segment or mapping supplied by HostStorage.
        """
        sources = {}
        for key, spans in ranges.items():
            state = self._units[key]
            if state.unit.transport is not Transport.ALLGATHER:
                continue
            positive = [group for group in state.groups if group.segment_bytes]
            if len(spans) != len(positive):
                raise CommitError("AllGather source count differs from dtype groups", where=key)
            if any(span.length != group.segment_bytes for span, group in zip(spans, positive)):
                raise CommitError("AllGather source length differs from flattened segment", where=key)
            if list(spans) != sorted(spans, key=lambda span: span.address):
                raise CommitError("AllGather source ranges are not in flatten order", where=key)
            validate_ranges({key: spans}, {key: [(span.address, span.length) for span in spans]})
            sources[key] = tuple(
                torch.frombuffer((ctypes.c_ubyte * span.length).from_address(span.address), dtype=torch.uint8)
                for span in spans
            )
        return sources

    def ensure_staging(self) -> None:
        """Allocate two bounded buffers once; partial failure remains ledger-owned."""
        self._require_live()
        if self._staging:
            return
        for _ in range(2):
            stage = _Stage()
            self._staging.append(stage)
            self._ledger.register(stage, ResourceKind.STAGING, stage.close)
            stage.buffer = torch.empty(
                self._plan.host_request().staging_bytes // 2,
                dtype=torch.uint8,
                device="cpu",
                pin_memory=self._plan.pin_cpu_memory,
            )

    def _require_live(self) -> None:
        """Reject operations after terminal cleanup."""
        if self._closed:
            raise LifecycleError("Unit transfer is closed")

    def bind(
        self,
        live: Callable[[str], tuple[torch.Tensor, ...]],
        registered_units: frozenset[str] = frozenset(),
        shard_sources: Mapping[str, tuple[torch.Tensor, ...]] | None = None,
    ) -> None:
        """Capture sealed final host views before publishing execution-device placeholders."""
        self._require_live()
        if self._bound:
            raise LifecycleError("Unit transfer bindings already committed")
        self._registered_units = registered_units
        source = None
        try:
            for state in self._units.values():
                state.sources = () if shard_sources is None else shard_sources.get(state.unit.unit_id, ())
                self._ledger.register(
                    (state, "sources"), ResourceKind.PLACEHOLDER, partial(setattr, state, "sources", ())
                )
                for name in state.unit.tensors:
                    decl = self._plan._tensors[name]
                    targets = tuple({id(t): t for alias in (name, *decl.aliases) for t in live(alias)}.values())
                    source = live(name)[0].detach() if state.unit.transport is Transport.RANK_LOCAL else None
                    dtype = live(name)[0].dtype
                    binding = _Binding(source, targets, self._placeholders[dtype])
                    self._bindings[name] = binding
                    self._ledger.register(binding, ResourceKind.PLACEHOLDER, binding.close)
                    source = None
                if state.unit.transport is Transport.RANK_LOCAL:
                    state.sources = tuple(
                        source for name in state.unit.tensors if (source := self._bindings[name].source) is not None
                    )
            for binding in self._bindings.values():
                binding.empty()
            self._bound = True
        except BaseException:
            source = None
            try:
                if self._owns_ledger:
                    self.close()
            except Exception:
                logger.exception("Unit transfer binding cleanup failed")
            raise

    def _unit(self, unit_id: str) -> UnitRecord:
        """Resolve one committed Unit, preserving useful lifecycle diagnostics."""
        self._require_live()
        if not self._bound:
            raise LifecycleError("Unit transfer has no committed host bindings")
        try:
            return self._units[unit_id]
        except KeyError as exc:
            raise LifecycleError("unknown transfer Unit", where=unit_id) from exc

    def resident(self, unit_id: str) -> bool:
        """Report whether a committed Unit currently owns a device allocation."""
        return self._unit(unit_id).buffer is not None

    def activate(self, unit_id: str, views: Mapping[str, torch.Tensor]) -> None:
        """Bind canonical prepared views to every committed alias without allocating.

        The scheduler supplies the Unit's normal typed views after readiness.
        Unknown/uncommitted Units raise LifecycleError; absent views raise KeyError.
        """
        for name in self._unit(unit_id).unit.tensors:
            for tensor in self._bindings[name].targets:
                tensor.data = views[name]

    def detach(self, unit_id: str) -> None:
        """Reset committed aliases to placeholders without releasing fixed backing."""
        for name in self._unit(unit_id).unit.tensors:
            self._bindings[name].empty()

    def _wait(self) -> None:
        """Attempt every staging completion before propagating the first failure."""
        failures = []
        for stage in self._staging:
            try:
                stage.wait()
            except BaseException as exc:
                failures.append(exc)
        if failures:
            raise next((exc for exc in failures if not isinstance(exc, Exception)), failures[0])

    def drain(self) -> None:
        """Drain independent host reads, then assembly and device only when trusted."""
        if self._closed:
            return
        actions = [self._wait]
        actions.extend(
            resources.copy_stream.synchronize for resources in self._rings.values() if resources.copy_stream is not None
        )
        failures = []
        for action in actions:
            try:
                action()
            except BaseException as exc:
                failures.append(exc)
                if self.collective_count:
                    self.quarantine(str(exc))
        if not self.unsafe_assembly:
            try:
                if self.assembly_stream is not None:
                    self.assembly_stream.synchronize()
                if self._ctx.device.type != "cpu":
                    current_omni_platform.synchronize()
            except BaseException as exc:
                failures.append(exc)
                if self.collective_count:
                    self.quarantine(str(exc))
        if failures:
            raise next((exc for exc in failures if not isinstance(exc, Exception)), failures[0])

    def _release(self, state: UnitRecord) -> None:
        """Restore every alias to placeholders before releasing a Unit allocation."""
        try:
            self.detach(state.unit.unit_id)
        finally:
            state.close()

    def copy_into(self, unit_id: str, destination: torch.Tensor, *, stream: torch.Stream | None = None) -> None:
        """Enqueue final host bytes into a Unit buffer or AllGather shard slot.

        Destination is a contiguous uint8 buffer on the execution device. Its
        offsets come from the final record. The optional platform stream selects
        where copies are enqueued. This does not bind tensors, schedule Units or
        record readiness; the caller owns completion policy. Invalid destinations
        raise RuntimeFault; native copy failures propagate after dropping views.
        """
        state = self._unit(unit_id)
        segments = (
            tuple((extent.nbytes, offset) for extent, offset in state.layout)
            if state.unit.transport is Transport.RANK_LOCAL
            else tuple((group.segment_bytes, group.slot_offset) for group in state.groups if group.segment_bytes)
        )
        required = max((offset + size for size, offset in segments), default=0)
        if (
            destination.dtype != torch.uint8
            or destination.device != self._ctx.device
            or destination.dim() != 1
            or not destination.is_contiguous()
            or destination.numel() < required
        ):
            raise RuntimeFault("invalid Unit copy destination", component=state.unit.component, where=unit_id)
        if len(state.sources) != len(segments):
            raise RuntimeFault("Unit source count differs from final layout", where=unit_id)
        spans: list[tuple[torch.Tensor, int]] = []
        source = raw = previous = chunk = incoming = outgoing = None
        try:
            for source, (size, offset) in zip(state.sources, segments):
                if not size:
                    continue
                raw = source.as_strided((size // source.dtype.itemsize,), (1,)).view(torch.uint8)
                if unit_id in self._registered_units and spans:
                    previous, start = spans[-1]
                    if (
                        previous.untyped_storage().data_ptr() == raw.untyped_storage().data_ptr()
                        and previous.data_ptr() + previous.numel() == raw.data_ptr()
                        and start + previous.numel() == offset
                    ):
                        spans[-1] = (previous.as_strided((previous.numel() + raw.numel(),), (1,)), start)
                        continue
                spans.append((raw, offset))
            if self._ctx.faults is not None:
                self._ctx.faults.hit("offload_runtime_load", self._ctx.rank)
            with current_omni_platform.stream(stream) if stream is not None else nullcontext():
                for raw, offset in spans:
                    if unit_id in self._registered_units:
                        destination.narrow(0, offset, raw.numel()).copy_(raw, non_blocking=True)
                        continue
                    for start in range(0, raw.numel(), self._plan.host_request().staging_bytes // 2):
                        stage = self._staging[self._position % 2]
                        stage.wait()
                        assert stage.buffer is not None
                        size = min(stage.buffer.numel(), raw.numel() - start)
                        chunk, incoming, outgoing = (
                            stage.buffer[:size],
                            raw[start : start + size],
                            destination[offset + start : offset + start + size],
                        )
                        chunk.copy_(incoming)
                        outgoing.copy_(chunk, non_blocking=self._plan.pin_cpu_memory)
                        if self._plan.pin_cpu_memory:
                            stage.event = current_omni_platform.record_device_event()
                            if stage.event is None:
                                current_omni_platform.synchronize()
                        self._position += 1
        finally:
            spans.clear()
            source = raw = previous = chunk = incoming = outgoing = None
            del destination

    def load(self, unit_id: str) -> None:
        """Copy retained host spans directly or through bounded chunks on the compute stream."""
        state = self._unit(unit_id)
        if state.unit.trigger is Trigger.RING or state.unit.transport is Transport.ALLGATHER:
            raise RuntimeFault(
                "use loading requires a rank-local use Unit", component=state.unit.component, where=unit_id
            )
        if state.buffer is not None:
            return
        try:
            state.buffer = torch.empty(state.unit.device_bytes, dtype=torch.uint8, device=self._ctx.device)
            for extent, offset in state.layout:
                state.views[extent.name] = (
                    state.buffer.narrow(0, offset, extent.nbytes)
                    .view(extent.dtype)
                    .as_strided(extent.shape, extent.stride)
                )
            self.copy_into(unit_id, state.buffer)
            self._wait()
            self.activate(unit_id, state.views)
        except BaseException as exc:
            try:
                if self._ctx.device.type != "cpu":
                    current_omni_platform.synchronize()
                else:
                    self._wait()
            except Exception:
                logger.exception("Unit transfer drain failed")
            try:
                self._release(state)
            except Exception:
                logger.exception("Unit transfer release failed")
            if not isinstance(exc, Exception):
                raise
            raise RuntimeFault("Unit transfer failed", component=state.unit.component) from exc

    def release(self, unit_id: str) -> None:
        """Drop device storage after its compute completes, with no host writeback."""
        state = self._unit(unit_id)
        if state.buffer is not None:
            if self._ctx.device.type != "cpu" and not self.unsafe_assembly:
                current_omni_platform.synchronize()
            self._release(state)

    def _clear(self) -> None:
        """Drop record containers after placeholder/source callbacks and before storage."""
        self._closed = True
        self._bindings.clear()
        self._units.clear()
        self._rings.clear()
        self.shard_slots.clear()
        self.order_receives.clear()
        self.assembly_stream = None
        self._last_assembly = None
        self._device_tensors.clear()
        self._staging.clear()
        self._placeholders.clear()

    def close(self) -> None:
        """Drain and release all local allocations once, even after partial binding."""
        if not self._closed:
            self._ledger.close()
