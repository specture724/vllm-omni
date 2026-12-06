# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Prepare and commit fixed transport resources with single-owner host storage."""

from __future__ import annotations

import enum
import logging
from contextlib import nullcontext
from dataclasses import dataclass, replace
from functools import partial
from inspect import getattr_static
from operator import attrgetter
from types import FunctionType
from typing import Protocol

import torch
from torch import nn

from vllm_omni.diffusion.weight_management.components import ComponentCatalog, pipeline_of, weight_generation
from vllm_omni.diffusion.weight_management.errors import (
    CommitError,
    DeviceCapacityError,
    LifecycleError,
    PrepareError,
)
from vllm_omni.diffusion.weight_management.interfaces import HostStorage, StartupContext, WritePartition
from vllm_omni.diffusion.weight_management.offload.guard import install_guard, owned_modules
from vllm_omni.diffusion.weight_management.offload.hooks import install_hooks
from vllm_omni.diffusion.weight_management.offload.plan import PlacementPlan, Transport, storage_span
from vllm_omni.diffusion.weight_management.offload.registration import commit_registration, prepare_registration
from vllm_omni.diffusion.weight_management.offload.runtime import UnifiedOffloadRuntime
from vllm_omni.diffusion.weight_management.offload.transfer import UnitTransfer
from vllm_omni.diffusion.weight_management.startup import ResourceKind, ResourceLedger
from vllm_omni.platforms import current_omni_platform

logger = logging.getLogger(__name__)


def _bind_cache_generations(catalog: ComponentCatalog, ledger: ResourceLedger) -> None:
    """Bind passive Python cache methods and release their model ownership during HOOKS cleanup."""
    model = pipeline_of(catalog)
    roots = [
        model,
        *(attrgetter(path)(model) if path else model for entry in catalog.entries.values() for path in entry.roots),
    ]
    modules = dict.fromkeys(module for root in roots for module in root.modules())
    generation = partial(weight_generation, model)
    seen: set[int] = set()
    for module in modules:
        for value in tuple(vars(module).values()):
            if id(value) in seen:
                continue
            method = getattr_static(type(value), "bind_weight_generation", None)
            if type(method) is not FunctionType:
                continue
            seen.add(id(value))
            bind = method.__get__(value, type(value))
            cleanup = partial(bind, lambda: 0)
            ledger.register(cleanup, ResourceKind.HOOKS, cleanup)
            bind(generation)


class _FinalEntry(Protocol):
    """Final manifest fields read by placement validation."""

    @property
    def name(self) -> str:
        """Return the canonical tensor name."""
        ...

    @property
    def component(self) -> str:
        """Return the component owner."""
        ...

    @property
    def aliases(self) -> tuple[str, ...]:
        """Return declared alias names."""
        ...

    @property
    def shape(self) -> tuple[int, ...]:
        """Return the final logical shape."""
        ...

    @property
    def dtype(self) -> torch.dtype:
        """Return the final element dtype."""
        ...

    @property
    def stride(self) -> tuple[int, ...]:
        """Return final element strides."""
        ...

    @property
    def residency(self) -> str:
        """Return final residency."""
        ...

    @property
    def storage_key(self) -> str | None:
        """Return the optional host storage key."""
        ...


class _FinalManifest(Protocol):
    """Local final bindings supplied by the Loader, without importing it."""

    @property
    def entries(self) -> tuple[_FinalEntry, ...]:
        """Return the immutable final entry sequence."""
        ...

    def live(self, name: str) -> tuple[torch.Tensor, ...]:
        """Return live canonical and alias tensor objects."""
        ...


class _State(enum.Enum):
    """Terminal transaction states prevent retrying one-time catalog mutations."""

    OPEN = "open"
    COMMIT_FAILED = "commit_failed"
    COMMITTED = "committed"
    ABORTED = "aborted"


@dataclass
class _HostSlotCleanup:
    """Cataloged slot whose final tensor may be registered during writing."""

    module: nn.Module | None
    key: str
    device: torch.device
    owned: bool = False

    def close(self) -> None:
        """Detach current storage only after successful preparation ownership handoff."""
        module, self.module = self.module, None
        if module is None or not self.owned:
            return
        tensor = getattr(module, self.key, None)
        if isinstance(tensor, torch.Tensor) and not tensor.is_meta and tensor.numel():
            tensor.data = torch.empty(0, dtype=tensor.dtype, device=self.device)


def _unsourced_buffers(
    owned: tuple[tuple[str, str, nn.Module], ...],
    plan: PlacementPlan,
) -> dict[int, tuple[torch.Tensor, list[tuple[nn.Module, str]]]]:
    """Group nonpersistent uncataloged buffer bindings by tensor identity."""
    names = set(plan._placements)
    buffers: dict[int, tuple[torch.Tensor, list[tuple[nn.Module, str]]]] = {}
    for _, path, module in owned:
        for name, tensor in module._buffers.items():
            full_name = f"{path}.{name}" if path else name
            if tensor is None or name not in module._non_persistent_buffers_set or full_name in names:
                continue
            buffers.setdefault(id(tensor), (tensor, []))[1].append((module, name))
    return buffers


def _validate_host_request(plan: PlacementPlan) -> None:
    """Require exact canonical host Unit coverage before acquiring resources.

    Writable views become accessible only after point 2 and connect_writer;
    target() resolves those actual views during the Loader phase.
    """
    requested = []
    ids = [request.unit_id for request in plan.host_request().units]
    if len(ids) != len(set(ids)) or set(ids) != set(plan.units):
        raise PrepareError("host request Unit coverage differs from placement")
    for request in plan.host_request().units:
        unit = plan.units.get(request.unit_id)
        if unit is None or request.tensors != unit.tensors or request.component != unit.component:
            raise PrepareError("host request differs from transfer Units", where=request.unit_id)
        for name in request.tensors:
            placement = plan.placement(name)
            if (
                placement.residency != "host"
                or placement.unit_id != request.unit_id
                or placement.backend != request.backend
            ):
                raise PrepareError("host request placement mismatch", where=name)
            requested.append(name)
    expected = {name for name in plan._tensors if plan.placement(name).residency == "host"}
    if len(requested) != len(set(requested)) or set(requested) != expected:
        raise PrepareError("host request canonical tensor coverage differs from placement")


def prepare_resident(
    ctx: StartupContext,
    model: nn.Module,
    plan: PlacementPlan,
    storage: HostStorage,
) -> UnifiedLoadTransaction:
    """Admit permanent/use demand before acquiring preparation-owned allocations."""
    if not plan._bound:
        raise LifecycleError("placement groups must be bound before preparation")
    ledger = ResourceLedger()
    slots: dict[str, torch.Tensor] = {}
    moved: dict[int, torch.Tensor] = {}
    rollback: list[tuple[nn.Module, str, torch.Tensor]] = []
    tensor: torch.Tensor | None = None
    transfer: UnitTransfer | None = None
    host_cleanups: list[_HostSlotCleanup] = []
    try:
        _validate_host_request(plan)
        support, staging = prepare_registration(plan, current_omni_platform)
        owned = owned_modules(model, plan._catalog)
        buffers = _unsourced_buffers(owned, plan)
        unsourced = sum(storage_span(tuple(t.shape), t.dtype, tuple(t.stride())) for t, _ in buffers.values())
        demand = plan.device_demand
        permanent_extra = sum(unit.transport is Transport.ALLGATHER for unit in plan.units.values()) * 8
        total = (
            demand.resident_bytes
            + demand.overlay_bytes
            + demand.ring_bytes
            + demand.shard_slot_bytes
            + max(demand.write_transient_bytes, demand.service_use_bytes)
            + unsourced
            + permanent_extra
        )
        current_omni_platform.empty_cache()
        free = current_omni_platform.get_free_memory(ctx.device)
        if total > free:
            raise DeviceCapacityError(
                f"device capacity exceeded: resident={demand.resident_bytes}, overlay={demand.overlay_bytes}, "
                f"ring={demand.ring_bytes}, shard_slot={demand.shard_slot_bytes}, "
                f"write_transient={demand.write_transient_bytes}, service_use={demand.service_use_bytes}, "
                f"unsourced={unsourced}, permanent_extra={permanent_extra}, total={total}, free={free}",
                fix="reduce the model recipe or select an offload policy",
            )
        if plan.units:
            transfer = UnitTransfer(ctx, plan, ledger=ledger)
            transfer.prepare_fixed()
            for declared in plan._tensors.values():
                if plan.placement(declared.name).residency == "host":
                    for name in (declared.name, *declared.aliases):
                        path, _, slot_key = name.rpartition(".")
                        module = attrgetter(path)(model) if path else model
                        cleanup = _HostSlotCleanup(module, slot_key, ctx.device)
                        host_cleanups.append(cleanup)
                        ledger.register(cleanup, ResourceKind.PLACEHOLDER, cleanup.close)
        with ctx.memory_pools.weights() if plan._catalog.overlay_slots else nullcontext():
            for slot in plan._catalog.overlay_slots:
                if ctx.faults is not None:
                    ctx.faults.hit("offload_prepare_slots", ctx.rank)
                tensor = torch.zeros(slot.shape, dtype=slot.dtype, device=ctx.device)
                slots[slot.name] = tensor
                ledger.register(tensor, ResourceKind.DEVICE, partial(slots.pop, slot.name, None))
        if transfer is not None:
            transfer.prepare_copies(staging=staging)
        with ctx.memory_pools.weights():
            for key, (original, bindings) in buffers.items():
                tensor = original.to(device=ctx.device, copy=True)
                moved[key] = tensor
                ledger.register(tensor, ResourceKind.DEVICE, partial(moved.pop, key, None))
                for module, name in bindings:
                    rollback.append((module, name, original))
                    module._buffers[name] = tensor
        if transfer is not None:
            transfer.track_device_tensors(moved.values())
            transfer.prepare_views()
        transaction = UnifiedLoadTransaction(ctx, plan, owned, slots, ledger, storage, transfer, support)
        ledger.register(storage, ResourceKind.HOST_STORAGE, storage.close)
        for cleanup in host_cleanups:
            cleanup.owned = True
        return transaction
    except BaseException as exc:
        tensor = None
        for module, name, original in reversed(rollback):
            module._buffers[name] = original
        try:
            ledger.close()
        except Exception:
            logger.exception("resident preparation cleanup failed")
        if transfer is not None:
            try:
                transfer.close()
            except Exception:
                logger.exception("module preparation cleanup failed")
        if isinstance(exc, (DeviceCapacityError, PrepareError)) or not isinstance(exc, Exception):
            raise
        raise PrepareError("resident materialization failed") from exc


class UnifiedLoadTransaction:
    """Own prepared resources until one successful commit or explicit abort."""

    def __init__(
        self,
        ctx: StartupContext,
        plan: PlacementPlan,
        owned: tuple[tuple[str, str, nn.Module], ...],
        slots: dict[str, torch.Tensor],
        ledger: ResourceLedger,
        storage: HostStorage,
        transfer: UnitTransfer | None,
        registration_support: tuple[bool, bool],
    ) -> None:
        """Retain only resources already acquired by resident preparation."""
        self._ctx = ctx
        self._plan = plan
        self._owned = owned
        self._slots = slots
        self._registered_bytes = 0
        self._ledger = ledger
        self._state = _State.OPEN
        self._storage: HostStorage | None = storage
        self._transfer = transfer
        self._registration_support = registration_support
        self._host_keys = {
            alias: tensor.name
            for tensor in plan._tensors.values()
            if plan.placement(tensor.name).residency == "host"
            for alias in (tensor.name, *tensor.aliases)
        }

    def _require_open(self) -> None:
        """Reject targets and commits once any terminal transition starts."""
        if self._state is not _State.OPEN:
            raise LifecycleError(f"load transaction is {self._state.value}")

    def target(self, tensor_key: str) -> torch.Tensor | None:
        """Resolve resident/HSDP targets or canonical writable host views while open."""
        self._require_open()
        if self._plan.placement(tensor_key).residency == "host":
            assert self._storage is not None
            return self._storage.view(self._host_keys[tensor_key])
        return None

    def write_partition(self, tensor_key: str) -> WritePartition | None:
        """Pair storage's thin ownership with the existing confirmed transport group."""
        self._require_open()
        if self._plan.placement(tensor_key).residency != "host":
            return None
        assert self._storage is not None
        interval = self._storage.owned_interval(self._host_keys[tensor_key])
        if interval is None:
            return None
        component = self._plan._catalog.owner(self._host_keys[tensor_key])
        return WritePartition(*interval, self._plan.group(component))

    def _validate(self, manifest: _FinalManifest) -> None:
        """Validate every entry and live alias before publishing any catalog fact."""
        entries = {}
        for entry in manifest.entries:
            if entry.name in entries:
                raise CommitError("duplicate manifest name", where=entry.name)
            entries[entry.name] = entry
        if set(entries) != set(self._plan._tensors):
            raise CommitError(
                f"manifest names differ: missing={sorted(set(self._plan._tensors) - set(entries))}, "
                f"extra={sorted(set(entries) - set(self._plan._tensors))}",
                where="final_manifest.entries",
            )
        for component, catalog_entry in self._plan._catalog.entries.items():
            for declared in catalog_entry.tensors:
                entry = entries[declared.name]
                residency = self._plan.placement(declared.name).residency
                expected: dict[str, object] = {
                    "component": component,
                    "aliases": declared.aliases,
                    "residency": residency,
                    "storage_key": declared.name if residency == "host" else None,
                }
                if declared.name not in catalog_entry.finalize_replaced:
                    expected.update(shape=declared.shape, dtype=declared.dtype, stride=declared.stride)
                for field, value in expected.items():
                    if getattr(entry, field) != value:
                        raise CommitError(f"manifest {field} mismatch", where=declared.name)
                if len(entry.shape) != len(entry.stride) or any(value < 0 for value in (*entry.shape, *entry.stride)):
                    raise CommitError("invalid final shape/stride", where=declared.name)
                canonical: torch.Tensor | None = None
                for name in (declared.name, *declared.aliases):
                    try:
                        live = manifest.live(name)
                    except Exception as exc:
                        raise CommitError("manifest live lookup failed", where=name) from exc
                    if not live:
                        raise CommitError("manifest live references are empty", where=name)
                    for tensor in live:
                        if not isinstance(tensor, torch.Tensor):
                            raise CommitError("manifest live reference is not a tensor", where=name)
                        for field, value, actual in (
                            ("shape", entry.shape, tuple(tensor.shape)),
                            ("dtype", entry.dtype, tensor.dtype),
                            ("stride", entry.stride, tuple(tensor.stride())),
                        ):
                            if actual != value:
                                raise CommitError(f"live {field} mismatch", where=name)
                        if not catalog_entry.hsdp_managed:
                            device = torch.device("cpu") if residency == "host" else self._ctx.device
                            sharded = self._plan.placement(declared.name).transport is Transport.ALLGATHER
                            if tensor.is_meta and not sharded or not tensor.is_meta and tensor.device != device:
                                raise CommitError("live device mismatch", where=name)
                            if tensor.is_meta:
                                if canonical is not None and canonical is not tensor:
                                    raise CommitError("live meta alias identity mismatch", where=name)
                                canonical = tensor
                                continue
                            if canonical is not None and (
                                canonical.is_meta
                                or tensor.untyped_storage().data_ptr() != canonical.untyped_storage().data_ptr()
                                or tensor.storage_offset() != canonical.storage_offset()
                            ):
                                raise CommitError("live alias storage mismatch", where=name)
                            canonical = tensor

    def _before_register(self) -> None:
        """Inject failure immediately before acquiring a native registration."""
        if self._ctx.faults is not None:
            self._ctx.faults.hit("offload_commit_register", self._ctx.rank)

    def _register(self, manifest: _FinalManifest) -> tuple[frozenset[str], dict[str, tuple[torch.Tensor, ...]]]:
        """Validate/register sealed sources and allocate staging for final fallback Units."""
        if self._transfer is None:
            return frozenset(), {}
        assert self._storage is not None
        ranges = {
            unit_id: self._storage.ranges(unit)
            for unit_id, unit in self._plan.units.items()
            if self._plan.pin_cpu_memory or unit.transport is Transport.ALLGATHER
        }
        shards = self._transfer.shard_sources(ranges)
        sources = {
            unit_id: (
                tuple((tensor.data_ptr(), tensor.numel()) for tensor in shards[unit_id])
                if unit.transport is Transport.ALLGATHER
                else tuple(
                    (
                        manifest.live(name)[0].data_ptr(),
                        storage_span(
                            tuple(manifest.live(name)[0].shape),
                            manifest.live(name)[0].dtype,
                            tuple(manifest.live(name)[0].stride()),
                        ),
                    )
                    for name in unit.tensors
                )
            )
            for unit_id, unit in self._plan.units.items()
            if self._plan.pin_cpu_memory
        }
        result = commit_registration(
            self._plan,
            ranges,
            sources,
            self._registration_support,
            self._ledger,
            current_omni_platform,
            self._before_register,
        )
        self._registered_bytes = result.registered_bytes
        registered_units = result.registered_units
        if registered_units != frozenset(self._plan.units):
            self._transfer.ensure_staging()
        return registered_units, shards

    def commit(self, final_manifest: _FinalManifest) -> UnifiedOffloadRuntime:
        """Publish validated residency/guards, then transfer the ledger last."""
        self._require_open()
        try:
            self._validate(final_manifest)
            if self._transfer is not None:
                final = {entry.name: entry for entry in final_manifest.entries}
                self._transfer.rebuild(
                    {
                        name: replace(decl, shape=final[name].shape, dtype=final[name].dtype, stride=final[name].stride)
                        for name, decl in self._plan._tensors.items()
                    }
                )
            registered_units, shards = self._register(final_manifest)
            runtime = UnifiedOffloadRuntime(self._plan, self._transfer)
            owned_by_component: dict[str, dict[int, tuple[str, nn.Module]]] = {
                name: {} for name in self._plan.components
            }
            for component, path, module in self._owned:
                owned_by_component[component][id(module)] = (path, module)
            layouts_by_component = {
                name: {
                    id(tensor): (tensor.dtype, tuple(tensor.stride()))
                    for _, module in modules.values()
                    for tensor in (*module._parameters.values(), *module._buffers.values())
                    if tensor is not None
                }
                for name, modules in owned_by_component.items()
            }
            if self._transfer is not None:
                self._transfer.bind(final_manifest.live, registered_units, shards)
                self._transfer.track_device_tensors(
                    tensor for entry in final_manifest.entries for tensor in final_manifest.live(entry.name)
                )
                self._transfer.track_device_tensors(self._slots.values())
            overlay_bytes = sum(t.numel() * t.element_size() for t in self._slots.values())
            for name, tensor in tuple(self._slots.items()):
                self._plan._catalog.bind_overlay_slot(name, tensor)
                self._ledger.hand_over(tensor)
                del self._slots[name]
            for name, placement in self._plan.components.items():
                self._plan._catalog.set_fully_resident(name, placement.fully_resident)
                from vllm_omni.diffusion.weight_management.observability import log_event

                log_event(logger, "fully_resident", component=name, value=placement.fully_resident)
            for component, path, module in self._owned:
                if self._ctx.faults is not None:
                    self._ctx.faults.hit("offload_commit_hooks", self._ctx.rank)
                restore = install_guard(
                    module,
                    component,
                    path,
                    owned_by_component[component],
                    self._ctx.device,
                    layouts_by_component[component],
                )
                self._ledger.register(module, ResourceKind.HOOKS, restore)
            if self._plan.units or self._plan.triggers:
                install_hooks(pipeline_of(self._plan._catalog), self._plan, runtime, self._ledger, self._ctx)
            from vllm_omni.diffusion.weight_management.offload.compile_setup import register_residency

            register_residency(self._plan._catalog, self._ledger)
            _bind_cache_generations(self._plan._catalog, self._ledger)
            self._owned = ()
            runtime._ledger = self._ledger.transfer()
            from vllm_omni.diffusion.weight_management.observability import record_device_resources

            staging, slots = (0, {}) if self._transfer is None else self._transfer.memory_resources()
            slots["overlay"] = overlay_bytes
            record_device_resources(registered=self._registered_bytes, staging=staging, slots=slots)
            self._state = _State.COMMITTED
            self._storage = None
            self._transfer = None
            return runtime
        except BaseException as exc:
            self._state = _State.COMMIT_FAILED
            if isinstance(exc, CommitError) or not isinstance(exc, Exception):
                raise
            raise CommitError("resident commit failed", where="final_manifest or catalog/guards") from exc

    def abort(self) -> None:
        """Close owned resources once without restoring permanent model weights."""
        if self._state in (_State.COMMITTED, _State.ABORTED):
            return
        self._state = _State.ABORTED
        self._owned = ()
        self._storage = None
        self._transfer = None
        self._ledger.close()
