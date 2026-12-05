# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Pure resident/module placement and transaction entry points."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from math import prod
from types import MappingProxyType
from typing import TYPE_CHECKING, Protocol

from torch import nn

from vllm_omni.diffusion.weight_management.components import ComponentCatalog, TensorDecl
from vllm_omni.diffusion.weight_management.errors import PlanningError, StackUnavailableError
from vllm_omni.diffusion.weight_management.interfaces import HostStorage, OffloadRuntime, StartupContext, Topology
from vllm_omni.diffusion.weight_management.offload.plan import (
    ComponentPlacement,
    DeviceDemand,
    PlacementPlan,
    TensorPlacement,
    Transport,
    Trigger,
    Unit,
    UnitKind,
    _HostRequest,
    _HostUnitRequest,
    storage_span,
)
from vllm_omni.diffusion.weight_management.policy import ComponentRef, OffloadPolicy, Selection, resolve_selection

if TYPE_CHECKING:
    from vllm_omni.diffusion.weight_management.offload.transaction import UnifiedLoadTransaction

logger = logging.getLogger(__name__)
_ENCODERS = frozenset({"text_encoder", "image_encoder", "audio_encoder"})


class _Select(Protocol):
    """Pure policy selection seam with declaration-ordered catalog references."""

    def __call__(self, policy: OffloadPolicy, refs: Sequence[ComponentRef], *, pipeline: str) -> Selection:
        """Resolve component choices without model or runtime resources."""
        ...


def _yielders(component: str, role: str, refs: Sequence[ComponentRef], selected: set[str]) -> frozenset[str]:
    """Apply the local role table without making unselected VAE/other evictors."""
    result = set()
    for ref in refs:
        if ref.name == component:
            continue
        if role in _ENCODERS:
            yields = ref.role == "dit"
        else:
            yields = ref.role == "dit" or ref.role in _ENCODERS or (ref.role == "vae" and ref.name in selected)
        if yields:
            result.add(ref.name)
    return frozenset(result)


def _device_bytes(tensors: Sequence[TensorDecl]) -> int:
    """Pack dtype groups and the final allocation on 256-byte boundaries."""
    offset = 0
    previous = None
    for tensor in tensors:
        if tensor.dtype != previous:
            offset = (offset + 255) // 256 * 256
            previous = tensor.dtype
        itemsize = tensor.dtype.itemsize
        offset = (offset + itemsize - 1) // itemsize * itemsize
        offset += storage_span(tensor.shape, tensor.dtype, tensor.stride)
    return (offset + 255) // 256 * 256


def _validate_alias_owners(catalog: ComponentCatalog, movable: set[tuple[str, str]]) -> None:
    """Reject cross-component aliases when either shared tensor can be yielded."""
    owners: dict[str, tuple[str, str]] = {}
    for component, entry in catalog.entries.items():
        for tensor in entry.tensors:
            for name in (tensor.name, *tensor.aliases):
                previous = owners.setdefault(name, (component, tensor.name))
                if previous[0] != component and (previous in movable or (component, tensor.name) in movable):
                    raise PlanningError(
                        f"cross-component alias {name!r} ties {previous[0]!r}/{previous[1]!r} "
                        f"to {component!r}/{tensor.name!r}; shared tensors must remain resident"
                    )


class UnifiedOffloader:
    """Plan placement without holding any model or runtime resources."""

    def __init__(self, ctx: StartupContext, *, select: _Select = resolve_selection) -> None:
        """Keep the startup context until planning and preparation are requested."""
        self.ctx = ctx
        self._select = select

    def plan(self, catalog: ComponentCatalog, topology: Topology, policy: OffloadPolicy | None) -> PlacementPlan:
        """Partition module Units without discovery, telemetry or tensor allocation."""
        catalog.require_complete()
        refs = [
            ComponentRef(name, catalog.entries[name].decl.role, catalog.entries[name].hsdp_managed)
            for name in catalog.declaration_order
        ]
        selected = {}
        unmatched: frozenset[str] = frozenset()
        if policy is not None:
            selection = self._select(
                policy, refs, pipeline=self.ctx.custom_pipeline_name or self.ctx.od_config.model_class_name or ""
            )
            selected = {item.name: item for item in selection.selected}
            unmatched = frozenset(selection.unmatched)
        units = {}
        yielders = {}
        for name in selected:
            entry = catalog.entries[name]
            local_yielders = _yielders(name, entry.decl.role, refs, set(selected))
            eligible = tuple(t for t in entry.tensors if t.kind != "data")
            if not local_yielders:
                logger.info("unit_resident component=%s unit=%s/module reason=no_yielding_component", name, name)
                continue
            if not eligible:
                continue
            ordered = tuple(sorted(eligible, key=lambda t: (str(t.dtype), t.name)))
            unit_id = f"{name}/module"
            units[unit_id] = Unit(
                unit_id,
                name,
                UnitKind.MODULE,
                Trigger.USE,
                Transport.RANK_LOCAL,
                entry.roots,
                tuple(dict.fromkeys((*entry.roots, *(t.module for t in eligible)))),
                tuple(t.name for t in ordered),
                sum(storage_span(t.shape, t.dtype, t.stride) for t in ordered),
                _device_bytes(ordered),
                -1,
            )
            yielders[unit_id] = local_yielders
        movable = {unit.component for unit in units.values()}
        _validate_alias_owners(catalog, {(unit.component, name) for unit in units.values() for name in unit.tensors})
        triggers = frozenset(
            component for names in yielders.values() for component in names if component not in movable
        )
        components = {}
        tensors: dict[str, TensorDecl] = {}
        placements: dict[str, TensorPlacement] = {}
        resident_bytes = 0
        fs = topology.coordinates[self.ctx.rank].fs
        for name, entry in catalog.entries.items():
            unit_id = f"{name}/module"
            unit = units.get(unit_id)
            host_tensors = set(unit.tensors) if unit is not None else set()
            components[name] = ComponentPlacement(
                name,
                entry.decl.role,
                name in selected,
                "module" if name in selected else None,
                Transport.RANK_LOCAL if name in selected else None,
                (unit_id,) if unit is not None else (),
                tuple(t.name for t in entry.tensors if t.name not in host_tensors),
                entry.hsdp_managed,
                None,
                None,
                None,
                not entry.hsdp_managed and unit is None,
                (),
            )
            for tensor in entry.tensors:
                tensors[tensor.name] = tensor
                placement = (
                    TensorPlacement("host", unit_id, Transport.RANK_LOCAL, "local")
                    if tensor.name in host_tensors
                    else TensorPlacement("hsdp" if entry.hsdp_managed else "device", None, None, None)
                )
                for alias in (tensor.name, *tensor.aliases):
                    placements[alias] = placement
                span = storage_span(tensor.shape, tensor.dtype, tensor.stride)
                divisor = fs.size if entry.hsdp_managed and fs is not None else 1
                if placement.residency != "host":
                    resident_bytes += (span + divisor - 1) // divisor
        dit_peak = max(
            (u.device_bytes for u in units.values() if catalog.entries[u.component].decl.role == "dit"), default=0
        )
        encoder_peak = sum(
            u.device_bytes for u in units.values() if catalog.entries[u.component].decl.role in _ENCODERS
        )
        vae_peak = max(
            (u.device_bytes for u in units.values() if catalog.entries[u.component].decl.role == "vae"), default=0
        )
        demand = DeviceDemand(
            resident_bytes,
            sum(prod(slot.shape) * slot.dtype.itemsize for slot in catalog.overlay_slots),
            0,
            0,
            catalog.write_transient.adapter_delta_bytes + catalog.write_transient.quant_layer_bytes,
            max(dit_peak, encoder_peak + vae_peak),
        )
        request = _HostRequest(
            tuple(_HostUnitRequest(u.unit_id, u.component, "local", u.tensors) for u in units.values()),
            MappingProxyType({}),
            2 * 256 * 1024**2 if units else 0,
            catalog.write_transient.quant_layer_bytes,
            all(entry.shapes_final for entry in catalog.entries.values()),
        )
        return PlacementPlan(
            components,
            units,
            {},
            yielders,
            triggers,
            demand,
            tuple(sorted(units)),
            policy.host.pin_cpu_memory if policy is not None else True,
            policy.host.registration_limit_bytes if policy is not None else 0,
            catalog,
            tensors,
            placements,
            request,
            unmatched,
        )

    def prepare_materialization(
        self, model: nn.Module, plan: PlacementPlan, storage: HostStorage
    ) -> UnifiedLoadTransaction:
        """Admit device capacity and return the owning resident load transaction."""
        if plan.units:
            raise StackUnavailableError("module offload runtime is not implemented yet")
        from vllm_omni.diffusion.weight_management.offload.transaction import prepare_resident

        return prepare_resident(self.ctx, model, plan, storage)

    def setup_compile(self, model: nn.Module, catalog: ComponentCatalog, runtime: OffloadRuntime) -> None:
        """Reject compilation until the owning compile setup unit is implemented."""
        raise StackUnavailableError("unified compilation requires RFC 04-8")
