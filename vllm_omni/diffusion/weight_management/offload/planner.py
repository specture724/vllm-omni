# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Pure Unit partitioning, transport selection and placement admission estimates.

UnifiedOffloader consumes catalog ownership and policy selection without retaining
model graphs or allocating payloads. Runtime preparation remains a separate step.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import replace
from math import prod
from types import MappingProxyType
from typing import TYPE_CHECKING, Protocol

from torch import float64, nn

from vllm_omni.diffusion.weight_management.components import ComponentCatalog, pipeline_of
from vllm_omni.diffusion.weight_management.errors import PlanningError
from vllm_omni.diffusion.weight_management.interfaces import HostStorage, OffloadRuntime, StartupContext, Topology
from vllm_omni.diffusion.weight_management.offload.discovery import _expand_containers, _OwnedGraph, discover_blocks
from vllm_omni.diffusion.weight_management.offload.layout import plan_rings, shard_layout
from vllm_omni.diffusion.weight_management.offload.plan import (
    ComponentPlacement,
    DeviceDemand,
    PlacementPlan,
    PlanEvent,
    TensorPlacement,
    Transport,
    Trigger,
    Unit,
    UnitKind,
    _HostRequest,
    _HostShardRequest,
    _HostUnitRequest,
    storage_span,
    unit_layout,
)
from vllm_omni.diffusion.weight_management.policy import (
    ComponentRef,
    Mode,
    OffloadPolicy,
    SelectedComponent,
    Selection,
    resolve_selection,
)

if TYPE_CHECKING:
    from vllm_omni.diffusion.weight_management.offload.transaction import UnifiedLoadTransaction

logger = logging.getLogger(__name__)
_FP8_SCALAR_SCRATCH_BYTES = 8 * float64.itemsize
_ENCODERS = frozenset({"text_encoder", "image_encoder", "audio_encoder"})


class _Select(Protocol):
    """Pure policy selection seam with declaration-ordered catalog references."""

    def __call__(
        self,
        policy: OffloadPolicy,
        refs: Sequence[ComponentRef],
        *,
        pipeline: str,
        data_parallel_size: int = 1,
        enable_prompt_embed_cache: bool = False,
    ) -> Selection:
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


def _estimate_group(catalog: ComponentCatalog, name: str, topology: Topology, rank: int) -> _HostShardRequest:
    """Estimate same-TP/EP modulo-shard peers, rejecting inconsistent declarations."""
    coordinate = topology.coordinates[rank]
    candidates = [
        index
        for index, other in enumerate(topology.coordinates)
        if other.tp == coordinate.tp and other.ep == coordinate.ep
    ]
    spec = catalog.entries[name].decl.shard_group
    size, index = (spec.size, spec.rank) if spec is not None else (1, 0)
    position = candidates.index(rank)
    if len(candidates) % size or position % size != index:
        raise PlanningError(
            f"inconsistent shard coordinates size={size}, rank={index}, candidates={candidates}", component=name
        )
    peers = candidates[index::size]
    entry = catalog.entries[name]
    return _HostShardRequest(
        name,
        len(peers),
        peers.index(rank),
        "thin" if entry.shapes_final and not entry.finalize_replaced else "full_then_trim",
    )


def _check_component_fit(
    catalog: ComponentCatalog,
    topology: Topology,
    rank: int,
    units: dict[str, Unit],
) -> None:
    """Reject rank-local host content exceeding this machine's known capacity."""
    local = next((record for record in topology.records if record.rank == rank), None)
    if local is None:
        return
    observations = [
        record.available_bytes
        for record in topology.records
        if record.machine == local.machine and record.available_bytes is not None
    ]
    if not observations:
        return
    for name in dict.fromkeys(unit.component for unit in units.values()):
        names = {
            tensor
            for unit in units.values()
            if unit.component == name and unit.transport is Transport.RANK_LOCAL
            for tensor in unit.tensors
        }
        total = sum(storage_span(t.shape, t.dtype, t.stride) for t in catalog.entries[name].tensors if t.name in names)
        if total > min(observations):
            raise PlanningError(
                f"{name}: unsharded host component part {total} exceeds local capacity {min(observations)}",
                component=name,
            )


def _quant_scratch(catalog: ComponentCatalog) -> int:
    """Bound native FP8 preweights, concurrent unpadded/padded outputs and scalar reductions.

    Quant-layer bytes retain their published preweights-only meaning. The registered
    Cutlass per-tensor path holds at most two output-sized allocations and scalar
    amax/scale intermediates (at most eight float64 scalar slots, including
    aminmax, abs, maximum, cast and division). Other quantizers require their own
    producer bounds.
    """
    outputs: dict[str, int] = {}
    for entry in catalog.entries.values():
        for tensor in entry.tensors:
            if tensor.kind == "quant_output":
                outputs[tensor.module] = outputs.get(tensor.module, 0) + storage_span(
                    tensor.shape, tensor.dtype, tensor.stride
                )
    extra = 2 * max(outputs.values()) + _FP8_SCALAR_SCRATCH_BYTES if outputs else 0
    return catalog.write_transient.quant_layer_bytes + extra


def _descendants(graph: _OwnedGraph, root: int) -> set[int]:
    """Return temporary registered identities beneath one owned module."""
    result = {root}
    for child in graph.children[root]:
        result.update(_descendants(graph, child))
    return result


def _make_unit(
    graph: _OwnedGraph,
    kind: UnitKind,
    roots: Sequence[int],
    names: set[str],
    transport: Transport,
    order: int = -1,
) -> Unit:
    """Build one canonical metadata-only Unit from owned graph membership."""
    paths = tuple(graph.paths[root] for root in roots)
    suffix = kind.value if kind in (UnitKind.MODULE, UnitKind.RESIDENT_LAYERS) else f"{kind.value}/{paths[0]}"
    tensors = [tensor for tensor in graph.entry.tensors if tensor.name in names]
    layout, device_bytes = unit_layout(tensors)
    hooks = tuple(
        dict.fromkeys(
            (
                *paths,
                *(
                    graph.paths[identity]
                    for identity in graph.modules
                    if names.intersection(graph.members.get(identity, ()))
                ),
            )
        )
    )
    streaming = kind in (UnitKind.BLOCK, UnitKind.GROUP)
    return Unit(
        f"{graph.component}/{suffix}",
        graph.component,
        kind,
        Trigger.RING if streaming else Trigger.USE,
        transport if streaming else Transport.RANK_LOCAL,
        paths,
        hooks,
        tuple(extent.name for extent, _ in layout),
        sum(extent.nbytes for extent, _ in layout),
        device_bytes,
        order,
    )


def _partition(
    graph: _OwnedGraph,
    choice: SelectedComponent,
    containers: tuple[str, ...],
    counts: dict[str, int],
    transport: Transport,
    events: list[PlanEvent],
) -> list[Unit]:
    """Partition owned final tensors, merging ties and rejecting block/outside splits.

    Named groups replace automatic blocks and leave their remainder resident.
    Per-role initial blocks consume a shared declaration-ordered count; only
    positive non-data extents enter transfer Units.
    """
    eligible = {tensor.name for tensor in graph.entry.tensors if tensor.kind != "data"}
    if choice.setting.mode is Mode.MODULE:
        if transport is not Transport.RANK_LOCAL or choice.setting.units or choice.setting.resident_layers:
            raise PlanningError(
                "module settings require rank-local transfer without layer settings", component=choice.name
            )
        return [_make_unit(graph, UnitKind.MODULE, graph.roots, eligible, transport)] if eligible else []
    grouped = bool(choice.setting.units)
    targets: list[int] = []
    if grouped:
        for group in choice.setting.units:
            patterns = graph.entry.decl.unit_groups.get(group)
            if patterns is None:
                raise PlanningError("unknown unit-group name", component=choice.name, where=group)
            for pattern in patterns:
                segments = pattern.split(".")
                matches = [
                    identity
                    for identity in graph.modules
                    if len(graph.relative[identity].split(".")) == len(segments)
                    and all(
                        want == "*" or want == actual
                        for want, actual in zip(segments, graph.relative[identity].split("."))
                    )
                    and not isinstance(graph.modules[identity], (nn.ModuleList, nn.ModuleDict, nn.ParameterList))
                    and any(graph.extents[name] > 0 for name in graph.tensors(identity) & eligible)
                ]
                if not matches:
                    raise PlanningError(
                        "unit-group pattern has no tensor-owning matches", component=choice.name, where=pattern
                    )
                targets.extend(matches)
        targets = [identity for identity in graph.modules if identity in targets]
        for identity in targets:
            if any(other != identity and other in _descendants(graph, identity) for other in targets):
                raise PlanningError("nested unit-group matches", component=choice.name, where=graph.paths[identity])
    else:
        for _, container in _expand_containers(graph.catalog, graph.component, containers):
            targets.extend(
                id(child)
                for child in container._modules.values()
                if child is not None
                and not isinstance(child, (nn.ModuleList, nn.ModuleDict, nn.ParameterList))
                and any(graph.extents[name] > 0 for name in graph.tensors(id(child)) & eligible)
            )
        targets = list(dict.fromkeys(targets))
    if not targets:
        if choice.if_no_blocks == "error":
            raise PlanningError(
                "no repeated blocks with positive transferable tensors; use module mode or exclude the component",
                component=choice.name,
            )
        events.append(PlanEvent("component_skipped", {"component": choice.name, "reason": "no_repeated_blocks"}))
        return []
    for wrapped in graph.catalog.wrapped_layers:
        for identity in targets:
            if graph.paths[identity].startswith(wrapped + "."):
                raise PlanningError("Unit would split an atomic wrapper", component=choice.name, where=wrapped)
    covered = set().union(*(_descendants(graph, identity) for identity in targets))
    block_names = set().union(*(graph.tensors(identity) & eligible for identity in targets))
    outside = set().union(
        *(graph.members.get(identity, set()) for identity in graph.modules if identity not in covered)
    )
    tied = block_names & outside
    if tied:
        raise PlanningError(f"block/outside-block tie: {sorted(tied)}", component=choice.name)
    resident = 0 if grouped or transport is Transport.ALLGATHER else min(counts.get(choice.role, 0), len(targets))
    if transport is Transport.ALLGATHER and choice.setting.resident_layers:
        raise PlanningError("AllGather cannot use resident layers", component=choice.name)
    if resident:
        counts[choice.role] -= resident
    result = []
    if resident:
        names = set().union(*(graph.tensors(identity) & eligible for identity in targets[:resident]))
        result.append(_make_unit(graph, UnitKind.RESIDENT_LAYERS, targets[:resident], names, transport))
        if resident == len(targets):
            events.append(
                PlanEvent(
                    "unit_resident",
                    {
                        "component": choice.name,
                        "unit": result[-1].unit_id,
                        "reason": "resident_layers_cover_all_blocks",
                    },
                )
            )
    for order, identity in enumerate(targets[resident:]):
        result.append(
            _make_unit(
                graph,
                UnitKind.GROUP if grouped else UnitKind.BLOCK,
                (identity,),
                set(graph.tensors(identity) & eligible),
                transport,
                order,
            )
        )
    if choice.role != "dit" and not grouped:
        root_direct = set().union(*(graph.members.get(root, set()) for root in graph.roots))
        remainder_eligible = eligible - root_direct
        for root in graph.roots:
            for identity in graph.children[root]:
                result.extend(_remainders(graph, identity, covered, block_names, remainder_eligible))
    return _merge_ties(graph, result)


def _remainders(
    graph: _OwnedGraph,
    identity: int,
    covered: set[int],
    block_names: set[str],
    eligible: set[str],
) -> list[Unit]:
    """Find non-DiT child remainders without making registered containers Units."""
    if identity in covered:
        return []
    if (
        isinstance(graph.modules[identity], (nn.ModuleList, nn.ModuleDict, nn.ParameterList))
        or _descendants(graph, identity) & covered
    ):
        return [
            unit
            for child in graph.children[identity]
            for unit in _remainders(graph, child, covered, block_names, eligible)
        ]
    names = set(graph.tensors(identity) & eligible) - block_names
    if not any(graph.extents[name] for name in names):
        return []
    return [_make_unit(graph, UnitKind.REMAINDER, (identity,), names, Transport.RANK_LOCAL)]


def _merge_ties(graph: _OwnedGraph, units: list[Unit]) -> list[Unit]:
    """Merge intersecting canonical memberships, preserving the earliest Unit ID."""
    merged: list[Unit] = []
    for unit in units:
        overlaps = [index for index, previous in enumerate(merged) if set(unit.tensors) & set(previous.tensors)]
        if not overlaps:
            merged.append(unit)
            continue
        first = overlaps[0]
        members = [merged[index] for index in overlaps] + [unit]
        earliest = members[0]
        roots = tuple(dict.fromkeys(path for member in members for path in member.roots))
        names = {name for member in members for name in member.tensors}
        root_ids = [identity for identity in graph.modules if graph.paths[identity] in roots]
        combined = _make_unit(graph, earliest.kind, root_ids, names, earliest.transport, earliest.order)
        merged[first] = replace(combined, unit_id=earliest.unit_id)
        merged = [previous for index, previous in enumerate(merged) if index not in overlaps[1:]]
    streaming_order = 0
    for index, unit in enumerate(merged):
        if unit.trigger is Trigger.RING:
            merged[index] = replace(unit, order=streaming_order)
            streaming_order += 1
    return merged


class UnifiedOffloader:
    """Plan placement without holding any model or runtime resources."""

    def __init__(self, ctx: StartupContext, *, select: _Select = resolve_selection) -> None:
        """Keep the startup context until planning and preparation are requested."""
        self.ctx = ctx
        self._select = select

    def plan(self, catalog: ComponentCatalog, topology: Topology, policy: OffloadPolicy | None) -> PlacementPlan:
        """Return immutable placement, rejecting invalid groups, ties and local fit.

        Only discovery writes catalog state. Selection receives actual configuration
        facts; layouts and identities never depend on capacity or process IDs.
        """
        catalog.require_complete()
        refs = [
            ComponentRef(name, catalog.entries[name].decl.role, catalog.entries[name].hsdp_managed)
            for name in catalog.declaration_order
        ]
        selected: dict[str, SelectedComponent] = {}
        unmatched: frozenset[str] = frozenset()
        resident_counts: dict[str, int] = {}
        if policy is not None:
            if policy.pending_resident_layers:
                raise PlanningError("pending resident layers must be resolved by startup before planning")
            selection = self._select(
                policy,
                refs,
                pipeline=self.ctx.custom_pipeline_name or self.ctx.od_config.model_class_name or "",
                data_parallel_size=self.ctx.od_config.parallel_config.data_parallel_size or 1,
                enable_prompt_embed_cache=self.ctx.od_config.enable_prompt_embed_cache,
            )
            selected = {item.name: item for item in selection.selected}
            unmatched = frozenset(selection.unmatched)
            resident_counts = dict(selection.resident_layers)
        discovered = discover_blocks(catalog)
        units: dict[str, Unit] = {}
        events: list[PlanEvent] = []
        estimates: dict[str, _HostShardRequest] = {}
        for ref in refs:
            if ref.name not in selected:
                continue
            choice = selected[ref.name]
            transport = Transport(choice.setting.weight_transfer.value)
            if transport is Transport.ALLGATHER:
                estimates[ref.name] = _estimate_group(catalog, ref.name, topology, self.ctx.rank)
            graph = _OwnedGraph(pipeline_of(catalog), catalog, ref.name)
            candidates = _partition(graph, choice, discovered[ref.name], resident_counts, transport, events)
            units.update((unit.unit_id, unit) for unit in candidates)
        yielders = {}
        for unit_id, unit in tuple(units.items()):
            if unit.trigger is Trigger.RING:
                continue
            local = _yielders(unit.component, catalog.entries[unit.component].decl.role, refs, set(selected))
            if local:
                yielders[unit_id] = local
            else:
                del units[unit_id]
                events.append(
                    PlanEvent(
                        "unit_resident",
                        {
                            "component": unit.component,
                            "unit": unit_id,
                            "reason": "no_yielding_component",
                        },
                    )
                )
        _validate_alias_owners(catalog, {(u.component, name) for u in units.values() for name in u.tensors})
        movable = {unit.component for unit in units.values()}
        triggers = frozenset(name for names in yielders.values() for name in names if name not in movable)
        tensors = {tensor.name: tensor for entry in catalog.entries.values() for tensor in entry.tensors}
        shard_bytes = {}
        for unit_id, unit in tuple(units.items()):
            if unit.transport is Transport.ALLGATHER:
                device_bytes, slot_bytes = shard_layout(
                    [tensors[name] for name in unit.tensors], estimates[unit.component].group_size
                )
                units[unit_id] = replace(unit, device_bytes=device_bytes)
                shard_bytes[unit_id] = slot_bytes
        estimates = {
            name: estimate
            for name, estimate in estimates.items()
            if any(u.component == name and u.transport is Transport.ALLGATHER for u in units.values())
        }
        if estimates:
            _check_component_fit(catalog, topology, self.ctx.rank, units)
        rings = plan_rings(units, shard_bytes)
        components = {}
        placements = {}
        resident_bytes = 0
        fs = topology.coordinates[self.ctx.rank].fs
        owners = {name: unit for unit in units.values() for name in unit.tensors}
        for name, entry in catalog.entries.items():
            component_units = tuple(unit.unit_id for unit in units.values() if unit.component == name)
            estimate = estimates.get(name)
            component_choice = selected.get(name)
            components[name] = ComponentPlacement(
                name,
                entry.decl.role,
                component_choice is not None,
                component_choice.setting.mode.value if component_choice is not None else None,
                Transport(component_choice.setting.weight_transfer.value) if component_choice is not None else None,
                component_units,
                tuple(t.name for t in entry.tensors if t.name not in owners),
                entry.hsdp_managed,
                estimate.cold_start if estimate else None,
                estimate.group_size if estimate else None,
                estimate.group_index if estimate else None,
                not entry.hsdp_managed and not component_units,
                discovered[name],
            )
            for tensor in entry.tensors:
                owner = owners.get(tensor.name)
                placement = (
                    TensorPlacement(
                        "host",
                        owner.unit_id,
                        owner.transport,
                        "sharded" if owner.transport is Transport.ALLGATHER else "local",
                    )
                    if owner
                    else TensorPlacement("hsdp" if entry.hsdp_managed else "device", None, None, None)
                )
                for alias in (tensor.name, *tensor.aliases):
                    placements[alias] = placement
                if owner is None:
                    span = storage_span(tensor.shape, tensor.dtype, tensor.stride)
                    divisor = fs.size if entry.hsdp_managed and fs is not None else 1
                    resident_bytes += (span + divisor - 1) // divisor
            if policy is not None:
                backend = "shard" if estimate else "local" if component_units else "none"
                events.append(
                    PlanEvent(
                        "component_plan",
                        {
                            "component": name,
                            "role": entry.decl.role,
                            "key": selected[name].key if name in selected else "none",
                            "mode": selected[name].setting.mode.value if name in selected else "none",
                            "transfer": selected[name].setting.weight_transfer.value if name in selected else "none",
                            "units": len(component_units),
                            "unit_kinds": tuple(dict.fromkeys(units[u].kind.value for u in component_units)),
                            "trigger": tuple(dict.fromkeys(units[u].trigger.value for u in component_units)),
                            "cold_path": estimate.cold_start if estimate else "none",
                            "backend": backend,
                            "cold_start": estimate.cold_start if estimate else "none",
                            "fully_resident": components[name].fully_resident,
                        },
                    )
                )
        use_bytes = {
            name: sum(u.device_bytes for u in units.values() if u.component == name and u.trigger is Trigger.USE)
            for name in components
        }
        dit_peak = max((size for name, size in use_bytes.items() if components[name].role == "dit"), default=0)
        encoder_peak = sum(size for name, size in use_bytes.items() if components[name].role in _ENCODERS)
        vae_peak = max((size for name, size in use_bytes.items() if components[name].role == "vae"), default=0)
        demand = DeviceDemand(
            resident_bytes,
            sum(prod(slot.shape) * slot.dtype.itemsize for slot in catalog.overlay_slots),
            sum(ring.buffer_bytes for ring in rings.values()),
            2 * max(shard_bytes.values(), default=0) + sum(spec.group_size * 8 for spec in estimates.values()),
            catalog.write_transient.adapter_delta_bytes + _quant_scratch(catalog),
            max(dit_peak, encoder_peak + vae_peak),
        )
        request = _HostRequest(
            tuple(
                _HostUnitRequest(
                    u.unit_id, u.component, "sharded" if u.transport is Transport.ALLGATHER else "local", u.tensors
                )
                for u in units.values()
            ),
            MappingProxyType(estimates),
            2 * 256 * 1024**2 if units else 0,
            max(
                catalog.write_transient.quant_layer_bytes,
                max(
                    (storage_span(tensors[name].shape, tensors[name].dtype, tensors[name].stride) for name in owners),
                    default=0,
                )
                + catalog.write_transient.adapter_delta_bytes,
            ),
            all(entry.shapes_final for entry in catalog.entries.values() if not entry.hsdp_managed),
        )
        registration = tuple(u.unit_id for u in units.values() if u.trigger is Trigger.RING)
        registration += tuple(u.unit_id for u in units.values() if u.kind is UnitKind.RESIDENT_LAYERS)
        registration += tuple(
            sorted(
                u.unit_id for u in units.values() if u.trigger is Trigger.USE and u.kind is not UnitKind.RESIDENT_LAYERS
            )
        )
        result = PlacementPlan(
            components,
            units,
            rings,
            yielders,
            triggers,
            demand,
            registration,
            policy.host.pin_cpu_memory if policy is not None else True,
            policy.host.registration_limit_bytes if policy is not None else 0,
            catalog,
            tensors,
            placements,
            request,
            unmatched,
            rank=self.ctx.rank,
            _events=tuple(events),
        )
        for event in result.describe():
            from vllm_omni.diffusion.weight_management.observability import log_event

            log_event(logger, event.event, level=logging.INFO, **event.fields)
        return result

    def prepare_materialization(
        self, model: nn.Module, plan: PlacementPlan, storage: HostStorage
    ) -> UnifiedLoadTransaction:
        """Admit device capacity and return the owning resident/module transaction."""
        from vllm_omni.diffusion.weight_management.offload.transaction import prepare_resident

        return prepare_resident(self.ctx, model, plan, storage)

    def setup_compile(self, model: nn.Module, catalog: ComponentCatalog, runtime: OffloadRuntime) -> None:
        """Compile committed catalog targets through the generic setup boundary."""
        from vllm_omni.diffusion.weight_management.offload.compile_setup import setup_compile

        setup_compile(self.ctx, model, catalog, runtime)
