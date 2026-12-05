# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Immutable resident/module placement metadata and lifecycle checks."""

from __future__ import annotations

import enum
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Literal, NoReturn

import torch

from vllm_omni.diffusion.weight_management.components import ComponentCatalog, TensorDecl
from vllm_omni.diffusion.weight_management.errors import LifecycleError
from vllm_omni.diffusion.weight_management.interfaces import AllGatherGroups


class UnitKind(enum.Enum):
    """Partition represented by a transfer Unit."""

    MODULE = "module"
    BLOCK = "block"
    GROUP = "group"
    RESIDENT_LAYERS = "resident"
    REMAINDER = "remainder"


class Trigger(enum.Enum):
    """Event that makes a Unit available."""

    USE = "use"
    RING = "ring"


class Transport(enum.Enum):
    """Source-to-device transfer mechanism."""

    RANK_LOCAL = "rank-local"
    ALLGATHER = "allgather"


@dataclass(frozen=True)
class TensorExtent:
    """Canonical tensor layout and storage span."""

    name: str
    shape: tuple[int, ...]
    dtype: torch.dtype
    stride: tuple[int, ...]
    nbytes: int


@dataclass(frozen=True)
class Unit:
    """Disjoint transfer partition with canonical roots and tensor names."""

    unit_id: str
    component: str
    kind: UnitKind
    trigger: Trigger
    transport: Transport
    roots: tuple[str, ...]
    hook_targets: tuple[str, ...]
    tensors: tuple[str, ...]
    nbytes: int
    device_bytes: int
    order: int


@dataclass(frozen=True)
class ComponentPlacement:
    """Placement facts published for one catalog component."""

    name: str
    role: str
    selected: bool
    mode: Literal["module", "layer"] | None
    weight_transfer: Transport | None
    units: tuple[str, ...]
    resident_tensors: tuple[str, ...]
    hsdp_managed: bool
    cold_start: Literal["thin", "full_then_trim"] | None
    group_size: int | None
    group_index: int | None
    fully_resident: bool
    discovered_blocks: tuple[str, ...]


@dataclass(frozen=True)
class RingPlan:
    """Fixed Transport ring layout and expected successors."""

    transport: Transport
    buffer_bytes: int
    units: tuple[str, ...]
    successors: Mapping[str, str | None]
    shard_slot_bytes: int

    def __post_init__(self) -> None:
        """Snapshot successors so caller mutation cannot change a plan."""
        object.__setattr__(self, "successors", MappingProxyType(dict(self.successors)))


@dataclass(frozen=True)
class DeviceDemand:
    """Independent permanent and peak transient device admission terms."""

    resident_bytes: int
    overlay_bytes: int
    ring_bytes: int
    shard_slot_bytes: int
    write_transient_bytes: int
    service_use_bytes: int


@dataclass(frozen=True)
class TensorPlacement:
    """Residency and optional transfer ownership of one canonical tensor."""

    residency: Literal["host", "device", "hsdp"]
    unit_id: str | None
    transport: Transport | None
    backend: Literal["local", "sharded"] | None


@dataclass(frozen=True)
class _HostUnitRequest:
    """Canonical component tensors assigned to one private host Unit."""

    unit_id: str
    component: str
    backend: Literal["local"]
    tensors: tuple[str, ...]


@dataclass(frozen=True)
class _HostRequest:
    """Offloader-owned values satisfying the structural host request contract."""

    units: tuple[_HostUnitRequest, ...]
    sharded: Mapping[str, NoReturn]
    staging_bytes: int
    transient_bytes: int
    shapes_final: bool


@dataclass(frozen=True)
class PlacementPlan:
    """Placement snapshot, mutable only for one-time group confirmation."""

    components: Mapping[str, ComponentPlacement]
    units: Mapping[str, Unit]
    rings: Mapping[Transport, RingPlan]
    yielders: Mapping[str, frozenset[str]]
    triggers: frozenset[str]
    device_demand: DeviceDemand
    registration_order: tuple[str, ...]
    pin_cpu_memory: bool
    registration_limit_bytes: int
    _catalog: ComponentCatalog = field(repr=False)
    _tensors: Mapping[str, TensorDecl] = field(repr=False)
    _placements: Mapping[str, TensorPlacement] = field(repr=False)
    _request: _HostRequest = field(repr=False)
    _unmatched: frozenset[str] = field(default=frozenset(), repr=False)
    _bound: bool = field(default=False, init=False, repr=False)

    def __post_init__(self) -> None:
        """Freeze all mapping snapshots independently of their input dictionaries."""
        for name in ("components", "units", "rings", "yielders", "_tensors", "_placements"):
            object.__setattr__(self, name, MappingProxyType(dict(getattr(self, name))))

    def placement(self, tensor_name: str) -> TensorPlacement:
        """Resolve a canonical or alias name, failing on unknown tensors."""
        try:
            return self._placements[tensor_name]
        except KeyError as exc:
            raise LifecycleError("unknown placement tensor", where=tensor_name) from exc

    def host_request(self) -> _HostRequest:
        """Return private host Units and bounded staging/transient demand."""
        return self._request

    def collective_signature(self) -> dict[str, str]:
        """Return a detached transport-picklable signature snapshot."""
        return {}

    def unmatched_policy_keys(self) -> frozenset[str]:
        """Return local strict misses for replica-wide point-1 confirmation."""
        return self._unmatched

    def bind_groups(self, groups: AllGatherGroups) -> None:
        """Confirm the plan once, without groups for rank-local placement."""
        if self._bound:
            raise LifecycleError("placement groups already bound")
        object.__setattr__(self, "_bound", True)

    def cold_start(self, component: str) -> Literal["thin", "full_then_trim"] | None:
        """Return a known component's cold path, or fail for unknown components."""
        try:
            return self.components[component].cold_start
        except KeyError as exc:
            raise LifecycleError("unknown placement component", component=component) from exc

    def sharded_tensor_names(self) -> frozenset[str]:
        """Return no host-sharded tensors for a resident plan."""
        return frozenset()

    def describe(self) -> tuple[()]:
        """Return no structured events before the policy event schema is supplied."""
        return ()


def storage_span(shape: tuple[int, ...], dtype: torch.dtype, stride: tuple[int, ...]) -> int:
    """Calculate a nonnegative-strided tensor's storage span without allocating."""
    return 0 if 0 in shape else (1 + sum((size - 1) * step for size, step in zip(shape, stride))) * dtype.itemsize


def unit_layout(tensors: Sequence[TensorDecl]) -> tuple[tuple[tuple[TensorExtent, int], ...], int]:
    """Pack canonical extents in dtype/name order with 256-byte dtype groups."""
    offset = 0
    previous = None
    layout = []
    for tensor in sorted(tensors, key=lambda tensor: (str(tensor.dtype), tensor.name)):
        if tensor.dtype != previous:
            offset = (offset + 255) // 256 * 256
            previous = tensor.dtype
        itemsize = tensor.dtype.itemsize
        offset = (offset + itemsize - 1) // itemsize * itemsize
        extent = TensorExtent(
            tensor.name,
            tensor.shape,
            tensor.dtype,
            tensor.stride,
            storage_span(tensor.shape, tensor.dtype, tensor.stride),
        )
        layout.append((extent, offset))
        offset += extent.nbytes
    return tuple(layout), (offset + 255) // 256 * 256
