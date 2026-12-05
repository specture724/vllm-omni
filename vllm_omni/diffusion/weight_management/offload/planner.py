# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Resource-free no-policy planning and resident transaction entry points."""

from __future__ import annotations

from math import prod
from types import MappingProxyType
from typing import TYPE_CHECKING

from torch import nn

from vllm_omni.diffusion.weight_management.components import ComponentCatalog, TensorDecl
from vllm_omni.diffusion.weight_management.errors import StackUnavailableError
from vllm_omni.diffusion.weight_management.interfaces import HostStorage, OffloadRuntime, StartupContext, Topology
from vllm_omni.diffusion.weight_management.offload.plan import (
    ComponentPlacement,
    DeviceDemand,
    PlacementPlan,
    TensorPlacement,
    _ResidentHostRequest,
    storage_span,
)

if TYPE_CHECKING:
    from vllm_omni.diffusion.weight_management.offload.transaction import UnifiedLoadTransaction
    from vllm_omni.diffusion.weight_management.policy import OffloadPolicy


class UnifiedOffloader:
    """Plan placement without holding any model or runtime resources."""

    def __init__(self, ctx: StartupContext) -> None:
        """Keep the startup context until planning and preparation are requested."""
        self.ctx = ctx

    def plan(self, catalog: ComponentCatalog, topology: Topology, policy: OffloadPolicy | None) -> PlacementPlan:
        """Plan complete resident ownership without discovery, telemetry or allocation."""
        catalog.require_complete()
        if policy is not None:
            raise StackUnavailableError("offload policies require RFC 04-3")
        components = {}
        tensors: dict[str, TensorDecl] = {}
        placements: dict[str, TensorPlacement] = {}
        resident_bytes = 0
        fs = topology.coordinates[self.ctx.rank].fs
        for name, entry in catalog.entries.items():
            components[name] = ComponentPlacement(
                name,
                entry.decl.role,
                False,
                None,
                None,
                (),
                tuple(t.name for t in entry.tensors),
                entry.hsdp_managed,
                None,
                None,
                None,
                not entry.hsdp_managed,
                (),
            )
            for tensor in entry.tensors:
                tensors[tensor.name] = tensor
                placement = TensorPlacement("hsdp" if entry.hsdp_managed else "device", None, None, None)
                for alias in (tensor.name, *tensor.aliases):
                    placements[alias] = placement
                span = storage_span(tensor.shape, tensor.dtype, tensor.stride)
                divisor = fs.size if entry.hsdp_managed and fs is not None else 1
                resident_bytes += (span + divisor - 1) // divisor
        demand = DeviceDemand(
            resident_bytes,
            sum(prod(slot.shape) * slot.dtype.itemsize for slot in catalog.overlay_slots),
            0,
            0,
            catalog.write_transient.adapter_delta_bytes + catalog.write_transient.quant_layer_bytes,
            0,
        )
        request = _ResidentHostRequest(
            (),
            MappingProxyType({}),
            0,
            catalog.write_transient.quant_layer_bytes,
            all(entry.shapes_final for entry in catalog.entries.values()),
        )
        return PlacementPlan(
            components, {}, {}, {}, frozenset(), demand, (), True, 0, catalog, tensors, placements, request
        )

    def prepare_materialization(
        self, model: nn.Module, plan: PlacementPlan, storage: HostStorage
    ) -> UnifiedLoadTransaction:
        """Admit device capacity and return the owning resident load transaction."""
        from vllm_omni.diffusion.weight_management.offload.transaction import prepare_resident

        return prepare_resident(self.ctx, model, plan, storage)

    def setup_compile(self, model: nn.Module, catalog: ComponentCatalog, runtime: OffloadRuntime) -> None:
        """Reject compilation until the owning compile setup unit is implemented."""
        raise StackUnavailableError("unified compilation requires RFC 04-8")
