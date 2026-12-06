# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Loader lifecycle integration for the existing outermost-DiT HSDP mechanism."""

from __future__ import annotations

from torch import nn

from vllm_omni.diffusion.weight_management.components import ComponentCatalog
from vllm_omni.diffusion.weight_management.errors import ConstructionError
from vllm_omni.diffusion.weight_management.interfaces import StartupContext
from vllm_omni.diffusion.weight_management.loader.catalog import _resolve


class HSDPPlan:
    """Keep HSDP ownership facts separate from host storage and offload policy."""

    def __init__(self, model: nn.Module, ctx: StartupContext) -> None:
        """Reuse outermost-DiT discovery without sharding or allocating device state."""
        self.ctx = ctx
        self.components: frozenset[str] = frozenset()
        self.roots: tuple[nn.Module, ...] = ()
        parallel = getattr(ctx.od_config, "parallel_config", None)
        if not getattr(parallel, "use_hsdp", False):
            return
        from vllm_omni.diffusion.model_loader.diffusers_loader import ModuleDiscovery

        self.discovered = ModuleDiscovery.discover(model)
        _, roots = self.discovered.outermost_dits()
        if not roots:
            raise ConstructionError("No DiT modules discovered for HSDP sharding")
        for root in roots:
            if not getattr(root, "_hsdp_shard_conditions", None):
                raise ConstructionError(f"Model {type(root).__name__} has no _hsdp_shard_conditions defined")
        self.roots = tuple(roots)

    def record(self, model: nn.Module, catalog: ComponentCatalog) -> None:
        """Mark complete component ownership under outermost DiTs before planning."""
        descendants = {id(module) for root in self.roots for module in root.modules()}
        managed = []
        for name, entry in catalog.entries.items():
            ownership = {id(_resolve(model, tensor.module)) in descendants for tensor in entry.tensors}
            if len(ownership) > 1:
                raise ConstructionError("component crosses an HSDP ownership boundary", component=name)
            if ownership == {True}:
                entry.hsdp_managed = True
                managed.append(name)
        self.components = frozenset(managed)

    def finalize(self, *, quantized: bool) -> None:
        """Prepare FP8 and shard loaded CPU state inside the permanent weights pool."""
        if not self.roots:
            return
        from vllm_omni.diffusion.distributed.hsdp import HSDPInferenceConfig, apply_hsdp_to_model

        parallel = self.ctx.od_config.parallel_config
        config = HSDPInferenceConfig(
            enabled=True,
            hsdp_replicate_size=parallel.hsdp_replicate_size,
            hsdp_shard_size=parallel.hsdp_shard_size,
            param_dtype=self.ctx.od_config.dtype,
        )
        with self.ctx.memory_pools.weights():
            if quantized:
                from vllm_omni.diffusion.quantization.hsdp_fp8 import prepare_fp8_layers_for_fsdp

                for root in self.roots:
                    prepare_fp8_layers_for_fsdp(root)
            for root in self.roots:
                apply_hsdp_to_model(root, config, target_device=self.ctx.device)
