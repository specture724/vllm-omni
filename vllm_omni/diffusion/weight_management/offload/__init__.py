# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unified resident Offloader factory and public placement types."""

from vllm_omni.diffusion.weight_management.interfaces import StartupContext
from vllm_omni.diffusion.weight_management.offload.plan import PlacementPlan, Unit
from vllm_omni.diffusion.weight_management.offload.planner import UnifiedOffloader

HOOK_NAMES = frozenset({"_weight_stack_ring", "_weight_stack_use", "_weight_stack_trigger"})

__all__ = ["create_offloader", "PlacementPlan", "Unit", "HOOK_NAMES"]


def create_offloader(ctx: StartupContext) -> UnifiedOffloader:
    """Create a resource-free Offloader for one startup context."""
    return UnifiedOffloader(ctx)
