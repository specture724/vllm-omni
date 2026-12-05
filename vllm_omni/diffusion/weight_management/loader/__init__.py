# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unified Loader factory; concrete construction is imported only when requested."""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm_omni.diffusion.weight_management.interfaces import StartupContext

if TYPE_CHECKING:
    from vllm_omni.diffusion.weight_management.loader.loader import UnifiedLoader


def create_loader(ctx: StartupContext) -> UnifiedLoader:
    """Return a resource-free Loader; build_structure owns construction resources."""
    from vllm_omni.diffusion.weight_management.loader.loader import UnifiedLoader

    return UnifiedLoader(ctx)
