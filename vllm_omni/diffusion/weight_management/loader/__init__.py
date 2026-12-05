# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unified Loader factory; concrete construction is imported only when requested."""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm_omni.diffusion.weight_management.interfaces import StartupContext
from vllm_omni.diffusion.weight_management.loader.manifest import (
    ExpectedManifest,
    FinalEntry,
    FinalManifest,
    ManifestEntry,
    WriteGroup,
)

__all__ = [
    "ExpectedManifest",
    "FinalEntry",
    "FinalManifest",
    "ManifestEntry",
    "WriteGroup",
    "Preflight",
    "create_loader",
]

if TYPE_CHECKING:
    from vllm_omni.diffusion.weight_management.loader.loader import UnifiedLoader
    from vllm_omni.diffusion.weight_management.loader.reader import Preflight


def __getattr__(name: str) -> type[Preflight]:
    """Expose reader metadata without cycling through model-facing construction."""
    if name == "Preflight":
        from vllm_omni.diffusion.weight_management.loader.reader import Preflight

        return Preflight
    raise AttributeError(name)


def create_loader(ctx: StartupContext) -> UnifiedLoader:
    """Return a resource-free Loader; build_structure owns construction resources."""
    from vllm_omni.diffusion.weight_management.loader.loader import UnifiedLoader

    return UnifiedLoader(ctx)
