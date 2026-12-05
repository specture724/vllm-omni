# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Final-layout metadata passed from Loader preflight to host allocation."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass

import torch

from vllm_omni.diffusion.weight_management.components import ComponentCatalog
from vllm_omni.diffusion.weight_management.errors import PreflightError


@dataclass(frozen=True)
class ManifestEntry:
    """One canonical final tensor, including the storage extent of strided views."""

    name: str
    component: str
    kind: str
    shape: tuple[int, ...]
    dtype: torch.dtype
    stride: tuple[int, ...]
    nbytes: int
    aliases: tuple[str, ...]
    replaced_at_finalize: bool


@dataclass(frozen=True)
class ExpectedManifest:
    """Versioned, name-sorted projection of the final catalog; no live tensors."""

    version: int
    entries: tuple[ManifestEntry, ...]

    def component(self, name: str) -> tuple[ManifestEntry, ...]:
        """Return the canonical entries owned by a component."""
        return tuple(entry for entry in self.entries if entry.component == name)

    def digest(self, names: Iterable[str] | None = None) -> str:
        """Digest all entries or an exact set of canonical names in stable order."""
        selected = None if names is None else frozenset(names)
        if selected is not None and selected - {entry.name for entry in self.entries}:
            raise PreflightError("manifest digest requested unknown tensor names")
        entries = [
            {**asdict(entry), "dtype": str(entry.dtype)}
            for entry in sorted(self.entries, key=lambda entry: entry.name)
            if selected is None or entry.name in selected
        ]
        return metadata_digest({"version": self.version, "entries": entries})


def metadata_digest(value: object) -> str:
    """Hash canonical JSON metadata without checkpoint payloads or process state."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def expected_manifest(catalog: ComponentCatalog) -> ExpectedManifest:
    """Project canonical catalog tensors, excluding separately declared dynamic slots."""
    catalog.require_complete()
    entries = []
    for component, entry in catalog.entries.items():
        if not entry.shapes_final:
            raise PreflightError("native preflight requires final tensor shapes", component=component)
        for tensor in entry.tensors:
            if (
                len(tensor.shape) != len(tensor.stride)
                or any(size < 0 for size in tensor.shape)
                or any(stride < 0 for stride in tensor.stride)
            ):
                raise PreflightError("invalid final tensor layout", where=tensor.name, component=component)
            elements = (
                0
                if 0 in tensor.shape
                else 1 + sum((size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride))
            )
            entries.append(
                ManifestEntry(
                    tensor.name,
                    component,
                    tensor.kind,
                    tensor.shape,
                    tensor.dtype,
                    tensor.stride,
                    elements * torch.empty((), dtype=tensor.dtype, device="meta").element_size(),
                    tensor.aliases,
                    tensor.name in entry.finalize_replaced,
                )
            )
    return ExpectedManifest(1, tuple(sorted(entries, key=lambda entry: entry.name)))
