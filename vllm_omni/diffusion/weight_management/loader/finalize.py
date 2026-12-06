# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Select whole-model finalization before planning, then run it before seal."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from torch import nn

from vllm_omni.diffusion.weight_management.components import ComponentCatalog
from vllm_omni.diffusion.weight_management.errors import ConstructionError
from vllm_omni.diffusion.weight_management.interfaces import StartupContext


@dataclass(frozen=True)
class FinalizationOperation:
    """Selected work and canonical tensors it may wholly replace.

    The callback owns temporary allocation outside sleep pools. It enters
    ``ctx.memory_pools.weights()`` for new permanent device tensors only.
    """

    replacements: tuple[str, ...]
    run: Callable[[nn.Module, StartupContext], None]
    shapes_final: bool = True
    identity: str = ""


Selector = Callable[[nn.Module, StartupContext], FinalizationOperation | None]
OPERATIONS: dict[str, Selector] = {}


def register_finalization(name: str, select: Selector) -> None:
    """Register one authoritative selector; absent triggers perform no work."""
    if not name or name in OPERATIONS:
        raise ValueError(f"duplicate or empty finalization operation: {name!r}")
    OPERATIONS[name] = select


class FinalizationPlan:
    """Retain construction-time operation selection and replacement facts."""

    def __init__(self, model: nn.Module, ctx: StartupContext) -> None:
        """Resolve triggers once without allocating or inspecting weight values."""
        self.selected = tuple(
            (name, operation) for name, select in OPERATIONS.items() if (operation := select(model, ctx))
        )
        self.operations = tuple(operation for _, operation in self.selected)
        self.replacements = frozenset(name for operation in self.operations for name in operation.replacements)
        if len(self.replacements) != sum(len(operation.replacements) for operation in self.operations):
            raise ConstructionError("multiple finalizers replace the same tensor")

    def record(self, catalog: ComponentCatalog) -> None:
        """Attach selected canonical replacement/finality facts before planning."""
        names = {tensor.name for entry in catalog.entries.values() for tensor in entry.tensors}
        if self.replacements - names:
            raise ConstructionError(
                "finalizer replacements must name canonical tensors", where=", ".join(sorted(self.replacements - names))
            )
        for entry in catalog.entries.values():
            own = {tensor.name for tensor in entry.tensors}
            entry.finalize_replaced = tuple(sorted(set(entry.finalize_replaced) | own.intersection(self.replacements)))
            if any(
                not operation.shapes_final and own.intersection(operation.replacements) for operation in self.operations
            ):
                entry.shapes_final = False

    def run(self, model: nn.Module, ctx: StartupContext) -> None:
        """Execute the selected operations once in registration order."""
        for operation in self.operations:
            operation.run(model, ctx)

    def content_metadata(self, component: str, catalog: ComponentCatalog) -> list[dict[str, object]]:
        """Include operation names and resolved configuration identities in sharing keys."""
        names = {tensor.name for tensor in catalog.entries[component].tensors}
        return [
            {
                "operation": name,
                "identity": operation.identity,
                "replacements": sorted(names.intersection(operation.replacements)),
                "shapes_final": operation.shapes_final,
            }
            for name, operation in self.selected
            if names.intersection(operation.replacements)
        ]
