# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Enumerate real registry construction results and serialize support evidence.

Resources supply checkpoint-free StartupContexts. Missing resources and failed
construction retain distinct rows; the matrix neither migrates nor enables models.
"""

from __future__ import annotations

import json
from collections.abc import Collection, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

from vllm_omni.diffusion.weight_management.components import Role
from vllm_omni.diffusion.weight_management.errors import (
    ConstructionError,
    LifecycleError,
    StackUnavailableError,
    WeightStackError,
)
from vllm_omni.diffusion.weight_management.interfaces import StartupContext, WeightStack
from vllm_omni.diffusion.weight_management.loader import create_loader
from vllm_omni.diffusion.weight_management.startup import process_weight_stack


@dataclass(frozen=True)
class ConstructionResult:
    """One registry name's construction, diagnostic locations, and catalog facts."""

    status: Literal["success", "failed", "not_attempted"]
    failure: str | None = None
    error_type: str | None = None
    message: str | None = None
    locations: tuple[str, ...] = ()
    ownership_violations: tuple[str, ...] = ()
    dtype_violations: tuple[str, ...] = ()
    missing_rules: tuple[str, ...] = ()
    components: tuple[tuple[str, Role], ...] = ()


def _portable(value: str, ctx: StartupContext) -> str:
    """Remove machine/resource roots from evidence while retaining source locations."""
    from vllm import __file__ as vllm_source

    value = value.replace(str(Path(vllm_source).resolve().parent) + "/", "vllm/")
    resource = getattr(ctx.od_config, "model", None)
    if isinstance(resource, str) and resource:
        value = value.replace(resource, "<resource>")
    return value.replace(str(Path(__file__).resolve().parents[4]) + "/", "")


def construction_matrix(
    resources: Mapping[str, StartupContext], *, expected_weight_bearing: Collection[str] = ()
) -> dict[str, ConstructionResult]:
    """Attempt every supplied registry resource, retaining explicit missing rows.

    expected_weight_bearing identifies resource cases that must actually construct
    components, independently of Loader's valid tensorless-rank semantics.
    Require the worker-owned unified process selection. Each attempted context
    closes before the next opens. Unknown resource keys raise LifecycleError.
    """
    from vllm_omni.diffusion.registry import DiffusionModelRegistry

    if process_weight_stack() is not WeightStack.UNIFIED:
        raise LifecycleError("construction matrix requires the unified process stack")
    names = DiffusionModelRegistry.get_supported_archs()
    unknown = (set(resources) | set(expected_weight_bearing)) - names
    if unknown:
        raise LifecycleError(f"matrix resources name unknown pipelines: {sorted(unknown)}")
    result: dict[str, ConstructionResult] = {}
    for name in sorted(names):
        ctx = resources.get(name)
        if ctx is None:
            result[name] = ConstructionResult(
                "not_attempted", "missing_resource", message="no checkpoint-free resource config", locations=(name,)
            )
            continue
        loader = create_loader(ctx)
        catalog = None
        try:
            _, catalog = loader.build_structure()
            catalog.require_complete()
            if name in expected_weight_bearing and not catalog.entries:
                raise ConstructionError(
                    "resource expected weight-bearing structure, but constructor built none", where=name
                )
            result[name] = ConstructionResult(
                "success",
                components=tuple(
                    (component, catalog.entries[component].decl.role) for component in catalog.declaration_order
                ),
            )
        except Exception as error:
            violations = loader.context.trap.violations if loader.context is not None else []
            message = _portable(error.what if isinstance(error, WeightStackError) else str(error), ctx)
            locations = tuple(_portable(item.where, ctx) for item in violations)
            if isinstance(error, WeightStackError) and error.where is not None:
                locations = tuple(dict.fromkeys((*locations, _portable(error.where, ctx))))
            missing = (
                (message.removeprefix("missing checked-in rule table for "),)
                if message.startswith("missing checked-in rule table for ")
                else ()
            )
            failure = (
                "empty_structure"
                if message.startswith("resource expected weight-bearing structure")
                else "read_trap"
                if violations
                else "missing_rule"
                if missing
                else "unavailable_stage"
                if isinstance(error, StackUnavailableError)
                else "incomplete"
                if catalog is not None
                else "construction"
            )
            result[name] = ConstructionResult(
                "failed",
                failure,
                type(error).__name__,
                message,
                locations,
                catalog.ownership_violations if catalog is not None else (),
                catalog.dtype_violations if catalog is not None else (),
                missing,
                tuple((component, catalog.entries[component].decl.role) for component in catalog.declaration_order)
                if catalog is not None
                else (),
            )
        finally:
            loader.close()
    return result


def write_structure_matrix(path: Path, results: Mapping[str, ConstructionResult]) -> None:
    """Write deterministic JSON evidence from an already-executed registry matrix."""
    path.write_text(
        json.dumps({name: asdict(result) for name, result in sorted(results.items())}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
