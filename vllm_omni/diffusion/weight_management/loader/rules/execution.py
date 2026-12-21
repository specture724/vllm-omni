# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Execute immutable rules through the existing construction/reader/writer seams."""

from __future__ import annotations

import fnmatch
from collections.abc import Iterable, Mapping
from functools import partial
from typing import Protocol

import regex
import torch
from torch import nn
from vllm.utils.import_utils import resolve_obj_by_qualname

from ...errors import ConstructionError, PreflightError
from .types import RuleTable, RuntimeDtype


class DtypeConfig(Protocol):
    """Configuration dtype consumed by an explicit constructor dtype rule."""

    dtype: torch.dtype | str | None


def constructor_dtype(
    table: RuleTable, config: Mapping[str, object] | DtypeConfig, argument: torch.dtype | str | None
) -> torch.dtype:
    """Resolve the explicit constructor dtype rule without inspecting model metadata."""
    value = argument
    if table.dtype.source == "fixed":
        value = table.dtype.dtype
    elif table.dtype.source == "config" or argument == "auto":
        if isinstance(config, Mapping):
            value = config.get("dtype", config.get("torch_dtype"))
        else:
            value = config.dtype
    if isinstance(value, str):
        value = getattr(torch, value.removeprefix("torch."), None)
    if value is None:
        value = torch.get_default_dtype()
    if not isinstance(value, torch.dtype) or not value.is_floating_point:
        raise ConstructionError("construction dtype must be a floating torch dtype", where=table.cls)
    return value


def _runtime_matches(rule: RuntimeDtype, name: str, platform: str) -> bool:
    """Match a parameter's module or any ancestor against a runtime dtype rule."""
    parts = name.split(".")[:-1]
    paths = ("", *(".".join(parts[:end]) for end in range(1, len(parts) + 1)))
    return (not rule.platforms or platform in rule.platforms) and any(
        fnmatch.fnmatchcase(path, rule.module) for path in paths
    )


def _dtype_override(table: RuleTable, name: str, stage: torch.dtype, platform: str) -> tuple[torch.dtype, str] | None:
    """The last runtime match overrides all checkpoint preservation rules."""
    for runtime in reversed(table.runtime_dtype):
        if _runtime_matches(runtime, name, platform):
            return runtime.dtype, runtime.value
    for rule in reversed(table.keep_fp32):
        if fnmatch.fnmatchcase(name, rule.pattern) and (not rule.stage_dtypes or stage in rule.stage_dtypes):
            return torch.float32, rule.value
    return None


def value_dtype(table: RuleTable, name: str, stage: torch.dtype, platform: str) -> tuple[torch.dtype, str]:
    """Resolve checkpoint dtype and rounding for both preflight and writes."""
    return _dtype_override(table, name, stage, platform) or (stage, "checkpoint")


def configuration(module: nn.Module) -> dict[str, object] | None:
    """Snapshot JSON configuration so config-derived values cannot reuse other bytes."""
    from diffusers import ModelMixin
    from transformers import PretrainedConfig

    config = module.config if isinstance(module, ModelMixin) else vars(module).get("config")
    if config is None:
        return None
    if isinstance(config, PretrainedConfig):
        return config.to_dict()
    if isinstance(config, Mapping):
        return dict(config)
    raise ConstructionError("rule configuration must be JSON mapping data or PretrainedConfig")


def convert_keys(table: RuleTable, tensors: Iterable[tuple[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """Apply ordered conversions to metadata or lazy tensor wrappers, never payloads."""
    from ..reader import _natural_key

    values: dict[str, torch.Tensor] = {}
    for name, tensor in tensors:
        if not any(regex.search(pattern, name) for pattern in table.ignore_on_load):
            values[name] = tensor
    for rule in table.conversions:
        if rule.kind == "rename":
            renamed: dict[str, torch.Tensor] = {}
            for name, tensor in values.items():
                target = regex.sub(rule.src, rule.dst, name)
                if target in renamed:
                    raise PreflightError("rule conversion produces duplicate key", where=target)
                renamed[target] = tensor
            values = renamed
        else:
            patterns = rule.srcs if rule.kind == "merge" else (rule.src,)
            groups: dict[str, list[list[str]]] = {}
            for index, pattern in enumerate(patterns):
                for name in sorted(values, key=_natural_key):
                    match = regex.fullmatch(pattern, name)
                    if match is None:
                        continue
                    target = match.expand(rule.dst)
                    groups.setdefault(target, [[] for _ in patterns])[index].append(name)
            if not groups:
                raise PreflightError("rule conversion inputs missing", where=rule.dst)
            outputs: dict[str, torch.Tensor] = {}
            for target, buckets in groups.items():
                if any(not bucket for bucket in buckets):
                    raise PreflightError("rule conversion inputs missing", where=target)
                names = [name for bucket in buckets for name in bucket]
                if len(set(names)) != len(names) or any(name not in values for name in names):
                    raise PreflightError("rule conversion consumes an input twice", where=target)
                operands = [values.pop(name) for name in names]
                try:
                    outputs[target] = (
                        torch.cat(operands, dim=rule.dim)
                        if rule.kind == "merge"
                        else torch.stack(operands, dim=rule.dim)
                    )
                except RuntimeError as exc:
                    raise PreflightError(f"invalid rule conversion layout: {exc}", where=target) from exc
            for target, value in outputs.items():
                if target in values:
                    raise PreflightError("rule conversion produces duplicate key", where=target)
                values[target] = value
    for alias, canonical in table.tied:
        if alias in values:
            if canonical not in values:
                values[canonical] = values[alias]
            del values[alias]
    return values


def transform_values(
    table: RuleTable,
    values: dict[str, torch.Tensor],
    device: torch.device,
    meta_targets: Mapping[str, torch.Tensor] | None = None,
) -> dict[str, torch.Tensor]:
    """Execute declared final-storage transforms, including device-specific callbacks."""
    from ..reader import lazy_transform

    for rule in table.write_transforms:
        for target in rule.targets:
            if meta_targets is not None and target in meta_targets:
                for source in rule.sources:
                    values.pop(source, None)
                values[target] = meta_targets[target]
                continue
            if rule.kind == "fold_weight_norm":
                if len(rule.sources) != 2 or any(name not in values for name in rule.sources):
                    raise PreflightError("weight norm transform requires g/v sources", where=target)
                g, v = (values.pop(name) for name in rule.sources)
                value = lazy_transform(
                    partial(torch._weight_norm, dim=rule.dim), (v, g), device if rule.on_execution_device else None
                )
            else:
                if target not in values:
                    raise PreflightError("write transform target missing", where=target)
                value = values[target]
                if rule.kind == "transpose":
                    operation = partial(torch.transpose, dim0=rule.dims[0], dim1=rule.dims[1])
                elif rule.kind == "reshape":
                    operation = partial(torch.reshape, shape=rule.shape)
                else:
                    operation = resolve_obj_by_qualname(rule.fn)
                if rule.kind == "custom" or rule.on_execution_device:
                    value = lazy_transform(operation, (value,), device if rule.on_execution_device else None)
                else:
                    value = operation(value)
            values[target] = value
    return values
