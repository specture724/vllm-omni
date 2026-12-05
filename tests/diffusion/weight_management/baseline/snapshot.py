# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Bounded logical-value snapshots of module trees and explicitly declared data.

Object aliases and shared-storage aliases are distinct. Storage offsets and
strides describe views; hashes exclude undefined bytes in storage gaps.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from fnmatch import fnmatchcase
from operator import attrgetter
from typing import Any

import torch
from torch import nn

from tests.diffusion.weight_management.baseline.exceptions import EXCEPTIONS, ComparisonException

Snapshot = dict[str, Any]


def _tiles(tensor: torch.Tensor, limit: int) -> Iterator[torch.Tensor]:
    """Yield logical-order views containing at most limit elements, without flattening."""
    if tensor.numel() <= limit:
        yield tensor
        return
    dimension = next(i for i, size in enumerate(tensor.shape) if size > 1)
    count = max(1, limit // (tensor.numel() // tensor.shape[dimension]))
    for start in range(0, tensor.shape[dimension], count):
        yield from _tiles(tensor.narrow(dimension, start, min(count, tensor.shape[dimension] - start)), limit)


def _hash(tensor: torch.Tensor, limit: int) -> str:
    """Hash bounded compact byte views, preserving bfloat16/float8 bit patterns."""
    digest = hashlib.sha256()
    for tile in _tiles(tensor.detach(), limit):
        compact = torch.empty(tile.numel(), dtype=tile.dtype, device="cpu")
        compact.copy_(tile.reshape(-1))
        digest.update(compact.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def snapshot_model(
    model: nn.Module,
    *,
    roots: tuple[str, ...] = (),
    data: tuple[str, ...] = (),
    chunk_elements: int = 65536,
) -> Snapshot:
    """Export all registered state plus explicit external roots/data as JSON values.

    Raise ValueError for meta, non-strided state, or a nonpositive tile bound.
    Storage groups identify shared untyped storage, including disjoint views;
    they do not assert that two views overlap. Empty storages are not grouped.
    """
    if chunk_elements <= 0:
        raise ValueError("chunk_elements must be positive")
    modules = dict(model.named_modules(remove_duplicate=False))
    for root in roots:
        module = attrgetter(root)(model)
        if not isinstance(module, nn.Module):
            raise TypeError(f"declared module root {root!r} is not a module")
        modules.update(module.named_modules(prefix=root, remove_duplicate=False))
    tensors: dict[str, tuple[torch.Tensor, str]] = {}
    for path, module in modules.items():
        for name, tensor in (*module._parameters.items(), *module._buffers.items()):
            if tensor is None:
                continue
            kind = (
                "parameter"
                if name in module._parameters
                else ("nonpersistent_buffer" if name in module._non_persistent_buffers_set else "buffer")
            )
            tensors[f"{path}.{name}" if path else name] = (tensor, kind)
    for path in data:
        tensor = attrgetter(path)(model)
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"declared data {path!r} is not a tensor")
        tensors.setdefault(path, (tensor, "data"))
    result: Snapshot = {"modules": {}, "tensors": {}, "module_aliases": {}, "object_aliases": {}, "storage_aliases": {}}
    module_ids: dict[int, str] = {}
    tensor_ids: dict[int, str] = {}
    storage_ids: dict[tuple[torch.device, int], str] = {}
    for path, module in sorted(modules.items()):
        result["modules"][path] = f"{type(module).__module__}.{type(module).__qualname__}"
        canonical = module_ids.setdefault(id(module), path)
        if canonical != path:
            result["module_aliases"][path] = canonical
    for path, (tensor, kind) in sorted(tensors.items()):
        if tensor.is_meta or tensor.layout != torch.strided:
            raise ValueError(f"cannot snapshot meta or non-strided tensor {path}")
        canonical = tensor_ids.setdefault(id(tensor), path)
        if canonical != path:
            result["object_aliases"][path] = canonical
        storage = tensor.untyped_storage()
        if storage.nbytes():
            shared = storage_ids.setdefault((tensor.device, storage.data_ptr()), path)
            if shared != path:
                result["storage_aliases"][path] = shared
        result["tensors"][path] = {
            "kind": kind,
            "shape": list(tensor.shape),
            "dtype": str(tensor.dtype),
            "stride": list(tensor.stride()),
            "storage_offset": tensor.storage_offset(),
            "device_class": tensor.device.type,
            "sha256": result["tensors"][canonical]["sha256"] if canonical != path else _hash(tensor, chunk_elements),
        }
    return result


@dataclass(frozen=True)
class Difference:
    """One field difference without an exception, retaining both exported values."""

    path: str
    field: str
    legacy: object
    unified: object


def compare_snapshots(
    family: str,
    legacy: Mapping[str, Any],
    unified: Mapping[str, Any],
    *,
    exceptions: tuple[ComparisonException, ...] = EXCEPTIONS,
) -> tuple[Difference, ...]:
    """Compare every exported field; return differences without exceptions or tolerances."""
    differences = []
    for section in sorted(set(legacy) | set(unified)):
        left, right = legacy.get(section, {}), unified.get(section, {})
        for path in sorted(set(left) | set(right)):
            if path not in left or path not in right:
                differences.append(Difference(path, "presence", left.get(path), right.get(path)))
            elif section == "tensors":
                for field in sorted(set(left[path]) | set(right[path])):
                    if left[path].get(field) != right[path].get(field):
                        differences.append(
                            Difference(
                                path,
                                "bytes" if field == "sha256" else field,
                                left[path].get(field),
                                right[path].get(field),
                            )
                        )
            elif left[path] != right[path]:
                differences.append(
                    Difference(path, "module_class" if section == "modules" else section, left[path], right[path])
                )
    return tuple(
        diff
        for diff in differences
        if not any(
            exception.family == family
            and exception.field == diff.field
            and fnmatchcase(diff.path, exception.tensor_pattern)
            for exception in exceptions
        )
    )
