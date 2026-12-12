# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Checkpoint container metadata shared by construction and native reading."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Literal

import torch
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode

from vllm_omni.diffusion.weight_management.errors import PreflightError
from vllm_omni.diffusion.weight_management.loader.manifest import metadata_digest
from vllm_omni.diffusion.weight_management.loader.trap import ReadTrap


@dataclass(frozen=True)
class CheckpointTensor:
    """Tensor layout metadata, with no tensor or storage reference."""

    shape: tuple[int, ...]
    dtype: torch.dtype
    data_offset: int | None = None


@dataclass(frozen=True)
class CheckpointMetadata:
    """Immutable selected tensor and immediate child-mapping metadata."""

    path: str
    format: Literal["safetensors", "torch"]
    weights_only: bool
    nested_key: str | None
    tensors: Mapping[str, CheckpointTensor]
    mapping_keys: tuple[str, ...]
    is_tensor: bool
    stamp: tuple[int, int, int]
    digest: str


def detect_format(path: Path) -> Literal["safetensors", "torch"]:
    """Distinguish Torch containers from safetensors by content, never suffix."""
    try:
        with path.open("rb") as handle:
            prefix = handle.read(8)
        length = int.from_bytes(prefix, "little")
        return (
            "safetensors" if len(prefix) == 8 and 0 < length <= min(100_000_000, path.stat().st_size - 8) else "torch"
        )
    except OSError as exc:
        raise PreflightError(f"cannot inspect checkpoint container: {exc}", where=str(path)) from exc


def load_torch(path: Path, *, weights_only: bool) -> object:
    """Load a declared Torch container with mmap, retaining no file descriptor.

    Torch 2.14 dispatches the .safetensors suffix before inspecting archive bytes.
    An open descriptor path keeps Torch containers with that suffix on the Torch loader.
    """
    with ExitStack() as stack:
        filename = path
        if path.suffix == ".safetensors":
            handle = stack.enter_context(path.open("rb"))
            filename = Path(f"/proc/self/fd/{handle.fileno()}")
        return torch.load(filename, map_location="cpu", mmap=True, weights_only=weights_only)


def select_torch(value: object, nested_key: str | None, *, where: str) -> object:
    """Select a declared state mapping without guessing container names."""
    if nested_key is not None:
        if not isinstance(value, Mapping) or nested_key not in value or not isinstance(value[nested_key], Mapping):
            raise PreflightError("nested_key must select a checkpoint mapping", where=f"{where}:{nested_key}")
        return value[nested_key]
    return value


def inspect_file(
    path: Path,
    *,
    format: Literal["safetensors", "torch"],
    weights_only: bool,
    nested_key: str | None,
    trap: ReadTrap,
) -> CheckpointMetadata:
    """Inspect headers or Torch fake tensors; never return a payload-capable value."""
    try:
        if format == "safetensors":
            from vllm_omni.diffusion.weight_management.loader.reader import _headers

            if nested_key is not None:
                raise ValueError("nested_key requires a torch checkpoint")
            headers, _, stamp, digest = _headers(path)
            tensors = {
                name: CheckpointTensor(header.shape, header.dtype, header.data_offset)
                for name, header in headers.items()
            }
            mappings: tuple[str, ...] = ()
            is_tensor = False
        else:
            stat = path.stat()
            stamp = stat.st_ino, stat.st_mtime_ns, stat.st_size
            with trap.trusted(), FakeTensorMode():
                value = select_torch(
                    load_torch(path, weights_only=weights_only),
                    nested_key,
                    where=str(path),
                )
            is_tensor = isinstance(value, torch.Tensor)
            items: Mapping[str, object]
            if is_tensor:
                items = {"": value}
            elif isinstance(value, Mapping):
                items = value
            else:
                raise ValueError("checkpoint must contain a tensor or state mapping")
            if any(not isinstance(name, str) for name in items):
                raise ValueError("checkpoint mapping keys must be strings")
            tensors = {}
            for name, tensor in items.items():
                if isinstance(tensor, torch.Tensor):
                    if type(tensor) is not FakeTensor or tensor.layout != torch.strided:
                        raise ValueError(f"unsupported checkpoint tensor subclass/layout at {name!r}")
                    offset = getattr(tensor.untyped_storage(), "_checkpoint_offset", None)
                    tensors[name] = CheckpointTensor(tuple(tensor.shape), tensor.dtype, offset)
            mappings = tuple(sorted(name for name, child in items.items() if isinstance(child, Mapping)))
            digest = metadata_digest(
                {
                    "tensors": {name: (tensor.shape, str(tensor.dtype)) for name, tensor in tensors.items()},
                    "mappings": mappings,
                    "is_tensor": is_tensor,
                }
            )
            after = path.stat()
            if (after.st_ino, after.st_mtime_ns, after.st_size) != stamp:
                raise ValueError("checkpoint changed while inspecting metadata")
        return CheckpointMetadata(
            str(path.resolve()),
            format,
            weights_only,
            nested_key,
            MappingProxyType(tensors),
            mappings,
            is_tensor,
            stamp,
            digest,
        )
    except PreflightError:
        raise
    except Exception as exc:
        raise PreflightError(
            f"cannot inspect {format} checkpoint metadata with mmap: {exc}",
            where=str(path),
            fix="use a ZIP torch.save checkpoint or --weight-backend legacy" if format == "torch" else None,
        ) from exc
