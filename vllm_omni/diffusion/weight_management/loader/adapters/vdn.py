# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""VDN's sorted sequential fusion operations and standalone branch headers."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any

import torch

from vllm_omni.diffusion.model_loader.construct import WeightSource
from vllm_omni.diffusion.models.minimax_h3.fasth3 import _resolve_native_target
from vllm_omni.diffusion.models.minimax_h3.vdnh3 import (
    _BRANCH_KEY,
    _LORA_KEY,
    VDN_CHECKPOINT,
    VDNConfig,
    VDNServingContract,
    _lora_scale,
    _reconstruct_lora,
)
from vllm_omni.diffusion.weight_management.components import AdapterLocation, ComponentCatalog, pipeline_of
from vllm_omni.diffusion.weight_management.errors import PreflightError
from vllm_omni.diffusion.weight_management.loader.adapters.diffusers import DiffusersFormat, _configured_paths
from vllm_omni.diffusion.weight_management.loader.adapters.types import (
    AdapterEntry,
    AdapterManifest,
    AdapterReader,
    Difference,
    LowRank,
    TensorRef,
    check_pair,
    references,
)


@dataclass(frozen=True)
class VDNHeader(VDNServingContract):
    """Structure and serving metadata, without an eager applied-checkpoint state."""

    root: Path
    metadata: Mapping[str, Any]
    num_inference_steps: int
    config: VDNConfig
    entries: tuple[AdapterEntry, ...]


def read_header(path: str | Path, *, head_dim: int) -> VDNHeader | None:
    """Validate the native artifact, factors and branch using headers only."""
    root = Path(path)
    if (root / VDN_CHECKPOINT / "model_spec.json").is_file():
        root = root / VDN_CHECKPOINT
    spec_path = root / "model_spec.json"
    if not spec_path.is_file():
        return None
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    transforms = spec.get("transforms") or []
    if not any(transform.get("type") == "hybrid_attention" for transform in transforms):
        return None
    if [(transform.get("type"), transform.get("version")) for transform in transforms] != [("hybrid_attention", 2)]:
        raise PreflightError("unsupported VDN transforms", where=str(root))
    if spec.get("base", {}).get("class_name") != "MiniMaxH3Transformer3DModel":
        raise PreflightError("VDN base is not MiniMax-H3", where=str(root))
    metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    if metadata.get("kind") != "weights":
        raise PreflightError("not a VDN weights artifact", where=str(root))
    serving = dict(metadata.get("metadata") or {})
    if serving.get("turbo_num_steps") is None:
        raise PreflightError("VDN serving requires the DMD checkpoint", where=str(root))
    config = VDNConfig.from_transform(transforms[0]["config"], head_dim=head_dim)
    entries = []
    adapters = root / "adapters"
    for adapter in sorted(path for path in adapters.iterdir() if path.is_dir()) if adapters.is_dir() else ():
        spec_file = adapter / "adapter_spec.json"
        if not spec_file.is_file():
            spec_file = adapter / "adapter_config.json"
        settings = json.loads(spec_file.read_text(encoding="utf-8"))["config"]
        refs, _ = references(adapter / "adapter_model.safetensors")
        refs = {
            key: replace(ref, file=replace(ref.file, relative=str(Path(ref.file.path).relative_to(root))))
            for key, ref in refs.items()
        }
        pairs: dict[str, dict[str, TensorRef]] = {}
        for key in sorted(refs):
            ref = refs[key]
            match = _LORA_KEY.match(key)
            if match is None:
                raise PreflightError("not a VDN LoRA tensor", where=key)
            pair = pairs.setdefault(match.group(1), {})
            if match.group(2) in pair:
                raise PreflightError("duplicate VDN factor", where=key)
            pair[match.group(2)] = ref
        for module, pair in pairs.items():
            target = _resolve_native_target(module.replace(".attn.orig.", ".attn."))
            if target is None or set(pair) != {"A", "B"}:
                raise PreflightError("cannot place paired VDN LoRA on native H3", where=module)
            shape = check_pair(pair["A"], pair["B"], module)
            layout = target[1]
            if layout in ("q", "k", "v"):
                if shape[0] % head_dim:
                    raise PreflightError("VDN QKV rows must be a multiple of head_dim", where=module)
                shape = (shape[0] * 3, shape[1])
            elif layout == "swap_halves" and shape[0] % 2:
                raise PreflightError("VDN gate/up rows must be even", where=module)
            term = LowRank(pair["A"], pair["B"], _lora_scale(settings, module, pair["A"].header.shape[0]), layout)
            entries.append(AdapterEntry(target[0] + ".weight", (term,), shape, head_dim))
    refs, _ = references(root / "linear_branch" / "model.safetensors")
    refs = {
        key: replace(ref, file=replace(ref.file, relative=str(Path(ref.file.path).relative_to(root))))
        for key, ref in refs.items()
    }
    for key, ref in refs.items():
        match = _BRANCH_KEY.match(key)
        if match is None:
            raise PreflightError("unexpected VDN branch tensor", where=key)
        entries.append(
            AdapterEntry(
                f"blocks.{match.group(1)}.attn.vdn.{match.group(2)}",
                (Difference(ref),),
                ref.header.shape,
                assignment=True,
            )
        )
    return VDNHeader(root, MappingProxyType(serving), int(serving["turbo_num_steps"]), config, tuple(entries))


class VDNFormat(DiffusersFormat):
    """Keep each released adapter operation separate so checkpoint rounding survives."""

    name = "vdn"
    overlayable = False

    def claim(self, location: AdapterLocation, catalog: ComponentCatalog) -> bool:
        """Recognize only the exploded VDN transform identity."""
        configured = getattr(pipeline_of(catalog), "_vdn", None)
        if isinstance(configured, VDNHeader) and location.location in _configured_paths(pipeline_of(catalog)):
            return True
        root = Path(location.location)
        if (root / VDN_CHECKPOINT / "model_spec.json").is_file():
            root = root / VDN_CHECKPOINT
        path = root / "model_spec.json"
        if not path.is_file():
            return False
        spec = json.loads(path.read_text(encoding="utf-8"))
        return any(item.get("type") == "hybrid_attention" for item in spec.get("transforms", ()))

    def manifest(self, location: AdapterLocation, catalog: ComponentCatalog) -> AdapterManifest:
        """Resolve branch and sorted low-rank operations against native head dimensions."""
        model = pipeline_of(catalog)
        arch = getattr(getattr(model, "transformer", None), "arch", None)
        if arch is None:
            raise PreflightError("VDN requires a native H3 transformer architecture")
        configured = getattr(model, "_vdn", None)
        header = (
            configured
            if isinstance(configured, VDNHeader) and location.location in _configured_paths(model)
            else read_header(location.location, head_dim=arch.attention_head_dim)
        )
        if header is None:
            raise PreflightError("source is not a VDN artifact", where=location.location)
        return AdapterManifest(
            self.name,
            location,
            tuple(replace(entry, checkpoint_name="transformer." + entry.checkpoint_name) for entry in header.entries),
            self.extra_sources(location),
        )

    def delta(self, entry: AdapterEntry, reader: AdapterReader, device: torch.device) -> torch.Tensor:
        """Reuse the released fp32 product and place it in the full checkpoint layout."""
        term = entry.terms[0]
        assert isinstance(term, LowRank) and isinstance(term.scale, float)
        delta = _reconstruct_lora(
            reader.read_adapter(term.a, device), reader.read_adapter(term.b, device), term.scale, device
        )
        if term.layout in ("q", "k", "v"):
            full = torch.zeros(entry.shape, dtype=delta.dtype, device=device)
            full.view(-1, 3, entry.head_dim, entry.shape[-1])[:, "qkv".index(term.layout)] = delta.view(
                -1, entry.head_dim, entry.shape[-1]
            )
            return full
        if term.layout == "swap_halves":
            return torch.cat(delta.chunk(2)[::-1])
        return delta

    def combine(self, w: torch.Tensor, delta: torch.Tensor, stage_dtype: torch.dtype) -> torch.Tensor:
        """Round every addition in checkpoint precision, independent of stage dtype."""
        return w.to(device=delta.device) + delta.to(dtype=w.dtype)

    def extra_sources(self, location: AdapterLocation) -> tuple[WeightSource, ...]:
        """Expose the real branch file; manifest assignments provide its native key map."""
        root = Path(location.location)
        nested = (root / VDN_CHECKPOINT / "model_spec.json").is_file() or not root.is_dir()
        branch = f"{VDN_CHECKPOINT}/linear_branch/model.safetensors" if nested else "linear_branch/model.safetensors"
        return (WeightSource(location.location, files=(branch,)),)
