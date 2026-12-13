# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Native H3 configuration factories and explicit checkpoint ownership."""

from __future__ import annotations

import importlib
import json
from collections.abc import Iterable, Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from torch import nn
from transformers.dynamic_module_utils import get_class_from_dynamic_module
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.utils.torch_utils import set_default_torch_dtype

from vllm_omni.diffusion.model_loader.construct import WeightSource, declare_weights, inspect_checkpoint
from vllm_omni.diffusion.weight_management.components import ComponentDecl, ShardGroupSpec, declare_components
from vllm_omni.diffusion.weight_management.errors import ConstructionError
from vllm_omni.diffusion.weight_management.interfaces import WeightStack
from vllm_omni.diffusion.weight_management.startup import process_weight_stack

if TYPE_CHECKING:
    from vllm_omni.diffusion.data import OmniDiffusionConfig

    from .latent_upscaler import MiniMaxH3LatentUpscaler


def using_unified_weights() -> bool:
    """Select the model's ownership branch without changing legacy defaults."""
    return process_weight_stack() is WeightStack.UNIFIED


def encoder_uses_allgather(config: OmniDiffusionConfig) -> bool:
    """H3 names its encoder after its role, so both selectors use the same key."""
    from vllm_omni.diffusion.weight_management.policy import WeightTransfer, cached_policy

    policy = cached_policy(config)
    return policy is not None and any(
        s.key == "text_encoder" and s.setting is not None and s.setting.weight_transfer is WeightTransfer.ALLGATHER
        for s in policy.selectors
    )


def vision_rotary_device(config: OmniDiffusionConfig, device: torch.device) -> torch.device:
    """Match legacy H3 initialization placement without accessing the device."""
    from vllm_omni.diffusion.weight_management.policy import cached_policy

    from .vae_mxfp8 import supports_h3_vae_mxfp8_cpu_load

    quant = config.quantization_config
    if quant is None and config.parallel_config.use_hsdp:
        return torch.device("cpu")
    if cached_policy(config) is None:
        return device
    offline = getattr(quant, "data_type", None) == "mx_fp" or getattr(quant, "is_checkpoint_quantized", False)
    if quant is None or offline or supports_h3_vae_mxfp8_cpu_load(quant, device):
        return torch.device("cpu")
    return device


def validate_native_profile(config: OmniDiffusionConfig, *, decoder: bool = False) -> None:
    """Reject optional tensor-reading profiles before native construction starts."""
    if not using_unified_weights():
        return
    additional = config.additional_config or {}
    unsupported = [
        key
        for key in (
            "minimax_h3_file_backed_offload",
            "minimax_h3_adaln_cache_path",
            "minimax_h3_ref_adaln_cache_path",
            "video_vae_decoder",
            "lightvae_decoder_path",
        )
        if additional.get(key)
    ]
    quant_config = getattr(config, "quantization_config", None)
    if quant_config is not None:
        from vllm.model_executor.layers.quantization.online.base import OnlineQuantizationConfig

        from vllm_omni.quantization.component_config import ComponentQuantizationConfig

        if not isinstance(quant_config, (OnlineQuantizationConfig, ComponentQuantizationConfig)):
            unsupported.append("quantization_config (requires registered online output layouts)")
    lora_path = getattr(config, "lora_path", None)
    if lora_path and (decoder or getattr(config, "lora_backend", "peft") != "peft"):
        from .fasth3 import (
            _is_fasth3_release,
            _resolve_adapter_file,
            _resolve_dit_attention_backend,
            _safetensors_metadata,
        )
        from .vdnh3 import _checkpoint_dir

        paths = [lora_path] if isinstance(lora_path, str) else list(lora_path)
        accepted = len(paths) == 1 and not decoder
        vdn_backend = _resolve_dit_attention_backend(config) == "VDNH3_ATTN"
        for path in paths:
            root = _checkpoint_dir(path, from_hub=vdn_backend) or Path(path)
            spec = root / "model_spec.json"
            vdn = spec.is_file() and any(
                transform.get("type") == "hybrid_attention"
                for transform in json.loads(spec.read_text(encoding="utf-8")).get("transforms", ())
            )
            file = None if vdn else _resolve_adapter_file(path)
            accepted = accepted and (vdn or file is not None and _is_fasth3_release(_safetensors_metadata(file)))
        if not accepted:
            unsupported.append(
                "lora_path (requires a released FastH3 or VDN fusion-only artifact on the generation pipeline)"
            )
    for key in ("controlnet_model_path", "kv_offload_config"):
        if getattr(config, key, None):
            unsupported.append(key)
    if getattr(config, "cache_backend", None) not in (None, "none"):
        unsupported.append("cache_backend")
    if not decoder:
        cache = config.cache_config or {}
        offload = (
            cache.get("minimax_h3_adaln_offload", False)
            if isinstance(cache, Mapping)
            else getattr(cache, "minimax_h3_adaln_offload", False)
        )
        if offload:
            unsupported.append("minimax_h3_adaln_offload")
        if str(config.task_type or "auto").lower() not in ("fl2va", "t2va"):
            unsupported.append("task_type (select fl2va)")
    if unsupported:
        raise ConstructionError("native H3 unified does not support: " + ", ".join(unsupported))


def _remote_class(component_path: str, config: dict[str, Any]) -> type[nn.Module]:
    """Resolve the already trust-gated remote wrapper without loading weights."""
    reference = (config.get("auto_map") or {}).get("AutoModel")
    if not isinstance(reference, str):
        raise ConstructionError(f"{component_path}/config.json must define auto_map.AutoModel")
    return get_class_from_dynamic_module(reference, component_path)


def _native_tensors(module: nn.Module) -> dict[str, torch.Tensor]:
    """Select parameters and checkpointed buffers without derived RoPE caches."""
    tensors = dict(module.named_parameters())
    persistent = module.state_dict().keys()
    tensors.update((name, tensor) for name, tensor in module.named_buffers() if name in persistent)
    return tensors


def write_native_vae(
    module: nn.Module,
    weights: Iterable[tuple[str, torch.Tensor]],
    *,
    load_dtypes: Mapping[str, torch.dtype] | None = None,
) -> set[str]:
    """Copy every dense native VAE or resizer tensor exactly once.

    Args:
        module: Constructed native VAE or resizer subtree receiving checkpoint tensors.
        weights: Named source tensors using canonical destination names or released
            ``weight_g``/``weight_v`` names for parametrized convolution weights.
        load_dtypes: Optional rounding dtypes keyed by canonical destination names
            after weight-normalization names have been normalized.

    Returns:
        The canonical destination names written into ``module``.

    Raises:
        ValueError: A destination is missing, duplicated or unexpected.
    """
    tensors = _native_tensors(module)
    written: set[str] = set()
    for name, tensor in weights:
        suffix = name.rsplit(".", 1)[-1]
        if name not in tensors and suffix in ("weight_g", "weight_v"):
            original = "original0" if suffix == "weight_g" else "original1"
            mapped = name.removesuffix(suffix) + f"parametrizations.weight.{original}"
            if mapped in tensors:
                name = mapped
        if name not in tensors or name in written:
            raise ValueError(f"unexpected or duplicate native H3 VAE weight {name!r}")
        if load_dtypes is not None:
            tensor = tensor.to(dtype=load_dtypes[name])
        default_weight_loader(tensors[name], tensor)
        written.add(name)
    if missing := tensors.keys() - written:
        raise ValueError(f"missing native H3 VAE weights: {sorted(missing)}")
    return written


def build_video_vae(component_path: str, config: dict[str, Any], *, encode_only: bool, decode_only: bool) -> nn.Module:
    """Construct the checkpoint's exact native video tree from JSON only."""
    from .vae import _remove_modules

    wrapper = _remote_class(component_path, config)
    namespace = importlib.import_module(wrapper.__module__)
    classes = getattr(namespace, "_SOURCE_CLASSES", {})
    source_name = config.get("source_class_name")
    if source_name not in classes:
        raise ConstructionError(f"unsupported native H3 video VAE source class {source_name!r}")
    if bool(config["vae_parallel_tiling"]):
        namespace._ensure_vae_parallel_state()
    source_path = Path(component_path) / config["source_path"]
    source_cls = classes[source_name]
    kwargs = {
        name: int(config[f"vae_{name}"])
        for name in (
            "clip_length",
            "token_drop",
            "encoder_tiling",
            "decoder_tiling",
            "parallel_tiling",
            "tile_size",
            "tile_overlap_min",
            "encoder_parallel",
            "decoder_parallel",
            "chunk_dim",
        )
    }
    load_dtype = torch.float32 if encode_only else torch.get_default_dtype()
    with set_default_torch_dtype(load_dtype), torch.device("cpu"):
        model, _unused = source_cls.from_config(
            source_cls.load_config(str(source_path)), return_unused_kwargs=True, **kwargs
        )
    if encode_only:
        _remove_modules(model, ("decoder", "post_quant_conv"))
    elif decode_only:
        _remove_modules(model, ("encoder", "quant_conv"))
    for name in ("encoder", "quant_conv", "post_quant_conv", "decoder"):
        child = getattr(model, name, None)
        if child is None:
            continue
        declare_weights(
            child,
            sources=WeightSource(
                str(source_path),
                files=(config["source_safetensors_path"],),
                include=(f"{name}.*",),
                strip_prefix=f"{name}.",
            ),
            writer=partial(
                write_native_vae, load_dtypes={key: tensor.dtype for key, tensor in _native_tensors(child).items()}
            ),
        )
    return wrapper(model.eval())


def build_audio_vae(component_path: str, config: dict[str, Any], *, encode_only: bool, decode_only: bool) -> nn.Module:
    """Construct DAC/BigVGAN from YAML and metadata without its eager state reader."""
    from .vae import _remove_modules

    wrapper = _remote_class(component_path, config)
    namespace = importlib.import_module(wrapper.__module__)
    root = Path(component_path)
    audio_config = namespace._load_yaml(root / config["source_config_path"])
    metadata = json.loads((root / config["source_metadata_path"]).read_text(encoding="utf-8"))["metadata"]["kwargs"]
    load_dtype = torch.float32 if encode_only else torch.get_default_dtype()
    with set_default_torch_dtype(load_dtype), torch.device("cpu"):
        model = namespace.DacAudioVAE(
            encoder_rates=metadata["encoder_rates"],
            decoder_rates=metadata["decoder_rates"],
            attn_proj=metadata["attn_proj"],
            decoder_type=metadata["decoder_type"],
            decoder_dim=audio_config["model_config"]["decoder_dim"],
            vae_latent_channels=audio_config["model_config"]["vae_latent_channels"],
            sample_rate=metadata["sample_rate"],
        )
    if encode_only:
        _remove_modules(model, ("decoder", "dec_in_proj", "logs_proj"))
    elif decode_only:
        _remove_modules(model, ("encoder", "pre_block", "mean_proj"))
    declare_weights(
        model,
        sources=WeightSource(
            component_path,
            files=(config["source_safetensors_path"],),
            include=tuple(f"{name}.*" for name, _ in model.named_children()),
        ),
        writer=partial(
            write_native_vae, load_dtypes={key: tensor.dtype for key, tensor in _native_tensors(model).items()}
        ),
    )
    return wrapper(model.eval())


def build_latent_upscaler(
    path: str | Path,
    *,
    device: torch.device,
    dtype: torch.dtype,
    latents_mean: Sequence[float],
    latents_std: Sequence[float],
    chunk_frames: int = 0,
    resident: bool = False,
) -> MiniMaxH3LatentUpscaler:
    """Infer the released resizer from immutable headers and defer all weight copies."""
    from .latent_upscaler import (
        MiniMaxH3LatentResizer3D,
        MiniMaxH3LatentUpscaler,
        _resolve_checkpoint_file,
        detect_minimax_h3_upscaler_arch,
    )

    file = _resolve_checkpoint_file(path)
    metadata = inspect_checkpoint(str(file))
    nested_key = "model" if "model" in metadata.mapping_keys else None
    if nested_key is not None:
        metadata = inspect_checkpoint(str(file), format=metadata.format, nested_key=nested_key)
    prefix = "upscaler." if any(name.startswith("upscaler.") for name in metadata.tensors) else ""
    headers = {
        name.removeprefix(prefix): torch.empty(header.shape, dtype=header.dtype, device="meta")
        for name, header in metadata.tensors.items()
        if not prefix or name.startswith(prefix)
    }
    arch = detect_minimax_h3_upscaler_arch(headers)
    with torch.device("meta"):
        resizer = MiniMaxH3LatentResizer3D(arch)
    model = MiniMaxH3LatentUpscaler(
        resizer,
        device=device,
        dtype=dtype,
        latents_mean=latents_mean,
        latents_std=latents_std,
        chunk_frames=chunk_frames,
        resident=resident,
    )
    declare_weights(
        resizer,
        sources=WeightSource(
            str(file),
            format=metadata.format,
            nested_key=nested_key,
            include=(f"{prefix}*",) if prefix else (),
            strip_prefix=prefix,
        ),
        writer=write_native_vae,
    )
    return model


def declare_native_components(pipeline: nn.Module) -> None:
    """Declare native DiT, Qwen, video/audio VAE and optional resizer ownership."""
    if not using_unified_weights():
        return
    declarations = []
    if getattr(pipeline, "transformer", None) is not None:
        declarations.append(
            ComponentDecl(
                "transformer",
                "dit",
                "transformer",
                repeated_blocks=("blocks",),
                unit_groups={"adaln": ("blocks.*.adaln_proj.linear", "final_layer.adaln_proj.linear")},
            )
        )
    encoder = getattr(pipeline, "text_encoder", None)
    if encoder is not None:
        group = encoder.encoder_group
        declarations.append(
            ComponentDecl(
                "text_encoder",
                "text_encoder",
                "text_encoder",
                repeated_blocks=("vision.blocks", "text_model.layers") if encoder.is_loaded else None,
                shard_group=ShardGroupSpec("h3_text_encoder", group.world_size, group.rank_in_group)
                if encoder.is_loaded
                else None,
            )
        )
    video = getattr(pipeline, "video_vae", None)
    if video is not None:
        for part, names in (("encoder", ("encoder", "quant_conv")), ("decoder", ("post_quant_conv", "decoder"))):
            roots = tuple(f"video_vae.remote.model.{name}" for name in names if hasattr(video.model, name))
            if roots:
                declarations.append(ComponentDecl(f"video_vae_{part}", "vae", roots))
    if getattr(pipeline, "audio_vae", None) is not None:
        declarations.append(ComponentDecl("audio_vae", "vae", "audio_vae"))
    if getattr(pipeline, "latent_upscaler", None) is not None:
        declarations.append(ComponentDecl("latent_upscaler", "other", "latent_upscaler.resizer"))
    declare_components(pipeline, declarations)
