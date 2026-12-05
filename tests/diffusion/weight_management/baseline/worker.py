# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""One isolated legacy or all-resident unified load, with JSON output separate from logs."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import sys
from contextlib import ExitStack, nullcontext
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn

from tests.diffusion.weight_management.baseline.snapshot import snapshot_model


class OrdinaryPools:
    """Use ordinary allocations without a worker sleep pool."""

    def weights(self):
        """Return the ordinary weight allocation scope."""
        return nullcontext()

    def slots(self):
        """Return the ordinary slot allocation scope."""
        return nullcontext()


def configuration(value: object) -> object:
    """Normalize effective configuration/quant metadata without process addresses."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (torch.dtype, torch.device, Path)):
        return str(value)
    if isinstance(value, dict):
        return {str(key): configuration(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [configuration(item) for item in value]
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {field.name: configuration(getattr(value, field.name)) for field in dataclasses.fields(value)}
    if isinstance(value, torch.Tensor):
        return {"shape": list(value.shape), "dtype": str(value.dtype)}
    converter = getattr(value, "to_dict", None)
    if callable(converter):
        return configuration(converter())
    return {
        "class": f"{type(value).__module__}.{type(value).__qualname__}",
        "attributes": {key: configuration(item) for key, item in vars(value).items() if not key.startswith("_")},
    }


def declared_paths(model: nn.Module) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Include family metadata and unified declarations, with native H3 external state.

    H3 vision RoPE deliberately stores _inv_freq outside buffers to preserve
    fp32 during module casts. VAE wrappers hold remote trees via ordinary objects.
    """
    from vllm_omni.diffusion.weight_management.components import _DECLARATIONS

    roots = list(getattr(model, "baseline_roots", ()))
    data = list(getattr(model, "baseline_data", ()))
    for declaration in _DECLARATIONS.get(model, ()):
        roots.extend((declaration.path,) if isinstance(declaration.path, str) else declaration.path)
    if type(model).__module__.startswith("vllm_omni.diffusion.models.minimax_h3."):
        for name in ("video_vae", "audio_vae"):
            if getattr(model, name, None) is not None:
                roots.append(f"{name}.remote.model")
        if getattr(getattr(model, "text_encoder", None), "is_loaded", False):
            data.append("text_encoder.vision.rotary_pos_emb._inv_freq")
    return tuple(dict.fromkeys(roots)), tuple(dict.fromkeys(data))


def _sources() -> dict[str, dict[str, str]]:
    """Record actual imported loader/writer paths and hashes; reject another checkout."""
    from vllm_omni.diffusion.weight_management.loader import loader, writer

    repository = Path(__file__).resolve().parents[4]
    result = {}
    for module in (loader, writer):
        source = Path(module.__file__).resolve()
        if repository not in source.parents:
            raise RuntimeError(f"imported another checkout: {source}")
        result[module.__name__] = {"path": str(source), "sha256": hashlib.sha256(source.read_bytes()).hexdigest()}
    return result


def main(request_path: str) -> None:
    """Load the requested single-rank family and export before local cleanup."""
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.config.load import LoadConfig
    from vllm.utils.network_utils import get_file_store_init_method

    from vllm_omni.diffusion.data import OmniDiffusionConfig
    from vllm_omni.diffusion.distributed.parallel_state import (
        destroy_distributed_environment,
        destroy_model_parallel,
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm_omni.diffusion.model_loader.diffusers_loader import DiffusersPipelineLoader
    from vllm_omni.diffusion.weight_management.host.manager import HostWeightManagerImpl
    from vllm_omni.diffusion.weight_management.host.record import read_local_record
    from vllm_omni.diffusion.weight_management.host.sysapi import SysApi
    from vllm_omni.diffusion.weight_management.interfaces import StartupContext, WeightStack
    from vllm_omni.diffusion.weight_management.startup import (
        clear_process_weight_stack,
        run_unified_startup,
        set_process_weight_stack,
    )
    from vllm_omni.platforms import current_omni_platform

    request = json.loads(Path(request_path).read_text())
    mode, family = request["mode"], request["family"]
    if mode not in ("legacy", "unified"):
        raise ValueError(f"invalid comparison mode {mode!r}")
    device = torch.device(request["device"])
    before = _sources()
    overrides = request["od_overrides"]
    forbidden = {
        "model",
        "model_class_name",
        "weight_backend",
        "diffusion_offload",
        "weight_sharing",
        "enable_cpu_offload",
        "enable_layerwise_offload",
        "enable_distributed_layerwise_offload",
        "enable_submodule_offload",
        "diffusion_offload_config",
    }
    if forbidden.intersection(overrides):
        raise ValueError(f"comparison owns loader/offload selection: {sorted(forbidden.intersection(overrides))}")
    options = {
        "model": request["checkpoint"],
        "model_class_name": family,
        "dtype": "bfloat16",
        "master_port": 29500,
        "enforce_eager": True,
        "cache_config": {"minimax_h3_adaln_cache": False},
        **overrides,
    }
    config = OmniDiffusionConfig(**options, weight_backend=mode)
    if config.parallel_config.world_size != 1:
        raise ValueError("this comparison worker supports single-rank all-resident loading only")
    load_format = "custom_pipeline" if "." in family else "default"
    custom = family if load_format == "custom_pipeline" else None
    backend = "gloo" if device.type == "cpu" else "nccl"
    init_method = get_file_store_init_method()
    torch.manual_seed(0)
    owner = object()
    handle = None
    with ExitStack() as stack:
        allocate = HostWeightManagerImpl.allocate

        def empty_allocate(manager, layout, share_plan, elections):
            """Reject host weight allocation while retaining the real resident startup."""
            if layout.local_files:
                raise ValueError("baseline requires an empty host storage layout")
            return allocate(manager, layout, share_plan, elections)

        stack.enter_context(patch.object(HostWeightManagerImpl, "allocate", new=empty_allocate))
        if device.type == "cpu":
            stack.enter_context(
                patch.object(
                    type(current_omni_platform),
                    "get_free_memory",
                    return_value=read_local_record(0, SysApi()).available_bytes,
                )
            )
        torch.distributed.init_process_group(backend, init_method=init_method, world_size=1, rank=0)
        try:
            init_distributed_environment(
                world_size=1, rank=0, local_rank=0, distributed_init_method=init_method, backend=backend
            )
            initialize_model_parallel(backend=backend)
            vllm_config = VllmConfig()
            if mode == "legacy":
                with set_current_vllm_config(vllm_config):
                    model = DiffusersPipelineLoader(LoadConfig(), config).load_model(
                        str(device), load_format=load_format, custom_pipeline_name=custom, device=device
                    )
            else:
                set_process_weight_stack(WeightStack.UNIFIED, owner=owner)
                context = StartupContext(
                    od_config=config,
                    vllm_config=vllm_config,
                    device=device,
                    rank=0,
                    local_rank=0,
                    world_size=1,
                    load_format=load_format,
                    custom_pipeline_name=custom,
                    memory_pools=OrdinaryPools(),
                    policy=None,
                    compile_enabled=False,
                    faults=None,
                )
                handle = run_unified_startup(context)
                model = handle.model
                assert model is not None and handle.catalog is not None
                assert all(entry.fully_resident for entry in handle.catalog.entries.values())
            roots, data = declared_paths(model)
            snapshot = snapshot_model(model, roots=roots, data=data)
            effective = {
                field.name: configuration(getattr(config, field.name))
                for field in dataclasses.fields(config)
                if field.name not in ("weight_backend", "diffusion_offload")
            }
            snapshot["effective_config"] = effective
            metadata_keys = (
                "quant_method",
                "quant_config",
                "cudnn_sdp",
                "config",
                "config_dict",
                "eps",
                "variance_epsilon",
            )
            snapshot["module_metadata"] = {
                path: configuration({key: getattr(module, key) for key in metadata_keys if hasattr(module, key)})
                for path, module in model.named_modules(remove_duplicate=False)
                if any(hasattr(module, key) for key in metadata_keys)
            }
            video = getattr(model, "video_vae", None)
            if video is not None:
                snapshot["normalization"] = {"video_processor": configuration(getattr(video.model, "processor", None))}
            after = _sources()
            if before != after:
                raise RuntimeError("loader/writer source changed during comparison")
            Path(request["result"]).write_text(
                json.dumps(
                    {
                        "request": {key: request[key] for key in ("family", "checkpoint", "od_overrides", "device")},
                        "snapshot": snapshot,
                        "sources_before": before,
                        "sources_after": after,
                    },
                    indent=2,
                    sort_keys=True,
                )
            )
        finally:
            if handle is not None:
                handle.close()
            clear_process_weight_stack(owner=owner)
            destroy_model_parallel()
            destroy_distributed_environment()


if __name__ == "__main__":
    main(sys.argv[1])
