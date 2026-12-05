# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Inspect real small H3 native structures and preserve registry coverage limits."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from transformers import Qwen3VLConfig, Qwen3VLTextConfig, Qwen3VLVisionConfig
from vllm.config import VllmConfig, set_current_vllm_config

from tests.diffusion.models.minimax_h3 import test_minimax_h3_unified as native
from tests.diffusion.weight_management.offload import test_discovery as discovery_fixtures
from vllm_omni.diffusion.models.minimax_h3.encoder import MiniMaxH3Qwen3VLEncoder
from vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer import MiniMaxH3DiTModel
from vllm_omni.diffusion.models.minimax_h3.unified_build import declare_native_components
from vllm_omni.diffusion.models.minimax_h3.vae import MiniMaxH3AudioVAE, MiniMaxH3VideoVAE
from vllm_omni.diffusion.registry import DiffusionModelRegistry
from vllm_omni.diffusion.weight_management.loader.catalog import build_catalog
from vllm_omni.diffusion.weight_management.loader.context import StructureContext
from vllm_omni.diffusion.weight_management.offload.discovery import _expand_containers, discover_blocks

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]
unified = discovery_fixtures.unified
single_rank_tp = native.single_rank_tp
native_checkpoint = native.native_checkpoint
HERE = Path(__file__).parent


def test_registry_expectations_preserve_actual_construction_status():
    """A failed constructor remains unsupported rather than an empty discovery success."""
    import yaml

    expected = yaml.safe_load((HERE / "expectations/discovery.yaml").read_text())
    matrix = json.loads((HERE.parent / "loader/structure_matrix.json").read_text())
    assert set(expected) == set(DiffusionModelRegistry.get_supported_archs()) == set(matrix)
    for name, row in expected.items():
        assert row["construction_status"] == matrix[name]["status"], name
        assert row["construction_failure"] == matrix[name]["failure"], name
        assert row["discovery_status"] in ("not_inspected", "h3_components_tested", "native_model_unsupported"), name
    assert expected["MiniMaxH3ImagePipeline"]["discovery_status"] == "native_model_unsupported"


@pytest.mark.parametrize("loaded", [True, False])
def test_native_h3_dit_and_qwen_declarations(unified, single_rank_tp, tmp_path, loaded, monkeypatch):
    """Use actual native classes, including the rank without encoder tensors."""
    from vllm_omni.platforms import current_omni_platform

    monkeypatch.setattr(
        type(current_omni_platform),
        "get_diffusion_attn_backend_cls",
        classmethod(lambda cls, *args, **kwargs: "vllm_omni.diffusion.attention.backends.sdpa.SDPABackend"),
    )
    text = Qwen3VLTextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=52,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
    )
    vision = Qwen3VLVisionConfig(
        depth=2, hidden_size=32, intermediate_size=64, num_heads=4, num_position_embeddings=16, out_hidden_size=32
    )
    Qwen3VLConfig(text_config=text.to_dict(), vision_config=vision.to_dict()).save_pretrained(tmp_path)
    config = SimpleNamespace(
        tf_model_config=dict(
            num_layers=2,
            token_refiner_num_layers=2,
            hidden_size=32,
            num_attention_heads=4,
            attention_head_dim=8,
            ffn_hidden_size=64,
            latents_dim=4,
            audio_latents_dim=4,
            patch_size=(1, 2, 2),
            text_dim=32,
            timestep_input_dim=16,
            time_embed_hidden_size=32,
            time_embed_dim=16,
            adaln_out_features=18 * 32,
            final_adaln_out_features=2 * 32,
            rope_inv_freq_len=1,
        ),
        parallel_config=SimpleNamespace(ulysses_degree=1, use_hsdp=False),
        cache_config={"minimax_h3_adaln_cache": False},
        additional_config={},
        diffusion_offload_config=None,
        weight_backend="unified",
        diffusion_offload=None,
        controlnet_model_path=None,
    )
    with set_current_vllm_config(VllmConfig()), StructureContext() as context:
        pipeline = nn.Module()
        pipeline.transformer = MiniMaxH3DiTModel(config)
        pipeline.text_encoder = MiniMaxH3Qwen3VLEncoder(
            str(tmp_path), device=torch.device("cpu"), load_model=loaded, encoder_group=single_rank_tp
        )
        declare_native_components(pipeline)
        catalog = build_catalog(pipeline)
        catalog.require_complete()
        actual = discover_blocks(catalog)
        assert actual["transformer"] == ("blocks",)
        assert tuple(path for path, _ in _expand_containers(catalog, "transformer", actual["transformer"])) == (
            "transformer.blocks",
        )
        assert isinstance(pipeline.transformer, MiniMaxH3DiTModel)
        if loaded:
            from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline

            assert actual["text_encoder"] == tuple(MiniMaxH3Pipeline._offload_plan.encoder_block_attrs["text_encoder"])
            containers = _expand_containers(catalog, "text_encoder", actual["text_encoder"])
            assert tuple(path for path, _ in containers) == (
                "text_encoder.vision.blocks",
                "text_encoder.text_model.layers",
            )
            assert tuple(len(module) for _, module in containers) == (2, 50)
        else:
            assert "text_encoder" not in actual
        assert not catalog.discovered_blocks
        context.check_violations()


@pytest.mark.parametrize("mode", ["full", "encode", "decode"])
def test_native_h3_vae_wrapper_roots(unified, native_checkpoint, mode):
    """Walk actual native VAE halves through the canonical remote.model wrappers."""
    with StructureContext() as context:
        pipeline = nn.Module()
        options = dict(
            device=torch.device("cpu"),
            trust_remote_code=True,
            decode_only=mode == "decode",
            encode_only=mode == "encode",
        )
        pipeline.video_vae = MiniMaxH3VideoVAE(str(native_checkpoint / "video_vae"), **options)
        pipeline.audio_vae = MiniMaxH3AudioVAE(str(native_checkpoint / "audio_vae"), **options)
        declare_native_components(pipeline)
        catalog = build_catalog(pipeline)
        catalog.require_complete()
        actual = discover_blocks(catalog)
        expected = {"audio_vae": ("remote.model.decoder.resblocks",) if mode != "encode" else ()}
        if mode != "decode":
            expected["video_vae_encoder"] = ()
        if mode != "encode":
            expected["video_vae_decoder"] = ()
        assert actual == expected == dict(catalog.discovered_blocks)
        for name in expected.keys() - {"audio_vae"}:
            assert all(path.startswith("video_vae.remote.model.") for path in catalog.entries[name].roots)
        assert catalog.entries["audio_vae"].roots == ("audio_vae",)
        context.check_violations()
