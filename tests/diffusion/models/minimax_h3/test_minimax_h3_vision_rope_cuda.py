# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from contextlib import nullcontext

import pytest
import torch
from torch import nn
from transformers import Qwen3VLConfig, Qwen3VLVisionConfig

from tests.helpers.mark import hardware_marks
from vllm_omni.diffusion.models.minimax_h3 import encoder as encoder_module
from vllm_omni.diffusion.weight_management.interfaces import WeightStack
from vllm_omni.diffusion.weight_management.loader.context import StructureContext
from vllm_omni.diffusion.weight_management.loader.loader import StructureFacts, _postcheck
from vllm_omni.diffusion.weight_management.startup import clear_process_weight_stack, set_process_weight_stack

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, *hardware_marks(res={"cuda": "L4"}, num_cards=1)]


@pytest.mark.parametrize(
    "stack,construction_device,reference_device",
    [
        (WeightStack.LEGACY, "cpu", "cpu"),
        (WeightStack.LEGACY, "cuda", "cuda"),
        (WeightStack.UNIFIED, "cpu", "cpu"),
        (WeightStack.UNIFIED, "cuda", "cpu"),
    ],
    ids=["legacy-cpu", "legacy-cuda", "unified-cpu", "unified-cuda"],
)
def test_native_encoder_preserves_vision_rotary_state(
    stack, construction_device, reference_device, monkeypatch, tmp_path
):
    config = Qwen3VLVisionConfig(
        depth=1,
        hidden_size=72,
        intermediate_size=64,
        num_heads=1,
        num_position_embeddings=16,
        out_hidden_size=72,
        patch_size=2,
    )
    Qwen3VLConfig(vision_config=config.to_dict()).save_pretrained(tmp_path)
    monkeypatch.setattr(encoder_module, "MiniMaxH3Qwen3VLTextModel", lambda *args, **kwargs: nn.Identity())
    with torch.device(reference_device):
        reference = encoder_module.MiniMaxH3Qwen3VLVisionRotaryEmbedding(36)
    owner = object()
    set_process_weight_stack(stack, owner=owner)
    try:
        unified = stack is WeightStack.UNIFIED
        with (
            torch.device(construction_device),
            StructureContext() if unified else nullcontext() as context,
        ):
            encoder = encoder_module.MiniMaxH3Qwen3VLEncoder(
                str(tmp_path), device=torch.device("cuda"), load_model=True
            )
            rotary = encoder.vision.rotary_pos_emb
            assert rotary._inv_freq.device.type == reference_device
            assert rotary._inv_freq.dtype == torch.float32
            assert torch.equal(rotary._inv_freq, reference._inv_freq)
            assert all(
                parameter.is_meta if unified else parameter.device.type == construction_device
                for parameter in encoder.parameters()
            )
            assert torch.equal(rotary(64), reference(64))
            if unified:
                _postcheck(dict(encoder.named_modules()), frozenset(), StructureFacts())
                context.check_violations()
            encoder.to(dtype=torch.float16)
            assert rotary._inv_freq.dtype == torch.float32
            assert torch.equal(rotary(64), reference(64))
    finally:
        clear_process_weight_stack(owner=owner)
