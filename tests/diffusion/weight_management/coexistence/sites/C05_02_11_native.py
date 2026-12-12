# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Register H3 native construction and execution-device precision branches."""

ROW = "C05"
PR = "02-11-native"
SITES = (
    "vllm_omni/diffusion/models/minimax_h3/denoise_loop.py::minimax_h3_denoise_loop",
    "vllm_omni/diffusion/models/minimax_h3/unified_build.py::using_unified_weights",
    "vllm_omni/diffusion/models/minimax_h3/unified_build.py::declare_native_components",
    "vllm_omni/diffusion/models/minimax_h3/vae.py::MiniMaxH3VideoVAE.__init__",
    "vllm_omni/diffusion/models/minimax_h3/vae.py::MiniMaxH3VideoVAE.encode_image",
    "vllm_omni/diffusion/models/minimax_h3/vae.py::MiniMaxH3VideoVAE.encode_video",
    "vllm_omni/diffusion/models/minimax_h3/vae.py::MiniMaxH3VideoVAE.encode_control_latents",
    "vllm_omni/diffusion/models/minimax_h3/vae.py::MiniMaxH3VideoVAE._load_part_to_device",
    "vllm_omni/diffusion/models/minimax_h3/vae.py::MiniMaxH3VideoVAE._offload_part_to_cpu",
    "vllm_omni/diffusion/models/minimax_h3/vae.py::MiniMaxH3VideoVAE.load_to_device",
    "vllm_omni/diffusion/models/minimax_h3/vae.py::MiniMaxH3VideoVAE.offload_to_cpu",
    "vllm_omni/diffusion/models/minimax_h3/vae.py::MiniMaxH3AudioVAE.__init__",
    "vllm_omni/diffusion/models/minimax_h3/vae.py::MiniMaxH3AudioVAE.encode_waveform",
    "vllm_omni/diffusion/models/minimax_h3/vae.py::MiniMaxH3AudioVAE.load_to_device",
    "vllm_omni/diffusion/models/minimax_h3/vae.py::MiniMaxH3AudioVAE.offload_to_cpu",
    "vllm_omni/diffusion/models/minimax_h3/pipeline_minimax_h3.py::MiniMaxH3Pipeline.__init__",
    "vllm_omni/diffusion/models/minimax_h3/pipeline_minimax_h3.py::MiniMaxH3Pipeline.load_weights",
    "vllm_omni/diffusion/models/minimax_h3/pipeline_minimax_h3.py::MiniMaxH3Pipeline._encode_text_hidden",
    "vllm_omni/diffusion/models/minimax_h3/pipeline_minimax_h3.py::MiniMaxH3Pipeline._uses_manual_component_offload",
    "vllm_omni/diffusion/models/minimax_h3/pipeline_minimax_h3_decoder.py::MiniMaxH3DecoderPipeline.__init__",
    "vllm_omni/diffusion/models/minimax_h3/pipeline_minimax_h3_decoder.py::MiniMaxH3DecoderPipeline.load_weights",
    "vllm_omni/diffusion/models/minimax_h3/encoder.py::MiniMaxH3Qwen3VLEncoder.__init__",
    "vllm_omni/diffusion/models/minimax_h3/encoder.py::MiniMaxH3Qwen3VLEncoder.load_to_device",
    "vllm_omni/diffusion/models/minimax_h3/encoder.py::MiniMaxH3Qwen3VLEncoder.offload_to_cpu",
)
NEW_ROW = None
