# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Register request-count output release separately from legacy offloader hooks."""

ROW = "C06"
PR = "04-11-native"
SITES = (
    "vllm_omni/diffusion/models/minimax_h3/pipeline_minimax_h3.py::MiniMaxH3Pipeline._offload_model_cpu_stage_output",
    "vllm_omni/diffusion/models/minimax_h3/pipeline_minimax_h3.py::MiniMaxH3Pipeline.forward",
    "vllm_omni/diffusion/models/minimax_h3/pipeline_minimax_h3.py::MiniMaxH3Pipeline.post_decode",
    "vllm_omni/diffusion/models/minimax_h3/pipeline_minimax_h3_decoder.py::MiniMaxH3DecoderPipeline.forward",
)
NEW_ROW = None
