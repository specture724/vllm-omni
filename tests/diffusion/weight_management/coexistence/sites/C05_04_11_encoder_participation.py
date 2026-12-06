# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Register ordinary all-rank native encoder participation and input fanout."""

ROW = "C05"
PR = "04-11-encoder-participation"
SITES = (
    "vllm_omni/diffusion/models/minimax_h3/pipeline_minimax_h3.py::MiniMaxH3Pipeline._distribute_encode_inputs",
    "vllm_omni/diffusion/models/minimax_h3/pipeline_minimax_h3.py::MiniMaxH3Pipeline.encode_prompt",
)
NEW_ROW = None
