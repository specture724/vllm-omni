# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Register actual-output staging independently of the legacy offloader list."""

ROW = "C06"
PR = "02-11-native"
SITES = (
    "vllm_omni/diffusion/models/minimax_h3/pipeline_minimax_h3.py::MiniMaxH3Pipeline._offload_model_cpu_stage_output",
)
NEW_ROW = None
