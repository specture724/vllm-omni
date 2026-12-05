# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Register metadata-only H3 online quantization source ordering."""

from tests.diffusion.weight_management.coexistence.registry import CoexistenceRow

ROW = "D07"
PR = "02-5"
SITES = ("vllm_omni/diffusion/models/minimax_h3/encoder.py::MiniMaxH3Qwen3VLEncoder.load_weights",)
NEW_ROW = CoexistenceRow(
    "D07", "MiniMax H3 quantized checkpoint source ordering", "02", "Remove legacy encoder source-order dispatch"
)
