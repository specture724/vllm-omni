# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Register native H3 policy-owned AdaLN and upscaler placement branches."""

ROW = "C03"
PR = "04-11-native"
SITES = (
    "vllm_omni/diffusion/models/minimax_h3/minimax_h3_transformer.py::MiniMaxH3DiTModel.__init__",
    "vllm_omni/diffusion/models/minimax_h3/latent_upscaler.py::MiniMaxH3LatentUpscaler.__init__",
    "vllm_omni/diffusion/models/minimax_h3/latent_upscaler.py::MiniMaxH3LatentUpscaler.upscale",
)
NEW_ROW = None
