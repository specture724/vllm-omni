# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Reader fusion owns unified startup; legacy retains eager fusion and distill."""

ROW = "C16"
PR = "02-7"
SITES = (
    "vllm_omni/diffusion/models/minimax_h3/pipeline_minimax_h3.py::MiniMaxH3Pipeline.load_weights",
    "vllm_omni/diffusion/worker/diffusion_worker.py::DiffusionWorker.init_lora_manager",
    "vllm_omni/diffusion/models/minimax_h3/fasth3.py::FastH3ServingContract.check_serving_contract",
    "vllm_omni/diffusion/models/minimax_h3/fasth3.py::resolve_fasth3_fusion",
    "vllm_omni/diffusion/models/minimax_h3/vdnh3.py::VDNServingContract.check_serving_contract",
    "vllm_omni/diffusion/models/minimax_h3/vdnh3.py::VDNCheckpoint.from_od_config",
)
NEW_ROW = None
