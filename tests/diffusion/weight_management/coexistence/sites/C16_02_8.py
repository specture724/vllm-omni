# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

ROW = "C16"
PR = "02-8"
SITES = (
    "vllm_omni/diffusion/worker/diffusion_worker.py::DiffusionWorker.init_lora_manager",
    "vllm_omni/diffusion/worker/diffusion_worker.py::DiffusionWorker._require_dynamic_lora",
)
