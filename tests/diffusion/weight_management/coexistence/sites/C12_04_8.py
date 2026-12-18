# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

ROW = "C12"
PR = "04-8"
SITES = (
    "vllm_omni/diffusion/compile.py::resolve_compile_mode",
    "vllm_omni/diffusion/compile.py::compile_module_forward",
    "vllm_omni/diffusion/compile.py::compile_callable",
    "vllm_omni/diffusion/compile.py::regionally_compile",
    "vllm_omni/diffusion/models/minimax_h3/pipeline_minimax_h3.py::MiniMaxH3Pipeline.__init__",
)
