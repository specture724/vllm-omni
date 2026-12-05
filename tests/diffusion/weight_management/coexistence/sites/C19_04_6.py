# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Register generic extension execution authorization for RFC 04-6."""

ROW = "C19"
PR = "04-6"
SITES = ("vllm_omni/diffusion/worker/diffusion_worker.py::WorkerWrapperBase.execute_method",)
NEW_ROW = None
