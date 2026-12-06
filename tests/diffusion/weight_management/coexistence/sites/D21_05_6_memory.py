# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Keep memory-report collection opt-in to the unified stack."""

from tests.diffusion.weight_management.coexistence.registry import CoexistenceRow

ROW = "D21"
PR = "05-6"
SITES = (
    "vllm_omni/diffusion/stage_diffusion_proc.py::StageDiffusionProc._run_loop",
    "vllm_omni/diffusion/inline_stage_diffusion_client.py::InlineStageDiffusionClient._schedule_weight_memory_collection",
    "vllm_omni/diffusion/worker/diffusion_worker.py::DiffusionWorker.weight_stack_memory_report",
)
NEW_ROW = CoexistenceRow("D21", "Unified memory report collection", "05", "Remove legacy collection exclusion")
