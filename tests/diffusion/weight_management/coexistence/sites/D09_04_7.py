# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Register terminal AllGather failure propagation and process quarantine."""

from tests.diffusion.weight_management.coexistence.registry import CoexistenceRow

ROW = "D09"
PR = "04-7"
SITES = (
    "vllm_omni/diffusion/weight_management/startup.py::require_healthy_weight_process",
    "vllm_omni/diffusion/worker/diffusion_worker.py::_cleanup_after_execution_error",
    "vllm_omni/diffusion/worker/diffusion_worker.py::DiffusionWorker.shutdown",
    "vllm_omni/diffusion/worker/diffusion_worker.py::WorkerProc._request_chunk_transport",
    "vllm_omni/diffusion/worker/diffusion_worker.py::WorkerProc.worker_main",
    "vllm_omni/diffusion/executor/uniproc_executor.py::UniProcDiffusionExecutor._device_is_usable",
    "vllm_omni/diffusion/executor/ray_executor.py::RayDiffusionWorkerWrapper.execute_rpc",
)
NEW_ROW = CoexistenceRow(
    "D09",
    "Terminal AllGather failure and quarantined teardown",
    "04",
    "Remove legacy recoverable-error branches; retain terminal collective failure handling",
)
