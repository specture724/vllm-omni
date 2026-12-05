# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Register the shared catalog query mode selector."""

from tests.diffusion.weight_management.coexistence.registry import CoexistenceRow

ROW = "D08"
PR = "04-2"
SITES = (
    "vllm_omni/diffusion/weight_management/components.py::is_unified_stack",
    "vllm_omni/diffusion/weight_management/components.py::repeated_block_paths",
)
NEW_ROW = CoexistenceRow("D08", "Mode-aware component catalog queries", "02", "Remove legacy catalog query closures")
