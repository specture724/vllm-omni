# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Register late model-enrichment policy checks."""

from tests.diffusion.weight_management.coexistence.registry import CoexistenceRow

ROW = "D20"
PR = "05-3"
SITES = ("vllm_omni/diffusion/data.py::OmniDiffusionConfig.enrich_config",)
NEW_ROW = CoexistenceRow("D20", "Late unified policy checks", "05", "Keep unified check_late after model enrichment")
