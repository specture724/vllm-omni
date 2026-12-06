# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Register projection migration checks before legacy host validators."""

from tests.diffusion.weight_management.coexistence.registry import CoexistenceRow

ROW = "D22"
PR = "05-3"
SITES = (
    "vllm_omni/config/omni_config.py::_DiffusionConfigProjection.from_kwargs",
    "vllm_omni/config/omni_config.py::_DiffusionConfigProjection.__post_init__",
)
NEW_ROW = CoexistenceRow("D22", "Unified projection migration checks", "05", "Keep unified check_migration")
