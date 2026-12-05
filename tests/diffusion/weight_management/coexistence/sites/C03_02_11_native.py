# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Native H3 rejects optional upscaler and AdaLN staging before payload reads."""

ROW = "C03"
PR = "02-11-native"
SITES = ("vllm_omni/diffusion/models/minimax_h3/unified_build.py::validate_native_profile",)
NEW_ROW = None
