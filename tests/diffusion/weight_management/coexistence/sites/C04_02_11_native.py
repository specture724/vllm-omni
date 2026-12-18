# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Keep the legacy sidecar reader behind the explicit native profile boundary."""

ROW = "C04"
PR = "02-11-native"
SITES = ("vllm_omni/diffusion/models/minimax_h3/unified_build.py::validate_native_profile",)
NEW_ROW = None
