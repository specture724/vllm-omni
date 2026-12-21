# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Coexistence site registration for D01 (RFC 05-3)."""

from __future__ import annotations

ROW = "D01"
PR = "05-3"
SITES = (
    "vllm_omni/diffusion/data.py::OmniDiffusionConfig.__post_init__",
    "vllm_omni/diffusion/data.py::OmniDiffusionConfig.__post_init__",
)
NEW_ROW = None
