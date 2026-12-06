# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import json
from pathlib import Path

import pytest

from tools.weight_management.render_support_matrix import render
from vllm_omni.diffusion.registry import DiffusionModelRegistry

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]
ROOT = Path(__file__).resolve().parents[4]
EVIDENCE = ROOT / "tests/diffusion/weight_management/loader"


def test_support_matrix_document_matches_registry_evidence_and_renderer():
    rows = json.loads((EVIDENCE / "structure_matrix.json").read_text())
    resources = json.loads((EVIDENCE / "structure_resources.json").read_text())
    assert set(rows) == set(DiffusionModelRegistry.get_supported_archs())
    expected = render(rows, resources)
    assert (ROOT / "docs/user_guide/diffusion/weight_management_support_matrix.md").read_text() == expected
    assert render(dict(reversed(tuple(rows.items()))), resources) == expected
    features = (ROOT / "docs/user_guide/diffusion_features.md").read_text()
    assert "diffusion/weight_management_support_matrix.md" in features


def test_renderer_keeps_missing_resources_distinct_from_failed_construction():
    empty: dict[str, list[str]] = dict(
        locations=[], ownership_violations=[], dtype_violations=[], missing_rules=[], components=[]
    )
    rows = {
        "Unattempted": {**empty, "status": "not_attempted", "failure": "missing_resource", "message": "no bundle"},
        "Attempted": {**empty, "status": "failed", "failure": "read_trap", "message": "payload|read\nlocation"},
        "Constructed": {**empty, "status": "success", "failure": None, "message": None},
    }
    result = render(rows, dict.fromkeys(rows, {}))
    assert "| Unattempted | not_attempted | `missing_resource:" in result
    assert "| Attempted | failed | `read_trap: payload&#124;read" in result
    assert "| Constructed | success | `none` | not established | Not migrated in this work" in result
