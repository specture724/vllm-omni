# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Registry support enumeration records real constructor failures without payloads."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest

from tests.diffusion.weight_management.fakes import make_startup_context
from tests.diffusion.weight_management.loader.matrix import construction_matrix
from vllm_omni.diffusion.registry import DiffusionModelRegistry

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]
HERE = Path(__file__).parent
REPO = HERE.parents[3]


def test_real_registry_artifact_and_frozen_unsupported_baseline():
    baseline = json.loads((HERE / "structure_baseline.json").read_text())
    digest = hashlib.sha256("\n".join(sorted(baseline)).encode()).hexdigest()
    assert digest == "cabef1f597c906347bcff7cc096e47c15a21d87b27c719b72e34aac5e2ebbce4"
    artifact = json.loads((HERE / "structure_matrix.json").read_text())
    assert set(artifact) == set(DiffusionModelRegistry.get_supported_archs())
    assert any(row["failure"] != "missing_resource" for row in artifact.values())
    manifest = json.loads((HERE / "structure_resources.json").read_text())
    assert set(artifact) <= manifest.keys()
    for name, row in artifact.items():
        assert set(row) == {
            "status",
            "failure",
            "error_type",
            "message",
            "locations",
            "ownership_violations",
            "dtype_violations",
            "missing_rules",
            "components",
        }, name
        assert row["status"] in ("success", "failed", "not_attempted"), name
        for field in ("locations", "ownership_violations", "dtype_violations", "missing_rules"):
            assert isinstance(row[field], list) and all(isinstance(value, str) for value in row[field]), name
        assert isinstance(row["components"], list), name
        for component, role in row["components"]:
            assert isinstance(component, str) and component, name
            assert role in ("dit", "text_encoder", "image_encoder", "audio_encoder", "vae", "other"), name
        resource = manifest[name]["construction_resource"]
        if row["failure"] == "missing_resource":
            assert row["status"] == "not_attempted" and resource is None, name
        else:
            assert manifest[name]["model_id"] and resource["metadata_file_count"] >= 0, name
            assert len(resource["metadata_sha256"]) == 64, name
            native_sources = resource.get("native_config_sources", [])
            assert resource["metadata_file_count"] > 0 or native_sources, name
            for source in native_sources:
                assert source["selection"], name
                assert hashlib.sha256((REPO / source["path"]).read_bytes()).hexdigest() == source["sha256"], name
        if row["status"] == "success":
            assert row["failure"] is None and row["error_type"] is None and row["message"] is None, name
            assert not any(row[field] for field in ("ownership_violations", "dtype_violations", "missing_rules")), name
            if manifest[name].get("expected_weight_bearing", True):
                assert row["components"], name
        else:
            assert row["failure"] and row["message"], name


def test_registry_additions_construct_from_tracked_resources(unified):
    from vllm.config import VllmConfig

    from vllm_omni.diffusion.data import OmniDiffusionConfig

    baseline = set(json.loads((HERE / "structure_baseline.json").read_text()))
    additions = set(DiffusionModelRegistry.get_supported_archs()) - baseline
    manifest = json.loads((HERE / "structure_resources.json").read_text())
    resources = {}
    for name in additions:
        entry = manifest.get(name, {})
        resource = entry.get("resource_dir")
        assert resource is not None and (REPO / resource).is_dir(), (
            f"{name}: missing checkpoint-free resource directory"
        )
        config = OmniDiffusionConfig(
            model=str(REPO / resource), model_class_name=name, weight_backend="unified", enforce_eager=True
        )
        resources[name] = replace(make_startup_context(), od_config=config, vllm_config=VllmConfig())
    if resources:
        results = construction_matrix(resources)
        assert all(results[name].status == "success" for name in additions), {name: results[name] for name in additions}
