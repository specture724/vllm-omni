# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Registry support enumeration records real constructor failures without payloads."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from torch import nn

from tests.diffusion.weight_management.fakes import make_startup_context
from tests.diffusion.weight_management.loader.test_construct_api import DeferredPipeline, DerivedPipeline, TinyPipeline
from vllm_omni.diffusion.registry import DiffusionModelRegistry
from vllm_omni.diffusion.weight_management.interfaces import WeightStack
from vllm_omni.diffusion.weight_management.loader.matrix import construction_matrix, write_structure_matrix
from vllm_omni.diffusion.weight_management.startup import clear_process_weight_stack, set_process_weight_stack

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]
HERE = Path(__file__).parent
REPO = HERE.parents[3]


class UnownedPipeline(nn.Module):
    def __init__(self, od_config):
        super().__init__()
        self.unowned = nn.Linear(1, 1)


class ReadingPipeline(nn.Module):
    def __init__(self, od_config):
        super().__init__()
        torch.load("forbidden-payload.pt")


class MissingRulePipeline(nn.Module):
    def __init__(self, od_config):
        super().__init__()
        from transformers import BertModel

        from vllm_omni.diffusion.model_loader.construct import hf_component

        self.transformer = hf_component(BertModel.from_pretrained, od_config.model, local_files_only=True)


def _context(pipeline):
    return replace(
        make_startup_context(),
        load_format="custom_pipeline",
        custom_pipeline_name=f"{pipeline.__module__}.{pipeline.__qualname__}",
    )


def _check_additions(resources):
    baseline = set(json.loads((HERE / "structure_baseline.json").read_text()))
    additions = set(DiffusionModelRegistry.get_supported_archs()) - baseline
    assert additions <= resources.keys(), (
        f"new pipelines require checkpoint-free resources: {sorted(additions - resources.keys())}"
    )
    if additions:
        results = construction_matrix(resources, expected_weight_bearing=additions)
        assert all(results[name].status == "success" for name in additions), {name: results[name] for name in additions}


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


def test_new_registry_pipelines_require_resources_and_success(monkeypatch):
    monkeypatch.setattr(DiffusionModelRegistry, "get_supported_archs", lambda: {"NewPipeline"})
    with pytest.raises(AssertionError, match="require checkpoint-free resources"):
        _check_additions({})
    owner = object()
    set_process_weight_stack(WeightStack.UNIFIED, owner=owner)
    try:
        with pytest.raises(AssertionError, match="read_trap"):
            _check_additions({"NewPipeline": _context(ReadingPipeline)})
        _check_additions({"NewPipeline": _context(TinyPipeline)})
    finally:
        clear_process_weight_stack(owner=owner)


def test_registry_additions_construct_from_tracked_resources():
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
    owner = object()
    set_process_weight_stack(WeightStack.UNIFIED, owner=owner)
    try:
        _check_additions(resources)
    finally:
        clear_process_weight_stack(owner=owner)


def test_matrix_retains_residual_meta_and_ownership_diagnostics_and_writes_json(tmp_path, monkeypatch):
    monkeypatch.setattr(DiffusionModelRegistry, "get_supported_archs", lambda: {"Derived", "Unowned"})
    owner = object()
    set_process_weight_stack(WeightStack.UNIFIED, owner=owner)
    try:
        rows = construction_matrix({"Derived": _context(DerivedPipeline), "Unowned": _context(UnownedPipeline)})
    finally:
        clear_process_weight_stack(owner=owner)
    assert rows["Derived"].status == "failed" and any("cache" in location for location in rows["Derived"].locations)
    assert rows["Unowned"].failure == "incomplete"
    assert all("unowned" in violation for violation in rows["Unowned"].ownership_violations)
    path = tmp_path / "matrix.json"
    write_structure_matrix(path, rows)
    first = path.read_bytes()
    write_structure_matrix(path, dict(reversed(tuple(rows.items()))))
    assert path.read_bytes() == first


def test_matrix_records_missing_rule_class_and_generation_diagnostic(tmp_path, monkeypatch):
    from transformers import BertConfig

    from vllm_omni.diffusion.data import OmniDiffusionConfig

    BertConfig(hidden_size=8, intermediate_size=8, num_hidden_layers=1, num_attention_heads=1).save_pretrained(tmp_path)
    monkeypatch.setattr(DiffusionModelRegistry, "get_supported_archs", lambda: {"MissingRule"})
    config = OmniDiffusionConfig(model=str(tmp_path), model_class_name="MissingRulePipeline")
    ctx = replace(_context(MissingRulePipeline), od_config=config)
    owner = object()
    set_process_weight_stack(WeightStack.UNIFIED, owner=owner)
    try:
        row = construction_matrix({"MissingRule": ctx})["MissingRule"]
    finally:
        clear_process_weight_stack(owner=owner)
    assert row.failure == "missing_rule"
    assert row.missing_rules == ("transformers.BertModel",)
    assert row.locations


def test_matrix_resource_expectation_rejects_deferred_structure_without_changing_tensorless_loader(monkeypatch):
    monkeypatch.setattr(DiffusionModelRegistry, "get_supported_archs", lambda: {"Deferred"})
    owner = object()
    set_process_weight_stack(WeightStack.UNIFIED, owner=owner)
    try:
        resources = {"Deferred": _context(DeferredPipeline)}
        assert construction_matrix(resources)["Deferred"].status == "success"
        row = construction_matrix(resources, expected_weight_bearing={"Deferred"})["Deferred"]
        assert row.failure == "empty_structure" and row.message is not None
        assert "constructor built none" in row.message
    finally:
        clear_process_weight_stack(owner=owner)


def test_matrix_enumerates_registry_and_records_real_success_and_missing_resources(monkeypatch):
    monkeypatch.setattr(DiffusionModelRegistry, "get_supported_archs", lambda: {"Tiny", "Missing"})
    context = replace(
        make_startup_context(),
        load_format="custom_pipeline",
        custom_pipeline_name=f"{TinyPipeline.__module__}.TinyPipeline",
    )
    owner = object()
    set_process_weight_stack(WeightStack.UNIFIED, owner=owner)
    try:
        result = construction_matrix({"Tiny": context})
    finally:
        clear_process_weight_stack(owner=owner)
    assert set(result) == {"Tiny", "Missing"}
    assert result["Tiny"].status == "success"
    assert result["Tiny"].components == (("dit", "dit"), ("data", "other"))
    assert result["Missing"].status == "not_attempted"
    assert result["Missing"].failure == "missing_resource"


def test_matrix_diagnostic_locations_do_not_expose_the_upstream_install_root():
    from vllm import __file__ as vllm_source

    from vllm_omni.diffusion.weight_management.loader.matrix import _portable

    location = str(Path(vllm_source).resolve().parent / "transformers_utils/config.py") + ":478/parse"
    assert _portable(location, make_startup_context()) == "vllm/transformers_utils/config.py:478/parse"
