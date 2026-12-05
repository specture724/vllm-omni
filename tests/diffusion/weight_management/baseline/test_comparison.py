# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import hashlib
import json
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from vllm.config.quantization import QuantSpec

from tests.diffusion.weight_management.baseline import compare_snapshots, snapshot_model
from tests.diffusion.weight_management.baseline.exceptions import ComparisonException
from tests.diffusion.weight_management.baseline.worker import configuration
from vllm_omni.diffusion.data import OmniDiffusionConfig

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def fixture_model():
    model = nn.Module()
    model.layer = nn.Linear(3, 2, bias=False)
    model.layer.weight.data.copy_(torch.arange(6).reshape(2, 3))
    model.tied = model.layer
    model.register_buffer("persistent", torch.arange(5))
    model.register_buffer("derived", torch.arange(3, dtype=torch.bfloat16), persistent=False)
    model.external = SimpleNamespace(module=nn.Linear(2, 1, bias=False), table=torch.arange(4))
    return model


def test_snapshot_covers_structure_buffers_data_and_aliases():
    model = fixture_model()
    snapshot = snapshot_model(model, roots=("external.module",), data=("external.table",), chunk_elements=2)
    assert snapshot["modules"]["layer"] == "torch.nn.modules.linear.Linear"
    assert snapshot["modules"]["external.module"] == "torch.nn.modules.linear.Linear"
    assert snapshot["module_aliases"]["tied"] == "layer"
    assert snapshot["tensors"]["derived"]["kind"] == "nonpersistent_buffer"
    assert snapshot["tensors"]["persistent"]["kind"] == "buffer"
    assert snapshot["tensors"]["external.table"]["kind"] == "data"
    assert snapshot["object_aliases"]["tied.weight"] == "layer.weight"
    assert (
        snapshot["tensors"]["layer.weight"]["sha256"]
        == hashlib.sha256(torch.arange(6, dtype=torch.float32).numpy().tobytes()).hexdigest()
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float8_e4m3fn])
def test_hash_is_logical_and_bounded_for_noncontiguous_views(dtype, monkeypatch):
    model = nn.Module()
    storage = torch.full((7, 11), 99, dtype=dtype)
    model.register_buffer("view", storage[::2, ::3].t())
    model.view.copy_(torch.arange(16).reshape(4, 4).to(dtype))
    model.register_buffer("same", model.view.contiguous())
    reshape = torch.Tensor.reshape

    def bounded_reshape(tensor, *shape):
        assert tensor.numel() <= 3
        return reshape(tensor, *shape)

    monkeypatch.setattr(torch.Tensor, "reshape", bounded_reshape)
    snapshot = snapshot_model(model, chunk_elements=3)
    assert snapshot["tensors"]["view"]["sha256"] == snapshot["tensors"]["same"]["sha256"]
    assert snapshot["tensors"]["view"]["stride"] != snapshot["tensors"]["same"]["stride"]
    model.register_buffer("other_view", storage[1:2])
    snapshot = snapshot_model(model, chunk_elements=3)
    assert snapshot["storage_aliases"]["view"] == "other_view"
    assert snapshot["object_aliases"] == {}


def test_comparison_reports_each_field_and_requires_specific_exceptions():
    legacy = snapshot_model(fixture_model())
    unified = snapshot_model(fixture_model())
    unified["tensors"]["layer.weight"]["sha256"] = "changed"
    unified["tensors"]["derived"]["dtype"] = "torch.float32"
    unified["modules"]["layer"] = "changed.Class"
    del unified["tensors"]["persistent"]
    differences = compare_snapshots("fixture", legacy, unified)
    assert {(diff.path, diff.field) for diff in differences} == {
        ("layer.weight", "bytes"),
        ("derived", "dtype"),
        ("layer", "module_class"),
        ("persistent", "presence"),
    }
    exception = ComparisonException("fixture", "derived", "dtype", "intentional fp32 derived value", "gate-1")
    assert len(compare_snapshots("fixture", legacy, unified, exceptions=(exception,))) == 3
    assert len(compare_snapshots("another", legacy, unified, exceptions=(exception,))) == 4
    with pytest.raises(ValueError):
        replace(exception, reason="")
    with pytest.raises(ValueError):
        replace(exception, gate_exception="")
    with pytest.raises(ValueError):
        replace(exception, tensor_pattern="*")


def test_snapshot_rejects_meta_instead_of_claiming_a_hash():
    model = nn.Linear(2, 2, device="meta")
    with pytest.raises(ValueError, match="meta"):
        snapshot_model(model)


def test_fp8_configuration_preserves_explicit_quantization_fields(tmp_path):
    config = OmniDiffusionConfig(model=str(tmp_path), model_class_name="MiniMaxH3Pipeline", quantization_config="fp8")
    normalized = json.loads(json.dumps(configuration(config)))
    quant = normalized["quantization_config"]["attributes"]["args"]
    assert quant["linear"]["fields_set"] == ["weight"]
    assert quant["moe"]["fields_set"] == ["weight"]
    spec = config.quantization_config.args.linear
    config.quantization_config.args.linear = QuantSpec(weight=spec.weight, activation=None)
    explicit = json.loads(json.dumps(configuration(config)))
    explicit_quant = explicit["quantization_config"]["attributes"]["args"]
    assert explicit_quant["linear"]["fields_set"] == ["activation", "weight"]
    assert explicit_quant["linear"]["weight"] == quant["linear"]["weight"]
    assert explicit_quant["linear"]["activation"] == quant["linear"]["activation"]
    assert explicit != normalized


@pytest.mark.parametrize("set_type", [set, frozenset])
def test_configuration_sorts_set_members_without_losing_values(set_type):
    assert configuration(set_type()) == []
    assert configuration(set_type(("weight", "activation"))) == ["activation", "weight"]
    assert configuration(set_type((3, "activation", (2, 1)))) == ["activation", 3, [2, 1]]
