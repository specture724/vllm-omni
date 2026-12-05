# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Public snapshot and comparison behavior on independently constructed fixtures."""

import hashlib
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from tests.diffusion.weight_management.baseline import compare_snapshots, snapshot_model
from tests.diffusion.weight_management.baseline.exceptions import ComparisonException

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def fixture_model():
    """Return a small independent graph, including state outside registered trees."""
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
        """Fail if exporting attempts a potentially copying reshape above the tile bound."""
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
