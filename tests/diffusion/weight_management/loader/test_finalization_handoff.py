# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Selected finalizers retain producer/waiter read-only handoff and finality checks."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from tests.diffusion.weight_management.loader import test_writer as fixtures
from vllm_omni.diffusion.weight_management.errors import PreflightError
from vllm_omni.diffusion.weight_management.loader.catalog import ComponentFacts
from vllm_omni.diffusion.weight_management.loader.finalize import OPERATIONS, FinalizationOperation
from vllm_omni.diffusion.weight_management.loader.loader import StructureFacts, UnifiedLoader

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]
native = fixtures.native


def test_selected_replacement_matches_readonly_producer_and_waiter_manifests(native, monkeypatch):
    """Equal-layout meta replacements do no payload reads and bind the writer's final bytes."""
    import vllm_omni.diffusion.attention.backends.trtllm_calibration as calibration

    schedule = SimpleNamespace(profile="calibration-only")
    calibrated = []

    def replace_weight(model, ctx):
        """Use temporary work outside the permanent allocation scope."""
        value = model.part.weight.detach() + 1
        with ctx.memory_pools.weights():
            model.part.weight = nn.Parameter(value.clone(), requires_grad=False)

    def calibrate(config, model, schedule=None):
        """Set attributes before evaluation on both roles without reading weights."""
        assert model.training
        model.calibration_profile = schedule.profile
        calibrated.append(model)

    monkeypatch.setitem(
        OPERATIONS,
        "handoff",
        lambda model, ctx: FinalizationOperation(("part.weight",), replace_weight, identity="add-one-v1"),
    )
    monkeypatch.setattr(calibration, "apply_skip_softmax_calibration", calibrate)
    digests = []
    for waiter in (False, True):
        loader, model, preflight, _, _, weights = native()
        loader.ctx.od_config.diffusion_attention_schedule = schedule
        expected = {
            "part.weight": weights["weight"] + 1,
            "part.qkv": torch.cat([weights["q"], weights["k"], weights["v"]]),
            "part.scale": weights["scale"],
            "part.cache": torch.tensor([7.0, 8.0]),
        }
        storage = fixtures.MemfdStorage(preflight.expected_manifest, expected, waiter=waiter)
        parameter = model.part.weight
        marker = parameter.marker
        if waiter:
            monkeypatch.setattr(
                preflight.reader_state, "_read", lambda *_: pytest.fail("waiter read checkpoint payload")
            )
        try:
            loader.write(model, storage, fixtures.Transaction(storage))
            final = loader.finalize(model, storage)
            assert storage.sealed and model.part.weight is model.part.alias is parameter
            assert parameter.marker is marker and type(parameter) is fixtures.SpecialParameter
            assert model.calibration_profile == "calibration-only" and not model.training
            assert {entry.written for entry in final.entries} == {"shared" if waiter else "self"}
            for name, value in expected.items():
                assert torch.equal(final.live(name)[0], value)
                assert storage.notes.count(name) == 1
            digests.append(final.digest())
            loader.close()
            assert torch.equal(parameter, expected["part.weight"])
        finally:
            loader.close()
            storage.close()
    assert len(calibrated) == 2 and digests[0] == digests[1]


@pytest.mark.parametrize("fact", ["unknown", "replacement"])
def test_only_thin_cold_path_rejects_nonfinal_layout_facts(native, monkeypatch, fact):
    """Thin loading rejects unavailable final layouts before any payload allocation."""
    if fact == "unknown":
        monkeypatch.setattr(
            UnifiedLoader,
            "_structure_facts",
            lambda self, model: StructureFacts(components={"dit": ComponentFacts(shapes_final=False)}),
        )
    else:
        monkeypatch.setitem(
            OPERATIONS,
            "replacement",
            lambda model, ctx: FinalizationOperation(("part.weight",), lambda model, ctx: None),
        )
    with pytest.raises(PreflightError, match="thin"):
        native(plan=fixtures.ShardedPlan())
