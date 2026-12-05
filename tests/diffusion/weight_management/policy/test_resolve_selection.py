# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Pure module-policy selection over catalog references."""

from __future__ import annotations

import io
from dataclasses import FrozenInstanceError, replace

import pytest
import torch

from vllm_omni.diffusion.weight_management.errors import PlanningError
from vllm_omni.diffusion.weight_management.policy import (
    ComponentRef,
    ComponentSetting,
    HostPolicy,
    Mode,
    SelectedComponent,
    Selector,
    WeightTransfer,
    parse_policy_choice,
    resolve_selection,
)

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.fixture
def policy():
    result = parse_policy_choice("module", None, host=HostPolicy(True, 0))
    assert result is not None
    return result


def test_module_preset_preserves_declaration_order_and_ignores_absence(policy):
    refs = [
        ComponentRef("encoder", "text_encoder", False),
        ComponentRef("decoder", "vae", False),
        ComponentRef("auxiliary", "other", False),
        ComponentRef("transformer", "dit", False),
    ]
    result = resolve_selection(policy, refs, pipeline="MiniMaxH3Pipeline")
    assert result.selected == (
        SelectedComponent("encoder", "text_encoder", "text_encoder", ComponentSetting(Mode.MODULE), "error"),
        SelectedComponent("transformer", "dit", "dit", ComponentSetting(Mode.MODULE), "error"),
    )
    assert result.resident_layers == {}
    assert result.unmatched == ()
    assert resolve_selection(policy, [], pipeline="MiniMaxH3Pipeline").selected == ()


def test_named_null_excludes_before_hsdp_and_role_remains_matched(policy):
    policy = replace(
        policy,
        selectors=(
            Selector("dit", "role", ComponentSetting(Mode.MODULE), "error", "error"),
            Selector("transformer", "name", None, "error", "error"),
        ),
    )
    result = resolve_selection(policy, [ComponentRef("transformer", "dit", True)], pipeline="Pipeline")
    assert result.selected == ()
    assert result.unmatched == ()


def test_named_setting_replaces_null_role_and_retains_its_controls(policy):
    policy = replace(
        policy,
        selectors=(
            Selector("dit", "role", None, "error", "error"),
            Selector("transformer", "name", ComponentSetting(Mode.MODULE), "error", "skip"),
        ),
    )
    result = resolve_selection(policy, [ComponentRef("transformer", "dit", False)], pipeline="Pipeline")
    assert result.selected == (
        SelectedComponent("transformer", "dit", "transformer", ComponentSetting(Mode.MODULE), "skip"),
    )
    assert result.unmatched == ()


def test_strict_unmatched_keys_are_sorted_including_null_selectors(policy):
    policy = replace(
        policy,
        selectors=(
            *policy.selectors,
            Selector("z_absent", "name", None, "error", "error"),
            Selector("a_absent", "name", ComponentSetting(Mode.MODULE), "error", "error"),
        ),
    )
    result = resolve_selection(policy, [], pipeline="Pipeline")
    assert result.unmatched == ("a_absent", "z_absent")


def test_selected_hsdp_is_rejected(policy):
    with pytest.raises(PlanningError) as caught:
        resolve_selection(policy, [ComponentRef("transformer", "dit", True)], pipeline="Pipeline")
    assert caught.value.what == (
        "component 'transformer' is managed by HSDP and cannot be offloaded under --weight-backend unified"
    )
    assert caught.value.fix == "remove 'dit' from the offload policy, or disable HSDP"
    assert caught.value.phase == "plan"


@pytest.mark.parametrize("setting", [None, ComponentSetting(Mode.MODULE)])
def test_name_cannot_select_other_role_even_with_null(policy, setting):
    policy = replace(policy, selectors=(Selector("auxiliary", "name", setting, "error", "error"),))
    with pytest.raises(PlanningError) as caught:
        resolve_selection(policy, [ComponentRef("auxiliary", "other", True)], pipeline="Pipeline")
    assert caught.value.what == "component 'auxiliary' has role 'other' and cannot be selected by key 'auxiliary'"


@pytest.mark.parametrize(
    "setting",
    [
        ComponentSetting(Mode.LAYER),
        ComponentSetting(Mode.MODULE, WeightTransfer.ALLGATHER),
        ComponentSetting(Mode.MODULE, resident_layers=1),
        ComponentSetting(Mode.MODULE, units=("adaln",)),
    ],
)
def test_unsupported_typed_settings_cannot_silently_execute(policy, setting):
    policy = replace(policy, selectors=(Selector("dit", "role", setting, "ignore", "error"),))
    with pytest.raises(PlanningError, match="only module mode with rank-local transfer is supported"):
        resolve_selection(policy, [ComponentRef("transformer", "dit", False)], pipeline="Pipeline")


def test_selection_and_refs_are_frozen_and_picklable(policy):
    refs = [ComponentRef("transformer", "dit", False)]
    result = resolve_selection(policy, refs, pipeline="Pipeline")
    with pytest.raises(TypeError):
        result.resident_layers["dit"] = 1
    with pytest.raises(FrozenInstanceError):
        result.selected = ()
    with pytest.raises(FrozenInstanceError):
        refs[0].name = "changed"
    buffer = io.BytesIO()
    torch.save((policy, refs, result), buffer)
    buffer.seek(0)
    restored_policy, restored_refs, restored_result = torch.load(buffer, weights_only=False)
    assert restored_result == result
    assert restored_result == resolve_selection(restored_policy, restored_refs, pipeline="Pipeline")
