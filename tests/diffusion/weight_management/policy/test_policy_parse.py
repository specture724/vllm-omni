# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Basic module policy choices and transport contracts."""

from __future__ import annotations

import io
import json
import subprocess
import sys
from dataclasses import FrozenInstanceError, replace

import pytest
import torch

from vllm_omni.diffusion.weight_management.errors import ConfigError
from vllm_omni.diffusion.weight_management.policy import (
    ComponentSetting,
    HostPolicy,
    Mode,
    Preset,
    parse_policy_choice,
)

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]

HOST = HostPolicy(True, 0)


@pytest.mark.parametrize("preset", [None, "none", Preset.NONE])
def test_none_disables_offload(preset):
    assert parse_policy_choice(preset, None, host=HOST) is None


@pytest.mark.parametrize("preset", ["module", Preset.MODULE])
def test_module_preset_selects_only_published_roles(preset):
    policy = parse_policy_choice(preset, None, host=HOST)
    assert policy is not None
    assert [s.key for s in policy.selectors] == ["dit", "image_encoder", "text_encoder"]
    assert all(s.setting == ComponentSetting(Mode.MODULE) for s in policy.selectors)
    assert all((s.by, s.if_absent, s.if_no_blocks) == ("role", "ignore", "error") for s in policy.selectors)
    assert policy.host is HOST
    assert policy.pending_resident_layers == 0
    assert policy.origin.preset is Preset.MODULE


@pytest.mark.parametrize("preset", ["unknown", 1, False, []])
def test_unknown_preset_is_a_config_error(preset):
    with pytest.raises(ConfigError) as caught:
        parse_policy_choice(preset, None, host=HOST)
    assert type(caught.value) is ConfigError
    assert caught.value.what == (
        f"unknown --diffusion-offload preset {preset!r}; choose from: none, module, layerwise, distributed-layerwise"
    )
    assert caught.value.phase == "config"
    assert (caught.value.stage_id, caught.value.rank, caught.value.world_size) == (None, None, None)


@pytest.mark.parametrize("preset", ["layerwise", "distributed-layerwise"])
def test_advanced_presets_are_explicitly_unavailable(preset):
    with pytest.raises(ConfigError) as caught:
        parse_policy_choice(preset, None, host=HOST)
    assert caught.value.what == (
        f"--diffusion-offload preset {preset!r} is not available; only module and none are supported by unified CPU offload"
    )


@pytest.mark.parametrize("document", [{}, {"components": {"dit": {"mode": "module"}}}, "{}", []])
def test_custom_documents_are_explicitly_unavailable(document):
    with pytest.raises(ConfigError) as caught:
        parse_policy_choice(None, document, host=HOST)
    assert caught.value.what == (
        "--diffusion-offload-policy is not available; use --diffusion-offload module for unified CPU offload"
    )


@pytest.mark.parametrize("preset", ["module", "none"])
def test_same_source_inputs_are_mutually_exclusive(preset):
    with pytest.raises(ConfigError) as caught:
        parse_policy_choice(preset, {}, host=HOST)
    assert caught.value.what == (
        "--diffusion-offload and --diffusion-offload-policy are mutually exclusive within one config source"
    )
    assert caught.value.fix == "keep only one of them"


def test_policy_is_frozen_comparable_and_picklable():
    policy = parse_policy_choice("module", None, host=HOST)
    assert policy is not None
    assert policy == replace(policy, origin=replace(policy.origin, canonical="different provenance"))
    assert policy != replace(policy, host=HostPolicy(False, 0))
    with pytest.raises(FrozenInstanceError):
        policy.pending_resident_layers = 1
    with pytest.raises(FrozenInstanceError):
        policy.host.pin_cpu_memory = False
    with pytest.raises(FrozenInstanceError):
        policy.selectors[0].setting.units = ("unsupported",)
    buffer = io.BytesIO()
    torch.save(policy, buffer)
    buffer.seek(0)
    assert torch.load(buffer, weights_only=False) == policy


def test_policy_import_is_isolated_from_legacy_and_concrete_implementations():
    code = """
import json, sys
import vllm_omni
baseline = set(sys.modules)
from vllm_omni.diffusion.weight_management import policy
forbidden = (
    'vllm_omni.host_weight_runtime', 'vllm_omni.diffusion.offloader',
    'vllm_omni.diffusion.weight_management.loader', 'vllm_omni.diffusion.weight_management.host',
    'vllm_omni.diffusion.weight_management.offload', 'vllm_omni.diffusion.weight_management.components',
    'vllm_omni.diffusion.weight_management.startup', 'vllm_omni.diffusion.data',
)
print(json.dumps(sorted(m for m in set(sys.modules) - baseline
                       if any(m == p or m.startswith(p + '.') for p in forbidden))))
"""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=180)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout.strip().splitlines()[-1]) == []
