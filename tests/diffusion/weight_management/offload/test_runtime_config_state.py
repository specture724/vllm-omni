# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Existing deployment sharing stays worker-owned state rather than a diffusion input."""

import copy
from dataclasses import fields
from multiprocessing.reduction import ForkingPickler

import pytest
from omegaconf import OmegaConf

from vllm_omni.config.omni_config import _DIFFUSION_INTERNAL_FIELDS, _DiffusionConfigProjection
from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.model_loader.diffusers_loader import DiffusersPipelineLoader
from vllm_omni.distributed.weight_sharing.session import SharedWeightGroupConfig

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def test_existing_sharing_state_defaults_to_none_and_survives_worker_transport():
    """The legacy loader sees absence until startup attaches its existing deployment config."""
    config = OmniDiffusionConfig(model=None)
    assert config.weight_sharing is None
    loader = object.__new__(DiffusersPipelineLoader)
    loader.od_config = config
    assert loader._get_shared_weight_group() is None
    original = copy.deepcopy(config)
    sharing = SharedWeightGroupConfig(
        group_id="group",
        generation=1,
        session_id="session",
        provider_id="ar",
        consumer_id="dit",
        role="consumer",
        rank=0,
        tp_size=1,
        device_uuid="device",
        model_id="model",
        checkpoint_revision="revision",
        layout="layout",
        payload=b"opaque",
    )
    config.weight_sharing = sharing
    assert loader._get_shared_weight_group() is sharing
    assert config == original and "weight_sharing" not in repr(config)
    for restored in (copy.deepcopy(config), ForkingPickler.loads(ForkingPickler.dumps(config))):
        assert restored.weight_sharing == sharing
    field = next(item for item in fields(config) if item.name == "weight_sharing")
    assert not field.init and not field.repr and not field.compare
    assert "weight_sharing" in _DIFFUSION_INTERNAL_FIELDS
    assert "weight_sharing" not in {item.name for item in fields(_DiffusionConfigProjection)}


@pytest.mark.parametrize("constructor", [OmniDiffusionConfig, OmniDiffusionConfig.from_kwargs])
def test_diffusion_inputs_cannot_set_worker_sharing(constructor):
    """Runtime typing must not add a diffusion constructor or normalized input control."""
    with pytest.raises((TypeError, ValueError), match="weight_sharing"):
        constructor(model=None, weight_sharing={"provider_stage": 0, "consumer_stage": 1})


def test_diffusion_yaml_cannot_set_worker_sharing(tmp_path):
    """YAML remains unable to inject the existing AR/DiT deployment state."""
    path = tmp_path / "diffusion.yaml"
    path.write_text("weight_sharing:\n  provider_stage: 0\n  consumer_stage: 1\n")
    with pytest.raises((TypeError, ValueError), match="weight_sharing"):
        OmniDiffusionConfig.from_kwargs(**OmegaConf.load(path))
