# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Basic module policy survives public configuration and stage projection."""

import pytest

from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.weight_management.errors import ConfigError
from vllm_omni.diffusion.weight_management.startup import execution_offload_facts

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.fixture(autouse=True)
def clean_prompt_cache_environment(monkeypatch):
    monkeypatch.delenv("OMNI_DIFFUSION_PROMPT_EMBED_CACHE", raising=False)
    monkeypatch.delenv("OMNI_DIFFUSION_PROMPT_EMBED_CACHE_SIZE", raising=False)


@pytest.mark.parametrize("projected", [False, True])
@pytest.mark.parametrize("preset", [None, "none", "module"])
def test_basic_config_preserves_choice_and_offload_facts(projected, preset, tmp_path):
    from vllm_omni.config.omni_config import _DiffusionConfigProjection

    factory = _DiffusionConfigProjection.from_kwargs if projected else OmniDiffusionConfig
    config = factory(model=str(tmp_path), weight_backend="unified", diffusion_offload=preset)
    assert config.diffusion_offload == preset
    facts = execution_offload_facts(config)
    assert facts.whole_component_offload is (preset == "module")
    assert not facts.weight_collectives and not facts.text_encoder_allgather
    assert not config.enable_cpu_offload and not config.enable_layerwise_offload


@pytest.mark.parametrize("preset", ["module", "none"])
@pytest.mark.parametrize("flag", ["--weight-backend", "--weight_backend"])
def test_cli_and_engine_args_preserve_module_preset(preset, tmp_path, flag):
    from vllm_omni.config.config_factory import StageConfigFactory
    from vllm_omni.engine.arg_utils import OmniEngineArgs
    from vllm_omni.entrypoints.cli.serve import OmniServeCommand
    from vllm_omni.utils.tracking_parser import TrackingArgumentParser

    parser = TrackingArgumentParser()
    OmniServeCommand().subparser_init(parser.add_subparsers(dest="command"))
    args = parser.parse_args(
        [
            "serve",
            str(tmp_path),
            "--omni",
            flag,
            "unified",
            "--diffusion-offload",
            preset,
        ]
    )
    args.model = args.model_tag
    assert OmniEngineArgs.from_cli_args(args).diffusion_offload == preset
    stage = StageConfigFactory.create_default_diffusion(args.get_explicit_kwargs_dict())[0]
    config = OmniDiffusionConfig.from_kwargs(**dict(stage["engine_args"]))
    assert config.weight_backend == "unified" and config.diffusion_offload == preset


def test_structured_stage_projection_preserves_policy(tmp_path):
    from vllm_omni.config.omni_config import (
        VllmOmniConfig,
        extract_diffusion_stage_config_kwargs,
    )
    from vllm_omni.config.pipeline_registry import resolve_pipeline_config
    from vllm_omni.engine.stage_init_utils import build_engine_args_dict_from_omni_stage_config

    deploy = tmp_path / "unified.yaml"
    deploy.write_text(
        "pipeline: dreamzero\nstages:\n  - stage_id: 0\n    weight_backend: unified\n    diffusion_offload: module\n"
    )
    config = VllmOmniConfig.from_pipeline_config(resolve_pipeline_config("dreamzero"), deploy_config_path=str(deploy))
    stage = config.stage_by_id(0)
    engine_args = build_engine_args_dict_from_omni_stage_config(stage, model=str(tmp_path))
    kwargs = extract_diffusion_stage_config_kwargs(
        engine_args, stage_id=stage.stage_id, include_engine_adapter_metadata=True
    )
    materialized = OmniDiffusionConfig.from_kwargs(**kwargs)
    assert materialized.diffusion_offload == "module"
    assert not materialized.enable_cpu_offload


def test_legacy_default_and_existing_offload_flag_stay_operational(tmp_path):
    config = OmniDiffusionConfig(model=str(tmp_path), enable_cpu_offload=True)
    assert config.weight_backend == "legacy"
    assert config.diffusion_offload is None
    assert config.enable_cpu_offload
    with pytest.raises(ConfigError, match="requires.*unified"):
        OmniDiffusionConfig(model=str(tmp_path), diffusion_offload="module")


@pytest.mark.parametrize("preset", ["unknown", True])
def test_unavailable_presets_fail_before_model_construction(preset, tmp_path):
    with pytest.raises(ConfigError):
        OmniDiffusionConfig(model=str(tmp_path), weight_backend="unified", diffusion_offload=preset)


def test_unified_rejects_submodule_legacy_flag(tmp_path):
    with pytest.raises(ConfigError, match="enable_submodule_offload"):
        OmniDiffusionConfig(model=str(tmp_path), weight_backend="unified", enable_submodule_offload=True)


@pytest.mark.parametrize("pin", [True, False])
def test_runner_passes_concrete_policy_to_startup(monkeypatch, pin, tmp_path):
    from tests.diffusion.weight_management.fakes import FakeMemoryPools, FakeRuntimeFactory
    from tests.diffusion.weight_management.test_worker_dispatch import _make_runner
    from vllm_omni.diffusion.worker import diffusion_model_runner as runner_mod

    monkeypatch.setattr(runner_mod.current_omni_platform, "init_diffusion_model_runner_runtime", lambda **kw: None)
    monkeypatch.setattr(runner_mod.current_omni_platform, "supports_torch_inductor", lambda: False)
    monkeypatch.setattr(runner_mod, "get_cache_backend", lambda *a, **kw: None)
    monkeypatch.setattr(runner_mod.InteractionCoordinator, "build", lambda *args: None)
    cfg = OmniDiffusionConfig(
        model=str(tmp_path), weight_backend="unified", diffusion_offload="module", pin_cpu_memory=pin
    )
    runner = _make_runner(cfg)
    factory = FakeRuntimeFactory()
    from tests.diffusion.weight_management.fakes import install_runtime

    install_runtime(monkeypatch, factory)
    try:
        runner.load_model(memory_pools=FakeMemoryPools())
        assert factory.offloader is not None
        policy = factory.offloader.ctx.policy
        assert policy is not None
        assert {selector.key for selector in policy.selectors} == {"dit", "image_encoder", "text_encoder"}
        assert policy.host.pin_cpu_memory is pin
        assert policy.host.registration_limit_bytes == 0
    finally:
        runner.close_weight_runtime()
