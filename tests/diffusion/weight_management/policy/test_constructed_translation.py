# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import json
import logging
import shlex
from dataclasses import replace
from itertools import product
from operator import attrgetter
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from tests.diffusion.models.minimax_h3 import test_minimax_h3_unified as native_fixtures
from tests.diffusion.weight_management.fakes import make_startup_context
from tests.diffusion.weight_management.offload import test_discovery as discovery_fixtures
from tests.diffusion.weight_management.offload.conftest import topology
from vllm_omni.diffusion import registry
from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.models.interface import SupportsComponentDiscovery
from vllm_omni.diffusion.offloader.base import OffloadConfig
from vllm_omni.diffusion.offloader.config import OffloadStrategy
from vllm_omni.diffusion.offloader.offload_plan import OffloadPlan
from vllm_omni.diffusion.offloader.plan_resolver import resolve_offload_plan
from vllm_omni.diffusion.weight_management import observability
from vllm_omni.diffusion.weight_management.components import ComponentDecl, declare_components
from vllm_omni.diffusion.weight_management.errors import PlanningError
from vllm_omni.diffusion.weight_management.loader.catalog import ComponentFacts, build_catalog
from vllm_omni.diffusion.weight_management.offload.plan import UnitKind
from vllm_omni.diffusion.weight_management.offload.planner import UnifiedOffloader
from vllm_omni.diffusion.weight_management.policy import LEGACY_VAE_LIFECYCLE_MODELS, startup_policy

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]
unified = discovery_fixtures.unified
single_rank_tp = native_fixtures.single_rank_tp
native_checkpoint = native_fixtures.native_checkpoint


class Repeated(nn.Module):
    _layerwise_offload_blocks_attrs = ["layers"]

    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(4, 4, bias=False) for _ in range(4)])

    def forward(self, value):
        for layer in self.layers:
            value = layer(value)
        return value


class RegisteredPipeline(nn.Module, SupportsComponentDiscovery):
    _dit_modules = ["box.denoiser", "dit_alias"]
    _encoder_modules = ["box.mllm", "image_encoder", "vae_encoder", "text_stub"]
    _vae_modules = ["vae_encoder"]
    _offload_plan = OffloadPlan(
        block_attrs={"box.denoiser": ("layers",)},
        encoder_component_types={"box.mllm": "text_encoder", "text_stub": "text_encoder"},
        encoder_block_attrs={"box.mllm": ("layers",)},
    )

    def __init__(self, *, od_config):
        super().__init__()
        self.box = SimpleNamespace(denoiser=Repeated(), mllm=Repeated())
        self.dit_alias = self.box.denoiser
        self.image_encoder = nn.Linear(4, 4)
        self.vae_encoder = nn.Linear(4, 4)
        self.latent_upscaler = nn.Linear(4, 4)
        self.text_stub = nn.Linear(4, 4) if od_config.additional_config.get("empty_text_encoder") else None
        declarations = [
            ComponentDecl("language", "text_encoder", "box.mllm", repeated_blocks=("layers",)),
            ComponentDecl("denoiser", "dit", ("box.denoiser", "dit_alias"), repeated_blocks=("layers",)),
            ComponentDecl("vision", "image_encoder", "image_encoder", repeated_blocks=()),
            ComponentDecl("codec", "vae", "vae_encoder", repeated_blocks=()),
            ComponentDecl("latent_upscaler", "other", "latent_upscaler", repeated_blocks=()),
        ]
        if self.text_stub is not None:
            declarations.append(ComponentDecl("stub", "text_encoder", "text_stub", repeated_blocks=()))
        declare_components(self, tuple(declarations))


@pytest.fixture
def registered(monkeypatch):
    monkeypatch.setattr(registry.DiffusionModelRegistry, "models", dict(registry.DiffusionModelRegistry.models))
    registry.DiffusionModelRegistry.register_model(RegisteredPipeline.__name__, RegisteredPipeline)
    return RegisteredPipeline.__name__


def config(stack, name, **fields):
    return OmniDiffusionConfig(
        weight_backend=stack,
        model_class_name=name,
        pin_cpu_memory=False,
        enforce_eager=True,
        **fields,
    )


def construct(name, *, stub=False):
    options = config("unified", name, additional_config={"empty_text_encoder": stub})
    cls = registry.resolve_diffusion_pipeline_cls(options)
    assert cls is not None
    with torch.device("meta"):
        return cls(od_config=options)


def compare(pipeline, name, fields, *, caplog=None):
    old_config = config("legacy", name, **fields)
    old_options = OffloadConfig.from_od_config(old_config)
    old = resolve_offload_plan(pipeline, old_options)
    new_config = config("unified", name, **fields)
    policy = startup_policy(new_config, log=caplog is not None)
    catalog = build_catalog(pipeline)
    ctx = replace(make_startup_context(), od_config=new_config, policy=policy)
    new = UnifiedOffloader(ctx).plan(catalog, topology(), policy)
    vae_ids = {
        id(attrgetter(path)(pipeline))
        for entry in catalog.entries.values()
        if entry.decl.role == "vae"
        for path in entry.roots
    }
    layer = old_options.strategy in (OffloadStrategy.LAYER_WISE, OffloadStrategy.DISTRIBUTED_LAYER_WISE)
    legacy = {
        id(component.module): component
        for component in (*old.dits, *old.encoders)
        if old_options.strategy is not OffloadStrategy.NONE
        and component.selected
        and id(component.module) not in vae_ids
        and (not layer or component.stacks or component.on_demand)
    }
    effective = {
        id(attrgetter(path)(pipeline))
        for name, placement in new.components.items()
        if placement.units
        for path in catalog.entries[name].roots
    }
    assert effective == set(legacy)
    for name, placement in new.components.items():
        roots = {id(attrgetter(path)(pipeline)) for path in catalog.entries[name].roots}
        if not placement.units:
            continue
        units = [new.units[unit] for unit in placement.units]
        assert placement.mode == ("layer" if layer else "module")
        for unit in units:
            role = "dit" if catalog.entries[name].decl.role == "dit" else "text_encoder"
            expected = (
                old_options.transfer_for(role).value
                if old_options.strategy is OffloadStrategy.DISTRIBUTED_LAYER_WISE and unit.kind is UnitKind.BLOCK
                else "rank-local"
            )
            assert unit.transport.value == expected
        if not layer:
            assert len(units) == 1 and units[0].kind is UnitKind.MODULE
            assert {id(attrgetter(path)(pipeline)) for path in units[0].roots} == roots
            continue
        old_blocks = tuple(
            id(block) for identity in roots for stack in legacy[identity].stacks for block in stack.blocks
        )
        new_blocks = tuple(
            id(attrgetter(path)(pipeline))
            for unit in units
            if unit.kind in (UnitKind.BLOCK, UnitKind.RESIDENT_LAYERS)
            for path in unit.roots
        )
        assert new_blocks == old_blocks
        old_resident = tuple(
            id(block) for identity in roots for stack in legacy[identity].stacks for block in stack.resident
        )
        new_resident = tuple(
            id(attrgetter(path)(pipeline))
            for unit in units
            if unit.kind is UnitKind.RESIDENT_LAYERS
            for path in unit.roots
        )
        assert new_resident == old_resident
    return old, new, catalog, policy


@pytest.mark.parametrize("stub", [False, True])
def test_registered_constructed_flags_select_identical_roots_and_units(unified, registered, stub):
    pipeline = construct(registered, stub=stub)
    for cpu, layer, distributed, no_allgather in product((False, True), repeat=4):
        fields = dict(
            enable_cpu_offload=cpu,
            enable_layerwise_offload=layer,
            enable_distributed_layerwise_offload=distributed,
            dlo_use_allgather=not no_allgather,
        )
        old, new, catalog, policy = compare(pipeline, registered, fields)
        for name, entry in catalog.entries.items():
            if entry.decl.role in ("vae", "other"):
                assert not new.components[name].selected
        if not any((cpu, layer, distributed)):
            assert policy is None and not new.units
        if stub and (layer or distributed):
            assert any(
                event.event == "component_skipped" and event.fields["component"] == "stub" for event in new.describe()
            )


@pytest.mark.parametrize("mode,transfer", [("module", None), ("layer", "rank-local"), ("layer", "allgather")])
def test_registered_constructed_old_documents_match_real_units(unified, registered, mode, transfer):
    pipeline = construct(registered)
    document = {"mode": mode, "components": ["dit", "text_encoder"]}
    if transfer:
        document["layer_options"] = {"dit": {"weight_transfer": transfer}}
    compare(pipeline, registered, {"diffusion_offload_config": document})


def test_default_none_and_empty_unit_default_keep_constructed_structure(unified, registered):
    pipeline = construct(registered)
    old, new, catalog, policy = compare(pipeline, registered, {})
    assert policy is None and not new.units
    options = config("unified", registered, diffusion_offload="none")
    assert startup_policy(options, log=False) is None
    translated = startup_policy(config("unified", registered, enable_layerwise_offload=True), log=False)
    document = json.loads(translated.origin.canonical)
    assert all(setting["units"] == [] for setting in document["components"].values())
    options = config("unified", registered, diffusion_offload_policy=document)
    planner = UnifiedOffloader(replace(make_startup_context(), od_config=options))
    replay = planner.plan(build_catalog(pipeline), topology(), startup_policy(options, log=False))
    _, translated_plan, _, _ = compare(pipeline, registered, {"enable_layerwise_offload": True})
    assert tuple(replay.units.values()) == tuple(translated_plan.units.values())


def test_constructed_strict_no_blocks_and_hsdp_other_guards(unified, registered):
    pipeline = construct(registered, stub=True)
    document = {"mode": "layer", "components": ["text_encoder"]}
    with pytest.raises(ValueError, match="streamable or on-demand"):
        resolve_offload_plan(
            pipeline, OffloadConfig.from_od_config(config("legacy", registered, diffusion_offload_config=document))
        )
    options = config("unified", registered, diffusion_offload_config=document)
    planner = UnifiedOffloader(replace(make_startup_context(), od_config=options))
    with pytest.raises(PlanningError, match="no repeated blocks"):
        planner.plan(build_catalog(pipeline), topology(), startup_policy(options, log=False))
    options = config("unified", registered, enable_cpu_offload=True)
    planner = UnifiedOffloader(replace(make_startup_context(), od_config=options))
    catalog = build_catalog(pipeline, component_facts={"denoiser": ComponentFacts(hsdp_managed=True)})
    with pytest.raises(PlanningError, match="managed by HSDP"):
        planner.plan(catalog, topology(), startup_policy(options, log=False))
    assert (
        not UnifiedOffloader(replace(make_startup_context(), od_config=options)).plan(catalog, topology(), None).units
    )
    options = config(
        "unified", registered, diffusion_offload_policy={"components": {"latent_upscaler": {"mode": "module"}}}
    )
    with pytest.raises(PlanningError, match="role 'other'"):
        UnifiedOffloader(replace(make_startup_context(), od_config=options)).plan(
            build_catalog(pipeline), topology(), startup_policy(options, log=False)
        )


def test_lifecycle_map_requires_public_explanation_and_vae_recipe(caplog):
    explanation = (
        "the legacy pipeline moves DiT or resident layers around VAE use; the recipe selects vae with a custom policy"
    )
    previous = observability._context
    try:
        observability.bind_context(3, 0, 2)
        for model, recipe in LEGACY_VAE_LIFECYCLE_MODELS.items():
            caplog.clear()
            options = config("unified", model, enable_layerwise_offload=True)
            result = startup_policy(options, log=True)
            records = [record for record in caplog.records if " legacy_vae_hint " in record.getMessage()]
            assert len(records) == 1 and records[0].levelno == logging.WARNING
            message = records[0].getMessage()
            assert "[stage 3][rank 0/2]" in message
            fields = dict(token.split("=", 1) for token in shlex.split(message) if "=" in token)
            assert fields["model"] == model and fields["recipe"] == recipe
            assert fields["reason"] == explanation
            suggested = config("unified", model, diffusion_offload_policy=json.loads(fields["suggested"]))
            proposed = startup_policy(suggested, log=False)
            old_roles = {selector.key for selector in result.selectors}
            assert {selector.key for selector in proposed.selectors} == old_roles | {"vae"}
            assert (
                next(selector.setting.mode.value for selector in proposed.selectors if selector.key == "vae")
                == "module"
            )
            caplog.clear()
            assert startup_policy(options, log=False) == result
            assert not caplog.records
    finally:
        observability.bind_context(*previous)


def _native_pipeline_options(single_rank_tp, native_checkpoint, monkeypatch):
    from transformers import Qwen3VLConfig, Qwen3VLTextConfig, Qwen3VLVisionConfig

    from vllm_omni.diffusion.data import TransformerConfig
    from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3 as h3
    from vllm_omni.platforms import current_omni_platform

    root = native_checkpoint
    (root / "model_index.json").write_text(json.dumps({"_minimax_h3": {"partition": "fl2va"}}))
    text = Qwen3VLTextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=52,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
    )
    vision = Qwen3VLVisionConfig(
        depth=2,
        hidden_size=32,
        intermediate_size=64,
        num_heads=4,
        num_position_embeddings=16,
        out_hidden_size=32,
    )
    Qwen3VLConfig(text_config=text.to_dict(), vision_config=vision.to_dict()).save_pretrained(root / "text_encoder")
    monkeypatch.setattr(
        type(current_omni_platform),
        "get_diffusion_attn_backend_cls",
        classmethod(lambda cls, *a, **k: "vllm_omni.diffusion.attention.backends.sdpa.SDPABackend"),
    )
    monkeypatch.setattr(h3, "get_local_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(h3, "_dit_rank_world", lambda: (None, 0, 1))
    monkeypatch.setattr(h3, "get_text_encoder_tp_group", lambda size: single_rank_tp)
    monkeypatch.setattr(h3.Qwen2TokenizerFast, "from_pretrained", lambda *a, **k: object())
    monkeypatch.setattr(
        h3.Qwen3VLProcessor,
        "from_pretrained",
        lambda *a, **k: SimpleNamespace(image_processor=SimpleNamespace(merge_size=1)),
    )
    options = config(
        "unified",
        "MiniMaxH3Pipeline",
        model=str(root.parent),
        task_type="fl2va",
        trust_remote_code=True,
        dtype=torch.bfloat16,
        tf_model_config=TransformerConfig.from_dict(
            dict(
                num_layers=4,
                token_refiner_num_layers=2,
                hidden_size=32,
                num_attention_heads=4,
                attention_head_dim=8,
                ffn_hidden_size=64,
                latents_dim=4,
                audio_latents_dim=4,
                patch_size=(1, 2, 2),
                text_dim=32,
                timestep_input_dim=16,
                time_embed_hidden_size=32,
                time_embed_dim=16,
                adaln_out_features=18 * 32,
                final_adaln_out_features=2 * 32,
                rope_inv_freq_len=1,
            )
        ),
    )
    return options


@pytest.fixture
def native_pipeline_options(unified, single_rank_tp, native_checkpoint, monkeypatch):
    return _native_pipeline_options(single_rank_tp, native_checkpoint, monkeypatch)


@pytest.fixture
def native_pipeline(unified, single_rank_tp, native_checkpoint, monkeypatch):
    from vllm.config import VllmConfig, set_current_vllm_config

    from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3 as h3
    from vllm_omni.diffusion.weight_management.loader.context import StructureContext

    options = _native_pipeline_options(single_rank_tp, native_checkpoint, monkeypatch)
    cls = registry.resolve_diffusion_pipeline_cls(options)
    assert cls is not None
    assert cls is h3.MiniMaxH3Pipeline
    with set_current_vllm_config(VllmConfig()), StructureContext() as context:
        pipeline = cls(od_config=options)
        assert type(pipeline.transformer) is h3.MiniMaxH3DiTModel
        assert type(pipeline.text_encoder) is h3.MiniMaxH3Qwen3VLEncoder
        assert pipeline.video_vae is not None and pipeline.audio_vae is not None
        assert all(parameter.is_meta for parameter in pipeline.parameters())
        context.check_violations()
        yield pipeline
        context.check_violations()


def test_native_constructed_translation_preserves_roots_primary_blocks_and_declared_remainders(native_pipeline, caplog):
    pipeline = native_pipeline
    model = type(pipeline).__name__
    controls: list[dict[str, object]] = [
        dict(
            enable_cpu_offload=cpu,
            enable_layerwise_offload=layer,
            enable_distributed_layerwise_offload=distributed,
            dlo_use_allgather=not no_allgather,
        )
        for cpu, layer, distributed, no_allgather in product((False, True), repeat=4)
    ]
    controls += [
        {"diffusion_offload_config": {"mode": "module", "components": ["dit", "text_encoder"]}},
        {"diffusion_offload_config": {"mode": "layer", "components": ["dit", "text_encoder"]}},
    ]
    controls.extend(
        dict(enable_distributed_layerwise_offload=True, dlo_use_allgather=False, dlo_resident_layers=count)
        for count in (1, 2, 4, 5)
    )
    for fields in controls:
        caplog.clear()
        old, new, catalog, policy = compare(pipeline, model, fields, caplog=caplog)
        hints = [record for record in caplog.records if " legacy_vae_hint " in record.getMessage()]
        assert len(hints) == int(policy is not None)
        if policy is None:
            continue
        assert model in LEGACY_VAE_LIFECYCLE_MODELS
        assert LEGACY_VAE_LIFECYCLE_MODELS[model] in hints[0].getMessage()
        assert catalog.entries["transformer"].decl.repeated_blocks == ("blocks",)
        if new.components["transformer"].mode == "layer":
            remainder = [
                tensor.name
                for tensor in catalog.entries["transformer"].tensors
                if tensor.name.startswith("transformer.token_refiner.")
            ]
            assert remainder
            assert all(
                new.placement(name).residency == "device" and new.placement(name).unit_id is None for name in remainder
            )
            assert set(remainder) <= set(new.components["transformer"].resident_tensors)
            if old.dits[0].children:
                assert all(child.stacks for child in old.dits[0].children)
                old_auxiliary = {
                    id(block) for child in old.dits[0].children for stack in child.stacks for block in stack.blocks
                }
                current = {id(attrgetter(path)(pipeline)) for unit in new.units.values() for path in unit.roots}
                assert old_auxiliary and old_auxiliary.isdisjoint(current)
    hint_fields = dict(token.split("=", 1) for token in shlex.split(hints[0].getMessage()) if "=" in token)
    options = config("unified", model, diffusion_offload_policy=json.loads(hint_fields["suggested"]))
    proposed = UnifiedOffloader(replace(make_startup_context(), od_config=options)).plan(
        build_catalog(pipeline), topology(), startup_policy(options, log=False)
    )
    vaes = [name for name, entry in catalog.entries.items() if entry.decl.role == "vae"]
    assert vaes and all(proposed.components[name].selected and proposed.components[name].units for name in vaes)


def test_constructed_non_target_resident_counts_are_ignored_with_startup_diagnostic(unified, registered, caplog):
    pipeline = construct(registered)
    for distributed in (False, True):
        caplog.clear()
        fields = dict(
            enable_layerwise_offload=True,
            enable_distributed_layerwise_offload=distributed,
            dlo_use_allgather=False,
            dlo_resident_layers=2,
        )
        old, new, catalog, policy = compare(pipeline, registered, fields, caplog=caplog)
        assert all(not stack.resident for component in old.dits for stack in component.stacks)
        assert all(unit.kind is not UnitKind.RESIDENT_LAYERS for unit in new.units.values())
        assert not policy.pending_resident_layers
        assert all(not selector.setting.resident_layers for selector in policy.selectors)
        ignored = [record for record in caplog.records if " legacy_resident_ignored " in record.getMessage()]
        assert len(ignored) == 1 and ignored[0].levelno == logging.WARNING
        assert f"model={registered}" in ignored[0].getMessage() and "resident_layers=2" in ignored[0].getMessage()
        assert not any(" legacy_vae_hint " in record.getMessage() for record in caplog.records)
        if distributed:
            assert (
                "resident_layers=2 was requested, but this model declares no matching resident_dit_paths; all blocks will be streamed."
                in caplog.text
            )


def test_native_single_streaming_block_keeps_explicit_unified_count_and_lifecycle_hint(native_pipeline, caplog):
    pipeline = native_pipeline
    model = type(pipeline).__name__
    count = len(pipeline.transformer.blocks) - 1
    fields = dict(enable_distributed_layerwise_offload=True, dlo_use_allgather=False, dlo_resident_layers=count)
    legacy = resolve_offload_plan(pipeline, OffloadConfig.from_od_config(config("legacy", model, **fields)))
    options = config("unified", model, **fields)
    caplog.clear()
    policy = startup_policy(options, log=True)
    catalog = build_catalog(pipeline)
    planned = UnifiedOffloader(replace(make_startup_context(), od_config=options)).plan(catalog, topology(), policy)
    old_stack = legacy.dits[0].stacks[0]
    primary = tuple(id(block) for block in old_stack.blocks)
    resident = tuple(
        id(attrgetter(path)(pipeline))
        for unit in planned.units.values()
        if unit.component == "transformer" and unit.kind is UnitKind.RESIDENT_LAYERS
        for path in unit.roots
    )
    streaming = tuple(
        id(attrgetter(path)(pipeline))
        for unit in planned.units.values()
        if unit.component == "transformer" and unit.kind is UnitKind.BLOCK
        for path in unit.roots
    )
    assert tuple(id(block) for block in old_stack.resident) == primary and not old_stack.streaming
    assert resident == primary[:count] and streaming == primary[count:]
    assert len(streaming) == 1 and resident + streaming == primary
    old_roots = {id(component.module) for component in (*legacy.dits, *legacy.encoders) if component.selected}
    new_roots = {
        id(attrgetter(path)(pipeline))
        for name, placement in planned.components.items()
        if placement.units
        for path in catalog.entries[name].roots
    }
    assert old_roots == new_roots
    hints = [record.getMessage() for record in caplog.records if " legacy_vae_hint " in record.getMessage()]
    assert len(hints) == 1 and LEGACY_VAE_LIFECYCLE_MODELS[model] in hints[0]
    assert "the legacy pipeline moves DiT or resident layers around VAE use" in hints[0]
