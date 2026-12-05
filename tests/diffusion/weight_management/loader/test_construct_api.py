# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Model-facing construction dispatch keeps legacy calls and declaration ownership."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from tests.diffusion.weight_management.fakes import make_startup_context
from vllm_omni.diffusion.model_loader.construct import BufferSource, WeightSource, build_component, declare_weights
from vllm_omni.diffusion.weight_management.components import ComponentDecl, TransientNeed, declare_components
from vllm_omni.diffusion.weight_management.errors import ConstructionError, LifecycleError, StackUnavailableError
from vllm_omni.diffusion.weight_management.interfaces import WeightStack
from vllm_omni.diffusion.weight_management.loader import create_loader
from vllm_omni.diffusion.weight_management.loader.catalog import ComponentFacts
from vllm_omni.diffusion.weight_management.loader.context import StructureContext
from vllm_omni.diffusion.weight_management.loader.loader import StructureFacts
from vllm_omni.diffusion.weight_management.startup import clear_process_weight_stack, set_process_weight_stack

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


class TinyPipeline(nn.Module):
    def __init__(self, od_config):
        super().__init__()
        self.transformer = nn.Linear(2, 2)
        self.box = SimpleNamespace(data=nn.Module())
        self.box.data.register_buffer("scale", torch.empty(2, device="meta"), persistent=False)
        declare_components(
            self, [ComponentDecl("dit", "dit", "transformer"), ComponentDecl("data", "other", "box.data")]
        )
        declare_weights(self.transformer, sources=WeightSource("checkpoint"))
        declare_weights(self.box.data, sources=BufferSource("scale", "checkpoint", "buffer.pt", format="torch"))


class DerivedPipeline(TinyPipeline):
    def __init__(self, od_config):
        super().__init__(od_config)
        self.cache = {"mean": self.transformer.weight.mean()}


class NestedPipeline(nn.Module):
    def __init__(self, od_config):
        super().__init__()
        self.transformer = nn.Module()
        self.transformer.weight = nn.Parameter(torch.ones(2))
        self.transformer.inner = nn.Linear(2, 2)
        declare_weights(self.transformer, sources=WeightSource("outer"))
        declare_weights(self.transformer.inner, sources=(WeightSource("first"), WeightSource("last")))


class DeferredPipeline(nn.Module):
    def __init__(self, od_config):
        super().__init__()


class TensorlessRankPipeline(DeferredPipeline):
    def __init__(self, od_config):
        super().__init__(od_config)
        declare_components(self, [])


@pytest.fixture
def unified():
    owner = object()
    set_process_weight_stack(WeightStack.UNIFIED, owner=owner)
    try:
        yield
    finally:
        clear_process_weight_stack(owner=owner)


def test_postchecks_reject_derived_meta_and_restore_globals(unified):
    original = torch.load
    ctx = replace(
        make_startup_context(), load_format="custom_pipeline", custom_pipeline_name=f"{__name__}.DerivedPipeline"
    )
    loader = create_loader(ctx)
    with pytest.raises(ConstructionError, match="cache.*mean"):
        loader.build_structure()
    assert torch.load is original
    assert StructureContext().phase == "CLOSED"
    loader.close()


def test_tensorless_rank_loader_accepts_inferred_and_explicit_empty_catalogs(unified):
    ctx = replace(
        make_startup_context(), load_format="custom_pipeline", custom_pipeline_name=f"{__name__}.DeferredPipeline"
    )
    for pipeline in (DeferredPipeline, TensorlessRankPipeline):
        loader = create_loader(replace(ctx, custom_pipeline_name=f"{__name__}.{pipeline.__name__}"))
        try:
            _, catalog = loader.build_structure()
            assert not catalog.entries
            catalog.require_complete()
        finally:
            loader.close()


def test_final_dtype_facts_preserve_objects_and_catalog_layout(monkeypatch, unified):
    ctx = replace(
        make_startup_context(), load_format="custom_pipeline", custom_pipeline_name=f"{__name__}.TinyPipeline"
    )
    loader = create_loader(ctx)
    seen = []

    def facts(model):
        seen.append(model.transformer.weight)
        model.transformer.alias = model.transformer.weight
        return StructureFacts(final_dtypes={"transformer.weight": torch.float64})

    monkeypatch.setattr(loader, "_structure_facts", facts)
    try:
        model, catalog = loader.build_structure()
        assert model.transformer.weight is seen[0] is model.transformer.alias
        tensor = next(tensor for tensor in catalog.entries["dit"].tensors if tensor.name == "transformer.weight")
        assert tensor.dtype == torch.float64 and tensor.aliases == ("transformer.alias",)
        assert model.transformer.weight.is_meta
    finally:
        loader.close()


def test_catalog_accepts_producer_facts_and_only_exact_overlay_exemptions(monkeypatch, unified):
    ctx = replace(
        make_startup_context(), load_format="custom_pipeline", custom_pipeline_name=f"{__name__}.DerivedPipeline"
    )
    loader = create_loader(ctx)

    def facts(model):
        return StructureFacts(
            overlay_tensors=(model.cache["mean"],),
            components={"dit": ComponentFacts(("test.Rule:1",), True, False, ("transformer.weight",))},
            write_transient=TransientNeed(16, 32),
        )

    monkeypatch.setattr(loader, "_structure_facts", facts)
    try:
        _, catalog = loader.build_structure()
        entry = catalog.entries["dit"]
        assert entry.rule_tables == ("test.Rule:1",) and entry.hsdp_managed
        assert not entry.shapes_final and entry.finalize_replaced == ("transformer.weight",)
        assert catalog.write_transient == TransientNeed(16, 32)
    finally:
        loader.close()
    loader = create_loader(ctx)
    monkeypatch.setattr(
        loader, "_structure_facts", lambda model: StructureFacts(overlay_tensors=(torch.empty((), device="meta"),))
    )
    with pytest.raises(ConstructionError, match="cache.*mean"):
        loader.build_structure()


def test_nested_source_registration_carves_inner_module(unified):
    ctx = replace(
        make_startup_context(), load_format="custom_pipeline", custom_pipeline_name=f"{__name__}.NestedPipeline"
    )
    loader = create_loader(ctx)
    try:
        _, catalog = loader.build_structure()
        sources = {tensor.name: tensor.source for tensor in catalog.entries["transformer"].tensors}
        assert sources["transformer.weight"] == "declared:transformer"
        assert sources["transformer.inner.weight"] == "declared:transformer.inner"
    finally:
        loader.close()


def test_default_loader_reuses_registry_constructor(monkeypatch, tmp_path, unified):
    from vllm_omni.diffusion import registry
    from vllm_omni.diffusion.data import OmniDiffusionConfig

    config = OmniDiffusionConfig(
        model=str(tmp_path), model_class_name="TinyPipeline", weight_backend="unified", enforce_eager=True
    )
    monkeypatch.setattr(registry.DiffusionModelRegistry, "_try_load_model_cls", lambda name: TinyPipeline)
    loader = create_loader(replace(make_startup_context(), od_config=config))
    try:
        model, catalog = loader.build_structure()
        assert isinstance(model, TinyPipeline)
        catalog.require_complete()
    finally:
        loader.close()


@pytest.mark.parametrize(
    "fields",
    [
        {"location": ""},
        {"location": "x", "format": "pickle"},
        {"location": "x", "weights_only": 1},
        {"location": "x", "files": ["x"]},
    ],
)
def test_source_boundary_rejects_malformed_fields(fields):
    with pytest.raises(ConstructionError):
        WeightSource(**fields)


def test_custom_loader_builds_real_structure_and_keeps_traps_until_close():
    owner = object()
    set_process_weight_stack(WeightStack.UNIFIED, owner=owner)
    context = replace(
        make_startup_context(), load_format="custom_pipeline", custom_pipeline_name=f"{__name__}.TinyPipeline"
    )
    loader = create_loader(context)
    try:
        model, catalog = loader.build_structure()
        catalog.require_complete()
        assert catalog.declaration_order == ("dit", "data")
        assert model.transformer.weight.is_meta
        assert catalog.entries["data"].tensors[0].kind == "data"
        with pytest.raises(ConstructionError, match="checkpoint read"):
            torch.load("must-not-be-opened.pt")
        with pytest.raises(StackUnavailableError, match="preflight"):
            loader.preflight(catalog, None)
        assert context.memory_pools.events == []
    finally:
        loader.close()
        clear_process_weight_stack(owner=owner)
    assert not hasattr(model, "_weight_stack_context")


def test_factory_dispatch_and_declarations_have_constructor_lifetime():
    calls = []
    assert build_component(legacy=lambda: calls.append("legacy"), unified=lambda: calls.append("unified")) is None
    owner = object()
    set_process_weight_stack(WeightStack.UNIFIED, owner=owner)
    try:
        with pytest.raises(LifecycleError):
            build_component(legacy=lambda: None, unified=lambda: None)
        with StructureContext() as context:
            model = build_component(legacy=lambda: None, unified=lambda: nn.Linear(1, 1))
            declare_weights(model, sources=WeightSource("checkpoint"))
            assert context.declarations[id(model)].sources == (WeightSource("checkpoint"),)
            with pytest.raises(ConstructionError, match="duplicate"):
                declare_weights(model, sources=WeightSource("other"))
            context.seal()
            with pytest.raises(LifecycleError):
                declare_weights(model, sources=BufferSource("scale", "checkpoint", "scale.pt", format="torch"))
        assert calls == ["legacy"]
    finally:
        clear_process_weight_stack(owner=owner)
