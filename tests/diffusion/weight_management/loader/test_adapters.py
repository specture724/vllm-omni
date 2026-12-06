# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Generated adapters exercise header preparation and lazy checkpoint fusion."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from tests.diffusion.weight_management.loader.test_reader import context_for
from vllm_omni.diffusion.model_loader.construct import WeightDeclaration, WeightSource
from vllm_omni.diffusion.weight_management.components import AdapterLocation, ComponentDecl, declare_components
from vllm_omni.diffusion.weight_management.errors import PreflightError
from vllm_omni.diffusion.weight_management.loader.adapters import prepare_adapters
from vllm_omni.diffusion.weight_management.loader.catalog import build_catalog
from vllm_omni.diffusion.weight_management.loader.context import StructureContext
from vllm_omni.diffusion.weight_management.loader.manifest import expected_manifest
from vllm_omni.diffusion.weight_management.loader.reader import NativeReader

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def setup_reader(tmp_path, *, adapter=True, dtype=torch.float32):
    model = nn.Module()
    model.transformer = nn.Linear(4, 6, bias=False, device="meta", dtype=dtype)
    declare_components(model, (ComponentDecl("dit", "dit", "transformer"),))
    catalog = build_catalog(model, sources={"transformer.weight": "declared:transformer"})
    base = torch.arange(24, dtype=torch.float32).reshape(6, 4).to(dtype) / 10
    save_file({"weight": base}, tmp_path / "base.safetensors")
    a = torch.arange(8, dtype=torch.float32).reshape(2, 4) / 7
    b = torch.arange(12, dtype=torch.float32).reshape(6, 2) / 11
    save_file({"transformer.lora_A.weight": a, "transformer.lora_B.weight": b}, tmp_path / "adapter.safetensors")
    ctx = context_for(tmp_path)
    ctx = replace(
        ctx,
        od_config=SimpleNamespace(
            **vars(ctx.od_config),
            lora_path=str(tmp_path / "adapter.safetensors") if adapter else None,
            lora_backend="distill",
            lora_scale=1.0,
        ),
    )
    declaration = WeightDeclaration(
        model.transformer, (WeightSource(str(tmp_path / "base.safetensors")),), None, None, dtype
    )
    return model, catalog, ctx, declaration, base, a, b


def test_generic_header_only_prepare_and_lazy_tp_fusion(tmp_path, monkeypatch):
    model, catalog, ctx, declaration, base, a, b = setup_reader(tmp_path)
    with StructureContext() as context:
        prepared = prepare_adapters(ctx, model, catalog)
        assert prepared.peak_bytes >= (a.numel() + b.numel() + 3 * base.numel()) * 4
        reader = NativeReader(ctx, context.trap, adapters=prepared)
        reader.prepare(
            model,
            catalog,
            {id(model.transformer): declaration},
            {"transformer": model.transformer},
            expected_manifest(catalog),
        )
        from torch.multiprocessing.reductions import StorageWeakRef

        delta_refs: list[StorageWeakRef] = []
        converter = prepared.operations["transformer.weight"][0].format
        reconstruct = converter.delta

        def traced(entry, owner, device):
            delta = reconstruct(entry, owner, device)
            delta_refs.append(StorageWeakRef(delta.untyped_storage()))
            return delta

        monkeypatch.setattr(converter, "delta", traced)
        value = next(reader.iter_tensors("transformer"))[1]
        target = torch.empty(3, 2)
        target.copy_(value.narrow(0, 2, 3).narrow(1, 1, 2))
        assert torch.equal(target, (base + b @ a)[2:5, 1:3])
        assert delta_refs and all(reference.expired() for reference in delta_refs)
        context.check_violations()


def test_unknown_format_and_unpaired_factors_fail_before_payload(tmp_path):
    model, catalog, ctx, declaration, *_ = setup_reader(tmp_path)
    save_file({"stranger": torch.ones(1)}, tmp_path / "adapter.safetensors")
    with pytest.raises(PreflightError, match="claim"):
        prepare_adapters(ctx, model, catalog)
    save_file({"transformer.lora_A.weight": torch.ones(2, 4)}, tmp_path / "adapter.safetensors")
    with pytest.raises(PreflightError, match="pair"):
        prepare_adapters(ctx, model, catalog)


def test_nonunit_fusion_scale_fails(tmp_path):
    model, catalog, ctx, *_ = setup_reader(tmp_path)
    ctx.od_config.lora_scale = 0.5
    with pytest.raises(PreflightError, match="scale"):
        prepare_adapters(ctx, model, catalog)


def native_model(header, tmp_path, dtype):
    model = nn.Module()
    model.transformer = nn.Module()
    head_dim = 4 if hasattr(header, "config") else 2
    model.transformer.arch = SimpleNamespace(attention_head_dim=head_dim, num_layers=1, token_refiner_num_layers=0)
    base: dict[str, torch.Tensor] = {}
    for entry in header.entries:
        parent = model.transformer
        bits = entry.checkpoint_name.split(".")
        for bit in bits[:-1]:
            if not hasattr(parent, bit):
                parent.add_module(bit, nn.Module())
            parent = getattr(parent, bit)
        if not hasattr(parent, bits[-1]):
            parent.register_parameter(bits[-1], nn.Parameter(torch.empty(entry.shape, dtype=dtype, device="meta")))
        if not entry.assignment:
            base.setdefault(entry.checkpoint_name, torch.ones(entry.shape, dtype=dtype))
    model.text_encoder = nn.Linear(2, 2, bias=False, device="meta")
    save_file(base, tmp_path / "base.safetensors")
    save_file({"weight": torch.ones(2, 2)}, tmp_path / "encoder.safetensors")
    model.weights_sources = [
        SimpleNamespace(
            model_or_path=str(tmp_path / file),
            prefix=prefix,
            allow_patterns_overrides=None,
            subfolder=None,
            revision=None,
            weight_name_patterns=(),
        )
        for file, prefix in (("base.safetensors", "transformer."), ("encoder.safetensors", "text_encoder."))
    ]
    declare_components(
        model, (ComponentDecl("dit", "dit", "transformer"), ComponentDecl("encoder", "text_encoder", "text_encoder"))
    )
    return model, base


@pytest.mark.parametrize("format", ["fasth3", "vdn"])
@pytest.mark.parametrize(
    "checkpoint,stage",
    [
        (torch.float32, torch.float32),
        (torch.bfloat16, torch.bfloat16),
        (torch.float32, torch.bfloat16),
        (torch.float16, torch.float16),
    ],
)
def test_native_fusion_matches_existing_legacy_arithmetic(tmp_path, monkeypatch, format, checkpoint, stage):
    from tests.diffusion.models.minimax_h3.test_minimax_h3_fasth3 import _write_adapter
    from tests.diffusion.models.minimax_h3.test_vdnh3 import _write_artifact
    from vllm_omni.diffusion.models.minimax_h3.fasth3 import FastH3WeightFusion
    from vllm_omni.diffusion.models.minimax_h3.vdnh3 import VDNCheckpoint
    from vllm_omni.diffusion.weight_management.loader.loader import _modules
    from vllm_omni.platforms import current_omni_platform

    monkeypatch.setattr(type(current_omni_platform), "get_torch_device", classmethod(lambda cls: torch.device("cpu")))
    path = tmp_path / "adapter"
    if format == "fasth3":
        _write_adapter(
            path / "adapter_model.safetensors",
            tensors={
                "transformer_blocks.0.attn.norm_q.diff": torch.ones(6) / 30,
                "transformer_blocks.0.attn.to_out.0.diff_b": torch.ones(4) / 17,
            },
        )
        header = FastH3WeightFusion.header_from_path(path, head_dim=2, num_blocks=1, num_refiner_blocks=0)
        legacy = FastH3WeightFusion.from_path(path, head_dim=2, num_blocks=1, num_refiner_blocks=0)
    else:
        _write_artifact(path)
        header = VDNCheckpoint.header_from_path(path, head_dim=4)
        legacy = VDNCheckpoint.from_path(path, head_dim=4)
    model, base = native_model(header, tmp_path, checkpoint)
    expected = {"transformer." + name: value.to(stage) for name, value in legacy.apply(base.items())}
    ctx = context_for(tmp_path)
    ctx = replace(
        ctx,
        od_config=SimpleNamespace(
            **{**vars(ctx.od_config), "dtype": stage}, lora_path=str(path), lora_backend="peft", lora_scale=1.0
        ),
    )
    with StructureContext() as context:
        catalog = build_catalog(model)
        prepared = prepare_adapters(ctx, model, catalog)
        assert [manifest.format for manifest in prepared.manifests] == [format]
        reader = NativeReader(ctx, context.trap, adapters=prepared)
        reader.prepare(model, catalog, {}, _modules(model), expected_manifest(catalog))
        names = []
        for name, value in reader.iter_tensors(pipeline=True):
            names.append(name)
            if name not in expected:
                continue
            target = torch.empty(value.shape, dtype=stage)
            target.copy_(value.to(dtype=stage))
            assert torch.equal(target, expected[name]), name
            if target.ndim == 2:
                selected = (
                    value.reshape(-1, 2, value.shape[-1])
                    .transpose(0, 1)
                    .reshape(value.shape)
                    .narrow(1, 1, value.shape[1] - 1)
                )
                out = torch.empty(selected.shape, dtype=stage)
                out.copy_(selected.to(dtype=stage))
                wanted = expected[name].reshape(-1, 2, value.shape[-1]).transpose(0, 1).reshape(value.shape)[:, 1:]
                assert torch.equal(out, wanted), name
        assert (
            sum(
                name.startswith("transformer.") and (index == 0 or not names[index - 1].startswith("transformer."))
                for index, name in enumerate(names)
            )
            == 1
        )
        context.check_violations()


def test_waiter_and_meta_tp_views_read_no_adapter_payload(tmp_path, monkeypatch):
    model, catalog, ctx, declaration, *_ = setup_reader(tmp_path)
    with StructureContext() as context:
        prepared = prepare_adapters(ctx, model, catalog)
        reader = NativeReader(ctx, context.trap, adapters=prepared)
        reader.prepare(
            model,
            catalog,
            {id(model.transformer): declaration},
            {"transformer": model.transformer},
            expected_manifest(catalog),
        )
        monkeypatch.setattr(reader, "_read", lambda *args: pytest.fail("meta consumer read payload"))
        value = next(reader.iter_tensors("transformer"))[1]
        torch.empty(3, 2, device="meta").copy_(value[1:4, 2:])
        torch.empty(0, 4).copy_(value[:0])
        context.check_violations()


def test_preflight_collects_missing_and_mismatched_targets(tmp_path):
    model, catalog, ctx, declaration, *_ = setup_reader(tmp_path)
    save_file(
        {
            "transformer.lora_A.weight": torch.ones(2, 5),
            "transformer.lora_B.weight": torch.ones(6, 2),
            "transformer.absent.lora_A.weight": torch.ones(2, 4),
            "transformer.absent.lora_B.weight": torch.ones(6, 2),
        },
        tmp_path / "adapter.safetensors",
    )
    with StructureContext() as context:
        reader = NativeReader(ctx, context.trap, adapters=prepare_adapters(ctx, model, catalog))
        with pytest.raises(PreflightError) as error:
            reader.prepare(
                model,
                catalog,
                {id(model.transformer): declaration},
                {"transformer": model.transformer},
                expected_manifest(catalog),
            )
        assert "adapter shape" in str(error.value) and "required adapter checkpoint key" in str(error.value)


def test_vdn_rounds_each_sorted_adapter_before_stage_conversion(tmp_path, monkeypatch):
    from tests.diffusion.models.minimax_h3.test_vdnh3 import _write_artifact
    from vllm_omni.diffusion.models.minimax_h3.vdnh3 import VDNCheckpoint
    from vllm_omni.diffusion.weight_management.loader.loader import _modules
    from vllm_omni.platforms import current_omni_platform

    monkeypatch.setattr(type(current_omni_platform), "get_torch_device", classmethod(lambda cls: torch.device("cpu")))
    path = tmp_path / "adapter"
    _write_artifact(path)
    for name in ("default", "turbo"):
        save_file(
            {
                f"transformer_blocks.0.attn.orig.to_k.lora_A.{name}.weight": torch.ones(1, 6),
                f"transformer_blocks.0.attn.orig.to_k.lora_B.{name}.weight": torch.full((8, 1), 0.0015),
            },
            path / "adapters" / name / "adapter_model.safetensors",
        )
    header = VDNCheckpoint.header_from_path(path, head_dim=4)
    for dtype in (torch.float32, torch.bfloat16):
        model, base = native_model(header, tmp_path, dtype)
        legacy = VDNCheckpoint.from_path(path, head_dim=4)
        expected = dict(legacy.apply(base.items()))["blocks.0.attn.qkv_proj.weight"]
        ctx = context_for(tmp_path)
        ctx.od_config.dtype = torch.bfloat16
        ctx.od_config.lora_path, ctx.od_config.lora_scale, ctx.od_config.lora_backend = str(path), 1.0, "peft"
        with StructureContext() as context:
            catalog = build_catalog(model)
            reader = NativeReader(ctx, context.trap, adapters=prepare_adapters(ctx, model, catalog))
            reader.prepare(model, catalog, {}, _modules(model), expected_manifest(catalog))
            value = next(
                tensor for name, tensor in reader.iter_tensors(pipeline=True) if name.endswith("qkv_proj.weight")
            )
            result = torch.empty(value.shape, dtype=torch.bfloat16)
            result.copy_(value.to(dtype=torch.bfloat16))
            assert torch.equal(result.view(torch.uint8), expected.to(torch.bfloat16).view(torch.uint8))
            assert result[4, 0].item() == (1.0078125 if dtype == torch.float32 else 1.0)


def test_rules_rename_and_copying_views_fuse_original_source_names(tmp_path):
    from vllm_omni.diffusion.weight_management.loader.rules import Conversion, RuleTable

    model, catalog, ctx, declaration, base, a, b = setup_reader(tmp_path)
    save_file({"raw.weight": base}, tmp_path / "base.safetensors")
    save_file(
        {"transformer.raw.lora_A.weight": a, "transformer.raw.lora_B.weight": b}, tmp_path / "adapter.safetensors"
    )
    table = RuleTable("tests.AdapterPart", 1, {}, conversions=(Conversion("rename", "weight", r"^raw\.weight$"),))
    declaration = replace(declaration, rules=table)
    with StructureContext() as context:
        reader = NativeReader(ctx, context.trap, adapters=prepare_adapters(ctx, model, catalog))
        reader.prepare(
            model,
            catalog,
            {id(model.transformer): declaration},
            {"transformer": model.transformer},
            expected_manifest(catalog),
        )
        name, value = next(reader.iter_tensors("transformer"))
        assert name == "weight"
        result = torch.empty(7)
        result.copy_(value.t().reshape(-1)[3:10])
        assert torch.equal(result, (base + b @ a).t().reshape(-1)[3:10])


def test_fused_fixed_adapters_follow_user_order_and_change_identity(tmp_path):
    from vllm_omni.diffusion.weight_management.components import FixedAdapter
    from vllm_omni.diffusion.weight_management.loader.loader import _modules

    model = nn.Module()
    model.transformer = nn.Module()
    model.transformer.proj = nn.Linear(2, 2, bias=False, device="meta")
    save_file({"proj.weight": torch.ones(2, 2)}, tmp_path / "base.safetensors")
    first, second = tmp_path / "first.safetensors", tmp_path / "second.safetensors"
    for path, scale in ((first, 0.002), (second, 0.004)):
        save_file(
            {
                "transformer.proj.lora_A.weight": torch.ones(1, 2),
                "transformer.proj.lora_B.weight": torch.full((2, 1), scale),
            },
            path,
        )
    fixed = FixedAdapter("fixed", AdapterLocation(str(second), None, None, "diffusers"), ("proj",), "fuse")
    declare_components(model, (ComponentDecl("dit", "dit", "transformer", fixed_adapters=(fixed,)),))
    ctx = context_for(tmp_path)
    ctx.od_config.lora_path, ctx.od_config.lora_backend, ctx.od_config.lora_scale = str(first), "distill", 1.0
    declaration = WeightDeclaration(
        model.transformer, (WeightSource(str(tmp_path / "base.safetensors")),), None, None, torch.float32
    )
    catalog = build_catalog(model, sources={"transformer.proj.weight": "declared:transformer"})
    with StructureContext() as context:
        prepared = prepare_adapters(ctx, model, catalog)
        assert [item.location.location for item in prepared.manifests] == [str(first), str(second)]
        reader = NativeReader(ctx, context.trap, adapters=prepared)
        identities = reader.prepare(
            model, catalog, {id(model.transformer): declaration}, _modules(model), expected_manifest(catalog)
        )
        result = torch.empty(2, 2)
        result.copy_(next(reader.iter_tensors("transformer"))[1])
        assert torch.equal(result, (torch.ones(2, 2) + 0.002) + 0.004)
        plain = NativeReader(ctx, context.trap)
        assert identities != plain.prepare(
            model, catalog, {id(model.transformer): declaration}, _modules(model), expected_manifest(catalog)
        )


def test_alpha_kohya_and_stale_factor_stamp(tmp_path):
    model, catalog, ctx, declaration, base, a, b = setup_reader(tmp_path)
    # A root-level linear has no flattened child name, so use its explicit dotted target.
    save_file(
        {"transformer.lora_down.weight": a, "transformer.lora_up.weight": b, "transformer.alpha": torch.tensor(4.0)},
        tmp_path / "adapter.safetensors",
    )
    with StructureContext() as context:
        prepared = prepare_adapters(ctx, model, catalog)
        assert prepared.manifests[0].format == "kohya"
        reader = NativeReader(ctx, context.trap, adapters=prepared)
        reader.prepare(
            model,
            catalog,
            {id(model.transformer): declaration},
            {"transformer": model.transformer},
            expected_manifest(catalog),
        )
        value = next(reader.iter_tensors("transformer"))[1]
        result = torch.empty_like(base)
        result.copy_(value)
        assert torch.equal(result, base + (b * 2) @ a)
        save_file(
            {"transformer.lora_down.weight": a + 1, "transformer.lora_up.weight": b}, tmp_path / "adapter.safetensors"
        )
        with pytest.raises(PreflightError, match="changed after preflight"):
            result.copy_(value)


def test_fused_loader_quantizes_final_storage_and_releases_factor_payloads(tmp_path, monkeypatch):
    from torch.multiprocessing.reductions import StorageWeakRef

    from tests.diffusion.weight_management.loader.test_quant import QuantPipeline, TinyMethod, tiny_specs
    from tests.diffusion.weight_management.loader.test_writer import Storage, Transaction
    from vllm_omni.diffusion.weight_management.interfaces import WeightStack
    from vllm_omni.diffusion.weight_management.loader.loader import UnifiedLoader
    from vllm_omni.diffusion.weight_management.loader.quant import register_quantization_method
    from vllm_omni.diffusion.weight_management.startup import clear_process_weight_stack, set_process_weight_stack

    register_quantization_method(TinyMethod, tiny_specs)
    base = torch.arange(1.0, 7.0).reshape(2, 3)
    a, b = torch.ones(1, 3), torch.ones(2, 1) * 2
    save_file({"weight": base}, tmp_path / "model.safetensors")
    save_file({"part.lora_A.weight": a, "part.lora_B.weight": b}, tmp_path / "adapter.safetensors")
    ctx = context_for(tmp_path)
    ctx.od_config.lora_path, ctx.od_config.lora_scale, ctx.od_config.lora_backend = (
        str(tmp_path / "adapter.safetensors"),
        1.0,
        "distill",
    )
    owner = object()
    set_process_weight_stack(WeightStack.UNIFIED, owner=owner)
    loader = UnifiedLoader(ctx)
    monkeypatch.setattr(loader, "_construct", lambda: QuantPipeline(tmp_path))
    try:
        model, catalog = loader.build_structure()
        assert catalog.write_transient.adapter_delta_bytes > base.numel() * base.element_size()
        preflight = loader.preflight(catalog, None)
        refs = []
        original = preflight.reader_state.read_adapter

        def observed(reference, device):
            value = original(reference, device)
            refs.append(StorageWeakRef(value.untyped_storage()))
            return value

        monkeypatch.setattr(preflight.reader_state, "read_adapter", observed)
        storage = Storage(preflight.expected_manifest, {entry.name for entry in preflight.expected_manifest.entries})
        loader.write(model, storage, Transaction(storage))
        loader.finalize(model, storage)
        assert torch.equal(model.part.weight, ((base + b @ a) / 2).to(torch.int8).t())
        assert model.part.weight_scale.item() == 2.0
        assert len(refs) == 2 and all(ref.expired() for ref in refs)
    finally:
        loader.close()
        clear_process_weight_stack(owner=owner)


@pytest.mark.parametrize("stack", ["legacy", "unified"])
def test_c16_distill_fuses_only_on_legacy_worker(stack):
    from vllm_omni.diffusion.lora.manager import LoRABackend
    from vllm_omni.diffusion.worker.diffusion_worker import DiffusionWorker

    calls = []
    pipeline = SimpleNamespace(load_lora_weights=lambda path: calls.append(path))
    worker = object.__new__(DiffusionWorker)
    worker.model_runner = SimpleNamespace(pipeline=pipeline)
    worker.lora_manager = None
    worker.od_config = SimpleNamespace(
        lora_path="adapter", lora_scale=1.0, lora_backend=LoRABackend.DISTILL, weight_backend=stack
    )
    worker.init_lora_manager()
    assert calls == (["adapter"] if stack == "legacy" else [])


def test_generic_fused_dtype_metadata_retains_explicit_following_cast(tmp_path):
    model, catalog, ctx, declaration, base, a, b = setup_reader(tmp_path)
    ctx.od_config.dtype = torch.bfloat16
    declaration = replace(declaration, stage_dtype=torch.bfloat16)
    with StructureContext() as context:
        reader = NativeReader(ctx, context.trap, adapters=prepare_adapters(ctx, model, catalog))
        reader.prepare(
            model,
            catalog,
            {id(model.transformer): declaration},
            {"transformer": model.transformer},
            expected_manifest(catalog),
        )
        value = next(reader.iter_tensors("transformer"))[1]
        assert value.dtype == torch.bfloat16
        out = torch.empty_like(base)
        out.copy_(value.to(dtype=torch.float32))
        assert torch.equal(out, (base.to(torch.bfloat16) + (b @ a).to(torch.bfloat16)).float())


def test_two_transformer_paths_map_positionally_and_warn_once_for_unloaded_keys(tmp_path, caplog):
    model = nn.Module()
    model.transformer_2 = nn.Module()
    model.transformer_2.proj = nn.Linear(2, 2, bias=False, device="meta")
    model.has_transformer_2, model.transformer_name, model.transformer_2_name = True, "transformer", "transformer_2"
    declare_components(model, (ComponentDecl("dit2", "dit", "transformer_2"),))
    catalog = build_catalog(model)
    paths = [tmp_path / f"{index}.safetensors" for index in range(2)]
    for path in paths:
        save_file(
            {"transformer.proj.lora_A.weight": torch.ones(1, 2), "transformer.proj.lora_B.weight": torch.ones(2, 1)},
            path,
        )
    ctx = context_for(tmp_path)
    ctx.od_config.lora_path, ctx.od_config.lora_scale, ctx.od_config.lora_backend = (
        list(map(str, paths)),
        1.0,
        "distill",
    )
    prepared = prepare_adapters(ctx, model, catalog)
    assert tuple(prepared.operations) == ("transformer_2.proj.weight",)
    assert [item.location.location for item in prepared.manifests] == list(map(str, paths))
    assert sum("unloaded components" in record.message for record in caplog.records) == 1


def test_kohya_intrinsic_alpha_matches_existing_converter_bf16(tmp_path):
    from diffusers.loaders.lora_conversion_utils import _convert_non_diffusers_qwen_lora_to_diffusers

    from vllm_omni.diffusion.lora.loader import _prepare_lora_delta

    model, catalog, ctx, declaration, base, a, b = setup_reader(tmp_path, dtype=torch.bfloat16)
    a, b = a.to(torch.bfloat16), b.to(torch.bfloat16)
    state = {
        "transformer.lora_down.weight": a,
        "transformer.lora_up.weight": b,
        "transformer.alpha": torch.tensor(0.37),
    }
    save_file(state, tmp_path / "adapter.safetensors")
    converted = _convert_non_diffusers_qwen_lora_to_diffusers(dict(state))
    delta, _ = _prepare_lora_delta(converted, "transformer.transformer")
    with StructureContext() as context:
        reader = NativeReader(ctx, context.trap, adapters=prepare_adapters(ctx, model, catalog))
        reader.prepare(
            model,
            catalog,
            {id(model.transformer): declaration},
            {"transformer": model.transformer},
            expected_manifest(catalog),
        )
        out = torch.empty_like(base)
        out.copy_(next(reader.iter_tensors("transformer"))[1])
        expected = (base.float() + delta.float()).to(torch.bfloat16)
        assert torch.equal(out.view(torch.uint8), expected.view(torch.uint8))


@pytest.mark.parametrize("serialized", [False, True])
def test_dense_fusion_uses_source_facts_instead_of_target_quantization(tmp_path, serialized):
    import json

    model, catalog, ctx, declaration, *_ = setup_reader(tmp_path)
    (tmp_path / "config.json").write_text(
        json.dumps({"quantization_config": {"quant_method": "fp8", "is_checkpoint_fp8_serialized": serialized}})
    )
    ctx.od_config.quantization_config = SimpleNamespace(quant_method="fp8")
    with StructureContext() as context:
        reader = NativeReader(ctx, context.trap, adapters=prepare_adapters(ctx, model, catalog))
        args = (
            model,
            catalog,
            {id(model.transformer): declaration},
            {"transformer": model.transformer},
            expected_manifest(catalog),
        )
        if serialized:
            with pytest.raises(PreflightError, match="already quantized source"):
                reader.prepare(*args)
        else:
            reader.prepare(*args)


def test_generic_standalone_bias_fusion(tmp_path):
    model, _, ctx, declaration, base, *_ = setup_reader(tmp_path)
    model.transformer = nn.Linear(4, 6, device="meta")
    catalog = build_catalog(
        model, sources={"transformer.weight": "declared:transformer", "transformer.bias": "declared:transformer"}
    )
    declaration = replace(declaration, module=model.transformer)
    save_file({"weight": base, "bias": torch.ones(6)}, tmp_path / "base.safetensors")
    save_file({"transformer.lora_B.bias": torch.full((6,), 0.25)}, tmp_path / "adapter.safetensors")
    with StructureContext() as context:
        reader = NativeReader(ctx, context.trap, adapters=prepare_adapters(ctx, model, catalog))
        reader.prepare(
            model,
            catalog,
            {id(model.transformer): declaration},
            {"transformer": model.transformer},
            expected_manifest(catalog),
        )
        value = dict(reader.iter_tensors("transformer"))["bias"]
        out = torch.empty(6)
        out.copy_(value)
        assert torch.equal(out, torch.full((6,), 1.25))


def test_unqualified_fixed_adapter_keys_use_declaring_component(tmp_path):
    from vllm_omni.diffusion.weight_management.components import FixedAdapter

    model = nn.Module()
    model.transformer = nn.Module()
    model.text_encoder = nn.Module()
    for module in (model.transformer, model.text_encoder):
        module.proj = nn.Linear(2, 2, bias=False, device="meta")
    save_file(
        {"proj.lora_A.weight": torch.ones(1, 2), "proj.lora_B.weight": torch.ones(2, 1)}, tmp_path / "fixed.safetensors"
    )
    fixed = FixedAdapter(
        "fixed", AdapterLocation(str(tmp_path / "fixed.safetensors"), None, None, "diffusers"), ("proj",), "fuse"
    )
    declare_components(
        model,
        (
            ComponentDecl("dit", "dit", "transformer"),
            ComponentDecl("encoder", "text_encoder", "text_encoder", fixed_adapters=(fixed,)),
        ),
    )
    ctx = context_for(tmp_path)
    prepared = prepare_adapters(ctx, model, build_catalog(model))
    assert tuple(prepared.operations) == ("text_encoder.proj.weight",)


@pytest.mark.parametrize("unified", [False, True])
@pytest.mark.parametrize("format", ["fasth3", "vdn"])
def test_native_pipeline_fusion_dispatch_owns_only_its_mode(unified, format):
    from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline

    pipeline = MiniMaxH3Pipeline.__new__(MiniMaxH3Pipeline)
    nn.Module.__init__(pipeline)
    pipeline._unified_weights = unified
    pipeline._regenerate = pipeline._fasth3_checkpoint = None
    events, values = [], {}

    def apply(weights):
        events.append("apply")
        return ((name, value + 1) for name, value in weights)

    adapter = SimpleNamespace(
        apply=apply,
        validate=lambda *args: events.append("validate"),
        validate_fully_applied=lambda *args: events.append("validate"),
    )
    pipeline._fasth3 = adapter if format == "fasth3" else None
    pipeline._vdn = adapter if format == "vdn" else None
    pipeline.transformer = nn.Module()

    def load(weights):
        values.update(weights)
        return set(values)

    pipeline.transformer.load_weights = load
    pipeline.transformer.post_load_weights = lambda: events.append("post")
    pipeline.transformer.vdn_parameter_names = lambda: set()
    pipeline._finish_adaln_sidecar = lambda component: events.append("finish")
    loaded = pipeline.load_weights((("transformer.weight", torch.ones(1) * (2 if unified else 1)),))
    assert loaded == {"transformer.weight"} and values["weight"].item() == 2.0
    assert events == (["post", "finish"] if unified else ["apply", "post", "finish", "validate"])


def test_generic_mixed_factor_dtype_fails_before_payload(tmp_path):
    model, catalog, ctx, _, _, a, b = setup_reader(tmp_path)
    save_file(
        {"transformer.lora_A.weight": a, "transformer.lora_B.weight": b.to(torch.bfloat16)},
        tmp_path / "adapter.safetensors",
    )
    with pytest.raises(PreflightError, match="matching dtypes"):
        prepare_adapters(ctx, model, catalog)


def test_assignment_shapes_use_the_actual_tp_shard_axis():
    from vllm.model_executor.model_loader.weight_utils import sharded_weight_loader

    from vllm_omni.diffusion.weight_management.loader.reader import _assignment_shape

    module = nn.Module()
    target = nn.Parameter(torch.empty(2, 3, device="meta"))
    target.weight_loader = sharded_weight_loader(0)
    assert _assignment_shape(module, target, "weight", 2) == (4, 3)
    target.weight_loader = sharded_weight_loader(1)
    assert _assignment_shape(module, target, "weight", 2) == (2, 6)
    plain = nn.Parameter(torch.empty(2, 3, device="meta"))
    assert _assignment_shape(module, plain, "weight", 2) == (2, 3)


def test_native_profile_admits_fusion_only_where_its_producer_exists(tmp_path):
    from tests.diffusion.models.minimax_h3.test_minimax_h3_fasth3 import _write_adapter
    from tests.diffusion.models.minimax_h3.test_minimax_h3_unified import _config
    from vllm_omni.diffusion.models.minimax_h3.unified_build import validate_native_profile
    from vllm_omni.diffusion.weight_management.errors import ConstructionError
    from vllm_omni.diffusion.weight_management.interfaces import WeightStack
    from vllm_omni.diffusion.weight_management.startup import clear_process_weight_stack, set_process_weight_stack

    path = tmp_path / "adapter_model.safetensors"
    _write_adapter(path)
    owner = object()
    set_process_weight_stack(WeightStack.UNIFIED, owner=owner)
    try:
        config = _config(lora_path=str(path))
        validate_native_profile(config)
        with pytest.raises(ConstructionError, match="generation pipeline"):
            validate_native_profile(config, decoder=True)
    finally:
        clear_process_weight_stack(owner=owner)


def test_fasth3_unified_serving_contract_skips_legacy_offload_query(tmp_path, monkeypatch):
    from tests.diffusion.models.minimax_h3.test_minimax_h3_fasth3 import _write_adapter
    from tests.diffusion.models.minimax_h3.test_minimax_h3_unified import _config
    from vllm_omni.diffusion.models.minimax_h3 import fasth3
    from vllm_omni.diffusion.weight_management.interfaces import WeightStack
    from vllm_omni.diffusion.weight_management.startup import clear_process_weight_stack, set_process_weight_stack

    path = tmp_path / "adapter_model.safetensors"
    _write_adapter(path)
    header = fasth3.FastH3WeightFusion.header_from_path(path, head_dim=2, num_blocks=1, num_refiner_blocks=0)
    monkeypatch.setattr(fasth3, "offload_enabled", lambda config: pytest.fail("unified read legacy offload policy"))
    owner = object()
    set_process_weight_stack(WeightStack.UNIFIED, owner=owner)
    try:
        header.check_serving_contract(partition="fl2va", od_config=_config(), video_shift=12, audio_shift=3)
    finally:
        clear_process_weight_stack(owner=owner)


def test_vsa_missing_gate_fails_before_writes(tmp_path):
    from tests.diffusion.models.minimax_h3.test_minimax_h3_fasth3 import _write_adapter
    from vllm_omni.diffusion.models.minimax_h3.fasth3 import FastH3WeightFusion
    from vllm_omni.diffusion.weight_management.loader.loader import _modules

    path = tmp_path / "adapter_model.safetensors"
    _write_adapter(path, blocks=2, tensors={"transformer_blocks.0.attn.to_gate_compress.set_weight": torch.ones(1, 4)})
    header = FastH3WeightFusion.header_from_path(path, head_dim=2, num_blocks=2, num_refiner_blocks=0)
    model, _ = native_model(header, tmp_path, torch.float32)
    model.transformer.arch.num_layers = 2
    missing = nn.Module()
    missing.weight = nn.Parameter(torch.empty(1, 4, device="meta"))
    model.transformer.blocks.get_submodule("1").attn.to_gate_compress = missing
    ctx = context_for(tmp_path)
    ctx.od_config.lora_path, ctx.od_config.lora_backend, ctx.od_config.lora_scale = str(path), "peft", 1.0
    with StructureContext() as context:
        catalog = build_catalog(model)
        reader = NativeReader(ctx, context.trap, adapters=prepare_adapters(ctx, model, catalog))
        with pytest.raises(
            PreflightError,
            match="FastH3 gate mismatch.*missing",
        ):
            reader.prepare(model, catalog, {}, _modules(model), expected_manifest(catalog))


def test_adapter_identity_uses_snapshot_revision_without_cache_paths(tmp_path):
    import json
    import shutil

    from vllm_omni.diffusion.weight_management.loader.adapters.types import (
        AdapterEntry,
        AdapterManifest,
        LowRank,
        manifest_identity,
        references,
    )

    origin = AdapterLocation("owner/adapter", "adapter_model.safetensors", None, "diffusers")
    seed = tmp_path / "seed.safetensors"
    save_file({"a": torch.ones(1, 2), "b": torch.ones(2, 1)}, seed)
    identities = []
    for cache, revision in (("cache-a", "revision-one"), ("cache-b", "revision-one"), ("cache-b", "revision-two")):
        path = tmp_path / cache / "snapshots" / revision / "adapter_model.safetensors"
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(seed, path)
        refs, _ = references(path)
        entry = AdapterEntry("transformer.proj.weight", (LowRank(refs["a"], refs["b"]),), (2, 2))
        identity = manifest_identity(AdapterManifest("diffusers", origin, (entry,)))
        assert str(tmp_path) not in json.dumps(identity)
        identities.append(identity)
    assert identities[0] == identities[1] and identities[1] != identities[2]
