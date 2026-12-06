# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace

import pytest
import torch
from torch import nn
from vllm.model_executor.layers.linear import ReplicatedLinear

from vllm_omni.diffusion.weight_management.components import ComponentDecl, declare_components
from vllm_omni.diffusion.weight_management.loader.catalog import build_catalog
from vllm_omni.diffusion.weight_management.loader.overlay import OverlayPlan

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.fixture(autouse=True)
def tp_one(monkeypatch):
    from vllm.model_executor import parameter
    from vllm.model_executor.layers import linear

    for module in (parameter, linear):
        monkeypatch.setattr(module, "get_tensor_model_parallel_rank", lambda: 0)
        monkeypatch.setattr(module, "get_tensor_model_parallel_world_size", lambda: 1)


def test_dynamic_wraps_every_target_without_allocating_payloads():
    pipeline = nn.Module()
    with torch.device("meta"):
        pipeline.transformer = nn.ModuleList(
            [
                ReplicatedLinear(3, 4, bias=False, params_dtype=torch.float32, disable_tp=True),
                ReplicatedLinear(3, 4, bias=False, params_dtype=torch.float32, disable_tp=True),
            ]
        )
    declare_components(pipeline, [ComponentDecl("dit", "dit", "transformer")])
    originals = tuple(pipeline.transformer)
    parameters = tuple(layer.weight for layer in originals)
    plan = OverlayPlan(pipeline, SimpleNamespace(max_lora_rank=8, lora_path=None, dtype=torch.float32))
    assert plan.dynamic_lora.slot_rank == 8
    assert plan.wrapped_layers == ("transformer.0", "transformer.1")
    assert all(tensor.is_meta for tensor in plan.overlay_tensors)
    catalog = build_catalog(pipeline, overlay=plan)
    assert {tensor.name for tensor in catalog.entries["dit"].tensors} == {
        "transformer.0.weight",
        "transformer.1.weight",
    }
    assert all(layer.base_layer is original for layer, original in zip(pipeline.transformer, originals))
    assert all(layer.base_layer.weight is parameter for layer, parameter in zip(pipeline.transformer, parameters))
    for slot in catalog.overlay_slots:
        value = torch.zeros(slot.shape, dtype=slot.dtype)
        catalog.bind_overlay_slot(slot.name, value)
        layer = pipeline.get_submodule(slot.layer)
        kind, index = slot.name[len(slot.layer) + 1 :].split(".")
        assert getattr(layer, f"{kind}_stacked")[int(index)] is value
    wrappers = tuple(pipeline.transformer)
    plan.expose_bases()
    assert tuple(pipeline.transformer) == originals
    plan.restore_wrappers()
    assert tuple(pipeline.transformer) == wrappers


@pytest.fixture
def unified():
    from vllm_omni.diffusion.weight_management.interfaces import WeightStack
    from vllm_omni.diffusion.weight_management.startup import clear_process_weight_stack, set_process_weight_stack

    owner = object()
    set_process_weight_stack(WeightStack.UNIFIED, owner=owner)
    try:
        yield
    finally:
        clear_process_weight_stack(owner=owner)


def adapter(tmp_path, name, rank, target="first", input_size=3, output_size=4):
    import json

    from safetensors.torch import save_file

    path = tmp_path / name
    path.mkdir()
    (path / "adapter_config.json").write_text(
        json.dumps({"r": rank, "lora_alpha": rank, "target_modules": [target], "peft_type": "LORA", "bias": "none"})
    )
    a = torch.arange(rank * input_size, dtype=torch.float32).reshape(rank, input_size) / 10
    b = torch.arange(output_size * rank, dtype=torch.float32).reshape(output_size, rank) / 10
    save_file(
        {
            f"base_model.model.transformer.{target}.lora_A.weight": a,
            f"base_model.model.transformer.{target}.lora_B.weight": b,
        },
        path / "adapter_model.safetensors",
    )
    return str(path), a, b


def test_manager_load_switch_unload_keeps_structure_and_addresses(unified, tmp_path):
    from vllm.lora.request import LoRARequest

    from vllm_omni.diffusion.weight_management.components import weight_generation
    from vllm_omni.lora.manager import LoRAManager

    pipeline = nn.Module()
    pipeline.transformer = nn.Module()
    with torch.device("meta"):
        pipeline.transformer.first = ReplicatedLinear(3, 4, bias=False, disable_tp=True, return_bias=False)
        pipeline.transformer.second = ReplicatedLinear(3, 4, bias=False, disable_tp=True, return_bias=False)
    declare_components(pipeline, [ComponentDecl("dit", "dit", "transformer")])
    plan = OverlayPlan(pipeline, SimpleNamespace(max_lora_rank=8, lora_path=None, dtype=torch.float32))
    catalog = build_catalog(pipeline, overlay=plan)
    for layer in plan.wrappers.values():
        layer.base_layer.to_empty(device="cpu")
        layer.base_layer.weight.data.zero_()
        layer.base_layer._cpu_skip_gemm_dispatch = True
        layer.base_layer.quant_method.process_weights_after_loading(layer.base_layer)
    for slot in catalog.overlay_slots:
        catalog.bind_overlay_slot(slot.name, torch.zeros(slot.shape, dtype=slot.dtype))
    tree = tuple((name, id(module)) for name, module in pipeline.named_modules())
    base_weights = tuple(
        (id(layer.base_layer.weight), layer.base_layer.weight.data_ptr()) for layer in plan.wrappers.values()
    )
    slots = tuple((id(tensor), tensor.data_ptr()) for tensor in catalog.bound_overlay_slots.values())
    manager = LoRAManager(pipeline, torch.device("cpu"), torch.float32, max_cached_adapters=2, catalog=catalog)
    first, a, b = adapter(tmp_path, "rank4", 4)
    second, a2, b2 = adapter(tmp_path, "rank2", 2)
    oversize, _, _ = adapter(tmp_path, "rank16", 16)
    request = LoRARequest("first", 1, first)
    manager.add_adapter(request)
    assert weight_generation(pipeline) == 0
    x = torch.tensor([[1.0, 2.0, 3.0]])
    manager.set_active_adapter(request, 0.5)
    assert weight_generation(pipeline) == 1
    torch.testing.assert_close(pipeline.transformer.first(x), (x @ a.T) @ b.T * 0.5)
    torch.testing.assert_close(pipeline.transformer.second(x), torch.zeros(1, 4))
    manager.set_active_adapter(LoRARequest("second", 2, second))
    assert weight_generation(pipeline) == 2
    torch.testing.assert_close(pipeline.transformer.first(x), (x @ a2.T) @ b2.T)
    assert not pipeline.transformer.first.lora_a_stacked[0][0, 0, 2:].any()
    assert not pipeline.transformer.first.lora_b_stacked[0][0, 0, :, 2:].any()
    before = [tensor.clone() for tensor in catalog.bound_overlay_slots.values()]
    with pytest.raises(ValueError, match="--diffusion-max-lora-rank"):
        manager.add_adapter(LoRARequest("oversize", 3, oversize))
    rank6, _, _ = adapter(tmp_path, "rank6", 6)
    with pytest.raises(ValueError, match="--diffusion-max-lora-rank"):
        manager.set_active_adapters([request, LoRARequest("rank6", 4, rank6)])
    assert manager.list_adapters() == [1, 2]
    assert weight_generation(pipeline) == 2
    manager.pin_adapter(1)
    manager.pin_adapter(2)
    with pytest.raises(RuntimeError, match="pinned"):
        manager.add_adapter(LoRARequest("bounded", 5, rank6))
    assert manager.list_adapters() == [1, 2]
    assert weight_generation(pipeline) == 2
    torch.testing.assert_close(pipeline.transformer.first(x), (x @ a2.T) @ b2.T)
    for tensor, value in zip(catalog.bound_overlay_slots.values(), before):
        torch.testing.assert_close(tensor, value)
    manager.remove_adapter(2)
    assert weight_generation(pipeline) == 3
    torch.testing.assert_close(pipeline.transformer.first(x), torch.zeros(1, 4))
    assert tree == tuple((name, id(module)) for name, module in pipeline.named_modules())
    assert base_weights == tuple(
        (id(layer.base_layer.weight), layer.base_layer.weight.data_ptr()) for layer in plan.wrappers.values()
    )
    assert slots == tuple((id(tensor), tensor.data_ptr()) for tensor in catalog.bound_overlay_slots.values())
    for slot in catalog.overlay_slots:
        kind, index = slot.name[len(slot.layer) + 1 :].split(".")
        assert (
            getattr(pipeline.get_submodule(slot.layer), kind + "_stacked")[int(index)]
            is catalog.bound_overlay_slots[slot.name]
        )
    manager.close()
    assert tree == tuple((name, id(module)) for name, module in pipeline.named_modules())


class OverlayPipeline(nn.Module):
    def __init__(self, path):
        super().__init__()
        from vllm_omni.diffusion.model_loader.construct import WeightSource, declare_weights

        self.transformer = nn.Module()
        self.transformer.first = ReplicatedLinear(3, 4, bias=False, disable_tp=True, return_bias=False)
        self.transformer.alias = self.transformer.first
        declare_components(self, [ComponentDecl("dit", "dit", "transformer")])
        declare_weights(self.transformer, sources=WeightSource(str(path), files=("base.safetensors",)))


def test_loader_writes_original_names_then_restores_wrappers(unified, tmp_path, monkeypatch):
    from dataclasses import replace

    from safetensors.torch import save_file
    from vllm.config import VllmConfig

    from tests.diffusion.weight_management.fakes import make_startup_context
    from tests.diffusion.weight_management.loader.test_writer import Storage, Transaction
    from vllm_omni.diffusion.weight_management.loader.loader import UnifiedLoader

    base = torch.arange(12, dtype=torch.float32).reshape(4, 3)
    save_file({"first.weight": base}, tmp_path / "base.safetensors")
    identities = []
    for rank in (8, 16):
        config = SimpleNamespace(
            model=str(tmp_path),
            revision=None,
            dtype=torch.float32,
            parallel_config=None,
            quantization_config=None,
            max_lora_rank=rank,
            lora_path=None,
        )
        loader = UnifiedLoader(replace(make_startup_context(), od_config=config, vllm_config=VllmConfig()))
        monkeypatch.setattr(loader, "_construct", lambda: OverlayPipeline(tmp_path))
        try:
            model, catalog = loader.build_structure()
            wrappers = tuple((path, id(module)) for path, module in model.named_modules())
            parameter = model.transformer.first.base_layer.weight
            assert model.transformer.alias is model.transformer.first
            assert catalog.entries["dit"].tensors[0].source == "declared:transformer"
            preflight = loader.preflight(catalog, None)
            identities.append(preflight.content_identities)
            assert tuple(entry.name for entry in preflight.expected_manifest.entries) == ("transformer.first.weight",)
            assert catalog.entries["dit"].tensors[0].aliases == ("transformer.alias.weight",)
            storage = Storage(preflight.expected_manifest, {"transformer.first.weight"})
            loader.write(model, storage, Transaction(storage))
            assert model.transformer.first is model.transformer.alias
            assert model.transformer.first.weight is parameter
            final = loader.finalize(model, storage)
            assert wrappers == tuple((path, id(module)) for path, module in model.named_modules())
            assert model.transformer.first.base_layer.weight is parameter
            torch.testing.assert_close(parameter, base)
            assert final.live("transformer.first.weight")[0] is parameter
        finally:
            loader.close()
    assert identities[0] == identities[1]


class FixedPipeline(nn.Module):
    def __init__(self, root, location, format, dynamic=False, target="proj_in", ordinary=False):
        super().__init__()
        from vllm_omni.diffusion.model_loader.construct import WeightSource, declare_weights
        from vllm_omni.diffusion.weight_management.components import AdapterLocation, FixedAdapter

        component = nn.Module()
        if dynamic:
            component.proj_in = ReplicatedLinear(3, 4, bias=False, disable_tp=True, return_bias=False)
        else:
            component.proj_in = nn.Linear(3, 4, bias=False)
        component.alias = component.proj_in
        if ordinary:
            self.policy = SimpleNamespace(model=component)
        else:
            self.transformer = component
        declare_components(
            self,
            [
                ComponentDecl(
                    "dit",
                    "dit",
                    "policy.model" if ordinary else "transformer",
                    fixed_adapters=(
                        FixedAdapter("phase", AdapterLocation(str(location), None, None, format), (target,), "overlay"),
                    ),
                )
            ],
        )
        declare_weights(component, sources=WeightSource(str(root), files=("base.safetensors",)))


@pytest.mark.parametrize("format", ["ltx_phase", "longcat_dmd"])
@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("target", ["proj_in", "alias"])
@pytest.mark.parametrize("ordinary", [False, True])
def test_fixed_loader_content_outputs_enablement_and_dynamic_coexistence(
    unified, tmp_path, monkeypatch, format, dynamic, dtype, target, ordinary
):
    from dataclasses import replace

    from safetensors.torch import save_file
    from vllm.config import VllmConfig

    from tests.diffusion.weight_management.fakes import make_startup_context
    from tests.diffusion.weight_management.loader.test_writer import Storage, Transaction
    from vllm_omni.diffusion.weight_management.loader.loader import UnifiedLoader
    from vllm_omni.diffusion.weight_management.loader.overlay import FixedOverlayLinear

    base = torch.arange(12, dtype=torch.float32).reshape(4, 3) / 10
    if format == "longcat_dmd":
        base.zero_()
    a = torch.tensor([[1.0, 2.0, 3.0], [3.0, 2.0, 1.0]])
    b = torch.arange(8, dtype=torch.float32).reshape(4, 2) / 10
    save_file({"proj_in.weight": base}, tmp_path / "base.safetensors")
    if format == "ltx_phase":
        values = {"diffusion_model.patchify_proj.lora_A.weight": a, "diffusion_model.patchify_proj.lora_B.weight": b}
    else:
        prefix = "lora___lorahyphen___proj_in"
        values = {
            prefix + ".lora_down.weight": a,
            prefix + ".lora_up.blocks.0.weight": b[:2, :1].contiguous(),
            prefix + ".lora_up.blocks.1.weight": b[2:, 1:].contiguous(),
            prefix + ".alpha_scale": torch.tensor(0.3),
        }
    location = tmp_path / "adapter.safetensors"
    save_file(values, location)
    config = SimpleNamespace(
        model=str(tmp_path),
        revision=None,
        dtype=dtype,
        parallel_config=None,
        quantization_config=None,
        max_lora_rank=8 if dynamic else None,
        lora_path=None,
    )
    loader = UnifiedLoader(replace(make_startup_context(), od_config=config, vllm_config=VllmConfig()))
    monkeypatch.setattr(
        loader, "_construct", lambda: FixedPipeline(tmp_path, location, format, dynamic, target, ordinary)
    )
    try:
        model, catalog = loader.build_structure()
        component = model.policy.model if ordinary else model.transformer
        layer = component.proj_in
        assert isinstance(layer, FixedOverlayLinear)
        assert layer is component.alias
        root_path = "policy.model" if ordinary else "transformer"
        assert catalog.wrapped_layers == (root_path + ".proj_in",)
        assert all(parameter.is_meta for parameter in model.parameters())
        fixed = [tensor for tensor in catalog.entries["dit"].tensors if tensor.kind == "fixed_overlay"]
        assert len(fixed) == (3 if format == "ltx_phase" else 6)
        assert bool(catalog.overlay_slots) == dynamic
        preflight = loader.preflight(catalog, None)
        assert all("base_layer" not in entry.name for entry in preflight.expected_manifest.entries)
        names = {entry.name for entry in preflight.expected_manifest.entries}
        storage = Storage(preflight.expected_manifest, names)
        loader.write(model, storage, Transaction(storage))
        loader.finalize(model, storage)
        assert component.proj_in is layer
        if dynamic:
            layer.base_layer.base_layer._cpu_skip_gemm_dispatch = True
            layer.base_layer.base_layer.quant_method.process_weights_after_loading(layer.base_layer.base_layer)
            for slot in catalog.overlay_slots:
                catalog.bind_overlay_slot(slot.name, torch.zeros(slot.shape, dtype=slot.dtype))
        x = torch.tensor([[1.0, 2.0, 3.0]], dtype=dtype)
        expected = x @ base.to(dtype).T
        if format == "ltx_phase":
            delta = (x @ a.to(dtype).T) @ b.to(dtype).T
        else:
            delta = torch.cat(
                (
                    ((x @ a[:1].to(dtype).T) @ b[:2, :1].to(dtype).T) * torch.tensor(0.3, dtype=dtype),
                    ((x @ a[1:].to(dtype).T) @ b[2:, 1:].to(dtype).T) * torch.tensor(0.3, dtype=dtype),
                ),
                dim=-1,
            )
        with torch.no_grad():
            torch.testing.assert_close(layer(x), expected, rtol=0, atol=0)
            layer.set_enabled("phase", True)
            torch.testing.assert_close(layer(x), expected + delta, rtol=0, atol=0)
            layer.set_enabled("phase", False)
            torch.testing.assert_close(layer(x), expected, rtol=0, atol=0)
        assert all(tensor.kind != "fixed_overlay" or tensor.name in names for tensor in catalog.entries["dit"].tensors)
        assert storage.sealed
    finally:
        loader.close()


@pytest.mark.parametrize("kind", ["column", "row", "merged", "qkv"])
def test_fixed_overlay_uses_real_tp_layout_and_forward(kind, monkeypatch):
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor import parameter
    from vllm.model_executor.layers import linear

    from vllm_omni.diffusion.weight_management.loader.overlay import FixedOverlayLinear

    size, rank = (4, 3) if kind == "qkv" else (2, 1)
    for module in (parameter, linear):
        monkeypatch.setattr(module, "get_tensor_model_parallel_rank", lambda: rank)
        monkeypatch.setattr(module, "get_tensor_model_parallel_world_size", lambda: size)
    with set_current_vllm_config(VllmConfig()), torch.device("meta"):
        if kind == "qkv":
            base = linear.QKVParallelLinear(8, 2, 4, 2, bias=False, return_bias=False)
            packed, index, rows = ["q", "k", "v"], 1, 4
        elif kind == "merged":
            base = linear.MergedColumnParallelLinear(8, [8, 16], bias=False, return_bias=False)
            packed, index, rows = ["first", "second"], 1, 16
        elif kind == "row":
            base = linear.RowParallelLinear(
                8, 16, bias=False, input_is_parallel=True, reduce_results=False, return_bias=False
            )
            packed, index, rows = [], 0, 16
        else:
            base = linear.ColumnParallelLinear(8, 16, bias=False, return_bias=False)
            packed, index, rows = [], 0, 16
        wrapper = FixedOverlayLinear(base, 2, torch.float32, packed)
        piece = wrapper.add_piece("fixed", torch.empty(2, 8), torch.empty(rows, 2), index)
    a = torch.arange(16, dtype=torch.float32).reshape(2, 8) / 16
    b = torch.arange(rows * 2, dtype=torch.float32).reshape(rows, 2) / 16
    if kind == "row":
        local_a, local_b = a[:, 4:8], b
        offset, width = 0, 16
    elif kind == "qkv":
        local_a, local_b = a, b[2:4]
        offset, width = 2, 6
    else:
        local_a, local_b = a, b[8:16]
        offset, width = (4, 12) if kind == "merged" else (0, 8)
    base.to_empty(device="cpu")
    base._cpu_skip_gemm_dispatch = True
    base.quant_method.process_weights_after_loading(base)
    piece.to_empty(device="cpu")
    with torch.no_grad():
        base.weight.zero_()
        piece.a.copy_(local_a)
        piece.b.copy_(local_b)
        piece.scale.fill_(1)
        wrapper.set_enabled("fixed", True)
        x = torch.arange(local_a.shape[1], dtype=torch.float32).unsqueeze(0)
        expected = torch.zeros(1, width)
        expected[:, offset : offset + local_b.shape[0]] = (x @ local_a.T) @ local_b.T
        torch.testing.assert_close(wrapper(x), expected)
        wrapper.set_enabled("fixed", False)
        torch.testing.assert_close(wrapper(x), torch.zeros_like(expected))


def test_startup_rank_headers_and_disabled_worker_guidance(unified, tmp_path):
    from vllm.lora.request import LoRARequest

    from vllm_omni.diffusion.weight_management.loader.overlay import dynamic_lora_spec
    from vllm_omni.diffusion.worker.diffusion_worker import DiffusionWorker
    from vllm_omni.lora.manager import LoRAManager

    path, _, _ = adapter(tmp_path, "startup", 3)
    spec = dynamic_lora_spec(SimpleNamespace(lora_path=path, lora_backend="peft"))
    assert spec.slot_rank == 8 and not spec.from_flag and spec.startup_adapter == path
    pipeline = nn.Module()
    declare_components(pipeline, [])
    catalog = build_catalog(pipeline)
    worker = object.__new__(DiffusionWorker)
    worker.model_runner = SimpleNamespace(pipeline=pipeline)
    worker.lora_manager = None
    worker.init_lora_manager()
    assert worker.lora_manager is None
    request = LoRARequest("disabled", 1, path)
    with pytest.raises(ValueError, match="--diffusion-max-lora-rank"):
        worker.add_lora(request)
    with pytest.raises(ValueError, match="--diffusion-max-lora-rank"):
        worker._require_dynamic_lora(request)
    worker._require_dynamic_lora(None)
    with pytest.raises(ValueError, match="--diffusion-max-lora-rank"):
        LoRAManager(pipeline, torch.device("cpu"), torch.float32, catalog=catalog)


def test_canonical_names_remove_only_recorded_wrapper_depths():
    from vllm_omni.diffusion.weight_management.loader.overlay import canonical_name

    assert canonical_name("layer.base_layer.base_layer.weight", ("layer",)) == "layer.base_layer.weight"
    assert canonical_name("other.base_layer.weight", ("layer",)) == "other.base_layer.weight"
    assert canonical_name("layer.base_layer.base_layer.weight", ("layer",), {"layer": 2}) == "layer.weight"


def test_unified_fused_qkv_activation_uses_global_tp_rows(unified, tmp_path, monkeypatch):
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.lora.request import LoRARequest
    from vllm.model_executor import parameter
    from vllm.model_executor.layers import linear

    from vllm_omni.lora.manager import LoRAManager

    for module in (parameter, linear):
        monkeypatch.setattr(module, "get_tensor_model_parallel_rank", lambda: 3)
        monkeypatch.setattr(module, "get_tensor_model_parallel_world_size", lambda: 4)
    pipeline = nn.Module()
    pipeline.transformer = nn.Module()
    with set_current_vllm_config(VllmConfig()), torch.device("meta"):
        pipeline.transformer.proj = linear.QKVParallelLinear(8, 2, 4, 2, bias=False, return_bias=False)
    declare_components(pipeline, [ComponentDecl("dit", "dit", "transformer")])
    plan = OverlayPlan(pipeline, SimpleNamespace(max_lora_rank=8, lora_path=None, dtype=torch.float32))
    catalog = build_catalog(pipeline, overlay=plan)
    base = pipeline.transformer.proj.base_layer
    base.to_empty(device="cpu")
    base.weight.data.zero_()
    base._cpu_skip_gemm_dispatch = True
    base.quant_method.process_weights_after_loading(base)
    for slot in catalog.overlay_slots:
        catalog.bind_overlay_slot(slot.name, torch.zeros(slot.shape, dtype=slot.dtype))
    path, a, b = adapter(tmp_path, "qkv", 2, "proj", 8, 16)
    manager = LoRAManager(pipeline, torch.device("cpu"), torch.float32, catalog=catalog)
    try:
        manager.set_active_adapter(LoRARequest("qkv", 1, path))
        x = torch.arange(8, dtype=torch.float32).unsqueeze(0)
        local_b = torch.cat((b[6:8], b[10:12], b[14:16]))
        torch.testing.assert_close(pipeline.transformer.proj(x), (x @ a.T) @ local_b.T)
    finally:
        manager.close()


@pytest.mark.parametrize("backend", ["peft", "distill"])
def test_worker_startup_adapter_uses_only_committed_slots(unified, tmp_path, backend):
    from vllm.lora.request import LoRARequest

    from vllm_omni.diffusion.weight_management.components import weight_generation
    from vllm_omni.diffusion.worker.diffusion_worker import DiffusionWorker
    from vllm_omni.lora.manager import LoRAManager

    path, a, b = adapter(tmp_path, "startup-worker", 3)
    config = SimpleNamespace(
        max_lora_rank=8,
        lora_path=path if backend == "peft" else None,
        dtype=torch.float32,
        lora_backend=backend,
        lora_scale=0.5,
        max_cpu_loras=1,
        lora_application="runtime",
        is_moe=False,
    )
    pipeline = nn.Module()
    pipeline.transformer = nn.Module()
    with torch.device("meta"):
        pipeline.transformer.first = ReplicatedLinear(3, 4, bias=False, disable_tp=True, return_bias=False)
    declare_components(pipeline, [ComponentDecl("dit", "dit", "transformer")])
    plan = OverlayPlan(pipeline, config)
    catalog = build_catalog(pipeline, overlay=plan)
    base = pipeline.transformer.first.base_layer
    base.to_empty(device="cpu")
    base.weight.data.zero_()
    base._cpu_skip_gemm_dispatch = True
    base.quant_method.process_weights_after_loading(base)
    with pytest.raises(ValueError, match="committed"):
        LoRAManager(pipeline, torch.device("cpu"), torch.float32, catalog=catalog)
    for slot in catalog.overlay_slots:
        catalog.bind_overlay_slot(slot.name, torch.zeros(slot.shape, dtype=slot.dtype))
    worker = object.__new__(DiffusionWorker)
    worker.model_runner = SimpleNamespace(pipeline=pipeline)
    worker.lora_manager = None
    worker.od_config = config
    worker.device = torch.device("cpu")
    worker.vllm_config = None
    worker.init_lora_manager()
    try:
        assert worker.lora_manager is not None
        if backend == "distill":
            assert weight_generation(pipeline) == 0
            worker.lora_manager.set_active_adapter(LoRARequest("runtime", 2, path), 0.5)
        assert weight_generation(pipeline) == 1
        x = torch.tensor([[1.0, 2.0, 3.0]])
        torch.testing.assert_close(pipeline.transformer.first(x), (x @ a.T) @ b.T * 0.5)
    finally:
        if worker.lora_manager is not None:
            worker.lora_manager.close()


def test_overlay_only_formats_cannot_be_silently_fused():
    from dataclasses import replace

    from tests.diffusion.weight_management.fakes import make_startup_context
    from vllm_omni.diffusion.weight_management.components import AdapterLocation, FixedAdapter
    from vllm_omni.diffusion.weight_management.errors import PreflightError
    from vllm_omni.diffusion.weight_management.loader.adapters import prepare_adapters

    pipeline = nn.Module()
    pipeline.transformer = nn.Module()
    pipeline.transformer.proj = nn.Linear(3, 4, device="meta")
    fixed = FixedAdapter("phase", AdapterLocation("unopened.safetensors", None, None, "ltx_phase"), ("proj",), "fuse")
    declare_components(pipeline, [ComponentDecl("dit", "dit", "transformer", fixed_adapters=(fixed,))])
    catalog = build_catalog(pipeline)
    context = replace(make_startup_context(), od_config=SimpleNamespace(lora_path=None))
    with pytest.raises(PreflightError, match="fixed overlay"):
        prepare_adapters(context, pipeline, catalog)


def test_startup_single_file_rank_uses_only_native_headers(tmp_path):
    from safetensors.torch import save_file

    from vllm_omni.diffusion.weight_management.loader.context import StructureContext
    from vllm_omni.diffusion.weight_management.loader.overlay import dynamic_lora_spec

    path = tmp_path / "native.safetensors"
    save_file(
        {"transformer.first.lora_A": torch.ones(5, 3), "transformer.first.lora_B": torch.ones(4, 5)},
        path,
        metadata={"key_format": "minimax-h3-native"},
    )
    with StructureContext() as context:
        spec = dynamic_lora_spec(SimpleNamespace(lora_path=str(path), lora_backend="peft"))
        assert spec.slot_rank == 8 and not spec.from_flag
        assert spec.startup_adapter == str(path)
        context.check_violations()


def test_wrapped_quantized_outputs_keep_canonical_source_and_aliases(unified, tmp_path, monkeypatch):
    from dataclasses import replace

    from safetensors.torch import save_file
    from vllm.config import VllmConfig

    from tests.diffusion.weight_management.fakes import make_startup_context
    from tests.diffusion.weight_management.loader.test_quant import TinyMethod, tiny_specs
    from tests.diffusion.weight_management.loader.test_writer import Storage, Transaction
    from vllm_omni.diffusion.weight_management.loader.loader import UnifiedLoader
    from vllm_omni.diffusion.weight_management.loader.quant import register_quantization_method

    register_quantization_method(TinyMethod, tiny_specs)
    values = torch.arange(12, dtype=torch.float32).reshape(4, 3) * 2
    save_file({"first.weight": values}, tmp_path / "base.safetensors")
    config = SimpleNamespace(
        model=str(tmp_path),
        revision=None,
        dtype=torch.float32,
        parallel_config=None,
        quantization_config=None,
        max_lora_rank=8,
        lora_path=None,
    )
    loader = UnifiedLoader(replace(make_startup_context(), od_config=config, vllm_config=VllmConfig()))

    def construct():
        pipeline = OverlayPipeline(tmp_path)
        pipeline.transformer.first.quant_method = TinyMethod()
        return pipeline

    monkeypatch.setattr(loader, "_construct", construct)
    try:
        model, catalog = loader.build_structure()
        parameter = model.transformer.first.base_layer.weight
        tensors = catalog.entries["dit"].tensors
        assert all(tensor.kind == "quant_output" and tensor.source == "declared:transformer" for tensor in tensors)
        assert {tensor.name for tensor in tensors} == {"transformer.first.weight", "transformer.first.weight_scale"}
        preflight = loader.preflight(catalog, None)
        storage = Storage(preflight.expected_manifest, {tensor.name for tensor in tensors})
        loader.write(model, storage, Transaction(storage))
        loader.finalize(model, storage)
        assert model.transformer.first is model.transformer.alias
        assert model.transformer.first.base_layer.weight is parameter
        torch.testing.assert_close(parameter, (values / 2).to(torch.int8).T)
        assert model.transformer.first.base_layer.processed
    finally:
        loader.close()


def test_prepare_abort_detaches_forwarded_base_parameter():
    from vllm_omni.diffusion.weight_management.offload.transaction import _HostSlotCleanup

    pipeline = nn.Module()
    pipeline.transformer = nn.Module()
    with torch.device("meta"):
        pipeline.transformer.first = ReplicatedLinear(3, 4, bias=False, disable_tp=True)
    declare_components(pipeline, [ComponentDecl("dit", "dit", "transformer")])
    plan = OverlayPlan(pipeline, SimpleNamespace(max_lora_rank=8, lora_path=None, dtype=torch.float32))
    layer = pipeline.transformer.first
    layer.base_layer.to_empty(device="cpu")
    parameter = layer.base_layer.weight
    cleanup = _HostSlotCleanup(layer, "weight", torch.device("cpu"), owned=True)
    cleanup.close()
    assert layer.base_layer.weight is parameter
    assert parameter.numel() == 0
    assert plan.wrapped_layers == ("transformer.first",)
