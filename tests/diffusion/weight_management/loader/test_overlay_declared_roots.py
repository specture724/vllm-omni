# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Declared ordinary roots use the same Loader and runtime LoRA lifecycle."""

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from torch import nn
from vllm.config import VllmConfig
from vllm.lora.request import LoRARequest
from vllm.model_executor.layers.linear import ReplicatedLinear

from tests.diffusion.weight_management.fakes import make_startup_context
from tests.diffusion.weight_management.loader.test_writer import Storage, Transaction
from vllm_omni.diffusion.model_loader.construct import WeightSource, declare_weights
from vllm_omni.diffusion.weight_management.components import ComponentDecl, declare_components
from vllm_omni.diffusion.weight_management.errors import WriteError
from vllm_omni.diffusion.weight_management.interfaces import WeightStack
from vllm_omni.diffusion.weight_management.loader.loader import UnifiedLoader
from vllm_omni.diffusion.weight_management.startup import clear_process_weight_stack, set_process_weight_stack
from vllm_omni.lora.manager import LoRAManager

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.fixture(autouse=True)
def tp_one(monkeypatch):
    from vllm.model_executor import parameter
    from vllm.model_executor.layers import linear

    for module in (parameter, linear):
        monkeypatch.setattr(module, "get_tensor_model_parallel_rank", lambda: 0)
        monkeypatch.setattr(module, "get_tensor_model_parallel_world_size", lambda: 1)


@pytest.mark.parametrize(
    "ordinary,visible_suffix,registered_alias",
    [(False, False, False), (True, False, False), (True, True, False), (True, False, True)],
    ids=["registered-control", "ordinary-only", "ordinary-with-visible-suffix", "ordinary-with-registered-alias"],
)
@pytest.mark.parametrize("fail_write", [False, True])
def test_declared_root_through_loader_writer_manager(
    tmp_path, monkeypatch, ordinary, visible_suffix, registered_alias, fail_write
):
    owner = object()
    set_process_weight_stack(WeightStack.UNIFIED, owner=owner)
    root_path = "policy.model" if ordinary else "transformer"
    save_file({"first.weight": torch.zeros(4, 3)}, tmp_path / "base.safetensors")
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text(
        json.dumps({"r": 2, "lora_alpha": 2, "target_modules": ["first"], "peft_type": "LORA", "bias": "none"})
    )
    a, b = torch.ones(2, 3), torch.ones(4, 2)
    save_file(
        {
            f"base_model.model.{root_path}.first.lora_A.weight": a,
            f"base_model.model.{root_path}.first.lora_B.weight": b,
        },
        adapter / "adapter_model.safetensors",
    )

    def failing_writer(module, values):
        for _, value in values:
            module.first.weight.data.copy_(value)
        raise RuntimeError("injected declared-root writer failure")

    class Pipeline(nn.Module):
        def __init__(self):
            super().__init__()
            component = nn.Module()
            component.first = ReplicatedLinear(3, 4, bias=False, disable_tp=True, return_bias=False)
            if ordinary:
                self.policy = SimpleNamespace(model=component)
            else:
                self.transformer = component
            component.alias = component.first
            paths: str | tuple[str, ...] = root_path
            if registered_alias:
                self.registered = component
                paths = (root_path, "registered")
            declarations = [ComponentDecl("dit", "dit", paths)]
            declare_weights(
                component,
                sources=WeightSource(str(tmp_path), files=("base.safetensors",)),
                writer=failing_writer if fail_write else None,
            )
            if visible_suffix:
                self.probe = nn.Module()
                self.probe.first = ReplicatedLinear(3, 4, bias=False, disable_tp=True, return_bias=False)
                declarations.append(ComponentDecl("probe", "other", "probe"))
                declare_weights(self.probe, sources=WeightSource(str(tmp_path), files=("base.safetensors",)))
            declare_components(self, declarations)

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
    monkeypatch.setattr(loader, "_construct", Pipeline)
    manager = None
    try:
        model, catalog = loader.build_structure()
        component = model.policy.model if ordinary else model.transformer
        target = component.first
        original = target.base_layer
        parameter = original.weight
        assert component.alias is target
        assert catalog.wrapped_layers == (root_path + ".first",)
        if registered_alias:
            assert model.registered.first is target
        preflight = loader.preflight(catalog, None)
        storage = Storage(preflight.expected_manifest, {entry.name for entry in preflight.expected_manifest.entries})
        if fail_write:
            with pytest.raises(WriteError, match="injected declared-root writer failure"):
                loader.write(model, storage, Transaction(storage))
            loader.close()
            loader.close()
            assert component.first is target
            assert component.alias is target
            assert target.base_layer is original
            assert original.weight is parameter
            assert not storage.sealed
            if registered_alias:
                assert model.registered.first is target
            return
        loader.write(model, storage, Transaction(storage))
        assert component.first is original
        assert component.alias is original
        final = loader.finalize(model, storage)
        assert component.first is target
        assert component.alias is target
        assert target.base_layer is original
        assert original.weight is parameter
        assert final.live(root_path + ".first.weight")[0] is parameter
        assert {entry.name for entry in final.entries} == {entry.name for entry in preflight.expected_manifest.entries}
        assert root_path + ".alias.weight" in catalog.entries["dit"].tensors[0].aliases
        for slot in catalog.overlay_slots:
            catalog.bind_overlay_slot(slot.name, torch.zeros(slot.shape, dtype=slot.dtype))
        base = getattr(target, "base_layer", target)
        base._cpu_skip_gemm_dispatch = True
        base.quant_method.process_weights_after_loading(base)
        loader.close()
        manager = LoRAManager(model, torch.device("cpu"), torch.float32, max_cached_adapters=2, catalog=catalog)
        addresses = [(id(value), value.data_ptr()) for value in catalog.bound_overlay_slots.values()]
        manager.set_active_adapter(LoRARequest("adapter", 1, str(adapter)))
        x = torch.tensor([[1.0, 2.0, 3.0]])
        torch.testing.assert_close(target(x), (x @ a.T) @ b.T)
        from vllm_omni.diffusion.weight_management.components import weight_generation

        assert weight_generation(model) == 1
        manager.remove_adapter(1)
        assert weight_generation(model) == 2
        torch.testing.assert_close(target(x), torch.zeros(1, 4))
        assert addresses == [(id(value), value.data_ptr()) for value in catalog.bound_overlay_slots.values()]
    finally:
        if manager is not None:
            manager.close()
        loader.close()
        clear_process_weight_stack(owner=owner)
