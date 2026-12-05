# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""L2 resident commit and sleep/wake with the worker's native CuMem pools."""

import gc
import weakref
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from tests.diffusion.weight_management.fakes import make_startup_context
from tests.diffusion.weight_management.offload.conftest import Storage, manifest_for, topology
from tests.helpers.mark import hardware_marks
from vllm_omni.diffusion.data import CuMemTag, OmniDiffusionConfig
from vllm_omni.diffusion.weight_management.components import ComponentDecl, OverlaySlotDecl, declare_components
from vllm_omni.diffusion.weight_management.errors import RuntimeFault
from vllm_omni.diffusion.weight_management.loader.catalog import build_catalog
from vllm_omni.diffusion.weight_management.offload import create_offloader
from vllm_omni.diffusion.worker.diffusion_worker import DiffusionWorker, _get_mem_allocator_instance
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, *hardware_marks(res={"cuda": "L4"}, num_cards=1)]


def _exercise_native_resident(worker):
    pools = worker._build_unified_memory_pools()
    ctx = replace(make_startup_context(), device=worker.device, memory_pools=pools, od_config=worker.od_config)
    model = nn.Module()
    model.component = nn.Module()
    with pools.weights():
        model.component.weight = nn.Parameter(torch.arange(1, 17, device=worker.device, dtype=torch.float32))
    original = torch.arange(41, 45, device=worker.device, dtype=torch.float32)
    original_pointer, original_ref = original.data_ptr(), weakref.ref(original)
    model.component.register_buffer("scratch", original, persistent=False)
    model.component.register_buffer("scratch_alias", original, persistent=False)
    del original
    declare_components(model, (ComponentDecl("resident", "dit", "component"),))
    catalog = build_catalog(model, overlay_slots=(OverlaySlotDecl("overlay", "component", (2, 2), torch.float32),))
    offloader = create_offloader(ctx)
    plan = offloader.plan(catalog, topology(), None)
    plan.bind_groups({})
    storage = Storage()
    transaction = offloader.prepare_materialization(model, plan, storage)
    assert original_ref() is None
    assert model.component.scratch is model.component.scratch_alias
    assert model.component.scratch.data_ptr() != original_pointer
    manifest = manifest_for(model, catalog)
    storage.seal(manifest)
    runtime = transaction.commit(manifest)
    try:
        assert torch.equal(model.component.weight.cpu(), torch.arange(1, 17, dtype=torch.float32))
        assert torch.equal(model.component.scratch.cpu(), torch.arange(41, 45, dtype=torch.float32))
        overlay = catalog.bound_overlay_slots["overlay"]
        assert torch.count_nonzero(overlay).item() == 0
        overlay.fill_(73)
        managed = (model.component.weight, model.component.scratch, overlay)
        allocator = _get_mem_allocator_instance()
        for tensor in managed:
            allocations = [
                data
                for pointer, data in allocator.pointer_to_data.items()
                if pointer <= tensor.data_ptr() < pointer + data.handle[1]
            ]
            assert len(allocations) == 1 and allocations[0].tag == CuMemTag.WEIGHTS.value
        snapshots = tuple((tensor.data_ptr(), tensor.cpu().clone()) for tensor in managed)
        with pytest.raises(RuntimeFault, match="dtype"):
            model.component.half()
        assert model.component.to(worker.device) is model.component
        assert model.component.to_empty(device=worker.device) is model.component
        with runtime.execution(), runtime.grad_mode():
            assert torch.is_inference_mode_enabled()
        worker.model_runner = SimpleNamespace(pipeline=model, weight_stack=SimpleNamespace(runtime=runtime))
        assert worker.sleep(level=1) > 0
        with pytest.raises(RuntimeFault, match="asleep"):
            with runtime.execution():
                pass
        worker.wake_up(tags=[CuMemTag.WEIGHTS.value])
        for tensor, (pointer, content) in zip(managed, snapshots):
            assert tensor.data_ptr() == pointer and torch.equal(tensor.cpu(), content)
        with runtime.execution():
            pass
    finally:
        runtime.close()
        transaction.abort()
        worker.model_runner = None
    assert storage.close_count == 1
    assert all("_apply" not in module.__dict__ for module in model.component.modules())


def test_native_resident_commit_guards_buffers_overlays_and_sleep():
    if not current_omni_platform.is_cuda() or current_omni_platform.get_device_count() < 1:
        pytest.skip("requires an allocated CUDA device")
    worker = object.__new__(DiffusionWorker)
    worker.rank = 0
    worker.device = current_omni_platform.get_torch_device(0)
    worker.od_config = OmniDiffusionConfig(weight_backend="unified", enable_sleep_mode=True)
    worker._owns_sleep_pool = False
    worker._sleep_saved_buffers = {}
    worker._shutdown_complete = False
    worker.model_runner = None
    worker.lora_manager = None
    worker.weight_transfer_engine = None
    worker.profiler = None
    try:
        _exercise_native_resident(worker)
    finally:
        gc.collect()
        worker.shutdown()
    assert _get_mem_allocator_instance().get_current_usage() == 0
