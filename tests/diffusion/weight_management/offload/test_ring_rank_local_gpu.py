# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Real CUDA ring copies, queued forwards and bounded steady allocator use."""

from dataclasses import replace

import pytest
import torch
from torch import nn

from tests.diffusion.weight_management.fakes import make_startup_context
from tests.diffusion.weight_management.offload.conftest import FinalEntry, FinalManifest, topology
from tests.helpers.mark import hardware_marks
from vllm_omni.diffusion.weight_management.components import ComponentDecl, declare_components
from vllm_omni.diffusion.weight_management.host.layout import build_layout
from vllm_omni.diffusion.weight_management.host.local_storage import PrivateHostStorage
from vllm_omni.diffusion.weight_management.loader.catalog import build_catalog
from vllm_omni.diffusion.weight_management.loader.manifest import expected_manifest
from vllm_omni.diffusion.weight_management.offload.plan import Transport
from vllm_omni.diffusion.weight_management.offload.planner import UnifiedOffloader
from vllm_omni.diffusion.weight_management.policy import HostPolicy, parse_policy_choice
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, *hardware_marks(res={"cuda": "L4"}, num_cards=1)]


@pytest.mark.parametrize("pin", [False, True], ids=["synchronous-pageable", "asynchronous-pinned"])
def test_real_ring_queued_forwards_sleep_and_steady_memory(pin):
    """Pinned staging exercises separate-stream readiness; pageable copies cover fallback."""
    if not current_omni_platform.is_cuda() or current_omni_platform.get_device_count() < 1:
        pytest.skip("requires an allocated CUDA device")
    device = current_omni_platform.get_torch_device(0)
    model = nn.Module()
    model.dit = nn.Module()
    sizes = (512, 768, 1024)
    model.dit.blocks = nn.ModuleList(nn.Linear(size, size, bias=False) for size in sizes)
    with torch.no_grad():
        for index, block in enumerate(model.dit.blocks):
            block.weight.fill_(index + 1)
    declare_components(model, (ComponentDecl("dit", "dit", "dit", repeated_blocks=("blocks",)),))
    catalog = build_catalog(model)
    ctx = replace(make_startup_context(), device=device)
    ctx.od_config.model_class_name = "MiniMaxH3Pipeline"
    planner = UnifiedOffloader(ctx)
    plan = planner.plan(catalog, topology(), parse_policy_choice("layerwise", None, host=HostPolicy(pin, 1)))
    plan = replace(plan, _request=replace(plan.host_request(), staging_bytes=2 * 1024**2))
    plan.bind_groups({})
    layout = build_layout(plan.host_request(), expected_manifest(catalog))
    layout.bind_groups({})
    storage = PrivateHostStorage(layout)
    try:
        transaction = planner.prepare_materialization(model, plan, storage)
    except BaseException:
        storage.close()
        raise
    runtime = None
    target = None
    try:
        storage.connect_writer()
        entries, bindings = [], {}
        for name, declaration in plan._tensors.items():
            tensor = model.get_parameter(name)
            target = transaction.target(name)
            target.copy_(tensor)
            tensor.data = target
            storage.note_written(name)
            bindings[name] = (tensor,)
            entries.append(
                FinalEntry(name, "dit", declaration.shape, declaration.dtype, declaration.stride, "host", name, ())
            )
        target = None
        manifest = FinalManifest(tuple(entries), bindings)
        storage.seal(manifest)
        runtime = transaction.commit(manifest)
        transfer = runtime._transfer
        assert not transfer.registered_units
        assert all(stage.buffer.is_pinned() == pin for stage in transfer._staging)
        resources = transfer.ring(Transport.RANK_LOCAL)
        assert resources.copy_stream != current_omni_platform.current_stream()
        backing = resources.buffer
        address = backing.data_ptr()
        assert backing.numel() == sum(sorted((unit.device_bytes for unit in plan.units.values()), reverse=True)[:2])
        inputs = tuple(torch.ones(1, size, device=device) for size in sizes)
        order = (0, 2, 1, 1, 0, 2, 0, 1)

        def wave():
            """Queue a whole miss-heavy wave before any device-to-host result check."""
            with runtime.execution(), runtime.grad_mode():
                outputs = [model.dit.blocks[index](inputs[index]) for index in order]
            for index, output in zip(order, outputs):
                expected = torch.full((1, sizes[index]), sizes[index] * (index + 1), dtype=torch.float32)
                assert torch.equal(output.cpu(), expected)
            current_omni_platform.synchronize()

        wave()
        wave()
        baseline = torch.accelerator.memory_allocated(device)
        torch.accelerator.reset_peak_memory_stats(device)
        for _ in range(20):
            wave()
            assert torch.accelerator.memory_allocated(device) == baseline
            assert all(transfer.record(key).buffer is None for key in plan.units)
        assert torch.accelerator.max_memory_allocated(device) - baseline <= 512 * 1024
        runtime.before_sleep()
        assert all(block.weight.numel() == 0 for block in model.dit.blocks)
        assert backing.data_ptr() == address
        runtime.after_wake()
        wave()
        assert backing.data_ptr() == address
        with pytest.raises(ValueError, match="injected forward"):
            with runtime.execution(), runtime.grad_mode():
                model.dit.blocks[0](inputs[0])
                raise ValueError("injected forward")
        assert all(block.weight.numel() == 0 for block in model.dit.blocks)
        wave()
    finally:
        target = None
        if runtime is not None:
            runtime.close()
        transaction.abort()
