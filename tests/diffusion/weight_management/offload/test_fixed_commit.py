# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Mixed real host backends and final AllGather layout admission."""

from dataclasses import replace

import pytest
import torch
from torch import nn

from tests.diffusion.weight_management.offload.conftest import FinalEntry, FinalManifest, registered_catalog, topology
from tests.diffusion.weight_management.offload.test_fixed_transaction import seal_shards
from vllm_omni.diffusion.weight_management.components import ComponentDecl, declare_components
from vllm_omni.diffusion.weight_management.errors import CommitError, LifecycleError
from vllm_omni.diffusion.weight_management.host.election import ElectionRecord, ElectionResources
from vllm_omni.diffusion.weight_management.host.layout import build_layout
from vllm_omni.diffusion.weight_management.host.shard_storage import ShardHostStorage
from vllm_omni.diffusion.weight_management.host.share import SharePlan, ShareSet
from vllm_omni.diffusion.weight_management.host.storage import CompositeHostStorage
from vllm_omni.diffusion.weight_management.host.sysapi import SysApi
from vllm_omni.diffusion.weight_management.interfaces import AllGatherGroup
from vllm_omni.diffusion.weight_management.loader.catalog import build_catalog
from vllm_omni.diffusion.weight_management.loader.manifest import expected_manifest
from vllm_omni.diffusion.weight_management.offload.plan import Transport
from vllm_omni.diffusion.weight_management.offload.planner import UnifiedOffloader
from vllm_omni.diffusion.weight_management.policy import HostPolicy, parse_policy_choice

pytest_plugins = ["tests.diffusion.weight_management.offload.test_fixed_transaction"]
pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def test_real_waiter_metadata_can_prepare_before_writer_connection(fixed_case):
    case = fixed_case
    layout = build_layout(case.plan.host_request(), expected_manifest(case.catalog))
    layout.bind_groups({})
    fingerprint = "0" * 32
    shared = ShareSet(fingerprint, b"\0fixed-transaction-test", "machine", (0,), 0)
    sharing = SharePlan(fingerprint, True, (shared,), (0,), (None,))
    election = ElectionRecord(0, "remote", fingerprint, 123, 0, True, 0, 2**40, layout.demand(), None)
    storage = CompositeHostStorage(
        case.ctx, layout, topology(), sharing, (election,), "expected", {}, "group", SysApi()
    )
    storage.adopt_resources(ElectionResources())
    tx = case.planner.prepare_materialization(case.model, case.plan, storage)
    with pytest.raises(LifecycleError, match="connected"):
        tx.target(next(iter(case.plan._tensors)))
    tx.abort()
    tx.abort()


def test_mixed_transports_share_only_their_own_ring_and_fixed_pools(fixed_case, monkeypatch):
    case = fixed_case
    model = nn.Module()
    model.dit = case.model.dit
    model.encoder = nn.Module()
    model.encoder.blocks = nn.ModuleList(nn.Linear(size, 1, bias=False) for size in (17, 90))
    declare_components(
        model,
        (
            ComponentDecl("dit", "dit", "dit", repeated_blocks=("blocks",)),
            ComponentDecl("encoder", "text_encoder", "encoder", repeated_blocks=("blocks",)),
        ),
    )
    case.model = model
    case.catalog = build_catalog(model)
    case.ctx = replace(case.ctx, rank=1, world_size=3)
    case.planner = UnifiedOffloader(case.ctx)
    document = parse_policy_choice(
        None,
        {
            "components": {
                "dit": {"mode": "layer", "weight_transfer": "allgather"},
                "text_encoder": {"mode": "layer"},
            }
        },
        host=HostPolicy(False, 0),
    )
    topo = replace(topology(), world_size=3, coordinates=topology().coordinates * 3)
    case.plan = case.planner.plan(case.catalog, topo, document)
    case.plan = replace(case.plan, _request=replace(case.plan.host_request(), staging_bytes=32))
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda value: 3)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda value: 1)
    groups = {"dit": (AllGatherGroup("dit", (0, 1, 2), object()),)}
    case.plan.bind_groups(groups)
    layout = build_layout(case.plan.host_request(), expected_manifest(case.catalog))
    layout.bind_groups(groups)
    sharing = SharePlan("0" * 32, False, (), (None,) * 3, (None,) * 3)
    elections = tuple(
        ElectionRecord(rank, "private", None, None, None, None, None, 2**40, layout.demand(), None) for rank in range(3)
    )
    storage = CompositeHostStorage(case.ctx, layout, topo, sharing, elections, "expected", {}, "group", SysApi())
    storage.adopt_resources(ElectionResources())
    tx = case.planner.prepare_materialization(model, case.plan, storage)
    storage.connect_writer()
    bindings, entries = {}, []
    for name, decl in case.plan._tensors.items():
        parameter = model.get_parameter(name)
        target = tx.target(name)
        target.copy_(parameter)
        parameter.data = target
        storage.note_written(name)
        bindings[name] = (parameter,)
        entries.append(
            FinalEntry(name, name.split(".")[0], decl.shape, decl.dtype, decl.stride, "host", name, decl.aliases)
        )
    manifest = FinalManifest(tuple(entries), bindings)
    storage.seal(manifest)
    runtime = tx.commit(manifest)
    resources = runtime._transfer
    local, gathered = resources.ring(Transport.RANK_LOCAL), resources.ring(Transport.ALLGATHER)
    assert local.buffer.data_ptr() != gathered.buffer.data_ptr()
    assert local.buffer.numel() == case.plan.rings[Transport.RANK_LOCAL].buffer_bytes
    assert gathered.buffer.numel() == case.plan.rings[Transport.ALLGATHER].buffer_bytes
    assert len([event for event, _ in case.events if event == "stream"]) == 3
    assert len([event for event, _ in case.events if event == "event"]) == 12
    for unit in case.plan.units.values():
        record = resources.record(unit.unit_id)
        assert record.buffer is None
        for position in record.positions:
            assert all(
                view.untyped_storage().data_ptr() == resources.ring(unit.transport).buffer.data_ptr()
                for view in position.values()
            )
    runtime.close()


@pytest.mark.parametrize("change", ["shrink", "dtype"])
def test_final_shard_relayout_rebuilds_or_rejects_slot_growth(shard_case, change):
    case = shard_case
    name = "dit.blocks.0.a" if change == "dtype" else "dit.blocks.2.weight"
    case.storage.close()
    case.catalog = registered_catalog(
        case.model, {"dit": replace(case.catalog.entries["dit"], finalize_replaced=(name,))}
    )
    document = parse_policy_choice(
        None, {"components": {"dit": {"mode": "layer", "weight_transfer": "allgather"}}}, host=HostPolicy(False, 0)
    )
    topo = replace(topology(), world_size=3, coordinates=topology().coordinates * 3)
    case.plan = case.planner.plan(case.catalog, topo, document)
    case.plan = replace(case.plan, _request=replace(case.plan.host_request(), staging_bytes=32))
    groups = {"dit": (AllGatherGroup("dit", (0, 1, 2), object()),)}
    case.plan.bind_groups(groups)
    layout = build_layout(case.plan.host_request(), expected_manifest(case.catalog))
    layout.bind_groups(groups)
    case.storage = ShardHostStorage(layout, SysApi())
    tx = case.planner.prepare_materialization(case.model, case.plan, case.storage)
    case.storage.connect_writer()
    bindings, entries = {}, []
    for key, decl in case.plan._tensors.items():
        parameter = case.model.get_parameter(key)
        target = tx.target(key)
        target.copy_(parameter)
        parameter.data = target
        case.storage.note_written(key)
        for alias in (key, *decl.aliases):
            bindings[alias] = (parameter,)
        entries.append(FinalEntry(key, "dit", decl.shape, decl.dtype, decl.stride, "host", key, decl.aliases))
    parameter = case.model.get_parameter(name)
    parameter.data = torch.ones((1, 70)) if change == "shrink" else torch.ones(1, dtype=torch.float16)
    manifest = FinalManifest(
        tuple(
            replace(entry, shape=tuple(parameter.shape), dtype=parameter.dtype, stride=tuple(parameter.stride()))
            if entry.name == name
            else entry
            for entry in entries
        ),
        bindings,
    )
    if change == "dtype":
        from vllm_omni.diffusion.weight_management.errors import FinalizeError

        with pytest.raises(FinalizeError):
            case.storage.seal(manifest)
        with pytest.raises(CommitError, match="shard-slot"):
            tx.commit(manifest)
        tx.abort()
    else:
        case.storage.seal(manifest)
        runtime = tx.commit(manifest)
        record = runtime._transfer.record(case.plan.placement(name).unit_id)
        assert record.positions[0][name].shape == (1, 70)
        assert record.groups[0].segment_bytes == case.storage.ranges(record.unit)[0].length
        assert record.sources[0].data_ptr() == case.storage.ranges(record.unit)[0].address
        assert record.assembled_views[0][0].numel() == record.groups[0].padded_bytes
        runtime.close()


def test_final_use_demand_growth_is_rejected_at_commit(module_tx):
    from tests.diffusion.weight_management.offload.test_module_transaction import Storage, write_and_seal

    case = module_tx
    name = "text.weight"
    case.catalog = registered_catalog(
        case.model,
        {
            key: replace(entry, finalize_replaced=(name,)) if key == "text" else entry
            for key, entry in case.catalog.entries.items()
        },
    )
    case.plan = case.planner.plan(
        case.catalog, topology(), parse_policy_choice("module", None, host=HostPolicy(False, 0))
    )
    case.plan = replace(case.plan, _request=replace(case.plan.host_request(), staging_bytes=32))
    case.plan.bind_groups({})
    case.storage = Storage(case.plan, case.model)
    tx = case.planner.prepare_materialization(case.model, case.plan, case.storage)
    manifest, _ = write_and_seal(case, tx)
    case.model.text.weight.data = torch.ones(2, 80)
    manifest = replace(
        manifest,
        entries=tuple(
            replace(entry, shape=(2, 80), stride=(80, 1)) if entry.name == name else entry for entry in manifest.entries
        ),
    )
    with pytest.raises(CommitError, match="use demand"):
        tx.commit(manifest)
    tx.abort()


def test_allgather_registration_covers_owned_segments_without_full_meta_sources(shard_case, monkeypatch):
    case = shard_case
    case.plan = replace(case.plan, pin_cpu_memory=True)
    case.plan.bind_groups({"dit": (AllGatherGroup("dit", (0, 1, 2), object()),)})
    calls: list[tuple[object, ...]] = []
    case.platform.host_registration_support = lambda: (True, True)
    case.platform.register_host_range = lambda address, length, **kwargs: calls.append(("register", address, length))
    case.platform.host_range_is_pinned = lambda address: True
    case.platform.unregister_host_range = lambda address: calls.append(("unregister", address))
    tx = case.planner.prepare_materialization(case.model, case.plan, case.storage)
    manifest = seal_shards(case, tx)
    assert any(tensor.is_meta for references in manifest.bindings.values() for tensor in references)
    runtime = tx.commit(manifest)
    assert runtime._transfer.registered_units == frozenset(case.plan.units)
    assert not runtime._transfer._staging
    registered = len([call for call in calls if call[0] == "register"])
    assert registered > 0
    runtime.close()
    assert len([call for call in calls if call[0] == "unregister"]) == registered


def test_order_tensors_are_admitted_as_permanent_extra_bytes(shard_case):
    from vllm_omni.diffusion.weight_management.errors import DeviceCapacityError

    case = shard_case
    demand = case.plan.device_demand
    extra = 8 * sum(unit.transport is Transport.ALLGATHER for unit in case.plan.units.values())
    required = (
        demand.resident_bytes
        + demand.overlay_bytes
        + demand.ring_bytes
        + demand.shard_slot_bytes
        + max(demand.write_transient_bytes, demand.service_use_bytes)
        + extra
    )
    case.platform.get_free_memory = lambda device: required - 1
    with pytest.raises(DeviceCapacityError, match=f"permanent_extra={extra}"):
        case.planner.prepare_materialization(case.model, case.plan, case.storage)
    case.platform.get_free_memory = lambda device: required
    case.planner.prepare_materialization(case.model, case.plan, case.storage).abort()


def test_sole_streaming_unit_reuses_its_single_ring_extent(fixed_case):
    case = fixed_case
    model = nn.Module()
    model.dit = nn.Module()
    model.dit.blocks = nn.ModuleList((nn.Linear(80, 1, bias=False),))
    declare_components(model, (ComponentDecl("dit", "dit", "dit", repeated_blocks=("blocks",)),))
    case.model = model
    case.catalog = build_catalog(model)
    document = parse_policy_choice(None, {"components": {"dit": {"mode": "layer"}}}, host=HostPolicy(False, 0))
    case.plan = case.planner.plan(case.catalog, topology(), document)
    case.plan = replace(case.plan, _request=replace(case.plan.host_request(), staging_bytes=32))
    case.plan.bind_groups({})
    from tests.diffusion.weight_management.offload.test_fixed_transaction import seal
    from tests.diffusion.weight_management.offload.test_module_transaction import Storage

    case.storage = Storage(case.plan, model)
    tx = case.planner.prepare_materialization(model, case.plan, case.storage)
    runtime = tx.commit(seal(case, tx))
    record = runtime._transfer.record(next(iter(case.plan.units)))
    buffer = runtime._transfer.ring(Transport.RANK_LOCAL).buffer
    assert buffer.numel() == record.unit.device_bytes
    assert next(iter(record.positions[0].values())).data_ptr() == next(iter(record.positions[1].values())).data_ptr()
    runtime.close()


def test_binding_failure_keeps_residency_unpublished_until_abort(module_tx, monkeypatch):
    from tests.diffusion.weight_management.offload.test_module_transaction import write_and_seal
    from vllm_omni.diffusion.weight_management.offload.transfer import UnitTransfer

    case = module_tx
    tx = case.planner.prepare_materialization(case.model, case.plan, case.storage)
    manifest, _ = write_and_seal(case, tx)

    def fail(*args):
        raise ValueError("injected final record binding failure")

    monkeypatch.setattr(UnitTransfer, "bind", fail)
    with pytest.raises(CommitError):
        tx.commit(manifest)
    assert all(entry.fully_resident is None for entry in case.catalog.entries.values())
    assert case.storage.close_count == 0
    tx.abort()
    assert case.storage.close_count == 1


@pytest.mark.parametrize("fixture_name", ["fixed_case", "shard_case"])
@pytest.mark.parametrize("position", [0, 1])
def test_copy_into_enqueues_exact_ring_or_owned_shard_bytes_without_binding(request, fixture_name, position):
    from contextlib import contextmanager

    from tests.diffusion.weight_management.offload.test_fixed_transaction import seal, seal_shards

    case = request.getfixturevalue(fixture_name)
    tx = case.planner.prepare_materialization(case.model, case.plan, case.storage)
    runtime = tx.commit(seal_shards(case, tx) if fixture_name == "shard_case" else seal(case, tx))
    resources = runtime._transfer
    record = resources.record(next(iter(case.plan.units)))
    ring = resources.ring(record.unit.transport)
    destination = (
        resources.shard_slots[0].buffer
        if fixture_name == "shard_case"
        else ring.buffer.narrow(
            0, 0 if position == 0 else ring.buffer.numel() - record.unit.device_bytes, record.unit.device_bytes
        )
    )
    address = destination.data_ptr()
    entered = []

    @contextmanager
    def stream_context(stream):
        entered.append(stream)
        yield
        entered.append("done")

    case.platform.stream = stream_context
    resources.copy_into(record.unit.unit_id, destination, stream=ring.copy_stream)
    assert entered == [ring.copy_stream, "done"] and destination.data_ptr() == address
    if fixture_name == "shard_case":
        for source, group in zip(record.sources, (group for group in record.groups if group.segment_bytes)):
            assert torch.equal(destination[group.slot_offset : group.slot_offset + group.segment_bytes], source)
    else:
        for source, (extent, _) in zip(record.sources, record.layout):
            assert torch.equal(record.positions[position][extent.name], source)
    assert all(parameter.numel() == 0 for parameter in case.model.parameters())
    runtime.close()


@pytest.mark.parametrize("destination", ["dtype", "short", "shape", "device"])
def test_copy_into_rejects_invalid_destinations_before_copying(fixed_case, monkeypatch, destination):
    from tests.diffusion.weight_management.offload.test_fixed_transaction import seal
    from vllm_omni.diffusion.weight_management.errors import RuntimeFault

    case = fixed_case
    tx = case.planner.prepare_materialization(case.model, case.plan, case.storage)
    runtime = tx.commit(seal(case, tx))
    unit_id = next(iter(case.plan.units))
    buffers = {
        "dtype": torch.empty(1024),
        "short": torch.empty(0, dtype=torch.uint8),
        "shape": torch.empty(2, 1024, dtype=torch.uint8),
        "device": torch.empty(1024, dtype=torch.uint8, device="meta"),
    }

    def forbidden_copy(*args, **kwargs):
        pytest.fail("invalid destination reached a payload copy")

    monkeypatch.setattr(torch.Tensor, "copy_", forbidden_copy)
    with pytest.raises(RuntimeFault, match="destination"):
        runtime._transfer.copy_into(unit_id, buffers[destination])
    runtime.close()
