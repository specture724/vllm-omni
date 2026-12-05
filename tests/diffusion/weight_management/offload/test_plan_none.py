# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Resident plans preserve catalog ownership without discovery or allocation."""

from dataclasses import FrozenInstanceError, replace
from multiprocessing.reduction import ForkingPickler

import pytest
import torch

from tests.diffusion.weight_management.offload.conftest import topology
from vllm_omni.diffusion.weight_management.components import ComponentCatalog, OverlaySlotDecl, TransientNeed
from vllm_omni.diffusion.weight_management.errors import LifecycleError, PlanningError, StackUnavailableError
from vllm_omni.diffusion.weight_management.group import Point1Payload
from vllm_omni.diffusion.weight_management.interfaces import RankFingerprints
from vllm_omni.diffusion.weight_management.offload import HOOK_NAMES, Unit
from vllm_omni.diffusion.weight_management.offload.plan import UnitKind

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def test_none_is_pure_empty_plan_with_immutable_alias_placements(resident, monkeypatch):
    r = resident
    entry = r.catalog.entries["body"]
    tensor = replace(entry.tensors[0], aliases=("another.weight",))
    catalog = ComponentCatalog({"body": replace(entry, tensors=(tensor,))}, ("body",))

    def forbidden(*args, **kwargs):
        pytest.fail("planning allocated, queried telemetry, or discovered blocks")

    monkeypatch.setattr(r.platform, "empty_cache", forbidden)
    monkeypatch.setattr(r.platform, "get_free_memory", forbidden)
    monkeypatch.setattr(catalog, "set_discovered_blocks", forbidden)
    monkeypatch.setattr(torch, "empty", forbidden)
    plan = r.offloader.plan(catalog, topology(), None)
    assert plan.placement(tensor.name) is plan.placement("another.weight")
    assert plan.placement(tensor.name).residency == "device"
    assert not plan.units and not plan.rings and not plan.triggers and not plan.yielders
    assert not plan.collective_signature() and not plan.unmatched_policy_keys() and not plan.sharded_tensor_names()
    assert plan.describe() == plan.registration_order == ()
    assert plan.pin_cpu_memory and plan.registration_limit_bytes == 0
    assert plan.cold_start("body") is None
    assert plan.components["body"].fully_resident
    assert not plan.components["body"].selected and plan.components["body"].discovered_blocks == ()
    with pytest.raises(TypeError):
        plan.components["wrong"] = plan.components["body"]
    with pytest.raises((FrozenInstanceError, AttributeError)):
        plan.pin_cpu_memory = False
    plan.bind_groups({})
    with pytest.raises(LifecycleError):
        plan.bind_groups({})
    for lookup in (plan.placement, plan.cold_start):
        with pytest.raises(LifecycleError):
            lookup("missing")
    assert set(HOOK_NAMES) == {"_weight_stack_ring", "_weight_stack_use", "_weight_stack_trigger"}
    assert Unit is not None and len(UnitKind) == 5


def test_spans_aliases_hsdp_overlays_and_transients(resident):
    r = resident
    entry = r.catalog.entries["body"]
    tensor = entry.tensors[0]
    tensors = (
        replace(tensor, name="strided", shape=(2, 3), stride=(8, 2), aliases=("alias",)),
        replace(tensor, name="scalar", shape=(), stride=(), aliases=()),
        replace(tensor, name="empty", shape=(0, 4), stride=(4, 1), aliases=()),
    )
    hsdp = replace(
        entry,
        decl=replace(entry.decl, name="shard"),
        hsdp_managed=True,
        tensors=(replace(tensor, name="sharded", shape=(8,), stride=(1,), aliases=()),),
    )
    catalog = ComponentCatalog(
        {"body": replace(entry, tensors=tensors, shapes_final=False), "shard": hsdp},
        ("body", "shard"),
        overlay_slots=(OverlaySlotDecl("slot", "body.0", (2, 3), torch.float32),),
        write_transient=TransientNeed(17, 23),
    )
    plan = r.offloader.plan(catalog, topology(fs=4), None)
    assert plan.device_demand.resident_bytes == 13 * 4 + 4 + 8
    assert plan.device_demand.overlay_bytes == 24
    assert plan.device_demand.write_transient_bytes == 40
    assert plan.placement("sharded").residency == "hsdp"
    assert not plan.components["shard"].fully_resident
    request = plan.host_request()
    assert request.units == () and not request.sharded and request.staging_bytes == 0
    assert request.transient_bytes == 23 and not request.shapes_final
    with pytest.raises(TypeError):
        request.sharded["wrong"] = object()


def test_incomplete_catalog_and_future_features_fail_explicitly(resident):
    r = resident
    catalog = ComponentCatalog({}, (), ownership_violations=("missing ownership",), dtype_violations=("wrong dtype",))
    with pytest.raises(PlanningError, match="missing ownership[\\s\\S]*wrong dtype"):
        r.offloader.plan(catalog, topology(), None)
    with pytest.raises(StackUnavailableError, match="04-3"):
        r.offloader.plan(r.catalog, topology(), object())
    with pytest.raises(StackUnavailableError, match="04-8"):
        r.offloader.setup_compile(r.model, r.catalog, object())


def test_actual_plan_signature_survives_point1_transport_serialization(resident):
    plan = resident.plan
    signature = plan.collective_signature()
    fingerprints = RankFingerprints(0, {"body": "content"}, "host-layout", signature)
    payload = Point1Payload(fingerprints, frozenset(), plan.unmatched_policy_keys())
    restored = ForkingPickler.loads(ForkingPickler.dumps(payload))
    assert restored == payload and restored.fingerprints.collective == {}
    signature["detached"] = "caller mutation"
    assert plan.collective_signature() == {}
