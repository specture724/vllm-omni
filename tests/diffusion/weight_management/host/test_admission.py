# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Private admission accounts every colocated rank before allocating host memory."""

from dataclasses import replace
from multiprocessing.reduction import ForkingPickler
from types import SimpleNamespace

import pytest

from tests.diffusion.weight_management.fakes import make_startup_context
from tests.diffusion.weight_management.host.test_layout import Entry, request
from tests.diffusion.weight_management.host.test_local_storage import final_manifest
from vllm_omni.diffusion.weight_management.errors import HostCapacityError, LifecycleError
from vllm_omni.diffusion.weight_management.host import HostWeightManagerImpl
from vllm_omni.diffusion.weight_management.host.admission import admit_private
from vllm_omni.diffusion.weight_management.host.election import Election, ElectionRecord, SharePlan
from vllm_omni.diffusion.weight_management.host.layout import HostDemand
from vllm_omni.diffusion.weight_management.host.record import LocalRecord
from vllm_omni.diffusion.weight_management.interfaces import Elections, RankFingerprints, Topology

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def topology(*available):
    records = tuple(
        LocalRecord(rank, 123, "host", "machine", None, (), value, "fixture") for rank, value in enumerate(available)
    )
    return Topology("a" * 32, False, 0, len(records), records, ())


def election(rank, *, local=100, staging=10, transient=30, available=1000):
    return ElectionRecord(
        rank,
        "private",
        None,
        None,
        None,
        None,
        None,
        available,
        HostDemand(local, 0, 0, staging, transient),
        "basic private profile",
    )


def test_private_admission_sums_ranks_and_uses_minimum_fresh_observation():
    topo = topology(1000, 1000)
    records = (election(0), election(1))
    admit_private(topo, records)
    with pytest.raises(HostCapacityError, match="demand=280"):
        admit_private(topo, (election(0, available=279), records[1]))
    with pytest.raises(HostCapacityError, match="available=279"):
        admit_private(topology(279, 1000), records)
    admit_private(topology(280, 1000), records)


def test_private_admission_groups_different_machines_and_handles_missing_observations(caplog):
    topo = topology(150, 150)
    topo = replace(topo, records=(topo.records[0], replace(topo.records[1], machine="other")))
    admit_private(topo, (election(0), election(1)))
    admit_private(topology(None), (election(0, available=None),))
    assert "skipping private admission" in caplog.text


def test_missing_duplicate_or_unordered_election_records_fail():
    topo = topology(1000, 1000)
    for records in [(), (election(1), election(0)), (election(0), election(0))]:
        with pytest.raises(HostCapacityError):
            admit_private(topo, records)


def test_private_plan_and_election_are_picklable_and_resource_free():
    plan = SharePlan("a" * 32, False, (), (None,), ("private profile",))
    assert plan.set_for(0) is None
    decision = Election(election(0))
    assert ForkingPickler.loads(ForkingPickler.dumps(decision.record())) == decision.record()
    assert ForkingPickler.loads(ForkingPickler.dumps(plan)) == plan
    decision.close()
    decision.close()


@pytest.mark.parametrize("nonempty", [True, False])
def test_real_manager_private_startup_contract_and_cleanup(nonempty, monkeypatch):
    manager = HostWeightManagerImpl(make_startup_context())
    topo = topology(2 * 1024**3)
    req = (
        request("encoder.a")
        if nonempty
        else SimpleNamespace(units=(), sharded={}, staging_bytes=0, transient_bytes=0, shapes_final=True)
    )
    entries = (Entry("encoder.a"),) if nonempty else ()
    expected = SimpleNamespace(entries=entries, digest=lambda names: "digest")
    host_layout = manager.layout(SimpleNamespace(host_request=lambda: req), expected)
    host_layout.bind_groups({})
    plan = manager.share_plan(topo, (RankFingerprints(0, {}, host_layout.plan_fingerprint, {}),))
    monkeypatch.setattr(manager, "local_record", lambda: topo.records[0])
    elected = manager.elect(plan)
    decisions = Elections(elected, (elected.record(),))
    with pytest.raises(LifecycleError, match="admission"):
        manager.allocate(host_layout, plan, decisions)
    manager.admit(topo, plan, decisions, host_layout)
    storage = manager.allocate(host_layout, plan, decisions)
    storage.connect_writer()
    tensors = {}
    for entry in entries:
        tensor = storage.view(entry.name)
        tensor.fill_(3)
        tensors[entry.name] = tensor
        storage.note_written(entry.name)
    storage.seal(final_manifest(entries, tensors))
    if nonempty:
        assert storage.ranges(SimpleNamespace(tensors=("encoder.a",)))[0].length == 24
        assert tensors["encoder.a"].tolist() == [[3, 3, 3], [3, 3, 3]]
    with pytest.raises(LifecycleError):
        manager.allocate(host_layout, plan, decisions)
    with pytest.raises(LifecycleError):
        manager.admit(topo, plan, decisions, host_layout)
    storage.close()
    storage.close()
