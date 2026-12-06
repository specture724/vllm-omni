# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from benchmarks.host_weight_runtime.h3_sharing import host as host_tools
from benchmarks.host_weight_runtime.h3_sharing import observer, summary
from benchmarks.host_weight_runtime.h3_sharing import trial as benchmark
from tests.diffusion.weight_management.fakes import make_startup_context
from tests.diffusion.weight_management.host.test_layout import Entry, request
from tests.diffusion.weight_management.host.test_local_storage import final_manifest
from tests.diffusion.weight_management.host.test_record import host as _host
from tests.diffusion.weight_management.offload.test_fixed_transaction import fixed_case as _fixed_case
from tests.diffusion.weight_management.offload.test_module_runtime import module_runtime as _module_runtime
from vllm_omni.diffusion.weight_management.host import HostWeightManagerImpl
from vllm_omni.diffusion.weight_management.host.local_storage import PrivateHostStorage
from vllm_omni.diffusion.weight_management.host.record import read_local_record
from vllm_omni.diffusion.weight_management.host.sysapi import SysApi
from vllm_omni.diffusion.weight_management.interfaces import Elections, RankFingerprints, Topology
from vllm_omni.diffusion.weight_management.loader import ExpectedManifest

host = _host
module_runtime = _module_runtime
fixed_case = _fixed_case
pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def test_memory_stat_sampler_keeps_file_and_shmem_separate(tmp_path):
    (tmp_path / "memory.stat").write_text("anon 11\nfile 31\nshmem 13\nkernel 7\n")
    assert benchmark.sample_memory_stat(tmp_path) == dict(
        anon=11, file=31, shmem=13, kernel=7, file_without_shmem=18, anon_plus_shmem=24
    )
    actual = benchmark.sample_memory_stat(Path("/sys/fs/cgroup"))
    assert actual["file_without_shmem"] == actual["file"] - actual["shmem"]
    assert actual["anon_plus_shmem"] == actual["anon"] + actual["shmem"]
    assert all(actual[key] >= 0 for key in ("anon", "file", "shmem", "file_without_shmem"))


def test_checkpoint_prewarm_is_bounded_and_reports_real_identity(tmp_path, monkeypatch):
    path = tmp_path / "checkpoint"
    path.write_bytes(b"abcdefghij")
    reads = []
    original = benchmark.os.pread

    def pread(fd, count, offset):
        reads.append((count, offset))
        return original(fd, count, offset)

    monkeypatch.setattr(benchmark.os, "pread", pread)
    (result,) = benchmark.prewarm_checkpoint([path], chunk_bytes=4)
    assert reads == [(4, 0), (4, 4), (2, 8)]
    assert result["read_bytes"] == result["size"] == 10
    assert (result["device"], result["inode"]) == (path.stat().st_dev, path.stat().st_ino)
    assert result["resolved_path"] == str(path.resolve())


def test_private_capability_control_keeps_capacity_and_uses_real_storage(host, monkeypatch):
    _, api, _, _, _ = host
    before = read_local_record(0, api)
    assert before.local_key is not None
    fixture_probe = api.probe_memfd
    del api.probe_memfd
    original = SysApi.probe_memfd
    benchmark.private_control()
    try:
        after = read_local_record(0, api)
        assert after.local_key is None and after.available_bytes == before.available_bytes
        assert after.memory_source == before.memory_source
        assert benchmark.PRIVATE_REASON in ";".join(after.unreadable)
        manager = HostWeightManagerImpl(make_startup_context(), sysapi=api)
        layout = manager.layout(
            SimpleNamespace(host_request=lambda: request("encoder.a")), ExpectedManifest(1, (Entry("encoder.a"),))
        )
        layout.bind_groups({})
        topo = Topology("a" * 32, True, 0, 1, (after,), ())
        plan = manager.share_plan(topo, (RankFingerprints(0, {}, layout.plan_fingerprint, {}),))
        assert not plan.sets and benchmark.PRIVATE_REASON in plan.private_reasons[0]
        election = manager.elect(plan)
        decisions = Elections(election, (election.record(),))
        from dataclasses import replace

        topo = replace(topo, records=(replace(after, available_bytes=2**30),))
        decisions = Elections(election, (replace(election.record(), available_bytes=2**30),))
        manager.admit(topo, plan, decisions, layout)
        storage = manager.allocate(layout, plan, decisions)
        assert type(storage) is PrivateHostStorage
        storage.connect_writer()
        tensor = storage.view("encoder.a")
        tensor.fill_(7)
        storage.note_written("encoder.a")
        storage.seal(final_manifest((Entry("encoder.a"),), {"encoder.a": tensor}))
        assert tensor.tolist() == [[7, 7, 7], [7, 7, 7]]
        storage.close()
    finally:
        SysApi.probe_memfd = original
        api.probe_memfd = fixture_probe


def test_real_runtime_unit_entry_copies_and_releases(module_runtime):
    case = module_runtime
    assert not benchmark.unit_available(case.runtime, "dit/module")
    with case.runtime.execution(), case.runtime.grad_mode():
        case.runtime.enter_unit("dit/module", "audit_transfer_probe")
        assert benchmark.unit_available(case.runtime, "dit/module")
        case.runtime.exit_unit("dit/module")
    assert torch.equal(case.model.dit.weight, case.values["dit.weight"])
    transfer = case.runtime._transfer
    state = transfer._units["dit/module"]
    assert state.views and transfer.resident("dit/module")
    assert benchmark.validate_destination(state, transfer._bindings) == sum(e.nbytes for e, _ in state.layout)
    case.runtime._transfer.release("dit/module")
    assert case.model.dit.weight.numel() == 0
    case.runtime.close()


def test_full_payload_validation_catches_old_sample_blind_spot(monkeypatch):
    size = benchmark.VALIDATION_CHUNK_BYTES + 257
    source = torch.arange(size, dtype=torch.uint8)
    destination = source.clone()
    extent = SimpleNamespace(name="weight", nbytes=size, dtype=source.dtype, shape=source.shape, stride=source.stride())
    state = SimpleNamespace(layout=((extent, 0),), views={"weight": destination})
    bindings = {"weight": SimpleNamespace(source=source)}
    cpu_sizes = []
    original = torch.Tensor.cpu

    def cpu(tensor, *args, **kwargs):
        cpu_sizes.append(tensor.numel() * tensor.element_size())
        return original(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "cpu", cpu)
    assert benchmark.validate_destination(state, bindings) == size
    assert cpu_sizes == [benchmark.VALIDATION_CHUNK_BYTES, 257]
    destination[12345] ^= 1
    for start in (0, size // 2 - 32, size - 64):
        assert torch.equal(source[start : start + 64], destination[start : start + 64])
    with pytest.raises(AssertionError, match="weight"):
        benchmark.validate_destination(state, bindings)
    assert max(cpu_sizes) <= benchmark.VALIDATION_CHUNK_BYTES


def test_full_payload_validation_dense_noncontiguous_and_gap_rejection():
    for source in (
        torch.arange(35, dtype=torch.float32).reshape(5, 7),
        torch.arange(35, dtype=torch.float32).reshape(5, 7).t(),
    ):
        destination = torch.empty_strided(source.shape, source.stride(), dtype=source.dtype)
        destination.copy_(source)
        nbytes = source.numel() * source.element_size()
        extent = SimpleNamespace(
            name="weight", nbytes=nbytes, dtype=source.dtype, shape=source.shape, stride=source.stride()
        )
        state = SimpleNamespace(layout=((extent, 64),), views={"weight": destination})
        assert benchmark.validate_destination(state, {"weight": SimpleNamespace(source=source)}, 17) == nbytes
    source = torch.arange(20, dtype=torch.float32)[::2]
    extent = SimpleNamespace(name="gapped", nbytes=76, dtype=source.dtype, shape=source.shape, stride=source.stride())
    state = SimpleNamespace(layout=((extent, 0),), views={"gapped": source})
    with pytest.raises(AssertionError, match="non-dense payload"):
        benchmark.validate_destination(state, {"gapped": SimpleNamespace(source=source)})


def test_write_notifications_separate_owned_and_meta_and_prove_disjointness():
    layout = SimpleNamespace(local_files=[SimpleNamespace(tensors=[SimpleNamespace(name=n) for n in ("a", "b")])])
    ranks = []
    for owned in ({"a"}, {"b"}):
        storage = SimpleNamespace(_owned=owned, _written=set())
        storage.view = lambda name, owned=owned: SimpleNamespace(is_meta=name not in owned)
        storage.note_written = storage._written.add
        work: dict[str, int] = {}
        proof = benchmark.observe_host_writes(storage, layout, work, True)
        with pytest.raises(AssertionError):
            proof()
        storage.note_written("a")
        storage.note_written("b")
        assert work == dict(
            host_write_notifications=2,
            owned_write_notifications=1,
            host_tensors_written=1,
            host_meta_noop_notifications=1,
            shard_notifications=0,
        )
        ranks.append({"host_write_proof": proof()})
    assert benchmark.validate_host_write_proofs(ranks, "shared") == dict(
        status="complete_disjoint",
        canonical_tensors=2,
        owned_writes_per_rank=[1, 1],
        shard_notifications_per_rank=[0, 0],
    )
    with pytest.raises(AssertionError, match="overlap"):
        benchmark.validate_host_write_proofs([ranks[0], ranks[0]], "shared")
    storage = SimpleNamespace(_written=set(), view=lambda name: SimpleNamespace(is_meta=False))
    storage.note_written = storage._written.add
    work = {}
    proof = benchmark.observe_host_writes(storage, layout, work, False)
    for name in ("a", "b"):
        storage.note_written(name)
    assert work["host_tensors_written"] == 2 and work["host_meta_noop_notifications"] == 0
    assert (
        benchmark.validate_host_write_proofs([{"host_write_proof": proof()}] * 2, "private")["status"]
        == "complete_per_rank"
    )


def frozen_fixture(tmp_path):
    repo = tmp_path / "objects.git"
    subprocess.run(["git", "init", "--bare", str(repo)], check=True, capture_output=True)
    blob = (
        subprocess.check_output(["git", "-C", str(repo), "hash-object", "-w", "--stdin"], input=b"committed\n")
        .decode()
        .strip()
    )
    tree = (
        subprocess.check_output(["git", "-C", str(repo), "mktree"], input=f"100644 blob {blob}\tmodule.py\n".encode())
        .decode()
        .strip()
    )
    env = dict(
        os.environ,
        GIT_AUTHOR_NAME="Fixture",
        GIT_AUTHOR_EMAIL="fixture@example.invalid",
        GIT_COMMITTER_NAME="Fixture",
        GIT_COMMITTER_EMAIL="fixture@example.invalid",
    )
    head = (
        subprocess.check_output(["git", "-C", str(repo), "commit-tree", tree, "-m", "Fixture"], env=env)
        .decode()
        .strip()
    )
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    save_file({"weight": torch.arange(6.0)}, checkpoint / "weights.safetensors")
    image = tmp_path / "image.sqsh"
    image.write_bytes(b"frozen runtime fixture")
    dependencies = tmp_path / "dependencies"
    dependencies.mkdir()
    (dependencies / "module.py").write_text("dependency = 1\n")
    config = tmp_path / "config.json"
    request = tmp_path / "request.json"
    assets = tmp_path / "assets.json"
    quality = tmp_path / "quality.json"
    config.write_text(json.dumps({"model": str(checkpoint)}))
    request.write_text(json.dumps({"prompt": "fixture"}))
    assets.write_text(
        json.dumps(
            dict(
                checkpoint_root=str(checkpoint),
                container_image=str(image),
                runtime_roots=[str(dependencies)],
                pythonpath=[str(dependencies)],
                cache_root=str(tmp_path),
                threads_per_rank=2,
            )
        )
    )
    quality.write_text(
        json.dumps(
            dict(
                head=head,
                status="passed",
                native_output_gates="passed",
                shared_reconstruction="passed",
                sharded_reconstruction="passed",
            )
        )
    )
    return repo, head, config, request, assets, quality


def test_git_archive_does_not_read_or_require_an_index(tmp_path):
    repo, head, config, request, assets, quality = frozen_fixture(tmp_path)
    (repo / "index").write_bytes(b"active writer index must never be read")
    (repo / "module.py").write_text("uncommitted source poison\n")
    proof = host_tools.freeze(repo, head, tmp_path / "frozen", config, request, assets, quality)
    assert (Path(proof["source"]) / "module.py").read_text() == "committed\n"
    assert (repo / "index").read_bytes() == b"active writer index must never be read"
    host_tools.verify_source(proof)
    host_tools.verify_inventory(proof["runtime_files"])
    host_tools.verify_inventory(proof["checkpoint_files"])
    (Path(proof["source"]) / "module.py").write_text("corrupted\n")
    with pytest.raises(AssertionError, match="source changed"):
        host_tools.verify_source(proof)


@pytest.mark.parametrize("kind", ["head", "quality", "shared_reconstruction"])
def test_freeze_rejects_missing_final_source_quality(tmp_path, kind):
    repo, head, config, request, assets, quality = frozen_fixture(tmp_path)
    gate = json.loads(quality.read_text())
    gate["status" if kind == "quality" else kind] = "not verified"
    quality.write_text(json.dumps(gate))
    with pytest.raises(AssertionError, match="quality|prerequisite"):
        host_tools.freeze(repo, head, tmp_path / "frozen", config, request, assets, quality)
    assert not (tmp_path / "frozen").exists()


@pytest.mark.parametrize("kind", ["input_files", "runtime_files", "checkpoint_files"])
def test_frozen_external_identity_rejects_changed_bytes(tmp_path, kind):
    repo, head, config, request, assets, quality = frozen_fixture(tmp_path)
    proof = host_tools.freeze(repo, head, tmp_path / "frozen", config, request, assets, quality)
    path = Path(next(iter(proof[kind])))
    path.write_bytes(path.read_bytes() + b"changed")
    with pytest.raises(AssertionError, match="identity changed"):
        host_tools.verify_inventory(proof[kind])


@pytest.mark.parametrize("ranks", [1, 2, 4, 8])
@pytest.mark.parametrize("numa", ["one", "two"])
def test_formal_commands_use_frozen_artifact_and_fresh_step(tmp_path, ranks, numa):
    repo, head, config, request, assets, quality = frozen_fixture(tmp_path)
    proof = host_tools.freeze(repo, head, tmp_path / "frozen", config, request, assets, quality)
    commands = [
        host_tools.command(proof, tmp_path / side, side, ranks, numa, 64, 1536 * 1024**3)
        for side in ("private", "shared")
    ]
    for side, command in zip(("private", "shared"), commands):
        assert command[0] == "srun" and "--exact" in command and "--ntasks=1" in command
        assert "--gres=gpu:" + str(ranks) in command and "--time=01:00:00" in command
        assert command[command.index("--producers") + 1] == str(ranks)
        assert command[command.index("--side") + 1] == side
        assert command[command.index("--numa") + 1] == numa
        assert any(token.startswith("--container-workdir=" + proof["source"]) for token in command)
        assert str(repo) not in " ".join(command)
    assert host_tools.trial_order(5) == ["private", "shared"] * 5
    with pytest.raises(AssertionError, match="five complete"):
        host_tools.trial_order(1)
    assert host_tools.trial_order(1, True) == ["private", "shared"]


def test_failed_launch_keeps_command_log_and_error(tmp_path):
    trial = tmp_path / "trial-00-private"
    result = host_tools.execute(["env", sys.executable, "-c", "raise SystemExit(7)"], trial)
    assert result["exit"] == 7 and "error" in result
    assert (tmp_path / "trial-00-private-command.json").exists()
    assert (tmp_path / "trial-00-private-srun.log").exists()
    assert json.loads((tmp_path / "trial-00-private-exit.json").read_text()) == result


def test_actual_catalog_bound_admits_or_rejects_numa_and_reservation():
    assert observer.admit_capacity(100, 20, 40, 200, {0: 180})["required_bytes"] == 160
    assert observer.admit_capacity(100, 20, 40, 200, {0: 90, 1: 90})["required_bytes"] == 160
    with pytest.raises(AssertionError, match="NUMA binding infeasible"):
        observer.admit_capacity(100, 20, 40, 200, {0: 130})
    with pytest.raises(AssertionError, match="reservation insufficient"):
        observer.admit_capacity(100, 20, 40, 150, {0: 200})


def test_physical_inventory_counts_one_sealed_inode_once():
    file = dict(
        key="weights",
        boot_id="boot",
        device=1,
        inode=2,
        size=8192,
        allocated_blocks_bytes=8192,
        file_extent=[0, 8192],
        access_mode=os.O_RDONLY,
        seals=15,
        tensors=[],
    )
    result = benchmark.physical_inventory([{"files": [file]}, {"files": [file]}])
    assert result["unique_sealed_inodes"] == 1 and result["allocated_inode_bytes"] == 8192
    with pytest.raises(AssertionError):
        benchmark.physical_inventory([{"files": [{**file, "access_mode": os.O_RDWR}]}])
    with pytest.raises(AssertionError, match="disagrees"):
        benchmark.physical_inventory([{"files": [file]}, {"files": [{**file, "size": 16384}]}])


def test_singleton_shared_label_records_actual_private_backend():
    layout = SimpleNamespace(local_files=[SimpleNamespace(tensors=[SimpleNamespace(name="a")])])
    storage = SimpleNamespace(_written=set(), view=lambda name: SimpleNamespace(is_meta=False))
    storage.note_written = storage._written.add
    proof = benchmark.observe_host_writes(storage, layout, {}, False)
    storage.note_written("a")
    assert (
        benchmark.validate_host_write_proofs([{"host_write_proof": proof()}], "shared")["status"] == "complete_per_rank"
    )


def summary_trial(root, index, side, *, full=True, request=True):
    name = f"trial-{index:02d}-{side}"
    directory = root / name
    directory.mkdir()
    (root / (name + "-exit.json")).write_text(json.dumps({"exit": 0, "artifact_verification": "passed"}))
    value = dict(
        status="passed",
        configuration=dict(
            profile_copies=False,
            producers=1,
            numa="one",
            pin=False,
            base_config={"fixture": True},
            request={"seed": 42},
            reservation_bytes=1000,
            threads_per_rank=1,
        ),
        source={"head": "frozen", "source_hashes": {}},
        cache_protocol="cold",
        transfer_byte_validation="full_dense_payload_bytes" if full else "sampled",
        host_write_coverage={"status": "complete_per_rank"},
        first_request="actual_native_worker_forward" if request else "not_run",
        outputs={"video": {"sha256": "video"}, "audio": {"sha256": "audio"}},
        canonical_payloads={"weight": {"sha256": "weight"}},
        startup={"seconds": 1, "end_ns": 100},
        launch_to_ready={"seconds": 2},
        request={"seconds": 3},
        process_launch_ns=0,
        physical_weight_inventory={"unique_sealed_inodes": 0},
        memory_current_samples=[[50, 1000]],
        memory_stat_samples=[
            dict(monotonic_ns=50, anon=1, file=2, shmem=1, kernel=None, file_without_shmem=1, anon_plus_shmem=2)
        ],
        common_unit_transfer_windows=[
            dict(
                requested_unit_bytes=140, h2d_completed_bytes=140, seconds=1, ranks=[dict(available_before_enter=False)]
            )
        ],
    )
    (directory / "result.json").write_text(json.dumps(value))
    events = [
        dict(
            event="in_service",
            work=dict(reader_calls=1, quant_kernel_elements=1),
            quant_work_proof=dict(
                status="complete",
                layers=[
                    dict(
                        layer="fixture",
                        mode="complete",
                        complete=True,
                        logical_weight_elements=1,
                        quant_kernel_elements=1,
                        quant_kernel_calls=1,
                        native_tp_collective=False,
                        native_tp_group_ranks=None,
                    )
                ],
            ),
            backend={"storage_class": "PrivateHostStorage"},
            resources={},
            cuda_peak_allocated=1,
            cuda_peak_reserved=2,
            memory={},
        ),
        dict(event="unit_transfer", rank=0, unit="dit/module", bytes=140, start_ns=100, end_ns=200),
        dict(
            event="destination_validated", unit="dit/module", validated_bytes=140, validation="full_dense_payload_bytes"
        ),
        dict(event="seal_end", final_manifest_digest="equal"),
    ]
    (directory / "rank-0.jsonl").write_text("\n".join(map(json.dumps, events)))
    return directory


def test_summary_preserves_failed_and_incomplete_attempts(tmp_path):
    (tmp_path / "trial-00-private-exit.json").write_text(json.dumps({"exit": 1}))
    (tmp_path / "trial-01-shared").mkdir()
    result = summary.summarize(tmp_path)
    assert result["verdict"] == "inconclusive" and len(result["failures"]) == 2


@pytest.mark.parametrize("missing", ["transfer", "request", "postproof"])
def test_summary_rejects_fast_incomplete_success(tmp_path, missing):
    directory = summary_trial(tmp_path, 0, "private", full=missing != "transfer", request=missing != "request")
    if missing == "postproof":
        (tmp_path / (directory.name + "-exit.json")).write_text(json.dumps({"exit": 0}))
    result = summary.summarize(tmp_path)
    assert result["verdict"] == "inconclusive" and len(result["failures"]) == 1


def test_summary_requires_five_matching_pairs_and_rejects_output_change(tmp_path):
    for index in range(10):
        summary_trial(tmp_path, index, "private" if index % 2 == 0 else "shared")
    result = summary.summarize(tmp_path)
    assert result["verdict"] == "ready_for_interpretation" and len(result["pairs"]) == 5
    assert result["distributions"]["pure_load_seconds"]["shared"]["median"] == 1
    assert result["trials"][0]["ranks"][0]["work"]["quant_kernel_elements"] == 1
    path = tmp_path / "trial-09-shared/result.json"
    value = json.loads(path.read_text())
    value["outputs"]["video"]["sha256"] = "corruption"
    path.write_text(json.dumps(value))
    with pytest.raises(AssertionError, match="video/audio differ"):
        summary.summarize(tmp_path)


def sharded_validation_worker(rank, rendezvous):
    from datetime import timedelta

    import torch.distributed as dist

    from tests.diffusion.weight_management.offload.test_ring_allgather_multiproc import make_case

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=40))
    case = None
    try:
        with pytest.MonkeyPatch.context() as patch:
            case = make_case(patch, rank, 2, dist.group.WORLD)
            with case.runtime.execution(), case.runtime.grad_mode():
                for key, unit in case.plan.units.items():
                    case.runtime.enter_unit(key, unit.roots[0])
                    state = case.transfer.record(key)
                    digests: dict[str, dict] = {}
                    checked = benchmark.validate_sharded_destination(
                        state, case.transfer._bindings, dist.group.WORLD, dist.group.WORLD, 17, hashes=digests
                    )
                    assert checked == sum(extent.nbytes for extent, _ in state.layout)
                    assert sum(item["bytes"] for item in digests.values()) == checked
                    name = state.layout[0][0].name
                    raw = case.transfer._bindings[name].targets[0].view(torch.uint8).flatten()
                    raw[0] ^= 1
                    with pytest.raises(AssertionError):
                        benchmark.validate_sharded_destination(
                            state, case.transfer._bindings, dist.group.WORLD, dist.group.WORLD, 17
                        )
                    case.runtime.exit_unit(key)
    finally:
        if case is not None:
            case.runtime.close()
            case.storage.close()
        dist.destroy_process_group()


def test_actual_small_sharded_storage_transfer_and_corruption_negative(tmp_path):
    torch.multiprocessing.spawn(
        sharded_validation_worker, args=("file://" + str(tmp_path / "gloo"),), nprocs=2, join=True
    )


def test_dense_canonical_digest_is_complete_bounded_and_stride_preserving():
    tensor = torch.arange(35, dtype=torch.float32).reshape(5, 7).t()
    actual = benchmark.tensor_digest(tensor, 17)
    assert actual["bytes"] == 140 and actual["stride"] == [1, 7]
    original = actual["sha256"]
    tensor[1, 1] += 1
    assert benchmark.tensor_digest(tensor, 17)["sha256"] != original


def test_missing_executable_is_a_retained_failed_attempt(tmp_path):
    result = host_tools.execute(["nonexistent-h3-fixture-executable", "env"], tmp_path / "trial-00-private")
    assert result["exit"] is None and "error" in result
    assert (tmp_path / "trial-00-private-exit.json").exists()


def test_actual_source_page_inventory_deduplicates_aliases():
    import mmap

    mapping = mmap.mmap(-1, 8192)
    tensor = torch.frombuffer(mapping, dtype=torch.uint8)
    tensor.fill_(3)
    regions = [(tensor.data_ptr(), tensor.numel()), (tensor.data_ptr() + 100, 100)]
    result = observer.resident_spans(regions)
    assert result["resident_pages"] == result["virtual_pages"] == 8192 // result["page_size"]
    del tensor
    mapping.close()


def test_actual_one_node_policy_and_cpu_affinity_in_fresh_process():
    command = [
        sys.executable,
        "-c",
        "import json; from benchmarks.host_weight_runtime.h3_sharing import observer; "
        'value=observer.apply_numa(0,1,"one",1); print(json.dumps(value))',
    ]
    result = json.loads(subprocess.check_output(command))
    assert result["policy"] == "MPOL_BIND" and len(result["memory_nodes"]) == 1 and len(result["cpus"]) == 1


def test_phase_wait_rejects_wrong_message_and_dead_rank():
    import multiprocessing as mp

    parent, child = mp.Pipe()
    child.send({"event": "wrong"})
    with pytest.raises(AssertionError):
        benchmark.await_all([parent], [SimpleNamespace(exitcode=None)], "in_service", 1)
    with pytest.raises(RuntimeError, match="rank exited"):
        benchmark.await_all([parent], [SimpleNamespace(exitcode=7)], "in_service", 1)
    parent.close()
    child.close()


def test_diagnostic_commands_cannot_enter_reported_pairs(tmp_path):
    repo, head, config, request, assets, quality = frozen_fixture(tmp_path)
    proof = host_tools.freeze(repo, head, tmp_path / "frozen", config, request, assets, quality)
    command = host_tools.command(
        proof, tmp_path / "trial", "private", 2, "one", 64, 1536 * 1024**3, validation=True, probe_first=True
    )
    assert "--validation-only" in command and "--probe-first" in command and "--profile-copies" not in command
    directory = summary_trial(tmp_path, 0, "private")
    path = directory / "result.json"
    record = json.loads(path.read_text())
    record["configuration"]["validation_only"] = True
    path.write_text(json.dumps(record))
    result = summary.summarize(tmp_path)
    assert result["verdict"] == "inconclusive" and len(result["failures"]) == 1


def test_added_frozen_source_file_is_rejected(tmp_path):
    repo, head, config, request, assets, quality = frozen_fixture(tmp_path)
    proof = host_tools.freeze(repo, head, tmp_path / "frozen", config, request, assets, quality)
    (Path(proof["source"]) / "injected.py").write_text("injected = True")
    with pytest.raises(AssertionError, match="unexpected frozen source"):
        host_tools.verify_source(proof)


@pytest.mark.parametrize("mode,elements", [("owned", 5), ("owned", 0), ("complete", 8), ("dummy", 8)])
@pytest.mark.parametrize("tp_collective", [False, True])
def test_quant_work_counts_actual_inputs_and_empty_owners(monkeypatch, mode, elements, tp_collective):
    """Logical metadata never substitutes for compact allocation or native kernel work."""
    from vllm import _custom_ops as ops

    from vllm_omni.diffusion.weight_management.loader import quant
    from vllm_omni.diffusion.weight_management.loader.reader import NativeReader
    from vllm_omni.diffusion.weight_management.loader.writer import NativeWriter

    events = []
    weight_sources, bias_sources = [object()], [object()]
    layer = SimpleNamespace(
        path="part.linear",
        parameters={"weight": torch.empty(8, dtype=torch.bfloat16, device="meta")},
        spec=SimpleNamespace(tp_collective=tp_collective),
        name=lambda name: "part.linear." + name,
    )
    writer = SimpleNamespace(
        _partial_quant=lambda layer: mode == "owned",
        _quant_producer=lambda layer: mode != "dummy",
        _partitions={"part.linear.weight": SimpleNamespace(group=object())},
        _preweights={
            layer.path: {
                "weight": SimpleNamespace(sources=weight_sources),
                "bias": SimpleNamespace(sources=bias_sources),
            }
        },
    )

    def start(writer, layer):
        if mode == "complete":
            layer.parameters["weight"] = torch.arange(8, dtype=torch.bfloat16)

    def materialize(writes):
        return torch.arange(elements if writes is weight_sources else 3, dtype=torch.bfloat16)

    def finish(writer, layer):
        values = quant.materialize_quant_input(weight_sources) if mode == "owned" else torch.zeros(8)
        if values.numel():
            ops.scaled_fp8_quant(values)
        if mode == "owned":
            quant.materialize_quant_input(bias_sources)

    def write(writer):
        NativeWriter._start_quant_layer(writer, layer)
        NativeReader._read(None, SimpleNamespace(path="fixture"), SimpleNamespace(key="weight"), None)
        NativeWriter._finish_quant_layer(writer, layer)

    monkeypatch.setattr(NativeWriter, "_start_quant_layer", start)
    monkeypatch.setattr(NativeWriter, "_finish_quant_layer", finish)
    monkeypatch.setattr(NativeWriter, "write", write)
    monkeypatch.setattr(NativeReader, "_read", lambda *args: torch.ones(3, dtype=torch.float32))
    monkeypatch.setattr(quant, "materialize_quant_input", materialize, raising=False)
    monkeypatch.setattr(ops, "scaled_fp8_quant", lambda value: value.to(torch.int8))
    monkeypatch.setattr(torch.distributed, "get_process_group_ranks", lambda group: [0, 1])
    monkeypatch.setattr("vllm.distributed.get_tp_group", lambda: SimpleNamespace(ranks=[4, 5]))
    work, verify = observer.observe_quant_work(lambda event, **fields: events.append(dict(event=event, **fields)))
    NativeWriter.write(writer)
    proof = verify()
    (row,) = proof["layers"]
    assert row["mode"] == mode and row["quant_kernel_elements"] == elements
    assert row["quant_kernel_calls"] == int(elements > 0)
    assert row["start_preweight_allocated_bytes"] == (16 if mode == "complete" else 0)
    assert row["compact_materialized_bytes"] == ((elements + 3) * 2 if mode == "owned" else 0)
    assert row["shard_group_ranks"] == ([0, 1] if mode == "owned" else None)
    assert row["native_tp_group_ranks"] == ([4, 5] if tp_collective else None)
    assert work["reader_returned_bytes"] == 12 and work["quant_kernel_elements"] == elements
    assert [row["event"] for row in events].count("quant_work_finish") == 1
    assert [row["event"] for row in events].count("quant_work_proof") == 1
    assert NativeWriter.write is write and NativeWriter._finish_quant_layer is finish
    monkeypatch.setattr(ops, "scaled_fp8_quant", lambda value: value)
    with pytest.raises(AssertionError):
        verify()


def test_quant_work_rejects_absent_kernel_and_unfinished_layers(monkeypatch):
    """A present callback with no native work cannot certify a successful load."""
    from vllm import _custom_ops as ops

    from vllm_omni.diffusion.weight_management.loader.reader import NativeReader
    from vllm_omni.diffusion.weight_management.loader.writer import NativeWriter

    monkeypatch.setattr(NativeWriter, "_start_quant_layer", lambda *args: None)
    monkeypatch.setattr(NativeWriter, "_finish_quant_layer", lambda *args: None)
    monkeypatch.setattr(NativeWriter, "write", NativeWriter.write)
    monkeypatch.setattr(NativeReader, "_read", lambda *args: torch.ones(1))
    monkeypatch.setattr(ops, "scaled_fp8_quant", lambda value: value)
    layer = SimpleNamespace(
        path="missing", parameters={"weight": torch.empty(8, device="meta")}, spec=SimpleNamespace(tp_collective=False)
    )
    writer = SimpleNamespace(_quant_producer=lambda layer: True, _preweights={"missing": {}})
    _, verify = observer.observe_quant_work(lambda *args, **kwargs: None)
    with pytest.raises(AssertionError, match="incomplete quant instrumentation"):
        verify()
    NativeWriter._start_quant_layer(writer, layer)
    with pytest.raises(AssertionError, match="incomplete quant instrumentation"):
        verify()
    with pytest.raises(AssertionError, match="missing/mismatched native quant work"):
        NativeWriter._finish_quant_layer(writer, layer)


def test_quant_work_group_proof_requires_empty_members_and_unique_payload():
    row = dict(
        layer="linear",
        mode="owned",
        complete=True,
        native_tp_collective=False,
        native_tp_group_ranks=None,
        shard_group_ranks=[0, 1],
        logical_weight_elements=8,
        compact_weight_calls=1,
        start_preweight_allocated_bytes=0,
    )
    full = dict(row, rank=0, compact_weight_elements=8, quant_kernel_elements=8, quant_kernel_calls=1)
    empty = dict(row, rank=1, compact_weight_elements=0, quant_kernel_elements=0, quant_kernel_calls=0)
    observer.validate_quant_work([full, empty])
    for rows in ([full], [full, dict(full, rank=1)], [full, dict(empty, compact_weight_calls=0)]):
        with pytest.raises(AssertionError):
            observer.validate_quant_work(rows)


def test_summary_rejects_missing_quant_work_proof(tmp_path):
    directory = summary_trial(tmp_path, 0, "private")
    path = directory / "rank-0.jsonl"
    events = [json.loads(line) for line in path.read_text().splitlines()]
    del events[0]["quant_work_proof"]
    path.write_text("\n".join(map(json.dumps, events)))
    with pytest.raises(KeyError, match="quant_work_proof"):
        summary.summarize(tmp_path)


def test_real_ring_window_rates_use_copies_including_prefetch_and_zero_copy(fixed_case, monkeypatch, tmp_path):
    """Unequal cyclic prefetch and a repeated resident Unit retain actual copy volume."""
    from tests.diffusion.weight_management.offload.test_ring_rank_local import configure_case

    case = configure_case(fixed_case, monkeypatch)
    transfer = case.runtime._transfer
    copied = []
    original = transfer.copy_into

    def copy(unit_id, destination, *, stream=None):
        copied.append(unit_id)
        return original(unit_id, destination, stream=stream)

    monkeypatch.setattr(transfer, "copy_into", copy)
    keys = tuple(case.plan.units)
    windows = []
    try:
        with case.runtime.execution(), case.runtime.grad_mode():
            for key in (*keys, keys[-1]):
                copied.clear()
                state = transfer.record(key)
                available = benchmark.unit_available(case.runtime, key)
                case.runtime.enter_unit(key, state.unit.roots[0])
                payload = benchmark.validate_destination(state, transfer._bindings)
                copied_bytes = sum(
                    source.numel() * source.element_size()
                    for copied_key in copied
                    for source in transfer.record(copied_key).sources
                )
                windows.append(
                    dict(
                        requested_unit_bytes=payload,
                        h2d_completed_bytes=copied_bytes,
                        seconds=1,
                        ranks=[dict(available_before_enter=available)],
                    )
                )
                case.runtime.exit_unit(key)
        assert [window["requested_unit_bytes"] for window in windows] == [12, 320, 520, 520]
        assert [window["h2d_completed_bytes"] for window in windows] == [332, 520, 12, 0]
        assert [window["ranks"][0]["available_before_enter"] for window in windows] == [False, True, True, True]
        directory = summary_trial(tmp_path, 0, "private")
        path = directory / "result.json"
        record = json.loads(path.read_text())
        record["common_unit_transfer_windows"] = windows
        path.write_text(json.dumps(record))
        actual = summary.summarize(tmp_path)["trials"][0]["common_unit_transfer_windows"]
        assert all("completed_bytes_per_second" not in window for window in actual), actual
        assert [window["h2d_completed_bytes_per_second"] for window in actual] == [332, 520, 12, 0]
    finally:
        case.runtime.close()


@pytest.mark.parametrize("visible", ["0,1", "GPU-first,GPU-second"])
@pytest.mark.parametrize("domain", ["0000", "00000000"])
def test_gpu_locality_resolves_uppercase_nvml_buses(tmp_path, monkeypatch, visible, domain):
    for bus, node in (("0000:7e:00.0", 0), ("0000:b1:00.0", 1)):
        directory = tmp_path / bus
        directory.mkdir()
        (directory / "numa_node").write_text(str(node))

    def sysfs_path(*parts):
        return tmp_path / Path(*parts).relative_to("/sys/bus/pci/devices")

    output = f"0, GPU-first, {domain}:7E:00.0\n1, GPU-second, {domain}:B1:00.0\n"
    monkeypatch.setattr(subprocess, "check_output", lambda command: output.encode())
    monkeypatch.setattr(observer, "Path", sysfs_path)
    result = observer.gpu_locality(visible)
    assert result == [
        dict(index=0, uuid="GPU-first", pci_bus_id="0000:7e:00.0", numa_node=0),
        dict(index=1, uuid="GPU-second", pci_bus_id="0000:b1:00.0", numa_node=1),
    ]


@pytest.mark.parametrize("stack", ["legacy", "unified"])
def test_worker_config_assigns_internal_deployment_after_public_construction(stack):
    """The real public constructor rejects internal kwargs; workers receive the trusted ID afterward."""
    from vllm_omni.diffusion.data import OmniDiffusionConfig

    settings = dict(
        model_class_name="MiniMaxH3Pipeline",
        weight_backend=stack,
        num_gpus=2,
        parallel_config=dict(
            ulysses_degree=2,
            sequence_parallel_size=2,
            tensor_parallel_size=1,
            text_encoder_tp_size=1,
            data_parallel_size=1,
        ),
        pin_cpu_memory=True,
        enforce_eager=True,
    )
    deployment = "a" * 32
    with pytest.raises(TypeError, match="deployment_id"):
        OmniDiffusionConfig(**settings, deployment_id=deployment)
    config = benchmark.make_worker_config(settings, deployment_id=deployment)
    assert isinstance(config, OmniDiffusionConfig)
    assert config.deployment_id == deployment
    assert config.weight_backend == stack and config.pin_cpu_memory
    assert config.num_gpus == config.parallel_config.sequence_parallel_size == 2
    assert config.parallel_config.tensor_parallel_size == config.parallel_config.text_encoder_tp_size == 1
    assert "deployment_id" not in settings
