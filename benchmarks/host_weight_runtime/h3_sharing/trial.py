# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Native H3 startup and actual runtime transfer probe, one fresh trial per process.

Data shape: parent owns common windows and cgroup samples; each rank owns one
JSONL event file. No checkpoint payload or full model clone is retained here.
"""

from __future__ import annotations

import argparse
import cProfile
import dataclasses
import hashlib
import json
import os
import threading
import time
import traceback
import uuid
from collections.abc import Mapping, Sequence
from types import ModuleType
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from multiprocessing.connection import Connection
    from multiprocessing.process import BaseProcess

    from torch import Tensor
    from torch.distributed import ProcessGroup

    from vllm_omni.diffusion.data import OmniDiffusionConfig
    from vllm_omni.diffusion.weight_management.offload.transfer import UnitRecord, _Binding
from pathlib import Path

PRIVATE_REASON = "paired control: memfd capability deliberately unavailable"


def make_worker_config(settings: Mapping[str, Any], *, deployment_id: str) -> OmniDiffusionConfig:
    """Build the actual worker configuration at the public/internal field boundary."""
    from vllm_omni.diffusion.data import OmniDiffusionConfig

    config = OmniDiffusionConfig(**settings)
    config.deployment_id = deployment_id
    return config


def unit_available(runtime, unit_id: str) -> bool:
    """Observe a resident allocation or prefetched ring position without loading it."""
    unit = runtime._plan.units[unit_id]
    if unit.trigger.value == "ring":
        return runtime._rings[unit.transport].position(unit_id) is not None
    return runtime._transfer.resident(unit_id)


def write_json(path: Path, value: object) -> None:
    """Write complete rank/trial JSON outside timed load windows."""
    path.write_text(json.dumps(value, indent=2, default=str) + "\n")


def private_control() -> None:
    """Exercise normal missing-capability fallback without changing capacity."""
    from vllm_omni.diffusion.weight_management.host.sysapi import SysApi

    def unavailable(self):
        """Select the real missing-capability fallback without changing capacity."""
        raise OSError(PRIVATE_REASON)

    setattr(SysApi, "probe_memfd", unavailable)


VALIDATION_CHUNK_BYTES = 4 * 1024 * 1024


def sample_memory_stat(group: Path) -> dict[str, int | None]:
    """Keep anon, file and shmem sample maxima distinct from exact allocator peaks."""
    values = dict(line.split() for line in (group / "memory.stat").read_text().splitlines())
    sample = {key: int(values[key]) if key in values else None for key in ("anon", "file", "shmem", "kernel")}
    assert all(sample[key] is not None for key in ("anon", "file", "shmem"))
    sample["file_without_shmem"] = int(values["file"]) - int(values["shmem"])
    sample["anon_plus_shmem"] = int(values["anon"]) + int(values["shmem"])
    return sample


def node_counters() -> dict[str, str | None]:
    """Record CPU, storage and pressure evidence for later limiter analysis."""
    pressure = Path("/proc/pressure/io")
    return dict(
        loadavg=Path("/proc/loadavg").read_text(),
        cpu_ticks=Path("/proc/stat").read_text().splitlines()[0],
        diskstats=Path("/proc/diskstats").read_text(),
        io_pressure=pressure.read_text() if pressure.exists() else None,
    )


def prewarm_checkpoint(paths: Sequence[Path], chunk_bytes: int = VALIDATION_CHUNK_BYTES) -> list[dict]:
    """Read complete checkpoint bytes in bounded blocks for separate warm trials."""
    assert chunk_bytes > 0
    files = []
    for path in paths:
        fd = os.open(path, os.O_RDONLY)
        try:
            stat, filesystem = os.fstat(fd), os.fstatvfs(fd)
            read = 0
            while read < stat.st_size:
                block = os.pread(fd, min(chunk_bytes, stat.st_size - read), read)
                assert block, ("checkpoint changed during prewarm", str(path), read)
                read += len(block)
            after = os.fstat(fd)
            assert (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns) == (
                stat.st_dev,
                stat.st_ino,
                stat.st_size,
                stat.st_mtime_ns,
                stat.st_ctime_ns,
            ), ("checkpoint changed during prewarm", str(path))
            files.append(
                dict(
                    path=str(path),
                    resolved_path=str(path.resolve()),
                    device=stat.st_dev,
                    inode=stat.st_ino,
                    size=stat.st_size,
                    read_bytes=read,
                    filesystem_id=filesystem.f_fsid,
                    filesystem_block_size=filesystem.f_bsize,
                )
            )
        finally:
            os.close(fd)
    return files


def cold_checkpoint(paths: Sequence[Path]) -> list[dict]:
    """Evict checkpoint cache pages without replacing or truncating checkpoint files."""
    files = []
    for path in paths:
        fd = os.open(path, os.O_RDONLY)
        try:
            stat, filesystem = os.fstat(fd), os.fstatvfs(fd)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            files.append(
                dict(
                    path=str(path),
                    resolved_path=str(path.resolve()),
                    device=stat.st_dev,
                    inode=stat.st_ino,
                    size=stat.st_size,
                    uid=stat.st_uid,
                    gid=stat.st_gid,
                    mode=stat.st_mode,
                    filesystem_id=filesystem.f_fsid,
                    filesystem_block_size=filesystem.f_bsize,
                )
            )
        finally:
            os.close(fd)
    return files


def validate_destination(
    state: UnitRecord, bindings: Mapping[str, _Binding], chunk_bytes: int = VALIDATION_CHUNK_BYTES
) -> int:
    """Compare every dense canonical payload byte without cloning tensor storage."""
    import torch

    assert chunk_bytes > 0
    checked = 0
    names = set()
    for (extent, _), source in zip(state.layout, state.sources, strict=True):
        assert extent.name not in names, extent.name
        names.add(extent.name)
        destination = state.views[extent.name] if extent.name in state.views else bindings[extent.name].targets[0]
        assert source is not None and source.device.type == "cpu"
        for tensor in (source, destination):
            assert tensor.dtype == extent.dtype and tuple(tensor.shape) == tuple(extent.shape), extent.name
            assert tuple(tensor.stride()) == tuple(extent.stride), extent.name
            span = 1
            for stride, size in sorted(zip(tensor.stride(), tensor.shape)):
                if size > 1:
                    assert stride == span, ("non-dense payload", extent.name)
                    span *= size
            assert extent.nbytes == tensor.numel() * tensor.element_size(), extent.name
        src = source.as_strided((extent.nbytes // extent.dtype.itemsize,), (1,)).view(torch.uint8)
        dst = destination.as_strided((extent.nbytes // extent.dtype.itemsize,), (1,)).view(torch.uint8)
        for start in range(0, extent.nbytes, chunk_bytes):
            stop = min(start + chunk_bytes, extent.nbytes)
            assert torch.equal(src[start:stop], dst[start:stop].cpu()), (extent.name, start, stop)
            checked += stop - start
    assert checked == sum(extent.nbytes for extent, _ in state.layout)
    return checked


def tensor_digest(tensor: Tensor, chunk_bytes: int = VALIDATION_CHUNK_BYTES) -> dict:
    """Hash every dense payload byte using at most one bounded GPU-to-CPU chunk."""
    import torch

    assert chunk_bytes > 0 and not tensor.is_meta
    span = 1
    for stride, size in sorted(zip(tensor.stride(), tensor.shape)):
        if size > 1:
            assert stride == span, "canonical tensor is not dense"
            span *= size
    count = tensor.numel() * tensor.element_size()
    raw = tensor.as_strided((tensor.numel(),), (1,)).view(torch.uint8)
    result = hashlib.sha256()
    for start in range(0, count, chunk_bytes):
        result.update(memoryview(raw[start : start + chunk_bytes].cpu().numpy()))
    return dict(
        sha256=result.hexdigest(),
        bytes=count,
        shape=list(tensor.shape),
        dtype=str(tensor.dtype),
        stride=list(tensor.stride()),
    )


def validate_sharded_destination(
    state: UnitRecord,
    bindings: Mapping[str, _Binding],
    group: ProcessGroup,
    cpu_group: ProcessGroup,
    chunk_bytes: int = VALIDATION_CHUNK_BYTES,
    hashes: dict[str, dict] | None = None,
) -> int:
    """Compare every assembled payload against bounded broadcasts of actual owned shards."""
    import torch
    import torch.distributed as dist

    ranks = dist.get_process_group_ranks(group)
    index = dist.get_rank(group)
    positive = [item for item in state.groups if item.segment_bytes]
    sources = {id(item): source for item, source in zip(positive, state.sources)}
    checked = 0
    for extent, offset in state.layout:
        destination = bindings[extent.name].targets[0]
        assert tuple(destination.shape) == tuple(extent.shape) and tuple(destination.stride()) == tuple(extent.stride)
        raw = destination.as_strided((extent.nbytes // extent.dtype.itemsize,), (1,)).view(torch.uint8)
        flat = next(item for item in positive if item.dtype == extent.dtype)
        result = hashlib.sha256()
        start = 0
        while start < extent.nbytes:
            absolute = offset - flat.assembled_offset + start
            owner, relative = divmod(absolute, flat.segment_bytes)
            size = min(chunk_bytes, extent.nbytes - start, flat.segment_bytes - relative)
            expected = torch.empty(size, dtype=torch.uint8)
            if owner == index:
                expected.copy_(sources[id(flat)][relative : relative + size])
            dist.broadcast(expected, src=ranks[owner], group=cpu_group)
            actual = raw[start : start + size].cpu()
            assert torch.equal(actual, expected), (extent.name, start, size)
            result.update(memoryview(actual.numpy()))
            checked += size
            start += size
        if hashes is not None:
            hashes[extent.name] = dict(
                sha256=result.hexdigest(),
                bytes=extent.nbytes,
                shape=list(extent.shape),
                dtype=str(extent.dtype),
                stride=list(extent.stride),
            )
    assert checked == sum(extent.nbytes for extent, _ in state.layout)
    return checked


def physical_inventory(ranks: Sequence[dict]) -> dict:
    """Deduplicate real sealed inode allocation instead of summing shared rank RSS."""
    files: dict[tuple, dict] = {}
    for rank in ranks:
        for file in rank["files"]:
            assert file["access_mode"] == os.O_RDONLY and file["seals"] == 15
            key = (file["boot_id"], file["device"], file["inode"])
            stable = {name: file[name] for name in ("size", "file_extent", "allocated_blocks_bytes", "tensors")}
            if key in files:
                assert files[key] == stable, ("shared inode inventory disagrees", key)
            else:
                files[key] = stable
    return dict(
        unique_sealed_inodes=len(files),
        allocated_inode_bytes=sum(f["allocated_blocks_bytes"] for f in files.values()),
        files=[dict(identity=list(key), **value) for key, value in files.items()],
        limit="Private anonymous source extents and per-rank PSS/VmHWM are separate; RSS is never summed.",
    )


def observe_host_writes(storage, layout, work, shared):
    """Separate completed local ownership, outside-owner meta work and shard notifications."""
    expected = {tensor.name for file in layout.local_files for tensor in file.tensors}
    shards = set(getattr(storage, "_shard_names", ()))
    local = getattr(storage, "_private", None) or storage
    owned = set(storage._owned) if shared else expected
    assert owned <= expected
    written, meta, shard_written = set(), set(), set()
    original = storage.note_written
    work.update(
        host_write_notifications=0,
        owned_write_notifications=0,
        host_tensors_written=0,
        host_meta_noop_notifications=0,
        shard_notifications=0,
    )

    def note(name):
        """Count only successful real storage acknowledgements."""
        assert name in expected | shards, name
        if name in expected:
            assert storage.view(name).is_meta == (name not in owned), name
        original(name)
        if name in shards:
            shard_written.add(name)
            work["shard_notifications"] += 1
            return
        work["host_write_notifications"] += 1
        if name in owned:
            written.add(name)
            work["owned_write_notifications"] += 1
            work["host_tensors_written"] = len(written)
        else:
            meta.add(name)
            work["host_meta_noop_notifications"] += 1

    storage.note_written = note

    def proof():
        """Require complete canonical local and shard acknowledgements before publication."""
        assert written == owned and meta == expected - owned and shard_written == shards
        assert local._written == expected
        if shards:
            assert storage._shards._notified == shards
        assert (
            work["host_write_notifications"] == work["owned_write_notifications"] + work["host_meta_noop_notifications"]
        )
        return dict(
            status="complete",
            expected_names=sorted(expected),
            owned_names=sorted(owned),
            written_names=sorted(written),
            meta_noop_names=sorted(meta),
            shard_names=sorted(shard_written),
            shared=shared,
        )

    return proof


def validate_host_write_proofs(ranks: Sequence[dict], side: str) -> dict:
    """Require full private copies or disjoint shared local owners plus complete shard work."""
    expected = set(ranks[0]["host_write_proof"]["expected_names"])
    actual_shared = [rank["host_write_proof"]["shared"] for rank in ranks]
    assert len(set(actual_shared)) == 1
    if side == "private" or len(ranks) == 1:
        assert not any(actual_shared)
    else:
        assert all(actual_shared), "requested shared run did not obtain real shared backing"
    all_owned: set[str] = set()
    for rank in ranks:
        proof = rank["host_write_proof"]
        assert proof["status"] == "complete" and set(proof["expected_names"]) == expected
        owned = set(proof["owned_names"])
        assert set(proof["written_names"]) == owned and set(proof["meta_noop_names"]) == expected - owned
        if all(actual_shared):
            assert not all_owned & owned, "shared canonical writes overlap across ranks"
        else:
            assert owned == expected
        all_owned.update(owned)
        assert proof["shard_names"] == ranks[0]["host_write_proof"]["shard_names"]
    assert all_owned == expected
    return dict(
        status="complete_disjoint" if all(actual_shared) else "complete_per_rank",
        canonical_tensors=len(expected),
        owned_writes_per_rank=[len(r["host_write_proof"]["written_names"]) for r in ranks],
        shard_notifications_per_rank=[len(r["host_write_proof"]["shard_names"]) for r in ranks],
    )


def install_copy_profile(torch: ModuleType) -> tuple[list, list]:
    """Separate diagnostic trial only; bracket each actual CPU-to-CUDA copy."""
    from vllm_omni.platforms import current_omni_platform as platform

    copies, staging = [], []
    original = torch.Tensor.copy_

    def copy(target, source, *a, **kw):
        """Record actual copy brackets only in separately excluded profiling trials."""
        if target.device.type == source.device.type == "cpu":
            begin = time.perf_counter_ns()
            value = original(target, source, *a, **kw)
            staging.append(
                {
                    "bytes": target.numel() * target.element_size(),
                    "host_seconds": (time.perf_counter_ns() - begin) / 1e9,
                }
            )
            return value
        if target.device.type == "cuda" and source.device.type == "cpu":
            start, end = platform.Event(enable_timing=True), platform.Event(enable_timing=True)
            start.record(platform.current_stream())
            value = original(target, source, *a, **kw)
            end.record(platform.current_stream())
            copies.append((target.numel() * target.element_size(), start, end))
            return value
        return original(target, source, *a, **kw)

    torch.Tensor.copy_ = copy
    return copies, staging


def observer_helpers() -> ModuleType:
    """Use the tracked Linux metadata helpers without importing a production model."""
    from . import observer

    return observer


def worker(rank: int, args: argparse.Namespace, conn: Connection) -> None:
    """Run real native startup, first request and completed Unit probes on one GPU."""
    helpers = observer_helpers()
    locality = helpers.apply_numa(
        rank, args.producers, args.numa, args.threads_per_rank, [item["numa_node"] for item in args.gpu_locality]
    )
    log = (Path(args.output) / f"rank-{rank}.jsonl").open("x")

    def emit(event: str, **fields: object) -> None:
        """Flush rank-local evidence without retaining checkpoint payloads."""
        log.write(
            json.dumps(
                dict(event=event, rank=rank, pid=os.getpid(), monotonic_ns=time.monotonic_ns(), **fields), default=str
            )
            + "\n"
        )
        log.flush()

    instance = None
    try:
        import torch
        import torch.distributed as dist
        from PIL import Image

        import vllm_omni
        from vllm_omni.diffusion.data import DiffusionOutput
        from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
        from vllm_omni.diffusion.request import OmniDiffusionRequest
        from vllm_omni.diffusion.weight_management import startup
        from vllm_omni.diffusion.weight_management.host import admission
        from vllm_omni.diffusion.weight_management.host.local_storage import PrivateHostStorage
        from vllm_omni.diffusion.weight_management.host.manager import HostWeightManagerImpl
        from vllm_omni.diffusion.weight_management.host.record import read_local_record
        from vllm_omni.diffusion.weight_management.host.storage import CompositeHostStorage
        from vllm_omni.diffusion.weight_management.host.sysapi import SysApi
        from vllm_omni.diffusion.weight_management.offload.plan import Transport
        from vllm_omni.diffusion.weight_management.offload.transfer import UnitTransfer
        from vllm_omni.diffusion.worker.diffusion_worker import DiffusionWorker
        from vllm_omni.inputs.data import OmniDiffusionSamplingParams
        from vllm_omni.platforms import current_omni_platform as platform

        from .host import digest

        assert Path(vllm_omni.__file__).resolve().is_relative_to(Path(args.repo)), vllm_omni.__file__
        local = read_local_record(rank, SysApi())
        group = Path(os.environ["SHARING_CGROUP_DIRECTORY"])
        assert local.local_key is not None, (
            "shared identity unavailable before control",
            dataclasses.asdict(local),
            str(group),
        )
        assert local.local_key.memory_cgroup == (group.stat().st_dev, group.stat().st_ino)
        assert str(os.getpid()) in (group / "cgroup.procs").read_text().split()
        if args.side == "private":
            private_control()
        settings = dict(args.base_config)
        settings.update(num_gpus=args.producers)
        settings["parallel_config"] = {
            **settings.get("parallel_config", {}),
            "ulysses_degree": args.producers,
            "sequence_parallel_size": args.producers,
            "tensor_parallel_size": 1,
            "text_encoder_tp_size": 1,
            "data_parallel_size": 1,
        }
        config = make_worker_config(settings, deployment_id=args.deployment_id)
        assert config.model_class_name == "MiniMaxH3Pipeline"
        assert config.weight_backend == "unified" and config.quantization_config is not None
        instance = DiffusionWorker(
            rank,
            rank,
            config,
            skip_load_model=True,
            distributed_init_method="file://" + str(Path(args.output) / "process-group"),
            set_proc_title=False,
        )
        assert config.parallel_config.sequence_parallel_size == args.producers
        assert config.parallel_config.tensor_parallel_size == config.parallel_config.text_encoder_tp_size == 1
        for name in (
            "build_structure",
            "confirm_topology",
            "plan",
            "preflight",
            "confirm_admission",
            "allocate",
            "prepare",
            "confirm_ready",
            "connect_writer",
            "write",
            "finalize",
            "commit",
            "confirm_commit",
        ):
            original = getattr(startup._Startup, name)

            def phase(self, *a, _name=name, _original=original, **kw):
                """Bracket the actual StartupDriver phase without changing its work."""
                emit(_name + "_start")
                result = _original(self, *a, **kw)
                emit(_name + "_end")
                return result

            setattr(startup._Startup, name, phase)
        work, verify_quant_work = helpers.observe_quant_work(emit)
        original_event = admission.log_event

        def admitted(logger, event, **fields):
            """Apply reservation and strict NUMA bounds to the native catalog admission result."""
            result = original_event(logger, event, **fields)
            if event == "host_admission":
                assert fields.get("available_bytes") is not None, "benchmark requires actual capacity evidence"
                capacity = helpers.admit_capacity(
                    fields["demand"],
                    int((group / "memory.current").read_text()),
                    0 if args.warmup else args.checkpoint_bytes,
                    args.reservation_bytes,
                    helpers.node_memory(locality["memory_nodes"]),
                )
                emit("catalog_capacity", native=fields, capacity=capacity)
            return result

        admission.log_event = admitted
        original_allocate = HostWeightManagerImpl.allocate
        sealed_write_proof = None
        sealed_manifest = None
        sealed_files: list[dict] = []
        backend = None

        def allocate(manager, layout, plan, elections):
            """Observe the real backend and require complete sealed publication."""
            nonlocal sealed_write_proof, sealed_files, backend
            storage = original_allocate(manager, layout, plan, elections)
            assert isinstance(storage, (PrivateHostStorage, CompositeHostStorage))
            shared = plan.set_for(rank) is not None
            if args.side == "private":
                assert not shared and not plan.sets
                assert all(PRIVATE_REASON in (reason or "") for reason in plan.private_reasons)
            elif args.producers > 1:
                assert shared, "requested sharing did not occur"
            backend = dict(
                storage_class=type(storage).__name__, role=getattr(storage, "_role", "private"), shared=shared
            )
            emit(
                "storage_allocated",
                **backend,
                demand=dataclasses.asdict(layout.demand()),
                local_files=[dict(key=f.key, bytes=f.size, tensors=len(f.tensors)) for f in layout.local_files],
                shard_layouts=[dataclasses.asdict(item) for item in layout.sharded],
            )
            write_proof = observe_host_writes(storage, layout, work, shared)
            original_seal = storage.seal

            def seal(manifest):
                """Capture verified RO inodes after the native seal completes."""
                nonlocal sealed_write_proof, sealed_files, sealed_manifest
                emit("seal_start")
                result = original_seal(manifest)
                sealed_write_proof = write_proof()
                sealed_manifest = manifest
                sealed_files = helpers.backing_files(storage) if hasattr(storage, "_files") else []
                if shared:
                    assert sealed_files and len(sealed_files) == len(layout.local_files), "shared publication missing"
                for file in sealed_files:
                    assert file["access_mode"] == os.O_RDONLY and file["seals"] == 15
                emit(
                    "seal_end",
                    files=sealed_files,
                    final_manifest_digest=manifest.digest(),
                    memory=helpers.proc_memory(),
                    maps=Path("/proc/self/maps").read_text(),
                )
                return result

            setattr(storage, "seal", seal)
            return storage

        setattr(HostWeightManagerImpl, "allocate", allocate)
        paths = sorted(Path(args.model).rglob("*.safetensors"))
        assert paths
        if rank == 0:
            emit("checkpoint_residency_before_cache_control", files=helpers.checkpoint_residency(paths))
            files = prewarm_checkpoint(paths) if args.warmup else cold_checkpoint(paths)
            residency = helpers.checkpoint_residency(paths)
            if args.warmup:
                assert all(file["resident_pages"] == file["total_pages"] for file in residency)
            else:
                assert all(file["resident_pages"] == 0 for file in residency), ("checkpoint not cold", residency)
            emit("checkpoint_cache_control_completed", files=residency, identities=files)
        gpu_uuid = "GPU-" + str(torch.cuda.get_device_properties(rank).uuid).removeprefix("GPU-")
        assert gpu_uuid == args.gpu_locality[rank]["uuid"]
        emit(
            "ready",
            local_record=dataclasses.asdict(local),
            memory=helpers.proc_memory(),
            locality=locality,
            torch_version=torch.__version__,
            accelerator_version=torch.version.cuda,
            gpu_uuid=gpu_uuid,
            resolved_config=config.to_dict() if hasattr(config, "to_dict") else settings,
        )
        conn.send(
            dict(
                event="ready",
                rank=rank,
                pid=os.getpid(),
                identity=list(local.local_key.memory_cgroup),
                gpu_uuid=gpu_uuid,
                locality=locality,
                container_cgroup=Path("/proc/self/cgroup").read_text(),
                container_mountinfo=Path("/proc/self/mountinfo").read_text(),
                container_status=Path("/proc/self/status").read_text(),
                visible_cgroup=str(group),
            )
        )
        assert conn.recv() == "startup"
        torch.accelerator.reset_peak_memory_stats()
        profiler = cProfile.Profile() if args.profile_copies else None
        if profiler is not None:
            profiler.enable()
        instance.load_model()
        torch.accelerator.synchronize()
        if profiler is not None:
            profiler.disable()
            profiler.dump_stats(str(Path(args.output) / f"rank-{rank}-startup.pstats"))
            profiler.clear()
        assert instance.model_runner is not None
        handle = instance.model_runner.weight_runtime
        assert handle is not None and handle.state.name == "IN_SERVICE"
        assert type(handle.model) is MiniMaxH3Pipeline and handle.model.text_encoder.is_loaded
        runtime = handle.runtime
        assert runtime is not None and runtime._transfer is not None
        quant_work_proof = verify_quant_work()
        assert sealed_write_proof is not None
        transfer = runtime._transfer
        resources = dict(zip(("cpu_staging_bytes", "device_resources"), transfer.memory_resources()))
        emit(
            "in_service",
            memory=helpers.proc_memory(),
            work=work,
            quant_work_proof=quant_work_proof,
            host_write_proof=sealed_write_proof,
            backend=backend,
            resources=resources,
            files=sealed_files,
            cuda_peak_allocated=torch.accelerator.max_memory_allocated(),
            cuda_peak_reserved=torch.accelerator.max_memory_reserved(),
        )
        conn.send(
            dict(
                event="in_service",
                work=work,
                quant_work_proof=quant_work_proof,
                host_write_proof=sealed_write_proof,
                files=sealed_files,
                backend=backend,
                resources=resources,
            )
        )
        canonical_hashes: dict[str, dict] = {}
        active_worker = instance

        def first_forward() -> None:
            """Time the real first native request before inspecting its output bytes."""
            assert conn.recv() == "request"
            request = dict(args.request)
            prompt = {"prompt": request["prompt"]}
            if "keyframe" in request:
                width, height, color = request["keyframe"]
                prompt["multi_modal_data"] = {"image": Image.new("RGB", (width, height), tuple(color))}
            sampling = OmniDiffusionSamplingParams(**request["sampling_params"])
            native_request = OmniDiffusionRequest(prompt=prompt, sampling_params=sampling, request_id="h3-performance")
            torch.accelerator.synchronize()
            torch.accelerator.reset_peak_memory_stats()
            begin = time.monotonic_ns()
            output = active_worker.execute_model(native_request, config)
            torch.accelerator.synchronize()
            end = time.monotonic_ns()
            assert isinstance(output, DiffusionOutput)
            assert output.error is None and not output.aborted
            outputs = {}
            if rank == 0:
                import numpy as np

                assert output.post_process_func is not None
                converted = output.post_process_func(output.output, output_type="np")
                arrays = {"video": np.asarray(converted["video"][0]), "audio": np.asarray(converted["audio"])}
                for name, array in arrays.items():
                    assert array.dtype != object and np.isfinite(array).all()
                    assert list(array.shape) == request["expected_" + name + "_shape"], (name, array.shape)
                    assert str(array.dtype) == request["expected_" + name + "_dtype"], (name, array.dtype)
                    path = Path(args.output) / (name + ".npy")
                    np.save(path, array, allow_pickle=False)
                    outputs[name] = dict(
                        path=str(path), sha256=digest(path), shape=list(array.shape), dtype=str(array.dtype)
                    )
                assert (
                    converted["audio_sample_rate"] == request["audio_sample_rate"]
                    and converted["fps"] == request["fps"]
                )
            emit(
                "first_request",
                start_ns=begin,
                end_ns=end,
                outputs=outputs,
                memory=helpers.proc_memory(),
                cuda_peak_allocated=torch.accelerator.max_memory_allocated(),
                cuda_peak_reserved=torch.accelerator.max_memory_reserved(),
            )
            del output
            conn.send(dict(event="request_done", start_ns=begin, end_ns=end, outputs=outputs))

        def unit_probe() -> None:
            """Time completed real Unit loads and validate every payload outside each window."""
            assert conn.recv() == "transfer"
            torch.accelerator.reset_peak_memory_stats()
            cuda_intervals = []
            original_copy = UnitTransfer.copy_into

            def timed_copy(owner, unit_id, destination, *, stream=None):
                """Bracket actual enqueued H2D work on its selected platform stream."""
                selected = platform.current_stream() if stream is None else stream
                start, end = platform.Event(enable_timing=True), platform.Event(enable_timing=True)
                start.record(selected)
                value = original_copy(owner, unit_id, destination, stream=stream)
                end.record(selected)
                cuda_intervals.append(
                    (unit_id, sum(t.numel() * t.element_size() for t in owner.record(unit_id).sources), start, end)
                )
                return value

            setattr(UnitTransfer, "copy_into", timed_copy)
            original_tensor_copy = torch.Tensor.copy_
            copies, staging = install_copy_profile(torch) if args.profile_copies else (None, None)
            cpu_groups = {}
            for component in sorted(
                {
                    state.unit.component
                    for state in transfer._units.values()
                    if state.unit.transport is Transport.ALLGATHER
                }
            ):
                members = dist.get_process_group_ranks(transfer._plan.group(component))
                cpu_groups[component] = dist.new_group(members, backend="gloo")
            total_bytes = 0
            conn.send(dict(event="transfer_plan", units=list(transfer._units)))
            with runtime.execution(), runtime.grad_mode():
                for unit_id, state in transfer._units.items():
                    assert conn.recv() == "load:" + unit_id
                    torch.accelerator.synchronize()
                    available_before_enter = unit_available(runtime, unit_id)
                    begin = time.monotonic_ns()
                    runtime.enter_unit(unit_id, state.unit.roots[0])
                    torch.accelerator.synchronize()
                    end = time.monotonic_ns()
                    count = sum(extent.nbytes for extent, _ in state.layout)
                    intervals = [
                        dict(unit=key, h2d_bytes=size, cuda_event_ms=start.elapsed_time(stop))
                        for key, size, start, stop in cuda_intervals
                    ]
                    cuda_intervals.clear()
                    emit(
                        "unit_transfer",
                        unit=unit_id,
                        bytes=count,
                        start_ns=begin,
                        end_ns=end,
                        transport=state.unit.transport.value,
                        trigger=state.unit.trigger.value,
                        available_before_enter=available_before_enter,
                        cuda_events=intervals,
                    )
                    conn.send(
                        dict(
                            event="unit_loaded",
                            unit=unit_id,
                            bytes=count,
                            cuda_events=intervals,
                            h2d_completed_bytes=sum(item["h2d_bytes"] for item in intervals),
                            available_before_enter=available_before_enter,
                        )
                    )
                    assert conn.recv() == "validate"
                    if state.unit.transport is Transport.ALLGATHER:
                        checked = validate_sharded_destination(
                            state,
                            transfer._bindings,
                            transfer._plan.group(state.unit.component),
                            cpu_groups[state.unit.component],
                            hashes=canonical_hashes,
                        )
                    else:
                        checked = validate_destination(state, transfer._bindings)
                    assert checked == count
                    emit(
                        "destination_validated",
                        unit=unit_id,
                        validated_bytes=checked,
                        validation="full_dense_payload_bytes",
                        chunk_bytes=VALIDATION_CHUNK_BYTES,
                    )
                    runtime.exit_unit(unit_id)
                    if state.unit.trigger.value != "ring":
                        transfer.release(unit_id)
                    if copies is not None:
                        assert staging is not None
                        emit(
                            "cuda_chunk_profile",
                            unit=unit_id,
                            chunks=[
                                dict(bytes=size, cuda_event_ms=start.elapsed_time(stop)) for size, start, stop in copies
                            ],
                            cpu_staging_chunks=list(staging),
                        )
                        copies.clear()
                        staging.clear()
                    total_bytes += count
                    conn.send(dict(event="unit_validated", unit=unit_id))
            assert total_bytes > 0
            for cpu_group in cpu_groups.values():
                dist.destroy_process_group(cpu_group)
            emit("transfer_done", bytes=total_bytes, memory=helpers.proc_memory())
            conn.send(dict(event="transfer_done", bytes=total_bytes))
            setattr(UnitTransfer, "copy_into", original_copy)
            setattr(torch.Tensor, "copy_", original_tensor_copy)

        if args.probe_first:
            unit_probe()
            first_forward()
        else:
            first_forward()
            unit_probe()
        assert conn.recv() == "verify"
        assert sealed_manifest is not None
        for state in transfer._units.values():
            if state.unit.transport is Transport.RANK_LOCAL:
                for (extent, _), source in zip(state.layout, state.sources, strict=True):
                    canonical_hashes[extent.name] = tensor_digest(source)
        for entry in sealed_manifest.entries:
            if entry.name in canonical_hashes:
                continue
            assert entry.name not in transfer._bindings, ("missing host payload proof", entry.name)
            tensor = sealed_manifest.live(entry.name)[0]
            assert tensor is not None, ("missing canonical payload proof", entry.name)
            canonical_hashes[entry.name] = tensor_digest(tensor)
        assert set(canonical_hashes) == {entry.name for entry in sealed_manifest.entries}
        assert sum(item["bytes"] for item in canonical_hashes.values()) > 0
        assert any(item["dtype"].startswith("torch.float8") for item in canonical_hashes.values()), (
            "online FP8 outputs missing"
        )
        source_regions = []
        source_extents = []
        for state in transfer._units.values():
            for source in state.sources:
                address, size = source.data_ptr(), source.numel() * source.element_size()
                source_regions.append((address, size))
                source_extents.append(
                    dict(
                        unit=state.unit.unit_id,
                        address=address,
                        bytes=size,
                        storage_address=source.untyped_storage().data_ptr(),
                        storage_bytes=source.untyped_storage().nbytes(),
                    )
                )
        emit(
            "canonical_payloads_verified",
            tensors=canonical_hashes,
            memory=helpers.proc_memory(),
            source_extents=source_extents,
            source_page_inventory=helpers.resident_spans(source_regions),
        )
        conn.send(dict(event="verified", tensors=canonical_hashes))
        assert conn.recv() == "close"
        instance.shutdown()
        instance = None
        emit("closed")
        conn.send(dict(event="closed"))
    except BaseException as error:
        emit("error", error_type=type(error).__name__, error=str(error), traceback=traceback.format_exc())
        conn.send(dict(event="error", error=repr(error)))
        raise
    finally:
        if instance is not None:
            instance.shutdown()
        log.close()
        conn.close()


def await_all(
    connections: Sequence[Connection], processes: Sequence[BaseProcess], event: str, timeout: float
) -> list[dict]:
    """Require every rank to complete the same phase or retain its failure."""
    deadline = time.monotonic() + timeout
    messages = []
    for conn, process in zip(connections, processes):
        while not conn.poll(0.1):
            if process.exitcode is not None:
                raise RuntimeError("rank exited before " + event + ": " + str(process.exitcode))
            if time.monotonic() >= deadline:
                raise TimeoutError(event)
        message = conn.recv()
        assert message["event"] == event, message
        messages.append(message)
    return messages


def main() -> None:
    """Execute one frozen trial with real ranks, clocks, sampling and failure retention."""
    from .host import verify_source

    parser = argparse.ArgumentParser()
    parser.add_argument("--source-proof", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--side", choices=("private", "shared"), required=True)
    parser.add_argument("--producers", type=int, choices=(1, 2, 4, 8), required=True)
    parser.add_argument("--numa", choices=("one", "two"), required=True)
    parser.add_argument("--reservation-bytes", type=int, required=True)
    parser.add_argument("--profile-copies", action="store_true")
    parser.add_argument("--validation-only", action="store_true")
    parser.add_argument("--probe-first", action="store_true")
    parser.add_argument("--warmup", action="store_true")
    parser.add_argument("--execute-after-integration-gate", action="store_true")
    args = parser.parse_args()
    args.deployment_id = uuid.uuid4().hex
    proof = json.loads(Path(args.source_proof).read_text())
    assert proof["status"] == "frozen"
    verify_source(proof)
    args.repo, args.expected_head = proof["source"], proof["head"]
    args.base_config = json.loads(Path(proof["inputs"]["config"]).read_text())
    args.request = json.loads(Path(proof["inputs"]["request"]).read_text())
    assets = json.loads(Path(proof["inputs"]["assets"]).read_text())
    args.model = args.base_config["model"]
    assert Path(args.model).resolve() == Path(assets["checkpoint_root"]).resolve()
    unique = {(item["device"], item["inode"]): item["size"] for item in proof["checkpoint_files"].values()}
    args.checkpoint_bytes = sum(unique.values())
    args.threads_per_rank = assets["threads_per_rank"]
    args.pin = args.base_config["pin_cpu_memory"]
    if not args.execute_after_integration_gate:
        print(json.dumps({"prepared": vars(args), "executes": False}, indent=2))
        return
    assert os.environ.get("SLURM_JOB_ID") and os.environ.get("CUDA_VISIBLE_DEVICES")
    assert os.environ.get("SHARING_CGROUP_DIRECTORY")
    assert os.uname().nodename != "vllm-sgp-h20-head"
    args.gpu_locality = observer_helpers().gpu_locality(os.environ["CUDA_VISIBLE_DEVICES"])
    assert len(args.gpu_locality) == args.producers
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    import multiprocessing as mp

    ctx = mp.get_context("spawn")
    connections, processes = [], []
    result = dict(
        status="running",
        configuration=vars(args),
        source=proof,
        first_request="not_run",
        transfer_byte_validation="not_run",
        cuda_active_copy_time="not_measured",
        cache_protocol=(
            "warm: bounded complete checkpoint pread and all mincore pages resident"
            if args.warmup
            else "cold: POSIX_FADV_DONTNEED and every selected checkpoint page nonresident before startup"
        ),
        transfer_probe=(
            "actual runtime module/layer/AllGather use; Unit windows exclude validation/release; "
            "CUDA-event brackets include staging gaps and are not active DMA counters"
        ),
        phase_order=(
            "first Unit probes then first native request"
            if args.probe_first
            else "first native request then isolated Unit probes; allocation caches may be reused"
        ),
        sampled_peak="lower bound; common cgroup includes file cache and kernel charges",
    )
    group = Path(os.environ["SHARING_CGROUP_DIRECTORY"])
    samples, stat_samples = [], []
    stop = threading.Event()

    def sample() -> None:
        """Sample the actual common worker cgroup from process launch through close."""
        while not stop.is_set():
            samples.append([time.monotonic_ns(), int((group / "memory.current").read_text())])
            stat_samples.append(dict(monotonic_ns=time.monotonic_ns(), **sample_memory_stat(group)))
            stop.wait(0.1)

    sampler = threading.Thread(target=sample)
    try:
        sampler.start()
        launch_ns = time.monotonic_ns()
        result["process_launch_ns"] = launch_ns
        result["slurm_step_launch_ns"] = int(os.environ["H3_LAUNCH_NS"])
        for rank in range(args.producers):
            parent, child = ctx.Pipe()
            process = ctx.Process(target=worker, args=(rank, args, child))
            process.start()
            child.close()
            connections.append(parent)
            processes.append(process)
        ready = await_all(connections, processes, "ready", 600)
        assert len({tuple(item["identity"]) for item in ready}) == 1
        assert len({item["pid"] for item in ready}) == args.producers
        assert len({item["gpu_uuid"] for item in ready}) == args.producers
        result["ready"] = ready
        write_json(output / "ready.json", ready)
        deadline = time.monotonic() + 120
        while not (output / "host-proof.json").exists():
            assert time.monotonic() < deadline, "host PID/cgroup proof timeout"
            time.sleep(0.1)
        host_proof = json.loads((output / "host-proof.json").read_text())
        assert [item["pid"] for item in host_proof["workers"]] == [item["pid"] for item in ready]
        assert all(item["identity"] == ready[0]["identity"] for item in host_proof["workers"])
        result["host_proof"] = host_proof
        result["cgroup_before"] = observer_helpers().cgroup_memory(group)
        result["node_before"] = node_counters()
        phases = [("startup", "in_service")]
        phases.extend(
            [("transfer", "transfer_done"), ("request", "request_done")]
            if args.probe_first
            else [("request", "request_done"), ("transfer", "transfer_done")]
        )
        phases.append(("verify", "verified"))
        for phase, done in phases:
            begin = time.monotonic_ns()
            for conn in connections:
                conn.send(phase)
            if phase == "transfer":
                plans = await_all(connections, processes, "transfer_plan", 120)
                assert all(plan["units"] == plans[0]["units"] for plan in plans), "H3 SP Unit plans differ"
                windows = []
                for unit_id in plans[0]["units"]:
                    unit_begin = time.monotonic_ns()
                    for conn in connections:
                        conn.send("load:" + unit_id)
                    loaded = await_all(connections, processes, "unit_loaded", 600)
                    unit_end = time.monotonic_ns()
                    assert all(item["unit"] == unit_id for item in loaded)
                    windows.append(
                        {
                            "unit": unit_id,
                            "start_ns": unit_begin,
                            "end_ns": unit_end,
                            "seconds": (unit_end - unit_begin) / 1e9,
                            "requested_unit_bytes": sum(item["bytes"] for item in loaded),
                            "h2d_completed_bytes": sum(item["h2d_completed_bytes"] for item in loaded),
                            "ranks": loaded,
                        }
                    )
                    for conn in connections:
                        conn.send("validate")
                    await_all(connections, processes, "unit_validated", 600)
                result["common_unit_transfer_windows"] = windows
            messages = await_all(connections, processes, done, 2400)
            end = time.monotonic_ns()
            if phase == "startup":
                result["host_write_coverage"] = validate_host_write_proofs(messages, args.side)
                assert all(item["quant_work_proof"]["status"] == "complete" for item in messages)
                observer_helpers().validate_quant_work(
                    [
                        dict(row, rank=rank)
                        for rank, item in enumerate(messages)
                        for row in item["quant_work_proof"]["layers"]
                    ]
                )
                result["physical_weight_inventory"] = physical_inventory(messages)
                result["launch_to_ready"] = dict(start_ns=launch_ns, end_ns=end, seconds=(end - launch_ns) / 1e9)
                step = result["slurm_step_launch_ns"]
                result["step_launch_to_ready"] = dict(
                    start_ns=step,
                    end_ns=end,
                    seconds=(end - step) / 1e9,
                    limit=(
                        "Includes container and provenance controls; "
                        "process launch clock separately includes all worker imports/groups."
                    ),
                )
            elif phase == "request":
                assert messages[0]["outputs"] and all(item["end_ns"] > item["start_ns"] for item in messages)
                result["first_request"] = "actual_native_worker_forward"
                result["first_request_preceded_by_unit_probe"] = args.probe_first
                result["outputs"] = messages[0]["outputs"]
            elif phase == "transfer":
                result["transfer_byte_validation"] = "full_dense_payload_bytes"
            elif phase == "verify":
                assert all(item["tensors"] == messages[0]["tensors"] for item in messages)
                result["canonical_payloads"] = messages[0]["tensors"]
            result[phase] = {"start_ns": begin, "end_ns": end, "seconds": (end - begin) / 1e9, "ranks": messages}
            assert sampler.is_alive(), "memory sampler stopped unexpectedly"
            result["cgroup_after_" + phase] = observer_helpers().cgroup_memory(group)
            result["node_after_" + phase] = node_counters()
        for conn in connections:
            conn.send("close")
        await_all(connections, processes, "closed", 180)
        for process in processes:
            process.join(30)
            assert process.exitcode == 0, process.exitcode
        verify_source(proof)
        result["status"] = "passed"
    except BaseException as error:
        result.update(status="failed", error=repr(error), traceback=traceback.format_exc())
        raise
    finally:
        stop.set()
        if sampler.is_alive():
            sampler.join()
        for process in processes:
            if process.is_alive():
                process.terminate()
            process.join(15)
            if process.is_alive():
                process.kill()
                process.join(15)
        result["exitcodes"] = [p.exitcode for p in processes]
        result["memory_current_samples"] = samples
        result["memory_stat_samples"] = stat_samples
        result["memory_stat_sample_limits"] = (
            "100ms sampled lower bounds; memory.current and memory.stat reads are not atomic; file includes shmem"
        )
        result["sampled_peak_bytes"] = max((value for _, value in samples), default=None)
        write_json(output / "result.json", result)


if __name__ == "__main__":
    main()
