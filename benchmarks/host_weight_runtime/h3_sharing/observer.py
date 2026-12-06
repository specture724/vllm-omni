# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Focused trace for real H3 public worker startup; no replacement storage/writers."""

from __future__ import annotations

import ctypes
import fcntl
import os
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm_omni.diffusion.weight_management.host.storage import CompositeHostStorage


def parse_kib(text: str) -> dict[str, int]:
    """Convert Linux kB fields to byte counters."""
    return {
        line.split(":", 1)[0]: int(line.split()[1]) * 1024
        for line in text.splitlines()
        if ":" in line and line.split()[-1] == "kB"
    }


def proc_memory(pid: str | int = "self") -> dict:
    """Keep instantaneous PSS, high-water RSS and NUMA placement separately labelled."""
    proc = Path("/proc") / str(pid)
    values = parse_kib((proc / "smaps_rollup").read_text())
    return {
        "rss_bytes": values["Rss"],
        "pss_bytes": values["Pss"],
        "uss_bytes": values.get("Private_Clean", 0) + values.get("Private_Dirty", 0),
        "hugetlb_private_bytes": values.get("Private_Hugetlb", 0),
        "io": (proc / "io").read_text(),
        "vmhwm_bytes": parse_kib((proc / "status").read_text()).get("VmHWM"),
        "status": (proc / "status").read_text(),
        "numa_maps": (proc / "numa_maps").read_text(),
        "affinity": sorted(os.sched_getaffinity(0)),
    }


def cgroup_memory(path: Path) -> dict[str, str | None]:
    """Read optional kernel peak independently of sampled memory.current."""
    values = {}
    for key in ("memory.current", "memory.peak", "memory.max", "memory.stat", "memory.events"):
        file = path / key
        values[key] = file.read_text() if file.exists() else None
    return values


def backing_files(storage: CompositeHostStorage) -> list[dict]:
    """Inventory real shared inode extents, access mode, seals and allocated pages."""
    files = []
    for key, file in storage._files.items():
        fd = file.readonly_fd if file.readonly_fd >= 0 else file.writable_fd
        stat = os.fstat(fd)
        flags = fcntl.fcntl(fd, fcntl.F_GETFL)
        files.append(
            {
                "key": key,
                "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
                "device": stat.st_dev,
                "inode": stat.st_ino,
                "size": stat.st_size,
                "file_extent": [0, stat.st_size],
                "access_mode": flags & os.O_ACCMODE,
                "seals": fcntl.fcntl(fd, fcntl.F_GET_SEALS),
                "allocated_blocks_bytes": stat.st_blocks * 512,
                "residency": checkpoint_residency([Path(f"/proc/self/fd/{fd}")]),
                "tensors": [{"name": t.name, "offset": t.offset, "nbytes": t.nbytes} for t in file.layout.tensors],
            }
        )
    return files


def checkpoint_residency(paths: Sequence[Path]) -> list[dict]:
    """mincore real checkpoint files in 256MiB virtual windows; touches no payload."""
    libc = ctypes.CDLL(None, use_errno=True)
    libc.mmap.restype = ctypes.c_void_p
    libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
    libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
    libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    page = os.sysconf("SC_PAGE_SIZE")
    result = []
    for path in paths:
        fd = os.open(path, os.O_RDONLY)
        try:
            size = os.fstat(fd).st_size
            resident = total = 0
            for offset in range(0, size, 256 * 1024**2):
                length = min(size - offset, 256 * 1024**2)
                count = (length + page - 1) // page
                vector = (ctypes.c_ubyte * count)()
                address = libc.mmap(None, length, 0, 1, fd, offset)
                if address == ctypes.c_void_p(-1).value:
                    raise OSError(ctypes.get_errno(), "checkpoint mmap(PROT_NONE)")
                try:
                    if libc.mincore(address, length, vector):
                        raise OSError(ctypes.get_errno(), "checkpoint mincore")
                    resident += sum(bool(value & 1) for value in vector)
                    total += count
                finally:
                    libc.munmap(address, length)
            result.append(
                {
                    "file": str(path),
                    "file_bytes": size,
                    "total_pages": total,
                    "resident_pages": resident,
                    "page_size": page,
                }
            )
        finally:
            os.close(fd)
    return result


def apply_numa(rank: int, ranks: int, sockets: str, threads: int, gpu_nodes: Sequence[int] | None = None) -> dict:
    """Bind distinct rank CPUs and a strict one/two-node memory policy before imports."""
    allowed = os.sched_getaffinity(0)
    nodes = {}
    for path in sorted(Path("/sys/devices/system/node").glob("node[0-9]*")):
        cpus: set[int] = set()
        for part in (path / "cpulist").read_text().strip().split(","):
            bounds = list(map(int, part.split("-")))
            cpus.update(range(bounds[0], bounds[-1] + 1))
        available = sorted(cpus & allowed)
        if available:
            nodes[int(path.name[4:])] = available
    selected = list(nodes)[: 1 if sockets == "one" else 2]
    assert len(selected) == (1 if sockets == "one" else 2), ("NUMA nodes unavailable", nodes)
    rank_nodes = [selected[0]] * ranks if sockets == "one" or gpu_nodes is None else list(gpu_nodes)
    assert len(rank_nodes) == ranks and set(rank_nodes) <= set(selected)
    cpu_node = rank_nodes[rank]
    index = rank_nodes[:rank].count(cpu_node)
    rank_cpus = nodes[cpu_node][index * threads : (index + 1) * threads]
    assert len(rank_cpus) == threads, ("rank CPU allocation insufficient", rank, nodes)
    os.sched_setaffinity(0, rank_cpus)
    library = ctypes.CDLL("libnuma.so.1", use_errno=True)
    mask = (ctypes.c_ulong * 16)()
    for node in selected:
        mask[node // 64] |= 1 << (node % 64)
    if library.set_mempolicy(2, mask, len(mask) * 64):
        raise OSError(ctypes.get_errno(), "strict NUMA MPOL_BIND failed")
    mode = ctypes.c_int()
    observed = (ctypes.c_ulong * 16)()
    if library.get_mempolicy(ctypes.byref(mode), observed, len(observed) * 64, None, 0):
        raise OSError(ctypes.get_errno(), "get_mempolicy failed")
    assert mode.value == 2 and list(observed) == list(mask)
    return dict(
        cpu_nodes=nodes,
        memory_nodes=selected,
        cpus=rank_cpus,
        policy="MPOL_BIND",
        policy_mask=list(observed),
        rank=rank,
        ranks=ranks,
    )


def node_memory(nodes: list[int]) -> dict[int, int]:
    """Read current node-local free bytes without assuming reservation equals usage."""
    result = {}
    for node in nodes:
        text = Path(f"/sys/devices/system/node/node{node}/meminfo").read_text()
        line = next(line for line in text.splitlines() if " MemFree:" in line)
        result[node] = int(line.split()[-2]) * 1024
    return result


def admit_capacity(
    catalog_bytes: int, baseline_bytes: int, checkpoint_bytes: int, reservation_bytes: int, node_free: dict[int, int]
) -> dict:
    """Reject an actual catalog/cache bound exceeding reservation or strict-node capacity."""
    assert min(catalog_bytes, baseline_bytes, checkpoint_bytes) >= 0 and reservation_bytes > 0
    incremental = catalog_bytes + checkpoint_bytes
    required = incremental + baseline_bytes
    assert required <= reservation_bytes, ("reservation insufficient", required, reservation_bytes)
    assert incremental <= sum(node_free.values()), ("strict NUMA binding infeasible", required, node_free)
    return dict(
        required_bytes=required,
        incremental_node_bytes=incremental,
        catalog_demand_bytes=catalog_bytes,
        baseline_cgroup_bytes=baseline_bytes,
        checkpoint_cache_bound_bytes=checkpoint_bytes,
        reservation_bytes=reservation_bytes,
        node_free_bytes=node_free,
    )


def resident_spans(regions: Sequence[tuple[int, int]]) -> dict:
    """Count current resident virtual pages once across overlapping source extents."""
    page = os.sysconf("SC_PAGE_SIZE")
    aligned = sorted(
        (address // page * page, (address + length + page - 1) // page * page) for address, length in regions if length
    )
    merged: list[tuple[int, int]] = []
    for start, stop in aligned:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(stop, merged[-1][1]))
        else:
            merged.append((start, stop))
    libc = ctypes.CDLL(None, use_errno=True)
    libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
    resident = total = 0
    for begin, end in merged:
        for offset in range(begin, end, 256 * 1024**2):
            length = min(end - offset, 256 * 1024**2)
            count = length // page
            vector = (ctypes.c_ubyte * count)()
            if libc.mincore(offset, length, vector):
                raise OSError(ctypes.get_errno(), "weight-source mincore")
            resident += sum(bool(value & 1) for value in vector)
            total += count
    return dict(
        page_size=page,
        virtual_pages=total,
        resident_pages=resident,
        merged_virtual_extents=merged,
        limit="Virtual resident pages are per-rank observations, not unique physical PFNs across shared mappings.",
    )


def gpu_locality(visible: str) -> list[dict]:
    """Resolve the allocated CUDA order to NVML UUIDs and actual PCI NUMA nodes."""
    import subprocess

    rows = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,pci.bus_id", "--format=csv,noheader,nounits"]
    ).decode()
    devices = [tuple(part.strip() for part in row.split(",")) for row in rows.splitlines()]
    result = []
    for token in visible.split(","):
        matches = [device for device in devices if device[0] == token or device[1].startswith(token)]
        assert len(matches) == 1, ("allocated GPU cannot be resolved", token, devices)
        index, uuid, bus = matches[0]
        domain, rest = bus.split(":", 1)
        bus = domain[-4:] + ":" + rest
        node = int(Path("/sys/bus/pci/devices", bus, "numa_node").read_text())
        assert node >= 0, ("GPU NUMA node unavailable", uuid, bus)
        result.append(dict(index=int(index), uuid=uuid, pci_bus_id=bus, numa_node=node))
    assert len({item["uuid"] for item in result}) == len(result)
    return result
