# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Freeze committed artifacts and launch isolated native H3 benchmark trials."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import subprocess
import tarfile
import time
from pathlib import Path

CHUNK_BYTES = 4 * 1024**2


def save(path: Path, value: object) -> None:
    """Publish JSON atomically so a reader never sees a partial record."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, default=str) + "\n")
    temporary.replace(path)


def digest(path: Path) -> str:
    """Hash a complete stable file using bounded reads."""
    before = path.stat()
    result = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(CHUNK_BYTES), b""):
            result.update(block)
    after = path.stat()
    assert (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns) == (
        after.st_dev,
        after.st_ino,
        after.st_size,
        after.st_mtime_ns,
        after.st_ctime_ns,
    ), ("artifact changed while hashing", str(path))
    return result.hexdigest()


def inventory(paths: list[Path]) -> dict[str, dict[str, object]]:
    """Record complete bytes and kernel identities, deduplicating path aliases."""
    result = {}
    for path in sorted(set(path.resolve() for path in paths)):
        stat = path.stat()
        assert path.is_file(), path
        result[str(path)] = dict(
            size=stat.st_size, device=stat.st_dev, inode=stat.st_ino, mtime_ns=stat.st_mtime_ns, sha256=digest(path)
        )
    return result


def verify_inventory(records: dict[str, dict[str, object]], *, full: bool = True) -> None:
    """Reject missing, replaced or changed artifacts before interpreting a trial."""
    for name, record in records.items():
        path = Path(name)
        stat = path.stat()
        assert [stat.st_size, stat.st_dev, stat.st_ino, stat.st_mtime_ns] == [
            record[key] for key in ("size", "device", "inode", "mtime_ns")
        ], ("artifact identity changed", name)
        if full:
            assert digest(path) == record["sha256"], ("artifact bytes changed", name)


def freeze(repo: Path, revision: str, output: Path, config: Path, request: Path, assets: Path, quality: Path) -> dict:
    """Archive an immutable commit and freeze external inputs without reading an index."""
    env = dict(os.environ, GIT_OPTIONAL_LOCKS="0")
    head = (
        subprocess.check_output(["git", "-C", str(repo), "rev-parse", revision + "^{commit}"], env=env).decode().strip()
    )
    assert head == revision and len(head) == 40, "freeze requires an exact commit SHA"
    gate = json.loads(quality.read_text())
    assert gate.get("head") == head and gate.get("status") == "passed", "matching final-source quality proof required"
    for key in ("native_output_gates", "shared_reconstruction", "sharded_reconstruction"):
        assert gate.get(key) == "passed", ("missing quality prerequisite", key)
    output.mkdir(parents=True, exist_ok=False)
    archive = output / "source.tar"
    subprocess.run(
        ["git", "-C", str(repo), "archive", "--format=tar", "--output=" + str(archive), head], env=env, check=True
    )
    source = output / "source"
    source.mkdir()
    with tarfile.open(archive) as handle:
        handle.extractall(source, filter="data")
    tree = subprocess.check_output(["git", "-C", str(repo), "ls-tree", "-r", "-z", head], env=env)
    source_hashes = {}
    source_modes = {}
    for row in tree.split(b"\0"):
        if not row:
            continue
        fields, raw_name = row.split(b"\t", 1)
        mode, kind, blob = fields.decode().split()
        assert kind == "blob", "submodules must be explicitly frozen"
        name = raw_name.decode()
        path = source / name
        data = os.readlink(path).encode() if mode == "120000" else path.read_bytes()
        assert hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest() == blob, name
        source_hashes[name] = hashlib.sha256(data).hexdigest()
        source_modes[name] = path.lstat().st_mode & 0o777
    frozen_inputs = {}
    for name, path in (("config", config), ("request", request), ("assets", assets), ("quality", quality)):
        target = output / (name + ".json")
        target.write_bytes(path.read_bytes())
        frozen_inputs[name] = str(target)
    settings = json.loads((output / "assets.json").read_text())
    checkpoint = Path(settings["checkpoint_root"])
    files = [path for path in checkpoint.rglob("*") if path.is_file()]
    assert files and any(path.suffix == ".safetensors" for path in files), "real native checkpoint required"
    runtime = [Path(settings["container_image"])]
    for path in map(Path, settings["runtime_roots"]):
        runtime.extend(file for file in path.rglob("*") if file.is_file())
    result = dict(
        head=head,
        archive_sha256=digest(archive),
        source=str(source),
        source_hashes=source_hashes,
        source_modes=source_modes,
        inputs=frozen_inputs,
        input_files=inventory(list(map(Path, frozen_inputs.values()))),
        runtime_files=inventory(runtime),
        checkpoint_files=inventory(files),
        status="frozen",
    )
    save(output / "source.json", result)
    return result


def verify_source(proof: dict) -> None:
    """Check archive-source bytes including symlinks without touching the author's checkout."""
    source = Path(proof["source"])
    assert digest(source.parent / "source.tar") == proof["archive_sha256"], "archive changed"
    actual = {str(path.relative_to(source)) for path in source.rglob("*") if path.is_file() or path.is_symlink()}
    assert actual == set(proof["source_hashes"]), "unexpected frozen source file"
    for name, expected in proof["source_hashes"].items():
        path = source / name
        data = os.readlink(path).encode() if path.is_symlink() else path.read_bytes()
        assert hashlib.sha256(data).hexdigest() == expected, ("frozen source changed", name)
        assert path.lstat().st_mode & 0o777 == proof["source_modes"][name], ("frozen mode changed", name)
    verify_inventory(proof["input_files"])


def trial_order(pairs: int, diagnostic: bool = False) -> list[str]:
    """Keep cold private/shared pairs adjacent and separate diagnostic work."""
    assert pairs == 1 if diagnostic else pairs >= 5, "reported comparisons require five complete pairs"
    return [side for _ in range(pairs) for side in ("private", "shared")]


def command(
    proof: dict,
    trial: Path,
    side: str,
    ranks: int,
    numa: str,
    cpu_count: int,
    memory_bytes: int,
    diagnostic: bool = False,
    *,
    validation: bool = False,
    probe_first: bool = False,
    warmup: bool = False,
) -> list[str]:
    """Build a fresh Slurm step using only frozen source, config and runtime paths."""
    assert ranks in (1, 2, 4, 8) and numa in ("one", "two") and cpu_count >= ranks
    assert memory_bytes > 0 and side in ("private", "shared")
    root = Path(proof["source"]).parent
    settings = json.loads(Path(proof["inputs"]["assets"]).read_text())
    package = Path(proof["source"]) / "benchmarks/host_weight_runtime/h3_sharing"
    mounts = [str(root), settings["cache_root"]]
    readonly = [proof["source"], settings["checkpoint_root"], *settings["runtime_roots"]]
    mount_spec = ",".join(
        [
            *(value + ":" + value for value in dict.fromkeys(mounts)),
            *(value + ":" + value + ":ro" for value in dict.fromkeys(readonly)),
        ]
    )
    argv = [
        "srun",
        "--exact",
        "--ntasks=1",
        "--gres=gpu:" + str(ranks),
        "--cpus-per-task=" + str(cpu_count),
        "--cpu-bind=none",
        "--mem=" + str((memory_bytes + 1024**2 - 1) // 1024**2) + "M",
        "--time=01:00:00",
        "--container-image=" + settings["container_image"],
        "--no-container-entrypoint",
        "--container-remap-root",
        "--container-mounts=" + mount_spec,
        "--container-workdir=" + proof["source"],
        "bash",
        str(package / "cgroup_enter.sh"),
        "env",
        "PYTHONDONTWRITEBYTECODE=1",
        "PYTHONNOUSERSITE=1",
        "HF_HUB_OFFLINE=1",
        "TRANSFORMERS_OFFLINE=1",
        "OMP_NUM_THREADS=" + str(settings["threads_per_rank"]),
        "PYTHONPATH=" + ":".join([*settings["pythonpath"], proof["source"]]),
        "HF_HOME=" + settings["cache_root"] + "/hf-cache",
        "TORCH_HOME=" + settings["cache_root"] + "/torch-cache",
        "HF_MODULES_CACHE=" + settings["cache_root"] + "/hf-modules",
        "XDG_CACHE_HOME=" + settings["cache_root"] + "/cache",
        "VLLM_CACHE_ROOT=" + settings["cache_root"] + "/vllm-cache",
        "TRITON_CACHE_DIR=" + settings["cache_root"] + "/triton-cache",
        "FLASHINFER_WORKSPACE_BASE=" + settings["cache_root"] + "/flashinfer-cache",
        "python3",
        "-s",
        "-m",
        "benchmarks.host_weight_runtime.h3_sharing.trial",
        "--source-proof",
        str(root / "source.json"),
        "--output",
        str(trial),
        "--side",
        side,
        "--producers",
        str(ranks),
        "--numa",
        numa,
        "--reservation-bytes",
        str(memory_bytes),
        "--execute-after-integration-gate",
    ]
    if diagnostic:
        argv.append("--profile-copies")
    if validation:
        argv.append("--validation-only")
    if probe_first:
        argv.append("--probe-first")
    if warmup:
        argv.append("--warmup")
    return argv


def prove_workers(ready: list[dict], job: str) -> dict:
    """Prove every actual rank PID belongs to this fresh host-visible Slurm step."""
    workers = []
    for rank in ready:
        pid = rank["pid"]
        proc = Path("/proc", str(pid))
        assert proc.exists(), ("rank PID is not visible in host /proc; check PID namespace", pid)
        cgroup = (proc / "cgroup").read_text()
        relative = next(line.split(":", 2)[2] for line in cgroup.splitlines() if line.startswith("0::"))
        assert Path(relative).is_absolute() and ".." not in Path(relative).parts
        assert "/job_" + job + "/step_" in relative and relative.endswith("/task_0"), (
            "rank is not in the expected fresh Slurm step",
            pid,
            cgroup,
        )
        leaf = Path("/sys/fs/cgroup") / relative.lstrip("/")
        assert [leaf.stat().st_dev, leaf.stat().st_ino] == rank["identity"], (
            "host/container cgroup inode differs; inspect ready.json mountinfo",
            str(leaf),
            rank,
        )
        assert str(pid) in (leaf / "cgroup.procs").read_text().split()
        workers.append(dict(rank, host_leaf=str(leaf), host_cgroup=cgroup))
    assert len({tuple(rank["identity"]) for rank in workers}) == 1
    assert len({rank["pid"] for rank in workers}) == len(workers)
    return {"workers": workers}


def execute(command_line: list[str], trial: Path) -> dict:
    """Retain command, raw output and exit/error records even when a trial fails."""
    save(trial.with_name(trial.name + "-command.json"), command_line)
    result: dict = {"launch_ns": time.monotonic_ns(), "exit": None}
    position = command_line.index("env") + 1
    command_line = command_line[:position] + ["H3_LAUNCH_NS=" + str(result["launch_ns"])] + command_line[position:]
    with trial.with_name(trial.name + "-srun.log").open("x") as log:
        process = None
        try:
            process = subprocess.Popen(command_line, stdout=log, stderr=subprocess.STDOUT)
            deadline = time.monotonic() + 1200
            while not (trial / "ready.json").exists():
                assert process.poll() is None, ("step failed before ready", process.returncode)
                assert time.monotonic() < deadline, "worker readiness timeout"
                time.sleep(0.2)
            ready = json.loads((trial / "ready.json").read_text())
            save(trial / "host-proof.json", prove_workers(ready, os.environ["SLURM_JOB_ID"]))
            result["exit"] = process.wait(timeout=3600)
        except Exception as error:
            result["error"] = repr(error)
        finally:
            if process is not None and process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=15)
            result["exit"] = None if process is None else process.returncode
            save(trial.with_name(trial.name + "-exit.json"), result)
    return result


def main() -> None:
    """Freeze final-source inputs or print/run an isolated cold-pair schedule."""
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("freeze", "plan", "run"))
    parser.add_argument("--repo", type=Path)
    parser.add_argument("--head")
    parser.add_argument("--root", type=Path, required=True)
    for name in ("config", "request", "assets", "quality"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--ranks", type=int, choices=(1, 2, 4, 8), default=2)
    parser.add_argument("--numa", choices=("one", "two"), default="one")
    parser.add_argument("--cpus", type=int, default=64)
    parser.add_argument("--memory-bytes", type=int, default=1536 * 1024**3)
    parser.add_argument("--pairs", type=int, default=5)
    parser.add_argument("--diagnostic", action="store_true")
    parser.add_argument("--validation", action="store_true")
    parser.add_argument("--warmup", action="store_true")
    parser.add_argument("--probe-first", action="store_true")
    args = parser.parse_args()
    assert os.environ.get("SLURM_JOB_ID") and os.uname().nodename != "vllm-sgp-h20-head", (
        "hashes and workloads require Slurm compute"
    )
    if args.action == "freeze":
        freeze(args.repo, args.head, args.root, args.config, args.request, args.assets, args.quality)
        return
    proof = json.loads((args.root / "source.json").read_text())
    verify_source(proof)
    kind = (
        "validation" if args.validation else "warmup" if args.warmup else "profile" if args.diagnostic else "reported"
    )
    output = args.root / (
        f"n{args.ranks}-{args.numa}-{kind}-" + ("probe-first" if args.probe_first else "request-first")
    )
    order = trial_order(args.pairs, args.diagnostic or args.validation or args.warmup)
    commands = [
        command(
            proof,
            output / f"trial-{index:02d}-{side}",
            side,
            args.ranks,
            args.numa,
            args.cpus,
            args.memory_bytes,
            args.diagnostic,
            validation=args.validation,
            probe_first=args.probe_first,
            warmup=args.warmup,
        )
        for index, side in enumerate(order)
    ]
    print("\n".join(shlex.join(value) for value in commands))
    if args.action == "plan":
        return
    assert os.environ.get("SLURM_JOB_ID"), "run only inside a Slurm allocation"
    assert os.uname().nodename != "vllm-sgp-h20-head"
    output.mkdir(parents=True, exist_ok=False)
    save(
        output / "plan.json",
        dict(
            head=proof["head"],
            ranks=args.ranks,
            numa=args.numa,
            order=order,
            diagnostic=args.diagnostic,
            resource_commands=commands,
        ),
    )
    save(
        output / "environment.json",
        {
            name: subprocess.check_output(value).decode()
            for name, value in (
                ("node", ["scontrol", "show", "node", os.environ["SLURMD_NODENAME"]]),
                ("job", ["scontrol", "show", "job", os.environ["SLURM_JOB_ID"]]),
                ("users", ["squeue", "-w", os.environ["SLURMD_NODENAME"], "-o", "%i %u %t %C %b"]),
                ("numa", ["numactl", "--hardware"]),
                ("gpu_topology", ["nvidia-smi", "topo", "-m"]),
            )
        },
    )
    attempts = []
    for index, value in enumerate(commands):
        trial = output / f"trial-{index:02d}-{order[index]}"
        attempt: dict = {"exit": None}
        try:
            verify_source(proof)
            verify_inventory(proof["runtime_files"])
            verify_inventory(proof["checkpoint_files"])
            attempt = execute(value, trial)
            verify_source(proof)
            verify_inventory(proof["runtime_files"])
            verify_inventory(proof["checkpoint_files"])
            attempt["artifact_verification"] = "passed"
        except Exception as error:
            attempt["error"] = repr(error)
        finally:
            save(trial.with_name(trial.name + "-exit.json"), attempt)
            attempts.append(attempt)
            save(output / "attempts.json", attempts)
    assert all(value["exit"] == 0 and "error" not in value for value in attempts), attempts


if __name__ == "__main__":
    main()
