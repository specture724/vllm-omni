# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Run legacy and resident unified loading in separate, auditable subprocesses."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path

from tests.diffusion.weight_management.baseline.snapshot import Difference, compare_snapshots


def _export(
    mode: str,
    family: str,
    checkpoint: str,
    od_overrides: Mapping[str, object],
    directory: Path,
    device: str,
    timeout: float,
) -> Path:
    """Write request/log/return code separately; propagate nonzero and timeout failures."""
    directory.mkdir(parents=True, exist_ok=True)
    request = directory / f"{mode}-request.json"
    result = directory / f"{mode}-snapshot.json"
    evidence = (request, result, directory / f"{mode}.log", directory / f"{mode}.rc")
    if any(path.exists() for path in evidence):
        raise FileExistsError(f"refusing to overwrite existing {mode} evidence in {directory}")
    request.write_text(
        json.dumps(
            {
                "family": family,
                "checkpoint": checkpoint,
                "od_overrides": dict(od_overrides),
                "device": device,
                "mode": mode,
                "result": str(result),
            },
            sort_keys=True,
        )
    )
    command = [sys.executable, "-m", "tests.diffusion.weight_management.baseline.worker", str(request)]
    if sys.pycache_prefix:
        command[1:1] = ["-X", f"pycache_prefix={sys.pycache_prefix}"]
    returncode = -1
    try:
        with (directory / f"{mode}.log").open("w") as log:
            process = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=timeout, check=False)
        returncode = process.returncode
        process.check_returncode()
    finally:
        (directory / f"{mode}.rc").write_text(f"{returncode}\n")
    return result


def export_legacy_hashes(
    family: str,
    checkpoint: str,
    od_overrides: Mapping[str, object],
    *,
    output_dir: Path | None = None,
    device: str = "cuda",
    timeout: float = 3600,
) -> Path:
    """Save reusable per-tensor legacy snapshots, never overwriting existing evidence."""
    directory = output_dir or Path(tempfile.mkdtemp(prefix="legacy-baseline-"))
    return _export("legacy", family, checkpoint, od_overrides, directory, device, timeout)


def compare_against_legacy(
    family: str,
    checkpoint: str,
    od_overrides: Mapping[str, object],
    *,
    output_dir: Path | None = None,
    device: str = "cuda",
    timeout: float = 3600,
    legacy_hashes: Path | None = None,
) -> tuple[Difference, ...]:
    """Return exact parity differences after isolated loading, optionally reusing legacy hashes.

    Reject cached snapshots for another request/device. Logs and result JSON remain
    in output_dir, or a fresh temporary directory when omitted. Loading failures
    propagate instead of becoming comparison exceptions.
    """
    directory = output_dir or Path(tempfile.mkdtemp(prefix="legacy-comparison-"))
    legacy_path = legacy_hashes or export_legacy_hashes(
        family,
        checkpoint,
        od_overrides,
        output_dir=directory,
        device=device,
        timeout=timeout,
    )
    legacy = json.loads(legacy_path.read_text())
    expected = {"family": family, "checkpoint": checkpoint, "od_overrides": dict(od_overrides), "device": device}
    if legacy["request"] != expected:
        raise ValueError("legacy snapshot request/device differs from this comparison")
    unified_path = _export("unified", family, checkpoint, od_overrides, directory, device, timeout)
    unified = json.loads(unified_path.read_text())
    differences = compare_snapshots(family, legacy["snapshot"], unified["snapshot"])
    (directory / "differences.json").write_text(json.dumps([vars(diff) for diff in differences], indent=2))
    return differences
