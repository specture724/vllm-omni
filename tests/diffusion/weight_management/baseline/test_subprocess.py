# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Separate processes exercise normal legacy and complete resident unified startup."""

import json
import subprocess

import pytest

from tests.diffusion.weight_management.baseline import compare_against_legacy, export_legacy_hashes
from tests.diffusion.weight_management.baseline.fixture_family import generate_checkpoint

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]
FAMILY = "tests.diffusion.weight_management.baseline.fixture_family.TinyPipeline"


def test_independent_family_parity_and_reusable_legacy_hashes(tmp_path):
    """Actual native loading/finalization yields equal state and durable process evidence."""
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    generate_checkpoint(checkpoint)
    output = tmp_path / "comparison"
    legacy = export_legacy_hashes(FAMILY, str(checkpoint), {"dtype": "float32"}, output_dir=output, device="cpu")
    assert (
        compare_against_legacy(
            FAMILY, str(checkpoint), {"dtype": "float32"}, output_dir=output, device="cpu", legacy_hashes=legacy
        )
        == ()
    )
    for mode in ("legacy", "unified"):
        assert (output / f"{mode}.rc").read_text() == "0\n"
        result = json.loads((output / f"{mode}-snapshot.json").read_text())
        assert result["sources_before"] == result["sources_after"]
        assert result["snapshot"]["tensors"]["external.table"]["kind"] == "data"
        assert result["snapshot"]["tensors"]["part.derived"]["kind"] == "nonpersistent_buffer"
    with pytest.raises(ValueError, match="request/device"):
        compare_against_legacy(FAMILY, str(checkpoint), {"dtype": "bfloat16"}, device="cpu", legacy_hashes=legacy)
    with pytest.raises(FileExistsError):
        export_legacy_hashes(FAMILY, str(checkpoint), {"dtype": "float32"}, output_dir=output, device="cpu")


def test_worker_failure_is_not_a_parity_exception(tmp_path):
    """A failed legacy load retains its nonzero return code and original traceback."""
    with pytest.raises(subprocess.CalledProcessError):
        export_legacy_hashes(FAMILY, str(tmp_path / "missing"), {}, output_dir=tmp_path, device="cpu")
    assert (tmp_path / "legacy.rc").read_text() != "0\n"
    assert "Traceback" in (tmp_path / "legacy.log").read_text()
    with pytest.raises(FileExistsError):
        export_legacy_hashes(FAMILY, str(tmp_path / "missing"), {}, output_dir=tmp_path, device="cpu")


def test_existing_failed_mode_evidence_is_preserved(tmp_path):
    """A prior failed mode's log blocks another export before spawning a worker."""
    log = tmp_path / "legacy.log"
    log.write_text("original failure")
    with pytest.raises(FileExistsError):
        export_legacy_hashes(FAMILY, "unused", {}, output_dir=tmp_path, device="cpu")
    assert log.read_text() == "original failure"
