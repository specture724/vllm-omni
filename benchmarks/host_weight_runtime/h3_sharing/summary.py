# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Interpret complete cold pairs while retaining every failed or diagnostic attempt."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from .observer import validate_quant_work


def spread(values: list[float]) -> dict | None:
    """Report variation without inventing an acceptance threshold."""
    return (
        dict(count=len(values), median=statistics.median(values), min=min(values), max=max(values)) if values else None
    )


def summarize(root: Path) -> dict:
    """Require matching work, source, outputs and five complete adjacent cold pairs."""
    trials, failures = [], []
    names = {path.name[:-10] for path in root.glob("trial-*-exit.json")}
    names.update(path.name for path in root.glob("trial-*") if path.is_dir())
    for name in sorted(names):
        exit_path = root / (name + "-exit.json")
        result_path = root / name / "result.json"
        exit_record = json.loads(exit_path.read_text()) if exit_path.exists() else {"exit": None}
        value = json.loads(result_path.read_text()) if result_path.exists() else {}
        row = dict(
            name=name,
            side=name.rsplit("-", 1)[1],
            exit=exit_record["exit"],
            status=value.get("status", "missing_result"),
            result_path=str(result_path),
        )
        if row["exit"] != 0 or row["status"] != "passed" or "error" in exit_record:
            failures.append(row)
        elif exit_record.get("artifact_verification") != "passed":
            failures.append(dict(row, status="missing_artifact_postproof"))
        elif any(value["configuration"].get(key, False) for key in ("profile_copies", "warmup", "validation_only")):
            failures.append(dict(row, status="diagnostic_profile_excluded"))
        elif value.get("transfer_byte_validation") != "full_dense_payload_bytes" or value.get(
            "host_write_coverage", {}
        ).get("status") not in ("complete_disjoint", "complete_per_rank"):
            failures.append(dict(row, status="missing_full_transfer_or_write_coverage"))
        elif (
            value.get("first_request") != "actual_native_worker_forward"
            or not value.get("outputs")
            or not value.get("canonical_payloads")
        ):
            failures.append(dict(row, status="missing_native_request"))
        else:
            row.update(
                source=value["source"],
                configuration=value["configuration"],
                cache_protocol=value["cache_protocol"],
                outputs={key: item["sha256"] for key, item in value["outputs"].items()},
                canonical_payloads=value["canonical_payloads"],
                probe_first=value["configuration"].get("probe_first", False),
                pure_load_seconds=value["startup"]["seconds"],
                launch_to_ready_seconds=value["launch_to_ready"]["seconds"],
                first_request_seconds=value["request"]["seconds"],
                physical_weight_inventory=value["physical_weight_inventory"],
            )
            begin, end = value["process_launch_ns"], value["startup"]["end_ns"]
            samples = [size for stamp, size in value["memory_current_samples"] if begin <= stamp <= end]
            assert samples, "startup memory sampling missing"
            row["startup_sampled_peak_lower_bound_bytes"] = max(samples)
            stats = [item for item in value["memory_stat_samples"] if begin <= item["monotonic_ns"] <= end]
            assert stats
            row["memory_stat_separate_maxima"] = {
                key: max((item[key] for item in stats if item[key] is not None), default=None)
                for key in ("anon", "file", "shmem", "kernel", "file_without_shmem", "anon_plus_shmem")
            }
            row["common_unit_transfer_windows"] = [
                dict(window, h2d_completed_bytes_per_second=window["h2d_completed_bytes"] / window["seconds"])
                for window in value["common_unit_transfer_windows"]
            ]
            ranks = []
            for log in sorted((root / name).glob("rank-*.jsonl")):
                events = [json.loads(line) for line in log.read_text().splitlines()]
                loads = [item for item in events if item["event"] == "unit_transfer"]
                checks = [item for item in events if item["event"] == "destination_validated"]
                assert len(loads) == len(checks) and loads
                for load, check in zip(loads, checks):
                    assert load["unit"] == check["unit"] and load["bytes"] == check["validated_bytes"]
                    assert check["validation"] == "full_dense_payload_bytes"
                service = next(item for item in events if item["event"] == "in_service")
                assert service["quant_work_proof"]["status"] == "complete"
                ranks.append(
                    dict(
                        rank=loads[0]["rank"],
                        bytes=sum(item["bytes"] for item in loads),
                        work=service["work"],
                        quant_work_proof=service["quant_work_proof"],
                        backend=service["backend"],
                        resources=service["resources"],
                        cuda_peak_allocated=service["cuda_peak_allocated"],
                        cuda_peak_reserved=service["cuda_peak_reserved"],
                        memory=service["memory"],
                        final_manifest_digest=next(
                            item["final_manifest_digest"] for item in events if item["event"] == "seal_end"
                        ),
                    )
                )
            assert len(ranks) == value["configuration"]["producers"]
            validate_quant_work(
                [dict(layer, rank=item["rank"]) for item in ranks for layer in item["quant_work_proof"]["layers"]]
            )
            row["ranks"] = ranks
        trials.append(row)
    pairs = []
    for index in range(0, len(trials) - 1, 2):
        private, shared = trials[index : index + 2]
        if "pure_load_seconds" not in private or "pure_load_seconds" not in shared:
            continue
        assert private["side"] == "private" and shared["side"] == "shared"
        assert private["source"] == shared["source"] and private["cache_protocol"] == shared["cache_protocol"]
        for key in ("producers", "numa", "pin", "base_config", "request", "reservation_bytes", "threads_per_rank"):
            assert private["configuration"][key] == shared["configuration"][key], ("configuration differs", key)
        assert private["outputs"] == shared["outputs"], "actual first-request video/audio differ"
        assert private["canonical_payloads"] == shared["canonical_payloads"], "final canonical payloads differ"
        assert [item["bytes"] for item in private["ranks"]] == [item["bytes"] for item in shared["ranks"]]
        assert [item["final_manifest_digest"] for item in private["ranks"]] == [
            item["final_manifest_digest"] for item in shared["ranks"]
        ]
        pairs.append(
            dict(
                private=private["name"],
                shared=shared["name"],
                pure_load_shared_over_private=shared["pure_load_seconds"] / private["pure_load_seconds"],
                launch_to_ready_shared_over_private=shared["launch_to_ready_seconds"]
                / private["launch_to_ready_seconds"],
                first_request_shared_over_private=shared["first_request_seconds"] / private["first_request_seconds"],
            )
        )
    good = [row for row in trials if "pure_load_seconds" in row]
    return dict(
        verdict="ready_for_interpretation" if len(pairs) >= 5 and not failures else "inconclusive",
        failures=failures,
        trials=trials,
        pairs=pairs,
        distributions={
            key: {side: spread([row[key] for row in good if row["side"] == side]) for side in ("private", "shared")}
            for key in (
                "pure_load_seconds",
                "launch_to_ready_seconds",
                "first_request_seconds",
                "startup_sampled_peak_lower_bound_bytes",
            )
        },
        paired_load_ratios=spread([row["pure_load_shared_over_private"] for row in pairs]),
        limits=[
            "No speed verdict without a separate limiter profile.",
            "Sampled memory.current maxima are lower bounds; instantaneous PSS and VmHWM are separate.",
            "File includes shmem; field maxima are not simultaneous and must not be added.",
            "Shared RSS/PSS is never summed as independent weight copies.",
            "CUDA-event intervals include staging gaps; they are not hardware active-DMA counters.",
            "H2D rates use actual copied bytes completed in the same common Unit window; never add per-rank rates.",
            "Requested Unit payload can already be resident or prefetched; it is not the window's H2D volume.",
            "Warmup/profiling work is excluded; five cold pairs and matching raw outputs are required.",
        ],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    print(json.dumps(summarize(parser.parse_args().root), indent=2))
