# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Select sealed host intervals and keep successful registrations ledger-owned."""

from __future__ import annotations

import logging
import mmap
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from vllm_omni.diffusion.weight_management.errors import CommitError
from vllm_omni.diffusion.weight_management.offload.plan import PlacementPlan
from vllm_omni.diffusion.weight_management.startup import ResourceKind, ResourceLedger
from vllm_omni.platforms.interface import HostRegistrationFailure, OmniPlatform

if TYPE_CHECKING:
    from vllm_omni.diffusion.weight_management.host.local_storage import MemoryRange

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _Interval:
    """One compatible page interval and every admitted Unit touching it."""

    mapping_id: str
    address: int
    length: int
    read_only: bool
    unit_ids: frozenset[str]


@dataclass(frozen=True)
class RegistrationResult:
    """Final whole-Unit direct-copy decisions and surviving registered bytes."""

    registered_units: frozenset[str]
    registered_bytes: int


@dataclass
class _Registration:
    """Ledger handle kept active until the platform successfully unregisters."""

    interval: _Interval
    platform: type[OmniPlatform]
    active: bool = True

    def close(self) -> None:
        """Release one successful registration; failures retain active ownership."""
        if self.active:
            self.platform.unregister_host_range(self.interval.address)
            self.active = False


def prepare_registration(plan: PlacementPlan, platform: type[OmniPlatform]) -> tuple[tuple[bool, bool], bool]:
    """Query support only for pinned Units and conservatively estimate staging need.

    No sealed ranges are available here. Component/dtype partitions bound mapping
    count; exact merged accounting and access checks happen at commit.
    """
    if not plan.units or not plan.pin_cpu_memory:
        return (False, False), bool(plan.units)
    try:
        support = platform.host_registration_support()
    except HostRegistrationFailure:
        logger.warning("host registration capability query failed; using staging", exc_info=True)
        support = (False, False)
    used = 0
    staging = not all(support)
    for unit_id in plan.registration_order:
        unit = plan.units[unit_id]
        estimate = unit.nbytes + 2 * mmap.PAGESIZE * len({plan._tensors[name].dtype for name in unit.tensors})
        if plan.registration_limit_bytes and used + estimate > plan.registration_limit_bytes:
            staging = True
        else:
            used += estimate
    return support, staging


def _merge(intervals: Sequence[_Interval]) -> tuple[_Interval, ...]:
    """Union overlapping or adjacent intervals only within one compatible mapping."""
    merged: list[_Interval] = []
    for interval in sorted(intervals, key=lambda value: (value.mapping_id, value.address)):
        if merged and (
            merged[-1].mapping_id == interval.mapping_id
            and merged[-1].read_only == interval.read_only
            and interval.address <= merged[-1].address + merged[-1].length
        ):
            previous = merged[-1]
            merged[-1] = replace(
                previous,
                length=max(previous.address + previous.length, interval.address + interval.length) - previous.address,
                unit_ids=previous.unit_ids | interval.unit_ids,
            )
        else:
            merged.append(interval)
    return tuple(merged)


def validate_ranges(
    ranges_by_unit: Mapping[str, Sequence[MemoryRange]],
    sources_by_unit: Mapping[str, Sequence[tuple[int, int]]],
) -> dict[str, tuple[_Interval, ...]]:
    """Validate final metadata/source coverage before aligning within mapping bounds.

    Malformed or inconsistent HWM metadata raises CommitError and never falls back.
    """
    mappings: dict[str, tuple[int, int, str, bool]] = {}
    result = {}
    for unit_id, ranges in ranges_by_unit.items():
        intervals = []
        for span in ranges:
            mapping = span.mapping
            end = mapping.address + mapping.length
            metadata = (mapping.address, mapping.length, mapping.kind, span.read_only)
            if (
                not mapping.mapping_id
                or mapping.address <= 0
                or mapping.address % mmap.PAGESIZE
                or mapping.length <= 0
                or span.length < 0
                or span.address < mapping.address
                or span.address + span.length > end
                or mappings.setdefault(mapping.mapping_id, metadata) != metadata
            ):
                raise CommitError("invalid or inconsistent host mapping range", where=unit_id)
            if span.length:
                start = max(mapping.address, span.address // mmap.PAGESIZE * mmap.PAGESIZE)
                stop = min(end, (span.address + span.length + mmap.PAGESIZE - 1) // mmap.PAGESIZE * mmap.PAGESIZE)
                intervals.append(
                    _Interval(mapping.mapping_id, start, stop - start, span.read_only, frozenset({unit_id}))
                )
        for address, length in sources_by_unit[unit_id]:
            covered = address
            for span in sorted(ranges, key=lambda value: value.address):
                if span.address <= covered < span.address + span.length:
                    covered = max(covered, span.address + span.length)
            if length and covered < address + length:
                raise CommitError("final host source is outside its sealed ranges", where=unit_id)
        result[unit_id] = _merge(intervals)
    return result


def commit_registration(
    plan: PlacementPlan,
    ranges_by_unit: Mapping[str, Sequence[MemoryRange]],
    sources_by_unit: Mapping[str, Sequence[tuple[int, int]]],
    support: tuple[bool, bool],
    ledger: ResourceLedger,
    platform: type[OmniPlatform],
    before_register: Callable[[], None],
) -> RegistrationResult:
    """Register whole Units within the unique-byte limit and ledger-own each success.

    Only platform capability/register/verification failures permit staging. Rollback
    and metadata failures propagate to the transaction while preserving ownership.
    """
    normalized = validate_ranges(ranges_by_unit, sources_by_unit) if plan.pin_cpu_memory else {}
    selected: tuple[_Interval, ...] = ()
    direct: set[str] = set()
    reasons: dict[str, str] = {}
    for unit_id in plan.registration_order:
        if not plan.pin_cpu_memory:
            reasons[unit_id] = "pin_disabled"
            continue
        intervals = normalized[unit_id]
        if any(not support[int(interval.read_only)] for interval in intervals):
            reasons[unit_id] = "unsupported"
            continue
        tentative = _merge((*selected, *intervals))
        if (
            plan.registration_limit_bytes
            and sum(interval.length for interval in tentative) > plan.registration_limit_bytes
        ):
            reasons[unit_id] = "limit"
            continue
        selected = tentative
        direct.add(unit_id)
    handles = []
    for interval in selected:
        before_register()
        try:
            platform.register_host_range(interval.address, interval.length, read_only=interval.read_only)
        except HostRegistrationFailure:
            logger.warning(
                "host registration failed at address=%s bytes=%s", interval.address, interval.length, exc_info=True
            )
            direct.difference_update(interval.unit_ids)
            reasons.update((unit_id, "failed") for unit_id in interval.unit_ids)
            continue
        handle = _Registration(interval, platform)
        ledger.register(handle, ResourceKind.REGISTRATION, handle.close)
        handles.append(handle)
        try:
            first = platform.host_range_is_pinned(interval.address)
            last = platform.host_range_is_pinned(interval.address + interval.length - 1)
            pinned = first and last
        except HostRegistrationFailure:
            logger.warning("host registration verification failed at address=%s", interval.address, exc_info=True)
            pinned = False
        if not pinned:
            logger.warning(
                "host interval failed pinned verification at address=%s bytes=%s", interval.address, interval.length
            )
            handle.close()
            direct.difference_update(interval.unit_ids)
            reasons.update((unit_id, "failed") for unit_id in interval.unit_ids)
    for handle in handles:
        if handle.active and not handle.interval.unit_ids.intersection(direct):
            handle.close()
    registered_bytes = sum(handle.interval.length for handle in handles if handle.active)
    for unit_id in plan.registration_order:
        from vllm_omni.diffusion.weight_management.observability import log_event

        log_event(
            logger,
            "unit_transfer",
            unit=unit_id,
            path="registered" if unit_id in direct else "staging",
            reason=reasons.get(unit_id, ""),
            bytes=plan.units[unit_id].nbytes,
        )
    logger.info("host-registration registered_bytes=%s", registered_bytes)
    return RegistrationResult(frozenset(direct), registered_bytes)
