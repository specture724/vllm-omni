# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Pure whole-weight sharing identities, replica membership and fixed roles."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from ..errors import LifecycleError, PreflightError
from .record import LocalKey

if TYPE_CHECKING:
    from ..interfaces import Fingerprints, RankFingerprints, Topology
    from ..loader import ExpectedManifest
    from .election import ElectionRecord

LocalRole = Literal["none", "private", "coordinator", "producer", "waiter"]


@dataclass(frozen=True)
class ShareSet:
    """Equivalent local content represented by the lowest replica-local rank."""

    share_fingerprint: str
    socket_name: bytes
    machine: str
    members: tuple[int, ...]
    representative: int


@dataclass(frozen=True)
class SharePlan:
    """Rank-ordered immutable shared membership and private fallback reasons."""

    deployment_id: str
    deployment_scoped: bool
    sets: tuple[ShareSet, ...]
    set_index: tuple[int | None, ...]
    private_reasons: tuple[str | None, ...]

    def set_for(self, rank: int) -> ShareSet | None:
        """Return a rank's sharing set; reject negative and out-of-range ranks."""
        if not 0 <= rank < len(self.set_index):
            raise IndexError(rank)
        index = self.set_index[rank]
        return None if index is None else self.sets[index]


def _is_digest(value: str) -> bool:
    """Recognize the eligible 16-byte lowercase hexadecimal fingerprint form."""
    return len(value) == 32 and all(char in "0123456789abcdef" for char in value)


def sharing_fingerprint(key: LocalKey, fingerprint: RankFingerprints) -> str:
    """Hash complete content/layout and kernel identities without deployment ID."""
    value = [1, key.canonical(), sorted(fingerprint.content_identities.items()), fingerprint.plan_fingerprint]
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
    return hashlib.blake2b(raw, digest_size=16).hexdigest()


def build_share_plan(topology: Topology, fingerprints: Fingerprints) -> SharePlan:
    """Group eligible ranks without opening sockets or observing machine state."""
    ranks = tuple(range(topology.world_size))
    if tuple(fp.rank for fp in fingerprints) != ranks or tuple(record.rank for record in topology.records) != ranks:
        raise LifecycleError("host sharing inputs must cover replica ranks in order")
    if not _is_digest(topology.deployment_id):
        raise LifecycleError("host sharing requires a 32-character lowercase deployment ID")
    grouped: dict[str, list[int]] = {}
    reasons: list[str | None] = [None] * topology.world_size
    indices: list[int | None] = [None] * topology.world_size
    for record, fingerprint in zip(topology.records, fingerprints):
        if not fingerprint.plan_fingerprint:
            continue
        if record.local_key is None:
            reasons[record.rank] = "; ".join(record.unreadable) or "local sharing identity unavailable"
        elif not _is_digest(fingerprint.plan_fingerprint):
            reasons[record.rank] = "host layout is not shareable"
        else:
            digest = sharing_fingerprint(record.local_key, fingerprint)
            grouped.setdefault(digest, []).append(record.rank)
    sets: list[ShareSet] = []
    for digest, members in sorted(grouped.items(), key=lambda item: item[1][0]):
        if len(members) == 1 and not topology.deployment_scoped:
            reasons[members[0]] = "unscoped singleton uses private host storage"
            continue
        for rank in members:
            indices[rank] = len(sets)
        name = b"\0vllm-omni-hwm/" + topology.deployment_id.encode() + b"/" + digest.encode()
        sets.append(ShareSet(digest, name, topology.records[members[0]].machine, tuple(members), members[0]))
    return SharePlan(topology.deployment_id, topology.deployment_scoped, tuple(sets), tuple(indices), tuple(reasons))


def resolve_roles(plan: SharePlan, records: Sequence[ElectionRecord]) -> tuple[LocalRole, ...]:
    """Assign contributions only to members of this replica's elected writer."""
    if tuple(record.rank for record in records) != tuple(range(len(plan.set_index))):
        raise LifecycleError("host elections must cover replica ranks in order")
    roles: list[LocalRole] = ["private" if record.demand.local_bytes else "none" for record in records]
    for share_set in plan.sets:
        representative = records[share_set.representative]
        if representative.outcome not in ("writer", "remote", "private"):
            raise LifecycleError("sharing representative has no election decision")
        if representative.share_fingerprint != share_set.share_fingerprint:
            raise LifecycleError("sharing election fingerprint mismatch")
        for rank in share_set.members:
            if representative.outcome == "writer":
                roles[rank] = "coordinator" if rank == share_set.representative else "producer"
            elif representative.outcome == "remote":
                roles[rank] = "waiter"
            else:
                roles[rank] = "private"
    return tuple(roles)


def contribution_groups(local_names: frozenset[str], expected: ExpectedManifest) -> tuple[tuple[str, ...], ...]:
    """Keep Loader-declared outputs atomic and reject mixed host/device groups."""
    groups = []
    grouped: set[str] = set()
    for group in expected.write_groups:
        selected = local_names.intersection(group.tensors)
        if selected and selected != set(group.tensors):
            raise PreflightError("write group mixes local host and other targets", where=group.key)
        if selected:
            groups.append(tuple(sorted(selected)))
            grouped.update(selected)
    groups.extend((name,) for name in sorted(local_names - grouped))
    return tuple(sorted(groups))


def assign_groups(groups: tuple[tuple[str, ...], ...], members: tuple[int, ...]) -> dict[str, int]:
    """Assign disjoint complete semantic groups after the replica writer election."""
    return {name: members[index % len(members)] for index, group in enumerate(groups) for name in group}
