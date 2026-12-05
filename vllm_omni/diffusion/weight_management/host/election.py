# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Resource-free private sharing plans and election records for the basic profile."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from .layout import HostDemand


@dataclass(frozen=True)
class SharePlan:
    """Rank-ordered private outcomes; this profile creates no shared sets."""

    deployment_id: str
    deployment_scoped: bool
    sets: tuple[()]
    set_index: tuple[None, ...]
    private_reasons: tuple[str | None, ...]

    def set_for(self, rank: int) -> None:
        """Return no shared set; invalid ranks raise IndexError."""
        if not 0 <= rank < len(self.set_index):
            raise IndexError(rank)
        return None


@dataclass(frozen=True)
class ElectionRecord:
    """Picklable private demand and fresh availability for point-1 admission."""

    rank: int
    outcome: Literal["none", "private"]
    share_fingerprint: None
    writer_pid: None
    writer_stage_id: None
    remote_sealed: None
    remote_bytes_remaining: None
    available_bytes: int | None
    demand: HostDemand
    reason: str | None


class Election:
    """Own a private decision with no socket, thread or file resources."""

    share_set: None = None

    def __init__(self, record: ElectionRecord) -> None:
        """Retain an immutable result for startup confirmation."""
        self._record = record
        self.outcome = record.outcome

    def record(self) -> ElectionRecord:
        """Return the same demand snapshot without another system read."""
        return self._record

    def close(self) -> None:
        """Release no resources; private elections are safe to close repeatedly."""
