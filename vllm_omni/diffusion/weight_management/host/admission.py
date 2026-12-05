# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Pure per-machine admission of private weights and bounded host transients."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from ..errors import HostCapacityError
from .election import ElectionRecord

if TYPE_CHECKING:
    from ..interfaces import Topology

logger = logging.getLogger(__name__)


def admit_private(topology: Topology, elections: tuple[ElectionRecord, ...]) -> None:
    """Sum private demand and compare conservative observations before allocation."""
    if len(elections) != topology.world_size or tuple(e.rank for e in elections) != tuple(range(topology.world_size)):
        raise HostCapacityError("election records must cover each replica rank exactly once")
    machines: dict[str, list[int]] = {}
    for record in topology.records:
        machines.setdefault(record.machine, []).append(record.rank)
    for machine, ranks in machines.items():
        demand = 0
        available = []
        for rank in ranks:
            election = elections[rank]
            if election.outcome not in ("none", "private"):
                raise HostCapacityError("basic profile received a shared election outcome")
            terms = election.demand
            demand += (
                terms.local_bytes
                + terms.shard_bytes
                + terms.cold_extra_bytes
                + terms.staging_bytes
                + terms.transient_bytes
            )
            for observation in (topology.records[rank].available_bytes, election.available_bytes):
                if observation is not None:
                    available.append(observation)
        if not available:
            logger.warning("Host capacity unavailable for machine=%s; skipping private admission", machine)
        elif demand > min(available):
            raise HostCapacityError(
                f"private host capacity exceeded: machine={machine}, ranks={ranks}, demand={demand}, "
                f"available={min(available)} (minimum topology/election observation)",
                fix="reduce local replicas or the selected model recipe",
            )
