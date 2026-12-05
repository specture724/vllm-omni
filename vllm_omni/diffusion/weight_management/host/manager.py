# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Resource-free host manager entry point and local record sampling."""

from __future__ import annotations

import secrets
import sys
from typing import TYPE_CHECKING

from ..errors import ConfigError, LifecycleError, StackUnavailableError
from .election import Election, ElectionRecord, SharePlan
from .layout import HostLayout, build_layout
from .record import LocalRecord, read_local_record
from .sysapi import SysApi

if TYPE_CHECKING:
    from ..interfaces import Fingerprints, StartupContext, Topology
    from ..loader import ExpectedManifest
    from ..offload import PlacementPlan


class HostWeightManagerImpl:
    """Observe this worker's host; later RFC units add layout and storage ownership."""

    def __init__(self, ctx: StartupContext, *, sysapi: SysApi | None = None) -> None:
        """Keep ctx and the chosen OS boundary without sampling or acquiring resources."""
        self._ctx = ctx
        self._sysapi = sysapi if sysapi is not None else SysApi()
        self._layout: HostLayout | None = None
        self._election: Election | None = None

    def local_record(self) -> LocalRecord:
        """Sample fresh values on every call, including the memfd capability probe."""
        return read_local_record(self._ctx.rank, self._sysapi)

    def deployment_id(self) -> tuple[str, bool]:
        """Read a validated deployment ID, or propose a replica-local random ID."""
        value = getattr(self._ctx.od_config, "deployment_id", None)
        if value is None:
            return secrets.token_hex(16), False
        if not isinstance(value, str) or len(value) != 32 or any(c not in "0123456789abcdef" for c in value):
            raise ConfigError("deployment_id must contain exactly 32 lowercase hexadecimal characters")
        return value, True

    def layout(self, plan: PlacementPlan, expected_manifest: ExpectedManifest) -> HostLayout:
        """Cache one validated private layout before election or allocation."""
        if self._layout is not None:
            raise LifecycleError("host layout already computed")
        self._layout = build_layout(plan.host_request(), expected_manifest)
        return self._layout

    def _require_layout(self) -> HostLayout:
        """Return the confirmed layout or reject an out-of-order lifecycle call."""
        if self._layout is None or not self._layout._bound:
            raise LifecycleError("host operation requires a confirmed layout")
        return self._layout

    def share_plan(self, topology: Topology, fingerprints: Fingerprints) -> SharePlan:
        """Choose private storage for each nonempty rank, without shared elections."""
        self._require_layout()
        if tuple(fp.rank for fp in fingerprints) != tuple(range(topology.world_size)):
            raise LifecycleError("host fingerprints must cover replica ranks in order")
        reasons = tuple(
            "basic profile uses private host storage" if fp.plan_fingerprint else None for fp in fingerprints
        )
        return SharePlan(topology.deployment_id, topology.deployment_scoped, (), (None,) * topology.world_size, reasons)

    def elect(self, share_plan: SharePlan) -> Election:
        """Sample fresh availability and cache a resource-free private decision."""
        layout = self._require_layout()
        if self._election is not None:
            raise LifecycleError("host election already created")
        local = self.local_record()
        has_local = bool(layout.local_files)
        record = ElectionRecord(
            self._ctx.rank,
            "private" if has_local else "none",
            None,
            None,
            None,
            None,
            None,
            local.available_bytes,
            layout.demand(),
            share_plan.private_reasons[self._ctx.rank],
        )
        self._election = Election(record)
        return self._election


def create_host_weight_manager(ctx: StartupContext) -> HostWeightManagerImpl:
    """Create the Linux host manager without acquiring system resources."""
    if sys.platform != "linux":
        raise StackUnavailableError(
            "Unified host weight management requires Linux; use --weight-backend legacy"
        )
    return HostWeightManagerImpl(ctx)
