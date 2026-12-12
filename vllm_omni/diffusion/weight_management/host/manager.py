# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Resource-free host manager entry point and local record sampling."""

from __future__ import annotations

import secrets
import sys
from collections.abc import Mapping
from typing import TYPE_CHECKING

from ..errors import ConfigError, LifecycleError, StackUnavailableError
from . import forksafe
from .admission import admit
from .assignment import assign_collective_groups
from .cohort import CohortClaim, elect_anchor
from .election import Election, ElectionRecord, ElectionResources, SharePlan, elect_shared
from .layout import HostLayout, build_layout
from .local_storage import PrivateHostStorage
from .record import LocalRecord, read_local_record
from .share import assign_groups, build_share_plan, contribution_groups, resolve_roles
from .storage import CompositeHostStorage
from .sysapi import SysApi

if TYPE_CHECKING:
    from ..interfaces import Elections, Fingerprints, HostStorage, StartupContext, Topology
    from ..loader import ExpectedManifest
    from ..offload import PlacementPlan


class HostWeightManagerImpl:
    """Coordinate observations, sharing elections, admission and local storage ownership."""

    def __init__(self, ctx: StartupContext, *, sysapi: SysApi | None = None) -> None:
        """Keep ctx and the chosen OS boundary without sampling or acquiring resources."""
        forksafe.install()
        self._ctx = ctx
        self._sysapi = sysapi if sysapi is not None else SysApi()
        self._layout: HostLayout | None = None
        self._election: Election | None = None
        self._topology: Topology | None = None
        self._share_plan: SharePlan | None = None
        self._fingerprints: Fingerprints | None = None
        self._expected_digest = ""
        self._groups: tuple[tuple[str, ...], ...] = ()
        self._group_digest = ""
        self._admitted = False
        self._allocated = False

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
        layout = build_layout(plan.host_request(), expected_manifest)
        names = frozenset(tensor.name for file in layout.local_files for tensor in file.tensors)
        groups = contribution_groups(names, expected_manifest)
        self._expected_digest = expected_manifest.digest(names)
        self._group_digest = expected_manifest.write_groups_digest()
        self._groups = groups
        self._layout = layout
        return layout

    def _require_layout(self) -> HostLayout:
        """Return the confirmed layout or reject an out-of-order lifecycle call."""
        if self._layout is None or not self._layout._bound:
            raise LifecycleError("host operation requires a confirmed layout")
        return self._layout

    def share_plan(self, topology: Topology, fingerprints: Fingerprints) -> SharePlan:
        """Retain confirmed topology and compute pure local sharing membership."""
        self._require_layout()
        if self._share_plan is not None:
            raise LifecycleError("host sharing plan already computed")
        plan = build_share_plan(topology, fingerprints)
        self._topology = topology
        self._fingerprints = fingerprints
        self._share_plan = plan
        return plan

    def elect(self, share_plan: SharePlan) -> Election:
        """Sample fresh availability and cache the fixed local election decision."""
        layout = self._require_layout()
        if self._election is not None:
            raise LifecycleError("host election already created")
        if share_plan is not self._share_plan or self._topology is None:
            raise LifecycleError("host election requires its confirmed sharing plan")
        topology = self._topology
        local = self.local_record()
        shared = share_plan.set_for(self._ctx.rank)
        if shared is not None:
            cohort = next(
                (item for item in share_plan.cohorts if shared.share_fingerprint in item.share_fingerprints), None
            )

            def finish(claims: Mapping[str, CohortClaim]) -> Election:
                """Complete this set only in the startup selected by its common anchor."""
                claim = None if cohort is None else claims[cohort.digest]
                return elect_shared(
                    shared,
                    deployment_id=share_plan.deployment_id,
                    expected_digest=self._expected_digest,
                    rank=self._ctx.rank,
                    stage_id=topology.stage_id,
                    demand=layout.demand(),
                    available_bytes=local.available_bytes,
                    file_count=len(layout.local_files),
                    member_pids={record.rank: record.pid for record in topology.records},
                    component_digest="" if claim is None else claim.component_digest,
                    owner_startup_id="" if claim is None else claim.owner_startup_id,
                    owner=None if claim is None else claim.owner_startup_id == share_plan.startup_id,
                    cohort_plans=share_plan.cohorts,
                    faults=self._ctx.faults,
                )

            if cohort is None:
                self._election = finish({})
            else:
                resources = ElectionResources()
                claims: tuple[CohortClaim, ...] = ()
                if self._ctx.rank == cohort.anchor_rank:
                    resources.anchor = elect_anchor(cohort, share_plan.deployment_id, share_plan.startup_id)
                    claims = (resources.anchor.claim,)
                record = ElectionRecord(
                    self._ctx.rank,
                    "none",
                    shared.share_fingerprint,
                    None,
                    None,
                    None,
                    None,
                    local.available_bytes,
                    layout.demand(),
                    None,
                )
                self._election = Election(
                    record,
                    shared,
                    resources,
                    cohort_plans=share_plan.cohorts,
                    claims=claims,
                    finish=finish,
                )
            return self._election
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
        self._election = Election(record, cohort_plans=share_plan.cohorts)
        return self._election

    def allocate(self, layout: HostLayout, share_plan: SharePlan, elections: Elections) -> HostStorage:
        """Allocate once and take election resources only after allocation succeeds."""
        if layout is not self._require_layout() or elections.local is not self._election:
            raise LifecycleError("host allocation does not match confirmed layout and election")
        if not self._admitted or self._allocated:
            raise LifecycleError("host allocation requires unused successful admission")
        if share_plan is not self._share_plan or self._topology is None:
            raise LifecycleError("host allocation requires its confirmed sharing plan")
        role = resolve_roles(share_plan, elections.records)[self._ctx.rank]
        shared = share_plan.set_for(self._ctx.rank)
        owners: dict[str, int] = {}
        assert self._fingerprints is not None
        if any(group.collective == "tp" for fingerprint in self._fingerprints for group in fingerprint.write_groups):
            selected = assign_collective_groups(self._topology, share_plan, elections.records, self._fingerprints)
            local_names = frozenset(name for group in self._groups for name in group)
            for group in self._fingerprints[self._ctx.rank].write_groups:
                if (
                    role in ("coordinator", "producer")
                    and group.collective == "tp"
                    and set(group.tensors) <= local_names
                ):
                    assert shared is not None
                    (owner,) = set(shared.members).intersection(selected[group.key])
                    owners.update((name, owner) for name in group.tensors)
        if shared is not None and role in ("coordinator", "producer"):
            sizes = {t.name: t.nbytes for file in layout.local_files for t in file.tensors}
            owners = assign_groups(self._groups, shared.members, sizes, owners)
        if role in ("none", "private") and not layout.sharded:
            private = PrivateHostStorage(layout)
            elections.local.take_resources().close()
            self._allocated = True
            return private
        storage = CompositeHostStorage(
            self._ctx,
            layout,
            self._topology,
            share_plan,
            elections.records,
            self._expected_digest,
            owners,
            self._group_digest,
            self._sysapi,
        )
        storage.adopt_resources(elections.local.take_resources())
        self._allocated = True
        return storage

    def admit(self, topology: Topology, share_plan: SharePlan, elections: Elections, layout: HostLayout) -> None:
        """Admit role-resolved demand using only collected capacity observations."""
        if layout is not self._require_layout() or elections.local is not self._election:
            raise LifecycleError("host admission does not match confirmed layout and election")
        if self._admitted:
            raise LifecycleError("host capacity already admitted")
        admit(topology, share_plan, elections.records)
        self._admitted = True


def create_host_weight_manager(ctx: StartupContext) -> HostWeightManagerImpl:
    """Create the Linux host manager without acquiring system resources."""
    if sys.platform != "linux":
        raise StackUnavailableError("Unified host weight management requires Linux; use --weight-backend legacy")
    return HostWeightManagerImpl(ctx)
