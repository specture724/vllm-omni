# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Resource-free host manager entry point and local record sampling."""

from __future__ import annotations

import secrets
import sys
from typing import TYPE_CHECKING

from ..errors import ConfigError, LifecycleError, StackUnavailableError
from .layout import HostLayout, build_layout
from .record import LocalRecord, read_local_record
from .sysapi import SysApi

if TYPE_CHECKING:
    from ..interfaces import StartupContext
    from ..loader import ExpectedManifest
    from ..offload import PlacementPlan


class HostWeightManagerImpl:
    """Observe this worker's host; later RFC units add layout and storage ownership."""

    def __init__(self, ctx: StartupContext, *, sysapi: SysApi | None = None) -> None:
        """Keep ctx and the chosen OS boundary without sampling or acquiring resources."""
        self._ctx = ctx
        self._sysapi = sysapi if sysapi is not None else SysApi()
        self._layout: HostLayout | None = None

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


def create_host_weight_manager(ctx: StartupContext) -> HostWeightManagerImpl:
    """Create the Linux host manager without acquiring system resources."""
    if sys.platform != "linux":
        raise StackUnavailableError(
            "Unified host weight management requires Linux; use --weight-backend legacy"
        )
    return HostWeightManagerImpl(ctx)
