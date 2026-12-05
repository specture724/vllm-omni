# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Resource-free host manager entry point and local record sampling."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from ..errors import StackUnavailableError
from .record import LocalRecord, read_local_record
from .sysapi import SysApi

if TYPE_CHECKING:
    from ..interfaces import StartupContext


class HostWeightManagerImpl:
    """Observe this worker's host; later RFC units add layout and storage ownership."""

    def __init__(self, ctx: StartupContext, *, sysapi: SysApi | None = None) -> None:
        """Keep ctx and the chosen OS boundary without sampling or acquiring resources."""
        self._ctx = ctx
        self._sysapi = sysapi if sysapi is not None else SysApi()

    def local_record(self) -> LocalRecord:
        """Sample fresh values on every call, including the memfd capability probe."""
        return read_local_record(self._ctx.rank, self._sysapi)


def create_host_weight_manager(ctx: StartupContext) -> HostWeightManagerImpl:
    """Create the Linux host manager without acquiring system resources."""
    if sys.platform != "linux":
        raise StackUnavailableError(
            "Unified host weight management requires Linux; use --weight-backend legacy"
        )
    return HostWeightManagerImpl(ctx)
