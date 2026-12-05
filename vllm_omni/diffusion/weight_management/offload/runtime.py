# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Local resident runtime with serialized execution, sleep and cleanup."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager
from threading import Lock
from typing import TYPE_CHECKING

import torch

from vllm_omni.diffusion.weight_management.errors import RuntimeFault
from vllm_omni.diffusion.weight_management.startup import ResourceLedger
from vllm_omni.platforms import current_omni_platform

if TYPE_CHECKING:
    from vllm_omni.diffusion.weight_management.offload.transfer import ModuleTransfer


class UnifiedOffloadRuntime:
    """Own a transferred ledger and permit one local operation at a time."""

    def __init__(self, transfer: ModuleTransfer | None = None) -> None:
        """Prepare runtime state before the transaction transfers its ledger."""
        self._ledger: ResourceLedger | None = None
        self._lock = Lock()
        self._closed = False
        self._asleep = False
        self._transfer = transfer

    def grad_mode(self) -> AbstractContextManager[None]:
        """Use inference mode for a runtime with no transfer rings."""
        return torch.inference_mode()

    @contextmanager
    def _operation(self) -> Iterator[None]:
        """Reject overlapping lifecycle/execution operations without waiting."""
        if not self._lock.acquire(blocking=False):
            raise RuntimeFault("resident runtime is already executing or changing state")
        try:
            yield
        finally:
            self._lock.release()

    def _require_live(self) -> None:
        """Reject operations before ledger transfer or after terminal close."""
        if self._closed or self._ledger is None:
            raise RuntimeFault("resident runtime is closed or uncommitted")

    @contextmanager
    def execution(self) -> Iterator[None]:
        """Hold the execution lock and preserve any original forward exception."""
        with self._operation():
            self._require_live()
            if self._asleep:
                raise RuntimeFault("resident runtime is asleep")
            if self._transfer is not None:
                raise RuntimeFault("module execution requires RFC 04-6 runtime hooks")
            yield

    def before_sleep(self) -> None:
        """Empty allocator cache before marking idle resident allocations asleep."""
        with self._operation():
            self._require_live()
            if self._asleep:
                raise RuntimeFault("resident runtime is already asleep")
            current_omni_platform.empty_cache()
            self._asleep = True

    def after_wake(self) -> None:
        """Resume service after the weights pool restores permanent allocations."""
        with self._operation():
            self._require_live()
            if not self._asleep:
                raise RuntimeFault("resident runtime is not asleep")
            self._asleep = False

    def close(self) -> None:
        """Release local resources once, rejecting an active execution."""
        with self._operation():
            if self._closed:
                return
            self._closed = True
            ledger, self._ledger = self._ledger, None
            try:
                if ledger is not None:
                    ledger.close()
            finally:
                self._transfer = None
