# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Serialized resident/module execution, role-driven yielding and local cleanup."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager
from threading import Lock, get_ident
from typing import TYPE_CHECKING

import torch

from vllm_omni.diffusion.weight_management.errors import RuntimeFault
from vllm_omni.diffusion.weight_management.startup import ResourceLedger
from vllm_omni.platforms import current_omni_platform

if TYPE_CHECKING:
    from vllm_omni.diffusion.weight_management.offload.plan import PlacementPlan
    from vllm_omni.diffusion.weight_management.offload.transfer import UnitTransfer

logger = logging.getLogger(__name__)


class UnifiedOffloadRuntime:
    """Own a transferred ledger and permit one local operation at a time."""

    def __init__(self, plan: PlacementPlan, transfer: UnitTransfer | None = None) -> None:
        """Prepare runtime state before the transaction transfers its ledger."""
        self._ledger: ResourceLedger | None = None
        self._lock = Lock()
        self._closed = False
        self._asleep = False
        self._transfer = transfer
        self._plan = plan
        self._execution_thread: int | None = None
        self._last_component: str | None = None
        self._depths = {unit_id: 0 for unit_id in plan.units}

    def grad_mode(self) -> AbstractContextManager[None]:
        """Preserve ring/HSDP version counters; use inference mode for module paths."""
        return (
            torch.no_grad()
            if self._plan.rings or any(c.hsdp_managed for c in self._plan.components.values())
            else torch.inference_mode()
        )

    def _require_execution(self, component: str, path: str) -> None:
        """Authorize hooks only on the thread owning the active execution scope."""
        self._require_live()
        if self._execution_thread != get_ident():
            raise RuntimeFault("managed module called outside runtime.execution()", component=component, where=path)

    def _yield_component(self, component: str) -> None:
        """Release an idle component and empty allocator cache once after its Units."""
        if self._transfer is None:
            return
        released = False
        for unit_id in self._plan.components[component].units:
            if self._depths[unit_id]:
                raise RuntimeFault("cannot yield an executing Unit", component=component, where=unit_id)
            if self._transfer.resident(unit_id):
                self._transfer.release(unit_id)
                released = True
        if released:
            current_omni_platform.empty_cache()

    def use_component(self, component: str, path: str) -> None:
        """Yield all local victims before recording a changed component use."""
        self._require_execution(component, path)
        if self._transfer is None or component == self._last_component:
            return
        victims = {
            self._plan.units[unit_id].component
            for unit_id, yielders in self._plan.yielders.items()
            if component in yielders and self._transfer.resident(unit_id)
        }
        for victim in victims:
            if any(self._depths[unit_id] for unit_id in self._plan.components[victim].units):
                raise RuntimeFault(
                    f"component {component!r} cannot yield executing component {victim!r}",
                    component=component,
                    where=path,
                )
        if victims and current_omni_platform.is_graph_capturing():
            raise RuntimeFault("component yielding is unavailable during capture", component=component, where=path)
        for victim in sorted(victims):
            self._yield_component(victim)
        self._last_component = component

    def enter_unit(self, unit_id: str, path: str) -> None:
        """Load an idle use Unit before entering its nested forward depth."""
        unit = self._plan.units[unit_id]
        self._require_execution(unit.component, path)
        if current_omni_platform.is_graph_capturing():
            raise RuntimeFault("module use is unavailable during capture", component=unit.component, where=path)
        self.use_component(unit.component, path)
        assert self._transfer is not None
        self._transfer.load(unit_id)
        self._depths[unit_id] += 1

    def exit_unit(self, unit_id: str) -> None:
        """Leave exactly one successful pre-forward entry, including exceptional exits."""
        if self._depths[unit_id] <= 0:
            raise RuntimeFault("module Unit depth underflow", where=unit_id)
        self._depths[unit_id] -= 1

    def _yield_all(self, *, reset_depths: bool = False) -> None:
        """Attempt all local releases and preserve cleanup cancellation precedence."""
        if reset_depths:
            for unit_id in self._depths:
                self._depths[unit_id] = 0
        failures: list[BaseException] = []
        for component in self._plan.components:
            try:
                self._yield_component(component)
            except BaseException as exc:
                failures.append(exc)
        self._last_component = None
        if failures:
            cancellation = next((failure for failure in failures if not isinstance(failure, Exception)), None)
            first = cancellation if cancellation is not None else failures[0]
            for failure in failures:
                if failure is not first:
                    logger.error("module release failed: %s", failure, exc_info=failure)
            if cancellation is not None:
                raise cancellation
            raise RuntimeFault("module release cleanup failed") from first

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
            self._execution_thread = get_ident()
            try:
                yield
            except BaseException:
                try:
                    self._yield_all(reset_depths=True)
                except Exception:
                    logger.exception("runtime forward recovery failed")
                raise
            finally:
                self._execution_thread = None

    def before_sleep(self) -> None:
        """Empty allocator cache before marking idle resident allocations asleep."""
        with self._operation():
            self._require_live()
            if self._asleep:
                raise RuntimeFault("resident runtime is already asleep")
            self._yield_all()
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
            self._execution_thread = None
            self._last_component = None
            ledger, self._ledger = self._ledger, None
            try:
                if ledger is not None:
                    ledger.close()
            finally:
                self._transfer = None
                self._depths.clear()
