# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Registered or bounded staged copies and live bindings for rank-local Units."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field

import torch

from vllm_omni.diffusion.weight_management.errors import LifecycleError, RuntimeFault
from vllm_omni.diffusion.weight_management.interfaces import StartupContext
from vllm_omni.diffusion.weight_management.offload.plan import PlacementPlan, TensorExtent, Unit, unit_layout
from vllm_omni.diffusion.weight_management.startup import ResourceKind, ResourceLedger
from vllm_omni.platforms import current_omni_platform

logger = logging.getLogger(__name__)


@dataclass
class _Stage:
    """One reusable CPU chunk and the completion event protecting its contents."""

    buffer: torch.Tensor | None = None
    event: torch.Event | None = None

    def wait(self) -> None:
        """Wait before CPU overwrite and release the completed event reference."""
        event, self.event = self.event, None
        try:
            if event is not None:
                event.synchronize()
        finally:
            event = None

    def close(self) -> None:
        """Drain the chunk before dropping its pinned allocation, even on failure."""
        try:
            self.wait()
        finally:
            self.buffer = None


@dataclass
class _Binding:
    """Independent host storage plus the stable canonical/alias tensor objects."""

    source: torch.Tensor | None
    targets: tuple[torch.Tensor, ...]
    placeholder: torch.Tensor

    def empty(self) -> None:
        """Detach every live alias from device or host storage without replacement."""
        for target in self.targets:
            target.data = self.placeholder

    def close(self) -> None:
        """Detach live aliases before dropping this Unit's final host view."""
        try:
            self.empty()
        finally:
            self.source = None
            self.targets = ()


@dataclass
class _UnitState:
    """One planned allocation and its temporary typed tensor views."""

    unit: Unit
    layout: tuple[tuple[TensorExtent, int], ...]
    buffer: torch.Tensor | None = None
    views: dict[str, torch.Tensor] = field(default_factory=dict)

    def close(self) -> None:
        """Release retained typed views before their backing allocation."""
        self.views.clear()
        self.buffer = None


class ModuleTransfer:
    """Own shared staging and lazily allocated module storage without writeback."""

    def __init__(self, ctx: StartupContext, plan: PlacementPlan, *, staging: bool = True) -> None:
        """Prepare Unit storage; allocate admitted staging only when currently needed."""
        self._ctx = ctx
        self._plan = plan
        self._ledger = ResourceLedger()
        self._closed = False
        self._bound = False
        self._registered_units: frozenset[str] = frozenset()
        self._position = 0
        self._staging: list[_Stage] = []
        self._bindings: dict[str, _Binding] = {}
        self._units: dict[str, _UnitState] = {}
        self._placeholders: dict[torch.dtype, torch.Tensor] = {}
        self._ledger.register(self, ResourceKind.INFLIGHT, self.drain)
        try:
            for unit in plan.units.values():
                layout, size = unit_layout(tuple(plan._tensors[name] for name in unit.tensors))
                if size != unit.device_bytes:
                    raise LifecycleError("module Unit layout differs from its admitted allocation", where=unit.unit_id)
                state = _UnitState(unit, layout)
                self._units[unit.unit_id] = state
                self._ledger.register(state, ResourceKind.DEVICE, state.close)
            if staging:
                self.ensure_staging()
        except BaseException:
            try:
                self.close()
            except Exception:
                logger.exception("module transfer preparation cleanup failed")
            raise

    def ensure_staging(self) -> None:
        """Allocate two bounded buffers once; partial failure remains ledger-owned."""
        self._require_live()
        if self._staging:
            return
        for _ in range(2):
            stage = _Stage()
            self._staging.append(stage)
            self._ledger.register(stage, ResourceKind.INFLIGHT, stage.close)
            stage.buffer = torch.empty(
                self._plan.host_request().staging_bytes // 2,
                dtype=torch.uint8,
                device="cpu",
                pin_memory=self._plan.pin_cpu_memory,
            )

    def _require_live(self) -> None:
        """Reject operations after terminal cleanup."""
        if self._closed:
            raise LifecycleError("module transfer is closed")

    def bind(
        self,
        live: Callable[[str], tuple[torch.Tensor, ...]],
        registered_units: frozenset[str] = frozenset(),
    ) -> None:
        """Capture sealed final host views before publishing execution-device placeholders."""
        self._require_live()
        if self._bound:
            raise LifecycleError("module transfer bindings already committed")
        self._registered_units = registered_units
        source = None
        try:
            for state in self._units.values():
                for name in state.unit.tensors:
                    decl = self._plan._tensors[name]
                    targets = tuple({id(t): t for alias in (name, *decl.aliases) for t in live(alias)}.values())
                    source = live(name)[0].detach()
                    if source.dtype not in self._placeholders:
                        self._placeholders[source.dtype] = torch.empty(0, dtype=source.dtype, device=self._ctx.device)
                    binding = _Binding(source, targets, self._placeholders[source.dtype])
                    self._bindings[name] = binding
                    self._ledger.register(binding, ResourceKind.PLACEHOLDER, binding.close)
                    source = None
            for binding in self._bindings.values():
                binding.empty()
            self._bound = True
        except BaseException:
            source = None
            try:
                self.close()
            except Exception:
                logger.exception("module transfer binding cleanup failed")
            raise

    def _unit(self, unit_id: str) -> _UnitState:
        """Resolve one committed Unit, preserving useful lifecycle diagnostics."""
        self._require_live()
        if not self._bound:
            raise LifecycleError("module transfer has no committed host bindings")
        try:
            return self._units[unit_id]
        except KeyError as exc:
            raise LifecycleError("unknown module Unit", where=unit_id) from exc

    def resident(self, unit_id: str) -> bool:
        """Report whether a committed Unit currently owns a device allocation."""
        return self._unit(unit_id).buffer is not None

    def _wait(self) -> None:
        """Make both staged copies complete before model binding or teardown."""
        for stage in self._staging:
            stage.wait()

    def drain(self) -> None:
        """Wait for copies and compute before shutdown releases device storage."""
        if self._closed:
            return
        self._wait()
        if self._ctx.device.type != "cpu":
            current_omni_platform.synchronize()

    def _release(self, state: _UnitState) -> None:
        """Restore every alias to placeholders before releasing a Unit allocation."""
        try:
            for name in state.unit.tensors:
                self._bindings[name].empty()
        finally:
            state.close()

    def _copy_registered(self, state: _UnitState) -> None:
        """Coalesce adjacent host/device byte spans and enqueue nonblocking copies."""
        spans: list[tuple[torch.Tensor, int]] = []
        source = raw = previous = None
        try:
            assert state.buffer is not None
            for extent, offset in state.layout:
                source = self._bindings[extent.name].source
                assert source is not None
                raw = source.as_strided((extent.nbytes // extent.dtype.itemsize,), (1,)).view(torch.uint8)
                if not extent.nbytes:
                    continue
                if spans:
                    previous, start = spans[-1]
                    if (
                        previous.untyped_storage().data_ptr() == raw.untyped_storage().data_ptr()
                        and previous.data_ptr() + previous.numel() == raw.data_ptr()
                        and start + previous.numel() == offset
                    ):
                        spans[-1] = (previous.as_strided((previous.numel() + raw.numel(),), (1,)), start)
                        continue
                spans.append((raw, offset))
            for raw, offset in spans:
                state.buffer.narrow(0, offset, raw.numel()).copy_(raw, non_blocking=True)
        finally:
            spans.clear()
            source = raw = previous = None

    def load(self, unit_id: str) -> None:
        """Copy retained host spans directly or through bounded chunks on the compute stream."""
        state = self._unit(unit_id)
        if state.buffer is not None:
            return
        source = raw = target = chunk = incoming = outgoing = None
        try:
            state.buffer = torch.empty(state.unit.device_bytes, dtype=torch.uint8, device=self._ctx.device)
            for extent, offset in state.layout:
                state.views[extent.name] = (
                    state.buffer.narrow(0, offset, extent.nbytes)
                    .view(extent.dtype)
                    .as_strided(extent.shape, extent.stride)
                )
            if unit_id in self._registered_units:
                self._copy_registered(state)
            else:
                for extent, _ in state.layout:
                    source = self._bindings[extent.name].source
                    assert source is not None
                    raw = source.as_strided((extent.nbytes // extent.dtype.itemsize,), (1,)).view(torch.uint8)
                    target = (
                        state.views[extent.name]
                        .as_strided((extent.nbytes // extent.dtype.itemsize,), (1,))
                        .view(torch.uint8)
                    )
                    for start in range(0, extent.nbytes, self._plan.host_request().staging_bytes // 2):
                        stage = self._staging[self._position % 2]
                        stage.wait()
                        assert stage.buffer is not None
                        size = min(stage.buffer.numel(), extent.nbytes - start)
                        chunk, incoming, outgoing = (
                            stage.buffer[:size],
                            raw[start : start + size],
                            target[start : start + size],
                        )
                        chunk.copy_(incoming)
                        outgoing.copy_(chunk, non_blocking=self._plan.pin_cpu_memory)
                        if self._plan.pin_cpu_memory:
                            stage.event = current_omni_platform.record_device_event()
                            if stage.event is None:
                                current_omni_platform.synchronize()
                        self._position += 1
            self._wait()
            for name in state.unit.tensors:
                for tensor in self._bindings[name].targets:
                    tensor.data = state.views[name]
        except BaseException as exc:
            try:
                if self._ctx.device.type != "cpu":
                    current_omni_platform.synchronize()
                else:
                    self._wait()
            except Exception:
                logger.exception("module transfer drain failed")
            try:
                self._release(state)
            except Exception:
                logger.exception("module transfer release failed")
            if not isinstance(exc, Exception):
                raise
            raise RuntimeFault("module transfer failed", component=state.unit.component) from exc
        finally:
            source = raw = target = chunk = incoming = outgoing = None

    def release(self, unit_id: str) -> None:
        """Drop device storage after its compute completes, with no host writeback."""
        state = self._unit(unit_id)
        if state.buffer is not None:
            if self._ctx.device.type != "cpu":
                current_omni_platform.synchronize()
            self._release(state)

    def close(self) -> None:
        """Drain and release all local allocations once, even after partial binding."""
        if self._closed:
            return
        try:
            self._ledger.close()
        finally:
            self._closed = True
            self._bindings.clear()
            self._units.clear()
            self._staging.clear()
            self._placeholders.clear()
