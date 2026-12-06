# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""One-copy memfd storage with disjoint replica producers and sealed RO handoff."""

from __future__ import annotations

import gc
import logging
import os
import struct
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import torch

from ..errors import AllocationError, FinalizeError, LifecycleError, WriteError
from ..observability import log_event
from . import forksafe
from .election import ElectionRecord, ElectionResources
from .layout import HostLayout, LocalFileLayout
from .local_storage import (
    MemoryRange,
    PrivateHostStorage,
    mapping_views,
    merged_ranges,
    rebind_to_view,
    validate_final,
    validate_host_names,
)
from .protocol import (
    HandoffReceiver,
    ProtocolError,
    close_fds,
    make_packet,
    peer_credentials,
    receive_packet,
    send_packet,
)
from .shard_storage import ShardHostStorage
from .share import SharePlan, data_endpoint, resolve_roles
from .sysapi import REQUIRED_SEALS, HostMapping, SysApi

if TYPE_CHECKING:
    from ..interfaces import StartupContext, Topology
    from ..loader import FinalManifest
    from ..offload import Unit

COMPLETION_TIMEOUT_SECONDS = 60.0


@dataclass
class _SharedFile:
    """Storage-owned descriptors and mappings for one component/dtype file."""

    layout: LocalFileLayout
    writable_fd: int = -1
    readonly_fd: int = -1
    writable: HostMapping | None = None
    readonly: HostMapping | None = None


class CompositeHostStorage:
    """Own component/dtype memory files and their shared election resources."""

    def __init__(
        self,
        ctx: StartupContext,
        layout: HostLayout,
        topology: Topology,
        share_plan: SharePlan,
        elections: tuple[ElectionRecord, ...],
        expected_digest: str,
        owners: dict[str, int],
        group_digest: str,
        sysapi: SysApi,
    ) -> None:
        """Allocate coordinator memfds or metadata only for producer/waiter ranks."""
        self._ctx = ctx
        self._layout = layout
        self._topology = topology
        self._set = share_plan.set_for(ctx.rank)
        self._role = resolve_roles(share_plan, elections)[ctx.rank]
        self._writer = None if self._set is None else elections[self._set.representative]
        self._expected_digest = expected_digest
        self._group_digest = group_digest
        self._sysapi = sysapi
        self._pid = os.getpid()
        self._closed = self._connected = self._sealed = self._sealing = False
        self._resources: ElectionResources | None = None
        self._files: dict[str, _SharedFile] = {}
        self._views: dict[str, torch.Tensor] = {}
        self._ranges: dict[str, MemoryRange] = {}
        self._written: set[str] = set()
        self._private: PrivateHostStorage | None = None
        self._shards: ShardHostStorage | None = None
        self._shard_names = frozenset(t.name for c in layout.sharded for t in c.tensors)
        self._local_names = frozenset(t.name for f in layout.local_files for t in f.tensors)
        self._owned = frozenset(
            name for name, owner in owners.items() if owner == ctx.rank and self._role in ("coordinator", "producer")
        )
        views: dict[str, torch.Tensor] = {}
        try:
            if self._role in ("none", "private"):
                if layout.local_files:
                    self._private = PrivateHostStorage(layout)
            else:
                self._views = {
                    tensor.name: torch.empty_strided(tensor.shape, tensor.stride, dtype=tensor.dtype, device="meta")
                    for file in layout.local_files
                    for tensor in file.tensors
                }
            if layout.sharded:
                self._shards = ShardHostStorage(layout, sysapi)
            if self._role == "coordinator":
                if ctx.faults is not None:
                    ctx.faults.hit("hwm_allocate_memfd", ctx.rank)
                for file in layout.local_files:
                    owned = _SharedFile(file)
                    self._files[file.key] = owned
                    owned.writable_fd = sysapi.create_memfd(file.key, file.size)
                    owned.writable = sysapi.map_file(owned.writable_fd, file.size, read_only=False)
                    owned.writable[:8] = struct.pack("<Q", len(file.header))
                    owned.writable[8 : 8 + len(file.header)] = file.header
                    views, ranges = mapping_views(file, owned.writable, "shared", names=self._owned)
                    self._views.update(views)
                    self._ranges.update(ranges)
            for component in sorted({tensor.component for file in layout.local_files for tensor in file.tensors}):
                log_event(
                    logging.getLogger(__name__),
                    "host_share",
                    component=component,
                    shared=self._role not in ("none", "private"),
                    reason=elections[ctx.rank].reason,
                    role="writer"
                    if self._role in ("coordinator", "producer")
                    else "waiter"
                    if self._role == "waiter"
                    else "private",
                    writer_pid=None if self._writer is None else self._writer.writer_pid,
                    socket=None if self._set is None else self._set.socket_name.replace(b"\0", b"@").decode(),
                )
        except BaseException as error:
            views.clear()
            self.close()
            if not isinstance(error, Exception):
                raise
            raise AllocationError("shared host allocation failed") from error

    def adopt_resources(self, resources: ElectionResources) -> None:
        """Take the election owner after the complete local allocation succeeded."""
        self._resources = resources

    def _require_live(self) -> None:
        """Reject closed or fork-inherited storage without touching absent mappings."""
        if self._closed or self._pid != os.getpid():
            raise LifecycleError("host storage is closed or belongs to another process")

    def _require_writable(self) -> None:
        """Require the connected write phase before sealing begins."""
        self._require_live()
        if not self._connected or self._sealed or self._sealing:
            raise LifecycleError("host writes require connected unsealed storage")

    def _connect(self, access: str) -> None:
        """Authenticate STATUS against the fixed writer before retaining a peer."""
        assert self._set is not None and self._writer is not None and self._resources is not None
        if self._writer.writer_pid is None or self._writer.writer_stage_id is None:
            raise LifecycleError("fixed shared writer identity is missing")
        connection = forksafe.create_socket()
        self._resources.connection = connection
        connection.settimeout(COMPLETION_TIMEOUT_SECONDS)
        connection.connect(data_endpoint(self._set, self._writer.owner_startup_id))
        pid, _, _ = peer_credentials(connection, expected_pid=self._writer.writer_pid)
        send_packet(
            connection,
            make_packet(
                "HELLO",
                deployment_id=self._topology.deployment_id,
                share_fingerprint=self._set.share_fingerprint,
                expected_digest=self._expected_digest,
                pid=os.getpid(),
                stage_id=self._topology.stage_id,
                rank=self._ctx.rank,
                access=access,
                component_digest=self._writer.component_digest,
                owner_startup_id=self._writer.owner_startup_id,
            ),
        )
        packet = receive_packet(connection)
        status = packet.message
        close_fds(packet.fds)
        if (
            status["type"] != "STATUS"
            or status["writer_pid"] != pid
            or status["component_digest"] != self._writer.component_digest
            or status["owner_startup_id"] != self._writer.owner_startup_id
            or status["writer_stage_id"] != self._writer.writer_stage_id
            or (access == "producer" and status["writer_rank"] != self._set.representative)
            or status["total_bytes"] != self._layout.demand().local_bytes
            or status["file_count"] != len(self._layout.local_files)
            or cast(int, status["bytes_remaining"]) > self._layout.demand().local_bytes
            or (status["sealed"] and status["bytes_remaining"] != 0)
            or (access == "producer" and status["sealed"])
        ):
            raise ProtocolError("fixed writer STATUS mismatch")

    def _adopt_files(self, received: list[tuple[str, int, int]], *, read_only: bool) -> None:
        """Take descriptor ownership and verify exact keys, sizes, UID and access."""
        planned = {file.key: file for file in self._layout.local_files}
        if len(received) != len(planned) or {key for key, _, _ in received} != set(planned):
            close_fds([fd for _, fd, _ in received])
            raise ProtocolError("received file keys differ from planned layout")
        self._files = {
            key: _SharedFile(planned[key], readonly_fd=fd) if read_only else _SharedFile(planned[key], writable_fd=fd)
            for key, fd, _ in received
        }
        mapping = None
        views: dict[str, torch.Tensor] = {}
        try:
            for key, fd, size in received:
                self._verify_fd(planned[key], fd, size, read_only=read_only, sealed=read_only)
                file = self._files[key]
                mapping = self._sysapi.map_file(fd, size, read_only=read_only)
                if read_only:
                    file.readonly = mapping
                else:
                    file.writable = mapping
                self._verify_header(file.layout, mapping)
                views, ranges = mapping_views(
                    file.layout, mapping, "shared", read_only=read_only, names=None if read_only else self._owned
                )
                self._views.update(views)
                self._ranges.update(ranges)
        except BaseException:
            views.clear()
            mapping = None
            self._views.clear()
            raise

    def _verify_fd(self, file: LocalFileLayout, fd: int, size: int, *, read_only: bool, sealed: bool) -> None:
        """Validate received descriptors before mapping any peer-provided bytes."""
        stat, flags, seals, inheritable = self._sysapi.fd_state(fd)
        if (
            size != file.size
            or stat.st_size != file.size
            or stat.st_uid != self._sysapi.euid()
            or flags & os.O_ACCMODE != (os.O_RDONLY if read_only else os.O_RDWR)
            or (seals & REQUIRED_SEALS != REQUIRED_SEALS if sealed else seals != 0)
            or inheritable
        ):
            raise ProtocolError("memory file UID/access/seals/size/CLOEXEC mismatch")

    @staticmethod
    def _verify_header(file: LocalFileLayout, mapping: HostMapping) -> None:
        """Require the exact fixed header length and canonical planned bytes."""
        if mapping[:8] != struct.pack("<Q", len(file.header)) or mapping[8 : 8 + len(file.header)] != file.header:
            del mapping
            raise ProtocolError(f"memory file header mismatch: {file.key}")

    def connect_writer(self) -> None:
        """Expose assigned RW targets, keeping nonowned and external targets meta."""
        self._require_live()
        if self._connected:
            raise LifecycleError("host writer already connected")
        assert self._resources is not None
        try:
            if self._shards is not None:
                self._shards.connect_writer()
            if self._private is not None:
                self._private.connect_writer()
            if self._role in ("none", "private"):
                self._connected = True
                return
            if self._role == "coordinator":
                assert self._resources.listener is not None
                self._resources.listener.configure_producers(
                    self._group_digest, [(key, file.writable_fd, file.layout.size) for key, file in self._files.items()]
                )
            elif self._role == "producer":
                self._connect("producer")
                assert self._resources.connection is not None
                receiver = HandoffReceiver(len(self._layout.local_files), grant=(self._ctx.rank, self._group_digest))
                try:
                    while not receiver.complete:
                        receiver.receive(self._resources.connection)
                    received, receiver.files = receiver.files, []
                    self._adopt_files(received, read_only=False)
                finally:
                    receiver.close()
            elif self._resources.connection is None:
                self._connect("waiter")
            if self._resources.connection is not None:
                self._resources.connection.settimeout(COMPLETION_TIMEOUT_SECONDS)
            self._connected = True
        except Exception as error:
            self.close()
            raise WriteError("shared writer connection failed") from error

    def view(self, tensor_key: str) -> torch.Tensor:
        """Return an owned writable tensor or a shape-correct no-op meta target."""
        self._require_writable()
        if tensor_key in self._shard_names:
            assert self._shards is not None
            return self._shards.view(tensor_key)
        if self._private is not None:
            return self._private.view(tensor_key)
        try:
            return self._views[tensor_key]
        except KeyError as error:
            raise WriteError("unknown host tensor", where=tensor_key) from error

    def owned_interval(self, tensor_key: str) -> tuple[int, int] | None:
        """Delegate thin ownership without exposing mapping internals to Loader."""
        self._require_writable()
        if tensor_key in self._shard_names:
            assert self._shards is not None
            return self._shards.owned_interval(tensor_key)
        return None

    def note_written(self, tensor_key: str) -> None:
        """Record Loader-verified coverage without granting another owner's target."""
        self.view(tensor_key)
        if tensor_key in self._shard_names:
            assert self._shards is not None
            self._shards.note_written(tensor_key)
            return
        if self._private is not None:
            self._private.note_written(tensor_key)
            return
        self._written.add(tensor_key)

    def _rebind_live(self, final_manifest: FinalManifest, views: dict[str, torch.Tensor]) -> None:
        """Rebind each canonical/alias live object once to its final readonly view."""
        rebound: set[int] = set()
        for file in self._layout.local_files:
            for tensor in file.tensors:
                for name in (tensor.name, *tensor.aliases):
                    for obj in final_manifest.live(name):
                        if id(obj) not in rebound:
                            rebind_to_view(obj, views[tensor.name], name)
                            rebound.add(id(obj))

    def _quiesce(self, final_manifest: FinalManifest) -> None:
        """Open/map RO first, rebind live objects and reject every retained RW view."""
        if self._ctx.faults is not None:
            self._ctx.faults.hit("hwm_seal_reopen", self._ctx.rank)
        views: dict[str, torch.Tensor] = {}
        ranges: dict[str, MemoryRange] = {}
        mapped: dict[str, torch.Tensor] = {}
        try:
            for file in self._files.values():
                file.readonly_fd = self._sysapi.reopen_readonly(file.writable_fd)
                self._verify_fd(file.layout, file.readonly_fd, file.layout.size, read_only=True, sealed=False)
                file.readonly = self._sysapi.map_file(file.readonly_fd, file.layout.size, read_only=True)
                self._verify_header(file.layout, file.readonly)
                mapped, intervals = mapping_views(file.layout, file.readonly, "shared", read_only=True)
                views.update(mapped)
                ranges.update(intervals)
            self._rebind_live(final_manifest, views)
            validate_final(self._layout, final_manifest, views, self._written)
            self._views.clear()
            self._ranges.clear()
            gc.collect()
            for file in self._files.values():
                assert file.writable is not None
                file.writable.close()
                file.writable = None
                if self._sysapi.writable_mappings(file.writable_fd):
                    raise FinalizeError("writable memory-file mapping survived quiescence", where=file.layout.key)
            self._views, self._ranges = views, ranges
        except BaseException:
            mapped.clear()
            views.clear()
            raise

    def _receive_handoff(self, digest: str) -> None:
        """Receive complete sealed RO files, rejecting digest and inode substitutions."""
        assert self._resources is not None and self._resources.connection is not None
        receiver = self._resources.handoff or HandoffReceiver(len(self._layout.local_files))
        self._resources.handoff = receiver
        while not receiver.complete:
            receiver.receive(self._resources.connection)
        if receiver.final_digest != digest:
            raise ProtocolError("shared final manifest digest mismatch")
        if self._role == "waiter":
            if self._ctx.faults is not None:
                self._ctx.faults.hit("hwm_waiter_bind", self._ctx.rank)
            received, receiver.files = receiver.files, []
            self._adopt_files(received, read_only=True)
        else:
            planned = {file.key: file for file in self._layout.local_files}
            if len(receiver.files) != len(planned) or {key for key, _, _ in receiver.files} != set(planned):
                raise ProtocolError("final file keys differ from producer grant")
            for key, fd, size in receiver.files:
                self._verify_fd(planned[key], fd, size, read_only=True, sealed=True)
                actual, _, _, _ = self._sysapi.fd_state(fd)
                original, _, _, _ = self._sysapi.fd_state(self._files[key].readonly_fd)
                if (actual.st_dev, actual.st_ino) != (original.st_dev, original.st_ino):
                    raise ProtocolError("final file inode differs from producer grant")
                readonly = self._files[key].readonly
                assert readonly is not None
                self._verify_header(planned[key], readonly)
            receiver.close()

    def seal(self, final_manifest: FinalManifest) -> None:
        """Bound member quiescence, seal once, and publish only verified RO bindings."""
        self._require_writable()
        self._sealing = True
        assert self._resources is not None
        try:
            validate_host_names(self._layout, final_manifest)
            if self._shards is not None:
                self._shards.seal(final_manifest)
            if self._private is not None:
                self._private.seal(final_manifest)
            if self._role in ("none", "private"):
                self._sealed = True
                return
            validate_final(self._layout, final_manifest, self._views, self._written)
            names = tuple(tensor.name for file in self._layout.local_files for tensor in file.tensors)
            digest = final_manifest.digest(names)
            if self._role in ("coordinator", "producer"):
                self._quiesce(final_manifest)
                if self._role == "coordinator":
                    assert self._resources.listener is not None
                    self._resources.listener.wait_for_quiescence(digest, COMPLETION_TIMEOUT_SECONDS)
                    for file in self._files.values():
                        assert file.readonly is not None
                        self._verify_header(file.layout, file.readonly)
                        if self._ctx.faults is not None:
                            self._ctx.faults.hit("hwm_seal_add_seals", self._ctx.rank)
                        self._sysapi.seal_file(file.writable_fd)
                if self._role == "coordinator":
                    assert self._resources.listener is not None
                    self._resources.listener.publish_handoff(
                        digest, [(key, file.readonly_fd, file.layout.size) for key, file in self._files.items()]
                    )
                for file in self._files.values():
                    forksafe.close_fd(file.writable_fd)
                    file.writable_fd = -1
                if self._role == "producer":
                    assert self._resources.connection is not None
                    send_packet(
                        self._resources.connection, make_packet("QUIESCENT", rank=self._ctx.rank, final_digest=digest)
                    )
                    self._receive_handoff(digest)
            else:
                self._receive_handoff(digest)
                self._rebind_live(final_manifest, self._views)
                validate_final(self._layout, final_manifest, self._views, self._written)
            self._sealed = True
        except Exception as error:
            self.close()
            if isinstance(error, FinalizeError):
                raise
            raise FinalizeError("shared host sealing failed") from error

    def ranges(self, unit: Unit) -> list[MemoryRange]:
        """Return sealed local ranges while retaining actual read-only access state."""
        self._require_live()
        if not self._sealed:
            raise LifecycleError("host ranges require sealed storage")
        names = tuple(unit.tensors)
        if len(names) != len(set(names)):
            raise LifecycleError("Unit contains duplicate host tensors")
        if set(names).intersection(self._shard_names):
            if not set(names) <= self._shard_names:
                raise LifecycleError("Unit mixes local and shard tensors")
            assert self._shards is not None
            return self._shards.ranges(unit)
        if not set(names) <= self._local_names:
            raise LifecycleError("Unit contains an unknown host tensor")
        if self._private is not None:
            return self._private.ranges(unit)
        return merged_ranges(self._ranges, unit.tensors)

    def close(self) -> None:
        """Stop protocol ownership and drop mappings locally, preserving live RO tensors."""
        if self._pid != os.getpid():
            self._closed = True
            return
        if self._closed:
            return
        self._closed = True
        if self._shards is not None:
            self._shards.close()
            self._shards = None
        if self._private is not None:
            self._private.close()
            self._private = None
        if self._resources is not None:
            self._resources.close()
            self._resources = None
        self._views.clear()
        self._ranges.clear()
        self._written.clear()
        close_fds([fd for file in self._files.values() for fd in (file.writable_fd, file.readonly_fd) if fd >= 0])
        for file in self._files.values():
            for mapping in (file.writable, file.readonly):
                if mapping is not None:
                    try:
                        mapping.close()
                    except BufferError:
                        pass
            file.writable = file.readonly = None
        self._files.clear()
