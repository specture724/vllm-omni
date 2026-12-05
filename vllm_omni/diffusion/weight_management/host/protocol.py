# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Linux seqpacket messages with explicit ownership of received descriptors."""

from __future__ import annotations

import array
import json
import os
import socket
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import cast

HWM_PROTOCOL_VERSION = 1
MAX_PACKET_BYTES = 64 * 1024
MAX_PACKET_FDS = 64
_MESSAGE_FIELDS = {
    "HELLO": {
        "deployment_id": str,
        "share_fingerprint": str,
        "expected_digest": str,
        "pid": int,
        "stage_id": int,
        "rank": int,
        "access": str,
    },
    "STATUS": {
        "writer_pid": int,
        "writer_stage_id": int,
        "writer_rank": int,
        "sealed": bool,
        "bytes_remaining": int,
        "total_bytes": int,
        "file_count": int,
    },
    "HANDOFF": {"final_digest": str, "seq": int, "count": int, "files": list},
    "GRANT": {"rank": int, "group_digest": str, "seq": int, "count": int, "files": list},
    "QUIESCENT": {"rank": int, "final_digest": str},
    "ABORT": {"writer_pid": int, "writer_stage_id": int, "reason": str},
}


class ProtocolError(ValueError):
    """A peer violated the versioned packet or descriptor transfer contract."""


@dataclass(frozen=True)
class Packet:
    """One message and its descriptors; receiving transfers descriptor ownership."""

    message: Mapping[str, object]
    fds: tuple[int, ...] = ()


def close_fds(fds: Sequence[int]) -> None:
    """Close owned descriptors, tolerating an already closed descriptor."""
    for fd in fds:
        try:
            os.close(fd)
        except OSError:
            pass


def _validate(message: object) -> dict[str, object]:
    """Validate network JSON before exposing typed fields to protocol users."""
    if not isinstance(message, dict) or any(not isinstance(key, str) for key in message):
        raise ProtocolError("message must be a JSON object")
    result = cast(dict[str, object], message)
    kind = result.get("type")
    if not isinstance(kind, str) or kind not in _MESSAGE_FIELDS:
        raise ProtocolError("unknown message type")
    if type(result.get("protocol")) is not int or result["protocol"] != HWM_PROTOCOL_VERSION:
        raise ProtocolError("protocol version mismatch")
    fields = _MESSAGE_FIELDS[kind]
    if set(result) != {"type", "protocol", *fields}:
        raise ProtocolError("message fields mismatch")
    if any(type(result[key]) is not field_type for key, field_type in fields.items()):
        raise ProtocolError("message field type mismatch")
    if any(
        isinstance(value, int) and not isinstance(value, bool) and value < 0
        for key in fields
        for value in (result[key],)
    ):
        raise ProtocolError("negative message field")
    if kind == "HELLO" and (result["access"] not in ("waiter", "producer") or result["pid"] == 0):
        raise ProtocolError("invalid HELLO identity or access")
    if kind in ("HANDOFF", "GRANT"):
        files = result["files"]
        assert isinstance(files, list)
        if (
            not files
            or len(files) > MAX_PACKET_FDS
            or result["count"] == 0
            or cast(int, result["seq"]) >= cast(int, result["count"])
        ):
            raise ProtocolError("invalid handoff batch")
        for item in files:
            if (
                not isinstance(item, list)
                or len(item) != 2
                or not isinstance(item[0], str)
                or not item[0]
                or type(item[1]) is not int
                or item[1] < 0
            ):
                raise ProtocolError("invalid handoff file metadata")
    return result


def encode_message(message: Mapping[str, object]) -> bytes:
    """Encode a validated versioned object within the seqpacket size limit."""
    _validate(dict(message))
    raw = json.dumps(dict(message), separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode()
    if len(raw) > MAX_PACKET_BYTES:
        raise ProtocolError("message exceeds 64 KiB")
    return raw


def make_packet(kind: str, **fields: object) -> Packet:
    """Construct a message using the sole supported protocol version."""
    message = {"type": kind, "protocol": HWM_PROTOCOL_VERSION, **fields}
    encode_message(message)
    return Packet(message)


def send_packet(connection: socket.socket, packet: Packet) -> None:
    """Send one atomic seqpacket; the caller retains sent descriptors."""
    if len(packet.fds) > MAX_PACKET_FDS:
        raise ProtocolError("too many descriptors in packet")
    raw = encode_message(packet.message)
    _validate_fd_count(packet.message, packet.fds)
    if socket.send_fds(connection, [raw], packet.fds) != len(raw):
        raise ProtocolError("short seqpacket send")


def _validate_fd_count(message: Mapping[str, object], fds: Sequence[int]) -> None:
    """Require exactly one descriptor per handoff file and none otherwise."""
    files = message.get("files")
    expected = len(files) if message["type"] in ("HANDOFF", "GRANT") and isinstance(files, list) else 0
    if len(fds) != expected:
        raise ProtocolError("descriptor count mismatch")


def receive_packet(connection: socket.socket) -> Packet:
    """Receive CLOEXEC descriptors and close all of them on any invalid packet."""
    received = array.array("i")
    raw, ancillary, flags, _ = connection.recvmsg(
        MAX_PACKET_BYTES, socket.CMSG_SPACE(MAX_PACKET_FDS * received.itemsize), socket.MSG_CMSG_CLOEXEC
    )
    unexpected = False
    for level, kind, data in ancillary:
        if level == socket.SOL_SOCKET and kind == socket.SCM_RIGHTS:
            received.frombytes(data[: len(data) - len(data) % received.itemsize])
            unexpected |= len(data) % received.itemsize != 0
        else:
            unexpected = True
    fds = tuple(received)
    try:
        if not raw:
            raise ProtocolError("peer disconnected before handoff")
        if unexpected or len(fds) > MAX_PACKET_FDS or flags & (socket.MSG_TRUNC | socket.MSG_CTRUNC):
            raise ProtocolError("truncated packet or descriptors")
        try:
            decoded = json.loads(raw)
        except (ValueError, RecursionError) as error:
            raise ProtocolError("invalid JSON message") from error
        message = _validate(decoded)
        _validate_fd_count(message, fds)
        return Packet(message, tuple(fds))
    except BaseException:
        close_fds(fds)
        raise


def peer_credentials(connection: socket.socket, *, expected_pid: int | None = None) -> tuple[int, int, int]:
    """Require the effective UID and optionally the elected writer PID."""
    pid, uid, gid = struct.unpack(
        "3i", connection.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i"))
    )
    if uid != os.geteuid() or pid <= 0 or (expected_pid is not None and pid != expected_pid):
        raise ProtocolError("peer credentials mismatch")
    return pid, uid, gid


def handoff_packets(final_digest: str, files: Sequence[tuple[str, int, int]]) -> tuple[Packet, ...]:
    """Batch borrowed file descriptors in deterministic key order."""
    ordered = sorted(files)
    if not ordered or len({key for key, _, _ in ordered}) != len(ordered):
        raise ProtocolError("handoff requires unique nonempty files")
    count = (len(ordered) + MAX_PACKET_FDS - 1) // MAX_PACKET_FDS
    packets = []
    for seq, start in enumerate(range(0, len(ordered), MAX_PACKET_FDS)):
        batch = ordered[start : start + MAX_PACKET_FDS]
        message = make_packet(
            "HANDOFF", final_digest=final_digest, seq=seq, count=count, files=[[key, size] for key, _, size in batch]
        ).message
        packets.append(Packet(message, tuple(fd for _, fd, _ in batch)))
    return tuple(packets)


def grant_packets(rank: int, group_digest: str, files: Sequence[tuple[str, int, int]]) -> tuple[Packet, ...]:
    """Batch writable descriptors only for an authenticated replica member."""
    ordered = sorted(files)
    if not ordered or len({key for key, _, _ in ordered}) != len(ordered):
        raise ProtocolError("grant requires unique nonempty files")
    count = (len(ordered) + MAX_PACKET_FDS - 1) // MAX_PACKET_FDS
    packets = []
    for seq, start in enumerate(range(0, len(ordered), MAX_PACKET_FDS)):
        batch = ordered[start : start + MAX_PACKET_FDS]
        message = make_packet(
            "GRANT",
            rank=rank,
            group_digest=group_digest,
            seq=seq,
            count=count,
            files=[[key, size] for key, _, size in batch],
        ).message
        packets.append(Packet(message, tuple(fd for _, fd, _ in batch)))
    return tuple(packets)


class HandoffReceiver:
    """Own partial descriptor batches and release them on abort or corruption."""

    def __init__(self, expected_file_count: int, *, grant: tuple[int, str] | None = None) -> None:
        """Set the exact file count advertised by the authenticated STATUS."""
        if expected_file_count < 1:
            raise ProtocolError("handoff requires a positive file count")
        self.expected_file_count = expected_file_count
        self._grant = grant
        self.files: list[tuple[str, int, int]] = []
        self.final_digest: str | None = None
        self._next = 0
        self.complete = False

    def add(self, packet: Packet) -> None:
        """Take packet ownership, rejecting incomplete, duplicated or reordered files."""
        try:
            message = _validate(dict(packet.message))
            _validate_fd_count(message, packet.fds)
            count = (self.expected_file_count + MAX_PACKET_FDS - 1) // MAX_PACKET_FDS
            if (
                self.complete
                or message["type"] != ("HANDOFF" if self._grant is None else "GRANT")
                or message["seq"] != self._next
                or message["count"] != count
            ):
                raise ProtocolError("handoff sequence mismatch or ABORT")
            if self._grant is not None:
                if (message["rank"], message["group_digest"]) != self._grant:
                    raise ProtocolError("producer grant owner or group digest mismatch")
                digest = cast(str, message["group_digest"])
            else:
                digest = cast(str, message["final_digest"])
            if self.final_digest is not None and digest != self.final_digest:
                raise ProtocolError("file batch digest changed")
            files = cast(list[list[object]], message["files"])
            expected = min(MAX_PACKET_FDS, self.expected_file_count - len(self.files))
            if len(files) != expected:
                raise ProtocolError("handoff batch size mismatch")
            previous = self.files[-1][0] if self.files else ""
            for item in files:
                key = cast(str, item[0])
                if key <= previous:
                    raise ProtocolError("handoff files are not strictly ordered")
                previous = key
            self.files.extend((cast(str, item[0]), fd, cast(int, item[1])) for item, fd in zip(files, packet.fds))
            self.final_digest = digest
            self._next += 1
            self.complete = self._next == count
        except BaseException:
            close_fds(packet.fds)
            self.close()
            raise

    def receive(self, connection: socket.socket) -> None:
        """Receive the next batch, releasing partial state on EOF or malformed input."""
        try:
            self.add(receive_packet(connection))
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        """Release partial or complete descriptors locally and idempotently."""
        close_fds([fd for _, fd, _ in self.files])
        self.files.clear()
        self.complete = False
