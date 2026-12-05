# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Real Linux descriptor transport and fail-closed packet decoding."""

import array
import fcntl
import json
import os
import socket

import pytest

from vllm_omni.diffusion.weight_management.host.protocol import (
    HWM_PROTOCOL_VERSION,
    HandoffReceiver,
    ProtocolError,
    encode_message,
    handoff_packets,
    receive_packet,
    send_packet,
)
from vllm_omni.diffusion.weight_management.host.sysapi import F_ADD_SEALS, F_GET_SEALS, REQUIRED_SEALS

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def test_descriptor_batches_preserve_metadata_and_cloexec():
    left, right = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    files = [
        (f"file{i:03}", os.memfd_create("protocol-test", os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING), 4) for i in range(65)
    ]
    receiver = HandoffReceiver(expected_file_count=65)
    try:
        for _, fd, _ in files:
            os.write(fd, b"data")
            fcntl.fcntl(fd, F_ADD_SEALS, REQUIRED_SEALS)
        packets = handoff_packets("digest", files)
        assert len(packets) == 2
        for packet in packets:
            send_packet(left, packet)
            receiver.add(receive_packet(right))
        assert receiver.complete
        assert receiver.final_digest == "digest"
        assert [key for key, _, _ in receiver.files] == [key for key, _, _ in files]
        for _, fd, size in receiver.files:
            assert size == os.fstat(fd).st_size == 4
            assert os.pread(fd, size, 0) == b"data"
            assert not os.get_inheritable(fd)
            assert fcntl.fcntl(fd, F_GET_SEALS) & 0x0008
    finally:
        receiver.close()
        for _, fd, _ in files:
            os.close(fd)
        left.close()
        right.close()


@pytest.mark.parametrize("bad", ["version", "unknown", "oversize", "truncated_fds", "count"])
def test_bad_packets_close_every_received_descriptor(bad):
    left, right = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    fd = os.memfd_create("bad-packet", os.MFD_CLOEXEC)
    before = len(os.listdir("/proc/self/fd"))
    body = {
        "type": "ABORT",
        "protocol": HWM_PROTOCOL_VERSION,
        "writer_pid": os.getpid(),
        "writer_stage_id": 0,
        "reason": "test",
    }
    if bad == "version":
        body["protocol"] = -1
    elif bad == "unknown":
        body["type"] = "UNKNOWN"
    raw = json.dumps(body).encode() if bad != "oversize" else b"x" * 65537
    try:
        left.sendmsg(
            [raw],
            [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array("i", [fd] * (65 if bad == "truncated_fds" else 1)))],
        )
        with pytest.raises(ProtocolError):
            receive_packet(right)
        assert len(os.listdir("/proc/self/fd")) == before
    finally:
        os.close(fd)
        left.close()
        right.close()


def test_bad_sequence_releases_prior_and_current_batches():
    left, right = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    fd = os.memfd_create("sequence", os.MFD_CLOEXEC)
    receiver = HandoffReceiver(expected_file_count=65)
    before = len(os.listdir("/proc/self/fd"))
    try:
        packets = handoff_packets("digest", [(f"f{i:03}", fd, 0) for i in range(65)])
        send_packet(left, packets[0])
        receiver.add(receive_packet(right))
        send_packet(left, packets[0])
        with pytest.raises(ProtocolError):
            receiver.add(receive_packet(right))
        assert len(os.listdir("/proc/self/fd")) == before
        assert not receiver.complete
    finally:
        receiver.close()
        os.close(fd)
        left.close()
        right.close()


def test_encoder_rejects_unknown_version_and_nonobject():
    with pytest.raises(ProtocolError):
        encode_message({"type": "UNKNOWN", "protocol": HWM_PROTOCOL_VERSION})


@pytest.mark.parametrize("failure", ["disconnect", "abort", "malformed"])
def test_partial_handoff_closes_on_disconnect_abort_or_bad_json(failure):
    left, right = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    fd = os.memfd_create("partial", os.MFD_CLOEXEC)
    receiver = HandoffReceiver(65)
    before = len(os.listdir("/proc/self/fd"))
    try:
        first = handoff_packets("digest", [(f"f{i:03}", fd, 0) for i in range(65)])[0]
        send_packet(left, first)
        receiver.receive(right)
        if failure == "disconnect":
            left.shutdown(socket.SHUT_WR)
        elif failure == "abort":
            left.send(
                encode_message(
                    {
                        "type": "ABORT",
                        "protocol": HWM_PROTOCOL_VERSION,
                        "writer_pid": os.getpid(),
                        "writer_stage_id": 0,
                        "reason": "failed",
                    }
                )
            )
        else:
            left.send(b"[" * 5000)
        with pytest.raises(ProtocolError):
            receiver.receive(right)
        assert not receiver.files
        assert len(os.listdir("/proc/self/fd")) == before
    finally:
        receiver.close()
        os.close(fd)
        left.close()
        right.close()
