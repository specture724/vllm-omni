# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Submit Unit copies into prepared ring positions and publish readiness."""

from vllm_omni.diffusion.weight_management.errors import RuntimeFault
from vllm_omni.diffusion.weight_management.offload.plan import Transport
from vllm_omni.diffusion.weight_management.offload.transfer import UnitTransfer


def load_unit(transfer: UnitTransfer, unit_id: str, position: int, *, wait_done: bool) -> None:
    """Fill one fixed position after its previous compute, then record ready.

    Rank-local copies use the prepared copy stream. AllGather submission belongs
    to RFC 04-7 and raises RuntimeFault until its ordered assembly is installed.
    Native copy errors propagate; the runtime owns exceptional stream recovery.
    """
    unit = transfer.record(unit_id).unit
    if unit.transport is Transport.ALLGATHER:
        raise RuntimeFault("AllGather execution requires RFC 04-7", component=unit.component, where=unit_id)
    resources = transfer.ring(unit.transport)
    assert resources.buffer is not None and resources.copy_stream is not None
    if wait_done:
        resources.copy_stream.wait_event(resources.done[position])
    start = 0 if position == 0 else resources.buffer.numel() - unit.device_bytes
    transfer.copy_into(unit_id, resources.buffer.narrow(0, start, unit.device_bytes), stream=resources.copy_stream)
    resources.ready[position].record(resources.copy_stream)
