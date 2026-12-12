# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest


@pytest.fixture
def unified():
    from vllm_omni.diffusion.weight_management.interfaces import WeightStack
    from vllm_omni.diffusion.weight_management.startup import clear_process_weight_stack, set_process_weight_stack

    owner = object()
    set_process_weight_stack(WeightStack.UNIFIED, owner=owner)
    try:
        yield
    finally:
        clear_process_weight_stack(owner=owner)
