# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Linux host weight manager and serializable local observations."""

from .election import Election, ElectionRecord, SharePlan
from .layout import (
    HostDemand,
    HostLayout,
    HostRequest,
    HostUnitRequest,
    LocalFileLayout,
    ShardComponentLayout,
    ShardedComponentRequest,
    ShardGroupLayout,
    ShardGroupPlacement,
    ShardTensor,
    ShardTensorLayout,
    ShardUnitLayout,
    ShardUnitPlacement,
    TensorLayout,
    flatten_shard_unit,
)
from .local_storage import Mapping, MemoryRange, PrivateHostStorage
from .manager import HostWeightManagerImpl, create_host_weight_manager
from .record import LocalKey, LocalRecord

__all__ = [
    "Election",
    "ElectionRecord",
    "HostDemand",
    "HostLayout",
    "HostRequest",
    "HostUnitRequest",
    "HostWeightManagerImpl",
    "LocalFileLayout",
    "LocalKey",
    "LocalRecord",
    "Mapping",
    "MemoryRange",
    "PrivateHostStorage",
    "ShardComponentLayout",
    "ShardedComponentRequest",
    "ShardGroupLayout",
    "ShardGroupPlacement",
    "ShardTensor",
    "ShardTensorLayout",
    "ShardUnitLayout",
    "ShardUnitPlacement",
    "SharePlan",
    "TensorLayout",
    "create_host_weight_manager",
    "flatten_shard_unit",
]
