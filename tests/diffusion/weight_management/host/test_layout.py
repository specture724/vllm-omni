# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Private host layout preserves aliases, strides, capacity and deterministic identity."""

from dataclasses import dataclass, replace
from types import SimpleNamespace

import pytest
import torch

from vllm_omni.diffusion.weight_management.errors import LifecycleError, PreflightError
from vllm_omni.diffusion.weight_management.host.layout import build_layout

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@dataclass(frozen=True)
class Entry:
    name: str
    component: str = "encoder"
    kind: str = "parameter"
    shape: tuple[int, ...] = (2, 3)
    dtype: torch.dtype = torch.float32
    stride: tuple[int, ...] = (1, 2)
    nbytes: int = 24
    aliases: tuple[str, ...] = ()
    replaced_at_finalize: bool = False


def request(*names):
    return SimpleNamespace(
        units=(SimpleNamespace(unit_id="encoder", component="encoder", backend="local", tensors=names),),
        sharded={},
        staging_bytes=512 * 1024**2,
        transient_bytes=0,
        shapes_final=True,
    )


def layout(entries, req=None):
    manifest = SimpleNamespace(entries=entries, digest=lambda names: "test-digest")
    return build_layout(req or request(*(entry.name for entry in entries)), manifest)


def test_deterministic_layout_preserves_storage_extent_and_alias():
    a = Entry("encoder.a", aliases=("encoder.tied",))
    b = replace(a, name="encoder.b", dtype=torch.bfloat16, nbytes=12, aliases=())
    first = layout((a, b))
    second = layout((b, a), request(b.name, a.name))
    assert first.plan_fingerprint == second.plan_fingerprint
    assert first.plan_fingerprint.endswith("/private")
    assert not first.shareable
    assert len(first.local_files) == 2
    assert first.demand().local_bytes == sum(file.size for file in first.local_files)
    assert first.demand().staging_bytes == 512 * 1024**2
    assert first.demand().transient_bytes == 24
    item = next(tensor for file in first.local_files for tensor in file.tensors if tensor.name == a.name)
    assert (item.stride, item.nbytes, item.aliases) == ((1, 2), 24, a.aliases)
    assert item.offset % a.dtype.itemsize == 0
    first.bind_groups({})
    with pytest.raises(LifecycleError, match="already bound"):
        first.bind_groups({})


@pytest.mark.parametrize("failure", ["missing", "duplicate", "component", "extent", "alias", "sharded", "replacement"])
def test_invalid_host_request_fails_before_allocation(failure):
    entry = Entry("encoder.a")
    req = request(entry.name)
    entries: tuple[Entry, ...] = (entry,)
    if failure == "missing":
        req.units[0].tensors = ("encoder.missing",)
    elif failure == "duplicate":
        req.units = (*req.units, req.units[0])
    elif failure == "component":
        entries = (replace(entry, component="dit"),)
    elif failure == "extent":
        entries = (replace(entry, nbytes=4),)
    elif failure == "alias":
        entries = (replace(entry, aliases=("encoder.b",)), replace(entry, name="encoder.b"))
    elif failure == "replacement":
        entries = (replace(entry, replaced_at_finalize=True),)
    else:
        req.sharded = {"encoder": object()}
    with pytest.raises(PreflightError):
        layout(entries, req)


def test_empty_request_has_no_mapping_staging_or_transient():
    req = SimpleNamespace(units=(), sharded={}, staging_bytes=0, transient_bytes=0, shapes_final=True)
    result = layout((Entry("encoder.a"),), req)
    assert result.local_files == ()
    assert result.plan_fingerprint == ""
    assert result.demand().local_bytes == result.demand().staging_bytes == result.demand().transient_bytes == 0


def test_manager_layout_is_single_assignment():
    from tests.diffusion.weight_management.fakes import make_startup_context
    from vllm_omni.diffusion.weight_management.host import HostWeightManagerImpl

    manager = HostWeightManagerImpl(make_startup_context())
    req = SimpleNamespace(units=(), sharded={}, staging_bytes=0, transient_bytes=0, shapes_final=True)
    plan = SimpleNamespace(host_request=lambda: req)
    expected = SimpleNamespace(entries=(), digest=lambda names: "empty")
    assert manager.layout(plan, expected).local_files == ()
    with pytest.raises(LifecycleError, match="already computed"):
        manager.layout(plan, expected)
