# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Strict selector intersection through the real startup driver and Gloo rounds."""

from dataclasses import replace
from datetime import timedelta

import pytest
import torch.distributed as dist

from tests.diffusion.weight_management.fakes import (
    FakeHostWeightManager,
    FakeLoader,
    FakeOffloader,
    FakePlacementPlan,
    make_startup_context,
)
from tests.diffusion.weight_management.test_group_multiproc import _free_port
from tests.helpers.distributed import collective_context, configure_cpu_collective_worker
from vllm_omni.diffusion.weight_management.components import ComponentDecl, declare_components
from vllm_omni.diffusion.weight_management.errors import PlanningError
from vllm_omni.diffusion.weight_management.group import GroupConfirmation
from vllm_omni.diffusion.weight_management.loader.catalog import build_catalog
from vllm_omni.diffusion.weight_management.policy import (
    ComponentRef,
    HostPolicy,
    parse_policy_choice,
    resolve_selection,
)
from vllm_omni.diffusion.weight_management.startup import run_unified_startup

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu, pytest.mark.parallel]


class _Loader(FakeLoader):
    """Declare real catalog metadata while using tiny CPU weight producers."""

    def build_structure(self):
        model, _ = super().build_structure()
        name = "vae" if self.ctx.rank == 1 else "dit"
        declare_components(model, [ComponentDecl(name, name, "0")])
        return model, build_catalog(model)

    def preflight(self, catalog, plan):
        result = super().preflight(catalog, plan)
        return replace(result, content_identities={name: "same" for name in catalog.entries})


class _Offloader(FakeOffloader):
    """Use the public resolver and pass its strict misses unchanged to the driver."""

    def plan(self, catalog, topology, policy):
        selection = resolve_selection(
            policy,
            [ComponentRef(name, catalog.entries[name].decl.role, False) for name in catalog.declaration_order],
            pipeline="TinyPipeline",
        )
        return FakePlacementPlan(unmatched=frozenset(selection.unmatched))


class _Factory:
    """Retain fake host state to prove failure occurs before allocation."""

    def create(self, ctx):
        events: list[str] = []
        self.hwm = FakeHostWeightManager(ctx, events)
        return _Loader(ctx, events), self.hwm, _Offloader(ctx, events)


def _worker(rank, world_size, port, key, queue):
    configure_cpu_collective_worker()
    if world_size > 1:
        dist.init_process_group(
            "gloo",
            init_method=f"tcp://127.0.0.1:{port}",
            rank=rank,
            world_size=world_size,
            timeout=timedelta(seconds=30),
        )
    channel = GroupConfirmation(
        world_size=world_size, rank=rank, cpu_group=dist.group.WORLD if world_size > 1 else None
    )
    context = make_startup_context(rank=rank, world_size=world_size)
    context.od_config.model_class_name = "TinyPipeline"
    context = replace(
        context, policy=parse_policy_choice(None, {"components": {key: {"mode": "module"}}}, host=HostPolicy(False, 0))
    )
    factory = _Factory()
    try:
        try:
            handle = run_unified_startup(context, factory=factory, group=channel)
        except PlanningError as exc:
            assert factory.hwm.storage is None
            queue.put((rank, exc.what, exc.fix))
        else:
            handle.close()
            queue.put((rank, "ok", None))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.parametrize("world_size,key", [(1, "typo"), (1, "dit"), (2, "typo"), (2, "vae")])
def test_driver_intersects_strict_misses_before_allocation(world_size, key):
    context = collective_context("cpu")
    queue = context.Queue()
    port = _free_port()
    workers = [context.Process(target=_worker, args=(rank, world_size, port, key, queue)) for rank in range(world_size)]
    try:
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join(timeout=60)
            assert worker.exitcode == 0
        results = [queue.get(timeout=5) for _ in workers]
        if key != "typo":
            assert all(what == "ok" for _, what, _ in results)
        else:
            for rank, what, fix in results:
                assert "offload policy key(s) 'typo' match no component of TinyPipeline on any rank" in what
                assert (
                    f"declared on this rank: {'vae' if rank == 1 else 'dit'} ({'vae' if rank == 1 else 'dit'})" in what
                )
                assert fix == "remove the key(s), or use one of the declared component names or roles"
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.terminate()
                worker.join(timeout=5)
        queue.close()
