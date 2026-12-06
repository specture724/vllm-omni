# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Memory snapshots use the existing metrics-only paths and real Gauge labels."""

import asyncio
from types import SimpleNamespace

import pytest
from prometheus_client import REGISTRY

from vllm_omni.diffusion.weight_management.observability import WeightStackMemoryReport
from vllm_omni.metrics import definitions as defs
from vllm_omni.metrics.prometheus import OmniPrometheusMetrics
from vllm_omni.metrics.utils import DIFFUSION_METRICS_ONLY_REQUEST_ID

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def report(rank=0, pss=0, boot="boot", machine="machine"):
    return WeightStackMemoryReport(
        rank,
        boot,
        machine,
        pss,
        {"private": 0, "shared": 4096, "shard": 8192},
        32,
        16,
        {"ring_rank_local": 8, "ring_allgather": 0, "shard": 4, "overlay": 2},
    ).to_dict()


def sample(name, model, **labels):
    return REGISTRY.get_sample_value(name, {"model_name": model, **{k: str(v) for k, v in labels.items()}})


def test_real_gauges_zero_missing_bounded_labels_and_removal():
    model = "weight-memory-label-test"
    metrics = OmniPrometheusMetrics(model)
    value = report()
    value["host_bytes"]["unbounded"] = 123
    value["device_slot_bytes"]["request-1"] = 456
    metrics.set_weight_stack_memory(1, 2, value)
    labels = dict(stage=1, replica=2, rank=0)
    assert sample(defs.DIFFUSION_WORKER_PSS_BYTES, model, **labels) == 0
    assert sample(defs.DIFFUSION_HOST_STORAGE_BYTES, model, **labels, kind="shared") == 4096
    assert sample(defs.DIFFUSION_HOST_STORAGE_BYTES, model, **labels, kind="unbounded") is None
    assert sample(defs.DIFFUSION_DEVICE_SLOT_BYTES, model, **labels, slot="request-1") is None
    metrics.set_weight_stack_memory(1, 2, report(pss=None))
    assert sample(defs.DIFFUSION_WORKER_PSS_BYTES, model, **labels) is None
    assert sample(defs.DIFFUSION_STAGING_BYTES, model, **labels) == 16
    metrics.remove_weight_stack_memory(1, 2, 0)
    assert sample(defs.DIFFUSION_HOST_STORAGE_BYTES, model, **labels, kind="shared") is None
    disabled = OmniPrometheusMetrics("weight-memory-disabled", log_stats=False)
    disabled.set_weight_stack_memory(1, 2, value)
    disabled.set_weight_stack_machine_pss("machine", 5)
    assert sample(defs.DIFFUSION_STAGING_BYTES, "weight-memory-disabled", **labels) is None
    assert sample(defs.DIFFUSION_MACHINE_PSS_BYTES, "weight-memory-disabled", machine="machine") is None


def test_orchestrator_absorbs_snapshots_and_removes_dead_replica():
    from vllm_omni.engine.orchestrator import Orchestrator
    from vllm_omni.outputs import OmniRequestOutput

    async def run():
        model = "weight-memory-orchestrator"
        metrics = OmniPrometheusMetrics(model)
        orch = Orchestrator(
            request_async_queue=asyncio.Queue(),
            output_async_queue=asyncio.Queue(),
            rpc_async_queue=asyncio.Queue(),
            stage_pools=[],
            stage_metadata=[],
            prom_metrics=metrics,
        )
        output = OmniRequestOutput(
            request_id=DIFFUSION_METRICS_ONLY_REQUEST_ID,
            finished=True,
            metrics={defs.DIFFUSION_WEIGHT_STACK_MEMORY_KEY: [report(pss=100), report(1, 200)]},
        )
        assert orch._absorb_diffusion_metrics(0, 0, output)
        assert defs.DIFFUSION_WEIGHT_STACK_MEMORY_KEY not in output.metrics
        orch._update_stage_replica_weight_memory(0, 1, [report(pss=400)])
        assert sample(defs.DIFFUSION_MACHINE_PSS_BYTES, model, machine="machine") == 700
        orch._remove_stage_replica_metrics(0, 0)
        assert sample(defs.DIFFUSION_MACHINE_PSS_BYTES, model, machine="machine") == 400
        assert sample(defs.DIFFUSION_STAGING_BYTES, model, stage=0, replica=0, rank=1) is None
        orch._remove_stage_replica_metrics(0, 1)
        assert sample(defs.DIFFUSION_MACHINE_PSS_BYTES, model, machine="machine") is None

    asyncio.run(run())


def test_worker_report_excludes_legacy_and_incomplete_startup():
    from vllm_omni.diffusion.weight_management.interfaces import LoadState
    from vllm_omni.diffusion.worker.diffusion_worker import DiffusionWorker

    worker = object.__new__(DiffusionWorker)
    worker.od_config = SimpleNamespace(weight_backend="legacy")
    worker.model_runner = None
    assert worker.weight_stack_memory_report() is None
    worker.od_config.weight_backend = "unified"
    worker.model_runner = SimpleNamespace(weight_stack=SimpleNamespace(state=LoadState.COMMITTED))
    assert worker.weight_stack_memory_report() is None
    worker.model_runner.weight_stack.state = LoadState.IN_SERVICE
    assert isinstance(worker.weight_stack_memory_report(), WeightStackMemoryReport)


def test_inline_memory_output_is_metrics_only_and_changed_once():
    from vllm_omni.diffusion.inline_stage_diffusion_client import InlineStageDiffusionClient
    from vllm_omni.diffusion.weight_management.observability import MemoryReportCollector

    async def run():
        client = object.__new__(InlineStageDiffusionClient)
        client._weight_memory_collector = MemoryReportCollector()
        client._output_queue = asyncio.Queue()
        client._executor = None
        client._engine = SimpleNamespace(
            collective_rpc=lambda method: [WeightStackMemoryReport(0, "boot", "machine", None, {}, 0, 0, {})]
        )
        await client._collect_weight_memory()
        output = client._output_queue.get_nowait()
        assert output.request_id == DIFFUSION_METRICS_ONLY_REQUEST_ID
        assert output.metrics[defs.DIFFUSION_WEIGHT_STACK_MEMORY_KEY][0]["pss_bytes"] is None
        await client._collect_weight_memory()
        assert client._output_queue.empty()

    asyncio.run(run())


def test_stage_memory_payload_uses_existing_response_socket(monkeypatch):
    from vllm_omni.diffusion.stage_diffusion_proc import OmniMsgpackDecoder, OmniMsgpackEncoder, StageDiffusionProc

    async def run():
        requests: asyncio.Queue[bytes] = asyncio.Queue()
        received = []
        encoder = OmniMsgpackEncoder()
        decoder = OmniMsgpackDecoder()

        async def send(payload):
            message = decoder.decode(payload)
            received.append(message)
            requests.put_nowait(encoder.encode({"type": "shutdown"}))

        proc = object.__new__(StageDiffusionProc)
        proc._od_config = SimpleNamespace(weight_backend="unified")
        proc._executor = None
        proc._engine = SimpleNamespace(
            collective_rpc=lambda method: [
                WeightStackMemoryReport(0, "boot", "machine", 0, {"shared": 4096}, 32, 16, {})
            ]
        )
        proc._watch_executor_failure = lambda loop: None
        await asyncio.wait_for(
            proc._run_loop(SimpleNamespace(recv=requests.get), SimpleNamespace(send=send), lambda: None), timeout=10
        )
        assert received == [
            {
                "type": "metrics",
                "metrics": {
                    defs.DIFFUSION_WEIGHT_STACK_MEMORY_KEY: [
                        WeightStackMemoryReport(0, "boot", "machine", 0, {"shared": 4096}, 32, 16, {}).to_dict()
                    ]
                },
            }
        ]

    asyncio.run(run())


def test_inline_collects_once_after_initialization_before_output_poll(monkeypatch):
    from unittest.mock import MagicMock

    from tests.helpers.stage_metadata import make_stage_metadata
    from vllm_omni.diffusion import inline_stage_diffusion_client as inline

    async def run():
        engine = MagicMock()
        engine.collective_rpc.return_value = [WeightStackMemoryReport(0, "boot", "machine", 0, {}, 0, 0, {})]
        monkeypatch.setattr(inline.DiffusionEngine, "make_engine", lambda config: engine)
        monkeypatch.setattr(inline.InlineStageDiffusionClient, "_enrich_config", lambda self: None)
        client = inline.InlineStageDiffusionClient(
            model="model",
            od_config=SimpleNamespace(weight_backend="unified", max_num_seqs=1),
            metadata=make_stage_metadata(stage_type="diffusion"),
        )
        try:
            output = await asyncio.wait_for(client._output_queue.get(), timeout=2)
            assert output.request_id == DIFFUSION_METRICS_ONLY_REQUEST_ID
            engine.collective_rpc.assert_called_once_with("weight_stack_memory_report")
        finally:
            client.shutdown()

    asyncio.run(run())


def test_dead_shared_replica_drops_memory_series_before_group_failure():
    from vllm.v1.engine.exceptions import EngineDeadError

    from vllm_omni.engine.orchestrator import Orchestrator

    async def run():
        model = "weight-memory-shared-dead"
        orch = Orchestrator(
            request_async_queue=asyncio.Queue(),
            output_async_queue=asyncio.Queue(),
            rpc_async_queue=asyncio.Queue(),
            stage_pools=[],
            stage_metadata=[],
            prom_metrics=OmniPrometheusMetrics(model),
        )
        orch.weight_sharing = SimpleNamespace(fail=lambda reason: None)
        orch._update_stage_replica_weight_memory(0, 0, [report(pss=100)])
        with pytest.raises(RuntimeError, match="terminating the sharing group"):
            await orch._handle_dead_replica(0, 0, EngineDeadError())
        assert sample(defs.DIFFUSION_MACHINE_PSS_BYTES, model, machine="machine") is None
        assert sample(defs.DIFFUSION_STAGING_BYTES, model, stage=0, replica=0, rank=0) is None

    asyncio.run(run())


def test_stage_shutdown_cancels_requests_before_draining_memory_rpc():
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from vllm_omni.diffusion.stage_diffusion_proc import OmniMsgpackEncoder, StageDiffusionProc

    async def run():
        release, entered = threading.Event(), threading.Event()
        requests: asyncio.Queue[bytes] = asyncio.Queue()
        encoder = OmniMsgpackEncoder()
        requests.put_nowait(
            encoder.encode(dict(type="add_request", request_id="active", prompt="p", sampling_params={}))
        )
        request_cancelled = False

        def rpc(method):
            entered.set()
            assert release.wait(20)
            return []

        async def process(*args, **kwargs):
            nonlocal request_cancelled
            try:
                assert await asyncio.to_thread(entered.wait, 10)
                requests.put_nowait(encoder.encode({"type": "shutdown"}))
                await asyncio.Future()
            finally:
                request_cancelled = True
                release.set()

        async def send(payload):
            pass

        async def notify():
            pass

        proc = object.__new__(StageDiffusionProc)
        proc._od_config = SimpleNamespace(weight_backend="unified", streaming_output=False)
        proc._engine = SimpleNamespace(collective_rpc=rpc)
        proc._executor = ThreadPoolExecutor(max_workers=1)
        proc._watch_executor_failure = lambda loop: None
        proc._process_request = process
        try:
            await asyncio.wait_for(
                proc._run_loop(SimpleNamespace(recv=requests.get), SimpleNamespace(send=send), notify), timeout=5
            )
            assert request_cancelled
        finally:
            release.set()
            proc._executor.shutdown(wait=True)

    asyncio.run(run())
