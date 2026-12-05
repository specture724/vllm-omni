# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Bounded native writes preserve shard bytes while reclaiming completed pages."""

import ctypes
import mmap
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from tests.diffusion.weight_management.fakes import make_startup_context
from tests.diffusion.weight_management.host.test_layout import ShardComponentRequest, ShardRequest, ShardUnitRequest
from tests.diffusion.weight_management.host.test_shard_storage import PAGE, private_bytes, resident_pages
from tests.diffusion.weight_management.loader import test_reader as reader_fixtures
from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.model_loader.construct import WeightSource, declare_weights
from vllm_omni.diffusion.weight_management.components import ComponentDecl, declare_components
from vllm_omni.diffusion.weight_management.errors import WriteError
from vllm_omni.diffusion.weight_management.host.layout import build_layout
from vllm_omni.diffusion.weight_management.host.shard_storage import ShardHostStorage
from vllm_omni.diffusion.weight_management.host.sysapi import SysApi
from vllm_omni.diffusion.weight_management.loader.loader import UnifiedLoader
from vllm_omni.diffusion.weight_management.offload.plan import Transport

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]
unified = reader_fixtures.unified


class Plan:
    """Publish Unit roots and actual private-shard requests before planner activation."""

    def __init__(self, groups, *, count=3, rank=1):
        self.units = {root: SimpleNamespace(roots=(root,), transport=Transport.ALLGATHER) for root, _, _ in groups}
        self.request = ShardRequest(
            tuple(ShardUnitRequest(root, component, "sharded", names) for root, component, names in groups),
            {component: ShardComponentRequest(component, count, rank, "thin") for _, component, _ in groups},
            staging_bytes=0,
        )

    def host_request(self):
        return self.request


class Transaction:
    def __init__(self, storage):
        self.storage = storage

    def target(self, name):
        return self.storage.view(name)


class IsolatedSysApi(SysApi):
    """Use distinct edge advice to keep smaps VMAs inside their own reservations."""

    def reserve(self, size):
        assert size < int(Path("/sys/kernel/mm/transparent_hugepage/hpage_pmd_size").read_text())
        mapping = super().reserve(size)
        address = ctypes.addressof(ctypes.c_ubyte.from_buffer(mapping.buffer))
        api = ctypes.CDLL(None, use_errno=True)
        api.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        assert api.madvise(address, PAGE, mmap.MADV_DONTDUMP) == 0
        assert api.madvise(address + size - PAGE, PAGE, mmap.MADV_NOHUGEPAGE) == 0
        return mapping


def loader_for(root, monkeypatch, construct):
    config = OmniDiffusionConfig(model=str(root), dtype=torch.float32, enforce_eager=True)
    loader = UnifiedLoader(replace(make_startup_context(), od_config=config))
    monkeypatch.setattr(loader, "_construct", construct)
    return loader


def allocate(preflight, plan, sysapi=None):
    layout = build_layout(plan.host_request(), preflight.expected_manifest)
    object.__setattr__(layout, "_bound", True)
    storage = ShardHostStorage(layout, sysapi or IsolatedSysApi())
    storage.connect_writer()
    return layout, storage


@pytest.mark.parametrize("whole", [False, True])
@pytest.mark.parametrize("handling", ["raise", "swallow", "cause", "context", "unrelated", "cycle"])
def test_third_inflight_shard_write_fails_before_touch_or_source_read(tmp_path, monkeypatch, unified, whole, handling):
    """Two unfinished destinations also exclude a third complete write in flight."""
    shape = (4 * PAGE // 4,)
    counts = []
    save_file({name: torch.ones(shape) for name in ("a", "b", "c")}, tmp_path / "model.safetensors")

    def construct():
        model = nn.Module()
        model.part = nn.Module()
        for name in ("a", "b", "c"):
            model.part.register_parameter(name, nn.Parameter(torch.empty(shape), requires_grad=False))
        model.part.alias = model.part.a
        declare_components(model, (ComponentDecl("dit", "dit", "part"),))

        def write(module, weights):
            for name, value in weights:
                target = getattr(module, name)
                count = target.numel() if name == "c" and whole else target.numel() // 2
                try:
                    target[:count].copy_(value[:count])
                except WriteError as error:
                    counts.append({name: binding.written for name, binding in loader._writer.bindings.items()})
                    if handling in ("cause", "cycle"):
                        wrapper = RuntimeError("native loader wrapper")
                        if handling == "cycle":
                            error.__cause__ = wrapper
                        raise wrapper from error
                    if handling == "context":
                        raise RuntimeError("native loader wrapper")
                    if handling == "raise":
                        raise
            if handling == "unrelated":
                raise RuntimeError("independent native failure")

        declare_weights(model.part, sources=WeightSource(str(tmp_path)), writer=write)
        return model

    loader = loader_for(tmp_path, monkeypatch, construct)
    storage = None
    try:
        model, catalog = loader.build_structure()
        originals = tuple(getattr(model.part, name) for name in ("a", "b", "c"))
        names = tuple(t.name for t in catalog.entries["dit"].tensors)
        plan = Plan((("part", "dit", names),), count=1, rank=0)
        preflight = loader.preflight(catalog, plan)
        _, storage = allocate(preflight, plan)
        reads = []
        read = preflight.reader_state._read

        def record(file, header, selection):
            reads.append(header.name)
            return read(file, header, selection)

        monkeypatch.setattr(preflight.reader_state, "_read", record)
        if handling == "unrelated":
            message = "independent native failure"
        elif handling in ("cause", "context", "cycle"):
            message = "native loader wrapper"
        else:
            message = "at most 2 in-flight sharded tensors"
        with pytest.raises(WriteError, match=message) as error:
            loader.write(model, storage, Transaction(storage))
        if handling in ("cause", "context", "cycle"):
            wrapper = error.value.__cause__
            assert isinstance(wrapper, RuntimeError) and str(wrapper) == "native loader wrapper"
            budget = wrapper.__context__ if handling == "context" else wrapper.__cause__
            assert isinstance(budget, WriteError) and "part.c" in str(budget)
            if handling == "cycle":
                assert budget.__cause__ is wrapper
        elif handling == "unrelated":
            assert isinstance(error.value.__cause__, RuntimeError)
            assert error.value.__cause__.__context__ is None
        else:
            assert "part.c" in str(error.value)
        assert reads == ["a", "b"]
        assert counts == [{"part.a": shape[0] // 2, "part.b": shape[0] // 2, "part.c": 0}]
        assert all(
            getattr(model.part, name) is original and original.is_meta
            for name, original in zip(("a", "b", "c"), originals)
        )
        assert model.part.alias is originals[0]
        assert resident_pages(storage) == 4
        assert private_bytes(storage) == 4 * PAGE
        assert not storage._notified
        assert torch.count_nonzero(storage.view("part.c")) == 0
    finally:
        loader.close()
        assert loader._writer is None and preflight.reader_state._closed and not preflight.reader_state.streams
        if storage is not None:
            storage.close()
            assert storage._closed and not storage._maps and not storage._views


@pytest.mark.parametrize("rank", [0, 1, 2])
def test_native_h3_packed_qkv_units_reclaim_with_exact_owned_bytes(tmp_path, monkeypatch, unified, rank):
    """Public Loader and native QKV loaders stay within actual private-page admission."""
    import weakref

    from vllm.model_executor.layers.linear import QKVParallelLinear

    from vllm_omni.diffusion.models.minimax_h3.minimax_h3_blocks import MiniMaxH3DiTArchConfig
    from vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer import (
        MiniMaxH3DiTModel,
        _reorder_grouped_qkv_to_qkv,
    )

    snapshots: list[tuple[int, int]] = []
    partials: list[int] = []
    payloads = []
    source_refs: list[weakref.ReferenceType[torch.Tensor]] = []
    notes = []
    discarded = []
    storage = None
    loader = None
    expected = {}
    order = (2, 0, 3, 1)
    shape = (24, PAGE // 16)
    for component in ("main", "reference"):
        folder = tmp_path / component
        folder.mkdir()
        for block in range(4):
            for kind, dtype in (("weight", torch.bfloat16), ("weight_scale", torch.float32)):
                source = torch.arange(24, dtype=dtype).reshape(24, 1).expand(shape).contiguous() + block + 1
                key = f"blocks.{block}.attn.qkv_proj.{kind}"
                save_file({key: source}, folder / f"{kind}-{3 - block}.safetensors")
                expected[f"{component}.{key}"] = _reorder_grouped_qkv_to_qkv(
                    source, num_query_groups=4, heads_per_group=1, head_dim=2
                )

    def sample():
        assert loader is not None and loader._writer is not None and storage is not None
        snapshots.append((resident_pages(storage) * PAGE, private_bytes(storage)))
        partials.append(
            sum(
                binding.host and not binding.tensor.is_meta and 0 < binding.written < binding.elements
                for binding in loader._writer.bindings.values()
            )
        )

    def construct():
        pipeline = nn.Module()
        for component in ("main", "reference"):
            model = MiniMaxH3DiTModel.__new__(MiniMaxH3DiTModel)
            nn.Module.__init__(model)
            model.arch = MiniMaxH3DiTArchConfig(num_attention_heads=4, attention_head_dim=2)
            model.blocks = nn.ModuleList([nn.Module() for _ in range(4)])
            for block in model.blocks:
                block.attn = nn.Module()
                qkv = QKVParallelLinear.__new__(QKVParallelLinear)
                nn.Module.__init__(qkv)
                qkv.tp_rank = 0
                qkv.num_heads = qkv.num_kv_heads = qkv.total_num_heads = qkv.total_num_kv_heads = 4
                qkv.head_size = qkv.v_head_size = 2
                qkv.num_kv_head_replicas = 1
                qkv.loaded_shard_ids = {}

                def write(parameter, value, shard=None, original=qkv.weight_loader):
                    original(parameter, value, shard)
                    sample()

                for kind, dtype in (("weight", torch.bfloat16), ("weight_scale", torch.float32)):
                    parameter = nn.Parameter(torch.empty(shape, dtype=dtype), requires_grad=False)
                    parameter.output_dim = 0
                    parameter.weight_loader = write
                    qkv.register_parameter(kind, parameter)
                qkv.alias = qkv.weight
                block.attn.qkv_proj = qkv
            setattr(pipeline, component, model)
            declare_weights(
                model,
                sources=tuple(
                    WeightSource(str(tmp_path / component), files=(f"{kind}-*.safetensors",))
                    for kind in ("weight", "weight_scale")
                ),
            )
        declare_components(pipeline, tuple(ComponentDecl(name, "dit", name) for name in ("main", "reference")))
        return pipeline

    class RecordingSysApi(IsolatedSysApi):
        def discard(self, mapping, offset, length):
            sample()
            super().discard(mapping, offset, length)
            discarded.append((offset, length))
            sample()

    loader = loader_for(tmp_path, monkeypatch, construct)
    try:
        model, catalog = loader.build_structure()
        groups = tuple(
            (
                f"{component}.blocks.{block}",
                component,
                tuple(
                    tensor.name
                    for tensor in catalog.entries[component].tensors
                    if tensor.name.startswith(f"{component}.blocks.{block}.")
                ),
            )
            for component in ("main", "reference")
            for block in order
        )
        plan = Plan(groups, rank=rank)
        preflight = loader.preflight(catalog, plan)
        assert preflight.sharded_names == expected.keys()
        layout, storage = allocate(preflight, plan, RecordingSysApi())
        assert resident_pages(storage) == private_bytes(storage) == 0
        read = preflight.reader_state._read
        note = storage.note_written

        def record_read(file, header, selection):
            assert not any(ref() is not None for ref in source_refs)
            value = read(file, header, selection)
            source_refs.append(weakref.ref(value))
            payloads.append((file.path, header.key, value.numel() * value.element_size()))
            return value

        def completed(name):
            note(name)
            notes.append(name)
            sample()

        monkeypatch.setattr(preflight.reader_state, "_read", record_read)
        monkeypatch.setattr(storage, "note_written", completed)
        loader.write(model, storage, Transaction(storage))
        assert notes == [name for _, _, names in groups for name in sorted(names)]
        assert max(partials) == 1
        assert not any(ref() is not None for ref in source_refs)
        assert max(nbytes for _, _, nbytes in payloads) == shape[0] // 3 * shape[1] * 4
        assert len(payloads) == len(expected) * 3
        assert sum(nbytes for _, _, nbytes in payloads) == sum(t.numel() * t.element_size() for t in expected.values())
        demand = layout.demand()
        assert all(resident < demand.shard_bytes + demand.cold_extra_bytes for resident, _ in snapshots)
        assert all(private < demand.shard_bytes + demand.cold_extra_bytes for _, private in snapshots)
        assert discarded and len(storage._notified) == len(expected)
        final = loader.finalize(model, storage)
        assert resident_pages(storage) * PAGE == private_bytes(storage) == demand.shard_bytes
        assert storage._pending_bytes == 0
        for component_layout in layout.sharded:
            for unit in component_layout.units:
                for group in unit.groups:
                    for extent in group.layout.tensors:
                        tensor = storage._tensors[extent.name]
                        begin = max(tensor.offset, group.owned_offset)
                        end = min(tensor.offset + tensor.nbytes, group.owned_offset + group.owned_bytes)
                        actual = final.live(extent.name)[0]
                        assert not actual.is_meta
                        raw = actual.detach().view(torch.uint8).flatten()
                        source = expected[extent.name].view(torch.uint8).flatten()
                        start, stop = begin - tensor.offset, end - tensor.offset
                        assert torch.equal(raw[start:stop], source[start:stop])
                        assert torch.count_nonzero(raw[:start]) == 0
                        assert torch.count_nonzero(raw[stop:]) == 0
                        if extent.name.endswith(".weight"):
                            alias = extent.name.removesuffix("weight") + "alias"
                            assert final.live(alias)[0] is actual
    finally:
        if loader is not None:
            loader.close()
        if storage is not None:
            storage.close()
