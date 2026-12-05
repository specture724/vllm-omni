# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Real native streams bind final storage and prove complete destination writes."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import safetensors.torch
import torch
from safetensors.torch import save_file
from torch import nn
from vllm.model_executor.model_loader.weight_utils import default_weight_loader

from tests.diffusion.weight_management.fakes import make_startup_context
from vllm_omni.diffusion.model_loader.construct import BufferSource, WeightSource, declare_weights
from vllm_omni.diffusion.weight_management.components import ComponentDecl, declare_components
from vllm_omni.diffusion.weight_management.errors import FinalizeError, LifecycleError, WriteError
from vllm_omni.diffusion.weight_management.interfaces import WeightStack
from vllm_omni.diffusion.weight_management.loader.loader import UnifiedLoader
from vllm_omni.diffusion.weight_management.startup import clear_process_weight_stack, set_process_weight_stack

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


class SpecialParameter(nn.Parameter):
    pass


def packed_loader(parameter, tensor, shard):
    parameter.data.narrow(0, shard * 2, 2).copy_(tensor)


class NativePart(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.weight = SpecialParameter(torch.empty(2, 2), requires_grad=False)
        self.weight.weight_loader = default_weight_loader
        self.weight.marker = object()
        self.alias = self.weight
        self.qkv = nn.Parameter(torch.empty(6, 2))
        self.qkv.weight_loader = packed_loader
        self.register_buffer("scale", torch.zeros(2))
        self.register_buffer("cache", torch.empty(2, device="meta"), persistent=False)

    def load_weights(self, weights):
        if self.mode == "reported_only":
            return set(dict(self.named_parameters())) | {"scale", "cache"}
        for name, tensor in weights:
            if name == "ignored_head":
                continue
            if name in ("q", "k", "v"):
                self.qkv.weight_loader(self.qkv, tensor, ("q", "k", "v").index(name))
                continue
            target = getattr(self, name)
            if self.mode == "caught_shape" and name == "weight":
                try:
                    target.data.copy_(tensor.reshape(-1))
                except RuntimeError:
                    pass
            if self.mode == "round" and name == "weight":
                tensor = tensor.to(dtype=torch.bfloat16)
            default_weight_loader(target, tensor)
            if name == "weight" and self.mode in ("duplicate", "caught_duplicate"):
                if self.mode == "caught_duplicate":
                    try:
                        default_weight_loader(target, tensor)
                    except WriteError:
                        pass
                else:
                    default_weight_loader(target, tensor)
            if name == "weight" and self.mode == "caught_read":
                try:
                    safetensors.torch.load_file("forbidden-native-read.safetensors")
                except WriteError:
                    pass
        if self.mode == "replace":
            self.weight.data = self.weight.data.clone()
        if self.mode == "replace_object":
            self.weight = nn.Parameter(self.weight.detach().clone())
        return {"weight", "qkv", "scale", "cache"}

    def train(self, mode=True):
        super().train(mode)
        if not mode and self.mode == "eval_write":
            self.weight.data.zero_()
        return self

    def post_load_weights(self):
        raise AssertionError("generic Loader must not call model post-load hooks")


class NativePipeline(nn.Module):
    def __init__(self, root, mode, pipeline):
        super().__init__()
        self.part = NativePart(mode)
        declare_components(self, (ComponentDecl("dit", "dit", "part"),))
        buffer = BufferSource("cache", str(root), "cache.safetensors", "cached")
        if pipeline:
            from vllm_omni.diffusion.model_loader.diffusers_loader import DiffusersPipelineLoader

            declare_weights(self.part, sources=buffer)
            self.weights_sources = [
                DiffusersPipelineLoader.ComponentSource(
                    str(root),
                    None,
                    None,
                    prefix="part.",
                    allow_patterns_overrides=["model.safetensors"],
                )
            ]
        else:
            declare_weights(self.part, sources=(WeightSource(str(root), files=("model.safetensors",)), buffer))

    def load_weights(self, weights):
        self.part.load_weights((name.removeprefix("part."), tensor) for name, tensor in weights)
        # Native pipelines can report constructor-loaded names; these are never write credit.
        return {"part.weight", "part.qkv", "part.scale", "part.cache"}


class PlainPipeline(nn.Module):
    def __init__(self, root):
        super().__init__()
        self.part = nn.Module()
        self.part.weight = nn.Parameter(torch.empty_strided((2, 3), (5, 1), device="meta"))
        self.part.alias = self.part.weight
        self.part.scalar = nn.Parameter(torch.empty((), device="meta"))
        self.part.empty = nn.Parameter(torch.empty((0, 3), device="meta"))
        declare_components(self, (ComponentDecl("dit", "dit", "part"),))
        declare_weights(self.part, sources=WeightSource(str(root), files=("model.safetensors",)))


class Storage:
    def __init__(self, manifest, host_names):
        self.views = {}
        self.notes = []
        self.sealed = False
        self.on_seal = None
        entries = [entry for entry in manifest.entries if entry.name in host_names]
        self.arena = torch.empty(sum(entry.nbytes + 64 for entry in entries), dtype=torch.uint8)
        offset = 0
        for entry in entries:
            offset = (offset + 63) // 64 * 64
            self.views[entry.name] = (
                self.arena.narrow(0, offset, entry.nbytes)
                .view(entry.dtype)
                .as_strided(
                    entry.shape,
                    entry.stride,
                )
            )
            offset += entry.nbytes

    def note_written(self, name):
        assert name not in self.notes
        self.notes.append(name)

    def seal(self, manifest):
        assert set(self.notes) == self.views.keys()
        for entry in manifest.entries:
            if entry.residency == "host":
                tensor = manifest.live(entry.name)[0]
                assert tensor.data_ptr() == self.views[entry.name].data_ptr()
        if self.on_seal is not None:
            self.on_seal(manifest)
        self.sealed = True


class Transaction:
    def __init__(self, storage):
        self.storage = storage

    def target(self, name):
        return self.storage.views.get(name)


@pytest.fixture
def native(tmp_path, monkeypatch):
    owner = object()
    set_process_weight_stack(WeightStack.UNIFIED, owner=owner)
    loaders = []

    def make(*, mode="normal", pipeline=False, missing=None, host=True, plain=False, buffer_dtype=torch.float32):
        weights = {
            "weight": torch.tensor([[1.001, 2.002], [3.003, 4.004]]),
            "q": torch.full((2, 2), 10.0),
            "k": torch.full((2, 2), 20.0),
            "v": torch.full((2, 2), 30.0),
            "scale": torch.tensor([5.0, 6.0]),
            "ignored_head": torch.full((100,), -1.0),
        }
        if missing:
            weights.pop(missing)
        if plain:
            weights = {
                "alias": torch.arange(6.0).reshape(2, 3),
                "scalar": torch.tensor(9.0),
                "empty": torch.empty(0, 3),
            }
        save_file(weights, tmp_path / "model.safetensors")
        save_file({"cached": torch.tensor([7.0, 8.0], dtype=buffer_dtype)}, tmp_path / "cache.safetensors")
        context = replace(
            make_startup_context(),
            od_config=SimpleNamespace(
                model=str(tmp_path),
                revision=None,
                dtype=torch.float32,
                quantization_config=None,
                parallel_config=None,
            ),
        )
        loader = UnifiedLoader(context)
        loaders.append(loader)
        monkeypatch.setattr(
            loader, "_construct", lambda: PlainPipeline(tmp_path) if plain else NativePipeline(tmp_path, mode, pipeline)
        )
        model, catalog = loader.build_structure()
        preflight = loader.preflight(catalog, None)
        host_names = {entry.name for entry in preflight.expected_manifest.entries} if host else {"part.weight"}
        storage = Storage(preflight.expected_manifest, host_names)
        return loader, model, preflight, storage, Transaction(storage), weights

    try:
        yield make
    finally:
        for loader in loaders:
            loader.close()
        clear_process_weight_stack(owner=owner)


@pytest.mark.parametrize("pipeline", [False, True])
@pytest.mark.parametrize("host", [False, True])
def test_real_native_values_identity_aliases_buffers_and_live_manifest(native, pipeline, host, monkeypatch):
    loader, model, preflight, storage, transaction, weights = native(pipeline=pipeline, host=host)
    parameter = model.part.weight
    marker = parameter.marker
    weight_loader = parameter.weight_loader
    read = preflight.reader_state._read
    read_keys = []

    def record_read(file, header):
        read_keys.append(header.key)
        return read(file, header)

    monkeypatch.setattr(preflight.reader_state, "_read", record_read)
    loader.write(model, storage, transaction)
    assert model.part.weight is parameter is model.part.alias
    assert type(parameter) is SpecialParameter and not parameter.requires_grad
    assert parameter.marker is marker and parameter.weight_loader is weight_loader
    assert torch.equal(parameter, weights["weight"])
    assert torch.equal(model.part.qkv, torch.cat([weights["q"], weights["k"], weights["v"]]))
    assert torch.equal(model.part.scale, weights["scale"])
    assert torch.equal(model.part.cache, torch.tensor([7.0, 8.0]))
    assert "ignored_head" not in read_keys
    assert sorted(storage.notes) == sorted(storage.views)
    final = loader.finalize(model, storage)
    assert storage.sealed and not model.training and not model.part.training
    assert final.expected_digest == preflight.expected_manifest.digest()
    assert final.live("part.weight") == (parameter,)
    assert final.live("part.alias") == (parameter,)
    assert [entry.name for entry in final.entries] == [entry.name for entry in preflight.expected_manifest.entries]
    assert {entry.storage_key for entry in final.entries if entry.residency == "host"} == storage.views.keys()
    assert loader.ctx.memory_pools.events == ["weights:enter", "weights:exit"]
    loader.close()
    loader.close()
    assert torch.equal(model.part.weight, weights["weight"])
    assert final.live("part.weight")[0] is parameter


def test_intermediate_native_dtype_rounding_is_preserved(native):
    loader, model, preflight, storage, transaction, weights = native(mode="round")
    loader.write(model, storage, transaction)
    assert model.part.weight.dtype == torch.float32
    assert torch.equal(model.part.weight, weights["weight"].to(torch.bfloat16).to(torch.float32))
    assert not torch.equal(model.part.weight, weights["weight"])
    loader.finalize(model, storage)


def test_plain_writer_alias_source_scalar_empty_and_full_strided_target(native):
    loader, model, preflight, storage, transaction, weights = native(plain=True)
    loader.write(model, storage, transaction)
    assert model.part.weight is model.part.alias
    assert model.part.weight.stride() == (5, 1)
    assert torch.equal(model.part.weight, weights["alias"])
    assert model.part.scalar.item() == 9
    assert model.part.empty.shape == (0, 3)
    assert len(storage.notes) == 3
    final = loader.finalize(model, storage)
    assert final.live("part.weight")[0] is model.part.weight


def test_overlapping_transaction_targets_fail_before_writes(native):
    loader, model, preflight, storage, transaction, weights = native()
    storage.views["part.scale"] = storage.views["part.weight"].view(-1)[:2]
    with pytest.raises(WriteError, match="targets overlap"):
        loader.write(model, storage, transaction)
    assert model.part.weight.is_meta and model.part.scale.device.type == "cpu"
    assert storage.notes == []


def test_close_after_write_restores_unfinalized_bindings(native):
    loader, model, preflight, storage, transaction, weights = native()
    parameter, buffer = model.part.weight, model.part.scale
    loader.write(model, storage, transaction)
    assert not parameter.is_meta
    loader.close()
    assert parameter.is_meta and model.part.weight is model.part.alias is parameter
    assert model.part.scale is buffer and model.part.cache.is_meta
    assert not storage.sealed


@pytest.mark.parametrize("pipeline", [False, True])
@pytest.mark.parametrize("dtype", [torch.float16, torch.float64])
def test_buffer_source_dtype_mismatch_rejected_before_custom_writer(native, pipeline, dtype):
    loader, model, preflight, storage, transaction, weights = native(pipeline=pipeline, buffer_dtype=dtype)
    parameter = model.part.weight
    with pytest.raises(WriteError, match="buffer.*dtype") as error:
        loader.write(model, storage, transaction)
    assert "part.cache" in str(error.value)
    assert model.part.weight is model.part.alias is parameter
    assert parameter.is_meta and model.part.cache.is_meta
    assert storage.notes == [] and not storage.sealed


def test_close_always_restores_read_traps_after_writer_cleanup_error(native, monkeypatch):
    original_load = torch.load
    loader, model, preflight, storage, transaction, weights = native()
    loader.write(model, storage, transaction)
    close = loader._writer.close

    def fail_close():
        close()
        raise RuntimeError("writer close probe failed")

    monkeypatch.setattr(loader._writer, "close", fail_close)
    with pytest.raises(RuntimeError, match="writer close probe failed"):
        loader.close()
    assert loader.context.phase == "CLOSED" and torch.load is original_load
    assert model.part.weight.is_meta
    with pytest.raises(LifecycleError, match="closed"):
        next(preflight.reader_state.iter_tensors("part"))


def test_finalization_preserves_original_seal_failure(native):
    loader, model, preflight, storage, transaction, weights = native()
    loader.write(model, storage, transaction)
    original = ValueError("seal probe failed")

    def fail(manifest):
        raise original

    storage.on_seal = fail
    with pytest.raises(FinalizeError, match="seal probe failed") as error:
        loader.finalize(model, storage)
    assert error.value.__cause__ is original
    assert model.part.weight.is_meta and model.part.cache.is_meta


@pytest.mark.parametrize(
    "mode,missing,match",
    [
        ("normal", "v", "incomplete native tensor writes"),
        ("reported_only", None, "incomplete native tensor writes"),
        ("duplicate", None, "overlapping tensor write"),
        ("caught_duplicate", None, "overlapping tensor write"),
        ("caught_read", None, "checkpoint read violations"),
        ("caught_shape", None, "destination write failed"),
        ("replace", None, "changed a bound tensor"),
        ("replace_object", None, "changed a bound tensor"),
    ],
)
def test_missing_fused_bytes_false_credit_and_mutation_fail_and_restore(native, mode, missing, match):
    loader, model, preflight, storage, transaction, weights = native(mode=mode, missing=missing)
    parameter = model.part.weight
    old_buffer = model.part.scale
    with pytest.raises((WriteError, FinalizeError), match=match) as error:
        loader.write(model, storage, transaction)
    if mode == "caught_shape":
        assert isinstance(error.value.__cause__, RuntimeError)
    assert model.part.weight is parameter is model.part.alias
    assert model.part.weight.is_meta and model.part.qkv.is_meta and model.part.cache.is_meta
    assert model.part.scale is old_buffer
    assert not storage.sealed
    loader.close()
    assert model.part.weight.is_meta


@pytest.mark.parametrize("phase", ["seal", "eval"])
def test_finalization_forbids_post_seal_byte_changes_and_restores_bindings(native, phase):
    loader, model, preflight, storage, transaction, weights = native(mode="eval_write" if phase == "eval" else "normal")
    loader.write(model, storage, transaction)
    if phase == "seal":
        storage.on_seal = lambda final: final.live("part.weight")[0].data.zero_()
    with pytest.raises(FinalizeError, match="immutable after sealing"):
        loader.finalize(model, storage)
    assert model.part.weight.is_meta and model.part.cache.is_meta


def test_transaction_layout_validation_and_operation_lifecycle(native):
    loader, model, preflight, storage, transaction, weights = native()
    with pytest.raises(LifecycleError, match="successful native write"):
        loader.finalize(model, storage)
    storage.views["part.weight"] = torch.empty(4)
    with pytest.raises(WriteError, match="invalid final layout"):
        loader.write(model, storage, transaction)
    assert model.part.weight.is_meta
    with pytest.raises(LifecycleError, match="only once"):
        loader.write(model, storage, transaction)
