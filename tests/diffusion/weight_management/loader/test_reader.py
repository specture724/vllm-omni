# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Native preflight inspects actual safetensors headers and streams trusted reads."""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import safetensors
import torch
from safetensors.torch import save_file
from torch import nn

from tests.diffusion.weight_management.fakes import make_startup_context
from vllm_omni.diffusion.model_loader.construct import BufferSource, WeightDeclaration, WeightSource, declare_weights
from vllm_omni.diffusion.weight_management.components import ComponentDecl, declare_components
from vllm_omni.diffusion.weight_management.errors import ConstructionError, LifecycleError, PreflightError
from vllm_omni.diffusion.weight_management.interfaces import WeightStack
from vllm_omni.diffusion.weight_management.loader.catalog import build_catalog
from vllm_omni.diffusion.weight_management.loader.context import StructureContext
from vllm_omni.diffusion.weight_management.loader.loader import UnifiedLoader
from vllm_omni.diffusion.weight_management.loader.manifest import expected_manifest
from vllm_omni.diffusion.weight_management.loader.reader import NativeReader
from vllm_omni.diffusion.weight_management.startup import clear_process_weight_stack, set_process_weight_stack

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def context_for(path):
    return replace(
        make_startup_context(),
        od_config=SimpleNamespace(
            model=str(path),
            revision=None,
            dtype=torch.float32,
            quantization_config=None,
            parallel_config=None,
        ),
    )


@pytest.fixture
def unified():
    owner = object()
    set_process_weight_stack(WeightStack.UNIFIED, owner=owner)
    try:
        yield
    finally:
        clear_process_weight_stack(owner=owner)


def prepare(path, sources, *, custom=False):
    model = nn.Module()
    model.part = nn.Linear(2, 2, bias=False, device="meta")
    declare_components(model, (ComponentDecl("dit", "dit", "part"),))
    catalog = build_catalog(model, sources={"part.weight": "declared:part"})
    declaration = WeightDeclaration(
        model.part, tuple(sources), None, (lambda module, weights: None) if custom else None
    )
    return model, catalog, declaration


def test_shards_filters_prefixes_and_declaration_order(tmp_path):
    save_file(
        {"orig.weight": torch.arange(4.0).reshape(2, 2), "ignored": torch.ones(1)}, tmp_path / "part-2.safetensors"
    )
    save_file({"orig.other": torch.tensor([10.0])}, tmp_path / "part-10.safetensors")
    source = WeightSource(str(tmp_path), strip_prefix="orig.", add_prefix="dst.", include=("orig.*",))
    with StructureContext() as context:
        reader = NativeReader(context_for(tmp_path), context.trap)
        stream = reader.resolve("part", source)
        assert [file.relative for file in stream.files] == ["part-2.safetensors", "part-10.safetensors"]
        assert [tensor.name for file in stream.files for tensor in file.tensors] == ["dst.weight", "dst.other"]
        reader.streams = (stream,)
        values = []
        for name, tensor in reader.iter_tensors("part"):
            target = torch.empty(tensor.shape)
            target.copy_(tensor)
            values.append((name, target))
        assert torch.equal(values[0][1], torch.arange(4.0).reshape(2, 2))
        assert values[1][1].item() == 10
        context.check_violations()


def test_explicit_multiple_files_and_ordered_sources(tmp_path):
    save_file({"weight": torch.ones(2, 2)}, tmp_path / "a.safetensors")
    save_file({"extra": torch.ones(1)}, tmp_path / "b.safetensors")
    save_file({"ignored": torch.ones(1)}, tmp_path / "unselected.safetensors")
    with StructureContext() as context:
        reader = NativeReader(context_for(tmp_path), context.trap)
        selected = reader.resolve("part", WeightSource(str(tmp_path), files=("b.safetensors", "a.safetensors")))
        assert [file.relative for file in selected.files] == ["a.safetensors", "b.safetensors"]
        reader.streams = (
            reader.resolve("part", WeightSource(str(tmp_path), files=("b.safetensors",))),
            reader.resolve("part", WeightSource(str(tmp_path), files=("a.safetensors",))),
        )
        assert [name for name, tensor in reader.iter_tensors("part")] == ["extra", "weight"]


def test_remote_resolution_keeps_pinned_revision_and_excludes_cache_path(tmp_path):
    from vllm_omni.diffusion.model_loader.diffusers_loader import DiffusersPipelineLoader

    first, second = tmp_path / "cache-one" / "snapshots" / "abc123", tmp_path / "cache-two" / "snapshots" / "abc123"
    for root in (first, second):
        (root / "component").mkdir(parents=True)
        save_file({"weight": torch.ones(2, 2)}, root / "component" / "model.safetensors")
    source = WeightSource("organization/model", revision="release", subfolder="component")
    model, catalog, declaration = prepare(tmp_path, (source,))
    with StructureContext() as context:
        reader = NativeReader(context_for(tmp_path), context.trap)
        calls = []
        current = [first]

        def resolve(location, subfolder, revision, fallback, patterns):
            calls.append((location, subfolder, revision, fallback, patterns))
            root = current[0] / subfolder
            return str(root), [str(root / "model.safetensors")], True

        resolver = DiffusersPipelineLoader.__new__(DiffusersPipelineLoader)
        resolver._prepare_weights = resolve
        reader._resolver = resolver
        identities = reader.prepare(
            model, catalog, {id(model.part): declaration}, {"part": model.part}, expected_manifest(catalog)
        )
        assert reader.streams[0].files[0].revision == "abc123"
        current[0] = second
        assert (
            reader.prepare(
                model, catalog, {id(model.part): declaration}, {"part": model.part}, expected_manifest(catalog)
            )
            == identities
        )
        assert calls == [("organization/model", "component", "release", False, None)] * 2


def test_preflight_reads_only_headers_and_lazy_views_skip_meta_copies(tmp_path, monkeypatch):
    save_file({"weight": torch.arange(4.0).reshape(2, 2)}, tmp_path / "model.safetensors")
    model, catalog, declaration = prepare(tmp_path, (WeightSource(str(tmp_path)),))
    with StructureContext() as context:
        reader = NativeReader(context_for(tmp_path), context.trap)
        read = reader._read
        calls = []

        def record_read(*args):
            calls.append(args)
            return read(*args)

        monkeypatch.setattr(reader, "_read", record_read)
        identities = reader.prepare(
            model, catalog, {id(model.part): declaration}, {"part": model.part}, expected_manifest(catalog)
        )
        assert identities.keys() == {"dit"}
        name, tensor = next(reader.iter_tensors("part"))
        view = tensor[:, 1:].t().to(torch.float64)
        assert name == "weight" and tensor.device.type == "cpu" and not calls
        torch.empty(view.shape, device="meta", dtype=view.dtype).copy_(view)
        assert not calls
        target = torch.empty(view.shape, dtype=view.dtype)
        target.copy_(view)
        assert torch.equal(target, torch.tensor([[1.0, 3.0]], dtype=torch.float64))
        assert len(calls) == 1 and not context.trap.violations
        reader.close()
        reader.close()
        with pytest.raises(LifecycleError, match="closed"):
            target.copy_(view)


def test_trusted_scope_does_not_escape_iterator(tmp_path):
    save_file({"weight": torch.ones(2, 2)}, tmp_path / "model.safetensors")
    with StructureContext() as context:
        reader = NativeReader(context_for(tmp_path), context.trap)
        reader.streams = (reader.resolve("part", WeightSource(str(tmp_path))),)
        _, tensor = next(reader.iter_tensors("part"))
        torch.empty(2, 2).copy_(tensor)
        with safetensors.safe_open(tmp_path / "model.safetensors", framework="pt") as handle:
            with pytest.raises(ConstructionError, match="checkpoint read rejected"):
                handle.get_tensor("weight")


def test_header_preflight_never_reads_payload_bytes(tmp_path, monkeypatch):
    file = tmp_path / "model.safetensors"
    save_file({"weight": torch.ones(2, 2)}, file)
    limit = 8 + int.from_bytes(file.read_bytes()[:8], "little")
    original = Path.open
    reads = []

    class HeaderOnly:
        def __init__(self, handle):
            self.handle = handle

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.handle.close()

        def read(self, size):
            assert self.handle.tell() + size <= limit
            reads.append(size)
            return self.handle.read(size)

    def open_path(path, *args, **kwargs):
        handle = original(path, *args, **kwargs)
        return HeaderOnly(handle) if path == file else handle

    with StructureContext() as context:
        monkeypatch.setattr(Path, "open", open_path)
        reader = NativeReader(context_for(tmp_path), context.trap)
        reader.resolve("part", WeightSource(str(file)))
        assert reads == [8, limit - 8]


def test_empty_inventory_and_duplicate_ordered_sources_cannot_succeed(tmp_path):
    save_file({"weight": torch.ones(2, 2)}, tmp_path / "model.safetensors")
    source = WeightSource(str(tmp_path))
    model, catalog, declaration = prepare(tmp_path, (source, source))
    with StructureContext() as context:
        reader = NativeReader(context_for(tmp_path), context.trap)
        with pytest.raises(PreflightError, match="duplicate selected checkpoint key across sources"):
            reader.prepare(
                model, catalog, {id(model.part): declaration}, {"part": model.part}, expected_manifest(catalog)
            )
        with pytest.raises(PreflightError, match="no checkpoint sources"):
            reader.prepare(model, catalog, {}, {"part": model.part}, expected_manifest(catalog))
        with pytest.raises(PreflightError, match="buffer source key"):
            reader.resolve("part", BufferSource("cache", str(tmp_path), "model.safetensors", key="missing"))


@pytest.mark.parametrize("custom", [False, True])
def test_native_custom_mapping_is_checked_by_writer_not_literal_keys(tmp_path, custom):
    save_file({"packed_qkv": torch.ones(6, 2)}, tmp_path / "model.safetensors")
    model, catalog, declaration = prepare(tmp_path, (WeightSource(str(tmp_path)),), custom=custom)
    with StructureContext() as context:
        reader = NativeReader(context_for(tmp_path), context.trap)
        if custom:
            reader.prepare(
                model, catalog, {id(model.part): declaration}, {"part": model.part}, expected_manifest(catalog)
            )
        else:
            with pytest.raises(PreflightError, match="required checkpoint key.*part.weight"):
                reader.prepare(
                    model, catalog, {id(model.part): declaration}, {"part": model.part}, expected_manifest(catalog)
                )


def test_source_backed_buffer_and_pipeline_prefixed_stream(tmp_path):
    from vllm_omni.diffusion.model_loader.diffusers_loader import DiffusersPipelineLoader

    save_file({"cached": torch.tensor([7.0, 8.0])}, tmp_path / "buffer.safetensors")
    save_file({"qkv": torch.ones(6, 2)}, tmp_path / "dit.safetensors")
    model = nn.Module()
    model.part = nn.Module()
    model.part.register_buffer("lookup", torch.empty(2, device="meta"), persistent=False)
    model.weights_sources = [
        DiffusersPipelineLoader.ComponentSource(
            str(tmp_path),
            None,
            None,
            prefix="part.",
            allow_patterns_overrides=["dit.safetensors"],
        )
    ]
    declare_components(model, (ComponentDecl("dit", "dit", "part"),))
    catalog = build_catalog(model, sources={"part.lookup": "declared:part"})
    declaration = WeightDeclaration(
        model.part, (BufferSource("lookup", str(tmp_path), "buffer.safetensors", "cached"),), None, None
    )
    with StructureContext() as context:
        reader = NativeReader(context_for(tmp_path), context.trap)
        reader.prepare(model, catalog, {id(model.part): declaration}, {"part": model.part}, expected_manifest(catalog))
        assert next(reader.iter_tensors("part"))[0] == "lookup"
        assert next(reader.iter_tensors(pipeline=True))[0] == "part.qkv"


@pytest.mark.parametrize("case", ["missing", "duplicate", "prefix", "empty", "torch", "bad_header", "bad_extent"])
def test_invalid_native_sources_fail_with_location(tmp_path, case):
    save_file({"weight": torch.ones(2, 2)}, tmp_path / "model.safetensors")
    source = WeightSource(str(tmp_path))
    if case == "missing":
        source = replace(source, files=("absent.safetensors",))
    elif case == "duplicate":
        save_file({"weight": torch.zeros(2, 2)}, tmp_path / "other.safetensors")
    elif case == "prefix":
        source = replace(source, strip_prefix="wrong.")
    elif case == "empty":
        source = replace(source, exclude=("*",))
    elif case == "torch":
        source = replace(source, format="torch")
    elif case == "bad_header":
        (tmp_path / "model.safetensors").write_bytes(b"not-a-header")
    elif case == "bad_extent":
        with (tmp_path / "model.safetensors").open("ab") as handle:
            handle.write(b"extra")
    with StructureContext() as context:
        reader = NativeReader(context_for(tmp_path), context.trap)
        with pytest.raises(PreflightError) as error:
            reader.resolve("part", source)
        assert error.value.where and str(tmp_path) in error.value.where


def test_index_missing_shard_and_duplicate_header(tmp_path):
    save_file({"weight": torch.ones(2, 2)}, tmp_path / "model-1.safetensors")
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {"weight": "model-1.safetensors", "missing": "model-2.safetensors"},
            }
        )
    )
    with StructureContext() as context:
        reader = NativeReader(context_for(tmp_path), context.trap)
        with pytest.raises(PreflightError, match="missing"):
            reader.resolve("part", WeightSource(str(tmp_path)))
        raw = b'{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"a":{}}'
        bad = tmp_path / "duplicate.safetensors"
        bad.write_bytes(len(raw).to_bytes(8, "little") + raw + b"0000")
        with pytest.raises(PreflightError, match="duplicate header key"):
            reader.resolve("part", WeightSource(str(bad)))


def test_local_provenance_ignores_cache_path_and_detects_mapping_changes(tmp_path):
    first, second = tmp_path / "one", tmp_path / "two"
    first.mkdir()
    second.mkdir()
    for directory in (first, second):
        save_file({"weight": torch.ones(2, 2), "unused": torch.zeros(1)}, directory / "model.safetensors")
    model, catalog, declaration = prepare(tmp_path, (WeightSource(str(first), include=("weight",)),))
    with StructureContext() as context:
        reader = NativeReader(context_for(tmp_path), context.trap)
        manifest = expected_manifest(catalog)
        identities = reader.prepare(model, catalog, {id(model.part): declaration}, {"part": model.part}, manifest)
        first_file = reader.streams[0].files[0]
        second_file = reader.resolve("part", replace(declaration.sources[0], location=str(second))).files[0]
        assert first_file.header_digest == second_file.header_digest
        changed = replace(declaration, sources=(replace(declaration.sources[0], exclude=("unused",)),))
        assert reader.prepare(model, catalog, {id(model.part): changed}, {"part": model.part}, manifest) != identities
        iterator = reader.iter_tensors("part")
        _, tensor = next(iterator)
        with (first / "model.safetensors").open("ab") as handle:
            handle.write(b"x")
        with pytest.raises(PreflightError, match="changed after preflight"):
            torch.empty(2, 2).copy_(tensor)


def test_loader_preflight_lifecycle_and_no_empty_success(tmp_path, monkeypatch, unified):
    save_file({"weight": torch.ones(2, 2)}, tmp_path / "model.safetensors")
    loader = UnifiedLoader(context_for(tmp_path))

    def construct():
        model = nn.Module()
        model.part = nn.Linear(2, 2, bias=False)
        declare_components(model, (ComponentDecl("dit", "dit", "part"),))
        declare_weights(model.part, sources=WeightSource(str(tmp_path)))
        return model

    monkeypatch.setattr(loader, "_construct", construct)
    model, catalog = loader.build_structure()
    result = loader.preflight(catalog, None)
    assert result.expected_manifest.entries[0].name == "part.weight"
    assert result.content_identities.keys() == {"dit"}
    with pytest.raises(LifecycleError, match="once"):
        loader.preflight(catalog, None)
    loader.close()
    with pytest.raises(LifecycleError, match="closed"):
        next(result.reader_state.iter_tensors("part"))
