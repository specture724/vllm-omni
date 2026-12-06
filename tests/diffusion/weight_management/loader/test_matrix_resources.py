# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import copy
import hashlib
import json
import os
import shutil
import subprocess
import sys
from dataclasses import asdict, replace
from pathlib import Path

import pytest
from vllm.config import VllmConfig

from tests.diffusion.models.minimax_h3 import test_minimax_h3_unified as native_fixtures
from tests.diffusion.weight_management.fakes import make_startup_context
from tests.diffusion.weight_management.policy import test_constructed_translation as translation_fixtures
from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.models.minimax_h3.unified_build import validate_native_profile
from vllm_omni.diffusion.weight_management.errors import ConstructionError
from vllm_omni.diffusion.weight_management.loader.matrix import (
    ConstructionResult,
    construction_matrix,
    write_structure_matrix,
)

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]
unified = native_fixtures.unified
native_checkpoint = native_fixtures.native_metadata_checkpoint
native_pipeline_options = translation_fixtures.native_pipeline_options
HERE = Path(__file__).parent
ROOT = HERE.parents[3]


@pytest.fixture
def single_rank_tp():
    from torch import distributed
    from vllm.distributed.parallel_state import get_tp_group
    from vllm.utils.network_utils import get_file_store_init_method

    from vllm_omni.diffusion.distributed import parallel_state

    distributed.init_process_group(
        "gloo",
        rank=0,
        world_size=1,
        init_method=get_file_store_init_method(),
    )
    try:
        parallel_state.init_distributed_environment(world_size=1, rank=0, local_rank=0, backend="gloo")
        parallel_state.initialize_model_parallel(data_parallel_size=1, sequence_parallel_size=1, backend="gloo")
        yield get_tp_group()
    finally:
        parallel_state.destroy_model_parallel()
        parallel_state.destroy_distributed_environment()
        if distributed.is_initialized():
            distributed.destroy_process_group()


def _files(path):
    files = sorted(
        item for item in path.rglob("*") if item.is_file() and not {".cache", "__pycache__"} & set(item.parts)
    )
    assert not any(item.suffix in {".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".onnx", ".gguf"} for item in files)
    return files


def _provenance(path, model_id, previous, sources=()):
    files = _files(path)
    digest = hashlib.sha256()
    for item in files:
        digest.update(str(item.relative_to(path)).encode() + b"\0" + item.read_bytes() + b"\0")
    return {
        **previous,
        "model_id": model_id,
        "metadata_file_count": len(files),
        "metadata_sha256": digest.hexdigest(),
        "native_config_sources": [
            {"path": name, "selection": selection, "sha256": hashlib.sha256((ROOT / name).read_bytes()).hexdigest()}
            for name, selection in sources
        ],
    }


def _profiles(options, *, decoder):
    changes: dict[str, dict[str, object]] = {
        "dense baseline": {},
        "in-memory AdaLN result cache": {"cache_config": {"minimax_h3_adaln_cache": True}},
        "generic postcommit compile": {"enforce_eager": False},
        "Ref2VA task": {"task_type": "ref2va"},
        "external AdaLN sidecar": {"additional_config": {"minimax_h3_adaln_cache_path": "unopened.safetensors"}},
        "LiteVAE decoder": {"additional_config": {"lightvae_decoder_path": "unopened.safetensors"}},
        "legacy AdaLN weight-offload setting": {"cache_config": {"minimax_h3_adaln_offload": True}},
        "external cache backend": {"cache_backend": "cache_dit"},
    }
    if decoder:
        changes = {
            name: fields
            for name, fields in changes.items()
            if name not in {"in-memory AdaLN result cache", "Ref2VA task", "legacy AdaLN weight-offload setting"}
        }
    result = {}
    for name, fields in changes.items():
        config = copy.copy(options)
        for key, value in fields.items():
            setattr(config, key, value)
        try:
            validate_native_profile(config, decoder=decoder)
        except ConstructionError as error:
            result[name] = {"status": "rejected", "message": error.what}
        else:
            result[name] = {"status": "accepted", "message": None}
    return result


def _resources(manifest, resource_root, tmp_path, native_options=None):
    from vllm_omni.diffusion.registry import DiffusionModelRegistry

    resources = {}
    native = {"MiniMaxH3Pipeline", "MiniMaxH3DecoderPipeline"}
    for name in sorted(DiffusionModelRegistry.get_supported_archs()):
        if (name in native) != (native_options is not None):
            continue
        record = manifest[name]
        record.pop("profile_checks", None)
        previous = record.get("construction_resource") or {}
        record["construction_resource"] = None
        sources: tuple[tuple[str, str], ...]
        if name in native:
            options = replace(native_options, model_class_name=name)
            assert options.model is not None
            metadata = Path(options.model)
            sources = (
                ("tests/diffusion/models/minimax_h3/test_minimax_h3_unified.py", "native_metadata_checkpoint"),
                (
                    "vllm_omni/diffusion/models/minimax_h3/unified_build.py",
                    "native component declarations and profile guards",
                ),
                ("tests/diffusion/weight_management/policy/test_constructed_translation.py", "native_pipeline_options"),
            )
            record["profile_checks"] = _profiles(options, decoder=name == "MiniMaxH3DecoderPipeline")
        else:
            model_id = previous.get("model_id") or record.get("model_id")
            if not model_id:
                continue
            metadata = Path(resource_root) / model_id.replace("/", "--")
            if not metadata.is_dir() or not _files(metadata) and not previous.get("native_config_sources"):
                continue
            options_fields = previous.get("constructor_options", {})
            fixture = record.get("resource_dir")
            if fixture is not None and (ROOT / fixture).is_dir():
                target = tmp_path / name
                shutil.copytree(metadata, target, ignore=shutil.ignore_patterns(".cache", "__pycache__"))
                shutil.copytree(ROOT / fixture, target, dirs_exist_ok=True)
                metadata = target
            options = OmniDiffusionConfig(
                model=str(metadata),
                model_class_name=name,
                weight_backend="unified",
                enforce_eager=True,
                **options_fields,
            )
            sources = tuple((item["path"], item["selection"]) for item in previous.get("native_config_sources", []))
            if name == "VideoDepthAnythingPipeline":
                options.model = model_id
        record["construction_resource"] = _provenance(metadata, record["model_id"], previous, sources)
        resources[name] = replace(
            make_startup_context(),
            od_config=options,
            vllm_config=VllmConfig(),
            load_format="diffusers" if name == "DiffusersAdapterPipeline" else "default",
        )
    return resources


def _record(results, manifest, names):
    previous = json.loads((HERE / "structure_matrix.json").read_text())
    if os.environ.get("UPDATE_STRUCTURE_MATRIX") == "1":
        combined = {name: ConstructionResult(**row) for name, row in previous.items()}
        combined.update({name: results[name] for name in names})
        write_structure_matrix(HERE / "structure_matrix.json", combined)
        (HERE / "structure_resources.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        import yaml

        discovery_path = HERE.parent / "offload/expectations/discovery.yaml"
        discovery = yaml.safe_load(discovery_path.read_text())
        for name in names:
            discovery[name]["construction_status"] = results[name].status
            discovery[name]["construction_failure"] = results[name].failure
        discovery_path.write_text(
            "# Discovery checks and construction status from the recorded Loader matrix.\n"
            "# Metadata construction does not establish execution support.\n"
            + yaml.safe_dump(discovery, sort_keys=False)
        )
    expected = json.loads((HERE / "structure_matrix.json").read_text())
    expected_resources = json.loads((HERE / "structure_resources.json").read_text())
    assert {name: expected_resources[name] for name in names} == {name: manifest[name] for name in names}
    assert {name: expected[name] for name in names} == json.loads(
        json.dumps({name: asdict(results[name]) for name in names})
    )
    print(
        json.dumps(
            {name: [results[name].status, results[name].failure, results[name].locations] for name in sorted(names)},
            indent=2,
        )
    )


def test_regenerate_non_native_matrix_from_available_metadata(request, tmp_path):
    from vllm_omni.diffusion.registry import DiffusionModelRegistry

    resource_root = os.environ.get("OFFLOADER_MATRIX_RESOURCE_ROOT")
    if not resource_root:
        pytest.skip("set OFFLOADER_MATRIX_RESOURCE_ROOT to rerun metadata bundles; no runtime support inference")
    assert resource_root is not None
    if os.environ.get("OFFLOADER_MATRIX_CHILD") != "1":
        command = [sys.executable, "-m", "pytest", "-o", "addopts=", "-p", "no:cacheprovider", "-q", "-s"]
        if os.environ.get("PYTEST_DISABLE_PLUGIN_AUTOLOAD") == "1":
            command += ["-p", "pytest_mock", "-p", "pytest_asyncio.plugin"]
        command.append(__file__ + "::test_regenerate_non_native_matrix_from_available_metadata")
        completed = subprocess.run(
            command,
            env={**os.environ, "OFFLOADER_MATRIX_CHILD": "1"},
            capture_output=True,
            text=True,
            timeout=300,
        )
        print(completed.stdout)
        print(completed.stderr)
        assert completed.returncode == 0
        return
    request.getfixturevalue("unified")
    request.getfixturevalue("single_rank_tp")
    manifest = json.loads((HERE / "structure_resources.json").read_text())
    resources = _resources(manifest, resource_root, tmp_path)
    results = construction_matrix(resources, expected_weight_bearing=set(resources))
    names = DiffusionModelRegistry.get_supported_archs() - {"MiniMaxH3Pipeline", "MiniMaxH3DecoderPipeline"}
    _record(results, manifest, names)
    assert all(not getattr(context.memory_pools, "events") for context in resources.values())


def test_native_metadata_only_loader_and_profile_results(native_pipeline_options, tmp_path):
    manifest = json.loads((HERE / "structure_resources.json").read_text())
    resources = _resources(manifest, "", tmp_path, native_pipeline_options)
    results = construction_matrix(resources, expected_weight_bearing=set(resources))
    _record(results, manifest, set(resources))
    assert all(results[name].status == "success" for name in resources), {
        name: asdict(results[name]) for name in resources
    }
    assert all(not getattr(context.memory_pools, "events") for context in resources.values())
