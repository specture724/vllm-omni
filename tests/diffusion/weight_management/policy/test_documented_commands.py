# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import json
import re
import shlex
from dataclasses import replace
from pathlib import Path
from typing import get_args

import pytest

from tests.diffusion.weight_management.fakes import make_startup_context
from tests.diffusion.weight_management.offload.conftest import topology
from tests.diffusion.weight_management.policy import test_constructed_translation as native_fixtures
from vllm_omni.config.config_factory import StageConfigFactory
from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.weight_management.loader.catalog import build_catalog
from vllm_omni.diffusion.weight_management.offload.planner import UnifiedOffloader
from vllm_omni.diffusion.weight_management.policy import ComponentRef, json_schema, resolve_selection, startup_policy
from vllm_omni.entrypoints.cli.serve import OmniServeCommand
from vllm_omni.utils.tracking_parser import TrackingArgumentParser

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]
unified = native_fixtures.unified
single_rank_tp = native_fixtures.single_rank_tp
native_checkpoint = native_fixtures.native_checkpoint
native_pipeline = native_fixtures.native_pipeline
ROOT = Path(__file__).resolve().parents[4]
DOCUMENTS = (
    "docs/user_guide/diffusion/cpu_offload.md",
    "docs/user_guide/diffusion/offloader/module_offload.md",
    "docs/user_guide/diffusion/offloader/layerwise_offload.md",
    "docs/user_guide/diffusion/offloader/distributed_layerwise_offload.md",
    "docs/user_guide/diffusion/lora.md",
    "docs/user_guide/diffusion/weight_management_migration.md",
    "recipes/MiniMaxAI/MiniMax-H3.md",
    "recipes/MiniMaxAI/MiniMax-H3-RTX-PRO-5000.md",
    "recipes/MiniMaxAI/MiniMax-H3-RTX-PRO-6000.md",
)


def test_documented_unified_commands_resolve_real_native_components_and_plan_groups(native_pipeline):
    parser = TrackingArgumentParser()
    OmniServeCommand().subparser_init(parser.add_subparsers(dest="command"))
    catalog = build_catalog(native_pipeline)
    refs = tuple(
        ComponentRef(name, catalog.entries[name].decl.role, catalog.entries[name].hsdp_managed)
        for name in catalog.declaration_order
    )
    checked = []
    for name in DOCUMENTS:
        blocks = re.findall(r"```bash\n(.*?)\n```", (ROOT / name).read_text(), re.DOTALL)
        commands = [block for block in blocks if "--weight-backend unified" in block]
        assert commands, name
        for block in commands:
            tokens = shlex.split(block.replace("\\\n", ""))
            assert tokens[:2] == ["vllm", "serve"], (name, block)
            args = parser.parse_args(tokens[1:])
            stage = StageConfigFactory.create_default_diffusion(args.get_explicit_kwargs_dict())[0]
            options = OmniDiffusionConfig.from_kwargs(**dict(stage["engine_args"]))
            assert options.weight_backend == "unified"
            policy = startup_policy(options, log=False)
            assert policy is not None
            selection = resolve_selection(policy, refs, pipeline=type(native_pipeline).__name__)
            assert not selection.unmatched, (name, selection.unmatched)
            groups = any(selector.setting and selector.setting.units for selector in policy.selectors)
            unit_count = None
            if groups:
                plan = UnifiedOffloader(replace(make_startup_context(), od_config=options)).plan(
                    build_catalog(native_pipeline), topology(), policy
                )
                unit_count = len(plan.units)
                assert unit_count > 0
                assert any(
                    "final_layer.adaln_proj.linear" in root for unit in plan.units.values() for root in unit.roots
                )
            checked.append({"document": name, "canonical": policy.origin.canonical, "group_units": unit_count})
    print(json.dumps(checked, indent=2))


def test_published_schema_and_dynamic_rank_values_match_public_sources():
    from vllm.config.lora import MaxLoRARanks

    assert (
        json.loads((ROOT / "docs/user_guide/diffusion/diffusion-offload-policy.schema.json").read_text())
        == json_schema()
    )
    ranks = ", ".join(map(str, get_args(MaxLoRARanks)))
    assert f"**{ranks}**" in (ROOT / "docs/user_guide/diffusion/lora.md").read_text()
