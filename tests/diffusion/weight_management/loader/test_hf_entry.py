# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""HF construction reads JSON, requires checked-in rules, and preserves legacy calls."""

import pytest
import torch
from diffusers import AutoencoderKL
from transformers import AutoModel, BertConfig, BertModel

from vllm_omni.diffusion.model_loader import construct
from vllm_omni.diffusion.model_loader.hub_prefetch import from_pretrained_with_prefetch
from vllm_omni.diffusion.weight_management.errors import ConstructionError
from vllm_omni.diffusion.weight_management.interfaces import WeightStack
from vllm_omni.diffusion.weight_management.loader.context import StructureContext, current_context
from vllm_omni.diffusion.weight_management.loader.rules import RuleTable
from vllm_omni.diffusion.weight_management.startup import clear_process_weight_stack, set_process_weight_stack

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def rule_fixture(cls="transformers.BertModel", post_construct=()):
    return RuleTable(
        cls=cls,
        version=1,
        validated_with={cls.partition(".")[0]: "5.22.0" if cls.startswith("transformers") else "0.42.1"},
        post_construct=post_construct,
    )


def post_construct(model):
    context = current_context()
    assert context is not None and context.phase == "CONSTRUCT"
    model.eval()


@pytest.fixture
def unified():
    owner = object()
    set_process_weight_stack(WeightStack.UNIFIED, owner=owner)
    try:
        yield
    finally:
        clear_process_weight_stack(owner=owner)


def test_prefetch_dispatch_constructs_json_only_and_declares_source(tmp_path, monkeypatch, unified):
    BertConfig(hidden_size=8, intermediate_size=8, num_hidden_layers=1, num_attention_heads=1).save_pretrained(tmp_path)
    rule: RuleTable = rule_fixture()
    monkeypatch.setattr(construct, "_rule_for", lambda cls: rule)
    with StructureContext() as context:
        model = from_pretrained_with_prefetch(
            AutoModel.from_pretrained,
            str(tmp_path),
            subfolder="",
            prefetch_list=[],
            local_files_only=True,
            torch_dtype=torch.float64,
        )
        assert isinstance(model, BertModel)
        assert all(parameter.is_meta and parameter.dtype == torch.float64 for parameter in model.parameters())
        declaration = context.declarations[id(model)]
        assert declaration.sources == (construct.WeightSource(str(tmp_path), subfolder=""),)
        assert declaration.rules is rule
        assert not context.trap.violations


def test_missing_rule_is_explicit_and_config_only_calls_still_work(tmp_path, unified):
    BertConfig(hidden_size=8, intermediate_size=8, num_hidden_layers=1, num_attention_heads=1).save_pretrained(tmp_path)
    assert isinstance(construct.hf_component(BertConfig.from_pretrained, str(tmp_path)), BertConfig)
    with StructureContext():
        with pytest.raises(ConstructionError, match="missing checked-in rule table.*BertModel") as error:
            construct.hf_component(BertModel.from_pretrained, str(tmp_path), local_files_only=True)
        assert ".rules.generate" in str(error.value)


def test_diffusers_construction_uses_requested_dtype_and_restores_default(monkeypatch, unified):
    rule: RuleTable = rule_fixture(cls="diffusers.AutoencoderKL")
    monkeypatch.setattr(construct, "_rule_for", lambda cls: rule)
    original_dtype = torch.get_default_dtype()
    with StructureContext() as context:
        model = construct.hf_component(
            AutoencoderKL.from_pretrained,
            "unused",
            config={"block_out_channels": (32,)},
            torch_dtype=torch.float16,
        )
        parameters = tuple(model.parameters())
        assert parameters and all(parameter.is_meta and parameter.dtype == torch.float16 for parameter in parameters)
        assert torch.get_default_dtype() == original_dtype
        assert context.declarations[id(model)].rules is rule
        assert not context.trap.violations
    assert torch.get_default_dtype() == original_dtype


def test_diffusers_constructor_error_restores_default_dtype(monkeypatch, unified):
    rule: RuleTable = rule_fixture(cls="diffusers.AutoencoderKL")
    monkeypatch.setattr(construct, "_rule_for", lambda cls: rule)
    original_dtype = torch.get_default_dtype()
    with StructureContext() as context:
        with pytest.raises(ValueError, match="must be divisible by num_groups"):
            construct.hf_component(
                AutoencoderKL.from_pretrained,
                "unused",
                config={"block_out_channels": (32,), "norm_num_groups": 3},
                torch_dtype=torch.float16,
            )
        assert torch.get_default_dtype() == original_dtype
        assert not context.declarations
    assert torch.get_default_dtype() == original_dtype


def test_hf_configuration_factory_must_return_its_resolved_model_class(tmp_path, monkeypatch, unified):
    BertConfig(hidden_size=8, intermediate_size=8, num_hidden_layers=1, num_attention_heads=1).save_pretrained(tmp_path)
    monkeypatch.setattr(construct, "_rule_for", lambda cls: rule_fixture())
    monkeypatch.setattr(BertModel, "_from_config", classmethod(lambda cls, config, **kwargs: torch.nn.Linear(1, 1)))
    with StructureContext() as context:
        with pytest.raises(ConstructionError, match="factory must return an instance of.*BertModel"):
            construct.hf_component(AutoModel.from_pretrained, str(tmp_path), local_files_only=True)
        assert not context.declarations


@pytest.mark.parametrize(
    "options",
    [
        {"device_map": "cpu"},
        {"low_cpu_mem_usage": False},
        {"quantization_config": None},
        {"offload_folder": "offload"},
        {"use_safetensors": True},
    ],
)
def test_loading_mechanisms_rejected_before_construction(tmp_path, unified, options):
    with StructureContext():
        with pytest.raises(ConstructionError, match="unsupported HF loading"):
            construct.hf_component(BertModel.from_pretrained, str(tmp_path), **options)


def test_embedded_quantization_is_rejected_from_json(tmp_path, unified):
    config = BertConfig(hidden_size=8, intermediate_size=8, num_hidden_layers=1, num_attention_heads=1)
    config.quantization_config = {"quant_method": "gptq"}
    config.save_pretrained(tmp_path)
    with StructureContext():
        with pytest.raises(ConstructionError, match="embedded quantization_config"):
            construct.hf_component(BertModel.from_pretrained, str(tmp_path), local_files_only=True)


def test_hf_legacy_factory_receives_exact_args_and_no_retry():
    calls = []

    def factory(*args, **kwargs):
        calls.append((args, kwargs))
        return "unchanged"

    assert construct.hf_component(factory, "model", "positional", custom=True) == "unchanged"
    assert calls == [(("model", "positional"), {"custom": True})]


def test_hf_source_metadata_and_callback_stay_in_construction(tmp_path, monkeypatch, unified):
    folder = tmp_path / "encoder"
    BertConfig(hidden_size=8, intermediate_size=8, num_hidden_layers=1, num_attention_heads=1).save_pretrained(folder)
    table: RuleTable = rule_fixture(post_construct=(f"{__name__}.post_construct",))
    monkeypatch.setattr(construct, "_rule_for", lambda cls: table)
    with StructureContext() as context:
        model = construct.hf_component(
            BertModel.from_pretrained,
            str(tmp_path),
            subfolder="encoder",
            revision="r1",
            variant="fp16",
            torch_dtype=torch.float64,
            low_cpu_mem_usage=True,
            local_files_only=True,
            add_pooling_layer=False,
        )
        assert model.pooler is None and not model.training
        assert context.declarations[id(model)].sources == (
            construct.WeightSource(str(tmp_path), files=("*.fp16*.safetensors",), subfolder="encoder", revision="r1"),
        )
        with pytest.raises(ConstructionError, match="bound classmethod"):
            construct.hf_component(lambda value: value, "anything")


@pytest.mark.parametrize("key", ["state_dict", "gguf_file", "filename", "key_mapping", "offload_state_dict"])
def test_file_selectors_and_loading_controls_never_reach_model_constructor(tmp_path, unified, key):
    with StructureContext():
        with pytest.raises(ConstructionError, match="unsupported HF loading"):
            construct.hf_component(BertModel.from_pretrained, str(tmp_path), **{key: "forbidden"})
