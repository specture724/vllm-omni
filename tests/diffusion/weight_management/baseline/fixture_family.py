# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from vllm.model_executor.model_loader.weight_utils import default_weight_loader

from vllm_omni.diffusion.model_loader.construct import WeightSource, declare_weights, is_building_structure
from vllm_omni.diffusion.model_loader.diffusers_loader import DiffusersPipelineLoader
from vllm_omni.diffusion.weight_management.components import ComponentDecl, declare_components


class TinyPipeline(nn.Module):
    baseline_roots = ("external.module",)
    baseline_data = ("external.table",)

    def __init__(self, od_config):
        super().__init__()
        self.part = nn.Linear(3, 2, bias=False)
        self.part.register_buffer("scale", torch.zeros(2))
        self.part.register_buffer("derived", torch.arange(3, dtype=torch.float32), persistent=False)
        self.external = SimpleNamespace(module=self.part, table=torch.arange(4, dtype=torch.float32))
        self.weights_sources: tuple[DiffusersPipelineLoader.ComponentSource, ...] = (
            DiffusersPipelineLoader.ComponentSource(
                od_config.model,
                None,
                None,
                prefix="part.",
                allow_patterns_overrides=["model.safetensors"],
            ),
        )
        if is_building_structure():
            self.weights_sources = ()
            declare_components(self, (ComponentDecl("part", "dit", ("part", "external.module")),))
            declare_weights(self.part, sources=WeightSource(od_config.model, files=("model.safetensors",)))

    def load_weights(self, weights):
        loaded = set()
        for name, tensor in weights:
            default_weight_loader(getattr(self.part, name.removeprefix("part.")), tensor)
            loaded.add(name)
        return loaded


def generate_checkpoint(directory: Path) -> None:
    from safetensors.torch import save_file

    save_file(
        {"weight": torch.arange(6, dtype=torch.float32).reshape(2, 3), "scale": torch.tensor([2.0, 3.0])},
        directory / "model.safetensors",
    )
