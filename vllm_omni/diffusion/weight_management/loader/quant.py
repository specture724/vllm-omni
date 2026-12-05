# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Registered final layouts and Loader-owned online quantization state."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Protocol

import torch
from torch import nn

from vllm_omni.diffusion.weight_management.components import ComponentCatalog, TensorDecl
from vllm_omni.diffusion.weight_management.errors import ConstructionError
from vllm_omni.diffusion.weight_management.loader.manifest import WriteGroup


@dataclass(frozen=True)
class QuantOutputSpec:
    """One final layer-local output layout, independent of checkpoint values."""

    name: str
    shape: tuple[int, ...]
    dtype: torch.dtype
    stride: tuple[int, ...]


@dataclass(frozen=True)
class QuantizationSpec:
    """Original loader inputs and jointly produced final outputs for one method."""

    inputs: tuple[str, ...]
    outputs: tuple[QuantOutputSpec, ...]
    identity: str
    tp_collective: bool = False
    kernel: str | None = None


class QuantMethod(Protocol):
    """The existing method operation retained by unified materialization."""

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        """Transform complete preweights and initialize runtime attributes."""


_REGISTRY: dict[type, Callable[[nn.Module], QuantizationSpec]] = {}


def register_quantization_method(method: type, specs: Callable[[nn.Module], QuantizationSpec]) -> None:
    """Register an exact method type's final layout declaration, rejecting conflicts."""
    if method in _REGISTRY and _REGISTRY[method] is not specs:
        raise ConstructionError(f"quantization method already registered: {method.__qualname__}")
    _REGISTRY[method] = specs


def _per_tensor_fp8(layer: nn.Module) -> QuantizationSpec:
    """Declare pinned CUDA Cutlass per-tensor FP8, including static kernel padding."""
    from vllm.model_executor.kernels.linear.scaled_mm.cutlass import CutlassFP8ScaledMMLinearKernel
    from vllm.platforms import current_platform

    method = layer.quant_method
    if type(method.fp8_linear) is not CutlassFP8ScaledMMLinearKernel or method.requantization_source is not None:
        raise ConstructionError("unified per-tensor FP8 requires Cutlass without requantization")
    n, k = layer.weight.shape
    padded_k, padded_n = (k + 15) // 16 * 16, (n + 15) // 16 * 16
    inputs = tuple(name for name, _ in layer.named_parameters(recurse=False))
    if set(inputs) - {"weight", "bias"}:
        raise ConstructionError("unexpected per-tensor FP8 preweights")
    outputs = [
        QuantOutputSpec("weight", (padded_k, padded_n), current_platform.fp8_dtype(), (1, padded_k)),
        QuantOutputSpec("weight_scale", (1,), torch.float32, (1,)),
    ]
    bias = layer._parameters.get("bias")
    if bias is not None:
        outputs.append(QuantOutputSpec("bias", tuple(bias.shape), bias.dtype, tuple(bias.stride())))
    collective = layer.tp_size > 1 and (
        layer.input_size != layer.input_size_per_partition or layer.output_size != layer.output_size_per_partition
    )
    return QuantizationSpec(
        inputs,
        tuple(outputs),
        "fp8-per-tensor-static-amax-v1",
        collective,
        f"{type(method.fp8_linear).__module__}.{type(method.fp8_linear).__qualname__}",
    )


def quant_output_specs(layer: nn.Module) -> QuantizationSpec | None:
    """Return registered final outputs; reject every unknown quantization method."""
    method = getattr(layer, "quant_method", None)
    if method is None:
        return None
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.layers.quantization.online.fp8 import Fp8PerTensorOnlineLinearMethod
    from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod

    if type(method) in (UnquantizedLinearMethod, UnquantizedEmbeddingMethod):
        return None
    if Fp8PerTensorOnlineLinearMethod not in _REGISTRY:
        register_quantization_method(Fp8PerTensorOnlineLinearMethod, _per_tensor_fp8)
    producer = _REGISTRY.get(type(method))
    if producer is None:
        raise ConstructionError(
            f"unregistered quantization method: {type(method).__module__}.{type(method).__qualname__}"
        )
    spec = producer(layer)
    if not isinstance(spec.identity, str) or not spec.identity:
        raise ConstructionError("quantization method must declare a stable transform identity")
    parameters = dict(layer.named_parameters(recurse=False))
    if not spec.inputs or set(spec.inputs) != set(parameters) or len(set(spec.inputs)) != len(spec.inputs):
        raise ConstructionError("quantization declaration must cover every preweight exactly once")
    names = tuple(output.name for output in spec.outputs)
    if not names or len(set(names)) != len(names):
        raise ConstructionError("quantization outputs must have unique names")
    for output in spec.outputs:
        if (
            not output.name.isidentifier()
            or len(output.shape) != len(output.stride)
            or any(size < 0 for size in output.shape)
            or any(stride < 0 for stride in output.stride)
        ):
            raise ConstructionError("invalid quantization output layout", where=output.name)
    return spec


@dataclass
class QuantLayer:
    """One canonical layer's original preweights, aliases, and declared outputs."""

    path: str
    aliases: tuple[str, ...]
    module: nn.Module
    method: QuantMethod
    spec: QuantizationSpec
    parameters: dict[str, nn.Parameter]
    loaders: dict[str, Callable]
    started: bool = False
    complete: bool = False

    def name(self, local: str) -> str:
        """Qualify a layer-local tensor name."""
        return f"{self.path}.{local}" if self.path else local


class QuantizationPlan:
    """Retain quantization semantics inside Loader, projecting only opaque metadata."""

    def __init__(self, modules: Mapping[str, nn.Module]) -> None:
        """Discover exact registered methods and reclaim their original parameter loaders."""
        from vllm.model_executor.model_loader.reload.layerwise import LAYERWISE_INFO, _get_original_loader

        paths: dict[int, list[str]] = {}
        for path, module in modules.items():
            paths.setdefault(id(module), []).append(path)
        self.layers: list[QuantLayer] = []
        seen: set[int] = set()
        preweights: set[int] = set()
        for path, module in modules.items():
            if id(module) in seen:
                continue
            seen.add(id(module))
            spec = quant_output_specs(module)
            if spec is None:
                continue
            parameters = dict(module.named_parameters(recurse=False))
            if any(id(parameter) in preweights for parameter in parameters.values()):
                raise ConstructionError("quantized layers cannot share preweight objects", where=path)
            preweights.update(id(parameter) for parameter in parameters.values())
            loaders = {name: _get_original_loader(parameter) for name, parameter in parameters.items()}
            for name, parameter in parameters.items():
                parameter.weight_loader = loaders[name]
            LAYERWISE_INFO.pop(module, None)
            self.layers.append(
                QuantLayer(path, tuple(paths[id(module)][1:]), module, module.quant_method, spec, parameters, loaders)
            )

    @property
    def transient_bytes(self) -> int:
        """Return the largest layer's complete preweight allocation."""
        return max(
            (sum(parameter.nbytes for parameter in layer.parameters.values()) for layer in self.layers), default=0
        )

    @property
    def write_groups(self) -> tuple[WriteGroup, ...]:
        """Project atomic output ownership without exposing quantization semantics."""
        return tuple(
            WriteGroup(
                layer.path or "<root>",
                tuple(layer.name(output.name) for output in layer.spec.outputs),
                "tp" if layer.spec.tp_collective else None,
            )
            for layer in self.layers
        )

    def catalog_outputs(self, sources: Mapping[str, str]) -> dict[str, tuple[TensorDecl, ...]]:
        """Replace preweight metadata with final output declarations and aliases."""
        result = {}
        for layer in self.layers:
            source = next(
                (sources[layer.name(name)] for name in layer.spec.inputs if layer.name(name) in sources), None
            )
            outputs = []
            for output in layer.spec.outputs:
                parameter = layer.parameters.get(output.name)
                local_names = (output.name,) + tuple(
                    name
                    for name, value in layer.module._parameters.items()
                    if name != output.name and parameter is not None and value is parameter
                )
                aliases = tuple(
                    f"{path}.{name}" if path else name
                    for path in (layer.path, *layer.aliases)
                    for name in local_names
                    if path != layer.path or name != output.name
                )
                outputs.append(
                    TensorDecl(
                        layer.name(output.name),
                        aliases,
                        layer.path,
                        "quant_output",
                        output.shape,
                        output.dtype,
                        output.stride,
                        True,
                        source,
                    )
                )
            result[layer.path] = tuple(outputs)
        return result

    def content_metadata(self, catalog: ComponentCatalog) -> dict[str, list[dict[str, object]]]:
        """Fingerprint registered transform semantics without producer assignments."""
        import vllm

        result: dict[str, list[dict[str, object]]] = {}
        for layer in self.layers:
            owner = catalog.owner(layer.name(layer.spec.outputs[0].name))
            result.setdefault(owner, []).append(
                {
                    "layer": layer.path,
                    "method": f"{type(layer.method).__module__}.{type(layer.method).__qualname__}",
                    "transform": layer.spec.identity,
                    "kernel": layer.spec.kernel,
                    "registry_version": 1,
                    "vllm": vllm.__version__,
                    "torch": torch.__version__,
                    "inputs": [
                        (name, tuple(parameter.shape), str(parameter.dtype), tuple(parameter.stride()))
                        for name, parameter in layer.parameters.items()
                    ],
                    "outputs": [
                        (output.name, output.shape, str(output.dtype), output.stride) for output in layer.spec.outputs
                    ],
                }
            )
        return result
