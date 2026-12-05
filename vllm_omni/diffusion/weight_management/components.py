# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Literal
from weakref import WeakKeyDictionary

import torch
from torch import nn

from vllm_omni.diffusion.weight_management.errors import ConstructionError, LifecycleError, PlanningError

Role = Literal["dit", "text_encoder", "image_encoder", "audio_encoder", "vae", "other"]


@dataclass(frozen=True)
class ShardGroupSpec:
    name: str
    size: int
    rank: int


@dataclass(frozen=True)
class AdapterLocation:
    location: str
    filename: str | None
    revision: str | None
    format: str


@dataclass(frozen=True)
class FixedAdapter:
    name: str
    source: AdapterLocation
    targets: tuple[str, ...]
    apply: Literal["fuse", "overlay"]


@dataclass(frozen=True)
class ComponentDecl:
    name: str
    role: Role
    path: str | tuple[str, ...]
    repeated_blocks: tuple[str, ...] | None = None
    unit_groups: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    shard_group: ShardGroupSpec | None = None
    fixed_adapters: tuple[FixedAdapter, ...] = ()


@dataclass(frozen=True)
class TensorDecl:
    name: str
    aliases: tuple[str, ...]
    module: str
    kind: Literal["parameter", "buffer", "data", "quant_output", "fixed_overlay"]
    shape: tuple[int, ...]
    dtype: torch.dtype
    stride: tuple[int, ...]
    required: bool
    source: str | None


@dataclass
class CatalogEntry:
    decl: ComponentDecl
    roots: tuple[str, ...]
    carved: tuple[str, ...]
    tensors: tuple[TensorDecl, ...]
    rule_tables: tuple[str, ...]
    hsdp_managed: bool
    shapes_final: bool
    finalize_replaced: tuple[str, ...]
    fully_resident: bool | None


@dataclass(frozen=True)
class TransientNeed:
    adapter_delta_bytes: int
    quant_layer_bytes: int


@dataclass(frozen=True)
class OverlaySlotDecl:
    name: str
    layer: str
    shape: tuple[int, ...]
    dtype: torch.dtype


@dataclass(frozen=True)
class DynamicLoraSpec:
    slot_rank: int
    from_flag: bool
    startup_adapter: str | None


class ComponentCatalog:
    """Tensor metadata and the three single-assignment planning/commit writes."""

    entries: Mapping[str, CatalogEntry]
    declaration_order: tuple[str, ...]
    overlay_slots: tuple[OverlaySlotDecl, ...]
    wrapped_layers: tuple[str, ...]
    dynamic_lora: DynamicLoraSpec | None
    write_transient: TransientNeed
    ownership_violations: tuple[str, ...]
    dtype_violations: tuple[str, ...]

    def __init__(
        self,
        entries: Mapping[str, CatalogEntry],
        declaration_order: tuple[str, ...],
        *,
        overlay_slots: tuple[OverlaySlotDecl, ...] = (),
        wrapped_layers: tuple[str, ...] = (),
        dynamic_lora: DynamicLoraSpec | None = None,
        write_transient: TransientNeed = TransientNeed(0, 0),
        ownership_violations: tuple[str, ...] = (),
        dtype_violations: tuple[str, ...] = (),
        module_owners: Mapping[str, str] | None = None,
    ) -> None:
        self.entries = MappingProxyType(dict(sorted(entries.items())))
        self.declaration_order = declaration_order
        self.overlay_slots = overlay_slots
        self.wrapped_layers = wrapped_layers
        self.dynamic_lora = dynamic_lora
        self.write_transient = write_transient
        self.ownership_violations = ownership_violations
        self.dtype_violations = dtype_violations
        self._module_owners = dict(module_owners or {})
        self._owners = {
            name: component
            for component, entry in self.entries.items()
            for tensor in entry.tensors
            for name in (tensor.name, *tensor.aliases)
        }
        self._discovered_blocks: dict[str, tuple[str, ...]] = {}
        self._bound_overlay_slots: dict[str, torch.Tensor] = {}
        self._slot_decls = {slot.name: slot for slot in overlay_slots}
        if len(self._slot_decls) != len(overlay_slots):
            raise ConstructionError("overlay slot names must be unique")

    @property
    def discovered_blocks(self) -> Mapping[str, tuple[str, ...]]:
        return MappingProxyType(self._discovered_blocks)

    @property
    def bound_overlay_slots(self) -> Mapping[str, torch.Tensor]:
        return MappingProxyType(self._bound_overlay_slots)

    def require_complete(self) -> None:
        violations = self.ownership_violations + self.dtype_violations
        if violations:
            raise PlanningError("incomplete component catalog:\n" + "\n".join(violations))

    def owner(self, tensor_name: str) -> str:
        try:
            return self._owners[tensor_name]
        except KeyError as exc:
            raise PlanningError("tensor has no unique component owner", where=tensor_name) from exc

    def module_owner(self, module_path: str) -> str:
        try:
            return self._module_owners[module_path]
        except KeyError as exc:
            raise PlanningError("module has no unique component owner", where=module_path) from exc

    def set_discovered_blocks(self, component: str, paths: tuple[str, ...]) -> None:
        self._entry(component)
        if component in self._discovered_blocks:
            raise LifecycleError("discovered blocks already recorded", component=component)
        self._discovered_blocks[component] = paths

    def bind_overlay_slot(self, name: str, tensor: torch.Tensor) -> None:
        if name not in self._slot_decls:
            raise LifecycleError("unknown overlay slot", where=name)
        if name in self._bound_overlay_slots:
            raise LifecycleError("overlay slot already bound", where=name)
        slot = self._slot_decls[name]
        if tuple(tensor.shape) != slot.shape or tensor.dtype != slot.dtype:
            raise LifecycleError("overlay slot shape/dtype mismatch", where=name)
        self._bound_overlay_slots[name] = tensor

    def set_fully_resident(self, component: str, value: bool) -> None:
        entry = self._entry(component)
        if entry.fully_resident is not None:
            raise LifecycleError("component residency already committed", component=component)
        if not isinstance(value, bool):
            raise LifecycleError("component residency must be bool", component=component)
        entry.fully_resident = value

    def _entry(self, component: str) -> CatalogEntry:
        try:
            return self.entries[component]
        except KeyError as exc:
            raise LifecycleError("unknown component", component=component) from exc


_DECLARATIONS: WeakKeyDictionary[nn.Module, tuple[ComponentDecl, ...]] = WeakKeyDictionary()
_CATALOGS: WeakKeyDictionary[nn.Module, ComponentCatalog] = WeakKeyDictionary()


def declare_components(pipeline: nn.Module, decls: Sequence[ComponentDecl]) -> None:
    """Record one instance's declarations once."""
    if pipeline in _DECLARATIONS:
        raise ConstructionError("declare_components may be called only once")
    _DECLARATIONS[pipeline] = tuple(decls)


def catalog(pipeline: nn.Module) -> ComponentCatalog:
    try:
        return _CATALOGS[pipeline]
    except KeyError as exc:
        raise LifecycleError("pipeline has no unified catalog") from exc


def pipeline_of(catalog: ComponentCatalog) -> nn.Module:
    for pipeline, candidate in _CATALOGS.items():
        if candidate is catalog:
            return pipeline
    raise LifecycleError("catalog has no live pipeline")
