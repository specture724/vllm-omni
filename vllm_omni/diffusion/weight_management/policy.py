# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Pure module CPU-offload policy values and component selection.

Configuration activation belongs to startup. Advanced presets and custom
policy documents remain unavailable while the basic H3 path is implemented.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Literal

from vllm_omni.diffusion.weight_management.errors import ConfigError, PlanningError

SELECTABLE_ROLES: tuple[str, ...] = ("dit", "text_encoder", "image_encoder", "audio_encoder", "vae")
ALL_ROLES: tuple[str, ...] = SELECTABLE_ROLES + ("other",)


class Mode(str, Enum):
    """Published offload granularities; only module mode is currently supported."""

    MODULE = "module"
    LAYER = "layer"


class WeightTransfer(str, Enum):
    """Published transports; basic module offload uses rank-local transfer."""

    RANK_LOCAL = "rank-local"
    ALLGATHER = "allgather"


class Preset(str, Enum):
    """Published choices, with advanced choices rejected until implemented."""

    NONE = "none"
    MODULE = "module"
    LAYERWISE = "layerwise"
    DISTRIBUTED_LAYERWISE = "distributed-layerwise"


@dataclass(frozen=True)
class ComponentSetting:
    """Complete settings for one component, without model or runtime state."""

    mode: Mode
    weight_transfer: WeightTransfer = WeightTransfer.RANK_LOCAL
    resident_layers: int = 0
    units: tuple[str, ...] = ()


@dataclass(frozen=True)
class Selector:
    """Role or exact-name selector; a null setting excludes its match."""

    key: str
    by: Literal["role", "name"]
    setting: ComponentSetting | None
    if_absent: Literal["error", "ignore"]
    if_no_blocks: Literal["error", "skip"]


@dataclass(frozen=True)
class HostPolicy:
    """Host registration controls; zero bytes means no configured limit."""

    pin_cpu_memory: bool
    registration_limit_bytes: int


@dataclass(frozen=True)
class PolicyOrigin:
    """Source metadata; canonical JSON is deferred with custom policy support."""

    kind: Literal["preset", "custom", "legacy"]
    preset: Preset | None
    legacy_fields: tuple[str, ...]
    canonical: str


@dataclass(frozen=True)
class OffloadPolicy:
    """Frozen policy transported independently of mutable configuration."""

    selectors: tuple[Selector, ...]
    host: HostPolicy
    origin: PolicyOrigin = field(compare=False)
    pending_resident_layers: int = 0


@dataclass(frozen=True)
class ComponentRef:
    """Catalog facts sufficient for pure component selection."""

    name: str
    role: str
    hsdp_managed: bool


@dataclass(frozen=True)
class SelectedComponent:
    """Selected component with its complete winning setting."""

    name: str
    role: str
    key: str
    setting: ComponentSetting
    if_no_blocks: Literal["error", "skip"]


@dataclass(frozen=True, eq=False)
class _ResidentLayers(Mapping[str, int]):
    """Tuple-owned role counts preserving immutable worker transport."""

    _items: tuple[tuple[str, int], ...]

    def __getitem__(self, key: str) -> int:
        """Return one role's count, or raise KeyError."""
        for candidate, value in self._items:
            if candidate == key:
                return value
        raise KeyError(key)

    def __iter__(self) -> Iterator[str]:
        """Iterate stored roles in order."""
        return (key for key, _ in self._items)

    def __len__(self) -> int:
        """Return the number of stored roles."""
        return len(self._items)


@dataclass(frozen=True)
class Selection:
    """Declaration-ordered matches and locally unmatched strict selectors."""

    selected: tuple[SelectedComponent, ...]
    resident_layers: Mapping[str, int]
    unmatched: tuple[str, ...]

    def __post_init__(self) -> None:
        """Own resident counts without retaining a caller's mutable mapping."""
        object.__setattr__(self, "resident_layers", _ResidentLayers(tuple(self.resident_layers.items())))


def parse_policy_choice(preset: object, document: object, *, host: HostPolicy) -> OffloadPolicy | None:
    """Parse module/none choices and reject unavailable policy features."""
    if preset is not None and document is not None:
        raise ConfigError(
            "--diffusion-offload and --diffusion-offload-policy are mutually exclusive within one config source",
            fix="keep only one of them",
        )
    if document is not None:
        raise ConfigError(
            "--diffusion-offload-policy is not available; use --diffusion-offload module for unified CPU offload"
        )
    if preset is None or preset == Preset.NONE:
        return None
    if preset not in tuple(Preset):
        raise ConfigError(
            f"unknown --diffusion-offload preset {preset!r}; "
            "choose from: none, module, layerwise, distributed-layerwise"
        )
    if preset != Preset.MODULE:
        raise ConfigError(
            f"--diffusion-offload preset {preset!r} is not available; "
            "only module and none are supported by unified CPU offload"
        )
    selectors = tuple(
        Selector(role, "role", ComponentSetting(Mode.MODULE), "ignore", "error")
        for role in ("dit", "image_encoder", "text_encoder")
    )
    return OffloadPolicy(selectors, host, PolicyOrigin("preset", Preset.MODULE, (), ""))


def resolve_selection(policy: OffloadPolicy, refs: Sequence[ComponentRef], *, pipeline: str) -> Selection:
    """Resolve name overrides and null exclusions in component declaration order."""
    roles = {s.key: s for s in policy.selectors if s.by == "role"}
    names = {s.key: s for s in policy.selectors if s.by == "name"}
    selected: list[SelectedComponent] = []
    for ref in refs:
        selector = names.get(ref.name)
        if selector is not None and ref.role == "other":
            raise PlanningError(
                f"component {ref.name!r} has role 'other' and cannot be selected by key {selector.key!r}"
            )
        if selector is None:
            selector = roles.get(ref.role)
        if selector is None or selector.setting is None:
            continue
        setting = selector.setting
        if (
            setting.mode is not Mode.MODULE
            or setting.weight_transfer is not WeightTransfer.RANK_LOCAL
            or setting.resident_layers
            or setting.units
            or policy.pending_resident_layers
        ):
            raise PlanningError(
                f"component {ref.name!r} requests unavailable offload settings; "
                "only module mode with rank-local transfer is supported"
            )
        if ref.hsdp_managed:
            raise PlanningError(
                f"component {ref.name!r} is managed by HSDP and cannot be offloaded "
                "under --weight-backend unified",
                fix=f"remove {selector.key!r} from the offload policy, or disable HSDP",
            )
        selected.append(SelectedComponent(ref.name, ref.role, selector.key, setting, selector.if_no_blocks))
    ref_names = {ref.name for ref in refs}
    ref_roles = {ref.role for ref in refs}
    unmatched = tuple(
        sorted(
            s.key
            for s in policy.selectors
            if s.if_absent == "error" and s.key not in (ref_roles if s.by == "role" else ref_names)
        )
    )
    return Selection(tuple(selected), {}, unmatched)
