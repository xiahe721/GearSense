"""Feature families, their validation, and the selection stored with a model.

A feature family owns three things: which dataset layouts it supports, how its
values are named, and how those values are computed.  Both names and values are
derived from a :class:`~app.ml.dataset_spec.DatasetSpec`, and the selection a
job used is serialised with the run and the model artifact so inference
rebuilds exactly the same feature order.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from app.ml import compound_features, manual_features
from app.ml.dataset_spec import DatasetSpec, DatasetSpecError
from app.ml.features import build_feature_names, seg_features


class FeatureSelectionError(ValueError):
    """Raised when a feature mode, group, or channel cannot be used."""


@dataclass(frozen=True)
class FeatureGroup:
    id: str
    label: str


@dataclass(frozen=True)
class FeatureSlot:
    group: str
    channel: int
    feature: str


@dataclass(frozen=True)
class FeatureLayout:
    names: tuple[str, ...]
    slots: tuple[FeatureSlot, ...]

    def __post_init__(self) -> None:
        if len(self.names) != len(self.slots):
            raise RuntimeError("特征名称与特征槽位数量不一致")

    def select(
        self, groups: Sequence[str], channels: Sequence[int]
    ) -> tuple[tuple[int, ...], tuple[str, ...]]:
        wanted_groups = set(groups)
        wanted_channels = set(channels)
        indices = tuple(
            index
            for index, slot in enumerate(self.slots)
            if slot.group in wanted_groups and slot.channel in wanted_channels
        )
        return indices, tuple(self.names[index] for index in indices)


class FeatureFamily:
    """Base class for a named, spec-driven feature set."""

    id: str
    label: str
    groups: tuple[FeatureGroup, ...]

    def supports(self, spec: DatasetSpec) -> bool:
        raise NotImplementedError

    def unsupported_reason(self, spec: DatasetSpec) -> str:
        raise NotImplementedError

    def layout(self, spec: DatasetSpec, config: Mapping[str, Any] | None = None) -> FeatureLayout:
        raise NotImplementedError

    def extract(self, segment: np.ndarray, spec: DatasetSpec, config: Mapping[str, Any] | None = None) -> np.ndarray:
        raise NotImplementedError


#: A6 experiment feature set: std of every channel, impact indicators of Ch1
#: and Ch6, and the Ch6 spectrum.  The order matches
#: :func:`app.ml.features.build_feature_names`.
_COMPACT_SLOTS: tuple[FeatureSlot, ...] = (
    *(FeatureSlot("channel_std", index, "std") for index in range(8)),
    FeatureSlot("impulse", 0, "kurt"),
    FeatureSlot("impulse", 0, "crest"),
    FeatureSlot("impulse", 5, "kurt"),
    FeatureSlot("impulse", 5, "crest"),
    *(FeatureSlot("spectrum", 5, feature) for feature in ("band", "band", "band", "band", "entropy")),
)

_COMPACT_GROUPS = (
    FeatureGroup("channel_std", "通道标准差"),
    FeatureGroup("impulse", "冲击指标"),
    FeatureGroup("spectrum", "频谱指标"),
)


class CompactFamily(FeatureFamily):
    """A6 experiment-selected features (17 dimensions on the A6 layout)."""

    id = "compact"
    label = "A6 实验选择特征"
    groups = _COMPACT_GROUPS

    def supports(self, spec: DatasetSpec) -> bool:
        # Legacy only; never offered for new plans.
        return spec.channel_count == 8

    def unsupported_reason(self, spec: DatasetSpec) -> str:
        return "旧版 compact 特征仅用于旧模型预测，不再用于新训练。"

    def layout(self, spec: DatasetSpec, config: Mapping[str, Any] | None = None) -> FeatureLayout:
        names = tuple(build_feature_names())
        return FeatureLayout(names=names, slots=_COMPACT_SLOTS)

    def extract(self, segment: np.ndarray, spec: DatasetSpec, config: Mapping[str, Any] | None = None) -> np.ndarray:
        return seg_features(segment, spec.sample_rate_hz)


class ManualFamily(FeatureFamily):
    """Full manual features: 13 time, 9 frequency, and 5 envelope per channel."""

    id = "rich"
    label = "完整手工特征"
    groups = tuple(FeatureGroup(group_id, label) for group_id, label in manual_features.GROUPS)

    def supports(self, spec: DatasetSpec) -> bool:
        return spec.channel_count > 0

    def unsupported_reason(self, spec: DatasetSpec) -> str:
        return "数据集没有可用通道，无法计算手工特征"

    def layout(self, spec: DatasetSpec, config: Mapping[str, Any] | None = None) -> FeatureLayout:
        slots = tuple(
            FeatureSlot(group, channel, feature)
            for group, channel, feature in manual_features.layout(spec, config)
        )
        return FeatureLayout(names=manual_features.names(spec, config), slots=slots)

    def extract(self, segment: np.ndarray, spec: DatasetSpec, config: Mapping[str, Any] | None = None) -> np.ndarray:
        return manual_features.extract(segment, spec, config)


class CompoundFamily(FeatureFamily):
    """MCC5-THU v2 features: 52 time, power-spectrum and envelope descriptors.

    The MCC5 multi-fault experiments select this feature set, a 4096-point
    window and either all channels or a vibration-only channel subset.  It is
    available for every dataset because it only needs numeric channels.
    """

    id = "compound"
    label = "复合故障特征 (MCC5 v2)"
    groups = tuple(FeatureGroup(group_id, label) for group_id, label in compound_features.GROUPS)

    def supports(self, spec: DatasetSpec) -> bool:
        return spec.channel_count > 0

    def unsupported_reason(self, spec: DatasetSpec) -> str:
        return "数据集没有可用通道，无法计算复合故障特征"

    def layout(self, spec: DatasetSpec, config: Mapping[str, Any] | None = None) -> FeatureLayout:
        slots = tuple(
            FeatureSlot(group, channel, feature)
            for group, channel, feature in compound_features.layout(spec)
        )
        return FeatureLayout(names=compound_features.names(spec), slots=slots)

    def extract(self, segment: np.ndarray, spec: DatasetSpec, config: Mapping[str, Any] | None = None) -> np.ndarray:
        return compound_features.extract(segment, spec)


#: Current, user-selectable families.  ``compact`` is kept only so old
#: artifacts can still be predicted; it is never offered for new training.
FEATURE_FAMILIES: tuple[FeatureFamily, ...] = (ManualFamily(), CompoundFamily())
_LEGACY_FAMILIES: dict[str, FeatureFamily] = {"compact": CompactFamily()}
_FAMILIES_BY_ID = {family.id: family for family in FEATURE_FAMILIES} | _LEGACY_FAMILIES

#: pseudo feature mode used by the wavelet CNN pipeline
WAVELET_FEATURE_MODE = "wavelet"
WAVELET_FEATURE_LABEL = "小波 CWT + CNN"


def feature_family(mode: str) -> FeatureFamily | None:
    return _FAMILIES_BY_ID.get(str(mode or "").strip())


def feature_mode_catalog() -> list[dict[str, Any]]:
    """Describe the registered feature modes (without dataset dimensions)."""
    return [
        {
            "id": family.id,
            "name": family.label,
            "groups": [{"id": group.id, "label": group.label} for group in family.groups],
        }
        for family in FEATURE_FAMILIES
    ]


def feature_options(spec: DatasetSpec) -> list[dict[str, Any]]:
    """Describe every feature mode for one dataset, including availability."""
    options: list[dict[str, Any]] = []
    for family in FEATURE_FAMILIES:
        available = family.supports(spec)
        dimension: int | None = None
        if available:
            dimension = len(family.layout(spec).names)
        options.append(
            {
                "id": family.id,
                "label": family.label,
                "groups": [{"id": group.id, "label": group.label} for group in family.groups],
                "dimension": dimension,
                "available": available,
                "reason": None if available else family.unsupported_reason(spec),
            }
        )
    return options


def _normalise_groups(family: FeatureFamily, groups: Iterable[str] | None) -> tuple[str, ...]:
    known = {group.id for group in family.groups}
    requested = tuple(dict.fromkeys(str(group).strip() for group in groups or () if str(group).strip()))
    if not requested:
        return tuple(group.id for group in family.groups)
    unknown = [group for group in requested if group not in known]
    if unknown:
        raise FeatureSelectionError(
            f"特征模式“{family.label}”没有特征组：{'、'.join(unknown)}；"
            f"可用特征组：{'、'.join(group.id for group in family.groups)}"
        )
    return requested


def _normalise_channels(spec: DatasetSpec, channels: Iterable[int] | None) -> tuple[int, ...]:
    requested = tuple(dict.fromkeys(int(channel) for channel in channels or ()))
    if not requested:
        return tuple(channel.index for channel in spec.channels)
    invalid = [channel for channel in requested if channel not in {c.index for c in spec.channels}]
    if invalid:
        raise FeatureSelectionError(
            f"通道超出数据集范围：{'、'.join(str(channel) for channel in invalid)}；"
            f"可用通道为 0–{spec.channel_count - 1}"
        )
    return requested


def resolve_channels(spec: DatasetSpec, channels: Iterable[int] | None) -> tuple[int, ...]:
    """Validate a channel selection without requiring a feature family."""
    return _normalise_channels(spec, channels)


@dataclass(frozen=True)
class FeatureSelection:
    """A resolved feature family applied to one dataset and channel subset."""

    family: FeatureFamily
    spec: DatasetSpec
    groups: tuple[str, ...]
    channels: tuple[int, ...]
    indices: tuple[int, ...]
    names: tuple[str, ...]
    config: Mapping[str, Any] | None = None

    @property
    def dimension(self) -> int:
        return len(self.names)

    def extract(self, segment: np.ndarray) -> np.ndarray:
        values = np.asarray(self.family.extract(segment, self.spec, self.config))
        if values.shape[0] != len(self.family.layout(self.spec, self.config).names):
            raise ValueError("特征提取结果与特征名称数量不一致")
        return values[list(self.indices)]

    def to_metadata(self) -> dict[str, Any]:
        return {
            "family": self.family.id,
            "groups": list(self.groups),
            "channels": list(self.channels),
            "feature_count": self.dimension,
            "feature_names": list(self.names),
            **self.spec.to_metadata(),
        }


def resolve_selection(
    mode: str,
    spec: DatasetSpec,
    groups: Iterable[str] | None = None,
    channels: Iterable[int] | None = None,
    config: Mapping[str, Any] | None = None,
) -> FeatureSelection:
    """Validate a feature request against a dataset and freeze the result."""
    family = feature_family(mode)
    if family is None:
        raise FeatureSelectionError(
            f"未知的特征模式“{mode}”；可用模式：{'、'.join(_FAMILIES_BY_ID)}"
        )
    if not family.supports(spec):
        raise FeatureSelectionError(family.unsupported_reason(spec))
    selected_groups = _normalise_groups(family, groups)
    selected_channels = _normalise_channels(spec, channels)
    layout = family.layout(spec, config)
    indices, names = layout.select(selected_groups, selected_channels)
    if not indices:
        raise FeatureSelectionError("当前特征组与通道组合没有产生任何特征，请调整选择")
    for group in selected_groups:
        if not any(layout.slots[index].group == group for index in indices):
            label = next(item.label for item in family.groups if item.id == group)
            raise FeatureSelectionError(f"特征组“{label}”在所选通道上没有可用特征，请更换通道")
    return FeatureSelection(
        family=family,
        spec=spec,
        groups=selected_groups,
        channels=selected_channels,
        indices=indices,
        names=names,
        config=config,
    )


def selection_from_metadata(metadata: Mapping[str, Any]) -> FeatureSelection:
    """Rebuild the exact feature selection stored with a trained model."""
    try:
        spec = DatasetSpec.from_metadata(metadata)
        selection = resolve_selection(
            str(metadata.get("family") or ""),
            spec,
            metadata.get("groups"),
            metadata.get("channels"),
        )
    except DatasetSpecError as exc:
        raise ValueError(f"模型特征定义无效：{exc}") from exc
    stored_count = metadata.get("feature_count")
    if stored_count is not None and int(stored_count) != selection.dimension:
        raise ValueError(
            f"模型特征维度不匹配：记录为 {stored_count}，当前特征定义为 {selection.dimension}"
        )
    stored_names = metadata.get("feature_names")
    if stored_names and tuple(stored_names) != selection.names:
        raise ValueError("模型特征名称与当前特征定义不一致")
    return selection
