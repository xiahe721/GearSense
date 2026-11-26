"""Resolved feature representation for a v2 plan."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from app.ml.dataset_spec import DatasetSpec
from app.ml.feature_registry import FeatureSelection, resolve_selection
from app.ml import manual_features


@dataclass(frozen=True)
class FeaturePlan:
    family: str
    channels: tuple[int, ...]
    names: tuple[str, ...]
    groups: tuple[str, ...]
    spec: DatasetSpec
    config: dict[str, Any] | None = None
    selection: FeatureSelection | None = None
    custom_source: str | None = None
    custom_output_names: tuple[str, ...] = ()

    @property
    def dimension(self) -> int:
        return len(self.names)

    def extract(self, segment: np.ndarray) -> np.ndarray:
        if self.custom_source:
            from app.custom_code.sandbox import run_feature

            values = run_feature(self.custom_source, np.asarray(segment, dtype=np.float32), self.custom_output_names)
            return np.asarray([values[name] for name in self.custom_output_names], dtype=np.float64)
        if self.selection is not None:
            return self.selection.extract(segment)
        if self.family == "manual":
            return manual_features.extract(segment, self.spec, self.config)
        raise ValueError("特征计划缺少可执行定义")


def build_feature_plan(
    spec: DatasetSpec,
    *,
    family: str,
    channels: list[int] | tuple[int, ...] | None,
    groups: list[dict[str, Any]] | None,
    custom_source: str | None = None,
    custom_output_names: list[str] | None = None,
) -> FeaturePlan:
    if family == "manual":
        config = {"groups": groups or []}
        layout = manual_features.layout(spec, config)
        names = manual_features.names(spec, config)
        enabled_groups = tuple(
            str(item.get("id")) for item in (groups or []) if item.get("enabled", True)
        )
        selected_channels = tuple(
            dict.fromkeys(
                channel
                for item in (groups or [])
                if item.get("enabled", True)
                for channel in (item.get("channels") or [c.index for c in spec.channels])
            )
        )
        if channels:
            selected_channels = tuple(value for value in selected_channels if value in set(channels))
        invalid = [channel for channel in selected_channels if channel not in {c.index for c in spec.channels}]
        if invalid:
            raise ValueError(f"通道超出数据集范围：{invalid}")
        if not layout:
            raise ValueError("当前特征组与通道组合没有产生任何特征")
        return FeaturePlan(
            family="manual",
            channels=selected_channels,
            names=names,
            groups=enabled_groups,
            spec=spec,
            config=config,
        )
    if family == "compound":
        selection = resolve_selection("compound", spec, [str(item.get("id")) for item in (groups or []) if item.get("enabled", True)] or None, channels)
        return FeaturePlan(
            family="compound",
            channels=selection.channels,
            names=selection.names,
            groups=selection.groups,
            spec=spec,
            selection=selection,
        )
    if family == "custom":
        if not custom_source or not custom_output_names:
            raise ValueError("自定义特征必须提供代码和 output_names")
        from app.custom_code.ast_guard import validate_feature_source

        validate_feature_source(custom_source, custom_output_names)
        chosen = tuple(channels or (channel.index for channel in spec.channels))
        labels = spec.feature_labels()
        names = []
        for name in custom_output_names:
            if len(chosen) == 1:
                names.append(f"{name}_{labels[chosen[0]]}")
            else:
                names.append(name)
        return FeaturePlan(
            family="custom",
            channels=chosen,
            names=tuple(names),
            groups=("custom",),
            spec=spec,
            custom_source=custom_source,
            custom_output_names=tuple(custom_output_names),
        )
    raise ValueError(f"未知的特征族: {family}")


__all__ = ["FeaturePlan", "build_feature_plan"]


def feature_plan_from_metadata(metadata: dict[str, Any]) -> FeaturePlan:
    """Rebuild the exact feature plan stored with an artifact."""
    from app.ml.dataset_spec import DatasetSpec

    spec = DatasetSpec.from_metadata(metadata)
    family = str(metadata.get("family") or "")
    channels = [int(value) for value in metadata.get("channels") or []]
    if family in {"manual", "rich"}:
        groups = metadata.get("group_configs")
        if not groups:
            groups = [
                {"id": group_id, "enabled": True, "channels": channels or [c.index for c in spec.channels], "features": [], "params": {}}
                for group_id, _ in (("time", "时域"), ("frequency", "频域"), ("envelope", "包络域"))
            ]
        return build_feature_plan(spec, family="manual", channels=channels, groups=groups)
    if family == "compound":
        selection = resolve_selection("compound", spec, metadata.get("groups"), channels)
        return FeaturePlan(
            family="compound", channels=selection.channels, names=selection.names,
            groups=selection.groups, spec=spec, selection=selection,
        )
    if family == "custom":
        custom = metadata.get("custom") or {}
        source = custom.get("source")
        names = custom.get("output_names") or []
        if not source or not names:
            raise ValueError("自定义特征 artifact 缺少代码")
        return build_feature_plan(spec, family="custom", channels=channels, groups=None, custom_source=source, custom_output_names=names)
    raise ValueError(f"模型特征族无效: {family}")

__all__ = ["FeaturePlan", "build_feature_plan", "feature_plan_from_metadata"]
