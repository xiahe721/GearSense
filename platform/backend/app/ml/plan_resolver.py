"""Resolve, validate, and preview a version-2 training plan.

This is the one place that turns a user plan plus a dataset snapshot into the
concrete quantities training and prediction use: dataset spec, feature plan,
preprocessing steps, split, model parameters, and counts.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from app.contracts import DatasetSnapshot, PlanV2
from app.errors import DomainError
from app.ml.dataset_spec import ChannelSpec, DatasetSpec, DatasetSpecError
from app.ml.feature_plan import FeaturePlan, build_feature_plan
from app.ml.model_catalog import ModelError, resolve_model
from app.ml.preprocessing_chain import PreprocessError, compile_chain
from app.ml.splits import DEFAULT_RATIOS, SplitAssignment, build_split
from app.storage.uri import path_from_uri
from app.config import settings

MAX_DIMENSION = 20_000
MAX_WINDOWS = 200_000
MAX_CHANNELS = 64


@dataclass
class ResolvedPlan:
    plan: PlanV2
    snapshot: DatasetSnapshot
    spec: DatasetSpec
    rows: list[dict[str, Any]]
    split: SplitAssignment
    preprocessing: list[dict[str, Any]]
    model_params: dict[str, Any]
    feature_plan: FeaturePlan | None = None
    scalogram: dict[str, Any] | None = None
    warnings: list[dict[str, Any]] = field(default_factory=list)
    blockers: list[dict[str, Any]] = field(default_factory=list)

    @property
    def route(self) -> str:
        return "scalogram" if self.scalogram is not None else "features"

    @property
    def dimension(self) -> int:
        if self.feature_plan is not None:
            return self.feature_plan.dimension
        if self.scalogram is not None:
            return int(self.scalogram.get("n_scales", 0)) * int(self.scalogram.get("t_bins", 0))
        return 0

    def counts(self) -> dict[str, Any]:
        by_split = {name: 0 for name in ("train", "gap", "validation", "test")}
        per_class: dict[str, dict[str, int]] = {}
        for row in self.split.rows:
            split = str(row.get("split"))
            if split in by_split:
                by_split[split] += 1
            label = str(row.get("cls") or "unknown")
            entry = per_class.setdefault(label, {name: 0 for name in by_split})
            if split in entry:
                entry[split] += 1
        return {
            "files": len({row.get("group_id") or row.get("file") for row in self.split.rows}),
            "groups": len({row.get("group_id") or row.get("file") for row in self.split.rows}),
            **by_split,
            "per_class": [
                {"id": label, "name": label, **values}
                for label, values in sorted(per_class.items())
            ],
        }

    def estimate(self) -> dict[str, Any]:
        counts = self.counts()
        rows = sum(counts[key] for key in ("train", "validation", "test"))
        base = rows * max(self.dimension, 1) / 250_000
        fits = 1
        if self.plan.model.search.mode != "none":
            fits = max(1, self.plan.model.search.budget)
        return {
            "fit_seconds": round(max(base, 1.0) * fits, 1),
            "search_fits": fits,
            "dimension": self.dimension,
            "windows": rows,
        }

    def preview(self) -> dict[str, Any]:
        counts = self.counts()
        return {
            "route": self.route,
            "feature_mode": self.feature_plan.family if self.feature_plan else None,
            "dimension": self.dimension,
            "window": self.spec.window,
            "sample_rate_hz": self.spec.sample_rate_hz,
            "channels": list(self.feature_plan.channels) if self.feature_plan else list((self.scalogram or {}).get("channels") or []),
            "preprocessing_steps": [step["op"] for step in self.preprocessing],
            "split": {"mode": self.split.mode, "description": self.split.description},
            "counts": counts,
            "warnings": self.warnings,
            "blockers": self.blockers,
            "estimate": self.estimate(),
            "feature_names_sample": list(self.feature_plan.names[:40]) if self.feature_plan else [],
        }


def snapshot_from_version(dataset) -> DatasetSnapshot:
    manifest = dict(getattr(dataset, "manifest", None) or {})
    overview = dict(manifest.get("overview") or manifest)
    channels = overview.get("channel_details") or overview.get("channels") or []
    if isinstance(channels, str):
        channels = []
    labels = {str(item.get("id")): str(item.get("name") or item.get("id")) for item in overview.get("classes") or [] if isinstance(item, dict)}
    return DatasetSnapshot(
        version_id=str(dataset.id),
        dataset_id=str(dataset.dataset_id),
        name=str(dataset.name),
        source_uri=str(dataset.source_uri),
        format=manifest.get("format"),
        sample_rate_hz=float(overview.get("sample_rate_hz") or overview.get("sampling_rate") or 0),
        window=int(overview.get("window") or 0),
        channel_details=[dict(item) if isinstance(item, dict) else {"name": str(item)} for item in channels],
        class_labels=labels,
        label_sets=list(overview.get("label_sets") or []),
    )


def spec_from_snapshot(snapshot: DatasetSnapshot) -> DatasetSpec:
    if not snapshot.sample_rate_hz or snapshot.sample_rate_hz <= 0:
        raise DatasetSpecError("数据集没有声明采样率；请重新导入并填写 sample_rate_hz")
    channels = tuple(ChannelSpec.from_mapping(index, value) for index, value in enumerate(snapshot.channel_details))
    if not channels:
        raise DatasetSpecError("数据集缺少通道定义；请重新导入并保留通道元数据")
    return DatasetSpec(
        sample_rate_hz=float(snapshot.sample_rate_hz),
        channels=channels,
        window=int(snapshot.window or 0),
        band_limit_hz=float(snapshot.sample_rate_hz) / 2.0,
    )


def load_rows(snapshot: DatasetSnapshot) -> list[dict[str, Any]]:
    root = path_from_uri(snapshot.source_uri)
    segments = root / "segments.csv"
    if not segments.is_file():
        raise DomainError(404, "该数据集没有 segments.csv", code="SEGMENTS_MISSING")
    with segments.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _filter_rows(rows: list[dict[str, Any]], plan: PlanV2) -> list[dict[str, Any]]:
    scope = plan.dataset_scope
    classes = set(scope.class_filter or [])
    groups = set(scope.group_filter or [])
    metadata = {str(key): str(value) for key, value in (scope.metadata_filter or {}).items() if value}
    return [
        row for row in rows
        if (not classes or str(row.get("cls")) in classes)
        and (not groups or str(row.get("group_id") or row.get("file") or "") in groups)
        and all(
            str(row.get(key) or row.get(f"meta_{key}") or "") == value
            for key, value in metadata.items()
        )
    ]


def _has_fault_labels(snapshot: DatasetSnapshot, rows: list[dict[str, Any]]) -> bool:
    if snapshot.label_sets:
        return any(str(item.get("id")) not in {"正常", "normal", "health"} for item in snapshot.label_sets if isinstance(item, dict))
    labels = {str(row.get("cls") or "unknown") for row in rows}
    return any(label.casefold() not in {"正常", "normal", "healthy", "health"} for label in labels)


def _blocker(code: str, message: str, *, step: str = "plan", hint: str | None = None) -> dict[str, Any]:
    return {"code": code, "severity": "error", "step": step, "message": message, "hint": hint}


def _validate_search_space(plan: PlanV2, model_params: dict[str, Any], representation: str = "features") -> None:
    """Reject search spaces sklearn would refuse at fit time.

    Keys must be tunable parameters of the selected model, values must be
    non-empty lists of the right type, and the declared budget must not exceed
    what the space can produce.
    """
    search = plan.model.search
    if search.mode == "none":
        return
    if representation == "scalogram":
        raise DomainError(
            422,
            "CNN 路线不支持超参数搜索；请把搜索模式设为 none",
            code="SEARCH_NOT_SUPPORTED",
            hint="CNN 的训练参数在 scalogram 表征里直接设置，不使用 model.search",
            field="model.search",
        )
    if not search.space:
        raise DomainError(
            422,
            "启用超参数搜索时必须提供搜索空间",
            code="SEARCH_SPACE_REQUIRED",
            hint='搜索空间是 {"参数名": [候选值…]}，例如 {"n_estimators": [200, 400]}',
            field="model.search.space",
        )
    unknown = [key for key in search.space if key not in model_params]
    if unknown:
        raise DomainError(
            422,
            f"搜索空间包含未知参数: {'、'.join(unknown)}",
            code="SEARCH_SPACE_INVALID",
            hint=f"该模型可调参数：{'、'.join(sorted(model_params))}",
            field="model.search.space",
        )
    for key, values in search.space.items():
        if not isinstance(values, list) or not values:
            raise DomainError(
                422,
                f"搜索空间 {key} 必须是至少一个候选值的列表",
                code="SEARCH_SPACE_INVALID",
                hint=f'例如 "{key}": [{model_params[key]!r}]',
                field=f"model.search.space.{key}",
            )
        base = model_params[key]
        for value in values:
            if not _same_kind(base, value):
                raise DomainError(
                    422,
                    f"搜索空间 {key} 的候选值类型与默认值不一致",
                    code="SEARCH_SPACE_INVALID",
                    hint=f"默认值是 {base!r}（{type(base).__name__}），候选值必须同类型",
                    field=f"model.search.space.{key}",
                )
    size = 1
    for values in search.space.values():
        size *= max(1, len(values))
    if search.mode == "grid" and search.budget > size:
        raise DomainError(
            422,
            f"网格搜索预算 {search.budget} 超过组合数 {size}",
            code="SEARCH_SPACE_INVALID",
            hint=f"把 budget 设为 {size} 或更小；候选组合总数为 {size}",
            field="model.search.budget",
        )


def _same_kind(base: Any, value: Any) -> bool:
    if base is None:
        return value is None
    if isinstance(base, bool):
        return isinstance(value, bool)
    if isinstance(base, int):
        return isinstance(value, int) and not isinstance(value, bool)
    if isinstance(base, float):
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    return isinstance(value, type(base))


def _warning(code: str, message: str, *, step: str = "plan", hint: str | None = None) -> dict[str, Any]:
    return {"code": code, "severity": "warning", "step": step, "message": message, "hint": hint}


def resolve_plan(
    plan: PlanV2,
    snapshot: DatasetSnapshot,
    *,
    purpose: Literal["preview", "submit", "train"] = "preview",
    rows: list[dict[str, Any]] | None = None,
) -> ResolvedPlan:
    warnings: list[dict[str, Any]] = []
    blockers: list[dict[str, Any]] = []
    try:
        spec = spec_from_snapshot(snapshot)
    except DatasetSpecError as exc:
        raise DomainError(422, str(exc), code="DATASET_SPEC_INCOMPLETE") from exc
    if spec.channel_count > MAX_CHANNELS:
        raise DomainError(422, f"通道数 {spec.channel_count} 超过上限 {MAX_CHANNELS}", code="DATASET_TOO_WIDE")
    values = rows if rows is not None else load_rows(snapshot)
    values = _filter_rows(values, plan)
    if not values:
        raise DomainError(422, "所选数据范围没有可训练片段", code="NO_TRAINABLE_ROWS")

    representation = plan.representation
    feature_plan: FeaturePlan | None = None
    scalogram: dict[str, Any] | None = None
    if representation.kind == "features":
        features = representation.features
        assert features is not None
        family = features.family
        if family == "custom" and not settings.custom_code_enabled:
            raise DomainError(422, "当前部署关闭了自定义代码；请选择内置特征族", code="CUSTOM_CODE_DISABLED", field="representation.features.family")
        groups = [group.model_dump() for group in features.groups]
        if not groups:
            from app.ml.compound_features import GROUPS as COMPOUND_GROUPS
            from app.ml.manual_features import GROUPS as MANUAL_GROUPS

            labels = COMPOUND_GROUPS if family == "compound" else MANUAL_GROUPS
            groups = [
                {"id": group_id, "enabled": True, "channels": [channel.index for channel in spec.channels], "features": [], "params": {}}
                for group_id, _ in labels
            ]
        custom_source = features.custom.source if features.custom else None
        custom_names = features.custom.output_names if features.custom else None
        try:
            feature_plan = build_feature_plan(
                spec,
                family=family,
                channels=features.channels,
                groups=groups,
                custom_source=custom_source,
                custom_output_names=custom_names,
            )
        except (ValueError, DomainError) as exc:
            raise DomainError(422, str(exc), code="FEATURE_SELECTION_INVALID", field="representation.features") from exc
        if feature_plan.dimension > MAX_DIMENSION:
            blockers.append(_blocker("DIMENSION_TOO_LARGE", f"特征维度 {feature_plan.dimension} 超过上限 {MAX_DIMENSION}", step="features"))
    else:
        scalogram = representation.scalogram.model_dump() if representation.scalogram else None
        assert scalogram is not None
        channels = [int(value) for value in scalogram.get("channels") or []]
        invalid = [value for value in channels if value < 0 or value >= spec.channel_count]
        if invalid:
            raise DomainError(422, f"尺度图通道超出范围: {invalid}", code="FEATURE_CHANNEL_INVALID", field="representation.scalogram.channels")
        if not channels:
            scalogram["channels"] = [channel.index for channel in spec.analysis_channels] or [0]
        scalogram["f_hi_hz"] = min(float(scalogram.get("f_hi_hz") or spec.band_limit_hz), spec.band_limit_hz)
        if float(scalogram["f_lo_hz"]) >= float(scalogram["f_hi_hz"]):
            blockers.append(_blocker("SCALOGRAM_BAND_INVALID", "最低频率必须低于最高频率", step="scalogram"))

    if not settings.custom_code_enabled and any(step.op == "custom" and step.enabled for step in plan.preprocessing.steps):
        raise DomainError(422, "当前部署关闭了自定义代码；请移除自定义变换", code="CUSTOM_CODE_DISABLED", field="preprocessing")
    try:
        preprocessing = compile_chain([step.model_dump() for step in plan.preprocessing.steps])
    except PreprocessError as exc:
        raise DomainError(422, str(exc), code="PREPROCESS_INVALID", field="preprocessing") from exc

    if plan.task.type == "multilabel" and representation.kind != "features":
        raise DomainError(422, "复合故障多标签不支持时频 CNN 路线", code="PLAN_INCONSISTENT", field="representation.kind")
    if plan.task.type == "multilabel" and not _has_fault_labels(snapshot, values):
        blockers.append(_blocker("NO_FAULT_LABELS", "数据集只有正常样本；复合故障训练至少需要一个故障标签", step="route"))

    try:
        model_params = resolve_model(
            model_id=plan.model.model_id,
            params=plan.model.params,
            representation="scalogram" if scalogram is not None else "features",
            task_type=plan.task.type,
        )
    except ModelError as exc:
        raise DomainError(422, str(exc), code="MODEL_INVALID", field="model.model_id") from exc
    _validate_search_space(plan, model_params, "scalogram" if scalogram is not None else "features")

    if plan.task.type == "multilabel" and plan.split.strategy == "random_grouped":
        raise DomainError(422, "复合故障多标签只支持文件内时间切分或整份来源文件隔离", code="SPLIT_INVALID", field="split.strategy")
    try:
        split = build_split(
            values,
            strategy=plan.split.strategy,
            ratios={**DEFAULT_RATIOS, **(plan.split.ratios or {})},
            gap_windows=plan.split.gap_windows,
            seed=plan.split.seed or plan.seed,
            cv_folds=plan.split.cv_folds,
            task_type=plan.task.type,
        )
    except ValueError as exc:
        raise DomainError(422, str(exc), code="SPLIT_INVALID", field="split") from exc

    counts = {
        name: sum(1 for row in split.rows if row.get("split") == name)
        for name in ("train", "gap", "validation", "test")
    }
    if counts["train"] == 0:
        blockers.append(_blocker("NO_TRAIN_SPLIT", "切分后没有训练样本", step="split"))
    if counts["test"] == 0:
        blockers.append(_blocker("NO_TEST_SPLIT", "切分后没有测试样本", step="split"))
    if plan.task.type == "multilabel" and counts["validation"] == 0:
        blockers.append(_blocker("NO_VALIDATION_SPLIT", "复合故障路线需要验证集选择逐标签阈值", step="split"))
    classes = {str(row.get("cls") or "unknown") for row in split.rows}
    if len(classes) < 2:
        blockers.append(_blocker("TOO_FEW_CLASSES", "训练至少需要两个类别", step="data"))
    if counts["train"] > MAX_WINDOWS:
        blockers.append(_blocker("TOO_MANY_WINDOWS", f"训练窗口 {counts['train']} 超过上限 {MAX_WINDOWS}", step="data"))
    if scalogram is not None and plan.split.cv_folds > 0:
        warnings.append(_warning("SCALOGRAM_NO_CV", "CNN 尺度图路线不执行交叉验证；验证集只用于早停，交叉验证折数会被忽略", step="split"))
    if plan.task.type == "multilabel":
        combined = [row for row in split.rows if str(row.get("cls")) not in {"正常", "normal", "health"}]
        if not combined:
            warnings.append(_warning("NO_COMPOUND_LABELS", "没有复合故障标签，只有正常样本；多标签模型无法学习故障", step="data"))

    return ResolvedPlan(
        plan=plan,
        snapshot=snapshot,
        spec=spec,
        rows=split.rows,
        split=split,
        preprocessing=preprocessing,
        model_params=model_params,
        feature_plan=feature_plan,
        scalogram=scalogram,
        warnings=warnings,
        blockers=blockers,
    )


PARAM_LABELS = {
    "mode": "模式", "seconds": "裁剪秒数", "max_seconds": "最大裁剪秒数",
    "settle_seconds": "稳定时长", "tolerance": "容差倍数",
    "method": "方法", "order": "阶数", "window_seconds": "窗口秒数",
    "low_hz": "下限 Hz", "high_hz": "上限 Hz", "base_hz": "基频",
    "harmonics": "谐波数", "quality": "品质因数", "target_hz": "目标采样率",
    "value": "阈值", "scope": "作用域",
    "train": "训练比例", "gap": "空隙比例", "validation": "验证比例", "test": "测试比例",
    "wavelet": "小波", "n_scales": "尺度数", "f_lo_hz": "最低频率", "f_hi_hz": "最高频率",
    "t_bins": "时间格点数", "engine": "计算引擎", "bands": "频带边界", "band_hz": "包络频带",
    "n_estimators": "树数量", "max_depth": "最大深度", "max_features": "特征采样",
    "class_weight": "类别权重", "min_samples_leaf": "叶节点最小样本",
    "C": "正则强度 C", "gamma": "核系数 gamma", "kernel": "核函数",
    "n_neighbors": "邻居数", "weights": "距离权重", "max_iter": "最大迭代",
    "solver": "优化器", "learning_rate": "学习率", "max_leaf_nodes": "最大叶节点",
    "l2_regularization": "L2 正则", "depth": "网络深度", "base_channels": "基础通道",
    "dropout": "Dropout", "epochs": "训练轮数", "batch_size": "批大小",
    "scheduler": "学习率调度", "early_stop": "早停", "patience": "早停耐心",
    "tune_thresholds": "逐标签阈值",
}
METADATA_LABELS = {
    "condition": "工况", "load_nm": "负载 (N·m)", "speed_rpm": "转速 (rpm)",
    "severity": "严重度", "subset": "子集", "cond": "条件",
}


def _param_def(id: str, type: str, **extra) -> dict[str, Any]:
    return {"id": id, "type": type, "label": PARAM_LABELS.get(id, id), **extra}


def plan_schema(snapshot: DatasetSnapshot) -> dict[str, Any]:
    """Everything the wizard can render for this dataset."""
    from app.ml.compound_features import GROUPS as COMPOUND_GROUPS
    from app.ml.manual_features import ENV_FEATS, FREQ_SCALARS, GROUPS as MANUAL_GROUPS, TIME_FEATS

    spec = spec_from_snapshot(snapshot)
    rows = load_rows(snapshot)
    has_fault = _has_fault_labels(snapshot, rows)
    from app.ml.multilabel import labels_for_row

    combo_groups: dict[tuple[str, ...], set[str]] = {}
    for row in rows:
        combo = labels_for_row(row)
        combo_groups.setdefault(combo, set()).add(str(row.get("group_id") or row.get("file") or ""))
    disjoint_available = not has_fault or all(len(groups) >= 2 for groups in combo_groups.values())
    band = spec.band_limit_hz
    manual_groups = []
    for group_id, label in MANUAL_GROUPS:
        features = list(TIME_FEATS) if group_id == "time" else list(FREQ_SCALARS) if group_id == "frequency" else list(ENV_FEATS)
        params = []
        if group_id == "frequency":
            params = [_param_def("bands", "edge_list", default=[[0, round(band * 0.25, 3)], [round(band * 0.25, 3), round(band * 0.5, 3)], [round(band * 0.5, 3), round(band, 3)]], max_edges=32, max_hz=band)]
        if group_id == "envelope":
            params = [_param_def("band_hz", "range", default=[0, band], min=0, max=band)]
        manual_groups.append({
            "id": group_id,
            "label": label,
            "features": features,
            "params": params,
            "channels": [channel.index for channel in spec.channels],
        })
    return {
        "schema_version": 2,
        "dataset": {
            "version_id": snapshot.version_id,
            "name": snapshot.name,
            "sample_rate_hz": spec.sample_rate_hz,
            "window": spec.window,
            "band_limit_hz": spec.band_limit_hz,
            "channels": [channel.to_metadata() for channel in spec.channels],
            "segment_count": len(rows),
            "class_count": len(snapshot.class_labels),
            "file_count": len({row.get("file") for row in rows}),
            "group_count": len({row.get("group_id") or row.get("file") for row in rows}),
            "classes": [
                {"id": key, "name": value}
                for key, value in sorted(snapshot.class_labels.items())
            ],
            "groups": sorted({str(row.get("group_id") or row.get("file") or "") for row in rows if row.get("group_id") or row.get("file")}),
            "files": sorted({str(row.get("file") or "") for row in rows if row.get("file")})[:200],
            "first_file": sorted({str(row.get("file") or "") for row in rows if row.get("file")})[0] if rows else None,
            "metadata_facets": _metadata_facets(rows),
            "metadata_labels": {key: METADATA_LABELS.get(key, key) for key in _metadata_facets(rows)},
        },
        "tasks": [
            {"id": "single", "label": "单标签分类", "available": True, "reason": None},
            {
                "id": "multilabel",
                "label": "复合故障多标签",
                "available": has_fault,
                "reason": None if has_fault else "数据集没有故障标签（只有正常样本）",
            },
        ],
        "representations": [
            {
                "id": "features",
                "available": True,
                "families": [
                    {"id": "manual", "label": "完整手工特征", "groups": manual_groups, "available": True},
                    {
                        "id": "compound",
                        "label": "复合故障特征 (MCC5 v2)",
                        "groups": [
                            {"id": group, "label": label, "features": [], "params": [], "channels": [channel.index for channel in spec.channels]}
                            for group, label in COMPOUND_GROUPS
                        ],
                        "available": True,
                    },
                    {"id": "custom", "label": "自定义特征", "groups": [], "available": settings.custom_code_enabled, "code_api": 1},
                ],
            },
            {
                "id": "scalogram",
                "available": spec.window > 0,
                "params": [
                    _param_def("engine", "select", options=["auto", "ptwt", "pywt"], default="auto"),
                    _param_def("wavelet", "select", options=["cmor1.5-1.0", "morl", "cgau5"], default="cmor1.5-1.0"),
                    _param_def("n_scales", "int", min=8, max=128, default=40),
                    _param_def("f_lo_hz", "float", min=1, max=band, default=15),
                    _param_def("f_hi_hz", "float", min=1, max=band, default=band),
                    _param_def("t_bins", "int", min=32, max=512, default=128),
                ],
            },
        ],
        "preprocessing_ops": _preprocess_schema(band, spec.sample_rate_hz),
        "models": _model_schema(has_fault),
        "splits": [
            {"id": "file_temporal", "label": "文件内按时间切分", "available": True, "params": [
                _param_def("train", "float", min=0.1, max=0.9, default=0.6),
                _param_def("gap", "float", min=0, max=0.4, default=0.1),
                _param_def("validation", "float", min=0, max=0.4, default=0.15),
                _param_def("test", "float", min=0.1, max=0.9, default=0.15),
            ]},
            {"id": "file_disjoint", "label": "整份来源文件隔离", "available": disjoint_available,
             "reason": None if disjoint_available else "该数据集每个故障标签组合只有一个来源文件；隔离后训练集缺少该组合，请改用文件内时间切分，或补充重复录制文件",
             "params": [
                _param_def("validation", "float", min=0.1, max=0.4, default=0.2),
                _param_def("test", "float", min=0.1, max=0.4, default=0.2),
            ]},
            {"id": "random_grouped", "label": "按来源分组随机切分", "available": True, "params": []},
        ],
        "limits": {"max_dimension": MAX_DIMENSION, "max_windows": MAX_WINDOWS, "max_channels": MAX_CHANNELS},
        "custom_code_enabled": settings.custom_code_enabled,
        "defaults": {
            "task_type": "single",
            "representation": "features",
            "family": "manual",
            "model_id": "random_forest",
            "split_strategy": "file_temporal",
        },
    }


def _metadata_facets(rows: list[dict[str, Any]]) -> dict[str, list[str]]:
    facets: dict[str, list[str]] = {}
    for row in rows:
        for key, value in row.items():
            if key.startswith("meta_") and value:
                facets.setdefault(key[5:], []).append(str(value))
    return {key: sorted(set(values)) for key, values in facets.items()}


def _preprocess_schema(band: float, sample_rate: float) -> list[dict[str, Any]]:
    return [
        {"id": "trim", "label": "裁剪启动段", "params": [
            _param_def("mode", "select", options=["manual", "auto_settle"], default="manual"),
            _param_def("seconds", "float", min=0, max=10, default=0),
            _param_def("max_seconds", "float", min=0, max=10, default=2),
            _param_def("settle_seconds", "float", min=0.05, max=5, default=0.5),
            _param_def("tolerance", "float", min=0.5, max=6, default=3),
        ]},
        {"id": "detrend", "label": "去趋势", "params": [
            _param_def("method", "select", options=["constant", "linear", "poly", "rolling_mean"], default="linear"),
            _param_def("order", "int", min=1, max=6, default=1),
            _param_def("window_seconds", "float", min=0.01, max=5, default=0.5),
        ]},
        {"id": "bandpass", "label": "带通滤波", "params": [
            _param_def("low_hz", "float", min=0, max=band, default=20),
            _param_def("high_hz", "float", min=0, max=band, default=band),
            _param_def("order", "int", min=1, max=8, default=4),
        ]},
        {"id": "notch", "label": "转频谐波陷波", "params": [
            _param_def("base_hz", "float_or_auto", min=1, max=band, default="auto"),
            _param_def("harmonics", "int", min=1, max=10, default=3),
            _param_def("quality", "float", min=5, max=100, default=30),
        ]},
        {"id": "resample", "label": "重采样", "params": [
            _param_def("target_hz", "float", min=100, max=sample_rate, default=sample_rate),
        ]},
        {"id": "clip", "label": "幅值裁剪", "params": [
            _param_def("mode", "select", options=["sigma", "percentile", "absolute"], default="sigma"),
            _param_def("value", "float", min=0, default=5),
        ]},
        {"id": "normalize", "label": "归一化", "params": [
            _param_def("method", "select", options=["none", "zscore", "robust", "minmax"], default="zscore"),
            _param_def("scope", "select", options=["window", "file"], default="window"),
        ]},
        {"id": "custom", "label": "自定义变换", "params": [], "code_api": 1},
    ]


def _model_schema(has_fault: bool) -> list[dict[str, Any]]:
    from app.ml.model_catalog import DEFAULT_PARAMS, MODEL_LABELS

    option_map = {
        "max_features": ["sqrt", "log2", None],
        "class_weight": [None, "balanced", "balanced_subsample"],
        "gamma": ["scale", "auto"],
        "weights": ["uniform", "distance"],
        "scheduler": ["none", "cosine", "step"],
    }

    def model(model_id: str, supported: bool = True) -> dict[str, Any]:
        params = []
        for key, value in DEFAULT_PARAMS.get(model_id, {}).items():
            kind = "int_or_null" if value is None else "select" if isinstance(value, str) else "int" if isinstance(value, int) and not isinstance(value, bool) else "float" if isinstance(value, float) else "bool"
            definition = _param_def(key, kind, default=value)
            if kind == "select":
                definition["options"] = option_map.get(key, [value])
            params.append(definition)
        return {"id": model_id, "label": MODEL_LABELS[model_id], "available": supported, "params": params}

    models = [model("random_forest"), model("svm_rbf"), model("knn"), model("logistic"), model("histgb")]
    models.append(model("cnn_wavelet"))
    multilabel = [model("random_forest", has_fault), model("extra_trees", has_fault), model("svm", has_fault), model("auto", has_fault)]
    return models + multilabel


__all__ = [
    "MAX_CHANNELS",
    "MAX_DIMENSION",
    "MAX_WINDOWS",
    "ResolvedPlan",
    "load_rows",
    "plan_schema",
    "resolve_plan",
    "snapshot_from_version",
    "spec_from_snapshot",
]
