"""What one dataset can do, in one payload.

The UI form, the job validator, and (later) assistant tooling all need the same
answer: which task types, training routes, models, feature modes,
preprocessing, and splits this dataset supports, and why not when it does not.

Availability here is *structural*: a capability is unavailable only when the
dataset makes it impossible. Rules that need the actual splits (a class missing
from the training portion, for example) are returned as ``requirements`` and
are still enforced when the job runs.
"""

from __future__ import annotations

from typing import Any, Mapping

from app.contracts import SCHEMA_VERSION
from app.ml.catalog import MODEL_DEFS
from app.ml.dataset_spec import DatasetSpec
from app.ml.feature_registry import feature_options
from app.ml.multilabel import CANDIDATE_MODELS, MODEL_LABELS, is_normal
from app.ml.preprocessing import PREPROCESSING_MODES
from app.ml.trainers import TRAINERS

PREPROCESSING_LABELS = {
    "dataset_default": "默认（保持原信号）",
    "zscore": "逐通道 Z 分数",
    "detrend_zscore": "去趋势 + Z 分数",
}

SPLIT_STRATEGIES = (
    {"id": "file_temporal", "label": "文件内按时间切分（训练/空隙/测试）", "task_types": ("single", "multilabel")},
    {"id": "random_grouped", "label": "按来源文件分组随机切分", "task_types": ("single",)},
    {"id": "file_disjoint", "label": "按来源文件隔离（训练/验证/测试）", "task_types": ("multilabel",)},
)

TASK_TYPE_LABELS = {"single": "单标签分类", "multilabel": "复合故障多标签"}


def _overview(manifest: Mapping[str, Any]) -> dict:
    return dict(manifest.get("overview") or manifest)


def _class_ids(overview: Mapping[str, Any]) -> list[str]:
    classes = overview.get("classes") or []
    return [str(item.get("id")) if isinstance(item, Mapping) else str(item) for item in classes]


def build(spec: DatasetSpec, manifest: Mapping[str, Any] | None) -> dict:
    """Describe every choice for this dataset, with defaults."""
    overview = _overview(manifest or {})
    class_ids = _class_ids(overview)
    label_sets = overview.get("label_sets") or []
    has_fault_labels = bool(label_sets) or any(not is_normal(label) for label in class_ids)
    file_count = int(overview.get("file_count") or 0)
    group_count = int(overview.get("group_count") or 0) or file_count
    window = int(overview.get("window") or spec.window or 0)

    task_types = [
        {
            "id": "single",
            "label": TASK_TYPE_LABELS["single"],
            "available": True,
            "reason": None,
            "requirements": ["训练集至少需要两个类别"],
        },
        {
            "id": "multilabel",
            "label": TASK_TYPE_LABELS["multilabel"],
            "available": has_fault_labels,
            "reason": None if has_fault_labels else "数据集没有故障标签（只有正常样本）；复合故障训练至少需要一个故障标签",
            "requirements": ["每个故障在训练划分中都要同时出现和不出现", "至少两个来源文件"],
        },
    ]

    trainers = []
    for trainer in TRAINERS.values():
        reason = None
        if trainer.id == "multilabel" and not has_fault_labels:
            reason = "数据集没有故障标签；复合故障训练至少需要一个故障标签"
        if trainer.id == "cnn" and window <= 0:
            reason = "数据集没有声明窗口长度"
        trainers.append(
            {
                "id": trainer.id,
                "label": trainer.label,
                "task_types": sorted(trainer.task_types),
                "available": reason is None,
                "reason": reason,
            }
        )

    models = [
        {
            "id": model["id"],
            "label": model["name"],
            "trainer": "cnn" if model["id"] == "cnn_wavelet" else "single_label",
            "task_types": ["single"],
            "available": True,
            "reason": None,
        }
        for model in MODEL_DEFS
    ]

    multilabel_models = [
        {"id": model, "label": MODEL_LABELS[model], "trainer": "multilabel", "task_types": ["multilabel"]}
        for model in CANDIDATE_MODELS
    ] + [{"id": "auto", "label": "自动优化（通道 + 模型 + 阈值）", "trainer": "multilabel", "task_types": ["multilabel"]}]

    feature_modes = feature_options(spec)

    splits = []
    for strategy in SPLIT_STRATEGIES:
        reason = None
        if strategy["id"] == "random_grouped" and group_count < 2:
            reason = "按文件分组随机切分至少需要两个信号文件"
        splits.append(
            {
                "id": strategy["id"],
                "label": strategy["label"],
                "task_types": list(strategy["task_types"]),
                "available": reason is None,
                "reason": reason,
            }
        )

    return {
        "schema_version": SCHEMA_VERSION,
        "spec": {
            "sample_rate_hz": spec.sample_rate_hz,
            "band_limit_hz": spec.band_limit_hz,
            "window": window,
            "channel_count": spec.channel_count,
            "channels": [channel.to_metadata() for channel in spec.channels],
        },
        "summary": {
            "segment_count": int(overview.get("segment_count") or 0),
            "file_count": file_count,
            "group_count": group_count,
            "class_count": len(class_ids),
            "classes": class_ids,
        },
        "task_types": task_types,
        "trainers": trainers,
        "models": models,
        "multilabel_models": multilabel_models,
        "feature_modes": feature_modes,
        "preprocessing": [
            {"id": mode, "label": PREPROCESSING_LABELS.get(mode, mode)} for mode in PREPROCESSING_MODES
        ],
        "split_strategies": splits,
        "defaults": {
            "single": {
                "feature_mode": _default_mode(feature_modes, "compact"),
                "model_id": "random_forest",
                "preprocessing": "dataset_default",
                "split_strategy": "file_temporal",
            },
            "multilabel": {
                "feature_mode": _default_mode(feature_modes, "compound"),
                "multi_model": "random_forest",
                "preprocessing": "dataset_default",
                "split_strategy": "file_disjoint",
                "tune_thresholds": True,
            },
        },
    }


def _default_mode(feature_modes: list[dict], preferred: str) -> str | None:
    """Prefer the familiar mode, else the first one this dataset supports."""
    available = [mode["id"] for mode in feature_modes if mode["available"]]
    return preferred if preferred in available else (available[0] if available else None)