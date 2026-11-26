"""Model catalog for v2 plans: ids, defaults, and lightweight validation."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

SINGLE_FEATURE_MODELS = ("random_forest", "svm_rbf", "knn", "logistic", "histgb")
MULTILABEL_MODELS = ("random_forest", "extra_trees", "svm", "auto")
SCALOGRAM_MODELS = ("cnn_wavelet",)
ALL_MODELS = {*SINGLE_FEATURE_MODELS, *MULTILABEL_MODELS, *SCALOGRAM_MODELS}

MODEL_LABELS = {
    "random_forest": "随机森林",
    "svm_rbf": "SVM (RBF)",
    "knn": "KNN",
    "logistic": "逻辑回归",
    "histgb": "梯度提升 (HistGB)",
    "extra_trees": "极端随机树",
    "svm": "SVM (RBF)",
    "auto": "自动优化（通道 + 模型 + 阈值）",
    "cnn_wavelet": "小波 CWT + CNN",
}

DEFAULT_PARAMS: dict[str, dict[str, Any]] = {
    "random_forest": {
        "n_estimators": 300,
        "max_depth": None,
        "max_features": "sqrt",
        "class_weight": "balanced",
        "min_samples_leaf": 1,
    },
    "svm_rbf": {"C": 1.0, "gamma": "scale", "class_weight": "balanced"},
    "knn": {"n_neighbors": 5, "weights": "distance"},
    "logistic": {"C": 0.1, "max_iter": 1500},
    "histgb": {"learning_rate": 0.1, "max_iter": 200},
    "extra_trees": {"n_estimators": 300, "max_features": "sqrt", "class_weight": "balanced"},
    "svm": {"C": 10.0, "gamma": "scale", "probability": True},
    "auto": {},
    "cnn_wavelet": {
        "depth": 3,
        "base_channels": 32,
        "dropout": 0.3,
        "epochs": 20,
        "batch_size": 64,
        "learning_rate": 0.001,
        "scheduler": "cosine",
        "early_stop": True,
        "patience": 5,
    },
}


class ModelError(ValueError):
    pass


def _validate_cnn(params: dict[str, Any]) -> dict[str, Any]:
    values = {**DEFAULT_PARAMS["cnn_wavelet"], **params}
    ranges = {
        "depth": (2, 6),
        "base_channels": (8, 256),
        "dropout": (0.0, 0.8),
        "epochs": (1, 200),
        "batch_size": (8, 512),
        "learning_rate": (1e-6, 0.1),
        "patience": (1, 20),
    }
    for key, (low, high) in ranges.items():
        try:
            number = float(values[key])
        except (TypeError, ValueError) as exc:
            raise ModelError(f"{key} 必须是数值") from exc
        if not low <= number <= high:
            raise ModelError(f"{key} 必须在 {low}–{high} 之间")
        values[key] = int(number) if key in {"depth", "base_channels", "epochs", "batch_size", "patience"} else number
    if values["scheduler"] not in {"none", "cosine", "step"}:
        raise ModelError("scheduler 必须是 none、cosine 或 step")
    return values


def resolve_model(
    *,
    model_id: str,
    params: dict[str, Any] | None,
    representation: Literal["features", "scalogram"],
    task_type: Literal["single", "multilabel"],
) -> dict[str, Any]:
    if representation == "scalogram":
        if task_type != "single" or model_id not in SCALOGRAM_MODELS:
            raise ModelError("时频 CWT 路线只支持单标签 + 小波 CWT + CNN")
        return _validate_cnn(dict(params or {}))
    if task_type == "multilabel":
        if model_id not in MULTILABEL_MODELS:
            raise ModelError(f"未知的复合故障模型: {model_id}")
        return dict(params or {})
    if model_id not in SINGLE_FEATURE_MODELS:
        raise ModelError(f"未知的模型: {model_id}")
    defaults = DEFAULT_PARAMS[model_id]
    values = {**defaults, **(params or {})}
    if model_id == "random_forest":
        if int(values["n_estimators"]) < 10 or int(values["n_estimators"]) > 1000:
            raise ModelError("n_estimators 必须在 10–1000 之间")
        if values["max_features"] not in {"sqrt", "log2", None}:
            raise ModelError("max_features 必须是 sqrt、log2 或 null")
    if model_id == "svm_rbf" and values["gamma"] not in {"scale", "auto"}:
        raise ModelError("gamma 必须是 scale 或 auto")
    if model_id == "knn" and int(values["n_neighbors"]) < 1:
        raise ModelError("n_neighbors 必须 >= 1")
    return values


def model_label(model_id: str) -> str:
    return MODEL_LABELS.get(model_id, model_id)


__all__ = [
    "ALL_MODELS",
    "DEFAULT_PARAMS",
    "MODEL_LABELS",
    "MULTILABEL_MODELS",
    "ModelError",
    "SCALOGRAM_MODELS",
    "SINGLE_FEATURE_MODELS",
    "model_label",
    "resolve_model",
]
