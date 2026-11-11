"""Model and feature-mode definitions shown to users and stored on jobs."""

from __future__ import annotations

from app.ml.feature_registry import feature_mode_catalog

MODEL_DEFS = [
    {"id": "random_forest", "name": "随机森林", "kind": "ml"},
    {"id": "svm_rbf", "name": "SVM (RBF)", "kind": "ml"},
    {"id": "knn", "name": "KNN", "kind": "ml"},
    {"id": "logistic", "name": "逻辑回归", "kind": "ml"},
    {"id": "histgb", "name": "梯度提升 (HistGB)", "kind": "ml"},
    {"id": "cnn_wavelet", "name": "小波 CWT + CNN", "kind": "cnn"},
]
FEATURE_MODES = feature_mode_catalog()


def model_name(model_id: str | None) -> str:
    return next((item["name"] for item in MODEL_DEFS if item["id"] == model_id), str(model_id))