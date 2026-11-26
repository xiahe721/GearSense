"""Windowed inference shared by every model route.

Training always learns from fixed-size windows.  Prediction must use the same
window geometry: a 40,000-row input is twenty windows, not one giant feature
vector.  Multi-label already has its own aggregator; this module covers the
single-label feature and scalogram routes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from app.ml.feature_plan import FeaturePlan
from app.ml.feature_registry import FeatureSelection
from app.ml.preprocessing import preprocess_segment
from app.ml.preprocessing_chain import apply_window


@dataclass(frozen=True)
class WindowedPrediction:
    prediction: list[int]
    class_names: list[str]
    window_labels: list[list[str]]
    window_scores: list[list[float]]
    windows: int
    window_length: int
    rows_used: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "prediction": self.prediction,
            "class_names": self.class_names,
            "window_labels": self.window_labels,
            "window_scores": self.window_scores,
            "windows": self.windows,
            "window_length": self.window_length,
            "rows_used": self.rows_used,
        }


def window_slices(rows: int, window: int) -> list[slice]:
    if window <= 0:
        raise ValueError("模型缺少窗口长度定义")
    count = rows // window
    if count < 1:
        raise ValueError(f"至少需要 {window} 行连续信号；当前只有 {rows} 行")
    return [slice(index * window, (index + 1) * window) for index in range(count)]


def _class_names(payload: dict[str, Any], count: int) -> list[str]:
    names = [str(value) for value in payload.get("classes") or []]
    if len(names) < count:
        names.extend(f"类别 {index + 1}" for index in range(len(names), count))
    return names


def predict_feature_windows(
    payload: dict[str, Any],
    values: np.ndarray,
    preprocessing: str | list[dict[str, Any]] | None,
    selection: FeatureSelection | FeaturePlan,
) -> WindowedPrediction:
    """Extract one feature row per window and aggregate to a file decision."""
    window = int(getattr(selection, "spec", None).window or 0)
    if window <= 0:
        window = int(values.shape[0])
    slices = window_slices(int(values.shape[0]), window)
    def processed(part: slice) -> np.ndarray:
        if isinstance(preprocessing, list):
            return apply_window(values[part], selection.spec.sample_rate_hz, preprocessing).values
        return preprocess_segment(values[part], str(preprocessing or "dataset_default"))

    matrix = np.stack([selection.extract(processed(part)) for part in slices])
    model = payload["model"]
    if hasattr(model, "predict_proba"):
        probabilities = np.asarray(model.predict_proba(matrix), dtype=np.float64)
        classes = [int(value) for value in getattr(model, "classes_", range(probabilities.shape[1]))]
        aligned = np.zeros((len(slices), max(classes) + 1), dtype=np.float64)
        for position, class_id in enumerate(classes):
            aligned[:, class_id] = probabilities[:, position]
        scores = aligned.mean(axis=0)
        decision = int(np.argmax(scores))
        window_decisions = [int(value) for value in aligned.argmax(axis=1)]
        names = _class_names(payload, aligned.shape[1])
    else:
        decisions = np.asarray(model.predict(matrix)).reshape(-1)
        window_decisions = [int(value) for value in decisions]
        counts = {int(value): int((decisions == value).sum()) for value in np.unique(decisions)}
        decision = max(counts, key=counts.get)
        scores = [float(counts.get(index, 0) / len(decisions)) for index in range(max(counts) + 1)]
        names = _class_names(payload, len(scores))
    return WindowedPrediction(
        prediction=[decision],
        class_names=names,
        window_labels=[[names[index] if index < len(names) else str(index)] for index in window_decisions],
        window_scores=(
            [[round(float(value), 8) for value in row] for row in np.asarray(model.predict_proba(matrix))]
            if hasattr(model, "predict_proba")
            else [[round(float(value), 8) for value in scores]]
        ),
        windows=len(slices),
        window_length=window,
        rows_used=len(slices) * window,
    )


__all__ = ["WindowedPrediction", "predict_feature_windows", "window_slices"]
