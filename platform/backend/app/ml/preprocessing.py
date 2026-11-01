"""Signal preprocessing shared by training and prediction."""

from __future__ import annotations

import numpy as np

PREPROCESSING_MODES = ("dataset_default", "zscore", "detrend_zscore")


def preprocess_segment(segment: np.ndarray, mode: str = "dataset_default") -> np.ndarray:
    """Apply the preprocessing choices exposed by the workflow builder."""
    if mode == "dataset_default":
        return segment
    values = np.asarray(segment, dtype=np.float32)
    if mode == "detrend_zscore":
        t = np.linspace(-1.0, 1.0, values.shape[0], dtype=np.float32)[:, None]
        centered_t = t - t.mean(axis=0)
        centered_x = values - values.mean(axis=0, keepdims=True)
        slope = (centered_t * centered_x).sum(axis=0, keepdims=True) / max(
            (centered_t * centered_t).sum(), 1e-8
        )
        values = centered_x - centered_t * slope
    elif mode != "zscore":
        raise ValueError(f"不支持的预处理方式: {mode}")
    mean = values.mean(axis=0, keepdims=True)
    std = values.std(axis=0, keepdims=True)
    return (values - mean) / np.where(std > 1e-6, std, 1.0)
