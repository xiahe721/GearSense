"""Training entry point used by the worker and experiments.

The shared building blocks live next to this module:

* :mod:`app.ml.data` — which rows and signal files a job trains on.
* :mod:`app.ml.pipeline` — feature matrix extraction and its cache.
* :mod:`app.ml.catalog` — model and feature-mode definitions.
* :mod:`app.ml.trainers` — one module per training route, registered by id.

This module stays as the stable façade so existing callers keep importing
``train_ml`` / ``train_cnn`` from here.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from app.ml.catalog import FEATURE_MODES, MODEL_DEFS
from app.ml.data import (
    channel_count,
    dataset_for_config,
    dataset_root,
    legacy_dataset,
    signal_path,
    split_rows,
)
from app.ml.preprocessing import preprocess_segment
from app.ml.trainers import TRAINERS, TrainerSpec, route_for, train
from app.ml.trainers.cnn import train_cnn

__all__ = [
    "FEATURE_MODES",
    "MODEL_DEFS",
    "TRAINERS",
    "TrainerSpec",
    "channel_count",
    "dataset_for_config",
    "dataset_root",
    "legacy_dataset",
    "preprocess_segment",
    "route_for",
    "signal_path",
    "split_rows",
    "train_cnn",
    "train_ml",
]


def train_ml(config: dict[str, Any], artifact_dir: Path, progress: Callable[[int, str], None], cancel) -> dict:
    """Run the training route this config selects (single-label or multi-label)."""
    return train(config, artifact_dir, progress, cancel)