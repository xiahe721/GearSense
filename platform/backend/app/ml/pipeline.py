"""Turn selected segments into a feature matrix, with a content-addressed cache.

Feature families are extracted once per (dataset rows, spec, preprocessing) and
then sliced by the selection, so switching feature subsets inside one family
reuses the expensive pass.
"""

from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path
from typing import Any, Callable

import numpy as np

from app.config import settings
from app.ml.data import channel_count, signal_path
from app.ml.dataset_spec import DatasetSpec, dataset_spec_from_config
from app.ml.feature_registry import FeatureSelection, resolve_selection
from app.ml.preprocessing import preprocess_segment

#: bump when the feature extraction code changes so cached matrices are rebuilt
CACHE_VERSION = 2


def feature_cache_path(
    cache_key: str, selection: FeatureSelection, preprocessing: str, rows: list[dict]
) -> Path:
    """Cache key covers the exact rows, dataset spec, and preprocessing used."""
    plan = {
        "version": CACHE_VERSION,
        "family": selection.family.id,
        "spec": selection.spec.to_metadata(),
        "preprocessing": preprocessing,
        "rows": [[row["file"], row["start"], row["length"], row["cls"]] for row in rows],
    }
    digest = hashlib.sha256(
        json.dumps(plan, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]
    return settings.data_root / "cache" / f"{cache_key}_{selection.family.id}_{digest}.npy"


def _extract_full_matrix(
    selection: FeatureSelection,
    rows: list[dict],
    root: Path,
    preprocessing: str,
    cache: Path,
    progress: Callable[[int, str], None],
    cancel: threading.Event,
) -> np.ndarray:
    """Extract every feature of a family once; the selection slices afterwards."""
    layout = selection.family.layout(selection.spec)
    if cache.exists():
        cached = np.load(cache, mmap_mode="r")
        if cached.shape == (len(rows), len(layout.names)):
            progress(25, "读取特征缓存")
            return np.array(cached, dtype=np.float32)
    matrix = np.zeros((len(rows), len(layout.names)), dtype=np.float32)
    grouped: dict[str, list] = {}
    for index, row in enumerate(rows):
        grouped.setdefault(row["file"], []).append((index, row))
    for number, (filename, values) in enumerate(sorted(grouped.items()), 1):
        if cancel.is_set():
            raise RuntimeError("任务已取消")
        signal = np.load(signal_path(root, filename), mmap_mode="r")
        if signal.ndim != 2 or signal.shape[1] != selection.spec.channel_count:
            actual = signal.shape[1] if signal.ndim == 2 else 1
            raise ValueError(
                f"信号文件 {filename} 有 {actual} 个通道，但数据集定义为 {selection.spec.channel_count} 个"
            )
        for index, row in values:
            segment = preprocess_segment(
                np.asarray(signal[int(row["start"]): int(row["start"]) + int(row["length"])]),
                preprocessing,
            )
            values_row = np.asarray(selection.family.extract(segment, selection.spec))
            if values_row.shape[0] != len(layout.names):
                raise ValueError("特征提取结果与特征定义数量不一致，请检查数据集元数据")
            matrix[index] = values_row
        progress(8 + int(17 * number / max(len(grouped), 1)), f"构造{selection.family.label}")
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, matrix)
    return matrix


def prepare_features(
    config: dict[str, Any],
    definition: dict,
    rows: list[dict],
    root: Path,
    progress: Callable[[int, str], None],
    cancel: threading.Event,
    *,
    default_mode: str,
) -> tuple[DatasetSpec, FeatureSelection, np.ndarray]:
    """Resolve this job's feature selection and the full family matrix.

    Callers slice by ``selection.indices``; the multi-label route instead works
    on the whole family so it can compare channel sets.
    """
    spec = dataset_spec_from_config(config, channel_count=channel_count(root, rows[0]["file"]))
    selection = resolve_selection(
        config.get("feature_mode") or default_mode,
        spec,
        config.get("feature_groups"),
        config.get("channels"),
    )
    preprocessing = str(config.get("preprocessing", "dataset_default"))
    cache = feature_cache_path(
        str(config.get("dataset_version_id") or definition["id"]),
        selection,
        preprocessing,
        rows,
    )
    matrix = _extract_full_matrix(selection, rows, root, preprocessing, cache, progress, cancel)
    return spec, selection, matrix
