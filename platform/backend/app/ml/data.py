"""Locate a dataset's rows and files for training.

Everything here answers "which segments and files does this job train on",
independent of which training route runs afterwards.
"""

from __future__ import annotations

import csv
import random
from pathlib import Path
from typing import Any

import numpy as np

from app.config import settings
from app.ml.features import COND_LABEL, DATASETS, SUB_LABEL
from app.storage.uri import path_from_uri


def dataset_root() -> Path:
    path = settings.legacy_dataset_path
    if not path.is_dir():
        raise FileNotFoundError(f"legacy dataset not found at {path}")
    return path


def legacy_dataset(dataset_id: str):
    definitions = {tag.lower(): (subset, cond, tag) for tag, subset, cond in DATASETS}
    subset, cond, tag = definitions[dataset_id.lower()]
    with (dataset_root() / "segments.csv").open(encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle) if row["subset"] == subset and row["cond"] == cond]
    return {"id": dataset_id.lower(), "tag": tag, "subset": subset, "cond": cond, "name": f"{SUB_LABEL[subset]} · {COND_LABEL[cond].split(' (')[0]}"}, rows


def dataset_for_config(config: dict[str, Any]):
    source_uri = config.get("dataset_path")
    if not source_uri:
        definition, rows = legacy_dataset(config["dataset_id"])
        root = dataset_root()
    else:
        root = path_from_uri(source_uri)
        segments = root / "segments.csv"
        if not segments.exists():
            raise FileNotFoundError(f"dataset manifest not found at {segments}")
        with segments.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        legacy_definitions = {tag.lower(): (subset, cond, tag) for tag, subset, cond in DATASETS}
        legacy = legacy_definitions.get(str(config.get("dataset_id", "")).lower())
        if legacy and rows and {"subset", "cond"}.issubset(rows[0]):
            subset, cond, _ = legacy
            rows = [row for row in rows if row.get("subset") == subset and row.get("cond") == cond]

    selected_classes = set(config.get("class_filter") or [])
    selected_groups = set(config.get("group_filter") or [])
    metadata_filter = config.get("metadata_filter") or {}
    rows = [row for row in rows if (
        (not selected_classes or row.get("cls", "unknown") in selected_classes)
        and (not selected_groups or (row.get("group_id") or row.get("file", "")) in selected_groups)
        and all(str(row.get(key) or row.get(f"meta_{key}") or "") == str(value) for key, value in metadata_filter.items())
    )]
    if not rows:
        raise ValueError("所选数据组合中没有可训练片段")
    labels = {row.get("cls", "unknown"): row.get("cls_cn") or row.get("cls", "unknown") for row in rows}
    definition = {"id": config["dataset_id"], "tag": config["dataset_id"], "name": config.get("dataset_name") or config["dataset_id"], "subset": rows[0].get("subset", "custom"), "cond": rows[0].get("cond", "custom"), "class_labels": labels}
    return definition, rows, root


def split_rows(rows, strategy: str = "file_temporal", seed: int = 0):
    grouped: dict[str, list] = {}
    for row in rows:
        grouped.setdefault(row.get("group_id") or row["file"], []).append(row)
    if strategy == "random_grouped":
        files = sorted(grouped)
        if len(files) < 2:
            raise ValueError("按文件分组随机切分至少需要两个信号文件")
        random.Random(seed).shuffle(files)
        test_count = max(1, round(len(files) * 0.3))
        test_files = set(files[:test_count])
        output = []
        for filename, values in grouped.items():
            split = "test" if filename in test_files else "train"
            for pos, row in enumerate(sorted(values, key=lambda item: int(item["start"]))):
                output.append({**row, "split": split, "cv_fold": pos % 5 if split == "train" else -1})
        return output
    if strategy != "file_temporal":
        raise ValueError(f"不支持的切分策略: {strategy}")
    output = []
    for filename, values in sorted(grouped.items()):
        ordered = sorted(values, key=lambda item: int(item["start"]))
        train = int(len(ordered) * 0.6)
        gap = max(int(len(ordered) * 0.1), 2)
        for pos, row in enumerate(ordered):
            split = "train" if pos < train else "gap" if pos < train + gap else "test"
            output.append({**row, "split": split, "cv_fold": min(int(pos * 5 / max(train, 1)), 4) if split == "train" else -1})
    return output


def signal_path(root: Path, filename: str) -> Path:
    name = filename if str(filename).endswith(".npy") else f"{filename}.npy"
    candidate = root / "signals" / name
    return candidate if candidate.exists() else root / name


def channel_count(root: Path, filename: str) -> int:
    signal = np.load(signal_path(root, filename), mmap_mode="r")
    return int(signal.shape[1]) if signal.ndim > 1 else 1