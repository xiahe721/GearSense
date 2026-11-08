from __future__ import annotations

import csv
import hashlib
import json
import random
import threading
from pathlib import Path
from typing import Any, Callable

import numpy as np

from app.config import settings
from app.ml import multilabel as ml_labels
from app.ml.dataset_spec import ChannelRole, dataset_spec_from_config
from app.ml.feature_registry import (
    FeatureSelection,
    WAVELET_FEATURE_LABEL,
    WAVELET_FEATURE_MODE,
    feature_mode_catalog,
    resolve_channels,
    resolve_selection,
)
from app.ml.features import CLASS_CN, COND_LABEL, DATASETS, SUB_LABEL
from app.ml.preprocessing import preprocess_segment  # re-exported for existing callers
from app.storage.uri import path_from_uri

MODEL_DEFS = [
    {"id": "random_forest", "name": "随机森林", "kind": "ml"},
    {"id": "svm_rbf", "name": "SVM (RBF)", "kind": "ml"},
    {"id": "knn", "name": "KNN", "kind": "ml"},
    {"id": "logistic", "name": "逻辑回归", "kind": "ml"},
    {"id": "histgb", "name": "梯度提升 (HistGB)", "kind": "ml"},
    {"id": "cnn_wavelet", "name": "小波 CWT + CNN", "kind": "cnn"},
]
FEATURE_MODES = feature_mode_catalog()

#: bump when the feature extraction code changes so cached matrices are rebuilt
CACHE_VERSION = 2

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


def _channel_count_of(root: Path, filename: str) -> int:
    signal = np.load(signal_path(root, filename), mmap_mode="r")
    return int(signal.shape[1]) if signal.ndim > 1 else 1


def _feature_cache_path(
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


def train_ml(config: dict[str, Any], artifact_dir: Path, progress: Callable[[int, str], None], cancel: threading.Event) -> dict:
    if str(config.get("task_type") or "single").strip().lower() == "multilabel":
        return train_multilabel(config, artifact_dir, progress, cancel)
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
    from sklearn.model_selection import GridSearchCV, PredefinedSplit
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    import joblib

    definition, raw_rows, root = dataset_for_config(config)
    rows = split_rows(raw_rows, config.get("split_strategy", "file_temporal"), int(config.get("seed", 0)))
    spec = dataset_spec_from_config(config, channel_count=_channel_count_of(root, rows[0]["file"]))
    selection = resolve_selection(
        config.get("feature_mode", "compact"),
        spec,
        config.get("feature_groups"),
        config.get("channels"),
    )
    preprocessing = config.get("preprocessing", "dataset_default")
    cache = _feature_cache_path(
        str(config.get("dataset_version_id", definition["id"])), selection, preprocessing, rows
    )
    matrix = _extract_full_matrix(selection, rows, root, preprocessing, cache, progress, cancel)[:, list(selection.indices)]
    if matrix.shape[1] != selection.dimension:
        raise RuntimeError("所选特征维度与数据集定义不一致")
    labels = sorted({row["cls"] for row in rows})
    y = np.array([labels.index(row["cls"]) for row in rows])
    train = np.array([i for i, row in enumerate(rows) if row["split"] == "train"])
    test = np.array([i for i, row in enumerate(rows) if row["split"] == "test"])
    if len(train) == 0 or len(test) == 0:
        raise ValueError("切分后缺少训练集或测试集")
    if len({rows[i]["cls"] for i in train}) < 2:
        raise ValueError("训练集至少需要两个类别")
    models = {
        "random_forest": (Pipeline([("clf", RandomForestClassifier(n_estimators=220, random_state=0, n_jobs=1))]), {"clf__max_features": ["sqrt"]}),
        "svm_rbf": (Pipeline([("sc", StandardScaler()), ("clf", SVC(kernel="rbf"))]), {"clf__C": [1]}),
        "knn": (Pipeline([("sc", StandardScaler()), ("clf", KNeighborsClassifier())]), {"clf__n_neighbors": [3]}),
        "logistic": (Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(max_iter=1500))]), {"clf__C": [0.1]}),
        "histgb": (HistGradientBoostingClassifier(random_state=0), {"learning_rate": [0.1]}),
    }
    estimator, grid = models[config.get("model_id", "random_forest")]
    progress(45, "超参数搜索")
    search = GridSearchCV(estimator, grid, cv=PredefinedSplit(np.array([rows[i]["cv_fold"] for i in train])), scoring="f1_macro", n_jobs=-1)
    search.fit(matrix[train], y[train])
    if cancel.is_set():
        raise RuntimeError("任务已取消")
    pred = search.best_estimator_.predict(matrix[test])
    artifact_dir.mkdir(parents=True, exist_ok=True)
    artifact = artifact_dir / "model.joblib"
    class_labels = definition.get("class_labels", CLASS_CN.get(definition.get("subset", ""), {}))
    classes = [class_labels.get(label, label) for label in labels]
    feature_spec = selection.to_metadata()
    joblib.dump(
        {
            "model": search.best_estimator_,
            "feature_spec": feature_spec,
            "preprocessing": preprocessing,
            "class_ids": labels,
            "classes": classes,
        },
        artifact,
    )
    cm = confusion_matrix(y[test], pred, labels=np.arange(len(labels)))
    progress(100, "已完成")
    model_name = next((item["name"] for item in MODEL_DEFS if item["id"] == config.get("model_id")), config.get("model_id"))
    split_description = "文件内按时间 60% 训练 / 10% 空隙 / 30% 测试；训练部分内 5 折" if config.get("split_strategy", "file_temporal") == "file_temporal" else "按文件分组随机切分；训练部分内 5 折"
    return {"route": "传统机器学习", "model": model_name, "model_id": config.get("model_id"), "dataset": definition["name"], "dataset_id": config.get("dataset_id"), "feature_mode": selection.family.id, "feature_groups": list(selection.groups), "feature_count": selection.dimension, "feature_names": list(selection.names), "feature_spec": feature_spec, "channels": list(selection.channels), "class_ids": labels, "classes": classes, "best_params": search.best_params_, "split": split_description, "metrics": {"accuracy": float(accuracy_score(y[test], pred)), "macro_f1": float(f1_score(y[test], pred, average="macro", zero_division=0)), "weighted_f1": float(f1_score(y[test], pred, average="weighted", zero_division=0)), "recall": [float(value) for value in recall_score(y[test], pred, labels=np.arange(len(labels)), average=None, zero_division=0)], "confusion_matrix": cm.tolist(), "cv_macro_f1": float(search.best_score_), "n_train": int(len(train)), "n_test": int(len(test))}, "artifact_uri": str(artifact.resolve())}

def _channel_feature_positions(selection: FeatureSelection) -> dict[int, list[int]]:
    """Map each dataset channel to its positions inside the selected feature vector."""
    layout = selection.family.layout(selection.spec)
    positions: dict[int, list[int]] = {}
    for position, index in enumerate(selection.indices):
        channel = layout.slots[index].channel
        positions.setdefault(channel, []).append(position)
    return positions


def _named_channel_sets(spec, selection: FeatureSelection) -> list[dict[str, Any]]:
    """MCC5 channel candidates: all, all vibration, gearbox vibration, motor vibration."""
    positions = _channel_feature_positions(selection)
    available = [channel.index for channel in spec.channels if channel.index in positions]
    if not available:
        raise ValueError("所选特征与通道没有产生任何特征")

    def tokens(channel):
        return f"{channel.name} {channel.label} {channel.source_column}".casefold()

    candidates = [("全部通道", available)]
    vibration = [
        channel.index for channel in spec.channels
        if channel.index in positions and channel.role == ChannelRole.VIBRATION
    ]
    if vibration:
        candidates.append(("全部振动通道", vibration))
    gearbox = [
        channel.index for channel in spec.channels
        if channel.index in positions
        and any(token in tokens(channel) for token in ("gearbox", "齿轮箱", "减速器", "gear_"))
    ]
    if gearbox:
        candidates.append(("齿轮箱振动", gearbox))
    motor = [
        channel.index for channel in spec.channels
        if channel.index in positions
        and any(token in tokens(channel) for token in ("motor", "马达", "电机", "motor_"))
    ]
    if motor:
        candidates.append(("马达振动", motor))
    output: list[dict[str, Any]] = []
    seen: set[tuple[int, ...]] = set()
    for name, channels in candidates:
        key = tuple(sorted(channels))
        if key in seen:
            continue
        seen.add(key)
        output.append(
            {
                "name": name,
                "channels": list(channels),
                "positions": [position for channel in channels for position in positions[channel]],
            }
        )
    return output


def train_multilabel(
    config: dict[str, Any],
    artifact_dir: Path,
    progress: Callable[[int, str], None],
    cancel: threading.Event,
) -> dict:
    """Train the MCC5 multi-fault route: one binary classifier per fault.

    The single-label route above is untouched; this function only runs when the
    job explicitly asks for ``task_type = "multilabel"``.
    """
    import joblib

    definition, raw_rows, root = dataset_for_config(config)
    strategy = str(config.get("split_strategy") or "file_disjoint")
    rows, split_info = ml_labels.split_rows(raw_rows, strategy, int(config.get("seed", 0)))
    labels = sorted({row["cls"] for row in rows})
    if not labels:
        raise ValueError("数据集没有可训练的标签")
    universe = ml_labels.label_universe(rows)
    if not universe:
        raise ValueError("数据集没有故障标签，只有“正常”样本；复合故障训练至少需要一个故障标签")
    targets = ml_labels.indicator_matrix(rows, universe)
    train = np.asarray([index for index, row in enumerate(rows) if row["split"] == "train"], dtype=int)
    validation = np.asarray([index for index, row in enumerate(rows) if row["split"] == "val"], dtype=int)
    test = np.asarray([index for index, row in enumerate(rows) if row["split"] == "test"], dtype=int)
    if not len(train) or not len(validation) or not len(test):
        raise ValueError("复合故障切分后缺少训练、验证或测试样本；请增加来源文件或窗口")
    for position, token in enumerate(universe):
        column = targets[train, position]
        if column.min() == column.max():
            raise ValueError(
                f"标签“{ml_labels.display_name(token)}”在训练划分中只有一种状态；"
                "请提供同时包含该故障和不包含该故障的样本（或增加来源文件）"
            )

    spec = dataset_spec_from_config(config, channel_count=_channel_count_of(root, rows[0]["file"]))
    selection = resolve_selection(
        config.get("feature_mode") or "compound",
        spec,
        config.get("feature_groups"),
        config.get("channels"),
    )
    preprocessing = config.get("preprocessing", "dataset_default")
    cache = _feature_cache_path(
        str(config.get("dataset_version_id", definition["id"])),
        selection,
        preprocessing,
        rows,
    )
    matrix = _extract_full_matrix(selection, rows, root, preprocessing, cache, progress, cancel)
    if matrix.shape[1] != selection.dimension:
        raise RuntimeError("所选特征维度与数据集定义不一致")

    channel_sets = _named_channel_sets(spec, selection)
    requested = str(config.get("multi_model") or "random_forest").strip().lower()
    tune = bool(config.get("tune_thresholds", True))
    seed = int(config.get("seed", 0))
    cancellable = lambda: cancel.is_set()
    candidates: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None

    def score(kind: str, features: np.ndarray, models: dict[str, Any], channel_set: dict[str, Any], tuned: bool) -> None:
        nonlocal best
        probabilities_matrix = ml_labels.probabilities(models, features[validation], len(universe))
        thresholds = (
            ml_labels.tune_thresholds(targets[validation], probabilities_matrix)
            if tuned
            else ml_labels.default_thresholds(len(universe))
        )
        default_score = ml_labels.evaluate(
            targets[validation], probabilities_matrix, ml_labels.default_thresholds(len(universe)), universe
        )
        tuned_score = ml_labels.evaluate(targets[validation], probabilities_matrix, thresholds, universe)
        record = {
            "channel_set": channel_set["name"],
            "channels": channel_set["channels"],
            "model": kind,
            "model_name": ml_labels.MODEL_LABELS[kind],
            "validation_macro_f1_default": default_score["macro_f1"],
            "validation_macro_f1": tuned_score["macro_f1"],
            "thresholds": [float(value) for value in thresholds],
        }
        candidates.append(record)
        key = (tuned_score["macro_f1"], tuned_score["exact_match"], default_score["macro_f1"])
        if best is None or key > best["key"]:
            best = {
                "key": key,
                "kind": kind,
                "channel_set": channel_set,
                "models": models,
                "thresholds": thresholds,
                "record": record,
                "probabilities": probabilities_matrix,
            }

    if requested == "auto":
        progress(42, "比较通道、模型与阈值")
        for number, channel_set in enumerate(channel_sets, 1):
            if cancellable():
                raise RuntimeError("任务已取消")
            features = matrix[:, channel_set["positions"]]
            models = ml_labels.fit_models(
                ml_labels.CANDIDATE_MODELS, features, targets, train, seed=seed, n_estimators=120
            )
            for kind in (*ml_labels.CANDIDATE_MODELS, "fusion"):
                subset = models if kind == "fusion" else {kind: models[kind]}
                score(kind, features, subset, channel_set, tune)
            progress(42 + int(36 * number / max(len(channel_sets), 1)), f"已比较 {number}/{len(channel_sets)} 个通道方案")
    else:
        if requested not in ml_labels.CANDIDATE_MODELS:
            raise ValueError(f"未知的复合故障模型: {requested}")
        channel_set = channel_sets[0]
        features = matrix[:, channel_set["positions"]]
        progress(45, "拟合复合故障模型")
        models = ml_labels.fit_models([requested], features, targets, train, seed=seed, n_estimators=300)
        score(requested, features, models, channel_set, tune)

    assert best is not None
    if cancellable():
        raise RuntimeError("任务已取消")
    progress(85, "评估测试集")
    best_features = matrix[:, best["channel_set"]["positions"]]
    test_probabilities = ml_labels.probabilities(best["models"], best_features[test], len(universe))
    validation_probabilities = best["probabilities"]
    thresholds = np.asarray(best["thresholds"])
    test_tuned = ml_labels.evaluate(targets[test], test_probabilities, thresholds, universe)
    test_default = ml_labels.evaluate(
        targets[test], test_probabilities, ml_labels.default_thresholds(len(universe)), universe
    )
    validation_tuned = ml_labels.evaluate(targets[validation], validation_probabilities, thresholds, universe)
    validation_default = ml_labels.evaluate(
        targets[validation], validation_probabilities, ml_labels.default_thresholds(len(universe)), universe
    )
    metrics = {
        **test_tuned,
        "validation": validation_tuned,
        "default": test_default,
        "validation_default": validation_default,
        "validation_macro_f1": validation_tuned["macro_f1"],
        "validation_default_macro_f1": validation_default["macro_f1"],
        "default_macro_f1": test_default["macro_f1"],
        "default_exact_match": test_default["exact_match"],
        "thresholds": [float(value) for value in thresholds],
        "n_train": int(len(train)),
        "n_validation": int(len(validation)),
        "n_test": int(len(test)),
        "label_count": len(universe),
        "split_mode": split_info["mode"],
    }
    kind = best["kind"]
    model_name = (
        f"自动优化：{best['channel_set']['name']} · {ml_labels.MODEL_LABELS[kind]}"
        if requested == "auto"
        else f"{ml_labels.MODEL_LABELS[kind]}（多标签）"
    )
    label_names = [ml_labels.display_name(token) for token in universe]
    feature_spec = selection.to_metadata()
    artifact_dir.mkdir(parents=True, exist_ok=True)
    artifact = artifact_dir / "model.joblib"
    joblib.dump(
        {
            "task_type": "multilabel",
            "models": best["models"],
            "model_kind": kind,
            "channel_set": best["channel_set"]["name"],
            "feature_positions": list(best["channel_set"]["positions"]),
            "feature_spec": feature_spec,
            "preprocessing": preprocessing,
            "labels": list(universe),
            "label_names": label_names,
            "thresholds": [float(value) for value in thresholds],
        },
        artifact,
    )
    progress(100, "已完成")
    return {
        "route": "复合故障多标签",
        "task_type": "multilabel",
        "model": model_name,
        "model_id": requested,
        "dataset": definition["name"],
        "dataset_id": config.get("dataset_id"),
        "feature_mode": selection.family.id,
        "feature_groups": list(selection.groups),
        "feature_count": selection.dimension,
        "feature_names": list(selection.names),
        "feature_spec": feature_spec,
        "channels": list(selection.channels),
        "class_ids": list(universe),
        "classes": label_names,
        "labels": list(universe),
        "label_names": label_names,
        "thresholds": [float(value) for value in thresholds],
        "channel_set": best["channel_set"]["name"],
        "selected_channels": best["channel_set"]["channels"],
        "selection": best["record"],
        "candidate_models": candidates,
        "split": split_info["description"],
        "best_params": (
            {"channel_set": best["channel_set"]["name"], "model": kind}
            if requested == "auto"
            else None
        ),
        "metrics": metrics,
        "artifact_uri": str(artifact.resolve()),
    }


def train_cnn(config: dict[str, Any], artifact_dir: Path, progress: Callable[[int, str], None], cancel: threading.Event) -> dict:
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
    import torch
    from app.ml import wavelet
    definition, raw_rows, root = dataset_for_config(config)
    rows = split_rows(raw_rows, config.get("split_strategy", "file_temporal"), int(config.get("seed", 0)))
    labels = sorted({row["cls"] for row in rows})
    selected = []
    for label in labels:
        for split in ("train", "test"):
            candidates = [i for i, row in enumerate(rows) if row["cls"] == label and row["split"] == split]
            quota = max(1, min(len(candidates), int(config.get("sample_limit", 1200)) // max(2 * len(labels), 1)))
            selected.extend(candidates[:quota])
    selected = sorted(set(selected))
    if not selected or len(labels) < 2:
        raise ValueError("CNN 训练至少需要两个类别和可用样本")
    lengths = {int(row["length"]) for row in rows}
    if len(lengths) != 1:
        raise ValueError("CNN 训练要求所有片段长度一致，请重新切分数据集")
    spec = dataset_spec_from_config(config, channel_count=_channel_count_of(root, rows[0]["file"]))
    channels = resolve_channels(spec, config.get("channels"))
    window_length = lengths.pop()
    preprocessing = config.get("preprocessing", "dataset_default")
    raw = np.zeros((len(selected), window_length, spec.channel_count), dtype=np.float32)
    y = np.zeros(len(selected), dtype=np.int64)
    for pos, index in enumerate(selected):
        row = rows[index]
        signal = np.load(signal_path(root, row["file"]), mmap_mode="r")
        if signal.ndim != 2 or signal.shape[1] != spec.channel_count:
            actual = signal.shape[1] if signal.ndim == 2 else 1
            raise ValueError(
                f"信号文件 {row['file']} 有 {actual} 个通道，但数据集定义为 {spec.channel_count} 个"
            )
        raw[pos] = preprocess_segment(signal[int(row["start"]):int(row["start"]) + int(row["length"])], preprocessing)
        y[pos] = labels.index(row["cls"])
    progress(28, "生成 CWT 尺度图")
    scales, _ = wavelet.make_scales(spec.sample_rate_hz, spec.band_limit_hz)
    S = np.zeros((len(raw), len(channels), wavelet.N_SCALES, wavelet.T_BINS), dtype=np.float32)
    for i, segment in enumerate(raw):
        if cancel.is_set():
            raise RuntimeError("任务已取消")
        for j, channel in enumerate(channels):
            S[i, j] = wavelet.scalogram(segment[:, channel].astype(np.float64), scales, spec.sample_rate_hz)
        if i % max(1, len(raw) // 8) == 0:
            progress(28 + int(28 * i / max(len(raw), 1)), f"生成尺度图 {i + 1}/{len(raw)}")
    train_idx = np.array([i for i, index in enumerate(selected) if rows[index]["split"] == "train"], dtype=int)
    test_idx = np.array([i for i, index in enumerate(selected) if rows[index]["split"] == "test"], dtype=int)
    if len(train_idx) == 0 or len(test_idx) == 0:
        raise ValueError("时间切分后缺少训练集或测试集")
    mu = S[train_idx].mean(axis=(0, 2, 3), keepdims=True)
    sd = S[train_idx].std(axis=(0, 2, 3), keepdims=True)
    sd = np.where(sd > 1e-6, sd, 1.0)
    S = (S - mu) / sd
    torch.manual_seed(int(config.get("seed", 0)))
    model = wavelet.SmallCNN(len(channels), len(labels)).to(wavelet.DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loader = wavelet.make_loader(S, y, train_idx, int(config.get("batch_size", 64)), True, int(config.get("seed", 0)))
    history = []
    for epoch in range(1, int(config.get("epochs", 8)) + 1):
        model.train(); total = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(wavelet.DEVICE), yb.to(wavelet.DEVICE); optimizer.zero_grad(); loss = torch.nn.functional.cross_entropy(model(xb), yb, label_smoothing=0.05); loss.backward(); optimizer.step(); total += float(loss.item()) * xb.size(0)
        pred_epoch = wavelet.predict(model, S, test_idx); score = float(f1_score(y[test_idx], pred_epoch, average="macro", zero_division=0)); history.append({"epoch": epoch, "train_loss": total / max(len(train_idx), 1), "test_macro_f1": score}); progress(58 + int(34 * epoch / max(int(config.get("epochs", 8)), 1)), f"CNN 训练 {epoch}/{config.get('epochs', 8)}")
    pred = wavelet.predict(model, S, test_idx)
    cm = confusion_matrix(y[test_idx], pred, labels=np.arange(len(labels)))
    artifact_dir.mkdir(parents=True, exist_ok=True)
    artifact = artifact_dir / "model.pt"
    feature_spec = {**spec.to_metadata(), "family": WAVELET_FEATURE_MODE, "groups": [], "channels": list(channels), "feature_count": len(channels)}
    torch.save({"state_dict": model.state_dict(), "channels": list(channels), "classes": labels, "mean": mu, "std": sd, "feature_spec": feature_spec, "preprocessing": preprocessing}, artifact)
    class_labels = definition.get("class_labels", CLASS_CN.get(definition.get("subset", ""), {}))
    split_description = "文件内按时间 60% 训练 / 10% 空隙 / 30% 测试；分层采样" if config.get("split_strategy", "file_temporal") == "file_temporal" else "按文件分组随机切分；分层采样"
    return {"route": "小波 CWT + CNN", "model": WAVELET_FEATURE_LABEL, "model_id": "cnn_wavelet", "dataset": definition["name"], "dataset_id": config.get("dataset_id"), "feature_mode": WAVELET_FEATURE_MODE, "feature_groups": [f"CWT {wavelet.F_LO:g}–{spec.band_limit_hz:g} Hz"], "feature_count": len(channels), "feature_spec": feature_spec, "channels": list(channels), "class_ids": labels, "classes": [class_labels.get(label, label) for label in labels], "history": history, "split": split_description, "metrics": {"accuracy": float(accuracy_score(y[test_idx], pred)), "macro_f1": float(f1_score(y[test_idx], pred, average="macro", zero_division=0)), "weighted_f1": float(f1_score(y[test_idx], pred, average="weighted", zero_division=0)), "recall": [float(value) for value in recall_score(y[test_idx], pred, labels=np.arange(len(labels)), average=None, zero_division=0)], "confusion_matrix": cm.tolist(), "n_train": int(len(train_idx)), "n_test": int(len(test_idx))}, "artifact_uri": str(artifact.resolve())}
