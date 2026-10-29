from __future__ import annotations

import csv
import random
import threading
from pathlib import Path
from typing import Any, Callable
from urllib.parse import unquote, urlparse

import numpy as np

from app.config import settings
from app.ml.features import CLASS_CN, DATASETS, SUB_LABEL, COND_LABEL, build_feature_names, seg_features
from app.ml.features_ext import feature_names as rich_feature_names, window_features

CHANNELS = ["Ch1 电机振动", "Ch2 行星齿轮箱 x", "Ch3 行星齿轮箱 y", "Ch4 行星齿轮箱 z", "Ch5 电机扭矩", "Ch6 减速器 x", "Ch7 减速器 y", "Ch8 减速器 z"]
MODEL_DEFS = [
    {"id": "random_forest", "name": "随机森林", "kind": "ml"},
    {"id": "svm_rbf", "name": "SVM (RBF)", "kind": "ml"},
    {"id": "knn", "name": "KNN", "kind": "ml"},
    {"id": "logistic", "name": "逻辑回归", "kind": "ml"},
    {"id": "histgb", "name": "梯度提升 (HistGB)", "kind": "ml"},
    {"id": "cnn_wavelet", "name": "小波 CWT + CNN", "kind": "cnn"},
]
FEATURE_MODES = [
    {"id": "compact", "name": "实验选择特征（17 维）", "groups": ["channel_std", "impulse", "spectrum"]},
    {"id": "rich", "name": "完整手工特征（202 维）", "groups": ["time", "frequency", "envelope"]},
]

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
        root = Path(unquote(urlparse(source_uri).path)) if str(source_uri).startswith("file:") else Path(source_uri)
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

def generic_feature_names(channel_count: int) -> list[str]:
    return [f"{prefix}_ch_{channel}" for channel in range(channel_count) for prefix in ("mean", "std", "rms", "kurtosis", "crest", "dom_freq", "spec_entropy")]

def generic_features(segment: np.ndarray, sample_rate: float) -> np.ndarray:
    values: list[float] = []
    for channel in range(segment.shape[1]):
        x = np.asarray(segment[:, channel], dtype=np.float64)
        centered = x - x.mean()
        variance = float((centered * centered).mean())
        rms = float(np.sqrt((x * x).mean()))
        kurtosis = float((centered ** 4).mean() / max(variance * variance, 1e-30) - 3.0)
        crest = float(np.abs(x).max() / rms) if rms > 0 else 0.0
        spectrum = np.abs(np.fft.rfft(centered * np.hanning(x.size))) ** 2
        frequencies = np.fft.rfftfreq(x.size, 1 / max(sample_rate, 1.0))
        probability = spectrum / max(float(spectrum.sum()), 1e-30)
        nonzero = probability[probability > 0]
        values.extend([float(x.mean()), float(centered.std()), rms, kurtosis, crest, float(frequencies[int(np.argmax(spectrum))]), float(-(nonzero * np.log(nonzero)).sum())])
    return np.asarray(values, dtype=np.float64)


def preprocess_segment(segment: np.ndarray, mode: str = "dataset_default") -> np.ndarray:
    """Apply the preprocessing choices exposed by the workflow builder."""
    if mode == "dataset_default":
        return segment
    values = np.asarray(segment, dtype=np.float32)
    if mode == "detrend_zscore":
        t = np.linspace(-1.0, 1.0, values.shape[0], dtype=np.float32)[:, None]
        centered_t = t - t.mean(axis=0)
        centered_x = values - values.mean(axis=0, keepdims=True)
        slope = (centered_t * centered_x).sum(axis=0, keepdims=True) / max((centered_t * centered_t).sum(), 1e-8)
        values = centered_x - centered_t * slope
    elif mode != "zscore":
        raise ValueError(f"不支持的预处理方式: {mode}")
    mean = values.mean(axis=0, keepdims=True)
    std = values.std(axis=0, keepdims=True)
    return (values - mean) / np.where(std > 1e-6, std, 1.0)

def select_features(matrix, names, mode, groups, channels):
    if mode == "compact":
        if len(names) != 17:
            selected_channels = set(int(channel) for channel in channels) if channels else None
            indices = [index for index, name in enumerate(names) if selected_channels is None or int(name.rsplit("_", 1)[-1]) in selected_channels]
            return matrix[:, indices], [names[index] for index in indices]
        indices = []
        selected_channels = set(int(channel) for channel in channels) if channels else set(range(8))
        if "channel_std" in groups: indices += [channel for channel in range(8) if channel in selected_channels]
        if "impulse" in groups:
            if 0 in selected_channels: indices += [8, 9]
            if 5 in selected_channels: indices += [10, 11]
        if "spectrum" in groups and 5 in selected_channels: indices += list(range(12, 17))
        return matrix[:, indices], [names[i] for i in indices]
    prefixes = {"time": ("mean_", "std_", "rms_", "skew_", "kurtosis_", "peak_", "p2p_", "crest_", "impulse_", "clearance_", "shape_", "zcr_", "entropy_"), "frequency": ("dom_freq_", "spec_centroid_", "spec_spread_", "spec_entropy_", "band_"), "envelope": ("env_",)}
    short = ["Ch1电机", "Ch2行星x", "Ch3行星y", "Ch4行星z", "Ch5扭矩", "Ch6减速x", "Ch7减速y", "Ch8减速z"]
    wanted = {short[i] for i in channels} if channels else set(short)
    indices = [i for i, name in enumerate(names) if any(name.startswith(prefix) for group in groups for prefix in prefixes.get(group, ())) and any(name.endswith(channel) for channel in wanted)]
    if not indices:
        return matrix, names
    return matrix[:, indices], [names[i] for i in indices]

def train_ml(config: dict[str, Any], artifact_dir: Path, progress: Callable[[int, str], None], cancel: threading.Event) -> dict:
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
    mode = config.get("feature_mode", "compact")
    first_signal = np.load(signal_path(root, rows[0]["file"]), mmap_mode="r")
    channel_count = int(first_signal.shape[1]) if first_signal.ndim > 1 else 1
    overview = (config.get("dataset_manifest") or {}).get("overview", {})
    manifest_format = (config.get("dataset_manifest") or {}).get("format")
    channel_descriptions = overview.get("channels") or []
    source_names = [item.get("source_column") if isinstance(item, dict) else str(item) for item in channel_descriptions]
    legacy_layout = manifest_format == "a6_dataset_clean" or (channel_count == 8 and not source_names)
    generic = not legacy_layout
    names = generic_feature_names(channel_count) if generic else (build_feature_names() if mode == "compact" else rich_feature_names())
    preprocessing = config.get("preprocessing", "dataset_default")
    cache_key = config.get("dataset_version_id", definition["id"])
    cache = settings.data_root / "cache" / f"{cache_key}_{mode}_{preprocessing}.npy"
    cache.parent.mkdir(parents=True, exist_ok=True)
    if cache.exists() and np.load(cache, mmap_mode="r").shape[0] == len(rows):
        matrix = np.load(cache)
        progress(25, "读取特征缓存")
    else:
        matrix = np.zeros((len(rows), len(names)), dtype=np.float32)
        grouped: dict[str, list] = {}
        for index, row in enumerate(rows): grouped.setdefault(row["file"], []).append((index, row))
        for number, (filename, values) in enumerate(sorted(grouped.items()), 1):
            if cancel.is_set(): raise RuntimeError("任务已取消")
            signal = np.load(signal_path(root, filename), mmap_mode="r")
            for index, row in values:
                segment = preprocess_segment(np.asarray(signal[int(row["start"]): int(row["start"]) + int(row["length"])]), preprocessing)
                sample_rate = float(row.get("sample_rate_hz") or config.get("sample_rate_hz") or 5120)
                matrix[index] = generic_features(segment, sample_rate) if generic else (seg_features(segment, sample_rate) if mode == "compact" else window_features(segment, sample_rate))
            progress(8 + int(17 * number / max(len(grouped), 1)), f"构造{mode}特征")
        np.save(cache, matrix)
    labels = sorted({row["cls"] for row in rows})
    y = np.array([labels.index(row["cls"]) for row in rows])
    matrix, names = select_features(matrix, names, mode, config.get("feature_groups", []), config.get("channels", []))
    if matrix.shape[1] == 0:
        raise ValueError("当前特征组合没有选中任何特征")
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
    if cancel.is_set(): raise RuntimeError("任务已取消")
    pred = search.best_estimator_.predict(matrix[test])
    artifact_dir.mkdir(parents=True, exist_ok=True)
    artifact = artifact_dir / "model.joblib"
    joblib.dump(search.best_estimator_, artifact)
    cm = confusion_matrix(y[test], pred, labels=np.arange(len(labels)))
    progress(100, "已完成")
    class_labels = definition.get("class_labels", CLASS_CN.get(definition.get("subset", ""), {}))
    model_name = next((item["name"] for item in MODEL_DEFS if item["id"] == config.get("model_id")), config.get("model_id"))
    split_description = "文件内按时间 60% 训练 / 10% 空隙 / 30% 测试；训练部分内 5 折" if config.get("split_strategy", "file_temporal") == "file_temporal" else "按文件分组随机切分；训练部分内 5 折"
    return {"route": "传统机器学习", "model": model_name, "model_id": config.get("model_id"), "dataset": definition["name"], "dataset_id": config.get("dataset_id"), "feature_mode": mode, "feature_groups": config.get("feature_groups", []), "feature_count": int(matrix.shape[1]), "feature_names": names[:40], "class_ids": labels, "classes": [class_labels.get(label, label) for label in labels], "best_params": search.best_params_, "split": split_description, "metrics": {"accuracy": float(accuracy_score(y[test], pred)), "macro_f1": float(f1_score(y[test], pred, average="macro", zero_division=0)), "weighted_f1": float(f1_score(y[test], pred, average="weighted", zero_division=0)), "recall": [float(value) for value in recall_score(y[test], pred, labels=np.arange(len(labels)), average=None, zero_division=0)], "confusion_matrix": cm.tolist(), "cv_macro_f1": float(search.best_score_), "n_train": int(len(train)), "n_test": int(len(test))}, "artifact_uri": str(artifact.resolve())}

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
    if not selected or len(labels) < 2: raise ValueError("CNN 训练至少需要两个类别和可用样本")
    first_signal = np.load(signal_path(root, rows[0]["file"]), mmap_mode="r")
    channel_count = int(first_signal.shape[1]) if first_signal.ndim > 1 else 1
    channels = [int(channel) for channel in (config.get("channels") or list(range(channel_count)))]
    if any(channel < 0 or channel >= channel_count for channel in channels):
        raise ValueError(f"选择的通道超出数据集范围（共 {channel_count} 个通道）")
    if not channels:
        channels = list(range(channel_count))
    raw = np.zeros((len(selected), int(rows[0]["length"]), channel_count), dtype=np.float32)
    y = np.zeros(len(selected), dtype=np.int64)
    for pos, index in enumerate(selected):
        row = rows[index]
        signal = np.load(signal_path(root, row["file"]), mmap_mode="r")
        raw[pos] = preprocess_segment(signal[int(row["start"]):int(row["start"]) + int(row["length"])], config.get("preprocessing", "dataset_default"))
        y[pos] = labels.index(row["cls"])
    progress(28, "生成 CWT 尺度图")
    scales, _ = wavelet.make_scales()
    S = np.zeros((len(raw), len(channels), wavelet.N_SCALES, wavelet.T_BINS), dtype=np.float32)
    for i, segment in enumerate(raw):
        if cancel.is_set(): raise RuntimeError("任务已取消")
        for j, channel in enumerate(channels): S[i, j] = wavelet.scalogram(segment[:, channel].astype(np.float64), scales)
        if i % max(1, len(raw) // 8) == 0: progress(28 + int(28 * i / max(len(raw), 1)), f"生成尺度图 {i + 1}/{len(raw)}")
    train_idx = np.array([i for i, index in enumerate(selected) if rows[index]["split"] == "train"], dtype=int)
    test_idx = np.array([i for i, index in enumerate(selected) if rows[index]["split"] == "test"], dtype=int)
    if len(train_idx) == 0 or len(test_idx) == 0: raise ValueError("时间切分后缺少训练集或测试集")
    mu = S[train_idx].mean(axis=(0, 2, 3), keepdims=True); sd = S[train_idx].std(axis=(0, 2, 3), keepdims=True); sd = np.where(sd > 1e-6, sd, 1.0); S = (S - mu) / sd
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
    pred = wavelet.predict(model, S, test_idx); cm = confusion_matrix(y[test_idx], pred, labels=np.arange(len(labels))); artifact_dir.mkdir(parents=True, exist_ok=True); artifact = artifact_dir / "model.pt"; torch.save({"state_dict": model.state_dict(), "channels": channels, "classes": labels, "mean": mu, "std": sd}, artifact)
    class_labels = definition.get("class_labels", CLASS_CN.get(definition.get("subset", ""), {}))
    split_description = "文件内按时间 60% 训练 / 10% 空隙 / 30% 测试；分层采样" if config.get("split_strategy", "file_temporal") == "file_temporal" else "按文件分组随机切分；分层采样"
    return {"route": "小波 CWT + CNN", "model": "小波 CWT + CNN", "model_id": "cnn_wavelet", "dataset": definition["name"], "dataset_id": config.get("dataset_id"), "feature_mode": "wavelet", "feature_groups": ["CWT 15–2000 Hz"], "feature_count": len(channels), "channels": channels, "class_ids": labels, "classes": [class_labels.get(label, label) for label in labels], "history": history, "split": split_description, "metrics": {"accuracy": float(accuracy_score(y[test_idx], pred)), "macro_f1": float(f1_score(y[test_idx], pred, average="macro", zero_division=0)), "weighted_f1": float(f1_score(y[test_idx], pred, average="weighted", zero_division=0)), "recall": [float(value) for value in recall_score(y[test_idx], pred, labels=np.arange(len(labels)), average=None, zero_division=0)], "confusion_matrix": cm.tolist(), "n_train": int(len(train_idx)), "n_test": int(len(test_idx))}, "artifact_uri": str(artifact.resolve())}
