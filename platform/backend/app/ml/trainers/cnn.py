"""Wavelet CWT scalograms feeding a small CNN."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Callable

import numpy as np

from app.ml import wavelet
from app.ml.data import channel_count, dataset_for_config, signal_path, split_rows
from app.ml.dataset_spec import dataset_spec_from_config
from app.ml.feature_registry import WAVELET_FEATURE_LABEL, WAVELET_FEATURE_MODE, resolve_channels
from app.ml.features import CLASS_CN
from app.ml.preprocessing import preprocess_segment


def train_cnn(
    config: dict[str, Any],
    artifact_dir: Path,
    progress: Callable[[int, str], None],
    cancel: threading.Event,
) -> dict:
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
    import torch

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
    spec = dataset_spec_from_config(config, channel_count=channel_count(root, rows[0]["file"]))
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
    epochs = int(config.get("epochs", 8))
    for epoch in range(1, epochs + 1):
        model.train(); total = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(wavelet.DEVICE), yb.to(wavelet.DEVICE); optimizer.zero_grad(); loss = torch.nn.functional.cross_entropy(model(xb), yb, label_smoothing=0.05); loss.backward(); optimizer.step(); total += float(loss.item()) * xb.size(0)
        pred_epoch = wavelet.predict(model, S, test_idx); score = float(f1_score(y[test_idx], pred_epoch, average="macro", zero_division=0)); history.append({"epoch": epoch, "train_loss": total / max(len(train_idx), 1), "test_macro_f1": score}); progress(58 + int(34 * epoch / max(epochs, 1)), f"CNN 训练 {epoch}/{epochs}")
    pred = wavelet.predict(model, S, test_idx)
    cm = confusion_matrix(y[test_idx], pred, labels=np.arange(len(labels)))
    artifact_dir.mkdir(parents=True, exist_ok=True)
    artifact = artifact_dir / "model.pt"
    feature_spec = {**spec.to_metadata(), "family": WAVELET_FEATURE_MODE, "groups": [], "channels": list(channels), "feature_count": len(channels)}
    torch.save({"state_dict": model.state_dict(), "channels": list(channels), "classes": labels, "mean": mu, "std": sd, "feature_spec": feature_spec, "preprocessing": preprocessing}, artifact)
    class_labels = definition.get("class_labels", CLASS_CN.get(definition.get("subset", ""), {}))
    split_description = "文件内按时间 60% 训练 / 10% 空隙 / 30% 测试；分层采样" if config.get("split_strategy", "file_temporal") == "file_temporal" else "按文件分组随机切分；分层采样"
    return {"route": "小波 CWT + CNN", "model": WAVELET_FEATURE_LABEL, "model_id": "cnn_wavelet", "dataset": definition["name"], "dataset_id": config.get("dataset_id"), "feature_mode": WAVELET_FEATURE_MODE, "feature_groups": [f"CWT {wavelet.F_LO:g}–{spec.band_limit_hz:g} Hz"], "feature_count": len(channels), "feature_spec": feature_spec, "channels": list(channels), "class_ids": labels, "classes": [class_labels.get(label, label) for label in labels], "history": history, "split": split_description, "metrics": {"accuracy": float(accuracy_score(y[test_idx], pred)), "macro_f1": float(f1_score(y[test_idx], pred, average="macro", zero_division=0)), "weighted_f1": float(f1_score(y[test_idx], pred, average="weighted", zero_division=0)), "recall": [float(value) for value in recall_score(y[test_idx], pred, labels=np.arange(len(labels)), average=None, zero_division=0)], "confusion_matrix": cm.tolist(), "n_train": int(len(train_idx)), "n_test": int(len(test_idx))}, "artifact_uri": str(artifact.resolve())}