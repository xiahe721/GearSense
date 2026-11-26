"""Version-2 CWT + CNN training route."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable

import numpy as np

from app.ml.data import signal_path
from app.ml.plan_resolver import ResolvedPlan
from app.ml.preprocessing_chain import apply_window
from app.config import settings
from app.ml.scalogram import ScalogramConfig, build_cnn, make_scales, scalogram, scalogram_batch_ptwt, scalogram_engine
from app.storage.uri import path_from_uri


def train_cnn_v2(resolved: ResolvedPlan, artifact_dir: Path, progress: Callable[[int, str], None], cancel: threading.Event) -> dict:
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    assert resolved.scalogram is not None
    scalogram_config = ScalogramConfig(
        wavelet=str(resolved.scalogram.get("wavelet") or "cmor1.5-1.0"),
        n_scales=int(resolved.scalogram.get("n_scales") or 40),
        f_lo_hz=float(resolved.scalogram.get("f_lo_hz") or 15),
        f_hi_hz=float(resolved.scalogram.get("f_hi_hz") or resolved.spec.band_limit_hz),
        t_bins=int(resolved.scalogram.get("t_bins") or 128),
        engine=str(resolved.scalogram.get("engine") or "auto"),
    )
    channels = [int(value) for value in resolved.scalogram.get("channels") or []]
    labels = sorted({str(row.get("cls")) for row in resolved.rows})
    if len(labels) < 2:
        raise ValueError("CNN 训练至少需要两个类别")
    root = path_from_uri(resolved.snapshot.source_uri)
    raw = np.zeros((len(resolved.rows), resolved.spec.window, len(channels)), dtype=np.float32)
    y = np.zeros(len(resolved.rows), dtype=np.int64)
    groups: dict[str, list[tuple[int, dict]]] = {}
    for index, row in enumerate(resolved.rows):
        groups.setdefault(str(row.get("file") or ""), []).append((index, row))
    for filename, values in sorted(groups.items()):
        if cancel.is_set():
            raise RuntimeError("任务已取消")
        signal = np.load(signal_path(root, filename), mmap_mode="r")
        for index, row in values:
            segment = np.asarray(signal[int(row.get("start") or 0) : int(row.get("start") or 0) + int(row.get("length") or 0)], dtype=np.float64)
            result = apply_window(segment, resolved.spec.sample_rate_hz, resolved.preprocessing, meta={"file": filename, "sample_rate_hz": resolved.spec.sample_rate_hz})
            if result.values.shape[0] != resolved.spec.window:
                raise ValueError("尺度图路线要求所有窗口长度一致")
            raw[index] = result.values[:, channels]
            y[index] = labels.index(str(row.get("cls")))
    progress(28, "生成 CWT 尺度图")
    scales, _ = make_scales(scalogram_config, resolved.spec.sample_rate_hz)
    engine = scalogram_engine(scalogram_config)
    images = np.zeros((len(raw), len(channels), scalogram_config.n_scales, scalogram_config.t_bins), dtype=np.float32)

    def render(indices: list[int]) -> int:
        for index in indices:
            segment = raw[index]
            for position, channel in enumerate(range(segment.shape[1])):
                images[index, position] = scalogram(
                    segment[:, channel], scalogram_config, resolved.spec.sample_rate_hz, scales
                )
        return len(indices)

    if engine == "ptwt":
        def batch_progress(done: int, total: int) -> None:
            windows_done = min(len(raw), done // max(len(channels), 1))
            progress(
                28 + int(28 * done / max(total, 1)),
                f"生成尺度图 {windows_done}/{len(raw)} · ptwt",
            )

        images = scalogram_batch_ptwt(
            raw,
            scalogram_config,
            resolved.spec.sample_rate_hz,
            scales,
            device=settings.scalogram_device,
            chunk=settings.scalogram_batch_rows,
            progress=batch_progress,
            cancel=cancel.is_set,
        )
    else:
        workers = min(max(1, int(settings.scalogram_workers)), max(1, len(raw)))
        if workers == 1:
            render(list(range(len(raw))))
            progress(28 + 28, f"生成尺度图 {len(raw)}/{len(raw)}")
        else:
            chunk = max(1, min(64, len(raw) // (workers * 8) or 1))
            chunks = [
                list(range(start, min(start + chunk, len(raw))))
                for start in range(0, len(raw), chunk)
            ]
            completed = 0
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(render, part) for part in chunks]
                for future in as_completed(futures):
                    if cancel.is_set():
                        raise RuntimeError("任务已取消")
                    completed += int(future.result())
                    progress(
                        28 + int(28 * completed / max(len(raw), 1)),
                        f"生成尺度图 {completed}/{len(raw)}",
                    )
    train_idx = np.array([i for i, row in enumerate(resolved.rows) if row.get("split") == "train"], dtype=int)
    validation_idx = np.array([i for i, row in enumerate(resolved.rows) if row.get("split") == "validation"], dtype=int)
    test_idx = np.array([i for i, row in enumerate(resolved.rows) if row.get("split") == "test"], dtype=int)
    if not len(train_idx):
        raise ValueError("切分后缺少训练集")
    mean = images[train_idx].mean(axis=(0, 2, 3), keepdims=True)
    std = images[train_idx].std(axis=(0, 2, 3), keepdims=True)
    images = (images - mean) / np.where(std > 1e-6, std, 1.0)
    torch.manual_seed(int(resolved.plan.seed))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    params = resolved.model_params
    model = build_cnn(len(channels), len(labels), int(params.get("depth", 3)), int(params.get("base_channels", 32)), float(params.get("dropout", 0.3))).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(params.get("learning_rate", 0.001)), weight_decay=1e-4)
    scheduler = None
    if params.get("scheduler") == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, int(params.get("epochs", 20))))
    batch = int(params.get("batch_size", 64))
    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(images[train_idx]), torch.from_numpy(y[train_idx])),
        batch_size=batch,
        shuffle=True,
        num_workers=0,
        generator=torch.Generator().manual_seed(int(resolved.plan.seed)),
    )
    history = []
    best_state = None
    best_score = -1.0
    patience = int(params.get("patience", 5))
    stale = 0
    for epoch in range(1, int(params.get("epochs", 20)) + 1):
        model.train()
        total = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = torch.nn.functional.cross_entropy(model(xb), yb, label_smoothing=0.05)
            loss.backward()
            optimizer.step()
            total += float(loss.item()) * xb.size(0)
        if scheduler is not None:
            scheduler.step()
        model.eval()
        with torch.no_grad():
            validation_predictions = []
            for start in range(0, len(validation_idx), 256):
                batch_idx = validation_idx[start : start + 256]
                validation_predictions.extend(model(torch.from_numpy(images[batch_idx]).to(device)).argmax(1).cpu().tolist())
        score = float(f1_score(y[validation_idx], validation_predictions, average="macro", zero_division=0)) if len(validation_idx) else 0.0
        history.append({"epoch": epoch, "train_loss": total / max(len(train_idx), 1), "validation_macro_f1": score})
        if score > best_score:
            best_score = score
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if params.get("early_stop", True) and stale >= patience:
                break
        progress(58 + int(34 * epoch / max(int(params.get("epochs", 20)), 1)), f"CNN 训练 {epoch}")
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    predictions = []
    with torch.no_grad():
        for start in range(0, len(test_idx), 256):
            batch_idx = test_idx[start : start + 256]
            predictions.extend(model(torch.from_numpy(images[batch_idx]).to(device)).argmax(1).cpu().tolist() if len(batch_idx) else [])
    cm = confusion_matrix(y[test_idx], predictions, labels=np.arange(len(labels))) if len(test_idx) else np.zeros((len(labels), len(labels)))
    artifact_dir.mkdir(parents=True, exist_ok=True)
    artifact = artifact_dir / "model.pt"
    feature_spec = {
        "family": "scalogram",
        "groups": [],
        "channels": channels,
        "feature_count": len(channels),
        "window": resolved.spec.window,
        "sample_rate_hz": resolved.spec.sample_rate_hz,
        "band_limit_hz": resolved.spec.band_limit_hz,
        "channel_details": [channel.to_metadata() for channel in resolved.spec.channels],
        "scalogram": {
            "engine": engine,
            "wavelet": scalogram_config.wavelet,
            "n_scales": scalogram_config.n_scales,
            "f_lo_hz": scalogram_config.f_lo_hz,
            "f_hi_hz": scalogram_config.f_hi_hz,
            "t_bins": scalogram_config.t_bins,
        },
    }
    torch.save(
        {
            "state_dict": model.state_dict(),
            "channels": channels,
            "classes": labels,
            "class_names": [resolved.snapshot.class_labels.get(label, label) for label in labels],
            "mean": mean,
            "std": std,
            "feature_spec": feature_spec,
            "preprocessing": [step["op"] for step in resolved.preprocessing],
            "preprocessing_chain": resolved.preprocessing,
            "plan": resolved.plan.model_dump(),
            "scalogram": feature_spec["scalogram"],
            "cnn_config": {
                "depth": int(params.get("depth", 3)),
                "base_channels": int(params.get("base_channels", 32)),
                "dropout": float(params.get("dropout", 0.3)),
            },
            "seed": resolved.plan.seed,
        },
        artifact,
    )
    progress(100, "已完成")
    return {
        "route": "小波 CWT + CNN",
        "task_type": "single",
        "model": "小波 CWT + CNN",
        "model_id": "cnn_wavelet",
        "dataset": resolved.snapshot.name,
        "dataset_id": resolved.snapshot.dataset_id,
        "feature_mode": "scalogram",
        "feature_groups": [f"CWT {scalogram_config.f_lo_hz:g}–{scalogram_config.f_hi_hz:g} Hz"],
        "feature_count": len(channels),
        "feature_spec": feature_spec,
        "channels": channels,
        "class_ids": labels,
        "classes": [resolved.snapshot.class_labels.get(label, label) for label in labels],
        "history": history,
        "split": resolved.split.description,
        "metrics": {
            "accuracy": float(accuracy_score(y[test_idx], predictions)) if len(test_idx) else 0.0,
            "macro_f1": float(f1_score(y[test_idx], predictions, average="macro", zero_division=0)) if len(test_idx) else 0.0,
            "weighted_f1": float(f1_score(y[test_idx], predictions, average="weighted", zero_division=0)) if len(test_idx) else 0.0,
            "recall": [float(value) for value in recall_score(y[test_idx], predictions, labels=np.arange(len(labels)), average=None, zero_division=0)] if len(test_idx) else [],
            "confusion_matrix": cm.tolist(),
            "n_train": int(len(train_idx)),
            "n_validation": int(len(validation_idx)),
            "n_test": int(len(test_idx)),
        },
        "plan": resolved.plan.model_dump(),
        "artifact_uri": str(artifact.resolve()),
    }


__all__ = ["train_cnn_v2"]
