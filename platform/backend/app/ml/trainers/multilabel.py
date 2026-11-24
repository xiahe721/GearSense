"""Multi-label compound faults: one binary classifier per label."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Callable

import numpy as np

from app.ml import multilabel as ml_labels
from app.ml.data import dataset_for_config
from app.ml.dataset_spec import ChannelRole
from app.ml.feature_registry import FeatureSelection
from app.ml.pipeline import prepare_features


def _channel_feature_positions(selection: FeatureSelection) -> dict[int, list[int]]:
    """Map each dataset channel to its positions inside the selected feature vector."""
    layout = selection.family.layout(selection.spec)
    positions: dict[int, list[int]] = {}
    for position, index in enumerate(selection.indices):
        channel = layout.slots[index].channel
        positions.setdefault(channel, []).append(position)
    return positions


def _named_channel_sets(spec, selection: FeatureSelection) -> list[dict[str, Any]]:
    """Channel candidates under test: all, all vibration, gearbox and motor vibration."""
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
    """Train the MCC5 multi-fault route: one binary classifier per fault."""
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
    validation = np.asarray([index for index, row in enumerate(rows) if row["split"] == "validation"], dtype=int)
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

    spec, selection, matrix = prepare_features(
        config, definition, rows, root, progress, cancel, default_mode="compound"
    )
    if matrix.shape[1] != selection.dimension:
        raise RuntimeError("所选特征维度与数据集定义不一致")
    preprocessing = str(config.get("preprocessing", "dataset_default"))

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
    model_title = (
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
        "model": model_title,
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