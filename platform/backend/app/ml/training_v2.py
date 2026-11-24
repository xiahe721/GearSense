"""Version-2 training routes: resolved plan in, artifact and result out."""

from __future__ import annotations

import threading
import uuid
from pathlib import Path
from typing import Any, Callable

import numpy as np

from app.contracts import DatasetSnapshot, PlanV2
from app.ml.data import signal_path
from app.ml.inference import window_slices
from app.ml.model_catalog import model_label
from app.ml.plan_resolver import ResolvedPlan, resolve_plan
from app.ml.preprocessing_chain import apply_window, trim_samples
from app.storage.uri import path_from_uri


def _progress(progress: Callable[[int, str], None], cancel: threading.Event, value: int, stage: str) -> None:
    if cancel.is_set():
        raise RuntimeError("任务已取消")
    progress(value, stage)


def _trim_step(plan: PlanV2) -> dict[str, Any] | None:
    for step in plan.preprocessing.steps:
        if step.op == "trim" and step.enabled:
            return step.model_dump()
    return None


def _load_matrix(resolved: ResolvedPlan, progress, cancel) -> np.ndarray:
    plan = resolved.plan
    root = path_from_uri(resolved.snapshot.source_uri)
    trim = _trim_step(plan)
    groups: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    for index, row in enumerate(resolved.rows):
        groups.setdefault(str(row.get("file") or ""), []).append((index, row))
    matrix = np.zeros((len(resolved.rows), resolved.dimension), dtype=np.float32)
    for number, (filename, values) in enumerate(sorted(groups.items()), 1):
        if cancel.is_set():
            raise RuntimeError("任务已取消")
        signal = np.load(signal_path(root, filename), mmap_mode="r")
        if signal.ndim != 2 or signal.shape[1] != resolved.spec.channel_count:
            actual = signal.shape[1] if signal.ndim == 2 else 1
            raise ValueError(f"信号文件 {filename} 有 {actual} 个通道，但数据集定义为 {resolved.spec.channel_count} 个")
        trim_count = trim_samples(signal, resolved.spec.sample_rate_hz, trim) if trim else 0
        for index, row in values:
            start = int(row.get("start") or 0) - trim_count
            if start < 0:
                matrix[index] = 0.0
                continue
            segment = np.asarray(signal[start : start + int(row.get("length") or 0)], dtype=np.float64)
            if segment.shape[0] == 0:
                matrix[index] = 0.0
                continue
            result = apply_window(
                segment,
                resolved.spec.sample_rate_hz,
                resolved.preprocessing,
                meta={"file": filename, "group": row.get("group_id"), "sample_rate_hz": resolved.spec.sample_rate_hz},
            )
            assert resolved.feature_plan is not None
            matrix[index] = resolved.feature_plan.extract(result.values)
        _progress(progress, cancel, 8 + int(32 * number / max(len(groups), 1)), "构造特征")
    return matrix


def _estimator(model_id: str, params: dict[str, Any], seed: int):
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    if model_id == "random_forest":
        return Pipeline([("clf", RandomForestClassifier(
            n_estimators=int(params.get("n_estimators", 300)),
            max_depth=params.get("max_depth"),
            max_features=params.get("max_features", "sqrt"),
            class_weight=params.get("class_weight"),
            min_samples_leaf=int(params.get("min_samples_leaf", 1)),
            random_state=seed,
            n_jobs=1,
        ))])
    if model_id == "svm_rbf":
        return Pipeline([("sc", StandardScaler()), ("clf", SVC(
            C=float(params.get("C", 1.0)),
            gamma=params.get("gamma", "scale"),
            class_weight=params.get("class_weight"),
            random_state=seed,
        ))])
    if model_id == "knn":
        return Pipeline([
            ("sc", StandardScaler()),
            (
                "clf",
                KNeighborsClassifier(
                    n_neighbors=int(params.get("n_neighbors", 5)),
                    weights=params.get("weights", "distance"),
                ),
            ),
        ])
    if model_id == "logistic":
        return Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(C=float(params.get("C", 0.1)), max_iter=int(params.get("max_iter", 1500)), random_state=seed))])
    if model_id == "histgb":
        return HistGradientBoostingClassifier(learning_rate=float(params.get("learning_rate", 0.1)), max_iter=int(params.get("max_iter", 200)), random_state=seed)
    raise ValueError(f"未知模型: {model_id}")


def _search(estimator, space: dict[str, list[Any]], mode: str, budget: int, metric: str, X, y, folds: int, seed: int):
    from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold

    if mode == "none" or not space:
        return estimator, {}, None
    # UI parameter names are estimator parameters; Pipeline scopes them under
    # its final step unless the user already wrote a ``clf__`` prefix.
    available = estimator.get_params()
    mapped: dict[str, list[Any]] = {}
    for key, values in space.items():
        if key in available:
            mapped[key] = values
        elif f"clf__{key}" in available:
            mapped[f"clf__{key}"] = values
        else:
            mapped[key] = values
    if not mapped:
        return estimator, {}, None
    cv = StratifiedKFold(n_splits=max(2, min(folds, int(min(np.bincount(y)))) if len(np.unique(y)) > 1 else 2), shuffle=True, random_state=seed)
    scorer = {"macro_f1": "f1_macro", "accuracy": "accuracy", "weighted_f1": "f1_weighted"}.get(metric, "f1_macro")
    common = dict(scoring=scorer, cv=cv, n_jobs=1, refit=True)
    if mode == "grid":
        search = GridSearchCV(estimator, mapped, **common)
    else:
        search = RandomizedSearchCV(estimator, mapped, n_iter=max(1, budget), random_state=seed, **common)
    search.fit(X, y)
    return search.best_estimator_, dict(search.best_params_), float(search.best_score_)


def train_single(resolved: ResolvedPlan, artifact_dir: Path, progress, cancel) -> dict:
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
    import joblib

    matrix = _load_matrix(resolved, progress, cancel)
    labels = sorted({str(row.get("cls")) for row in resolved.rows})
    y = np.array([labels.index(str(row.get("cls"))) for row in resolved.rows])
    train = np.array([i for i, row in enumerate(resolved.rows) if row.get("split") == "train"], dtype=int)
    validation = np.array([i for i, row in enumerate(resolved.rows) if row.get("split") == "validation"], dtype=int)
    test = np.array([i for i, row in enumerate(resolved.rows) if row.get("split") == "test"], dtype=int)
    if not len(train) or not len(test):
        raise ValueError("切分后缺少训练集或测试集")
    _progress(progress, cancel, 48, "拟合模型")
    estimator = _estimator(resolved.plan.model.model_id, resolved.model_params, int(resolved.plan.seed))
    search = resolved.plan.model.search
    estimator, best_params, cv_score = _search(
        estimator,
        search.space,
        search.mode,
        search.budget,
        search.metric,
        matrix[train],
        y[train],
        resolved.plan.split.cv_folds,
        int(resolved.plan.seed),
    )
    estimator.fit(matrix[train], y[train])
    pred = estimator.predict(matrix[test])
    classes = [resolved.snapshot.class_labels.get(label, label) for label in labels]
    artifact_dir.mkdir(parents=True, exist_ok=True)
    artifact = artifact_dir / "model.joblib"
    feature_spec = {
        **(resolved.feature_plan.selection.to_metadata() if resolved.feature_plan and resolved.feature_plan.selection else {}),
        "family": resolved.feature_plan.family if resolved.feature_plan else "custom",
        "feature_count": resolved.dimension,
        "feature_names": list(resolved.feature_plan.names if resolved.feature_plan else []),
        "window": resolved.spec.window,
        "sample_rate_hz": resolved.spec.sample_rate_hz,
        "band_limit_hz": resolved.spec.band_limit_hz,
        "channel_count": resolved.spec.channel_count,
        "channel_details": [channel.to_metadata() for channel in resolved.spec.channels],
        "channels": list(resolved.feature_plan.channels) if resolved.feature_plan else [],
        "groups": list(resolved.feature_plan.groups) if resolved.feature_plan else [],
        "group_configs": ((resolved.feature_plan.config or {}).get("groups") if resolved.feature_plan and resolved.feature_plan.config else None),
        "custom": (
            {"source": resolved.feature_plan.custom_source, "output_names": list(resolved.feature_plan.custom_output_names)}
            if resolved.feature_plan and resolved.feature_plan.custom_source else None
        ),
    }
    joblib.dump(
        {
            "model": estimator,
            "feature_spec": feature_spec,
            "preprocessing": [step["op"] for step in resolved.preprocessing],
            "preprocessing_chain": resolved.preprocessing,
            "class_ids": labels,
            "classes": classes,
            "plan": resolved.plan.model_dump(),
            "seed": resolved.plan.seed,
        },
        artifact,
    )
    cm = confusion_matrix(y[test], pred, labels=np.arange(len(labels)))
    _progress(progress, cancel, 100, "已完成")
    return {
        "route": "传统机器学习",
        "model": model_label(resolved.plan.model.model_id),
        "model_id": resolved.plan.model.model_id,
        "dataset": resolved.snapshot.name,
        "dataset_id": resolved.snapshot.dataset_id,
        "task_type": "single",
        "feature_mode": resolved.feature_plan.family if resolved.feature_plan else "custom",
        "feature_groups": list(resolved.feature_plan.groups) if resolved.feature_plan else [],
        "feature_count": resolved.dimension,
        "feature_names": list(resolved.feature_plan.names if resolved.feature_plan else []),
        "feature_spec": feature_spec,
        "channels": list(resolved.feature_plan.channels) if resolved.feature_plan else [],
        "class_ids": labels,
        "classes": classes,
        "best_params": best_params,
        "search": {"mode": search.mode, "budget": search.budget, "cv_score": cv_score},
        "split": resolved.split.description,
        "metrics": {
            "accuracy": float(accuracy_score(y[test], pred)),
            "macro_f1": float(f1_score(y[test], pred, average="macro", zero_division=0)),
            "weighted_f1": float(f1_score(y[test], pred, average="weighted", zero_division=0)),
            "recall": [float(value) for value in recall_score(y[test], pred, labels=np.arange(len(labels)), average=None, zero_division=0)],
            "confusion_matrix": cm.tolist(),
            "cv_macro_f1": cv_score,
            "n_train": int(len(train)),
            "n_validation": int(len(validation)),
            "n_test": int(len(test)),
        },
        "plan": resolved.plan.model_dump(),
        "artifact_uri": str(artifact.resolve()),
    }


def train_multilabel_v2(resolved: ResolvedPlan, artifact_dir: Path, progress, cancel) -> dict:
    from app.ml import multilabel as ml_labels
    import joblib

    matrix = _load_matrix(resolved, progress, cancel)
    universe = ml_labels.label_universe(resolved.rows)
    if not universe:
        raise ValueError("数据集没有故障标签")
    targets = ml_labels.indicator_matrix(resolved.rows, universe)
    train = np.array([i for i, row in enumerate(resolved.rows) if row.get("split") == "train"], dtype=int)
    validation = np.array([i for i, row in enumerate(resolved.rows) if row.get("split") == "validation"], dtype=int)
    test = np.array([i for i, row in enumerate(resolved.rows) if row.get("split") == "test"], dtype=int)
    if not len(train) or not len(validation) or not len(test):
        raise ValueError("复合故障切分后缺少训练、验证或测试样本")
    for position, token in enumerate(universe):
        column = targets[train, position]
        if column.min() == column.max():
            raise ValueError(f"标签“{ml_labels.display_name(token)}”在训练划分中只有一种状态")
    requested = str(resolved.plan.model.model_id or "random_forest")
    kinds = list(ml_labels.CANDIDATE_MODELS) if requested == "auto" else [requested]
    _progress(progress, cancel, 48, "拟合复合故障模型")
    models = ml_labels.fit_models(kinds, matrix, targets, train, seed=int(resolved.plan.seed), n_estimators=300)
    probabilities_matrix = ml_labels.probabilities(models, matrix[validation], len(universe))
    thresholds = ml_labels.tune_thresholds(targets[validation], probabilities_matrix) if resolved.plan.model.params.get("tune_thresholds", True) else ml_labels.default_thresholds(len(universe))
    test_probabilities = ml_labels.probabilities(models, matrix[test], len(universe))
    metrics = ml_labels.evaluate(targets[test], test_probabilities, thresholds, universe)
    metrics["validation_macro_f1"] = ml_labels.evaluate(targets[validation], probabilities_matrix, thresholds, universe)["macro_f1"]
    metrics["n_train"] = int(len(train))
    metrics["n_validation"] = int(len(validation))
    metrics["n_test"] = int(len(test))
    metrics["thresholds"] = [float(value) for value in thresholds]
    artifact_dir.mkdir(parents=True, exist_ok=True)
    artifact = artifact_dir / "model.joblib"
    feature_spec = {
        **(resolved.feature_plan.selection.to_metadata() if resolved.feature_plan and resolved.feature_plan.selection else {}),
        "family": resolved.feature_plan.family if resolved.feature_plan else "custom",
        "feature_count": resolved.dimension,
        "feature_names": list(resolved.feature_plan.names if resolved.feature_plan else []),
        "window": resolved.spec.window,
        "sample_rate_hz": resolved.spec.sample_rate_hz,
        "band_limit_hz": resolved.spec.band_limit_hz,
        "channel_count": resolved.spec.channel_count,
        "channel_details": [channel.to_metadata() for channel in resolved.spec.channels],
        "channels": list(resolved.feature_plan.channels) if resolved.feature_plan else [],
        "groups": list(resolved.feature_plan.groups) if resolved.feature_plan else [],
        "group_configs": ((resolved.feature_plan.config or {}).get("groups") if resolved.feature_plan and resolved.feature_plan.config else None),
        "custom": (
            {"source": resolved.feature_plan.custom_source, "output_names": list(resolved.feature_plan.custom_output_names)}
            if resolved.feature_plan and resolved.feature_plan.custom_source else None
        ),
        "feature_positions": list(range(resolved.dimension)),
    }
    joblib.dump(
        {
            "task_type": "multilabel",
            "models": models,
            "model_kind": requested,
            "feature_positions": list(range(resolved.dimension)),
            "feature_spec": feature_spec,
            "preprocessing": [step["op"] for step in resolved.preprocessing],
            "preprocessing_chain": resolved.preprocessing,
            "labels": list(universe),
            "label_names": [ml_labels.display_name(token) for token in universe],
            "thresholds": [float(value) for value in thresholds],
            "plan": resolved.plan.model_dump(),
            "seed": resolved.plan.seed,
        },
        artifact,
    )
    _progress(progress, cancel, 100, "已完成")
    return {
        "route": "复合故障多标签",
        "task_type": "multilabel",
        "model": ml_labels.MODEL_LABELS.get(requested, requested),
        "model_id": requested,
        "dataset": resolved.snapshot.name,
        "dataset_id": resolved.snapshot.dataset_id,
        "feature_mode": resolved.feature_plan.family if resolved.feature_plan else "custom",
        "feature_groups": list(resolved.feature_plan.groups) if resolved.feature_plan else [],
        "feature_count": resolved.dimension,
        "feature_names": list(resolved.feature_plan.names if resolved.feature_plan else []),
        "feature_spec": feature_spec,
        "channels": list(resolved.feature_plan.channels) if resolved.feature_plan else [],
        "class_ids": list(universe),
        "classes": [ml_labels.display_name(token) for token in universe],
        "labels": list(universe),
        "label_names": [ml_labels.display_name(token) for token in universe],
        "thresholds": [float(value) for value in thresholds],
        "channel_set": "全部所选通道",
        "split": resolved.split.description,
        "metrics": metrics,
        "plan": resolved.plan.model_dump(),
        "artifact_uri": str(artifact.resolve()),
    }


def train_v2(config: dict[str, Any], artifact_dir: Path, progress, cancel) -> dict:
    from app.contracts import DatasetSnapshot, PlanV2

    plan = PlanV2.model_validate(config["plan"])
    snapshot = DatasetSnapshot.model_validate(config["dataset_snapshot"])
    resolved = resolve_plan(plan, snapshot, purpose="train")
    if resolved.blockers:
        raise ValueError(resolved.blockers[0]["message"])
    if plan.representation.kind == "scalogram":
        from app.ml.training_cnn_v2 import train_cnn_v2

        return train_cnn_v2(resolved, artifact_dir, progress, cancel)
    if plan.task.type == "multilabel":
        return train_multilabel_v2(resolved, artifact_dir, progress, cancel)
    return train_single(resolved, artifact_dir, progress, cancel)


__all__ = ["train_v2"]
