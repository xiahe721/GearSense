"""Single-label classification: classical estimators over one feature family."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Callable

import numpy as np

from app.ml.catalog import model_name
from app.ml.data import dataset_for_config, split_rows
from app.ml.features import CLASS_CN
from app.ml.pipeline import prepare_features


def train_single_label(
    config: dict[str, Any],
    artifact_dir: Path,
    progress: Callable[[int, str], None],
    cancel: threading.Event,
) -> dict:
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
    spec, selection, matrix = prepare_features(
        config, definition, rows, root, progress, cancel, default_mode="compact"
    )
    preprocessing = str(config.get("preprocessing", "dataset_default"))
    matrix = matrix[:, list(selection.indices)]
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
    split_description = "文件内按时间 60% 训练 / 10% 空隙 / 30% 测试；训练部分内 5 折" if config.get("split_strategy", "file_temporal") == "file_temporal" else "按文件分组随机切分；训练部分内 5 折"
    return {"route": "传统机器学习", "model": model_name(config.get("model_id")), "model_id": config.get("model_id"), "dataset": definition["name"], "dataset_id": config.get("dataset_id"), "feature_mode": selection.family.id, "feature_groups": list(selection.groups), "feature_count": selection.dimension, "feature_names": list(selection.names), "feature_spec": feature_spec, "channels": list(selection.channels), "class_ids": labels, "classes": classes, "best_params": search.best_params_, "split": split_description, "metrics": {"accuracy": float(accuracy_score(y[test], pred)), "macro_f1": float(f1_score(y[test], pred, average="macro", zero_division=0)), "weighted_f1": float(f1_score(y[test], pred, average="weighted", zero_division=0)), "recall": [float(value) for value in recall_score(y[test], pred, labels=np.arange(len(labels)), average=None, zero_division=0)], "confusion_matrix": cm.tolist(), "cv_macro_f1": float(search.best_score_), "n_train": int(len(train)), "n_test": int(len(test))}, "artifact_uri": str(artifact.resolve())}