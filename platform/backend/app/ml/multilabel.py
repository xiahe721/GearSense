"""Multi-label (compound fault) helpers migrated from the MCC5-THU project.

The MCC5 workflow treats one window as a set of faults instead of one mutually
exclusive class: a gear tooth break and a bearing inner-race fault can occur at
the same time.  This module owns the label vocabulary, the file-aware split used
for honest validation, the per-label binary estimators, and the metrics.  The
single-label route keeps using :mod:`app.ml.training` unchanged.
"""

from __future__ import annotations

import json
import random
import re
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

#: separators accepted inside a label cell; the full-width plus is what the
#: MCC5 project writes, the others make hand-edited CSV files forgiving
SEPARATORS = re.compile(r"[+＋,，;；|、]")

NORMAL_TOKENS = frozenset(
    {
        "正常",
        "健康",
        "无故障",
        "normal",
        "healthy",
        "health",
        "none",
        "no_fault",
        "no-fault",
    }
)

_DISPLAY = {
    "normal": "正常",
    "health": "正常",
    "healthy": "正常",
    "gear_pitting": "齿轮点蚀",
    "pitting": "齿轮点蚀",
    "gear_wear": "齿轮磨损",
    "wear": "齿轮磨损",
    "teeth_break": "齿轮断齿",
    "miss_teeth": "齿轮缺齿",
    "missing_teeth": "齿轮缺齿",
    "teeth_crack": "齿根裂纹",
    "root": "齿根裂纹",
    "root_crack": "齿根裂纹",
    "bearing_inner": "轴承内圈故障",
    "inner_race": "轴承内圈故障",
    "inner": "轴承内圈故障",
    "bearing_outer": "轴承外圈故障",
    "outer_race": "轴承外圈故障",
    "outer": "轴承外圈故障",
    "bearing_ball": "轴承滚动体故障",
    "ball": "轴承滚动体故障",
    "comb": "复合故障",
    "compound": "复合故障",
    "chipped": "缺齿",
    "surface": "齿面磨损",
    "miss": "断齿",
}

MODEL_LABELS = {
    "random_forest": "随机森林",
    "extra_trees": "极端随机树",
    "svm": "SVM (RBF)",
    "fusion": "三模型融合",
}

#: candidates compared on the validation split by the automatic route
CANDIDATE_MODELS = ("random_forest", "extra_trees", "svm")


class LabelFormatError(ValueError):
    """Raised when a label cell cannot be interpreted as a fault set."""


def is_normal(token: str) -> bool:
    return str(token).strip().casefold() in NORMAL_TOKENS


def display_name(token: str) -> str:
    """Return the Chinese display name for a known MCC5/A6 token."""
    text = str(token).strip()
    return _DISPLAY.get(text.casefold(), text)


def parse_labels(value: Any) -> tuple[str, ...]:
    """Parse one label cell into a sorted tuple of fault tokens.

    An empty tuple means "no annotated fault" (normal).  Mixed normal and fault
    tokens are rejected instead of silently inventing a label.
    """
    if value is None:
        return ()
    if isinstance(value, (list, tuple, set)):
        tokens = [str(token).strip() for token in value]
    else:
        text = str(value).strip()
        if not text:
            return ()
        if text.startswith("["):
            try:
                parsed = json.loads(text)
            except ValueError as exc:
                raise LabelFormatError("多标签 JSON 格式错误") from exc
            if not isinstance(parsed, list):
                raise LabelFormatError("多标签 JSON 必须是字符串数组")
            tokens = [str(token).strip() for token in parsed]
        else:
            tokens = [token.strip() for token in SEPARATORS.split(text)]
    tokens = [token for token in tokens if token]
    for token in tokens:
        if len(token) > 80:
            raise LabelFormatError("每个故障标签最多 80 个字符")
    normal = [token for token in tokens if is_normal(token)]
    if normal and len(normal) != len(tokens):
        raise LabelFormatError("“正常／无故障”不能与故障标签同时出现")
    if normal:
        return ()
    return tuple(sorted(set(tokens), key=lambda token: (token.casefold(), token)))


def combination_text(tokens: Iterable[str]) -> str:
    """Canonical raw token string used as the ``cls`` value."""
    values = tuple(sorted(set(tokens), key=lambda token: (token.casefold(), token)))
    return "＋".join(values) if values else "正常"


def combination_display(tokens: Iterable[str]) -> str:
    values = tuple(sorted(set(tokens), key=lambda token: (token.casefold(), token)))
    return "＋".join(display_name(token) for token in values) if values else "正常"


def encode_labels(tokens: Iterable[str]) -> str:
    values = tuple(sorted(set(tokens), key=lambda token: (token.casefold(), token)))
    return json.dumps(list(values), ensure_ascii=False, separators=(",", ":"))


def labels_for_row(row: Mapping[str, Any]) -> tuple[str, ...]:
    """Read the fault set of a segment row.

    New imports carry an explicit ``labels`` JSON column.  Previously imported
    datasets only have ``cls``; parsing it keeps them usable in multi-label mode
    when the cell contains compound labels.
    """
    raw = row.get("labels")
    if raw not in (None, ""):
        return parse_labels(raw)
    return parse_labels(row.get("cls"))


def label_universe(rows: Iterable[Mapping[str, Any]]) -> tuple[str, ...]:
    tokens: set[str] = set()
    for row in rows:
        tokens.update(labels_for_row(row))
    return tuple(sorted(tokens, key=lambda token: (token.casefold(), token)))


def indicator_matrix(rows: Sequence[Mapping[str, Any]], universe: Sequence[str]) -> np.ndarray:
    index = {token: position for position, token in enumerate(universe)}
    matrix = np.zeros((len(rows), len(universe)), dtype=np.int8)
    for row_number, row in enumerate(rows):
        for token in labels_for_row(row):
            position = index.get(token)
            if position is not None:
                matrix[row_number, position] = 1
    return matrix


def _group_of(row: Mapping[str, Any]) -> str:
    return str(row.get("group_id") or row.get("file") or "")


def split_rows(
    rows: Sequence[Mapping[str, Any]], strategy: str = "file_disjoint", seed: int = 0
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Assign train/validation/test labels without breaking source files.

    The MCC5 route prefers holding out complete source files per label
    combination so validation and test windows never share an acquisition with
    training.  Combinations with fewer than three files fall back to a temporal
    split with a gap inside each file, because holding out one of two files
    would leave no training data for that combination.
    """
    if strategy not in {"file_disjoint", "file_temporal"}:
        raise ValueError(f"不支持的复合故障切分策略: {strategy}")
    values = list(rows)
    sets = [labels_for_row(row) for row in values]
    assigned: list[str | None] = [None] * len(values)
    file_mode = False
    temporal_mode = False
    for combination in sorted(set(sets), key=lambda item: tuple(item)):
        members = [index for index, item in enumerate(sets) if item == combination]
        groups = sorted({_group_of(values[index]) for index in members})
        # A source file that mixes label combinations cannot be held out for one
        # combination without leaking the other, so those fall back to time splits.
        group_combinations = {
            group: {sets[index] for index in members if _group_of(values[index]) == group}
            for group in groups
        }
        consistent = all(len(items) == 1 for items in group_combinations.values())
        label_text = combination_text(combination)
        if strategy == "file_disjoint" and len(groups) >= 3 and consistent:
            file_mode = True
            shuffled = list(groups)
            random.Random(f"{seed}:{label_text}").shuffle(shuffled)
            test_count = max(1, round(len(groups) * 0.2))
            validation_count = max(1, round(len(groups) * 0.2))
            if len(groups) - test_count - validation_count < 1:
                test_count = 1
                validation_count = 1
            test_groups = set(shuffled[:test_count])
            validation_groups = set(shuffled[test_count : test_count + validation_count])
            for index in members:
                group = _group_of(values[index])
                assigned[index] = (
                    "test" if group in test_groups else "val" if group in validation_groups else "train"
                )
            continue
        temporal_mode = True
        for group in groups:
            ordered = sorted(
                (index for index in members if _group_of(values[index]) == group),
                key=lambda index: int(values[index].get("start") or 0),
            )
            count = len(ordered)
            if count < 4:
                raise ValueError(
                    f"标签组合“{combination_display(combination)}”在 {group or '未知文件'} 只有 "
                    f"{count} 个完整窗口，无法切分训练/验证/测试；请增加数据或减小窗口步长"
                )
            train_count = max(1, int(count * 0.6))
            gap_count = int(count * 0.1)
            validation_count = max(1, int(count * 0.15))
            if train_count + gap_count + validation_count >= count:
                gap_count = 0
                validation_count = 1
                train_count = count - 2
            for position, index in enumerate(ordered):
                assigned[index] = (
                    "train"
                    if position < train_count
                    else "gap"
                    if position < train_count + gap_count
                    else "val"
                    if position < train_count + gap_count + validation_count
                    else "test"
                )
    output = [{**row, "split": assigned[position]} for position, row in enumerate(values)]
    if file_mode and temporal_mode:
        description = "按标签组合留出整份来源文件优先；来源不足的组合使用文件内 60/10/15/15 切分"
        mode = "mixed"
    elif file_mode:
        description = "按标签组合留出整份来源文件：训练/验证/测试文件互不重叠"
        mode = "file_disjoint"
    else:
        description = "文件内时间切分：60% 训练 / 10% 空隙 / 15% 验证 / 15% 测试"
        mode = "file_temporal"
    return output, {"mode": mode, "description": description}


def make_estimator(kind: str, seed: int = 0, n_estimators: int = 200):
    """Create one multi-output classifier (one binary model per fault)."""
    from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
    from sklearn.multioutput import MultiOutputClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    if kind == "svm":
        base = make_pipeline(
            StandardScaler(),
            SVC(C=10, gamma="scale", probability=True, class_weight="balanced", random_state=seed),
        )
    elif kind == "extra_trees":
        base = ExtraTreesClassifier(
            n_estimators=n_estimators,
            max_features="sqrt",
            class_weight="balanced",
            random_state=seed,
            n_jobs=1,
        )
    elif kind == "random_forest":
        base = RandomForestClassifier(
            n_estimators=n_estimators,
            max_features="sqrt",
            class_weight="balanced_subsample",
            random_state=seed,
            n_jobs=1,
        )
    else:
        raise ValueError(f"未知的复合故障模型: {kind}")
    return MultiOutputClassifier(base)


def _svm_subset(
    labels: np.ndarray, train_indices: np.ndarray, seed: int, per_combination: int = 250, max_total: int = 4000
) -> np.ndarray:
    """Bound SVM fit cost by sampling whole label combinations, never windows."""
    if len(train_indices) <= max_total:
        return train_indices
    generator = np.random.default_rng(seed)
    selected: list[int] = []
    for combination in np.unique(labels[train_indices], axis=0):
        candidates = train_indices[np.all(labels[train_indices] == combination, axis=1)]
        selected.extend(
            generator.choice(candidates, min(len(candidates), per_combination), replace=False).tolist()
        )
    unique = np.asarray(sorted(set(selected)), dtype=int)
    if len(unique) > max_total:
        unique = np.asarray(sorted(generator.choice(unique, max_total, replace=False)), dtype=int)
    return unique


def fit_models(
    kinds: Sequence[str],
    features: np.ndarray,
    labels: np.ndarray,
    train_indices: np.ndarray,
    *,
    seed: int = 0,
    n_estimators: int = 200,
) -> dict[str, Any]:
    models: dict[str, Any] = {}
    for kind in kinds:
        if kind not in CANDIDATE_MODELS:
            raise ValueError(f"未知的复合故障模型: {kind}")
        fit_indices = (
            _svm_subset(labels, train_indices, seed) if kind == "svm" else train_indices
        )
        model = make_estimator(kind, seed=seed, n_estimators=n_estimators)
        model.fit(features[fit_indices], labels[fit_indices])
        models[kind] = model
    return models


def probabilities(models: Mapping[str, Any], features: np.ndarray, label_count: int) -> np.ndarray:
    """Average per-label positive probabilities over the fitted models."""
    parts: list[np.ndarray] = []
    for model in models.values():
        aligned = np.zeros((len(features), label_count), dtype=np.float64)
        for position, (probability, estimator) in enumerate(
            zip(model.predict_proba(features), model.estimators_)
        ):
            classes = list(estimator.classes_)
            if 1 in classes:
                aligned[:, position] = probability[:, classes.index(1)]
        parts.append(aligned)
    if not parts:
        raise ValueError("复合故障模型为空")
    return np.mean(parts, axis=0)


def tune_thresholds(labels: np.ndarray, probabilities_matrix: np.ndarray) -> np.ndarray:
    """Pick a per-label threshold on validation data only.

    Labels that appear with only one class in validation keep 0.5 instead of
    overfitting a threshold to a single class.
    """
    from sklearn.metrics import f1_score

    values: list[float] = []
    for position in range(labels.shape[1]):
        column = labels[:, position]
        if len(np.unique(column)) < 2:
            values.append(0.5)
            continue
        best = 0.5
        best_score = -1.0
        for threshold in np.arange(0.2, 0.81, 0.05):
            score = float(
                f1_score(column, probabilities_matrix[:, position] >= threshold, zero_division=0)
            )
            if score > best_score + 1e-12 or (
                abs(score - best_score) <= 1e-12 and abs(threshold - 0.5) < abs(best - 0.5)
            ):
                best = float(threshold)
                best_score = score
        values.append(round(best, 2))
    return np.asarray(values, dtype=np.float64)


def evaluate(
    labels: np.ndarray,
    probabilities_matrix: np.ndarray,
    thresholds: np.ndarray,
    label_names: Sequence[str],
) -> dict[str, Any]:
    """Multi-label metrics including per-label binary confusion counts."""
    from sklearn.metrics import accuracy_score, f1_score, hamming_loss

    predicted = probabilities_matrix >= np.asarray(thresholds)[None, :]
    per_label = []
    for position, name in enumerate(label_names):
        truth = labels[:, position].astype(bool)
        guess = predicted[:, position]
        tp = int(np.sum(truth & guess))
        fp = int(np.sum(~truth & guess))
        fn = int(np.sum(truth & ~guess))
        tn = int(np.sum(~truth & ~guess))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        per_label.append(
            {
                "label": name,
                "name": display_name(name),
                "threshold": float(thresholds[position]),
                "f1": float(f1_score(truth, guess, zero_division=0)),
                "precision": float(precision),
                "recall": float(recall),
                "support": int(truth.sum()),
                "predicted": int(guess.sum()),
                "tn": tn,
                "fp": fp,
                "fn": fn,
                "tp": tp,
            }
        )
    return {
        "exact_match": float(accuracy_score(labels, predicted)),
        "hamming_loss": float(hamming_loss(labels, predicted)),
        "macro_f1": float(f1_score(labels, predicted, average="macro", zero_division=0)),
        "micro_f1": float(f1_score(labels, predicted, average="micro", zero_division=0)),
        "per_label": per_label,
    }


def default_thresholds(count: int, value: float = 0.5) -> np.ndarray:
    return np.full(count, float(value), dtype=np.float64)
