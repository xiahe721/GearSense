"""One split engine for training, preview, and the dataset detail view.

Splits are assigned **per source file/group**, never per label combination.
A file that contains more than one label combination is therefore placed in
exactly one split, which closes the train/test leak the multi-label route used
to have.
"""

from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

SPLITS = ("train", "gap", "validation", "test")

DEFAULT_RATIOS = {
    "train": 0.6,
    "gap": 0.1,
    "validation": 0.15,
    "test": 0.15,
}

#: v1 jobs and legacy detail pages only knew train/gap/test.
V1_RATIOS = {"train": 0.6, "gap": 0.1, "validation": 0.0, "test": 0.3}


@dataclass(frozen=True)
class SplitAssignment:
    rows: list[dict[str, Any]]
    mode: str
    description: str
    ratios: dict[str, float]

    def counts(self) -> dict[str, int]:
        return {name: sum(1 for row in self.rows if row.get("split") == name) for name in SPLITS}


def _group_of(row: Mapping[str, Any]) -> str:
    return str(row.get("group_id") or row.get("file") or "")


def _normalise_ratios(ratios: Mapping[str, float] | None) -> dict[str, float]:
    values = {key: max(0.0, float((ratios or DEFAULT_RATIOS).get(key, 0.0))) for key in SPLITS}
    total = sum(values.values())
    if total <= 0:
        raise ValueError("切分比例必须为正数")
    # Ratios are independent of the gap count; normalise the train/test sides.
    if abs(total - 1.0) > 1e-6:
        values = {key: value / total for key, value in values.items()}
    return values


def _ordered_groups(rows: Sequence[Mapping[str, Any]]) -> dict[str, list[int]]:
    groups: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        groups[_group_of(row)].append(index)
    for indexes in groups.values():
        indexes.sort(key=lambda index: int(rows[index].get("start") or 0))
    return dict(groups)


def _assign_temporal(
    rows: Sequence[Mapping[str, Any]],
    groups: Mapping[str, list[int]],
    ratios: Mapping[str, float],
    gap_windows: int,
    cv_folds: int,
) -> list[str | None]:
    assigned: list[str | None] = [None] * len(rows)
    for indexes in groups.values():
        count = len(indexes)
        if count < 4:
            # A one-window file can only be training data; the resolver reports
            # the missing test split as a blocker if the whole dataset has none.
            if count == 1:
                for index in indexes:
                    assigned[index] = "train"
                    rows[index]["cv_fold"] = 0
                continue
            # Still split when possible: one train, one test, no gap/validation.
            if count >= 2:
                cut = 1
                for position, index in enumerate(indexes):
                    assigned[index] = "train" if position < cut else "test"
                continue
            raise ValueError(
                f"来源文件 {rows[indexes[0]].get('file') or _group_of(rows[indexes[0]])} "
                f"只有 {count} 个窗口，无法切分训练/测试"
            )
        n_train = max(1, int(count * ratios["train"]))
        n_gap = max(gap_windows, int(count * ratios["gap"]))
        n_validation = int(count * ratios["validation"])
        # Keep test at least one and leave room.
        if n_train >= count:
            n_train = count - 1
        if n_train + n_gap >= count:
            n_gap = max(0, count - n_train - 1)
        if n_train + n_gap + n_validation >= count:
            n_validation = max(0, count - n_train - n_gap - 1)
        for position, index in enumerate(indexes):
            if position < n_train:
                fold = min(int(position * cv_folds / max(n_train, 1)), max(cv_folds - 1, 0)) if cv_folds else -1
                assigned[index] = "train"
                rows[index]["cv_fold"] = fold
            elif position < n_train + n_gap:
                assigned[index] = "gap"
                rows[index]["cv_fold"] = -1
            elif position < n_train + n_gap + n_validation:
                assigned[index] = "validation"
                rows[index]["cv_fold"] = -1
            else:
                assigned[index] = "test"
                rows[index]["cv_fold"] = -1
    return assigned


def _assign_disjoint(
    rows: Sequence[Mapping[str, Any]],
    groups: Mapping[str, list[int]],
    ratios: Mapping[str, float],
    seed: int,
    *,
    require_label_coverage: bool,
) -> tuple[list[str | None], str]:
    names = sorted(groups)
    if len(names) < 3:
        raise ValueError("整份来源文件隔离至少需要三个来源文件/分组")
    rng = random.Random(seed)
    shuffled = list(names)
    rng.shuffle(shuffled)
    n_test = max(1, round(len(shuffled) * ratios["test"]))
    n_validation = max(1, round(len(shuffled) * ratios["validation"])) if ratios["validation"] > 0 else 0
    if len(shuffled) - n_test - n_validation < 1:
        n_test, n_validation = 1, 1
    test_groups = set(shuffled[:n_test])
    validation_groups = set(shuffled[n_test : n_test + n_validation])
    assigned: list[str | None] = [None] * len(rows)
    for name, indexes in groups.items():
        if name in test_groups:
            split = "test"
        elif name in validation_groups:
            split = "validation"
        else:
            split = "train"
        for index in indexes:
            assigned[index] = split
            rows[index]["cv_fold"] = -1
    if require_label_coverage:
        from app.ml.multilabel import labels_for_row
        train_labels: set[tuple[str, ...]] = set()
        for index, row in enumerate(rows):
            if assigned[index] == "train":
                train_labels.add(labels_for_row(row))
        for index, row in enumerate(rows):
            if assigned[index] == "test" and labels_for_row(row) not in train_labels:
                raise ValueError(
                    f"标签组合“{row.get('cls') or row.get('labels')}”在训练集没有任何来源文件；"
                    "请增加该组合的来源文件或改用文件内时间切分"
                )
    return assigned, "按来源文件/分组隔离：训练、验证、测试互不重叠"


def _assign_random(
    rows: Sequence[Mapping[str, Any]],
    groups: Mapping[str, list[int]],
    ratios: Mapping[str, float],
    seed: int,
) -> list[str | None]:
    names = sorted(groups)
    if len(names) < 2:
        raise ValueError("按来源分组随机切分至少需要两个来源文件/分组")
    shuffled = list(names)
    random.Random(seed).shuffle(shuffled)
    n_test = max(1, round(len(shuffled) * ratios["test"]))
    n_validation = max(0, round(len(shuffled) * ratios["validation"]))
    test_groups = set(shuffled[:n_test])
    validation_groups = set(shuffled[n_test : n_test + n_validation])
    assigned: list[str | None] = [None] * len(rows)
    for name, indexes in groups.items():
        split = "test" if name in test_groups else "validation" if name in validation_groups else "train"
        for index in indexes:
            assigned[index] = split
            rows[index]["cv_fold"] = -1
    return assigned


def build_split(
    rows: Iterable[Mapping[str, Any]],
    *,
    strategy: str = "file_temporal",
    ratios: Mapping[str, float] | None = None,
    gap_windows: int = 0,
    seed: int = 0,
    cv_folds: int = 5,
    task_type: str = "single",
) -> SplitAssignment:
    """Assign one split label per row using the single split engine."""
    values = [dict(row) for row in rows]
    if strategy not in {"file_temporal", "file_disjoint", "random_grouped"}:
        raise ValueError(f"不支持的切分策略: {strategy}")
    ratio = _normalise_ratios(ratios)
    groups = _ordered_groups(values)
    if strategy == "file_temporal":
        assigned = _assign_temporal(values, groups, ratio, int(gap_windows), int(cv_folds))
        description = "文件内按时间切分（训练/空隙/验证/测试）"
    elif strategy == "file_disjoint":
        assigned, description = _assign_disjoint(
            values,
            groups,
            ratio,
            seed,
            require_label_coverage=str(task_type) == "multilabel",
        )
    else:
        assigned = _assign_random(values, groups, ratio, seed)
        description = "按来源分组随机切分"
    output = [{**row, "split": assigned[position]} for position, row in enumerate(values)]
    mode = strategy
    return SplitAssignment(rows=output, mode=mode, description=description, ratios=ratio)


def split_rows(rows, strategy: str = "file_temporal", seed: int = 0):
    """v1-compatible wrapper used by legacy jobs, tests, and the detail page.

    The split is still produced by :func:`build_split`; only the default ratios
    differ (60/10/30, no validation) so old records keep their meaning.
    """
    assignment = build_split(
        rows,
        strategy=strategy,
        ratios=V1_RATIOS,
        gap_windows=0,
        seed=seed,
        cv_folds=5,
        task_type="single",
    )
    return assignment.rows


__all__ = ["SplitAssignment", "build_split", "split_rows", "SPLITS", "DEFAULT_RATIOS"]
