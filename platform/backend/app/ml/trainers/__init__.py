"""Training routes.

A route owns one way of fitting a model: how segments are split, which
features it consumes, and which artifact it writes. Routes are registered by
id so the API, the worker, and the experiments share one dispatch table.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from app.contracts import route_for
from app.ml.trainers.multilabel import train_multilabel
from app.ml.trainers.single_label import train_single_label


def train_cnn(*args, **kwargs):
    """Lazy entry point so importing the API does not import torch."""
    from app.ml.trainers.cnn import train_cnn as implementation

    return implementation(*args, **kwargs)

Run = Callable[..., dict]


@dataclass(frozen=True)
class TrainerSpec:
    id: str
    label: str
    task_types: frozenset[str]
    run: Run


TRAINERS: dict[str, TrainerSpec] = {
    spec.id: spec
    for spec in (
        TrainerSpec("single_label", "单标签分类", frozenset({"single"}), train_single_label),
        TrainerSpec("multilabel", "复合故障多标签", frozenset({"multilabel"}), train_multilabel),
        TrainerSpec("cnn", "小波 CWT + CNN", frozenset({"single"}), train_cnn),
    )
}


def train(config: dict, artifact_dir, progress, cancel) -> dict:
    return TRAINERS[route_for(config)].run(config, artifact_dir, progress, cancel)


__all__ = ["TRAINERS", "TrainerSpec", "route_for", "train", "train_cnn", "train_multilabel", "train_single_label"]