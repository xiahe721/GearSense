"""The training plan contract.

One typed description of "what to train", shared by the HTTP request, the job
record, the worker, and (later) assistant proposals. Field names match the keys
already stored in ``Job.config``, so existing records stay readable; the only
addition is ``schema_version`` for future upcasts.

Field constraints are intentionally narrow: a literal that is not implemented is
rejected when the job is submitted instead of failing hours later inside a
worker.
"""

from __future__ import annotations

from typing import Any, Literal, Mapping

from pydantic import BaseModel, ConfigDict, Field

SCHEMA_VERSION = 1

TaskType = Literal["single", "multilabel"]
PreprocessingMode = Literal["dataset_default", "zscore", "detrend_zscore"]
SplitStrategy = Literal["file_temporal", "random_grouped", "file_disjoint"]


def route_of(*, task_type: str | None, model_id: str | None) -> str:
    """Training route implied by a task and model choice."""
    if str(task_type or "single").strip().lower() == "multilabel":
        return "multilabel"
    if model_id == "cnn_wavelet":
        return "cnn"
    return "single_label"


def route_for(config: Mapping[str, Any]) -> str:
    return route_of(task_type=config.get("task_type"), model_id=config.get("model_id"))


class TrainingPlan(BaseModel):
    """A reproducible training configuration without its dataset payload."""

    model_config = ConfigDict(extra="ignore")

    schema_version: int = SCHEMA_VERSION
    dataset_version_id: str
    class_filter: list[str] = Field(default_factory=list)
    group_filter: list[str] = Field(default_factory=list)
    metadata_filter: dict[str, str] = Field(default_factory=dict)
    model_id: str = "random_forest"
    feature_mode: str = "compact"
    feature_groups: list[str] = Field(default_factory=list, description="空表示该特征模式的全部特征组")
    channels: list[int] = Field(default_factory=list, description="空表示数据集全部通道")
    epochs: int = Field(default=8, ge=1, le=100)
    sample_limit: int = Field(default=1200, ge=200, le=6000)
    batch_size: int = Field(default=64, ge=8, le=256)
    seed: int = 0
    preprocessing: PreprocessingMode = "dataset_default"
    split_strategy: SplitStrategy = "file_temporal"
    task_type: TaskType = "single"
    multi_model: str = "random_forest"
    tune_thresholds: bool = True
    parameters: dict[str, Any] = Field(default_factory=dict)

    @property
    def route(self) -> str:
        return route_of(task_type=self.task_type, model_id=self.model_id)


class TrainingPlanError(ValueError):
    """A plan that parses but is internally inconsistent."""


def require_consistent(plan: TrainingPlan) -> None:
    """Reject plans whose task, route, and split cannot work together."""
    if plan.route == "multilabel" and plan.model_id == "cnn_wavelet":
        raise TrainingPlanError("复合故障多标签路线暂不支持小波 CWT + CNN；请选择随机森林、极端随机树、SVM 或自动优化")
    allowed = {
        "single": {"file_temporal", "random_grouped"},
        "multilabel": {"file_temporal", "file_disjoint"},
    }
    if plan.split_strategy not in allowed[plan.task_type]:
        raise TrainingPlanError(
            f"{'复合故障' if plan.task_type == 'multilabel' else '单标签'}任务不支持切分策略 {plan.split_strategy}"
        )