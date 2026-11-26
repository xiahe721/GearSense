"""Version 2 training plan: the single description of what to train.

The v2 plan separates concerns that used to be implicit: task, representation,
preprocessing chain, split, and typed model parameters.  Preview, submit,
training, and prediction all resolve the same object.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

PLAN_SCHEMA_VERSION = 2

TaskType = Literal["single", "multilabel"]
RepresentationKind = Literal["features", "scalogram"]
FeatureFamilyId = Literal["manual", "compound", "custom"]
PreprocessOpId = Literal[
    "trim",
    "detrend",
    "bandpass",
    "notch",
    "resample",
    "clip",
    "normalize",
    "custom",
]
SplitStrategyId = Literal["file_temporal", "file_disjoint", "random_grouped"]


class CustomCode(BaseModel):
    """A small, sandboxed Python snippet stored with the plan and artifact."""

    model_config = ConfigDict(extra="forbid")

    language: Literal["python"] = "python"
    api_version: Literal[1] = 1
    source: str = Field(min_length=1, max_length=20_000)
    sha256: str | None = None


class CustomTransformCode(CustomCode):
    """``transform(x, fs, meta) -> ndarray`` with the same shape as ``x``."""


class CustomFeatureCode(CustomCode):
    """``extract(x, fs, meta) -> dict[str, float]`` with ``output_names`` keys."""

    output_names: list[str] = Field(min_length=1, max_length=64)


class DatasetScope(BaseModel):
    model_config = ConfigDict(extra="forbid")

    class_filter: list[str] = Field(default_factory=list)
    group_filter: list[str] = Field(default_factory=list)
    metadata_filter: dict[str, str] = Field(default_factory=dict)


class TaskSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: TaskType = "single"


class FeatureGroupSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    enabled: bool = True
    channels: list[int] = Field(default_factory=list)
    features: list[str] = Field(default_factory=list)
    params: dict[str, Any] = Field(default_factory=dict)


class FeatureRepresentation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    family: FeatureFamilyId = "manual"
    channels: list[int] = Field(default_factory=list)
    groups: list[FeatureGroupSpec] = Field(default_factory=list)
    custom: CustomFeatureCode | None = None

    @model_validator(mode="after")
    def _custom_required(self) -> "FeatureRepresentation":
        if self.family == "custom" and self.custom is None:
            raise ValueError("family=custom 时必须提供 custom 代码")
        if self.family != "custom" and self.custom is not None:
            raise ValueError("只有 family=custom 才能提供 custom 代码")
        return self


class ScalogramRepresentation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    channels: list[int] = Field(default_factory=list)
    engine: Literal["auto", "ptwt", "pywt"] = "pywt"
    wavelet: str = "cmor1.5-1.0"
    n_scales: int = Field(40, ge=8, le=128)
    f_lo_hz: float = Field(15.0, gt=0)
    f_hi_hz: float | None = Field(default=None, gt=0)
    t_bins: int = Field(128, ge=32, le=512)


class Representation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: RepresentationKind = "features"
    features: FeatureRepresentation | None = None
    scalogram: ScalogramRepresentation | None = None

    @model_validator(mode="after")
    def _one_representation(self) -> "Representation":
        if self.kind == "features":
            if self.features is None:
                raise ValueError("features 表征必须提供 features 配置")
            if self.scalogram is not None:
                raise ValueError("features 表征不能同时提供 scalogram 配置")
        else:
            if self.scalogram is None:
                raise ValueError("scalogram 表征必须提供 scalogram 配置")
            if self.features is not None:
                raise ValueError("scalogram 表征不能同时提供 features 配置")
        return self


class PreprocessOp(BaseModel):
    model_config = ConfigDict(extra="forbid")

    op: PreprocessOpId
    enabled: bool = True
    scope: Literal["file", "window"] = "window"
    channels: Literal["all", "analysis", "selected"] = "all"
    selected_channels: list[int] = Field(default_factory=list)
    params: dict[str, Any] = Field(default_factory=dict)
    custom: CustomTransformCode | None = None

    @model_validator(mode="after")
    def _custom_op(self) -> "PreprocessOp":
        if self.op == "custom":
            if self.custom is None:
                raise ValueError("op=custom 时必须提供 custom 代码")
            if self.scope != "window":
                raise ValueError("custom 预处理只支持 window scope")
        elif self.custom is not None:
            raise ValueError("只有 op=custom 才能提供 custom 代码")
        return self


class PreprocessChain(BaseModel):
    model_config = ConfigDict(extra="forbid")

    steps: list[PreprocessOp] = Field(default_factory=list)


class SplitSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    strategy: SplitStrategyId = "file_temporal"
    ratios: dict[str, float] = Field(
        default_factory=lambda: {
            "train": 0.6,
            "gap": 0.1,
            "validation": 0.15,
            "test": 0.15,
        }
    )
    gap_windows: int = Field(default=0, ge=0, le=10_000)
    cv_folds: int = Field(default=5, ge=0, le=10)
    seed: int = 0


class SearchSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: Literal["none", "grid", "random"] = "none"
    budget: int = Field(default=1, ge=1, le=100)
    metric: Literal["macro_f1", "accuracy", "weighted_f1"] = "macro_f1"
    space: dict[str, list[Any]] = Field(default_factory=dict)


class ModelSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_id: str = "random_forest"
    params: dict[str, Any] = Field(default_factory=dict)
    search: SearchSpec = Field(default_factory=SearchSpec)


class PlanV2(BaseModel):
    """A reproducible training configuration (schema version 2)."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[2] = 2
    dataset_version_id: str
    name: str = "未命名训练"
    dataset_scope: DatasetScope = Field(default_factory=DatasetScope)
    task: TaskSpec = Field(default_factory=TaskSpec)
    representation: Representation
    preprocessing: PreprocessChain = Field(default_factory=PreprocessChain)
    split: SplitSpec = Field(default_factory=SplitSpec)
    model: ModelSpec = Field(default_factory=ModelSpec)
    seed: int = 0


class DatasetSnapshot(BaseModel):
    """The small, self-contained dataset description stored on a job."""

    model_config = ConfigDict(extra="forbid")

    version_id: str
    dataset_id: str
    name: str
    source_uri: str
    format: str | None = None
    sample_rate_hz: float
    window: int
    channel_details: list[dict[str, Any]] = Field(default_factory=list)
    class_labels: dict[str, str] = Field(default_factory=dict)
    label_sets: list[dict[str, Any]] = Field(default_factory=list)


__all__ = [
    "PLAN_SCHEMA_VERSION",
    "CustomCode",
    "CustomFeatureCode",
    "CustomTransformCode",
    "DatasetScope",
    "DatasetSnapshot",
    "FeatureGroupSpec",
    "FeatureRepresentation",
    "ModelSpec",
    "PlanV2",
    "PreprocessChain",
    "PreprocessOp",
    "PreprocessOpId",
    "Representation",
    "RepresentationKind",
    "ScalogramRepresentation",
    "SearchSpec",
    "SplitSpec",
    "TaskSpec",
    "TaskType",
]
