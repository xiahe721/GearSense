from __future__ import annotations
from typing import Any, Literal
from pydantic import BaseModel, Field
from app.contracts import PlanV2, TrainingPlan

class LoginRequest(BaseModel): username: str; password: str
class UserView(BaseModel): id: str; username: str; role: str; is_active: bool = True; created_at: Any | None = None
class LoginResponse(BaseModel): access_token: str; token_type: str = "bearer"; user: UserView
class UserCreateRequest(BaseModel):
    username: str = Field(min_length=3, max_length=120)
    password: str = Field(min_length=8, max_length=200)
    role: str = "researcher"
class UserUpdateRequest(BaseModel):
    role: str | None = None
    is_active: bool | None = None
class DatasetImportRequest(BaseModel):
    dataset_id: str
    version: str = "v1"
    name: str
    path: str
    checksum: bool = True
    sample_rate_hz: float | None = Field(default=None, gt=0, description="服务器目录没有声明采样率时必填")
class DatasetUploadCompleteRequest(BaseModel):
    dataset_id: str
    version: str
    name: str
    mapping: dict[str, Any] | None = None
class RenameItemRequest(BaseModel):
    name: str = Field(min_length=1, max_length=255)
class WorkflowRequest(BaseModel): name: str = "未命名工作流"; config: dict[str, Any] = Field(default_factory=dict)
class JobRequest(TrainingPlan):
    """Legacy HTTP shape; kept for read-only compatibility and old tests."""

    name: str = "未命名训练"
    workflow_id: str | None = None

class JobCreateRequest(BaseModel):
    """HTTP shape for the version-2 wizard."""

    name: str = "未命名训练"
    plan: PlanV2
    workflow_id: str | None = None
class AssistantConfigRequest(BaseModel):
    provider: Literal["openai-compatible", "ollama", "mock"] = "openai-compatible"
    model: str = Field(min_length=1, max_length=120)
    base_url: str | None = Field(default=None, max_length=300)
    api_key: str | None = Field(default=None, max_length=400, description="省略表示保留现有密钥；空串表示清除")
    label: str | None = Field(default=None, max_length=120)
MAX_PLAN_DRAFT_BYTES = 64 * 1024


class AssistantMessageRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    dataset_version_id: str | None = None
    job_id: str | None = None
    upload_id: str | None = None
    step: str | None = Field(default=None, max_length=32)
    plan_draft: dict[str, Any] | None = None
    draft_rev: str | None = Field(default=None, max_length=80)
class ModelRegisterRequest(BaseModel): name: str; version: str = "1"; job_id: str; metadata: dict[str, Any] = Field(default_factory=dict)
MAX_PREDICTION_ROWS = 2_000_000
MAX_PREDICTION_CHANNELS = 64

class CustomCodeValidateRequest(BaseModel):
    kind: str
    source: str
    output_names: list[str] | None = None

class PlanPreviewRequest(BaseModel):
    plan: PlanV2

class PreprocessPreviewRequest(BaseModel):
    file: str
    start: int = 0
    length: int = 4096
    channel: int = 0
    chain: list[dict[str, Any]] = Field(default_factory=list)

class PredictionRequest(BaseModel):
    model_id: str
    values: list[list[float]] = Field(min_length=1, max_length=MAX_PREDICTION_ROWS)
    window_ratio: float = Field(default=0.5, ge=0, le=1, description="复合故障：一个故障被文件检出的窗口比例")
