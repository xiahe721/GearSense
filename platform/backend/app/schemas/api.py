from __future__ import annotations
from typing import Any
from pydantic import BaseModel, Field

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
class JobRequest(BaseModel):
    name: str = "未命名训练"
    workflow_id: str | None = None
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
    preprocessing: str = "dataset_default"
    split_strategy: str = "file_temporal"
    task_type: str = "single"
    multi_model: str = "random_forest"
    tune_thresholds: bool = True
    parameters: dict[str, Any] = Field(default_factory=dict)
class ModelRegisterRequest(BaseModel): name: str; version: str = "1"; job_id: str; metadata: dict[str, Any] = Field(default_factory=dict)
class PredictionRequest(BaseModel):
    model_id: str
    values: list[list[float]] = Field(min_length=1)
    window_ratio: float = Field(default=0.5, ge=0, le=1, description="复合故障：一个故障被文件检出的窗口比例")
