from pathlib import Path
import uuid

import numpy as np
from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.auth.dependencies import current_user
from app.config import settings
from app.db.models import Prediction, RegisteredModel, User
from app.db.session import get_db
from app.errors import DomainError
from app.ml import multilabel as ml_labels, wavelet
from app.ml.dataset_spec import DatasetSpec, DatasetSpecError
from app.ml.feature_plan import feature_plan_from_metadata
from app.ml.feature_registry import FeatureSelection, selection_from_metadata
from app.ml.preprocessing import preprocess_segment
from app.storage.object_store import download_uri
from app.schemas.api import PredictionRequest

router = APIRouter(prefix="/predictions", tags=["predictions"])


def _artifact_path(model: RegisteredModel) -> Path:
    uri = model.artifact_uri
    path = Path(uri) if uri.startswith("/") or uri.startswith(".") else settings.data_root / "cache" / "models" / f"{model.id}-{Path(uri).name}"
    if path.exists():
        return path
    try:
        download_uri(uri, path)
    except Exception as exc:
        raise DomainError(409, f"模型文件不可用: {exc}", code="MODEL_ARTIFACT_UNAVAILABLE") from exc
    return path


def _load_artifact(path: Path) -> dict:
    """Load a trained artifact and refuse models without a feature definition."""
    if path.suffix.lower() == ".pt":
        import torch

        payload = torch.load(path, map_location=wavelet.DEVICE, weights_only=False)
    else:
        import joblib

        payload = joblib.load(path)
    if not isinstance(payload, dict) or not isinstance(payload.get("feature_spec"), dict):
        raise DomainError(409, "模型文件缺少特征定义（旧版本训练产物），请重新训练并注册模型后再预测", code="MODEL_SPEC_MISSING")
    return payload


def _input_matrix(payload: PredictionRequest, spec: DatasetSpec) -> np.ndarray:
    try:
        values = np.asarray(payload.values, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise DomainError(422, "输入必须是数值型通道矩阵", code="INPUT_NOT_NUMERIC", field="values") from exc
    if values.ndim != 2 or values.shape[0] == 0:
        raise DomainError(422, "输入必须是 N×C 的通道矩阵", code="INPUT_SHAPE_INVALID", field="values")
    if values.shape[1] != spec.channel_count:
        raise DomainError(
            422,
            f"输入有 {values.shape[1]} 个通道，模型期望 {spec.channel_count} 个",
            code="INPUT_CHANNELS_MISMATCH",
            field="values",
        )
    if not np.isfinite(values).all():
        raise DomainError(422, "输入包含非有限值（NaN 或无穷大）", code="INPUT_NOT_FINITE", field="values")
    return values


def _predict_ml(payload: dict, values: np.ndarray, preprocessing: str):
    from app.ml.inference import predict_feature_windows

    try:
        plan = feature_plan_from_metadata(payload["feature_spec"])
    except ValueError as exc:
        raise DomainError(409, f"模型特征定义不可用：{exc}", code="MODEL_SPEC_INVALID") from exc
    return predict_feature_windows(payload, values, preprocessing, plan)


def _predict_cnn(payload: dict, values: np.ndarray) -> list[int]:
    import torch

    spec = DatasetSpec.from_metadata(payload["feature_spec"])
    channels = [int(channel) for channel in payload["feature_spec"].get("channels") or []]
    if not channels or any(channel < 0 or channel >= spec.channel_count for channel in channels):
        raise DomainError(409, "模型通道定义无效，请重新训练模型", code="MODEL_CHANNELS_INVALID")
    scales, _ = wavelet.make_scales(spec.sample_rate_hz, spec.band_limit_hz)
    scalogram = np.stack(
        [
            wavelet.scalogram(values[:, channel].astype(np.float64), scales, spec.sample_rate_hz)
            for channel in channels
        ],
        axis=0,
    )[None, ...]
    mean = np.asarray(payload.get("mean", 0), dtype=np.float32)
    std = np.asarray(payload.get("std", 1), dtype=np.float32)
    scalogram = (scalogram - mean) / np.where(std > 1e-6, std, 1.0)
    classes = payload.get("classes") or []
    cnn = wavelet.SmallCNN(len(channels), len(classes)).to(wavelet.DEVICE)
    cnn.load_state_dict(payload["state_dict"])
    cnn.eval()
    with torch.no_grad():
        return cnn(torch.from_numpy(scalogram.astype(np.float32)).to(wavelet.DEVICE)).argmax(1).cpu().tolist()


def _predict_multilabel(trained: dict, values: np.ndarray, preprocessing: str, window_ratio: float) -> dict:
    """Score non-overlapping windows and aggregate one fault set per file.

    A model trained for compound faults learns one binary classifier per fault,
    so a window can carry several labels at once.  Window-level labels are kept
    in the response; the file-level decision uses the share of windows above the
    model's per-label threshold.
    """
    try:
        selection: FeatureSelection = selection_from_metadata(trained["feature_spec"])
    except ValueError as exc:
        raise DomainError(409, f"模型特征定义不可用：{exc}", code="MODEL_SPEC_INVALID") from exc
    labels = [str(value) for value in trained.get("labels") or []]
    if not labels:
        raise DomainError(409, "复合故障模型缺少标签定义，请重新训练", code="MODEL_LABELS_MISSING")
    positions = [int(value) for value in trained.get("feature_positions") or []]
    if not positions:
        raise DomainError(409, "复合故障模型缺少通道定义，请重新训练", code="MODEL_POSITIONS_MISSING")
    thresholds = np.asarray(trained.get("thresholds") or [0.5] * len(labels), dtype=np.float64)
    if thresholds.shape[0] != len(labels):
        raise DomainError(409, "复合故障模型的标签与阈值数量不一致", code="MODEL_THRESHOLDS_INVALID")
    window = int(selection.spec.window or trained["feature_spec"].get("window") or 0)
    if window <= 0:
        raise DomainError(409, "复合故障模型缺少窗口长度定义", code="MODEL_WINDOW_MISSING")
    count = int(values.shape[0] // window)
    if count < 1:
        raise DomainError(422, f"复合故障诊断至少需要 {window} 行连续信号；当前只有 {values.shape[0]} 行", code="INPUT_TOO_SHORT", field="values")
    features = np.stack(
        [
            selection.extract(
                preprocess_segment(values[index * window : (index + 1) * window], preprocessing)
            )
            for index in range(count)
        ]
    )
    if features.shape[1] <= max(positions):
        raise DomainError(409, "模型通道位置超出当前特征维度，请重新训练", code="MODEL_POSITIONS_INVALID")
    probabilities_matrix = ml_labels.probabilities(
        trained["models"], features[:, positions], len(labels)
    )
    active = probabilities_matrix >= thresholds[None, :]
    scores = probabilities_matrix.mean(axis=0)
    detection = active.mean(axis=0)
    detected = detection >= float(window_ratio)
    names = [str(value) for value in trained.get("label_names") or labels]
    return {
        "task_type": "multilabel",
        "prediction": [int(index) for index in np.flatnonzero(detected)],
        "labels": labels,
        "label_names": names,
        "scores": [float(value) for value in scores],
        "thresholds": [float(value) for value in thresholds],
        "detection_ratio": [float(value) for value in detection],
        "detected": [bool(value) for value in detected],
        "window_ratio": float(window_ratio),
        "window_length": window,
        "windows": count,
        "rows_used": count * window,
        "window_labels": [
            [names[index] for index in np.flatnonzero(row)] for row in active[:200]
        ],
        "window_label_count": count,
    }

@router.post("")
def predict(payload: PredictionRequest, user: User = Depends(current_user), db: Session = Depends(get_db)):
    model = db.get(RegisteredModel, payload.model_id)
    if not model or (model.owner_id != user.id and user.role != "admin"):
        raise DomainError(404, "模型不存在", code="MODEL_NOT_FOUND")
    artifact = _artifact_path(model)
    trained = _load_artifact(artifact)
    try:
        spec = DatasetSpec.from_metadata(trained["feature_spec"])
    except DatasetSpecError as exc:
        raise DomainError(409, f"模型特征定义不可用：{exc}", code="MODEL_SPEC_INVALID") from exc
    values = _input_matrix(payload, spec)
    preprocessing = trained.get("preprocessing_chain") or trained.get("preprocessing") or "dataset_default"
    if trained.get("task_type") == "multilabel":
        try:
            result = _predict_multilabel(trained, values, preprocessing, payload.window_ratio)
        except DomainError:
            raise
        except Exception as exc:
            raise DomainError(422, f"推理失败: {exc}", code="PREDICTION_FAILED") from exc
        result.update(
            {
                "class_names": trained.get("label_names") or trained.get("classes") or [],
                "model_id": model.id,
                "feature_mode": trained["feature_spec"].get("family"),
                "feature_count": trained["feature_spec"].get("feature_count"),
                "input_shape": list(values.shape),
            }
        )
    else:
        try:
            if "state_dict" in trained:
                prediction = {"prediction": _predict_cnn(trained, values), "class_names": trained.get("classes") or []}
            else:
                prediction = _predict_ml(trained, values, preprocessing).to_dict()
        except DomainError:
            raise
        except Exception as exc:
            raise DomainError(422, f"推理失败: {exc}", code="PREDICTION_FAILED") from exc
        result = {
            **prediction,
            "class_names": (model.metadata_json or {}).get("classes") or trained.get("classes") or prediction.get("class_names") or [],
            "model_id": model.id,
            "feature_mode": trained["feature_spec"].get("family"),
            "feature_count": trained["feature_spec"].get("feature_count"),
            "input_shape": list(values.shape),
        }
    audit = Prediction(id=uuid.uuid4().hex, model_id=model.id, result=result, owner_id=user.id)
    db.add(audit)
    db.commit()
    return {"id": audit.id, **result}
