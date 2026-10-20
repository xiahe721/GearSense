from pathlib import Path
import uuid
import numpy as np
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from app.auth.dependencies import current_user
from app.config import settings
from app.db.models import Prediction, RegisteredModel, User
from app.db.session import get_db
from app.ml.features import build_feature_names, seg_features
from app.ml.features_ext import feature_names, window_features
from app.ml.training import preprocess_segment, select_features
from app.storage.object_store import download_uri
from app.schemas.api import PredictionRequest

router = APIRouter(prefix="/predictions", tags=["predictions"])

@router.post("")
def predict(payload: PredictionRequest, user: User = Depends(current_user), db: Session = Depends(get_db)):
    model = db.get(RegisteredModel, payload.model_id)
    if not model or (model.owner_id != user.id and user.role != "admin"): raise HTTPException(404, "模型不存在")
    artifact_uri = model.artifact_uri
    artifact = Path(artifact_uri) if artifact_uri.startswith("/") or artifact_uri.startswith(".") else settings.data_root / "cache" / "models" / f"{model.id}-{Path(artifact_uri).name}"
    if not artifact.exists():
        try:
            download_uri(artifact_uri, artifact)
        except Exception as exc:
            raise HTTPException(409, f"模型文件不可用: {exc}") from exc
    values = np.asarray(payload.values, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 8: raise HTTPException(422, "输入必须是 N×8 的通道矩阵")
    try:
        meta = model.metadata_json or {}; config = meta.get("config", {}); mode = meta.get("feature_mode", config.get("feature_mode", "rich")); values = preprocess_segment(values, config.get("preprocessing", "dataset_default"))
        if mode == "wavelet":
            import torch
            from app.ml import wavelet
            checkpoint = torch.load(artifact, map_location=wavelet.DEVICE)
            channels = checkpoint.get("channels", meta.get("channels", config.get("channels", [5, 6, 7])))
            scales, _ = wavelet.make_scales(); scalogram = np.stack([wavelet.scalogram(values[:, channel].astype(np.float64), scales) for channel in channels], axis=0)[None, ...]
            mean = np.asarray(checkpoint.get("mean", 0), dtype=np.float32); std = np.asarray(checkpoint.get("std", 1), dtype=np.float32); scalogram = (scalogram - mean) / np.where(std > 1e-6, std, 1.0)
            cnn = wavelet.SmallCNN(len(channels), len(checkpoint.get("classes", []))).to(wavelet.DEVICE); cnn.load_state_dict(checkpoint["state_dict"]); cnn.eval()
            with torch.no_grad(): prediction = cnn(torch.from_numpy(scalogram.astype(np.float32)).to(wavelet.DEVICE)).argmax(1).cpu().tolist()
            result = {"prediction": prediction, "class_names": meta.get("classes", []), "model_id": model.id, "input_shape": list(values.shape)}
        else:
            import joblib
            config = meta.get("config", {}); mode = meta.get("feature_mode", config.get("feature_mode", "rich"))
            if mode == "compact": features, _ = select_features(seg_features(values).reshape(1, -1), build_feature_names(), "compact", meta.get("feature_groups", config.get("feature_groups", ["channel_std", "impulse", "spectrum"])), meta.get("channels", config.get("channels", [])))
            else: features, _ = select_features(window_features(values).reshape(1, -1), feature_names(), "rich", meta.get("feature_groups", config.get("feature_groups", ["time", "frequency", "envelope"])), meta.get("channels", config.get("channels", [])))
            result = {"prediction": joblib.load(artifact).predict(features).tolist(), "class_names": meta.get("classes", []), "model_id": model.id, "input_shape": list(values.shape)}
    except Exception as exc: raise HTTPException(422, f"推理失败: {exc}") from exc
    audit = Prediction(id=uuid.uuid4().hex, model_id=model.id, result=result, owner_id=user.id); db.add(audit); db.commit(); return {"id": audit.id, **result}
