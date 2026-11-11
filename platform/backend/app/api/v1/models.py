import uuid
from pathlib import Path
from fastapi import APIRouter, Depends
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session
from app.auth.dependencies import current_user, require_roles
from app.config import settings
from app.db.models import Job, Prediction, RegisteredModel, User
from app.db.session import get_db
from app.errors import DomainError
from app.schemas.api import ModelRegisterRequest, RenameItemRequest
router = APIRouter(prefix="/models", tags=["models"])
def view(item): return {"id": item.id, "name": item.name, "version": item.version, "job_id": item.job_id, "artifact_uri": item.artifact_uri, "metadata": item.metadata_json, "is_active": item.is_active, "owner_id": item.owner_id, "created_at": item.created_at}
@router.get("")
def list_models(user: User = Depends(current_user), db: Session = Depends(get_db)):
    query = select(RegisteredModel).order_by(RegisteredModel.created_at.desc())
    if user.role != "admin": query = query.where(RegisteredModel.owner_id == user.id)
    return [view(x) for x in db.scalars(query).all()]
@router.post("")
def register(payload: ModelRegisterRequest, user: User = Depends(require_roles("admin", "researcher")), db: Session = Depends(get_db)):
    job = db.get(Job, payload.job_id)
    if not job or (job.owner_id != user.id and user.role != "admin") or job.status != "completed" or not job.result: raise DomainError(400, "任务尚未生成可注册的模型", code="MODEL_JOB_NOT_COMPLETED", field="job_id")
    existing = db.scalar(select(RegisteredModel).where(RegisteredModel.job_id == job.id))
    if existing:
        raise DomainError(409, "这个训练任务已经注册了模型", code="MODEL_ALREADY_REGISTERED", field="job_id")
    item = RegisteredModel(id=uuid.uuid4().hex, name=payload.name, version=payload.version, job_id=job.id, artifact_uri=job.result["artifact_uri"], metadata_json={**job.result, "config": job.config, **payload.metadata}, owner_id=user.id)
    db.add(item)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise DomainError(409, "这个训练任务已经注册了模型", code="MODEL_ALREADY_REGISTERED", field="job_id")
    db.refresh(item)
    return view(item)

@router.delete("/{model_id}")
def unregister(model_id: str, user: User = Depends(require_roles("admin", "researcher")), db: Session = Depends(get_db)):
    item = db.get(RegisteredModel, model_id)
    if not item or (item.owner_id != user.id and user.role != "admin"):
        raise DomainError(404, "模型不存在", code="MODEL_NOT_FOUND")
    cache_root = (settings.data_root / "cache" / "models").resolve()
    cached_artifact = (cache_root / f"{item.id}-{Path(item.artifact_uri).name}").resolve()
    db.query(Prediction).filter(Prediction.model_id == item.id).delete(synchronize_session=False)
    db.delete(item)
    db.commit()
    if cached_artifact.parent == cache_root and cached_artifact.exists():
        cached_artifact.unlink()
    return {"id": model_id, "status": "unregistered"}

@router.patch("/{model_id}")
def rename_model(model_id: str, payload: RenameItemRequest, user: User = Depends(require_roles("admin", "researcher")), db: Session = Depends(get_db)):
    item = db.get(RegisteredModel, model_id)
    if not item or (item.owner_id != user.id and user.role != "admin"):
        raise DomainError(404, "模型不存在", code="MODEL_NOT_FOUND")
    name = payload.name.strip()
    if not name:
        raise DomainError(422, "名称不能为空", code="NAME_REQUIRED", field="name")
    item.name = name
    db.commit(); db.refresh(item)
    return view(item)
@router.post("/{model_id}/activate")
def activate(model_id: str, user: User = Depends(require_roles("admin", "researcher")), db: Session = Depends(get_db)):
    item = db.get(RegisteredModel, model_id)
    if not item or (item.owner_id != user.id and user.role != "admin"): raise DomainError(404, "模型不存在", code="MODEL_NOT_FOUND")
    query = select(RegisteredModel).where(RegisteredModel.name == item.name)
    if user.role != "admin": query = query.where(RegisteredModel.owner_id == user.id)
    for other in db.scalars(query).all(): other.is_active = False
    item.is_active = True; db.commit(); return view(item)
