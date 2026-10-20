import uuid
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session
from app.auth.dependencies import current_user, require_roles
from app.db.models import Job, RegisteredModel, User
from app.db.session import get_db
from app.schemas.api import ModelRegisterRequest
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
    if not job or (job.owner_id != user.id and user.role != "admin") or job.status != "completed" or not job.result: raise HTTPException(400, "任务尚未生成可注册的模型")
    existing = db.scalar(select(RegisteredModel).where(RegisteredModel.job_id == job.id))
    if existing:
        raise HTTPException(409, "这个训练任务已经注册了模型")
    item = RegisteredModel(id=uuid.uuid4().hex, name=payload.name, version=payload.version, job_id=job.id, artifact_uri=job.result["artifact_uri"], metadata_json={**job.result, "config": job.config, **payload.metadata}, owner_id=user.id)
    db.add(item)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise HTTPException(409, "这个训练任务已经注册了模型")
    db.refresh(item)
    return view(item)

@router.delete("/{model_id}")
def unregister(model_id: str, user: User = Depends(require_roles("admin", "researcher")), db: Session = Depends(get_db)):
    item = db.get(RegisteredModel, model_id)
    if not item or (item.owner_id != user.id and user.role != "admin"):
        raise HTTPException(404, "模型不存在")
    db.delete(item)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise HTTPException(409, "模型已有预测记录，无法注销")
    return {"id": model_id, "status": "unregistered"}
@router.post("/{model_id}/activate")
def activate(model_id: str, user: User = Depends(require_roles("admin", "researcher")), db: Session = Depends(get_db)):
    item = db.get(RegisteredModel, model_id)
    if not item or (item.owner_id != user.id and user.role != "admin"): raise HTTPException(404, "模型不存在")
    query = select(RegisteredModel).where(RegisteredModel.name == item.name)
    if user.role != "admin": query = query.where(RegisteredModel.owner_id == user.id)
    for other in db.scalars(query).all(): other.is_active = False
    item.is_active = True; db.commit(); return view(item)
