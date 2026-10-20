import uuid
from datetime import datetime, timedelta, timezone
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session
from app.auth.dependencies import current_user, require_roles
from app.db.models import DatasetVersion, Job, User, Workflow
from app.db.session import get_db
from app.jobs.queue import enqueue, event
from app.schemas.api import JobRequest

router = APIRouter(prefix="/jobs", tags=["jobs"])
run_router = APIRouter(prefix="/runs", tags=["runs"])
def view(job: Job): return {"id": job.id, "kind": job.kind, "status": job.status, "progress": job.progress, "stage": job.stage, "config": job.config, "result": job.result, "error": job.error, "cancel_requested": job.cancel_requested, "owner_id": job.owner_id, "created_at": job.created_at, "updated_at": job.updated_at}


def recover_stale_jobs(db: Session, max_age_minutes: int = 15) -> int:
    cutoff = datetime.now(timezone.utc) - timedelta(minutes=max_age_minutes)
    stale = db.scalars(select(Job).where(Job.status.in_(("queued", "running")), Job.updated_at < cutoff)).all()
    recovered = []
    for job in stale:
        job.status = "queued"
        job.progress = 0
        job.stage = "重新排队"
        job.cancel_requested = False
        recovered.append(job.id)
    if recovered:
        db.commit()
        for job_id in recovered:
            try:
                enqueue(job_id)
            except Exception:
                # Keep the durable queued state; the next startup can retry it.
                pass
    return len(recovered)

@router.get("")
def list_jobs(user: User = Depends(current_user), db: Session = Depends(get_db)):
    query = select(Job).order_by(Job.created_at.desc())
    if user.role != "admin": query = query.where(Job.owner_id == user.id)
    return [view(x) for x in db.scalars(query).all()]

@router.post("")
def create_job(payload: JobRequest, user: User = Depends(require_roles("admin", "researcher")), db: Session = Depends(get_db)):
    dataset = db.get(DatasetVersion, payload.dataset_version_id)
    if not dataset: raise HTTPException(404, "数据集版本不存在")
    if payload.workflow_id:
        workflow = db.get(Workflow, payload.workflow_id)
        if not workflow or (workflow.owner_id != user.id and user.role != "admin"):
            raise HTTPException(404, "工作流不存在")
    config = payload.model_dump(); config["dataset_id"] = dataset.dataset_id; config["dataset_path"] = dataset.source_uri; config["dataset_name"] = dataset.name; config["dataset_manifest"] = dataset.manifest
    job = Job(id=uuid.uuid4().hex, config=config, owner_id=user.id, stage="排队中"); db.add(job); db.commit(); db.refresh(job); enqueue(job.id); return view(job)

@router.get("/{job_id}")
def get_job(job_id: str, user: User = Depends(current_user), db: Session = Depends(get_db)):
    job = db.get(Job, job_id)
    if not job or (job.owner_id != user.id and user.role != "admin"): raise HTTPException(404, "任务不存在")
    return view(job)

@router.post("/{job_id}/cancel")
def cancel_job(job_id: str, user: User = Depends(current_user), db: Session = Depends(get_db)):
    job = db.get(Job, job_id)
    if not job or (job.owner_id != user.id and user.role != "admin"): raise HTTPException(404, "任务不存在")
    job.cancel_requested = True; event(job_id).set(); job.stage = "正在取消"; db.commit(); return view(job)

@router.post("/{job_id}/retry")
def retry_job(job_id: str, user: User = Depends(require_roles("admin", "researcher")), db: Session = Depends(get_db)):
    job = db.get(Job, job_id)
    if not job or (job.owner_id != user.id and user.role != "admin"):
        raise HTTPException(404, "任务不存在")
    if job.status not in {"failed", "cancelled"}:
        raise HTTPException(409, "只有失败或已取消的任务可以重试")
    config = dict(job.config)
    config["retry_of"] = job.id
    retry = Job(id=uuid.uuid4().hex, config=config, owner_id=user.id, stage="排队中")
    db.add(retry); db.commit(); db.refresh(retry); enqueue(retry.id); return view(retry)

@run_router.get("")
def list_runs(user: User = Depends(current_user), db: Session = Depends(get_db)):
    return list_jobs(user, db)

@run_router.get("/{job_id}")
def get_run(job_id: str, user: User = Depends(current_user), db: Session = Depends(get_db)):
    return get_job(job_id, user, db)

@run_router.post("/{job_id}/cancel")
def cancel_run(job_id: str, user: User = Depends(current_user), db: Session = Depends(get_db)):
    return cancel_job(job_id, user, db)

@run_router.post("/{job_id}/retry")
def retry_run(job_id: str, user: User = Depends(require_roles("admin", "researcher")), db: Session = Depends(get_db)):
    return retry_job(job_id, user, db)
