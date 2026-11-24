from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.auth.dependencies import current_user, require_roles
from app.db.models import User
from app.db.session import get_db
from app.schemas.api import JobCreateRequest, JobRequest, RenameItemRequest
from app.services import jobs as jobs_service

router = APIRouter(prefix="/jobs", tags=["jobs"])
run_router = APIRouter(prefix="/runs", tags=["runs"])


@router.get("")
def list_jobs(user: User = Depends(current_user), db: Session = Depends(get_db)):
    return jobs_service.list_for(db, user)


@router.post("")
def create_job(payload: JobCreateRequest, user: User = Depends(require_roles("admin", "researcher")), db: Session = Depends(get_db)):
    return jobs_service.create_v2(payload, db, user)


@router.get("/{job_id}")
def get_job(job_id: str, user: User = Depends(current_user), db: Session = Depends(get_db)):
    return jobs_service.view(jobs_service.owned(db, job_id, user))


@router.get("/{job_id}/insights")
def job_insights(job_id: str, user: User = Depends(current_user), db: Session = Depends(get_db)):
    return jobs_service.run_insights(db, job_id, user)


@router.patch("/{job_id}")
def rename_job(job_id: str, payload: RenameItemRequest, user: User = Depends(require_roles("admin", "researcher")), db: Session = Depends(get_db)):
    return jobs_service.rename(job_id, payload.name, db, user)


@router.delete("/{job_id}")
def delete_job(job_id: str, user: User = Depends(require_roles("admin", "researcher")), db: Session = Depends(get_db)):
    return jobs_service.delete(job_id, db, user)


@router.post("/{job_id}/cancel")
def cancel_job(job_id: str, user: User = Depends(current_user), db: Session = Depends(get_db)):
    return jobs_service.cancel(job_id, db, user)


@router.post("/{job_id}/retry")
def retry_job(job_id: str, user: User = Depends(require_roles("admin", "researcher")), db: Session = Depends(get_db)):
    return jobs_service.retry(job_id, db, user)


@run_router.get("")
def list_runs(user: User = Depends(current_user), db: Session = Depends(get_db)):
    return jobs_service.list_for(db, user)


@run_router.get("/{job_id}")
def get_run(job_id: str, user: User = Depends(current_user), db: Session = Depends(get_db)):
    return jobs_service.view(jobs_service.owned(db, job_id, user))


@run_router.post("/{job_id}/cancel")
def cancel_run(job_id: str, user: User = Depends(current_user), db: Session = Depends(get_db)):
    return jobs_service.cancel(job_id, db, user)


@run_router.get("/{job_id}/insights")
def run_insights(job_id: str, user: User = Depends(current_user), db: Session = Depends(get_db)):
    return jobs_service.run_insights(db, job_id, user)


@run_router.post("/{job_id}/retry")
def retry_run(job_id: str, user: User = Depends(require_roles("admin", "researcher")), db: Session = Depends(get_db)):
    return jobs_service.retry(job_id, db, user)