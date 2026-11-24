from __future__ import annotations
from datetime import datetime, timezone
from pathlib import Path
from app.config import settings
from app.db.models import Job
from app.db.session import SessionLocal
from app.jobs.queue import event
from app.ml.training_v2 import train_v2
from app.ml.trainers import train
from app.storage.object_store import enabled as object_storage_enabled, upload_file

class _DbCancellation:
    """Cancellation flag owned by the database, shared by API and worker."""

    def __init__(self, db, job_id: str):
        self.db = db
        self.job_id = job_id

    def is_set(self) -> bool:
        self.db.expire_all()
        job = self.db.get(Job, self.job_id)
        return bool(job and job.cancel_requested)


def run(job_id: str):
    db = SessionLocal(); job = db.get(Job, job_id)
    if not job: db.close(); return
    cancel = _DbCancellation(db, job_id); job.status = "running"; job.stage = "准备数据"; job.progress = 2; db.commit()
    def progress(value, stage):
        current = db.get(Job, job_id)
        if current and current.cancel_requested: raise RuntimeError("任务已取消")
        if current: current.progress = value; current.stage = stage; current.updated_at = datetime.now(timezone.utc); db.commit()
    try:
        runner = train_v2 if int((job.config or {}).get("schema_version") or 0) >= 2 else train
        result = runner(job.config, settings.data_root / "artifacts" / "runs" / job_id, progress, cancel)
        if object_storage_enabled():
            local_artifact = Path(result["artifact_uri"])
            result["artifact_uri"] = upload_file(local_artifact, f"artifacts/runs/{job_id}/{local_artifact.name}")
        current = db.get(Job, job_id); current.status = "completed"; current.progress = 100; current.stage = "已完成"; current.result = result; db.commit()
    except Exception as exc:
        current = db.get(Job, job_id)
        if current: current.status = "cancelled" if cancel.is_set() else "failed"; current.progress = 100 if cancel.is_set() else 0; current.stage = "已取消" if cancel.is_set() else "失败"; current.error = str(exc); db.commit()
    finally: db.close()