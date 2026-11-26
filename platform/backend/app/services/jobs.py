"""Training job use cases: validate, persist, queue, cancel, retry."""

from __future__ import annotations

import shutil
import uuid
from datetime import datetime, timedelta, timezone

from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import settings
from app.contracts import TrainingPlan, TrainingPlanError, require_consistent
from app.db.models import DatasetVersion, Job, RegisteredModel, User, Workflow
from app.errors import DomainError, message_for_validation
from app.insights import run_card
from app.jobs.queue import enqueue, event
from app.ml.plan_resolver import resolve_plan, snapshot_from_version
from app.ml.dataset_spec import DatasetSpecError, dataset_spec_from_config
from app.ml.feature_registry import FeatureSelectionError, resolve_channels, resolve_selection
from app.ml.multilabel import CANDIDATE_MODELS
from app.schemas.api import JobCreateRequest, JobRequest


def view(job: Job) -> dict:
    return {"id": job.id, "kind": job.kind, "status": job.status, "progress": job.progress, "stage": job.stage, "config": job.config, "result": job.result, "error": job.error, "cancel_requested": job.cancel_requested, "owner_id": job.owner_id, "created_at": job.created_at, "updated_at": job.updated_at}


def _plan_error(error: ValidationError) -> DomainError:
    message, field = message_for_validation(error)
    return DomainError(422, message, code="PLAN_INVALID", field=field)


def validate_feature_request(config: dict) -> None:
    """Reject a plan the dataset or the route cannot run, before queueing."""
    try:
        plan = TrainingPlan.model_validate(config)
    except ValidationError as exc:
        raise _plan_error(exc) from exc
    try:
        require_consistent(plan)
    except TrainingPlanError as exc:
        raise DomainError(422, str(exc), code="PLAN_INCONSISTENT") from exc
    if plan.task_type == "multilabel" and plan.multi_model not in {None, "auto"} | set(CANDIDATE_MODELS):
        raise DomainError(422, f"未知的复合故障模型: {plan.multi_model}", code="MODEL_UNKNOWN", field="multi_model")
    # ``feature_mode`` keeps its old meaning: omitted means the route's default.
    mode = config.get("feature_mode") or ("compound" if plan.task_type == "multilabel" else plan.feature_mode)
    try:
        spec = dataset_spec_from_config(config)
        if plan.route == "cnn":
            resolve_channels(spec, plan.channels)
        else:
            resolve_selection(mode, spec, plan.feature_groups, plan.channels)
    except (DatasetSpecError, FeatureSelectionError) as exc:
        raise DomainError(422, str(exc), code="FEATURE_SELECTION_INVALID") from exc


def summary(job: Job) -> dict:
    config = dict(job.config or {})
    plan = config.get("plan") or {}
    snapshot = config.get("dataset_snapshot") or {}
    result = dict(job.result or {})
    task_type = (plan.get("task") or {}).get("type") or config.get("task_type") or "single"
    model_id = (plan.get("model") or {}).get("model_id") or config.get("model_id")
    return {
        "id": job.id,
        "kind": job.kind,
        "status": job.status,
        "progress": job.progress,
        "stage": job.stage,
        "name": config.get("name") or plan.get("name") or job.id,
        "dataset_name": snapshot.get("name") or config.get("dataset_name"),
        "task_type": task_type,
        "model": result.get("model") or model_id,
        "config": {
            "name": config.get("name") or plan.get("name") or job.id,
            "dataset_id": snapshot.get("dataset_id"),
            "dataset_name": snapshot.get("name") or config.get("dataset_name"),
            "model_id": model_id,
            "task_type": task_type,
        },
        "created_at": job.created_at,
        "updated_at": job.updated_at,
        "owner_id": job.owner_id,
        "cancel_requested": job.cancel_requested,
    }


def list_for(db: Session, user: User) -> list[dict]:
    query = select(Job).order_by(Job.created_at.desc())
    if user.role != "admin":
        query = query.where(Job.owner_id == user.id)
    return [summary(x) for x in db.scalars(query).all()]


def owned(db: Session, job_id: str, user: User) -> Job:
    job = db.get(Job, job_id)
    if not job or (job.owner_id != user.id and user.role != "admin"):
        raise DomainError(404, "任务不存在", code="JOB_NOT_FOUND")
    return job


def create_v2(payload: JobCreateRequest, db: Session, user: User) -> dict:
    dataset = db.get(DatasetVersion, payload.plan.dataset_version_id)
    if not dataset:
        raise DomainError(404, "数据集版本不存在", code="DATASET_NOT_FOUND")
    if payload.workflow_id:
        workflow = db.get(Workflow, payload.workflow_id)
        if not workflow or (workflow.owner_id != user.id and user.role != "admin"):
            raise DomainError(404, "工作流不存在", code="WORKFLOW_NOT_FOUND")
    snapshot = snapshot_from_version(dataset)
    try:
        resolved = resolve_plan(payload.plan, snapshot, purpose="submit")
    except DomainError:
        raise
    if resolved.blockers:
        first = resolved.blockers[0]
        raise DomainError(422, first["message"], code=first["code"])
    config = {
        "schema_version": 2,
        "name": payload.name,
        "plan": payload.plan.model_dump(),
        "dataset_snapshot": snapshot.model_dump(),
        "dataset_version_id": payload.plan.dataset_version_id,
        "task_type": payload.plan.task.type,
        "model_id": payload.plan.model.model_id,
    }
    job = Job(id=uuid.uuid4().hex, config=config, owner_id=user.id, stage="排队中")
    db.add(job)
    db.commit()
    db.refresh(job)
    enqueue(job.id)
    return view(job)


def create(payload: JobRequest, db: Session, user: User) -> dict:
    dataset = db.get(DatasetVersion, payload.dataset_version_id)
    if not dataset:
        raise DomainError(404, "数据集版本不存在", code="DATASET_NOT_FOUND")
    if payload.workflow_id:
        workflow = db.get(Workflow, payload.workflow_id)
        if not workflow or (workflow.owner_id != user.id and user.role != "admin"):
            raise DomainError(404, "工作流不存在", code="WORKFLOW_NOT_FOUND")
    config = payload.model_dump()
    config["dataset_id"] = dataset.dataset_id
    config["dataset_path"] = dataset.source_uri
    config["dataset_name"] = dataset.name
    config["dataset_manifest"] = dataset.manifest
    validate_feature_request(config)
    job = Job(id=uuid.uuid4().hex, config=config, owner_id=user.id, stage="排队中")
    db.add(job)
    db.commit()
    db.refresh(job)
    enqueue(job.id)
    return view(job)


def rename(job_id: str, name: str, db: Session, user: User) -> dict:
    job = owned(db, job_id, user)
    name = name.strip()
    if not name:
        raise DomainError(422, "名称不能为空", code="NAME_REQUIRED", field="name")
    job.config = {**(job.config or {}), "name": name}
    db.commit()
    db.refresh(job)
    return view(job)


def delete(job_id: str, db: Session, user: User) -> dict:
    job = owned(db, job_id, user)
    if job.status in {"queued", "running"}:
        raise DomainError(409, "训练任务仍在运行，无法删除", code="JOB_RUNNING")
    if db.scalar(select(RegisteredModel.id).where(RegisteredModel.job_id == job_id)):
        raise DomainError(409, "请先删除该训练任务注册的模型", code="JOB_HAS_MODEL")
    artifact_root = (settings.data_root / "artifacts" / "runs").resolve()
    artifact_directory = (artifact_root / job.id).resolve()
    if artifact_directory.parent != artifact_root:
        raise DomainError(400, "任务文件路径无效", code="JOB_ARTIFACT_INVALID")
    remote_artifact = (job.result or {}).get("artifact_uri")
    db.delete(job)
    db.commit()
    if artifact_directory.exists():
        shutil.rmtree(artifact_directory)
    if isinstance(remote_artifact, str) and remote_artifact.startswith("s3://"):
        from app.storage.object_store import delete_uri

        try:
            delete_uri(remote_artifact)
        except Exception:
            # The database record is already gone; a transient object-store
            # failure must not make the delete endpoint lie about it.
            pass
    return {"id": job_id, "status": "deleted"}


def cancel(job_id: str, db: Session, user: User) -> dict:
    job = owned(db, job_id, user)
    job.cancel_requested = True
    event(job_id).set()
    job.stage = "正在取消"
    db.commit()
    return view(job)


def retry(job_id: str, db: Session, user: User) -> dict:
    job = owned(db, job_id, user)
    if int((job.config or {}).get("schema_version") or 0) < 2:
        raise DomainError(422, "旧版训练记录不能重试；请用新 Wizard 重新配置", code="LEGACY_JOB_NOT_RETRYABLE")
    retry = Job(
        id=uuid.uuid4().hex,
        config=dict(job.config or {}),
        owner_id=user.id,
        stage="排队中",
    )
    db.add(retry)
    db.commit()
    db.refresh(retry)
    enqueue(retry.id)
    return view(retry)



def run_insights(db: Session, job_id: str, user: User) -> dict:
    """Run card for one job, compared with the previous completed run on the same data."""
    job = owned(db, job_id, user)
    baseline = None
    if job.status == "completed":
        siblings = db.scalars(
            select(Job)
            .where(Job.status == "completed", Job.created_at < job.created_at)
            .order_by(Job.created_at.desc())
            .limit(50)
        ).all()
        job_config = job.config or {}
        plan = job_config.get("plan") or {}
        dataset_id = job_config.get("dataset_version_id") or plan.get("dataset_version_id")
        task_type = str((plan.get("task") or {}).get("type") or job_config.get("task_type") or "single")
        baseline = next(
            (
                other
                for other in siblings
                if (
                    (other.config or {}).get("dataset_version_id")
                    or ((other.config or {}).get("plan") or {}).get("dataset_version_id")
                ) == dataset_id
                and str(
                    ((other.config or {}).get("plan") or {}).get("task", {}).get("type")
                    or (other.config or {}).get("task_type")
                    or "single"
                ) == task_type
            ),
            None,
        )
    return run_card(job, baseline)


def recover_stale_jobs(db: Session, max_age_minutes: int = 15) -> int:
    """Requeue jobs whose worker vanished while they were running."""
    cutoff = datetime.now(timezone.utc) - timedelta(minutes=max_age_minutes)
    stale = db.scalars(select(Job).where(Job.status.in_(("queued", "running")), Job.updated_at < cutoff)).all()
    recovered = []
    for job in stale:
        if job.cancel_requested:
            job.status = "cancelled"
            job.stage = "已取消"
            job.progress = 100
            continue
        job.status = "queued"
        job.progress = 0
        job.stage = "重新排队"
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