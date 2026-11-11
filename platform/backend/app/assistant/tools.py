"""Read-only tools the assistant may call.

Every tool wraps an existing service or insight function, so the assistant
cannot show a number the pages would not. The one non-read call,
``suggest_training_plan``, only computes a proposal: it never creates a job.

Tools return ``{"ok": True, "data": ...}`` or ``{"ok": False, "error": {...}}``
so a model can read a failure and retry instead of guessing from prose.
"""

from __future__ import annotations

from typing import Any, Callable

from sqlalchemy.orm import Session

from app.contracts import TrainingPlan, TrainingPlanError, require_consistent
from app.db.models import User
from app.errors import DomainError
from app.services import datasets as datasets_service
from app.services import jobs as jobs_service

DEFAULT_LIMIT = 20


def list_datasets(db: Session, user: User, limit: int = DEFAULT_LIMIT) -> dict:
    """Registered dataset versions, newest first."""
    return {
        "datasets": [
            {
                "id": item["id"],
                "name": item["name"],
                "dataset_id": item["dataset_id"],
                "version": item["version"],
                "status": item["status"],
                "segments": (item["manifest"].get("overview") or {}).get("segment_count"),
            }
            for item in datasets_service.list_versions(db)[: max(1, limit)]
        ]
    }


def dataset_card(db: Session, user: User, version_id: str) -> dict:
    """Shape, label shares, split totals, and quality checks for one dataset."""
    return datasets_service.dataset_insights(db, version_id)


def dataset_capabilities(db: Session, user: User, version_id: str) -> dict:
    """Task types, routes, models, feature modes, splits, and their availability."""
    return datasets_service.capabilities_for(db, version_id)


def list_jobs(db: Session, user: User, limit: int = DEFAULT_LIMIT) -> dict:
    """Training runs visible to this user, newest first."""
    return {"jobs": jobs_service.list_for(db, user)[: max(1, limit)]}


def job_card(db: Session, user: User, job_id: str) -> dict:
    """Metrics, per-class recall, confusions, and diagnostics for one run."""
    return jobs_service.run_insights(db, job_id, user)


def suggest_training_plan(db: Session, user: User, version_id: str, task_type: str = "single") -> dict:
    """A training plan proposal built from what the dataset supports.

    Read-only: the caller decides whether to create a job with it.
    """
    capabilities = datasets_service.capabilities_for(db, version_id)
    if task_type not in capabilities.get("defaults", {}):
        raise DomainError(422, f"未知的任务类型: {task_type}", code="TASK_TYPE_UNKNOWN", field="task_type")
    task = next(item for item in capabilities["task_types"] if item["id"] == task_type)
    if not task["available"]:
        raise DomainError(422, str(task["reason"]), code="TASK_TYPE_UNAVAILABLE", field="task_type")
    plan = TrainingPlan.model_validate(
        {"dataset_version_id": version_id, "task_type": task_type, **capabilities["defaults"][task_type]}
    )
    try:
        require_consistent(plan)
    except TrainingPlanError as exc:
        raise DomainError(422, str(exc), code="PLAN_INCONSISTENT") from exc
    return {
        "plan": plan.model_dump(),
        "route": plan.route,
        "requirements": task["requirements"],
        "notes": [
            f"{item['id']}: {item['reason']}"
            for item in capabilities["split_strategies"]
            if not item["available"] and task_type in item["task_types"]
        ],
        "blocked": [
            f"{item['id']}: {item['reason']}"
            for item in capabilities["trainers"] + capabilities["feature_modes"]
            if not item["available"]
        ],
    }


TOOLS: dict[str, Callable[..., dict]] = {
    "list_datasets": list_datasets,
    "dataset_card": dataset_card,
    "dataset_capabilities": dataset_capabilities,
    "list_jobs": list_jobs,
    "job_card": job_card,
    "suggest_training_plan": suggest_training_plan,
}


def invoke(user_id: str, name: str, arguments: dict[str, Any]) -> dict:
    """Run one tool as a specific user, opening its own database session."""
    from app.db.session import SessionLocal

    function = TOOLS.get(name)
    if function is None:
        return _error("TOOL_UNKNOWN", f"未知工具: {name}")
    with SessionLocal() as db:
        user = db.get(User, user_id)
        if user is None or not user.is_active:
            return _error("AUTH_EXPIRED", "登录已过期")
        try:
            return {"ok": True, "data": function(db, user, **arguments)}
        except DomainError as exc:
            return _error(exc.code, str(exc.detail))
        except TypeError as exc:
            return _error("TOOL_ARGUMENTS_INVALID", f"参数不匹配: {exc}")


def _error(code: str, message: str) -> dict:
    return {"ok": False, "error": {"code": code, "message": message}}