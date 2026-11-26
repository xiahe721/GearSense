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
from app.services import imports as imports_service
from app.services import jobs as jobs_service
from app.ml.plan_resolver import plan_schema, resolve_plan, snapshot_from_version
from app.ml.dataset_spec import DatasetSpecError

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
    """A v2 training-plan proposal built from what the dataset supports."""
    from app.contracts import PlanV2

    schema = datasets_service.plan_schema_for(db, version_id)
    if task_type not in {item["id"] for item in schema.get("tasks", [])}:
        raise DomainError(422, f"未知的任务类型: {task_type}", code="TASK_TYPE_UNKNOWN", field="task_type")
    task = next(item for item in schema["tasks"] if item["id"] == task_type)
    if not task["available"]:
        raise DomainError(422, str(task["reason"]), code="TASK_TYPE_UNAVAILABLE", field="task_type")
    family = "compound" if task_type == "multilabel" else schema["defaults"]["family"]
    family_def = next(item for item in schema["representations"][0]["families"] if item["id"] == family)
    groups = [
        {
            "id": group["id"],
            "enabled": True,
            "channels": [channel["index"] for channel in schema["dataset"]["channels"]],
            "features": [],
            "params": {param["id"]: param.get("default") for param in group.get("params", [])},
        }
        for group in family_def.get("groups", [])
    ]
    model_id = schema["defaults"]["model_id"] if task_type == "single" else "random_forest"
    plan = PlanV2.model_validate(
        {
            "dataset_version_id": version_id,
            "task": {"type": task_type},
            "representation": {
                "kind": "features",
                "features": {
                    "family": family,
                    "channels": [channel["index"] for channel in schema["dataset"]["channels"]],
                    "groups": groups,
                },
            },
            "model": {"model_id": model_id, "params": {}},
        }
    )
    from app.db.models import DatasetVersion

    dataset = db.get(DatasetVersion, version_id)
    if not dataset:
        raise DomainError(404, "数据集版本不存在", code="DATASET_NOT_FOUND")
    resolved = resolve_plan(plan, snapshot_from_version(dataset), purpose="preview")
    model = next((item for item in schema["models"] if item["id"] == model_id), {"id": model_id, "label": model_id})
    return {
        "kind": "training_plan",
        "dataset": {
            "version_id": version_id,
            "segments": schema["dataset"].get("segment_count", 0),
            "files": schema["dataset"].get("file_count", 0),
            "classes": schema["dataset"].get("class_count", 0),
        },
        "plan": plan.model_dump(),
        "route": resolved.route,
        "feature_mode": {"id": family, "label": family_def.get("label", family), "dimension": resolved.dimension},
        "model": {"id": model_id, "label": model["label"]},
        "split": {"id": plan.split.strategy, "label": plan.split.strategy},
        "requirements": [],
        "notes": [item["message"] for item in resolved.warnings],
        "blocked": [item["message"] for item in resolved.blockers],
    }




MAX_PROBE_FILES = 20


def import_probe(db: Session, user: User, upload_id: str) -> dict:
    """Columns, hints, and filename guesses for an upload session.

    Bounded on purpose: the assistant only needs the shape of the files to
    choose a mapping, not every row.
    """
    probed = imports_service.probe(upload_id, user)
    return {
        "file_count": probed.get("file_count"),
        "files": [
            {
                key: item.get(key)
                for key in (
                    "file",
                    "kind",
                    "size_bytes",
                    "columns",
                    "numeric_columns",
                    "suggested_label",
                    "suggested_labels",
                    "suggested_metadata",
                    "error",
                )
                if item.get(key) not in (None, [], "")
            }
            for item in (probed.get("files") or [])[:MAX_PROBE_FILES]
        ],
        "hints": probed.get("hints") or [],
    }


def propose_import_mapping(
    db: Session,
    user: User,
    upload_id: str,
    channel_columns: list[str],
    sample_rate_hz: float,
    window_length: int = 2048,
    hop_length: int | None = None,
    label_column: str | None = None,
    task_type: str = "single",
    files: list[str] | None = None,
    file_labels: dict[str, str] | None = None,
    channel_roles: dict[str, str] | None = None,
) -> dict:
    """Validate a mapping by dry-running it, and return it as a proposal.

    The dry run is the real import pipeline writing to a temporary directory, so
    a proposal that comes back is one the import would actually accept. Nothing
    is registered; the caller decides whether to apply it.
    """
    if task_type not in {"single", "multilabel"}:
        raise DomainError(422, f"未知的任务类型: {task_type}", code="TASK_TYPE_UNKNOWN", field="task_type")
    if not channel_columns:
        raise DomainError(422, "至少需要一个通道列", code="CHANNEL_COLUMNS_REQUIRED", field="channel_columns")
    mapping: dict[str, Any] = {
        "channel_columns": list(channel_columns),
        "sample_rate_hz": float(sample_rate_hz),
        "window_length": int(window_length),
        "hop_length": int(hop_length or window_length),
        "task_type": task_type,
    }
    if label_column:
        mapping["label_column"] = label_column
    if files:
        mapping["files"] = list(files)
    if file_labels:
        mapping["file_labels"] = dict(file_labels)
    if channel_roles:
        mapping["channel_metadata"] = {channel: {"role": role} for channel, role in channel_roles.items()}

    preview = imports_service.preview(
        upload_id,
        {"mapping": {**mapping, "preview_only": True, "preview_max_samples": 65536, "preview_max_files": 12}},
        user,
    )
    overview = preview.get("overview") or {}
    return {
        "kind": "import_mapping",
        "upload_id": upload_id,
        "mapping": mapping,
        "file_labels": dict(file_labels or {}),
        "channel_roles": dict(channel_roles or {}),
        "preview": {
            "segments": overview.get("segment_count"),
            "files": overview.get("file_count"),
            "channels": overview.get("channel_count"),
            "classes": overview.get("classes") or [],
            "window": overview.get("window"),
            "sample_rate_hz": overview.get("sample_rate_hz"),
            "duration_s": overview.get("duration_s"),
            "sampled": True,
        },
        "notes": [
            "预览使用前 12 个文件和 65536 个采样点，实际导入会处理全部数据",
            "这只是提议：应用后仍由导入向导提交",
        ],
    }




def _next_experiment_v2(db, user, job, card, config, model_id, feature_mode, split_strategy):
    from app.insights import next as next_steps
    from app.contracts import PlanV2
    from app.ml.feature_plan import build_feature_plan
    from app.ml.plan_resolver import resolve_plan, snapshot_from_version
    from app.db.models import DatasetVersion

    dataset = db.get(DatasetVersion, config.get("dataset_version_id"))
    if not dataset:
        raise DomainError(404, "数据集版本不存在", code="DATASET_NOT_FOUND")
    base = PlanV2.model_validate(config["plan"])
    capabilities = datasets_service.capabilities_for(db, base.dataset_version_id)
    pseudo = {
        "task_type": base.task.type,
        "model_id": base.model.model_id,
        "multi_model": base.model.model_id,
        "feature_mode": base.representation.features.family if base.representation.features else "compound",
        "split_strategy": base.split.strategy,
    }
    actions = next_steps.recommend(card, capabilities, pseudo)
    updated = dict(config["plan"])
    changes = []
    for action in actions:
        field = action["field"]
        value = action["value"]
        if model_id and field in {"model_id", "multi_model"}:
            continue
        if feature_mode and field == "feature_mode":
            continue
        if split_strategy and field == "split_strategy":
            continue
        if field == "model_id" or field == "multi_model":
            updated.setdefault("model", {})["model_id"] = value
        elif field == "split_strategy":
            updated.setdefault("split", {})["strategy"] = value
        elif field == "feature_mode":
            updated.setdefault("representation", {})["kind"] = "features"
            family = "compound" if value == "compound" else "manual"
            schema = datasets_service.plan_schema_for(db, base.dataset_version_id)
            family_def = next(item for item in schema["representations"][0]["families"] if item["id"] == family)
            updated["representation"]["features"] = {
                "family": family,
                "channels": [channel["index"] for channel in schema["dataset"]["channels"]],
                "groups": [
                    {
                        "id": group["id"],
                        "enabled": True,
                        "channels": [channel["index"] for channel in schema["dataset"]["channels"]],
                        "features": [],
                        "params": {param["id"]: param.get("default") for param in group.get("params", [])},
                    }
                    for group in family_def.get("groups", [])
                ],
            }
        changes.append(action)
    if model_id:
        updated.setdefault("model", {})["model_id"] = model_id
        changes.append({"field": "model_id", "value": model_id, "reason": "用户指定"})
    if split_strategy:
        updated.setdefault("split", {})["strategy"] = split_strategy
        changes.append({"field": "split_strategy", "value": split_strategy, "reason": "用户指定"})
    if feature_mode:
        family = "compound" if feature_mode == "compound" else "manual"
        schema = datasets_service.plan_schema_for(db, base.dataset_version_id)
        family_def = next(item for item in schema["representations"][0]["families"] if item["id"] == family)
        updated.setdefault("representation", {})["kind"] = "features"
        updated["representation"]["features"] = {
            "family": family,
            "channels": [channel["index"] for channel in schema["dataset"]["channels"]],
            "groups": [
                {
                    "id": group["id"],
                    "enabled": True,
                    "channels": [channel["index"] for channel in schema["dataset"]["channels"]],
                    "features": [],
                    "params": {param["id"]: param.get("default") for param in group.get("params", [])},
                }
                for group in family_def.get("groups", [])
            ],
        }
    candidate = PlanV2.model_validate({**updated, "dataset_version_id": base.dataset_version_id})
    resolved = resolve_plan(candidate, snapshot_from_version(dataset), purpose="preview")
    if resolved.blockers:
        raise DomainError(422, resolved.blockers[0]["message"], code=resolved.blockers[0]["code"])
    return {
        "kind": "training_plan",
        "source_job_id": job.id,
        "name": f"{base.name} · 迭代",
        "dataset": {
            "version_id": base.dataset_version_id,
            "segments": len(resolved.rows),
            "files": len({row.get("file") for row in resolved.rows}),
            "classes": len({row.get("cls") for row in resolved.rows}),
        },
        "plan": candidate.model_dump(),
        "route": resolved.route,
        "feature_mode": {
            "id": candidate.representation.features.family if candidate.representation.features else "compound",
            "label": candidate.representation.features.family if candidate.representation.features else "compound",
            "dimension": resolved.dimension,
        },
        "model": {"id": candidate.model.model_id, "label": candidate.model.model_id},
        "split": {"id": candidate.split.strategy, "label": candidate.split.strategy},
        "changes": changes,
        "requirements": [],
        "notes": [issue["message"] for issue in resolved.warnings],
        "blocked": [issue["message"] for issue in resolved.blockers],
    }


def propose_next_experiment(
    db: Session,
    user: User,
    job_id: str,
    model_id: str | None = None,
    feature_mode: str | None = None,
    split_strategy: str | None = None,
) -> dict:
    """A next-run config built from this run's diagnostics.

    Starts from the finished job's own config, applies the deterministic
    recommendations, lets the caller override a field, and validates the result
    against the dataset before returning it. Nothing is queued.
    """
    from app.insights import next_steps
    from app.services.jobs import validate_feature_request

    job = jobs_service.owned(db, job_id, user)
    if job.status != "completed" or not job.result:
        raise DomainError(409, "只有已完成的任务才能生成下一轮建议", code="JOB_NOT_COMPLETED")
    card = jobs_service.run_insights(db, job_id, user)
    config = dict(job.config or {})
    if int(config.get("schema_version") or 0) >= 2 and config.get("plan"):
        return _next_experiment_v2(db, user, job, card, config, model_id, feature_mode, split_strategy)
    version_id = str(config.get("dataset_version_id") or "")
    capabilities = datasets_service.capabilities_for(db, version_id)

    actions = next_steps.recommend(card, capabilities, config)
    overrides = {
        field: value
        for field, value in (
            ("model_id", model_id),
            ("feature_mode", feature_mode),
            ("split_strategy", split_strategy),
        )
        if value
    }
    updated = {**next_steps.apply_actions(config, actions), **overrides}
    updated["name"] = f"{config.get('name') or '未命名训练'} · 迭代"
    actions = [action for action in actions if action["field"] not in overrides]

    validate_feature_request(updated)
    plan = TrainingPlan.model_validate({**updated, "dataset_version_id": version_id})
    mode = next((item for item in capabilities["feature_modes"] if item["id"] == plan.feature_mode), None)
    split = next((item for item in capabilities["split_strategies"] if item["id"] == plan.split_strategy), None)
    model_id_value = plan.multi_model if plan.task_type == "multilabel" else plan.model_id
    catalogue = capabilities["multilabel_models"] if plan.task_type == "multilabel" else capabilities["models"]
    model = next((item for item in catalogue if item["id"] == model_id_value), {"label": model_id_value})
    return {
        "kind": "training_plan",
        "source_job_id": job.id,
        "name": updated["name"],
        "dataset": {
            "version_id": version_id,
            "segments": capabilities["summary"]["segment_count"],
            "files": capabilities["summary"]["file_count"],
            "classes": capabilities["summary"]["class_count"],
        },
        "plan": plan.model_dump(),
        "route": plan.route,
        "feature_mode": {
            "id": plan.feature_mode,
            "label": (mode or {}).get("label", plan.feature_mode),
            "dimension": (mode or {}).get("dimension"),
        },
        "model": {"id": model_id_value, "label": model["label"]},
        "split": {"id": plan.split_strategy, "label": (split or {}).get("label", plan.split_strategy)},
        "changes": actions,
        "requirements": [],
        "notes": [issue["message"] for issue in card.get("diagnostics") or []],
        "blocked": [],
    }


def plan_schema_for(db: Session, user: User, version_id: str) -> dict:
    """The same schema the wizard renders, including dataset-specific limits."""
    return datasets_service.plan_schema_for(db, version_id)


def preview_plan(db: Session, user: User, version_id: str, plan: dict) -> dict:
    """Resolve a draft without training or writing anything."""
    from app.contracts import PlanV2
    from app.db.models import DatasetVersion

    dataset = db.get(DatasetVersion, version_id)
    if not dataset:
        raise DomainError(404, "数据集版本不存在", code="DATASET_NOT_FOUND")
    snapshot = snapshot_from_version(dataset)
    resolved = resolve_plan(PlanV2.model_validate({**plan, "dataset_version_id": version_id}), snapshot, purpose="preview")
    return resolved.preview()


def validate_custom_code(kind: str, source: str, output_names: list[str] | None = None) -> dict:
    """Static validation plus one tiny sandbox call; never registers anything."""
    from app.custom_code.ast_guard import validate_feature_source, validate_transform_source
    from app.custom_code.sandbox import run_feature, run_transform
    import numpy as np

    if kind == "feature":
        if not output_names:
            raise DomainError(422, "自定义特征必须提供 output_names", code="CUSTOM_CODE_NAMES_REQUIRED")
        normalized = validate_feature_source(source, output_names)
        result = run_feature(normalized, np.zeros((32, 1), dtype=np.float32), output_names, {"sample_rate_hz": 12800})
        return {"kind": kind, "normalized": normalized, "sample": result}
    if kind == "transform":
        normalized = validate_transform_source(source)
        result = run_transform(normalized, np.zeros((32, 1), dtype=np.float32), {"sample_rate_hz": 12800})
        return {"kind": kind, "normalized": normalized, "shape": list(result.shape)}
    raise DomainError(422, "code kind 必须是 feature 或 transform", code="CUSTOM_CODE_KIND_INVALID")


def propose_plan_patch(
    db: Session,
    user: User,
    version_id: str,
    plan: dict,
    patch: list[dict] | None = None,
    notes: list[str] | None = None,
) -> dict:
    """Apply dot-path changes to a draft and validate the result."""
    import copy

    from app.contracts import PlanV2
    from app.db.models import DatasetVersion

    dataset = db.get(DatasetVersion, version_id)
    if not dataset:
        raise DomainError(404, "数据集版本不存在", code="DATASET_NOT_FOUND")
    updated = copy.deepcopy(plan)
    applied = []
    for change in patch or []:
        path = str(change.get("path") or "").strip(".")
        if not path:
            continue
        cursor = updated
        parts = path.split(".")
        for part in parts[:-1]:
            if isinstance(cursor, list):
                cursor = cursor[int(part)]
            else:
                cursor = cursor.setdefault(part, {})
        last = parts[-1]
        if isinstance(cursor, list):
            cursor[int(last)] = change.get("value")
        else:
            cursor[last] = change.get("value")
        applied.append({"path": path, "value": change.get("value")})
    candidate = PlanV2.model_validate({**updated, "dataset_version_id": version_id})
    resolved = resolve_plan(candidate, snapshot_from_version(dataset), purpose="preview")
    if resolved.blockers:
        raise DomainError(422, resolved.blockers[0]["message"], code=resolved.blockers[0]["code"])
    return {
        "kind": "plan_patch",
        "target": "plan",
        "patch": applied,
        "plan": candidate.model_dump(),
        "preview": resolved.preview(),
        "notes": notes or [],
    }


def propose_custom_code(kind: str, target: str, source: str, output_names: list[str] | None = None, notes: list[str] | None = None) -> dict:
    """Return a validated snippet as a proposal; execution stays with the user."""
    checked = validate_custom_code(kind, source, output_names)
    return {
        "kind": "custom_code",
        "target": target,
        "code_kind": kind,
        "source": checked["normalized"],
        "output_names": output_names or [],
        "notes": notes or [],
    }


TOOLS: dict[str, Callable[..., dict]] = {
    "plan_schema": plan_schema_for,
    "preview_plan": preview_plan,
    "validate_custom_code": validate_custom_code,
    "propose_custom_code": propose_custom_code,
    "propose_plan_patch": propose_plan_patch,
    "list_datasets": list_datasets,
    "dataset_card": dataset_card,
    "dataset_capabilities": dataset_capabilities,
    "list_jobs": list_jobs,
    "job_card": job_card,
    "suggest_training_plan": suggest_training_plan,
    "propose_next_experiment": propose_next_experiment,
    "import_probe": import_probe,
    "propose_import_mapping": propose_import_mapping,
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