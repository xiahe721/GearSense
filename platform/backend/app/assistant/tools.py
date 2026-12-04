"""Tools the assistant may call.

Every tool wraps an existing service or resolver, so the assistant cannot show a
number the pages would not. Proposing tools only return a proposal: none of them
creates a job, writes a dataset, or touches a draft.

Tools return ``{"ok": True, "data": ...}`` or ``{"ok": False, "error": {code,
message, hint, details}}``. The hint and details exist for the model: a failed
call must be repairable without guessing.
"""

from __future__ import annotations

import dataclasses
import logging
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

log = logging.getLogger(__name__)

DEFAULT_LIMIT = 20

#: hints for service errors that carry no hint of their own; the model reads
#: these before retrying, so they must name the next action
ERROR_HINTS = {
    "DATASET_NOT_FOUND": "调用 list_datasets 取有效的数据集版本 id；不要凭记忆填 id",
    "DATASET_SPEC_INCOMPLETE": "数据集缺少采样率或通道元数据；请用户重新导入并在映射里填写采样率",
    "NO_TRAINABLE_ROWS": "当前过滤条件没有匹配任何窗口；放宽 class_filter / group_filter / metadata_filter 后再预览",
    "FEATURE_SELECTION_INVALID": "先调用 plan_schema 查看可用的特征族、特征组与通道范围，再调整 representation",
    "FEATURE_CHANNEL_INVALID": "通道下标从 0 开始，且必须小于通道总数；见 plan_schema.dataset.channels",
    "PREPROCESS_INVALID": "预处理链顺序固定：trim 在最前、normalize 在最后；检查参数单位（秒/Hz）",
    "MODEL_INVALID": "模型 id 或参数不在目录内；先看 plan_schema.models[].params 的默认值与范围",
    "SPLIT_INVALID": "复合故障只能使用 file_temporal 或 file_disjoint；比例之和应为 1",
    "CUSTOM_CODE_DISABLED": "该部署关闭了自定义代码；建议改用内置特征族，或请管理员设置 A6_CUSTOM_CODE_ENABLED=1",
    "PLAN_INCONSISTENT": "任务、表征与切分的组合不成立；例如多标签不能配 CWT 尺度图",
    "SEARCH_NOT_SUPPORTED": "CNN 路线没有超参数搜索；把 model.search.mode 设为 none",
    "JOB_NOT_COMPLETED": "只有已完成的任务才能分析或生成下一轮建议",
}

#: draft roots a plan patch may touch; anything else is a typo or an attempt to
#: escape the plan's schema
PATCH_ROOTS = (
    "name",
    "seed",
    "dataset_scope",
    "task",
    "representation",
    "preprocessing",
    "split",
    "model",
)


@dataclasses.dataclass(frozen=True)
class ToolContext:
    """What the assistant is looking at, supplied by the request, not the model."""

    user_id: str
    dataset_version_id: str | None = None
    step: str | None = None
    plan_draft: dict[str, Any] | None = None
    draft_rev: str | None = None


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


def dataset_summary(db: Session, user: User, version_id: str) -> dict:
    """Compact v2 capability view: what this dataset can train, and why not.

    The full widget metadata lives in ``plan_schema``; this is the short answer
    an assistant can quote without pulling the whole form description.
    """
    schema = datasets_service.plan_schema_for(db, version_id)
    families = [
        {
            "id": family["id"],
            "label": family.get("label"),
            "available": family.get("available", True),
            "reason": family.get("reason"),
        }
        for representation in schema["representations"]
        if representation["id"] == "features"
        for family in representation.get("families", [])
    ]
    representations = [
        {"id": item["id"], "available": item.get("available", True), "reason": item.get("reason")}
        for item in schema["representations"]
    ]
    return {
        "dataset": schema["dataset"],
        "tasks": schema["tasks"],
        "representations": representations,
        "families": families,
        "models": [
            {"id": model["id"], "label": model.get("label"), "available": model.get("available", True)}
            for model in schema["models"]
        ],
        "splits": [
            {"id": split["id"], "label": split.get("label"), "available": split.get("available", True), "reason": split.get("reason")}
            for split in schema["splits"]
        ],
        "limits": schema["limits"],
        "custom_code_enabled": schema.get("custom_code_enabled", False),
        "defaults": schema.get("defaults", {}),
    }


def list_jobs(db: Session, user: User, limit: int = DEFAULT_LIMIT) -> dict:
    """Training runs visible to this user, newest first."""
    return {"jobs": jobs_service.list_for(db, user)[: max(1, limit)]}


def job_card(db: Session, user: User, job_id: str) -> dict:
    """Metrics, per-class recall, confusions, and diagnostics for one run."""
    return jobs_service.run_insights(db, job_id, user)


def suggest_training_plan(
    db: Session,
    user: User,
    version_id: str,
    task_type: str = "single",
    _context: ToolContext | None = None,
) -> dict:
    """A whole v2 plan built from what the dataset supports.

    Used when the user wants a baseline from scratch. When a draft exists, the
    result also carries the field-level diff so the UI (and the explanation) can
    show what would change.
    """
    from app.contracts import PlanV2

    schema = datasets_service.plan_schema_for(db, version_id)
    if task_type not in {item["id"] for item in schema.get("tasks", [])}:
        raise DomainError(
            422,
            f"未知的任务类型: {task_type}",
            code="TASK_TYPE_UNKNOWN",
            hint=f"可用任务：{'、'.join(item['id'] for item in schema['tasks'])}",
            field="task_type",
        )
    task = next(item for item in schema["tasks"] if item["id"] == task_type)
    if not task["available"]:
        raise DomainError(
            422,
            str(task["reason"]),
            code="TASK_TYPE_UNAVAILABLE",
            hint="该数据集没有故障标签；改用 single，或先补充带故障标签的数据",
            field="task_type",
        )
    family = "compound" if task_type == "multilabel" else schema["defaults"]["family"]
    family_def = next(item for item in schema["representations"][0]["families"] if item["id"] == family)
    groups = _default_groups(schema, family)
    model_id = schema["defaults"]["model_id"] if task_type == "single" else "random_forest"
    model_def = next((item for item in schema["models"] if item["id"] == model_id), {"params": []})
    # Spell out the model defaults: a plan without them reads as "clear the
    # parameter" in a diff even though the resolver would supply the same value.
    model_params = {
        param["id"]: param["default"]
        for param in model_def.get("params", [])
        if param.get("default") is not None
    }
    draft = _context.plan_draft if _context else None
    plan = PlanV2.model_validate(
        {
            "dataset_version_id": version_id,
            "name": (draft or {}).get("name") or "未命名训练",
            "task": {"type": task_type},
            "representation": {
                "kind": "features",
                "features": {
                    "family": family,
                    "channels": [channel["index"] for channel in schema["dataset"]["channels"]],
                    "groups": groups,
                },
            },
            "model": {"model_id": model_id, "params": model_params},
        }
    )
    from app.db.models import DatasetVersion

    dataset = db.get(DatasetVersion, version_id)
    if not dataset:
        raise DomainError(404, "数据集版本不存在", code="DATASET_NOT_FOUND")
    resolved = resolve_plan(plan, snapshot_from_version(dataset), purpose="preview")
    if resolved.blockers:
        blocker = resolved.blockers[0]
        raise DomainError(
            422,
            blocker["message"],
            code=blocker.get("code", "PLAN_BLOCKED"),
            hint=blocker.get("hint") or f"该问题出现在 {blocker.get('step', 'plan')} 步骤；改用 propose_plan_patch 调整，或先解释为什么当前数据集无法直接训练",
            field=blocker.get("step"),
        )
    model = next((item for item in schema["models"] if item["id"] == model_id), {"id": model_id, "label": model_id})
    changes = _diff_plan(draft, plan.model_dump()) if draft else []
    return {
        "kind": "training_plan",
        "base_rev": _context.draft_rev if _context else None,
        "changes": changes,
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
                "groups": _default_groups(schema, family),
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
            "groups": _default_groups(schema, family),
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


def preview_plan(
    db: Session,
    user: User,
    version_id: str,
    plan: dict | None = None,
    _context: ToolContext | None = None,
) -> dict:
    """Resolve a draft without training or writing anything.

    ``plan`` is optional: when omitted the request's draft is resolved, which is
    what the wizard already shows.
    """
    from app.contracts import PlanV2
    from app.db.models import DatasetVersion
    from pydantic import ValidationError

    candidate = plan or (_context.plan_draft if _context else None)
    if not candidate:
        raise DomainError(
            422,
            "没有可预览的草案：请传入 plan，或在训练向导页打开助手以便带上当前草稿",
            code="PLAN_DRAFT_MISSING",
            hint="在 /workflow 页面打开助手，或把完整 PlanV2 作为 plan 参数传入",
            field="plan",
        )
    dataset = db.get(DatasetVersion, version_id)
    if not dataset:
        raise DomainError(404, "数据集版本不存在", code="DATASET_NOT_FOUND", hint="先调用 list_datasets 取得有效的 version_id")
    snapshot = snapshot_from_version(dataset)
    try:
        parsed = PlanV2.model_validate({**candidate, "dataset_version_id": version_id})
    except ValidationError as exc:
        raise _plan_validation_error(exc) from exc
    resolved = resolve_plan(parsed, snapshot, purpose="preview")
    return resolved.preview()


def validate_custom_code(
    db: Session,
    user: User,
    kind: str,
    source: str,
    output_names: list[str] | None = None,
    version_id: str | None = None,
    _context: ToolContext | None = None,
) -> dict:
    """Static validation plus one sandbox call on a real window when possible."""
    from app.custom_code.ast_guard import allowed_help, validate_feature_source, validate_transform_source
    from app.custom_code.sandbox import run_feature, run_transform
    import numpy as np

    if kind not in {"feature", "transform"}:
        raise DomainError(
            422,
            "code kind 必须是 feature 或 transform",
            code="CUSTOM_CODE_KIND_INVALID",
            hint="feature 用于自定义特征（返回 dict[str,float]），transform 用于预处理变换（返回同形状数组）",
            field="kind",
        )
    dataset_version = version_id or (_context.dataset_version_id if _context else None)
    sample, origin = _sample_window(db, dataset_version)
    if kind == "feature":
        if not output_names:
            raise DomainError(
                422,
                "自定义特征必须提供 output_names",
                code="CUSTOM_CODE_NAMES_REQUIRED",
                hint="output_names 是 extract 返回 dict 的键，按顺序构成特征向量，例如 [\"env_kurtosis\"]",
                field="output_names",
            )
        try:
            normalized = validate_feature_source(source, output_names)
        except DomainError:
            raise
        except Exception as exc:  # noqa: BLE001 - the guard reports syntax/shape problems
            raise DomainError(
                422,
                f"自定义特征未通过静态检查：{exc}",
                code="CUSTOM_CODE_REJECTED",
                hint=f"{exc}。{allowed_help()}",
                field="source",
            ) from exc
        values = run_feature(normalized, sample, output_names, {"sample_rate_hz": _sample_rate(db, dataset_version)})
        issues = _feature_issues(values, output_names)
        return {"kind": kind, "normalized": normalized, "sample": values, "origin": origin, "warnings": issues}
    try:
        normalized = validate_transform_source(source)
    except DomainError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise DomainError(
            422,
            f"自定义变换未通过静态检查：{exc}",
            code="CUSTOM_CODE_REJECTED",
            hint=f"{exc}。{allowed_help()}",
            field="source",
        ) from exc
    result = run_transform(normalized, sample, {"sample_rate_hz": _sample_rate(db, dataset_version)})
    if result.shape != sample.shape:
        raise DomainError(
            422,
            f"transform 返回形状 {result.shape}，应与输入 {sample.shape} 相同",
            code="CUSTOM_CODE_SHAPE_INVALID",
            hint="自定义变换只能改变数值，不能改变采样点或通道数量",
            field="source",
        )
    warnings = [] if np.isfinite(result).all() else ["输出包含非有限值（NaN/Inf）"]
    return {"kind": kind, "normalized": normalized, "shape": list(result.shape), "origin": origin, "warnings": warnings}


def propose_plan_patch(
    db: Session,
    user: User,
    version_id: str | None = None,
    patch: list[dict] | None = None,
    notes: list[str] | None = None,
    _context: ToolContext | None = None,
) -> dict:
    """Apply dot-path changes to the request's draft and validate the result.

    The draft comes from the request, never from the model, so a proposal cannot
    drift from what the user is looking at.
    """
    import copy

    from app.contracts import PlanV2
    from app.db.models import DatasetVersion
    from pydantic import ValidationError

    draft = _context.plan_draft if _context else None
    if not draft:
        raise DomainError(
            422,
            "没有可修改的草案：请在训练向导页打开助手",
            code="PLAN_DRAFT_MISSING",
            hint="propose_plan_patch 只作用于用户当前编辑的 PlanV2 草稿；没有草稿时改用 suggest_training_plan 生成整份配置",
            field="plan_draft",
        )
    version = version_id or draft.get("dataset_version_id")
    if not version:
        raise DomainError(422, "草稿缺少 dataset_version_id", code="PLAN_DRAFT_INVALID", hint="让用户先在向导里选择数据集")
    if draft.get("dataset_version_id") and draft["dataset_version_id"] != version:
        raise DomainError(
            422,
            "草稿属于另一个数据集",
            code="PLAN_DRAFT_MISMATCH",
            hint=f"当前草稿属于 {draft['dataset_version_id']}，不是 {version}",
            field="dataset_version_id",
        )
    dataset = db.get(DatasetVersion, version)
    if not dataset:
        raise DomainError(404, "数据集版本不存在", code="DATASET_NOT_FOUND", hint="调用 list_datasets 取有效版本")
    if not patch:
        raise DomainError(
            422,
            "patch 不能为空",
            code="PATCH_EMPTY",
            hint='每个改动是 {"path": "model.params.n_estimators", "value": 600}，path 使用点号分隔',
            field="patch",
        )

    updated = copy.deepcopy(draft)
    applied: list[dict[str, Any]] = []
    for change in patch:
        path = str(change.get("path") or "").strip()
        if not path:
            raise DomainError(422, "patch 项缺少 path", code="PATCH_PATH_INVALID", hint='例如 {"path": "split.ratios.test", "value": 0.2}', field="patch")
        root = path.split(".")[0]
        if root not in PATCH_ROOTS:
            raise DomainError(
                422,
                f"不支持的路径 {path}",
                code="PATCH_PATH_INVALID",
                hint=f"可修改的根字段：{'、'.join(PATCH_ROOTS)}；不要修改 schema_version 或 dataset_version_id",
                field="patch",
            )
        _assign_path(updated, path, change.get("value"))
        applied.append({"path": path, "value": change.get("value")})

    try:
        candidate = PlanV2.model_validate({**updated, "dataset_version_id": version})
    except ValidationError as exc:
        raise _plan_validation_error(exc) from exc
    resolved = resolve_plan(candidate, snapshot_from_version(dataset), purpose="preview")
    if resolved.blockers:
        blocker = resolved.blockers[0]
        raise DomainError(
            422,
            blocker["message"],
            code=blocker.get("code", "PLAN_BLOCKED"),
            hint=blocker.get("hint")
            or f"该问题出现在 {blocker.get('step', 'plan')} 步骤；调整对应参数后重试，或先向用户解释为什么这条改动不可行",
            field=blocker.get("step"),
        )
    changes = _diff_plan(draft, candidate.model_dump())
    return {
        "kind": "plan_patch",
        "target": "plan",
        "base_rev": _context.draft_rev if _context else None,
        "patch": applied,
        "changes": changes,
        "plan": candidate.model_dump(),
        "preview": resolved.preview(),
        "notes": notes or [],
    }


def propose_custom_code(
    db: Session,
    user: User,
    kind: str,
    target: str,
    source: str,
    output_names: list[str] | None = None,
    notes: list[str] | None = None,
    version_id: str | None = None,
    _context: ToolContext | None = None,
) -> dict:
    """Return a validated snippet as a proposal; applying it stays with the user."""
    checked = validate_custom_code(db, user, kind, source, output_names, version_id, _context)
    return {
        "kind": "custom_code",
        "target": target,
        "base_rev": _context.draft_rev if _context else None,
        "code_kind": kind,
        "source": checked["normalized"],
        "output_names": output_names or [],
        "sample": checked.get("sample"),
        "shape": checked.get("shape"),
        "origin": checked.get("origin"),
        "warnings": checked.get("warnings") or [],
        "notes": notes or [],
    }


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _default_groups(schema: dict, family: str) -> list[dict[str, Any]]:
    """Per-group defaults for a family.

    Frequency and envelope descriptors describe a vibration spectrum, so they
    only start on analysis channels; the time group keeps every channel because
    a process quantity still has a meaningful statistic.
    """
    families = schema["representations"][0].get("families", [])
    family_def = next((item for item in families if item["id"] == family), {"groups": []})
    channels = schema["dataset"]["channels"]
    analysis = [
        channel["index"]
        for channel in channels
        if str(channel.get("role") or "signal") not in {"speed", "torque", "current", "temperature"}
    ]
    every = [channel["index"] for channel in channels]
    return [
        {
            "id": group["id"],
            "enabled": True,
            "channels": analysis if group["id"] in {"frequency", "envelope", "spectrum"} else every,
            "features": [],
            "params": {param["id"]: param.get("default") for param in group.get("params", [])},
        }
        for group in family_def.get("groups", [])
    ]


def _assign_path(target: dict[str, Any], path: str, value: Any) -> None:
    cursor: Any = target
    parts = path.split(".")
    for part in parts[:-1]:
        if isinstance(cursor, list):
            cursor = cursor[_index(part, path)]
            continue
        if part not in cursor or not isinstance(cursor[part], (dict, list)):
            cursor[part] = {}
        cursor = cursor[part]
    last = parts[-1]
    if isinstance(cursor, list):
        cursor[_index(last, path)] = value
    else:
        cursor[last] = value


def _index(part: str, path: str) -> int:
    if not part.isdigit():
        raise DomainError(422, f"路径 {path} 中的 {part} 应为数组下标", code="PATCH_PATH_INVALID", field="patch")
    return int(part)


def _diff_plan(before: Any, after: Any, prefix: str = "") -> list[dict[str, Any]]:
    """Leaf-level differences between the draft and the candidate plan."""
    changes: list[dict[str, Any]] = []
    if isinstance(before, dict) and isinstance(after, dict):
        for key in sorted({**before, **after}):
            path = f"{prefix}.{key}" if prefix else key
            changes.extend(_diff_plan(before.get(key), after.get(key), path))
        return changes
    if isinstance(before, list) and isinstance(after, list):
        # A list of scalars (channel ids, candidates) reads better as one change
        # than as one entry per index.
        if all(not isinstance(item, (dict, list)) for item in (*before, *after)):
            return [] if before == after else [{"path": prefix, "from": before, "to": after}]
        for index in range(max(len(before), len(after))):
            path = f"{prefix}.{index}"
            left = before[index] if index < len(before) else None
            right = after[index] if index < len(after) else None
            changes.extend(_diff_plan(left, right, path))
        return changes
    if before != after:
        changes.append({"path": prefix, "from": before, "to": after})
    return changes


def _plan_validation_error(exc) -> DomainError:
    """Translate a Pydantic failure into something the model can act on."""
    first = exc.errors()[0] if exc.errors() else {}
    location = [str(part) for part in first.get("loc", ())]
    field = ".".join(location) or None
    kind = str(first.get("type") or "")
    hint = "字段类型或取值不在允许范围内；先调用 plan_schema 确认可选值与上下限"
    if kind == "extra_forbidden":
        hint = f"PlanV2 不接受字段 {field}；只能使用 plan_schema 列出的字段，未知字段会被拒绝"
    elif kind in {"literal_error", "enum"}:
        hint = f"{field} 必须是固定枚举之一，见 plan_schema"
    elif kind == "missing":
        hint = f"缺少必填字段 {field}"
    return DomainError(422, f"草案不符合 PlanV2：{first.get('msg', '校验失败')}", code="PLAN_INVALID", hint=hint, field=field)


def _feature_issues(values: dict[str, Any], names: list[str]) -> list[str]:
    import math

    issues: list[str] = []
    missing = [name for name in names if name not in values]
    if missing:
        issues.append(f"缺少输出键：{'、'.join(missing)}")
    numbers = [values.get(name) for name in names if name in values]
    if numbers and all(isinstance(value, (int, float)) and math.isfinite(float(value)) for value in numbers):
        if all(abs(float(value)) < 1e-12 for value in numbers):
            issues.append("所有输出都接近 0；检查是否忘记使用 x 或归一化")
    else:
        issues.append("输出包含非数值或非有限值")
    return issues


def _sample_window(db: Session, version_id: str | None):
    """One real window from the dataset, or a synthetic one when unavailable."""
    import numpy as np

    if not version_id:
        return np.zeros((256, 1), dtype=np.float32), "synthetic"
    try:
        from app.db.models import DatasetVersion
        from app.ml.data import signal_path
        from app.ml.plan_resolver import load_rows, snapshot_from_version
        from app.storage.uri import path_from_uri

        dataset = db.get(DatasetVersion, version_id)
        if not dataset:
            return np.zeros((256, 1), dtype=np.float32), "synthetic"
        snapshot = snapshot_from_version(dataset)
        rows = load_rows(snapshot)
        if not rows:
            return np.zeros((256, 1), dtype=np.float32), "synthetic"
        row = rows[0]
        root = path_from_uri(snapshot.source_uri)
        matrix = np.load(signal_path(root, str(row["file"])), mmap_mode="r")
        start = int(row.get("start") or 0)
        length = int(row.get("length") or 256)
        window = np.asarray(matrix[start : start + length], dtype=np.float32)
        if window.ndim == 1:
            window = window[:, None]
        return window, f"{version_id}:{row['file']}@{start}+{length}"
    except Exception as exc:  # noqa: BLE001 - a sample must never block validation
        log.warning("sample window unavailable for %s: %s", version_id, exc)
        return np.zeros((256, 1), dtype=np.float32), "synthetic"


def _sample_rate(db: Session, version_id: str | None) -> float:
    if not version_id:
        return 12800.0
    try:
        from app.db.models import DatasetVersion
        from app.ml.dataset_spec import dataset_spec_from_manifest, DatasetSpecError

        dataset = db.get(DatasetVersion, version_id)
        if dataset:
            return dataset_spec_from_manifest(dataset.manifest).sample_rate_hz
    except Exception:  # noqa: BLE001
        pass
    return 12800.0


TOOLS: dict[str, Callable[..., dict]] = {
    "plan_schema": plan_schema_for,
    "preview_plan": preview_plan,
    "validate_custom_code": validate_custom_code,
    "propose_custom_code": propose_custom_code,
    "propose_plan_patch": propose_plan_patch,
    "list_datasets": list_datasets,
    "dataset_card": dataset_card,
    "dataset_summary": dataset_summary,
    "list_jobs": list_jobs,
    "job_card": job_card,
    "suggest_training_plan": suggest_training_plan,
    "propose_next_experiment": propose_next_experiment,
    "import_probe": import_probe,
    "propose_import_mapping": propose_import_mapping,
}

#: tools that read the request's draft; their calls are injected by invoke()
CONTEXT_TOOLS = {
    "preview_plan",
    "propose_plan_patch",
    "propose_custom_code",
    "validate_custom_code",
    "suggest_training_plan",
}


def invoke(user_id: str, name: str, arguments: dict[str, Any], context: ToolContext | None = None) -> dict:
    """Run one tool as a specific user, opening its own database session."""
    from app.db.session import SessionLocal
    from pydantic import ValidationError
    from sklearn.exceptions import NotFittedError

    function = TOOLS.get(name)
    if function is None:
        return _error(
            "TOOL_UNKNOWN",
            f"未知工具: {name}",
            hint=f"可用工具：{'、'.join(sorted(TOOLS))}",
        )
    with SessionLocal() as db:
        user = db.get(User, user_id)
        if user is None or not user.is_active:
            return _error("AUTH_EXPIRED", "登录已过期", hint="让用户重新登录后再试")
        kwargs = dict(arguments)
        if name in CONTEXT_TOOLS:
            kwargs["_context"] = context or ToolContext(user_id=user_id)
        try:
            return {"ok": True, "data": function(db, user, **kwargs)}
        except DomainError as exc:
            code = getattr(exc, "code", "TOOL_FAILED")
            return _error(
                code,
                str(exc.detail),
                hint=getattr(exc, "hint", None) or ERROR_HINTS.get(code),
                details={"field": getattr(exc, "field", None)} if getattr(exc, "field", None) else None,
            )
        except ValidationError as exc:
            return _error("PLAN_INVALID", f"参数不符合契约：{exc.errors()[0].get('msg') if exc.errors() else exc}", hint="先调用 plan_schema 确认字段名与类型，再重试")
        except TypeError as exc:
            return _error("TOOL_ARGUMENTS_INVALID", f"参数不匹配: {exc}", hint="检查参数名与必填项；不要传入工具签名之外的字段")
        except NotFittedError as exc:
            return _error("MODEL_NOT_FITTED", str(exc), hint="这是服务端状态问题，不是参数问题；请告知用户稍后重试")
        except Exception as exc:  # noqa: BLE001 - one failing tool must not kill the turn
            log.exception("assistant tool %s failed", name)
            return _error(
                "TOOL_FAILED",
                f"{type(exc).__name__}: {exc}",
                hint="该调用在服务端出错；先向用户说明，再尝试用其他工具或更小的改动重试",
            )


def _error(code: str, message: str, *, hint: str | None = None, details: dict | None = None) -> dict:
    return {
        "ok": False,
        "error": {
            "code": code,
            "message": message,
            "hint": hint,
            **({"details": details} if details else {}),
        },
    }
