"""Assistant entry points.

Only ``/status`` and one streaming message endpoint exist for now: sessions,
proposals, and persistence arrive with A1/A2 once this runtime is proven.
"""

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from app.assistant import config as assistant_config
from app.assistant.agent import AssistantDeps, build_agent
from app.assistant.stream import turn
from app.auth.dependencies import current_user, require_roles
from app.db.models import User
from app.db.session import get_db
from app.errors import DomainError
from app.schemas.api import AssistantMessageRequest, CustomCodeValidateRequest, MAX_PLAN_DRAFT_BYTES

router = APIRouter(prefix="/assistant", tags=["assistant"])


@router.get("/status")
def status(db: Session = Depends(get_db)):
    config = assistant_config.resolve(db)
    return {
        "enabled": config is not None,
        "model": config.model if config else None,
        "source": config.source if config else "none",
        "offline": bool(config and config.is_mock),
    }


@router.post("/custom-code/validate")
def validate_code(
    payload: CustomCodeValidateRequest,
    user: User = Depends(require_roles("admin", "researcher")),
    db: Session = Depends(get_db),
):
    from app.assistant.tools import validate_custom_code

    return validate_custom_code(db, user, payload.kind, payload.source, payload.output_names)


@router.post("/messages")
async def send_message(
    payload: AssistantMessageRequest,
    user: User = Depends(current_user),
    db: Session = Depends(get_db),
):
    config = assistant_config.resolve(db)
    if config is None:
        raise DomainError(503, "助手未配置，请联系管理员在管理页填写模型", code="ASSISTANT_DISABLED")
    draft = payload.plan_draft
    if draft is not None:
        import json

        if len(json.dumps(draft, ensure_ascii=False).encode("utf-8")) > MAX_PLAN_DRAFT_BYTES:
            raise DomainError(
                413,
                "训练草稿超过 64KB，助手无法携带它",
                code="PLAN_DRAFT_TOO_LARGE",
                hint="只发送当前草稿，不要带上历史或多份配置",
                field="plan_draft",
            )
        draft_version = draft.get("dataset_version_id")
        if payload.dataset_version_id and draft_version and draft_version != payload.dataset_version_id:
            raise DomainError(
                422,
                "训练草稿与所选数据集不一致",
                code="PLAN_DRAFT_MISMATCH",
                hint="刷新页面后重试；草稿会按数据集版本分别保存",
                field="plan_draft",
            )
    deps = AssistantDeps(
        user_id=user.id,
        role=user.role,
        dataset_version_id=payload.dataset_version_id or (draft or {}).get("dataset_version_id"),
        job_id=payload.job_id,
        upload_id=payload.upload_id,
        step=payload.step,
        plan_draft=draft,
        draft_rev=payload.draft_rev,
    )
    return StreamingResponse(
        turn(build_agent(config), deps, payload.message),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )