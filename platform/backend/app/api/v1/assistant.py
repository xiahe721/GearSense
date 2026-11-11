"""Assistant entry points.

Only ``/status`` and one streaming message endpoint exist for now: sessions,
proposals, and persistence arrive with A1/A2 once this runtime is proven.
"""

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse

from app.assistant.agent import AssistantDeps, build_agent
from app.assistant.stream import turn
from app.auth.dependencies import current_user
from app.config import settings
from app.db.models import User
from app.errors import DomainError
from app.schemas.api import AssistantMessageRequest

router = APIRouter(prefix="/assistant", tags=["assistant"])


@router.get("/status")
def status():
    return {"enabled": bool(settings.assistant_model), "model": settings.assistant_model}


@router.post("/messages")
async def send_message(payload: AssistantMessageRequest, user: User = Depends(current_user)):
    if not settings.assistant_model:
        raise DomainError(503, "助手未配置（设置 A6_ASSISTANT_MODEL 后启用）", code="ASSISTANT_DISABLED")
    deps = AssistantDeps(
        user_id=user.id,
        role=user.role,
        dataset_version_id=payload.dataset_version_id,
        job_id=payload.job_id,
    )
    return StreamingResponse(
        turn(build_agent(settings.assistant_model), deps, payload.message),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )