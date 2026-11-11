"""Administrator-only configuration that must not be readable back.

The assistant API key is write-only: responses carry ``api_key_set`` and a
label, never the value. Every provider error goes through ``sanitize``.
"""

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.assistant import config as assistant_config
from app.assistant.agent import check_connection
from app.auth.dependencies import require_roles
from app.db.models import User
from app.db.session import get_db
from app.schemas.api import AssistantConfigRequest

router = APIRouter(prefix="/admin", tags=["admin"])


@router.get("/assistant")
def read_assistant(_: User = Depends(require_roles("admin")), db: Session = Depends(get_db)):
    return assistant_config.describe(db)


@router.put("/assistant")
def write_assistant(
    payload: AssistantConfigRequest,
    admin: User = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
):
    assistant_config.save(db, payload, admin.id)
    return assistant_config.describe(db)


@router.delete("/assistant/key")
def clear_assistant_key(_: User = Depends(require_roles("admin")), db: Session = Depends(get_db)):
    assistant_config.clear_key(db)
    return assistant_config.describe(db)


@router.post("/assistant/verify")
async def verify_assistant(_: User = Depends(require_roles("admin")), db: Session = Depends(get_db)):
    """Send one minimal request with the saved configuration."""
    config = assistant_config.resolve(db)
    if config is None:
        return {"ok": False, "message": "尚未配置模型"}
    if config.is_mock:
        return {"ok": True, "message": "离线模拟模式，无需验证"}
    try:
        await check_connection(config)
        return {"ok": True, "message": "连接正常"}
    except TimeoutError:
        return {"ok": False, "message": "连接超时：检查网络、接口地址或代理设置"}
    except Exception as exc:  # noqa: BLE001 - report any provider failure as text
        message = assistant_config.sanitize(str(exc), config.api_key)
        if "timed out" in message.lower():
            return {"ok": False, "message": "连接超时：检查网络、接口地址或代理设置"}
        return {"ok": False, "message": message}
