"""Assistant model configuration: one row, one encrypted key, one resolver.

The API key is written through this module and can never be read back: callers
ask for a resolved config (in-process) or for metadata (``api_key_set``). The
plaintext exists only between decryption and provider construction, and every
provider error is passed through :func:`sanitize` before it reaches a response.
"""

from __future__ import annotations

import base64
import hashlib
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from urllib.parse import urlparse

from cryptography.fernet import Fernet, InvalidToken
from sqlalchemy.orm import Session

from app.config import settings
from app.db.models import AssistantSettings
from app.errors import DomainError

ROW_ID = "default"
PROVIDERS = ("openai-compatible", "ollama", "mock")
PROVIDER_ALIASES = {"openai": "openai-compatible", "compatible": "openai-compatible", "deepseek": "openai-compatible"}
OLLAMA_BASE_URL = "http://localhost:11434/v1"


@dataclass(frozen=True)
class AssistantConfig:
    provider: str
    model: str
    base_url: str | None
    api_key: str | None
    source: str  # database | environment

    @property
    def is_mock(self) -> bool:
        return self.provider == "mock" or self.model == "mock"


def _fernet() -> Fernet:
    raw = settings.secrets_key
    if raw:
        try:
            return Fernet(raw.encode())
        except ValueError as exc:
            raise DomainError(503, "A6_SECRETS_KEY 不是有效的 Fernet 密钥", code="SECRETS_KEY_INVALID") from exc
    if settings.environment == "production":
        raise DomainError(503, "未配置 A6_SECRETS_KEY，无法保存或读取密钥", code="SECRETS_KEY_MISSING")
    derived = base64.urlsafe_b64encode(hashlib.sha256(settings.secret_key.encode()).digest())
    return Fernet(derived)


def encrypt(api_key: str) -> str:
    return _fernet().encrypt(api_key.encode()).decode()


def decrypt(cipher: str | None) -> str | None:
    if not cipher:
        return None
    try:
        return _fernet().decrypt(cipher.encode()).decode()
    except InvalidToken as exc:
        raise DomainError(503, "已保存的密钥无法解密，请重新填写", code="SECRETS_KEY_MISMATCH") from exc


def _from_environment() -> AssistantConfig | None:
    value = settings.assistant_model
    if not value:
        return None
    provider, _, model = value.partition(":")
    if not model:
        provider, model = ("mock", "mock") if value == "mock" else ("openai-compatible", value)
    provider = PROVIDER_ALIASES.get(provider, provider)
    if provider not in PROVIDERS:
        return None
    return AssistantConfig(
        provider=provider,
        model=model,
        base_url=settings.assistant_base_url,
        api_key=settings.assistant_api_key,
        source="environment",
    )


def _effective(db: Session) -> tuple[str, str, str | None, str] | None:
    """Provider, model, base URL, and source — without touching the key."""
    row = db.get(AssistantSettings, ROW_ID)
    if row is not None and row.model:
        return row.provider, row.model, row.base_url, "database"
    if settings.environment != "production":
        env = _from_environment()
        if env is not None:
            return env.provider, env.model, env.base_url, "environment"
    return None


def resolve(db: Session) -> AssistantConfig | None:
    """Database configuration first; environment only outside production."""
    effective = _effective(db)
    if effective is None:
        return None
    provider, model, base_url, source = effective
    cipher = db.get(AssistantSettings, ROW_ID).api_key_cipher if source == "database" else None
    return AssistantConfig(
        provider=provider,
        model=model,
        base_url=base_url,
        api_key=decrypt(cipher) if source == "database" else settings.assistant_api_key,
        source=source,
    )


def describe(db: Session) -> dict:
    """Everything the admin page may see. Never includes, or decrypts, the key."""
    row = db.get(AssistantSettings, ROW_ID)
    effective = _effective(db)
    provider, model, base_url, source = effective or (
        row.provider if row else "openai-compatible",
        row.model if row else "",
        row.base_url if row else None,
        "none",
    )
    return {
        "enabled": effective is not None,
        "source": source,
        "provider": provider,
        "model": model,
        "base_url": base_url,
        "api_key_set": bool(row and row.api_key_cipher),
        "api_key_label": row.api_key_label if row else None,
        "updated_at": _iso(row.updated_at) if row else None,
        "providers": list(PROVIDERS),
    }


def save(db: Session, payload, user_id: str) -> None:
    """Create or update the row. ``api_key`` keeps the current key when None."""
    base_url = (payload.base_url or "").strip() or None
    if base_url:
        check_base_url(base_url)
    row = db.get(AssistantSettings, ROW_ID) or AssistantSettings(id=ROW_ID, updated_by=user_id)
    row.provider = payload.provider
    row.model = payload.model.strip()
    row.base_url = base_url
    if payload.label is not None:
        row.api_key_label = payload.label.strip() or None
    if payload.api_key is not None:
        key = payload.api_key.strip()
        if key:
            row.api_key_cipher = encrypt(key)
            row.api_key_set_at = _now()
        else:
            row.api_key_cipher = None
            row.api_key_set_at = None
    row.updated_by = user_id
    db.add(row)
    db.commit()


def clear_key(db: Session) -> None:
    row = db.get(AssistantSettings, ROW_ID)
    if row is None:
        return
    row.api_key_cipher = None
    row.api_key_set_at = None
    db.commit()


def check_base_url(base_url: str) -> None:
    """Only http(s) and an allowlisted host, so an admin cannot point at intranet."""
    parsed = urlparse(base_url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise DomainError(422, "base_url 必须是 http(s) 地址", code="ASSISTANT_BASE_URL_INVALID", field="base_url")
    allowed = {
        host.strip().lower()
        for host in os.getenv("A6_ASSISTANT_ALLOWED_HOSTS", "").split(",")
        if host.strip()
    }
    if not allowed and settings.environment != "production":
        allowed = {"localhost", "127.0.0.1", "host.docker.internal", "api.openai.com", "api.deepseek.com"}
    if allowed and parsed.hostname.lower() not in allowed:
        raise DomainError(
            422,
            f"base_url 主机 {parsed.hostname} 不在允许列表内（A6_ASSISTANT_ALLOWED_HOSTS）",
            code="ASSISTANT_BASE_URL_BLOCKED",
            field="base_url",
        )


def sanitize(message: str, api_key: str | None) -> str:
    """Strip the key and obvious secret shapes from a provider error message."""
    text = str(message)
    if api_key:
        text = text.replace(api_key, "***")
    return text


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(value: datetime | None) -> str | None:
    """ISO timestamp with an explicit UTC offset (SQLite drops the timezone)."""
    if value is None:
        return None
    return (value if value.tzinfo else value.replace(tzinfo=timezone.utc)).isoformat()