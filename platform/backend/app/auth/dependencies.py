from fastapi import Depends, Header
from sqlalchemy import select
from sqlalchemy.orm import Session
from app.config import settings
from app.db.models import User
from app.db.session import get_db
from app.errors import DomainError
from app.security import read_token

def current_user(authorization: str | None = Header(default=None), db: Session = Depends(get_db)) -> User:
    if not authorization or not authorization.lower().startswith("bearer "): raise DomainError(401, "需要登录", code="AUTH_REQUIRED")
    user_id = read_token(authorization.split(" ", 1)[1], settings.secret_key)
    user = db.scalar(select(User).where(User.id == user_id)) if user_id else None
    if not user or not user.is_active: raise DomainError(401, "登录已过期", code="AUTH_EXPIRED")
    return user

def require_roles(*roles: str):
    def dependency(user: User = Depends(current_user)) -> User:
        if user.role not in roles: raise DomainError(403, "没有执行此操作的权限", code="FORBIDDEN")
        return user
    return dependency
