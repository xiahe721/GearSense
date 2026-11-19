import uuid
from fastapi import APIRouter, Depends
from sqlalchemy import select
from sqlalchemy.orm import Session
from app.auth.dependencies import current_user
from app.config import settings
from app.db.models import User
from app.db.session import get_db
from app.errors import DomainError
from app.schemas.api import LoginRequest, LoginResponse, UserView
from app.security import (
    burn_password_check,
    hash_password,
    issue_token,
    pad_response_time,
    verify_password,
)

router = APIRouter(prefix="/auth", tags=["auth"])

@router.post("/login", response_model=LoginResponse)
def login(payload: LoginRequest, db: Session = Depends(get_db)):
    user = db.scalar(select(User).where(User.username == payload.username))
    valid = False
    if user is None:
        # Verify against a throwaway hash so a missing account costs the same as
        # a wrong password; the failure body is already identical.
        burn_password_check(payload.password)
    else:
        valid = verify_password(payload.password, user.password_hash)
    # Every outcome waits a random beat, so the residual difference between the
    # two code paths is not visible in the response time.
    pad_response_time()
    if user is None or not valid:
        raise DomainError(401, "用户名或密码错误", code="AUTH_INVALID_CREDENTIALS")
    if not user.is_active:
        # Same message on purpose: a disabled account must not be distinguishable
        # from a wrong password.
        raise DomainError(401, "用户名或密码错误", code="AUTH_INVALID_CREDENTIALS")
    return LoginResponse(access_token=issue_token(user.id, settings.secret_key), user=UserView(id=user.id, username=user.username, role=user.role, is_active=user.is_active, created_at=user.created_at))

@router.get("/me", response_model=UserView)
def me(user: User = Depends(current_user)): return UserView(id=user.id, username=user.username, role=user.role, is_active=user.is_active, created_at=user.created_at)

def bootstrap(db: Session):
    if not db.scalar(select(User).where(User.username == settings.admin_username)):
        db.add(User(id=uuid.uuid4().hex, username=settings.admin_username, password_hash=hash_password(settings.admin_password), role="admin")); db.commit()
