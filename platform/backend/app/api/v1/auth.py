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
from app.security import hash_password, issue_token, verify_password

router = APIRouter(prefix="/auth", tags=["auth"])

@router.post("/login", response_model=LoginResponse)
def login(payload: LoginRequest, db: Session = Depends(get_db)):
    user = db.scalar(select(User).where(User.username == payload.username))
    if not user or not verify_password(payload.password, user.password_hash): raise DomainError(401, "用户名或密码错误", code="AUTH_INVALID_CREDENTIALS")
    return LoginResponse(access_token=issue_token(user.id, settings.secret_key), user=UserView(id=user.id, username=user.username, role=user.role, is_active=user.is_active, created_at=user.created_at))

@router.get("/me", response_model=UserView)
def me(user: User = Depends(current_user)): return UserView(id=user.id, username=user.username, role=user.role, is_active=user.is_active, created_at=user.created_at)

def bootstrap(db: Session):
    if not db.scalar(select(User).where(User.username == settings.admin_username)):
        db.add(User(id=uuid.uuid4().hex, username=settings.admin_username, password_hash=hash_password(settings.admin_password), role="admin")); db.commit()
