import uuid
from fastapi import APIRouter, Depends
from sqlalchemy import select
from sqlalchemy.orm import Session
from app.auth.dependencies import require_roles
from app.db.models import User
from app.db.session import get_db
from app.errors import DomainError
from app.schemas.api import UserCreateRequest, UserUpdateRequest, UserView
from app.security import hash_password

router = APIRouter(prefix="/users", tags=["users"])

def view(user: User) -> UserView:
    return UserView(id=user.id, username=user.username, role=user.role, is_active=user.is_active, created_at=user.created_at)

@router.get("", response_model=list[UserView])
def list_users(_: User = Depends(require_roles("admin")), db: Session = Depends(get_db)):
    return [view(user) for user in db.scalars(select(User).order_by(User.created_at.desc())).all()]

@router.post("", response_model=UserView)
def create_user(payload: UserCreateRequest, _: User = Depends(require_roles("admin")), db: Session = Depends(get_db)):
    if payload.role not in {"admin", "researcher", "viewer"}:
        raise DomainError(422, "角色必须是 admin、researcher 或 viewer", code="ROLE_INVALID", field="role")
    if db.scalar(select(User).where(User.username == payload.username)):
        raise DomainError(409, "用户名已存在", code="USERNAME_EXISTS", field="username")
    user = User(id=uuid.uuid4().hex, username=payload.username, password_hash=hash_password(payload.password), role=payload.role)
    db.add(user); db.commit(); db.refresh(user)
    return view(user)

@router.patch("/{user_id}", response_model=UserView)
def update_user(user_id: str, payload: UserUpdateRequest, admin: User = Depends(require_roles("admin")), db: Session = Depends(get_db)):
    user = db.get(User, user_id)
    if not user:
        raise DomainError(404, "用户不存在", code="USER_NOT_FOUND")
    if user.id == admin.id and payload.is_active is False:
        raise DomainError(400, "不能停用当前管理员账户", code="ADMIN_SELF_DISABLE")
    if payload.role is not None:
        if payload.role not in {"admin", "researcher", "viewer"}:
            raise DomainError(422, "角色必须是 admin、researcher 或 viewer", code="ROLE_INVALID", field="role")
        user.role = payload.role
    if payload.is_active is not None:
        user.is_active = payload.is_active
    db.commit(); db.refresh(user)
    return view(user)
