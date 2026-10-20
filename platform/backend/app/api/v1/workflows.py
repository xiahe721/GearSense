import uuid
from fastapi import APIRouter, Depends
from sqlalchemy import select
from sqlalchemy.orm import Session
from app.auth.dependencies import current_user, require_roles
from app.db.models import User, Workflow
from app.db.session import get_db
from app.schemas.api import WorkflowRequest

router = APIRouter(prefix="/workflows", tags=["workflows"])

@router.get("")
def list_workflows(user: User = Depends(current_user), db: Session = Depends(get_db)):
    query = select(Workflow).order_by(Workflow.updated_at.desc())
    if user.role != "admin": query = query.where(Workflow.owner_id == user.id)
    return [{"id": item.id, "name": item.name, "config": item.config, "owner_id": item.owner_id, "created_at": item.created_at, "updated_at": item.updated_at} for item in db.scalars(query).all()]

@router.post("")
def create_workflow(payload: WorkflowRequest, user: User = Depends(require_roles("admin", "researcher")), db: Session = Depends(get_db)):
    item = Workflow(id=uuid.uuid4().hex, name=payload.name, config=payload.config, owner_id=user.id)
    db.add(item); db.commit(); db.refresh(item)
    return {"id": item.id, "name": item.name, "config": item.config, "owner_id": item.owner_id, "created_at": item.created_at, "updated_at": item.updated_at}
