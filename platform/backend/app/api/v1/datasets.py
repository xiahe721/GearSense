from __future__ import annotations

import json

from fastapi import APIRouter, Body, Depends, File, Query, UploadFile
from sqlalchemy.orm import Session

from app.auth.dependencies import current_user, require_roles
from app.db.models import User
from app.db.session import get_db
from app.errors import DomainError
from app.ml.dataset_spec import A6_CHANNEL_NAMES
from app.ml.training import FEATURE_MODES, MODEL_DEFS
from app.schemas.api import (
    DatasetImportRequest,
    DatasetUploadCompleteRequest,
    PlanPreviewRequest,
    PreprocessPreviewRequest,
    RenameItemRequest,
)
from app.services import datasets as datasets_service
from app.services import imports as imports_service

router = APIRouter(prefix="/datasets", tags=["datasets"])
version_router = APIRouter(prefix="/dataset-versions", tags=["dataset-versions"])


@router.get("")
def catalog(user: User = Depends(current_user), db: Session = Depends(get_db)):
    return datasets_service.list_versions(db)


@router.get("/metadata")
def metadata(user: User = Depends(current_user), db: Session = Depends(get_db)):
    return {"datasets": datasets_service.list_versions(db), "channels": list(A6_CHANNEL_NAMES), "models": MODEL_DEFS, "feature_modes": FEATURE_MODES}


@router.get("/versions")
def versions(user: User = Depends(current_user), db: Session = Depends(get_db)):
    return datasets_service.list_versions(db)


@version_router.get("")
def version_catalog(user: User = Depends(current_user), db: Session = Depends(get_db)):
    return datasets_service.list_versions(db)


@version_router.get("/{version_id}")
def version_detail(version_id: str, user: User = Depends(current_user), db: Session = Depends(get_db)):
    return datasets_service.detail(db, version_id)


@router.get("/{version_id}")
def detail(version_id: str, user: User = Depends(current_user), db: Session = Depends(get_db)):
    return datasets_service.detail(db, version_id)


@router.get("/{version_id}/insights")
def dataset_insights(version_id: str, user: User = Depends(current_user), db: Session = Depends(get_db)):
    return datasets_service.dataset_insights(db, version_id)


@router.get("/{version_id}/plan-schema")
def dataset_plan_schema(version_id: str, user: User = Depends(current_user), db: Session = Depends(get_db)):
    return datasets_service.plan_schema_for(db, version_id)


@router.post("/{version_id}/plan-preview")
def dataset_plan_preview(
    version_id: str,
    payload: PlanPreviewRequest,
    user: User = Depends(current_user),
    db: Session = Depends(get_db),
):
    return datasets_service.plan_preview_for(db, version_id, payload.plan)


@router.post("/{version_id}/preprocess-preview")
def dataset_preprocess_preview(
    version_id: str,
    payload: PreprocessPreviewRequest,
    user: User = Depends(current_user),
    db: Session = Depends(get_db),
):
    return datasets_service.preprocess_preview_for(db, version_id, payload)


@router.get("/{version_id}/capabilities")
def dataset_capabilities(version_id: str, user: User = Depends(current_user), db: Session = Depends(get_db)):
    return datasets_service.capabilities_for(db, version_id)


@router.get("/{version_id}/feature-options")
def dataset_feature_options(version_id: str, user: User = Depends(current_user), db: Session = Depends(get_db)):
    return datasets_service.feature_options_for(db, version_id)


@router.patch("/{version_id}")
def rename_dataset(version_id: str, payload: RenameItemRequest, user: User = Depends(require_roles("admin", "researcher")), db: Session = Depends(get_db)):
    return datasets_service.rename(db, version_id, payload.name, user)


@router.delete("/{version_id}")
def delete_dataset(version_id: str, user: User = Depends(require_roles("admin", "researcher")), db: Session = Depends(get_db)):
    return datasets_service.delete(db, version_id, user)


@router.get("/{version_id}/source-files")
def source_files(
    version_id: str,
    file_name: str | None = Query(None, alias="file"),
    offset: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=200),
    user: User = Depends(current_user),
    db: Session = Depends(get_db),
):
    return datasets_service.source_file_list(db, version_id, file_name, offset, limit)


@router.post("/import")
def import_directory(payload: DatasetImportRequest, user: User = Depends(require_roles("admin")), db: Session = Depends(get_db)):
    return imports_service.import_directory(payload, db, user)


@router.post("/upload-sessions")
def create_upload(filename: str, user: User = Depends(require_roles("admin", "researcher"))):
    return imports_service.create_session(filename, user)


@router.put("/upload-sessions/{upload_id}/file")
async def upload_file(upload_id: str, file: UploadFile = File(...), user: User = Depends(require_roles("admin", "researcher"))):
    destination = imports_service.upload_destination(upload_id, user)
    with destination.open("wb") as handle:
        while chunk := await file.read(1024 * 1024):
            handle.write(chunk)
    return {"upload_id": upload_id, "status": "uploaded", "size_bytes": destination.stat().st_size}


@router.post("/upload-sessions/{upload_id}/probe")
def probe_upload(upload_id: str, user: User = Depends(require_roles("admin", "researcher"))):
    return imports_service.probe(upload_id, user)


@router.post("/upload-sessions/{upload_id}/preview")
def preview_upload(upload_id: str, payload: dict, user: User = Depends(require_roles("admin", "researcher"))):
    return imports_service.preview(upload_id, payload, user)


@router.post("/upload-sessions/{upload_id}/complete")
def complete_upload(
    upload_id: str,
    payload: DatasetUploadCompleteRequest | None = Body(default=None),
    dataset_id: str | None = None,
    version: str | None = None,
    name: str | None = None,
    mapping: str | None = None,
    user: User = Depends(require_roles("admin", "researcher")),
    db: Session = Depends(get_db),
):
    if payload is not None:
        dataset_id, version, name = payload.dataset_id, payload.version, payload.name
        config = payload.mapping or {}
    else:
        if not dataset_id or not version or not name:
            raise DomainError(422, "dataset_id、version、name 为必填项", code="NAME_REQUIRED")
        config = {}
        if mapping:
            try:
                config = json.loads(mapping)
            except json.JSONDecodeError as exc:
                raise DomainError(400, "mapping 不是有效 JSON", code="IMPORT_MAPPING_INVALID") from exc
    return imports_service.complete(upload_id, dataset_id, version, name, config, db, user)


@router.get("/{version_id}/signal")
def signal_preview(
    version_id: str,
    channel: int = Query(0, ge=0, le=63),
    limit: int = Query(256, ge=16, le=4096),
    file_name: str | None = Query(None, alias="file"),
    start: int | None = Query(None, ge=0),
    length: int | None = Query(None, ge=16, le=65536),
    user: User = Depends(current_user),
    db: Session = Depends(get_db),
):
    return datasets_service.signal_preview(
        db,
        version_id,
        channel=channel,
        limit=limit,
        file_name=file_name,
        start=start,
        length=length,
    )


@router.get("/{version_id}/segments")
def segment_catalog(
    version_id: str,
    classes_filter: list[str] = Query(default=[], alias="class"),
    groups_filter: list[str] = Query(default=[], alias="group"),
    split: str | None = Query(None),
    search: str | None = Query(None),
    metadata_filter: str | None = Query(None, alias="meta"),
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
    user: User = Depends(current_user),
    db: Session = Depends(get_db),
):
    return datasets_service.segment_page(
        db,
        version_id,
        classes=classes_filter,
        groups=groups_filter,
        split=split,
        search=search,
        metadata_filter=metadata_filter,
        limit=limit,
        offset=offset,
    )