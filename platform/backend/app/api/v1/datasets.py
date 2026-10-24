from __future__ import annotations
import csv
import itertools
import json
import tempfile
import uuid
import zipfile
from pathlib import Path
from urllib.parse import unquote, urlparse
import numpy as np
from fastapi import APIRouter, Body, Depends, File, HTTPException, Query, UploadFile
from sqlalchemy import select
from sqlalchemy.orm import Session
from app.auth.dependencies import current_user, require_roles
from app.config import settings
from app.db.models import DatasetVersion, User
from app.db.session import get_db
from app.datasets.adapters import build_normalized_dataset, probe_path, probe_zip
from app.ml.features import CLASS_CN
from app.ml.training import CHANNELS, FEATURE_MODES, MODEL_DEFS, dataset_root, legacy_dataset, split_rows
from app.schemas.api import DatasetImportRequest, DatasetUploadCompleteRequest
from app.storage.filesystem import manifest, resolve_import_path
from app.storage.object_store import enabled as object_storage_enabled, presigned_put, download as download_object

router = APIRouter(prefix="/datasets", tags=["datasets"])
version_router = APIRouter(prefix="/dataset-versions", tags=["dataset-versions"])
def view(item: DatasetVersion) -> dict:
    return {"id": item.id, "dataset_id": item.dataset_id, "version": item.version, "name": item.name, "source_uri": item.source_uri, "source_type": item.source_type, "status": item.status, "manifest": item.manifest, "owner_id": item.owner_id, "created_at": item.created_at}

@router.get("")
def catalog(user: User = Depends(current_user), db: Session = Depends(get_db)):
    return versions(user, db)

@router.get("/metadata")
def metadata(user: User = Depends(current_user), db: Session = Depends(get_db)):
    return {"datasets": [view(x) for x in db.scalars(select(DatasetVersion).order_by(DatasetVersion.created_at.desc())).all()], "channels": CHANNELS, "models": MODEL_DEFS, "feature_modes": FEATURE_MODES}

@router.get("/versions")
def versions(user: User = Depends(current_user), db: Session = Depends(get_db)): return [view(x) for x in db.scalars(select(DatasetVersion).order_by(DatasetVersion.created_at.desc())).all()]

@version_router.get("")
def version_catalog(user: User = Depends(current_user), db: Session = Depends(get_db)):
    return versions(user, db)

@version_router.get("/{version_id}")
def version_detail(version_id: str, user: User = Depends(current_user), db: Session = Depends(get_db)):
    return detail(version_id, user, db)

@router.get("/{version_id}")
def detail(version_id: str, user: User = Depends(current_user), db: Session = Depends(get_db)):
    item = db.get(DatasetVersion, version_id)
    if not item: raise HTTPException(404, "数据集版本不存在")
    return view(item)

@router.post("/import")
def import_directory(payload: DatasetImportRequest, user: User = Depends(require_roles("admin")), db: Session = Depends(get_db)):
    if db.scalar(select(DatasetVersion).where(DatasetVersion.dataset_id == payload.dataset_id, DatasetVersion.version == payload.version)):
        raise HTTPException(409, "数据集版本已存在")
    path = resolve_import_path(payload.path); data = manifest(path, payload.dataset_id, payload.version, payload.name, payload.checksum)
    if data["validation"]["status"] == "invalid": raise HTTPException(400, "目录中没有可用数据文件")
    item = DatasetVersion(id=uuid.uuid4().hex, dataset_id=payload.dataset_id, version=payload.version, name=payload.name, source_uri=path.as_uri(), source_type="mounted_path", manifest=data, status="validated", owner_id=user.id); db.add(item); db.commit(); db.refresh(item); return view(item)

@router.post("/upload-sessions")
def create_upload(filename: str, user: User = Depends(require_roles("admin", "researcher"))):
    upload_id = uuid.uuid4().hex; safe_name = Path(filename).name; directory = settings.data_root / "uploads" / upload_id; directory.mkdir(parents=True, exist_ok=True); destination = directory / safe_name
    if object_storage_enabled():
        key = f"uploads/{user.id}/{upload_id}/{safe_name}"
        (directory / "session.json").write_text(json.dumps({"mode": "object", "key": key, "owner_id": user.id, "filename": safe_name}), encoding="utf-8")
        return {"upload_id": upload_id, "upload_url": presigned_put(key), "upload_mode": "object"}
    (directory / "session.json").write_text(json.dumps({"mode": "filesystem", "path": str(destination), "owner_id": user.id, "filename": safe_name}), encoding="utf-8")
    return {"upload_id": upload_id, "upload_url": f"/api/v1/datasets/upload-sessions/{upload_id}/file", "upload_mode": "filesystem"}

def _session(upload_id: str) -> tuple[Path, dict]:
    directory = settings.data_root / "uploads" / upload_id
    file = directory / "session.json"
    if not file.exists(): raise HTTPException(404, "上传会话不存在")
    return directory, json.loads(file.read_text(encoding="utf-8"))

def _prepare_upload(upload_id: str) -> tuple[Path, dict, Path]:
    directory, session = _session(upload_id)
    uploaded = Path(session["path"]) if session.get("mode") != "object" else directory / session["filename"]
    if session.get("mode") == "object" and not uploaded.exists():
        download_object(session["key"], uploaded)
    if not uploaded.exists():
        raise HTTPException(400, "上传文件不存在")
    if uploaded.suffix.lower() != ".zip":
        return directory, session, uploaded
    with zipfile.ZipFile(uploaded) as archive:
        names = [name.replace("\\", "/").lower() for name in archive.namelist()]
    has_segments = any(name.endswith("/segments.csv") or name == "segments.csv" for name in names)
    has_signals = any("/signals/" in name and name.endswith(".npy") for name in names)
    if not (has_segments and has_signals):
        return directory, session, uploaded
    extract_root = directory / "dataset"
    if not extract_root.exists():
        extract_root.mkdir(exist_ok=True)
        with zipfile.ZipFile(uploaded) as archive:
            for member in archive.infolist():
                target = (extract_root / member.filename).resolve()
                if not str(target).startswith(str(extract_root.resolve()) + "/"):
                    raise HTTPException(400, "压缩包包含非法路径")
            archive.extractall(extract_root)
    roots = [p for p in extract_root.iterdir() if p.is_dir()]
    prepared = roots[0] if len(roots) == 1 else extract_root
    return directory, session, prepared

@router.put("/upload-sessions/{upload_id}/file")
async def upload_file(upload_id: str, file: UploadFile = File(...), user: User = Depends(require_roles("admin", "researcher"))):
    _, session = _session(upload_id)
    if session["owner_id"] != user.id: raise HTTPException(404, "上传会话不存在")
    if session.get("mode") == "object": raise HTTPException(400, "该上传会话需要直接上传到对象存储")
    destination = Path(session["path"])
    with destination.open("wb") as handle:
        while chunk := await file.read(1024 * 1024): handle.write(chunk)
    return {"upload_id": upload_id, "status": "uploaded", "size_bytes": destination.stat().st_size}

@router.post("/upload-sessions/{upload_id}/probe")
def probe_upload(upload_id: str, user: User = Depends(require_roles("admin", "researcher"))):
    _, session = _session(upload_id)
    if session["owner_id"] != user.id: raise HTTPException(404, "上传会话不存在")
    _, _, prepared = _prepare_upload(upload_id)
    probed = probe_zip(prepared, session.get("filename", "")) if prepared.is_file() and prepared.suffix.lower() == ".zip" else probe_path(prepared, session.get("filename", ""))
    return {"upload_id": upload_id, "root": str(prepared), **probed}

@router.post("/upload-sessions/{upload_id}/preview")
def preview_upload(upload_id: str, payload: dict, user: User = Depends(require_roles("admin", "researcher"))):
    directory, session = _session(upload_id)
    if session["owner_id"] != user.id: raise HTTPException(404, "上传会话不存在")
    _, _, prepared = _prepare_upload(upload_id)
    mapping = payload.get("mapping") if isinstance(payload.get("mapping"), dict) else payload
    preview_root = Path(tempfile.mkdtemp(prefix="preview-", dir=directory))
    try:
        overview = build_normalized_dataset(prepared, preview_root, mapping)
        segments_path = preview_root / "segments.csv"
        with segments_path.open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            head = list(itertools.islice(reader, 12))
        signal_stats = []
        if head:
            signal_path = preview_root / "signals" / head[0]["file"]
            signal = np.load(signal_path, mmap_mode="r")
            start = int(head[0].get("start") or 0)
            length = int(head[0].get("length") or min(signal.shape[0], 2048))
            window = np.asarray(signal[start:start + length], dtype=np.float64)
            for index, channel in enumerate(overview.get("channels", [])):
                values = window[:, index]
                signal_stats.append({"channel": channel.get("name", f"ch_{index}"), "role": channel.get("role", "signal"), "unit": channel.get("unit", ""), "mean": round(float(values.mean()), 8), "std": round(float(values.std()), 8), "min": round(float(values.min()), 8), "max": round(float(values.max()), 8)})
        return {"overview": overview, "head": head, "signal_stats": signal_stats}
    except (OSError, ValueError, KeyError) as exc:
        raise HTTPException(400, str(exc)) from exc
    finally:
        import shutil
        shutil.rmtree(preview_root, ignore_errors=True)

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
            raise HTTPException(422, "dataset_id、version、name 为必填项")
        config = {}
        if mapping:
            try:
                config = json.loads(mapping)
            except json.JSONDecodeError as exc:
                raise HTTPException(400, "mapping 不是有效 JSON") from exc
    directory, session = _session(upload_id)
    if session["owner_id"] != user.id: raise HTTPException(404, "上传会话不存在")
    directory, session, prepared = _prepare_upload(upload_id)
    if db.scalar(select(DatasetVersion).where(DatasetVersion.dataset_id == dataset_id, DatasetVersion.version == version)):
        raise HTTPException(409, "数据集版本已存在")
    normalized = prepared
    if not (prepared.is_dir() and (prepared / "segments.csv").exists() and (prepared / "signals").exists()):
        if not config:
            raise HTTPException(400, "需要先探测文件并提交字段映射")
        normalized = directory / "dataset-normalized"
        try:
            overview = build_normalized_dataset(prepared, normalized, config)
        except (OSError, ValueError) as exc:
            raise HTTPException(400, str(exc)) from exc
    data = manifest(normalized, dataset_id, version, name, include_checksum=True)
    if "overview" in locals():
        data["overview"] = {**data.get("overview", {}), **overview, "sampling_rate": overview["sample_rate_hz"]}
        data["format"] = overview["format"]
        data["mapping"] = config
    data["format"] = data.get("format", "directory")
    if data["validation"]["status"] == "invalid": raise HTTPException(400, "上传内容中没有可用数据文件")
    item = DatasetVersion(id=uuid.uuid4().hex, dataset_id=dataset_id, version=version, name=name, source_uri=normalized.as_uri(), source_type="browser_upload", manifest=data, status="validated", owner_id=user.id); db.add(item); db.commit(); db.refresh(item)
    (settings.data_root / "uploads" / upload_id / "session.json").unlink(missing_ok=True)
    return view(item)

@router.get("/{version_id}/signal")
def signal_preview(version_id: str, channel: int = Query(5, ge=0, le=7), limit: int = Query(256, ge=16, le=4096), user: User = Depends(current_user), db: Session = Depends(get_db)):
    item = db.get(DatasetVersion, version_id)
    if not item: raise HTTPException(404, "数据集版本不存在")
    root = Path(unquote(urlparse(item.source_uri).path))
    segments = root / "segments.csv"
    if not segments.exists(): raise HTTPException(404, "该数据集没有可预览的 segments.csv")
    with segments.open(encoding="utf-8", newline="") as handle: row = next(csv.DictReader(handle), None)
    if not row: raise HTTPException(404, "数据集为空")
    filename = row.get("file", "")
    signal_path = root / "signals" / (filename if filename.endswith(".npy") else f"{filename}.npy")
    if not signal_path.exists(): signal_path = root / (filename if filename.endswith(".npy") else f"{filename}.npy")
    if not signal_path.exists(): raise HTTPException(404, "找不到对应信号文件")
    signal = np.load(signal_path, mmap_mode="r")
    if signal.ndim != 2 or signal.shape[1] <= channel: raise HTTPException(400, "信号通道格式不正确")
    start, length = int(row.get("start") or 0), int(row.get("length") or min(signal.shape[0], 2048))
    values = np.asarray(signal[start:start + length, channel], dtype=float)
    step = max(1, len(values) // limit)
    return {"file": filename, "channel": channel, "values": [round(float(value), 6) for value in values[::step]]}

def seed_legacy(db: Session, owner_id: str):
    if db.scalar(select(DatasetVersion)): return
    for dataset_id in ("d1", "d2", "d3", "d4"):
        try: definition, rows = legacy_dataset(dataset_id)
        except (OSError, ValueError): continue
        prepared = split_rows(rows); source = dataset_root().resolve()
        data = manifest(source, dataset_id, "legacy", definition["name"])
        data.update({"format": "a6_dataset_clean", "segment_count": len(rows), "window": int(rows[0]["length"]), "classes": [{"id": cls, "name": CLASS_CN[definition["subset"]].get(cls, cls), "segments": sum(r["cls"] == cls for r in rows)} for cls in sorted({r["cls"] for r in rows})], "split": {"train": sum(r["split"] == "train" for r in prepared), "gap": sum(r["split"] == "gap" for r in prepared), "test": sum(r["split"] == "test" for r in prepared)}, "validation": {"status": "validated", "errors": []}})
        db.add(DatasetVersion(id=uuid.uuid4().hex, dataset_id=dataset_id, version="legacy", name=definition["name"], source_uri=source.as_uri(), source_type="legacy_local", manifest=data, status="validated", owner_id=owner_id))
    db.commit()

def normalize_legacy(db: Session) -> None:
    changed = False
    for item in db.scalars(select(DatasetVersion).where(DatasetVersion.source_type == "legacy_local")).all():
        classes = item.manifest.get("overview", {}).get("classes", item.manifest.get("classes", []))
        source = settings.legacy_dataset_path.resolve()
        if item.source_uri != source.as_uri():
            item.source_uri = source.as_uri()
            changed = True
        if isinstance(classes, list) and (not classes or isinstance(classes[0], dict)) and all("train" in entry and "test" in entry for entry in classes) and item.manifest.get("overview", {}).get("channel_stats") is not None:
            continue
        try:
            item.manifest = {**item.manifest, **manifest(source, item.dataset_id, item.version, item.name)}
            item.manifest["format"] = "a6_dataset_clean"
            changed = True
        except (OSError, ValueError): continue
    if changed: db.commit()
