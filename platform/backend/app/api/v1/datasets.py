from __future__ import annotations
import csv
import itertools
import json
import math
import shutil
import tempfile
import uuid
import zipfile
from collections import Counter
from pathlib import Path
import numpy as np
from fastapi import APIRouter, Body, Depends, File, HTTPException, Query, UploadFile
from sqlalchemy import select
from sqlalchemy.orm import Session
from app.auth.dependencies import current_user, require_roles
from app.config import settings
from app.db.models import DatasetVersion, Job, User
from app.db.session import get_db
from app.datasets.adapters import SUPPORTED_SUFFIXES, build_normalized_dataset, inspect_source_file, probe_path, probe_zip
from app.ml.dataset_spec import (
    A6_CHANNEL_NAMES,
    A6_SAMPLE_RATE_HZ,
    DatasetSpecError,
    dataset_spec_from_manifest,
)
from app.ml.feature_registry import feature_options
from app.ml.features import CLASS_CN
from app.ml.training import FEATURE_MODES, MODEL_DEFS, dataset_root, legacy_dataset, split_rows
from app.schemas.api import DatasetImportRequest, DatasetUploadCompleteRequest, RenameItemRequest
from app.storage.filesystem import manifest, resolve_import_path
from app.storage.object_store import enabled as object_storage_enabled, presigned_put, download as download_object
from app.storage.uri import path_from_uri

router = APIRouter(prefix="/datasets", tags=["datasets"])
version_router = APIRouter(prefix="/dataset-versions", tags=["dataset-versions"])
def view(item: DatasetVersion) -> dict:
    return {"id": item.id, "dataset_id": item.dataset_id, "version": item.version, "name": item.name, "source_uri": item.source_uri, "source_type": item.source_type, "status": item.status, "manifest": item.manifest, "owner_id": item.owner_id, "created_at": item.created_at}


def recorded_duration(root: Path, overview: dict, rows: list[dict] | None = None) -> float:
    sample_rate = float(overview.get("sample_rate_hz") or overview.get("sampling_rate") or 0)
    source_shapes = overview.get("source_shapes") or []
    sample_counts = [
        int(shape["shape"][0])
        for shape in source_shapes
        if isinstance(shape, dict) and isinstance(shape.get("shape"), list) and shape["shape"]
    ]
    if sample_counts:
        total_samples = sum(sample_counts)
    else:
        if rows is None:
            segments = root / "segments.csv"
            if not segments.exists():
                return 0.0
            with segments.open(encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
        ends: dict[str, int] = {}
        for row in rows:
            file_name = row.get("file", "")
            end = int(row.get("start") or 0) + int(row.get("length") or 0)
            ends[file_name] = max(ends.get(file_name, 0), end)
        total_samples = sum(ends.values())
    return round(total_samples / sample_rate, 1) if sample_rate > 0 else 0.0

@router.get("")
def catalog(user: User = Depends(current_user), db: Session = Depends(get_db)):
    return versions(user, db)

@router.get("/metadata")
def metadata(user: User = Depends(current_user), db: Session = Depends(get_db)):
    return {"datasets": [view(x) for x in db.scalars(select(DatasetVersion).order_by(DatasetVersion.created_at.desc())).all()], "channels": list(A6_CHANNEL_NAMES), "models": MODEL_DEFS, "feature_modes": FEATURE_MODES}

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
    result = view(item)
    manifest_data = dict(item.manifest)
    overview = dict(manifest_data.get("overview", manifest_data))
    legacy_rows = None
    if item.source_type == "legacy_local":
        definition, rows = legacy_dataset(item.dataset_id)
        legacy_rows = rows
        prepared = split_rows(rows)
        class_counts: dict[str, dict[str, object]] = {}
        for row in rows:
            label = row.get("cls", "unknown")
            entry = class_counts.setdefault(label, {
                "id": label,
                "name": row.get("cls_cn") or CLASS_CN.get(definition["subset"], {}).get(label, label),
                "segments": 0,
                "train": 0,
                "gap": 0,
                "test": 0,
            })
            entry["segments"] = int(entry["segments"]) + 1
        split_counts = Counter(row["split"] for row in prepared)
        for row in prepared:
            class_counts[row.get("cls", "unknown")][row["split"]] = int(class_counts[row.get("cls", "unknown")][row["split"]]) + 1
        overview.update({
            "segment_count": len(rows),
            "file_count": len({row.get("file") for row in rows}),
            "window": int(rows[0].get("length") or 0) if rows else 0,
            "group_count": len({row.get("group_id") or row.get("file", "") for row in rows}),
            "sampling_rate": A6_SAMPLE_RATE_HZ,
            "sample_rate_hz": A6_SAMPLE_RATE_HZ,
            "channels": list(A6_CHANNEL_NAMES),
            "channel_count": len(A6_CHANNEL_NAMES),
            "classes": list(class_counts.values()),
            "split": {key: split_counts.get(key, 0) for key in ("train", "gap", "test")},
        })
    root = path_from_uri(item.source_uri)
    overview["duration_s"] = recorded_duration(root, overview, legacy_rows)
    manifest_data["overview"] = overview
    result["manifest"] = manifest_data
    return result


@router.get("/{version_id}/feature-options")
def dataset_feature_options(version_id: str, user: User = Depends(current_user), db: Session = Depends(get_db)):
    """Feature modes available for this dataset, with their real dimensions."""
    item = db.get(DatasetVersion, version_id)
    if not item:
        raise HTTPException(404, "数据集版本不存在")
    try:
        spec = dataset_spec_from_manifest(item.manifest)
    except DatasetSpecError as exc:
        raise HTTPException(422, f"数据集元数据不完整：{exc}") from exc
    return {
        "options": feature_options(spec),
        "sample_rate_hz": spec.sample_rate_hz,
        "band_limit_hz": spec.band_limit_hz,
        "channel_count": spec.channel_count,
        "channels": [channel.to_metadata() for channel in spec.channels],
    }


def _dataset_upload_directory(item: DatasetVersion) -> Path | None:
    if item.source_type != "browser_upload":
        return None
    uploads_root = (settings.data_root / "uploads").resolve()
    source_path = path_from_uri(item.source_uri).resolve()
    try:
        relative = source_path.relative_to(uploads_root)
    except ValueError:
        return None
    if not relative.parts:
        return None
    return uploads_root / relative.parts[0]


@router.patch("/{version_id}")
def rename_dataset(
    version_id: str,
    payload: RenameItemRequest,
    user: User = Depends(require_roles("admin", "researcher")),
    db: Session = Depends(get_db),
):
    item = db.get(DatasetVersion, version_id)
    if not item or (item.owner_id != user.id and user.role != "admin"):
        raise HTTPException(404, "数据集版本不存在")
    name = payload.name.strip()
    if not name:
        raise HTTPException(422, "名称不能为空")
    item.name = name
    item.manifest = {**(item.manifest or {}), "name": name}
    db.commit()
    db.refresh(item)
    return view(item)


@router.delete("/{version_id}")
def delete_dataset(
    version_id: str,
    user: User = Depends(require_roles("admin", "researcher")),
    db: Session = Depends(get_db),
):
    item = db.get(DatasetVersion, version_id)
    if not item or (item.owner_id != user.id and user.role != "admin"):
        raise HTTPException(404, "数据集版本不存在")
    active_jobs = db.scalars(select(Job).where(Job.status.in_(("queued", "running")))).all()
    if any((job.config or {}).get("dataset_version_id") == version_id for job in active_jobs):
        raise HTTPException(409, "数据集正在用于运行中的训练任务，暂时无法删除")
    upload_directory = _dataset_upload_directory(item)
    db.delete(item)
    db.commit()
    if upload_directory and upload_directory.exists():
        shutil.rmtree(upload_directory)
    return {"id": version_id, "status": "deleted"}


@router.get("/{version_id}/source-files")
def source_files(
    version_id: str,
    file_name: str | None = Query(None, alias="file"),
    offset: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=200),
    user: User = Depends(current_user),
    db: Session = Depends(get_db),
):
    item = db.get(DatasetVersion, version_id)
    if not item:
        raise HTTPException(404, "数据集版本不存在")
    root = path_from_uri(item.source_uri).resolve()
    if not root.exists():
        raise HTTPException(404, "数据集源文件不存在")
    supported = SUPPORTED_SUFFIXES | {".json"}
    paths = [root] if root.is_file() and root.suffix.lower() in supported else (
        sorted(path for path in root.rglob("*") if path.is_file() and path.suffix.lower() in supported)
        if root.is_dir()
        else []
    )
    files = [
        {"file": path.name if root.is_file() else path.relative_to(root).as_posix(), "format": path.suffix.lower().lstrip("."), "size_bytes": path.stat().st_size}
        for path in paths
    ]
    if not file_name:
        return {"files": files}
    candidate = (root / file_name).resolve() if root.is_dir() else root
    if root.is_dir():
        try:
            candidate.relative_to(root)
        except ValueError as exc:
            raise HTTPException(404, "数据文件不存在") from exc
    if not candidate.is_file() or candidate.suffix.lower() not in supported:
        raise HTTPException(404, "数据文件不存在")
    try:
        preview = inspect_source_file(candidate, offset, limit)
    except (OSError, ValueError, ImportError) as exc:
        raise HTTPException(422, f"无法读取所选数据文件：{exc}") from exc
    return {"files": files, "file": file_name if root.is_dir() else candidate.name, **preview}

@router.post("/import")
def import_directory(payload: DatasetImportRequest, user: User = Depends(require_roles("admin")), db: Session = Depends(get_db)):
    if db.scalar(select(DatasetVersion).where(DatasetVersion.dataset_id == payload.dataset_id, DatasetVersion.version == payload.version)):
        raise HTTPException(409, "数据集版本已存在")
    path = resolve_import_path(payload.path)
    data = manifest(path, payload.dataset_id, payload.version, payload.name, payload.checksum, default_sample_rate_hz=payload.sample_rate_hz)
    if data["validation"]["status"] == "invalid": raise HTTPException(400, "目录中没有可用数据文件")
    overview = data.get("overview")
    if overview is not None and not overview.get("sampling_rate"):
        raise HTTPException(422, "segments.csv 没有声明采样率；请填写采样率，或在 segments.csv 中提供 sample_rate_hz 列")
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

def _normalized_package(path: Path) -> bool:
    return path.is_dir() and (path / "segments.csv").is_file() and (path / "signals").is_dir()


def _package_root(extract_root: Path) -> Path:
    """Directory that holds ``segments.csv`` inside an extracted package."""
    if (extract_root / "segments.csv").is_file():
        return extract_root
    candidates = [p for p in extract_root.iterdir() if p.is_dir() and (p / "segments.csv").is_file()]
    if len(candidates) > 1:
        raise HTTPException(400, "压缩包包含多个标准数据集目录，无法确定根目录")
    return candidates[0] if candidates else extract_root


def _package_sample_rate(root: Path, mapping: dict) -> float | None:
    """A normalized package keeps its own rate; the mapping is the fallback."""
    segments = root / "segments.csv"
    if segments.is_file():
        with segments.open(encoding="utf-8", newline="") as handle:
            first = next(csv.DictReader(handle), None)
        try:
            rate = float((first or {}).get("sample_rate_hz") or 0)
        except (TypeError, ValueError):
            rate = 0.0
        if rate > 0:
            return rate
    try:
        rate = float(mapping.get("sample_rate_hz") or 0)
    except (TypeError, ValueError):
        rate = 0.0
    return rate if rate > 0 else None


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
    return directory, session, _package_root(extract_root)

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

def _segment_preview(root: Path, overview: dict, limit: int = 12) -> dict:
    """First segment rows plus statistics of one window, for the import preview."""
    with (root / "segments.csv").open(encoding="utf-8", newline="") as handle:
        head = list(itertools.islice(csv.DictReader(handle), limit))
    signal_stats: list[dict] = []
    if not head:
        return {"head": head, "signal_stats": signal_stats}
    filename = str(head[0].get("file") or "")
    signal_path = root / "signals" / (filename if filename.endswith(".npy") else f"{filename}.npy")
    if not signal_path.exists():
        signal_path = root / (filename if filename.endswith(".npy") else f"{filename}.npy")
    signal = np.load(signal_path, mmap_mode="r")
    start = int(head[0].get("start") or 0)
    length = int(head[0].get("length") or min(signal.shape[0], 2048))
    window = np.asarray(signal[start:start + length], dtype=np.float64)
    details = overview.get("channel_details") or overview.get("channels") or []
    width = window.shape[1] if window.ndim > 1 else 0
    for index, channel in enumerate(details[:width]):
        if isinstance(channel, str):
            name, role, unit = channel, "signal", ""
        else:
            name = str(channel.get("name") or f"channel_{index}")
            role = str(channel.get("role") or "signal")
            unit = str(channel.get("unit") or "")
        values = window[:, index]
        signal_stats.append({"channel": name, "role": role, "unit": unit, "mean": round(float(values.mean()), 8), "std": round(float(values.std()), 8), "min": round(float(values.min()), 8), "max": round(float(values.max()), 8)})
    return {"head": head, "signal_stats": signal_stats}


@router.post("/upload-sessions/{upload_id}/preview")
def preview_upload(upload_id: str, payload: dict, user: User = Depends(require_roles("admin", "researcher"))):
    directory, session = _session(upload_id)
    if session["owner_id"] != user.id: raise HTTPException(404, "上传会话不存在")
    _, _, prepared = _prepare_upload(upload_id)
    mapping = payload.get("mapping") if isinstance(payload.get("mapping"), dict) else payload
    if _normalized_package(prepared):
        sample_rate = _package_sample_rate(prepared, mapping)
        if sample_rate is None:
            raise HTTPException(422, "压缩包已包含标准 segments.csv，但没有声明采样率；请在映射中填写采样率后重试")
        overview = manifest(prepared, "preview", "preview", "preview", default_sample_rate_hz=sample_rate).get("overview") or {}
        try:
            rows = _segment_preview(prepared, overview)
        except (OSError, ValueError, KeyError) as exc:
            raise HTTPException(400, str(exc)) from exc
        return {"overview": {**overview, "sample_rate_hz": overview.get("sampling_rate")}, **rows}
    preview_root = Path(tempfile.mkdtemp(prefix="preview-", dir=directory))
    try:
        overview = build_normalized_dataset(prepared, preview_root, mapping)
        return {"overview": overview, **_segment_preview(preview_root, overview)}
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
    normalized = prepared if _normalized_package(prepared) else None
    if normalized is None:
        if not config:
            raise HTTPException(400, "需要先探测文件并提交字段映射")
        normalized = directory / "dataset-normalized"
        try:
            overview = build_normalized_dataset(prepared, normalized, config)
        except (OSError, ValueError) as exc:
            raise HTTPException(400, str(exc)) from exc
        data = manifest(normalized, dataset_id, version, name, include_checksum=True, default_sample_rate_hz=overview["sample_rate_hz"])
        data["overview"] = {**overview, "sampling_rate": overview["sample_rate_hz"]}
        data["format"] = overview["format"]
        data["mapping"] = config
    else:
        sample_rate = _package_sample_rate(normalized, config)
        if sample_rate is None:
            raise HTTPException(422, "压缩包已包含标准 segments.csv，但没有声明采样率；请在映射中填写采样率后重试")
        data = manifest(normalized, dataset_id, version, name, include_checksum=True, default_sample_rate_hz=sample_rate)
        data["format"] = "gearsense_normalized_v2"
        data["mapping"] = {"source": "normalized_package", "sample_rate_hz": sample_rate}
    if data["validation"]["status"] == "invalid": raise HTTPException(400, "上传内容中没有可用数据文件")
    item = DatasetVersion(id=uuid.uuid4().hex, dataset_id=dataset_id, version=version, name=name, source_uri=normalized.as_uri(), source_type="browser_upload", manifest=data, status="validated", owner_id=user.id); db.add(item); db.commit(); db.refresh(item)
    (settings.data_root / "uploads" / upload_id / "session.json").unlink(missing_ok=True)
    return view(item)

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
    item = db.get(DatasetVersion, version_id)
    if not item: raise HTTPException(404, "数据集版本不存在")
    root = path_from_uri(item.source_uri)
    segments = root / "segments.csv"
    if not segments.exists(): raise HTTPException(404, "该数据集没有可预览的 segments.csv")
    with segments.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if file_name:
        row = next((candidate for candidate in rows if candidate.get("file") == file_name), None)
        if row is None:
            raise HTTPException(404, "找不到所选信号文件")
    else:
        row = rows[0] if rows else None
    if not row: raise HTTPException(404, "数据集为空")
    filename = row.get("file", "")
    signal_path = root / "signals" / (filename if filename.endswith(".npy") else f"{filename}.npy")
    if not signal_path.exists(): signal_path = root / (filename if filename.endswith(".npy") else f"{filename}.npy")
    if not signal_path.exists(): raise HTTPException(404, "找不到对应信号文件")
    signal = np.load(signal_path, mmap_mode="r")
    if signal.ndim != 2 or signal.shape[1] <= channel: raise HTTPException(400, "信号通道格式不正确")
    window_start = int(start if start is not None else row.get("start") or 0)
    window_length = int(length if length is not None else row.get("length") or min(signal.shape[0], 2048))
    window_start = min(window_start, max(signal.shape[0] - 1, 0))
    window = np.asarray(signal[window_start:window_start + window_length, channel], dtype=float)
    finite_mask = np.isfinite(window)
    valid = window[finite_mask]
    sample_rate = float(row.get("sample_rate_hz") or item.manifest.get("overview", {}).get("sample_rate_hz") or item.manifest.get("overview", {}).get("sampling_rate") or 0)
    mean = float(valid.mean()) if len(valid) else 0.0
    centered = valid - mean
    std = float(valid.std()) if len(valid) else 0.0
    rms = float(np.sqrt(np.mean(np.square(valid)))) if len(valid) else 0.0
    skewness = float(np.mean(np.power(centered / std, 3))) if len(valid) and std else 0.0
    kurtosis = float(np.mean(np.power(centered / std, 4)) - 3.0) if len(valid) and std else 0.0
    crest_factor = float(np.max(np.abs(valid)) / rms) if len(valid) and rms else 0.0
    histogram_counts: list[int] = []
    histogram_edges: list[float] = []
    if len(valid):
        histogram_counts_array, histogram_edges_array = np.histogram(valid, bins=32)
        histogram_counts = histogram_counts_array.astype(int).tolist()
        histogram_edges = histogram_edges_array.astype(float).tolist()

    # Preserve local extrema when reducing large windows so impulses remain visible.
    point_indices: list[int] = []
    if len(window) <= limit:
        point_indices = list(range(len(window)))
    elif len(window):
        bucket_size = math.ceil(len(window) / limit)
        for bucket_start in range(0, len(window), bucket_size):
            bucket_end = min(bucket_start + bucket_size, len(window))
            bucket = window[bucket_start:bucket_end]
            finite_offsets = np.flatnonzero(np.isfinite(bucket))
            if not len(finite_offsets):
                point_indices.append(bucket_start)
                continue
            finite_values = bucket[finite_offsets]
            extrema = {
                int(finite_offsets[int(np.argmin(finite_values))]),
                int(finite_offsets[int(np.argmax(finite_values))]),
            }
            point_indices.extend(bucket_start + offset for offset in sorted(extrema))
    spectrum: list[dict[str, float]] = []
    if len(window) >= 2:
        taper = np.hanning(len(window))
        spectrum_input = np.where(finite_mask, window, mean) - mean
        amplitudes = np.abs(np.fft.rfft(spectrum_input * taper)) / max(float(taper.sum()), 1.0)
        amplitudes[1:] *= 2.0
        if len(window) % 2 == 0 and len(amplitudes) > 1:
            amplitudes[-1] *= 0.5
        frequencies = np.fft.rfftfreq(len(window), d=(1.0 / sample_rate if sample_rate > 0 else 1.0))
        spectrum_step = max(1, math.ceil(len(frequencies) / limit))
        for bucket_start in range(0, len(frequencies), spectrum_step):
            bucket_end = min(bucket_start + spectrum_step, len(frequencies))
            index = bucket_start + int(np.argmax(amplitudes[bucket_start:bucket_end]))
            spectrum.append({"frequency_hz" if sample_rate > 0 else "frequency_per_sample": round(float(frequencies[index]), 6), "amplitude": round(float(amplitudes[index]), 8)})
    return {
        "file": filename,
        "channel": channel,
        "start": window_start,
        "length": int(len(window)),
        "sample_rate_hz": sample_rate,
        "summary": {
            "mean": round(mean, 8),
            "std": round(std, 8),
            "min": round(float(valid.min()), 8) if len(valid) else 0,
            "max": round(float(valid.max()), 8) if len(valid) else 0,
            "rms": round(rms, 8),
            "kurtosis": round(kurtosis, 8),
            "skewness": round(skewness, 8),
            "crest_factor": round(crest_factor, 8),
            "p95_abs": round(float(np.percentile(np.abs(valid), 95)), 8) if len(valid) else 0,
            "valid_samples": int(len(valid)),
            "non_finite_samples": int(len(window) - len(valid)),
        },
        "values": [round(float(window[index]), 6) if finite_mask[index] else None for index in point_indices],
        "times_s": [round(float((window_start + index) / sample_rate), 8) if sample_rate > 0 else float(index) for index in point_indices],
        "spectrum": spectrum,
        "histogram": [
            {
                "value": round(float((histogram_edges[index] + histogram_edges[index + 1]) / 2), 8),
                "count": histogram_counts[index],
                "lower": round(histogram_edges[index], 8),
                "upper": round(histogram_edges[index + 1], 8),
            }
            for index in range(len(histogram_counts))
        ],
        "frequency_unit": "Hz" if sample_rate > 0 else "cycles/sample",
    }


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
    """Return an inspectable, filterable view of the normalized segment table."""
    item = db.get(DatasetVersion, version_id)
    if not item:
        raise HTTPException(404, "数据集版本不存在")
    root = path_from_uri(item.source_uri)
    segments = root / "segments.csv"
    if not segments.exists():
        raise HTTPException(404, "该数据集没有可查看的 segments.csv")
    if item.source_type == "legacy_local":
        _, raw_rows = legacy_dataset(item.dataset_id)
    else:
        with segments.open(encoding="utf-8", newline="") as handle:
            raw_rows = list(csv.DictReader(handle))
    if not raw_rows:
        return {"rows": [], "total": 0, "columns": [], "facets": {"classes": [], "groups": [], "splits": []}, "files": []}

    split_rows_data = split_rows(raw_rows)
    try:
        metadata_filters = json.loads(metadata_filter) if metadata_filter else {}
    except json.JSONDecodeError as exc:
        raise HTTPException(422, "meta 必须是 JSON 对象") from exc
    if not isinstance(metadata_filters, dict) or len(metadata_filters) > 20:
        raise HTTPException(422, "meta 必须是最多包含 20 项的 JSON 对象")
    metadata_filters = {str(key): str(value) for key, value in metadata_filters.items() if value}
    overview = item.manifest.get("overview", item.manifest)
    default_sample_rate = float(overview.get("sample_rate_hz") or overview.get("sampling_rate") or 0)

    def normalize(raw: dict[str, str]) -> dict[str, object]:
        core_fields = {"file", "cls", "cls_cn", "start", "length", "sample_rate_hz", "group_id", "split"}
        metadata = {
            (key[5:] if key.startswith("meta_") else key): value
            for key, value in raw.items()
            if key not in core_fields and value
        }
        return {
            "id": f"{raw.get('file', '')}:{raw.get('start', '0')}",
            "file": raw.get("file", ""),
            "class": raw.get("cls", "unknown"),
            "label": raw.get("cls_cn") or raw.get("cls", "unknown"),
            "group": raw.get("group_id") or raw.get("file", ""),
            "split": raw.get("split", ""),
            "start": int(raw.get("start") or 0),
            "length": int(raw.get("length") or 0),
            "sample_rate_hz": float(raw.get("sample_rate_hz") or default_sample_rate),
            "metadata": metadata,
        }

    normalized = [normalize(raw) for raw in split_rows_data]
    class_values = sorted({str(row["class"]) for row in normalized})
    group_values = sorted({str(row["group"]) for row in normalized if row["group"]})
    splits = ["train", "gap", "test"]
    filtered = [row for row in normalized if (
        (not classes_filter or str(row["class"]) in classes_filter)
        and (not groups_filter or str(row["group"]) in groups_filter)
        and (not split or str(row["split"]) == split)
        and all(str(row["metadata"].get(key, "")) == value for key, value in metadata_filters.items())
        and (not search or search.lower() in " ".join([*(str(row[key]) for key in ("file", "class", "label", "group")), *(str(value) for value in row["metadata"].values())]).lower())
    )]
    metadata_facets: dict[str, list[str]] = {}
    for row in normalized:
        for key, value in row["metadata"].items():
            if value:
                metadata_facets.setdefault(key, []).append(str(value))
    metadata_facets = {key: sorted(set(values)) for key, values in metadata_facets.items()}
    file_counts: dict[str, dict[str, object]] = {}
    for row in filtered:
        file = str(row["file"])
        summary = file_counts.setdefault(file, {"file": file, "segments": 0, "classes": set(), "groups": set()})
        summary["segments"] = int(summary["segments"]) + 1
        summary["classes"].add(str(row["class"]))
        summary["groups"].add(str(row["group"]))
    files = [
        {**summary, "classes": sorted(summary["classes"]), "groups": sorted(summary["groups"])}
        for summary in file_counts.values()
    ]
    class_counts: dict[str, dict[str, int | str]] = {}
    for row in filtered:
        name = str(row["class"])
        counts = class_counts.setdefault(name, {"name": name, "count": 0, **{key: 0 for key in splits}})
        counts["count"] = int(counts["count"]) + 1
        split_name = str(row["split"])
        if split_name in splits:
            counts[split_name] = int(counts[split_name]) + 1
    return {
        "rows": filtered[offset:offset + limit],
        "total": len(filtered),
        "columns": ["file", "class", "label", "group", "split", "start", "length", "sample_rate_hz"],
        "facets": {"classes": class_values, "groups": group_values, "splits": splits},
        "metadata_facets": metadata_facets,
        "summary": {
            "classes": [class_counts[name] for name in sorted(class_counts)],
            "splits": [
                {"name": value, "count": sum(row["split"] == value for row in filtered)}
                for value in splits
            ],
        },
        "files": files,
    }

def seed_legacy(db: Session, owner_id: str):
    if db.scalar(select(DatasetVersion)): return
    for dataset_id in ("d1", "d2", "d3", "d4"):
        try: definition, rows = legacy_dataset(dataset_id)
        except (OSError, ValueError): continue
        prepared = split_rows(rows); source = dataset_root().resolve()
        data = manifest(source, dataset_id, "legacy", definition["name"], default_sample_rate_hz=A6_SAMPLE_RATE_HZ)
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
            item.manifest = {**item.manifest, **manifest(source, item.dataset_id, item.version, item.name, default_sample_rate_hz=A6_SAMPLE_RATE_HZ)}
            item.manifest["format"] = "a6_dataset_clean"
            changed = True
        except (OSError, ValueError): continue
    if changed: db.commit()
