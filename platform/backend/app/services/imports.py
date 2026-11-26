"""Import use cases: upload session → probe → preview → complete.

The wizard's steps are also the assistant's tools, so they live here rather
than in the route: each one is a bounded, side-effect-aware operation.
"""

from __future__ import annotations

import csv
import itertools
import json
import shutil
import tempfile
import uuid
import zipfile
from pathlib import Path

import numpy as np
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.config import settings
from app.db.models import DatasetVersion, User
from app.datasets.adapters import build_normalized_dataset, probe_path, probe_zip
from app.errors import DomainError
from app.services.datasets import persist_segments, view
from app.storage.filesystem import manifest, resolve_import_path
from app.storage.object_store import download as download_object, enabled as object_storage_enabled, presigned_put


def session(upload_id: str) -> tuple[Path, dict]:
    directory = settings.data_root / "uploads" / upload_id
    file = directory / "session.json"
    if not file.exists():
        raise DomainError(404, "上传会话不存在", code="UPLOAD_SESSION_MISSING")
    return directory, json.loads(file.read_text(encoding="utf-8"))


def owned_session(upload_id: str, user: User) -> tuple[Path, dict]:
    directory, data = session(upload_id)
    if data["owner_id"] != user.id:
        raise DomainError(404, "上传会话不存在", code="UPLOAD_SESSION_MISSING")
    return directory, data


def create_session(filename: str, user: User) -> dict:
    upload_id = uuid.uuid4().hex
    safe_name = Path(filename).name
    directory = settings.data_root / "uploads" / upload_id
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / safe_name
    if object_storage_enabled():
        key = f"uploads/{user.id}/{upload_id}/{safe_name}"
        (directory / "session.json").write_text(json.dumps({"mode": "object", "key": key, "owner_id": user.id, "filename": safe_name}), encoding="utf-8")
        return {"upload_id": upload_id, "upload_url": presigned_put(key), "upload_mode": "object"}
    (directory / "session.json").write_text(json.dumps({"mode": "filesystem", "path": str(destination), "owner_id": user.id, "filename": safe_name}), encoding="utf-8")
    return {"upload_id": upload_id, "upload_url": f"/api/v1/datasets/upload-sessions/{upload_id}/file", "upload_mode": "filesystem"}


def upload_destination(upload_id: str, user: User) -> Path:
    """Where the route should write an uploaded body."""
    _, data = owned_session(upload_id, user)
    if data.get("mode") == "object":
        raise DomainError(400, "该上传会话需要直接上传到对象存储", code="UPLOAD_MODE_OBJECT")
    return Path(data["path"])


def normalized_package(path: Path) -> bool:
    return path.is_dir() and (path / "segments.csv").is_file() and (path / "signals").is_dir()


def package_root(extract_root: Path) -> Path:
    """Directory that holds ``segments.csv`` inside an extracted package."""
    if (extract_root / "segments.csv").is_file():
        return extract_root
    candidates = [p for p in extract_root.iterdir() if p.is_dir() and (p / "segments.csv").is_file()]
    if len(candidates) > 1:
        raise DomainError(400, "压缩包包含多个标准数据集目录，无法确定根目录", code="PACKAGE_AMBIGUOUS")
    return candidates[0] if candidates else extract_root


def package_sample_rate(root: Path, mapping: dict) -> float | None:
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


def prepare_upload(upload_id: str) -> tuple[Path, dict, Path]:
    """Return the session directory, its metadata, and the readable source."""
    directory, data = session(upload_id)
    uploaded = Path(data["path"]) if data.get("mode") != "object" else directory / data["filename"]
    if data.get("mode") == "object" and not uploaded.exists():
        download_object(data["key"], uploaded)
    if not uploaded.exists():
        raise DomainError(400, "上传文件不存在", code="UPLOAD_MISSING")
    if uploaded.suffix.lower() != ".zip":
        return directory, data, uploaded
    with zipfile.ZipFile(uploaded) as archive:
        names = [name.replace("\\", "/").lower() for name in archive.namelist()]
    has_segments = any(name.endswith("/segments.csv") or name == "segments.csv" for name in names)
    has_signals = any("/signals/" in name and name.endswith(".npy") for name in names)
    if not (has_segments and has_signals):
        return directory, data, uploaded
    extract_root = directory / "dataset"
    if not extract_root.exists():
        extract_root.mkdir(exist_ok=True)
        with zipfile.ZipFile(uploaded) as archive:
            root = extract_root.resolve()
            for member in archive.infolist():
                target = (extract_root / member.filename).resolve()
                try:
                    target.relative_to(root)
                except ValueError as exc:
                    raise DomainError(400, "压缩包包含非法路径", code="PACKAGE_UNSAFE_PATH") from exc
            archive.extractall(extract_root)
    return directory, data, package_root(extract_root)


def probe(upload_id: str, user: User) -> dict:
    _, data = owned_session(upload_id, user)
    _, _, prepared = prepare_upload(upload_id)
    probed = probe_zip(prepared, data.get("filename", "")) if prepared.is_file() and prepared.suffix.lower() == ".zip" else probe_path(prepared, data.get("filename", ""))
    return {"upload_id": upload_id, "root": str(prepared), **probed}


def segment_preview(root: Path, overview: dict, limit: int = 12) -> dict:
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


def preview(upload_id: str, payload: dict, user: User) -> dict:
    """Dry-run the mapping in a temporary directory; nothing is registered."""
    directory, _ = owned_session(upload_id, user)
    _, _, prepared = prepare_upload(upload_id)
    mapping = payload.get("mapping") if isinstance(payload.get("mapping"), dict) else payload
    if normalized_package(prepared):
        sample_rate = package_sample_rate(prepared, mapping)
        if sample_rate is None:
            raise DomainError(422, "压缩包已包含标准 segments.csv，但没有声明采样率；请在映射中填写采样率后重试", code="SAMPLE_RATE_MISSING", field="sample_rate_hz")
        overview = manifest(prepared, "preview", "preview", "preview", default_sample_rate_hz=sample_rate).get("overview") or {}
        try:
            rows = segment_preview(prepared, overview)
        except (OSError, ValueError, KeyError) as exc:
            raise DomainError(400, str(exc), code="PREVIEW_FAILED") from exc
        return {"overview": {**overview, "sample_rate_hz": overview.get("sampling_rate")}, **rows}
    preview_root = Path(tempfile.mkdtemp(prefix="preview-", dir=directory))
    try:
        overview = build_normalized_dataset(prepared, preview_root, mapping)
        return {"overview": overview, **segment_preview(preview_root, overview)}
    except (OSError, ValueError, KeyError) as exc:
        raise DomainError(400, str(exc), code="IMPORT_MAPPING_INVALID") from exc
    finally:
        shutil.rmtree(preview_root, ignore_errors=True)


def import_directory(payload, db: Session, user: User) -> dict:
    """Register a directory already present on the server."""
    if db.scalar(select(DatasetVersion).where(DatasetVersion.dataset_id == payload.dataset_id, DatasetVersion.version == payload.version)):
        raise DomainError(409, "数据集版本已存在", code="DATASET_VERSION_EXISTS")
    path = resolve_import_path(payload.path)
    data = manifest(path, payload.dataset_id, payload.version, payload.name, payload.checksum, default_sample_rate_hz=payload.sample_rate_hz)
    if data["validation"]["status"] == "invalid":
        raise DomainError(400, "目录中没有可用数据文件", code="DATASET_EMPTY")
    overview = data.get("overview")
    if overview is not None and not overview.get("sampling_rate"):
        raise DomainError(422, "segments.csv 没有声明采样率；请填写采样率，或在 segments.csv 中提供 sample_rate_hz 列", code="SAMPLE_RATE_MISSING", field="sample_rate_hz")
    item = DatasetVersion(id=uuid.uuid4().hex, dataset_id=payload.dataset_id, version=payload.version, name=payload.name, source_uri=path.as_uri(), source_type="mounted_path", manifest=data, status="validated", owner_id=user.id)
    db.add(item)
    db.commit()
    db.refresh(item)
    persist_segments(db, item)
    return view(item)


def complete(
    upload_id: str,
    dataset_id: str,
    version: str,
    name: str,
    mapping: dict,
    db: Session,
    user: User,
) -> dict:
    """Register the uploaded source (or package) as a dataset version."""
    directory, _ = owned_session(upload_id, user)
    directory, _, prepared = prepare_upload(upload_id)
    if db.scalar(select(DatasetVersion).where(DatasetVersion.dataset_id == dataset_id, DatasetVersion.version == version)):
        raise DomainError(409, "数据集版本已存在", code="DATASET_VERSION_EXISTS")
    normalized = prepared if normalized_package(prepared) else None
    if normalized is None:
        if not mapping:
            raise DomainError(400, "需要先探测文件并提交字段映射", code="IMPORT_MAPPING_REQUIRED")
        # Build privately and swap the finished package in, so two concurrent
        # submits cannot walk a half-written directory.
        normalized = directory / "dataset-normalized"
        build = directory / f"dataset-build-{uuid.uuid4().hex[:8]}"
        try:
            overview = build_normalized_dataset(prepared, build, mapping)
            data = manifest(build, dataset_id, version, name, include_checksum=True, default_sample_rate_hz=overview["sample_rate_hz"])
        except (OSError, ValueError) as exc:
            shutil.rmtree(build, ignore_errors=True)
            raise DomainError(400, str(exc), code="IMPORT_MAPPING_INVALID") from exc
        except Exception:
            shutil.rmtree(build, ignore_errors=True)
            raise
        data["overview"] = {**overview, "sampling_rate": overview["sample_rate_hz"]}
        data["format"] = overview["format"]
        data["mapping"] = mapping
        shutil.rmtree(normalized, ignore_errors=True)
        build.rename(normalized)
        data["source_uri"] = normalized.as_uri()
    else:
        sample_rate = package_sample_rate(normalized, mapping)
        if sample_rate is None:
            raise DomainError(422, "压缩包已包含标准 segments.csv，但没有声明采样率；请在映射中填写采样率后重试", code="SAMPLE_RATE_MISSING", field="sample_rate_hz")
        data = manifest(normalized, dataset_id, version, name, include_checksum=True, default_sample_rate_hz=sample_rate)
        data["format"] = "gearsense_normalized_v2"
        data["mapping"] = {"source": "normalized_package", "sample_rate_hz": sample_rate}
    if data["validation"]["status"] == "invalid":
        raise DomainError(400, "上传内容中没有可用数据文件", code="DATASET_EMPTY")
    item = DatasetVersion(id=uuid.uuid4().hex, dataset_id=dataset_id, version=version, name=name, source_uri=normalized.as_uri(), source_type="browser_upload", manifest=data, status="validated", owner_id=user.id)
    db.add(item)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise DomainError(409, "数据集版本已存在", code="DATASET_VERSION_EXISTS") from None
    db.refresh(item)
    persist_segments(db, item)
    (settings.data_root / "uploads" / upload_id / "session.json").unlink(missing_ok=True)
    return view(item)