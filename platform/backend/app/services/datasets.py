"""Dataset read/write use cases.

Routes stay HTTP-shaped: parse, authorize, call one of these, return the dict.
Keeping the logic here means the assistant, a CLI, or a test can run the same
use case without going through FastAPI.
"""

from __future__ import annotations

import csv
import json
import math
import shutil
import uuid
from collections import Counter
from pathlib import Path

import numpy as np
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app import capabilities
from app.contracts import PlanV2
from app.ml.plan_resolver import plan_schema, resolve_plan, snapshot_from_version
from app.ml.preprocessing_chain import apply_window, compile_chain
from app.config import settings
from app.db.models import DatasetSegment, DatasetVersion, Job, User
from app.datasets.adapters import SUPPORTED_SUFFIXES, inspect_source_file
from app.errors import DomainError
from app.insights import dataset_card
from app.datasets.legacy_a6 import A6_CHANNEL_NAMES, A6_SAMPLE_RATE_HZ
from app.ml.dataset_spec import DatasetSpecError, dataset_spec_from_manifest
from app.ml.feature_registry import feature_options
from app.ml.features import CLASS_CN
from app.ml.training import dataset_root, legacy_dataset, split_rows
from app.storage.filesystem import manifest
from app.storage.uri import path_from_uri


def view(item: DatasetVersion) -> dict:
    return {"id": item.id, "dataset_id": item.dataset_id, "version": item.version, "name": item.name, "source_uri": item.source_uri, "source_type": item.source_type, "status": item.status, "manifest": item.manifest, "owner_id": item.owner_id, "created_at": item.created_at}


def list_versions(db: Session, user: User | None = None) -> list[dict]:
    query = select(DatasetVersion).order_by(DatasetVersion.created_at.desc())
    if user is not None and user.role != "admin":
        query = query.where(DatasetVersion.owner_id == user.id)
    return [view(x) for x in db.scalars(query).all()]


INTERNAL_SEGMENT_FIELDS = {
    "file", "cls", "cls_cn", "labels", "start", "length", "sample_rate_hz",
    "group_id", "split", "cv_fold", "subset", "cond",
}


def persist_segments(db: Session, item: DatasetVersion) -> int:
    """Write the normalized segment rows to the indexed table."""
    root = path_from_uri(item.source_uri)
    segments = root / "segments.csv"
    if not segments.is_file():
        return 0
    with segments.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        return 0
    from app.ml.splits import DEFAULT_RATIOS, build_split

    assignment = build_split(rows, strategy="file_temporal", ratios=DEFAULT_RATIOS, gap_windows=0, cv_folds=0)
    values = []
    for row in assignment.rows:
        metadata = {
            (key[5:] if key.startswith("meta_") else key): value
            for key, value in row.items()
            if key not in INTERNAL_SEGMENT_FIELDS and value
        }
        values.append(
            {
                "id": f"{item.id}:{row.get('file', '')}:{row.get('start', 0)}",
                "version_id": item.id,
                "file": str(row.get("file", "")),
                "cls": str(row.get("cls", "unknown")),
                "cls_cn": str(row.get("cls_cn") or row.get("cls") or ""),
                "labels": str(row.get("labels") or ""),
                "start": int(row.get("start") or 0),
                "length": int(row.get("length") or 0),
                "group_id": str(row.get("group_id") or row.get("file") or ""),
                "sample_rate_hz": float(row.get("sample_rate_hz") or 0),
                "split": str(row.get("split") or "train"),
                "meta_json": metadata,
            }
        )
    db.query(DatasetSegment).filter(DatasetSegment.version_id == item.id).delete(synchronize_session=False)
    db.bulk_insert_mappings(DatasetSegment, values)
    db.commit()
    return len(values)


def backfill_missing_segments(db: Session) -> int:
    """Populate the indexed segment table for versions imported before it existed."""
    from sqlalchemy import func

    count = 0
    for item in db.scalars(select(DatasetVersion)).all():
        has_rows = db.scalar(select(func.count()).select_from(DatasetSegment).where(DatasetSegment.version_id == item.id))
        if has_rows:
            continue
        try:
            count += 1 if persist_segments(db, item) else 0
        except Exception:
            continue
    return count


def get_version(db: Session, version_id: str) -> DatasetVersion:
    item = db.get(DatasetVersion, version_id)
    if not item:
        raise DomainError(404, "数据集版本不存在", code="DATASET_NOT_FOUND")
    return item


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


def detail(db: Session, version_id: str) -> dict:
    """Dataset detail with the overview normalized for the UI."""
    item = get_version(db, version_id)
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


def plan_schema_for(db: Session, version_id: str) -> dict:
    item = get_version(db, version_id)
    try:
        return {"dataset_version_id": item.id, **plan_schema(snapshot_from_version(item))}
    except DatasetSpecError as exc:
        raise DomainError(422, f"数据集元数据不完整：{exc}", code="DATASET_SPEC_INCOMPLETE") from exc


def plan_preview_for(db: Session, version_id: str, plan: PlanV2) -> dict:
    item = get_version(db, version_id)
    timestamp = None
    snapshot = snapshot_from_version(item)
    try:
        resolved = resolve_plan(plan, snapshot, purpose="preview")
    except DomainError:
        raise
    except Exception as exc:
        raise DomainError(422, f"计划无法解析：{exc}", code="PLAN_RESOLUTION_FAILED") from exc
    preview = resolved.preview()
    return {
        "ok": not resolved.blockers,
        "schema_version": 2,
        "dataset": {"version_id": item.id, "name": item.name},
        "resolution": {
            "route": preview["route"],
            "feature_mode": preview["feature_mode"],
            "dimension": preview["dimension"],
            "window": preview["window"],
            "sample_rate_hz": preview["sample_rate_hz"],
            "channels": preview["channels"],
            "preprocessing_steps": preview["preprocessing_steps"],
            "split": preview["split"],
        },
        "counts": preview["counts"],
        "warnings": resolved.warnings,
        "blockers": resolved.blockers,
        "estimate": preview["estimate"],
        "feature_names_sample": preview["feature_names_sample"],
    }


def preprocess_preview_for(db: Session, version_id: str, payload) -> dict:
    item = get_version(db, version_id)
    root = path_from_uri(item.source_uri)
    rows = list(csv.DictReader((root / "segments.csv").open(encoding="utf-8", newline="")) ) if (root / "segments.csv").is_file() else []
    row = next((value for value in rows if value.get("file") == payload.file), None)
    if row is None and rows:
        row = rows[0]
    filename = str((row or {}).get("file") or payload.file)
    signal_path = root / "signals" / (filename if filename.endswith(".npy") else f"{filename}.npy")
    if not signal_path.exists():
        signal_path = root / (filename if filename.endswith(".npy") else f"{filename}.npy")
    if not signal_path.exists():
        raise DomainError(404, "找不到对应信号文件", code="SIGNAL_FILE_MISSING")
    signal = np.load(signal_path, mmap_mode="r")
    if signal.ndim != 2 or signal.shape[1] <= int(payload.channel):
        raise DomainError(400, "信号通道格式不正确", code="SIGNAL_CHANNEL_INVALID")
    start = int(payload.start if payload.start is not None else (row or {}).get("start") or 0)
    length = int(payload.length or (row or {}).get("length") or min(signal.shape[0], 4096))
    length = max(16, min(length, 65536))
    window = np.asarray(signal[start : start + length], dtype=np.float64)
    chain = compile_chain(payload.chain)
    result = apply_window(window, float(item.manifest.get("overview", {}).get("sample_rate_hz") or item.manifest.get("overview", {}).get("sampling_rate") or 0), chain)
    channel = int(payload.channel)
    return {
        "file": filename,
        "start": start,
        "length": int(window.shape[0]),
        "channel": channel,
        "original": [round(float(value), 6) for value in window[:, channel]],
        "processed": [round(float(value), 6) for value in result.values[:, channel]],
        "steps": list(result.steps),
        "sample_rate_hz": result.sample_rate_hz,
    }


def feature_options_for(db: Session, version_id: str) -> dict:
    """Feature modes available for this dataset, with their real dimensions."""
    item = get_version(db, version_id)
    try:
        spec = dataset_spec_from_manifest(item.manifest)
    except DatasetSpecError as exc:
        raise DomainError(422, f"数据集元数据不完整：{exc}", code="DATASET_SPEC_INCOMPLETE") from exc
    return {
        "options": feature_options(spec),
        "sample_rate_hz": spec.sample_rate_hz,
        "band_limit_hz": spec.band_limit_hz,
        "channel_count": spec.channel_count,
        "channels": [channel.to_metadata() for channel in spec.channels],
    }


def dataset_insights(db: Session, version_id: str) -> dict:
    """Shape, labels, and quality checks for one dataset version.

    Uses the same segment summary as the dataset page, so counts agree with the
    table the user sees; falls back to the manifest when no segment table exists.
    """
    item = get_version(db, version_id)
    try:
        page = segment_page(
            db,
            version_id,
            classes=[],
            groups=[],
            split=None,
            search=None,
            metadata_filter=None,
            limit=1,
            offset=0,
        )
        summary = {**page["summary"], "total": page["total"]}
    except DomainError:
        summary = None
    return {"dataset_version_id": item.id, **dataset_card(item.manifest, summary=summary)}


def capabilities_for(db: Session, version_id: str) -> dict:
    """Every choice this dataset supports, with availability and defaults."""
    item = get_version(db, version_id)
    try:
        spec = dataset_spec_from_manifest(item.manifest)
    except DatasetSpecError as exc:
        raise DomainError(422, f"数据集元数据不完整：{exc}", code="DATASET_SPEC_INCOMPLETE") from exc
    return {"dataset_version_id": item.id, **capabilities.build(spec, item.manifest)}


def owned(db: Session, version_id: str, user: User) -> DatasetVersion:
    item = db.get(DatasetVersion, version_id)
    if not item or (item.owner_id != user.id and user.role != "admin"):
        raise DomainError(404, "数据集版本不存在", code="DATASET_NOT_FOUND")
    return item


def rename(db: Session, version_id: str, name: str, user: User) -> dict:
    item = owned(db, version_id, user)
    name = name.strip()
    if not name:
        raise DomainError(422, "名称不能为空", code="NAME_REQUIRED", field="name")
    item.name = name
    item.manifest = {**(item.manifest or {}), "name": name}
    db.commit()
    db.refresh(item)
    return view(item)


def delete(db: Session, version_id: str, user: User) -> dict:
    item = owned(db, version_id, user)
    active_jobs = db.scalars(select(Job).where(Job.status.in_(("queued", "running")))).all()
    if any((job.config or {}).get("dataset_version_id") == version_id for job in active_jobs):
        raise DomainError(409, "数据集正在用于运行中的训练任务，暂时无法删除", code="DATASET_IN_USE")
    upload_directory = upload_directory_of(item)
    db.delete(item)
    db.commit()
    if upload_directory and upload_directory.exists():
        shutil.rmtree(upload_directory)
    return {"id": version_id, "status": "deleted"}


def upload_directory_of(item: DatasetVersion) -> Path | None:
    """Upload directory a browser-uploaded version owns, if it still has one."""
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


def source_file_list(db: Session, version_id: str, file_name: str | None, offset: int, limit: int) -> dict:
    item = get_version(db, version_id)
    root = path_from_uri(item.source_uri).resolve()
    if not root.exists():
        raise DomainError(404, "数据集源文件不存在", code="SOURCE_MISSING")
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
            raise DomainError(404, "数据文件不存在", code="SOURCE_FILE_MISSING") from exc
    if not candidate.is_file() or candidate.suffix.lower() not in supported:
        raise DomainError(404, "数据文件不存在", code="SOURCE_FILE_MISSING")
    try:
        preview = inspect_source_file(candidate, offset, limit)
    except (OSError, ValueError, ImportError) as exc:
        raise DomainError(422, f"无法读取所选数据文件：{exc}", code="SOURCE_FILE_UNREADABLE") from exc
    return {"files": files, "file": file_name if root.is_dir() else candidate.name, **preview}


def signal_preview(
    db: Session,
    version_id: str,
    *,
    channel: int,
    limit: int,
    file_name: str | None,
    start: int | None,
    length: int | None,
) -> dict:
    """One window of one channel: waveform, spectrum, histogram, and summaries."""
    item = get_version(db, version_id)
    root = path_from_uri(item.source_uri)
    segments = root / "segments.csv"
    if not segments.exists():
        raise DomainError(404, "该数据集没有可预览的 segments.csv", code="SEGMENTS_MISSING")
    with segments.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if file_name:
        row = next((candidate for candidate in rows if candidate.get("file") == file_name), None)
        if row is None:
            raise DomainError(404, "找不到所选信号文件", code="SIGNAL_FILE_MISSING")
    else:
        row = rows[0] if rows else None
    if not row:
        raise DomainError(404, "数据集为空", code="DATASET_EMPTY")
    filename = row.get("file", "")
    signal_path = root / "signals" / (filename if filename.endswith(".npy") else f"{filename}.npy")
    if not signal_path.exists():
        signal_path = root / (filename if filename.endswith(".npy") else f"{filename}.npy")
    if not signal_path.exists():
        raise DomainError(404, "找不到对应信号文件", code="SIGNAL_FILE_MISSING")
    signal = np.load(signal_path, mmap_mode="r")
    if signal.ndim != 2 or signal.shape[1] <= channel:
        raise DomainError(400, "信号通道格式不正确", code="SIGNAL_CHANNEL_INVALID")
    window_start = int(start if start is not None else row.get("start") or 0)
    window_length = int(length if length is not None else row.get("length") or min(signal.shape[0], 2048))
    window_start = min(window_start, max(signal.shape[0] - 1, 0))
    window = np.asarray(signal[window_start:window_start + window_length, channel], dtype=float)
    finite_mask = np.isfinite(window)
    valid = window[finite_mask]
    overview = item.manifest.get("overview", {})
    sample_rate = float(row.get("sample_rate_hz") or overview.get("sample_rate_hz") or overview.get("sampling_rate") or 0)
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


def _indexed_row(row: DatasetSegment) -> dict:
    return {
        "file": row.file,
        "cls": row.cls,
        "cls_cn": row.cls_cn,
        "labels": row.labels,
        "start": str(row.start),
        "length": str(row.length),
        "group_id": row.group_id,
        "sample_rate_hz": str(row.sample_rate_hz),
        "split": row.split,
        **{f"meta_{key}": str(value) for key, value in (row.meta_json or {}).items()},
    }


def _segment_page_indexed(db: Session, version_id: str, limit: int, offset: int) -> dict:
    base = select(DatasetSegment).where(DatasetSegment.version_id == version_id)
    total = db.scalar(select(func.count()).select_from(DatasetSegment).where(DatasetSegment.version_id == version_id)) or 0
    rows = db.scalars(base.order_by(DatasetSegment.file, DatasetSegment.start).offset(offset).limit(limit)).all()
    class_rows = db.execute(
        select(DatasetSegment.cls, DatasetSegment.cls_cn, DatasetSegment.split, func.count())
        .where(DatasetSegment.version_id == version_id)
        .group_by(DatasetSegment.cls, DatasetSegment.cls_cn, DatasetSegment.split)
    ).all()
    classes: dict[str, dict] = {}
    split_summary = {name: 0 for name in ("train", "gap", "validation", "test")}
    for cls, cls_cn, split, count in class_rows:
        entry = classes.setdefault(str(cls), {"id": str(cls), "name": cls_cn or str(cls), "segments": 0, "train": 0, "gap": 0, "validation": 0, "test": 0})
        entry["segments"] += int(count)
        if split in entry:
            entry[split] += int(count)
            split_summary[split] += int(count)
    facets_classes = sorted({str(value) for value in db.scalars(select(DatasetSegment.cls).where(DatasetSegment.version_id == version_id).distinct())})
    facets_groups = sorted({str(value) for value in db.scalars(select(DatasetSegment.group_id).where(DatasetSegment.version_id == version_id).distinct())})
    metadata_facets: dict[str, list[str]] = {}
    for meta in db.scalars(select(DatasetSegment.meta_json).where(DatasetSegment.version_id == version_id)):
        for key, value in (meta or {}).items():
            if value not in (None, ""):
                metadata_facets.setdefault(str(key), []).append(str(value))
    metadata_facets = {key: sorted(set(values)) for key, values in metadata_facets.items()}
    file_rows = db.execute(
        select(DatasetSegment.file, DatasetSegment.cls, func.count())
        .where(DatasetSegment.version_id == version_id)
        .group_by(DatasetSegment.file, DatasetSegment.cls)
    ).all()
    files: dict[str, dict] = {}
    for filename, cls, count in file_rows:
        entry = files.setdefault(str(filename), {"file": str(filename), "segments": 0, "classes": []})
        entry["segments"] += int(count)
        if str(cls) not in entry["classes"]:
            entry["classes"].append(str(cls))
    return {
        "rows": [
            {
                "id": f"{row.file}:{row.start}",
                "file": row.file,
                "class": row.cls,
                "label": row.cls_cn,
                "group": row.group_id,
                "split": row.split,
                "start": row.start,
                "length": row.length,
                "sample_rate_hz": row.sample_rate_hz,
                "metadata": {key: value for key, value in (row.meta_json or {}).items()},
            }
            for row in rows
        ],
        "total": total,
        "columns": ["file", "class", "label", "group", "split", "start", "length", "sample_rate_hz"],
        "facets": {"classes": facets_classes, "groups": facets_groups, "splits": ["train", "gap", "validation", "test"]},
        "metadata_facets": metadata_facets,
        "summary": {"classes": list(classes.values()), "splits": [{"name": name, "count": count} for name, count in split_summary.items()]},
        "files": list(files.values()),
    }


def segment_page(
    db: Session,
    version_id: str,
    *,
    classes: list[str],
    groups: list[str],
    split: str | None,
    search: str | None,
    metadata_filter: str | None,
    limit: int,
    offset: int,
) -> dict:
    """Inspectable, filterable view of the normalized segment table."""
    item = get_version(db, version_id)
    root = path_from_uri(item.source_uri)
    segments = root / "segments.csv"
    if not segments.exists():
        raise DomainError(404, "该数据集没有可查看的 segments.csv", code="SEGMENTS_MISSING")
    indexed_count = db.scalar(select(func.count()).select_from(DatasetSegment).where(DatasetSegment.version_id == version_id)) or 0
    if indexed_count and not classes and not groups and split is None and not search and not metadata_filter:
        return _segment_page_indexed(db, version_id, int(limit), int(offset))
    indexed = db.scalars(select(DatasetSegment).where(DatasetSegment.version_id == version_id)).all() if indexed_count else []
    if indexed:
        raw_rows = [
            {
                "file": row.file,
                "cls": row.cls,
                "cls_cn": row.cls_cn,
                "labels": row.labels,
                "start": str(row.start),
                "length": str(row.length),
                "group_id": row.group_id,
                "sample_rate_hz": str(row.sample_rate_hz),
                "split": row.split,
                **{f"meta_{key}": str(value) for key, value in (row.meta_json or {}).items()},
            }
            for row in indexed
        ]
        split_rows_data = raw_rows
    else:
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
        raise DomainError(422, "meta 必须是 JSON 对象", code="METADATA_FILTER_INVALID") from exc
    if not isinstance(metadata_filters, dict) or len(metadata_filters) > 20:
        raise DomainError(422, "meta 必须是最多包含 20 项的 JSON 对象", code="METADATA_FILTER_INVALID")
    metadata_filters = {str(key): str(value) for key, value in metadata_filters.items() if value}
    overview = item.manifest.get("overview", item.manifest)
    default_sample_rate = float(overview.get("sample_rate_hz") or overview.get("sampling_rate") or 0)

    def normalize(raw: dict[str, str]) -> dict[str, object]:
        core_fields = {
            "file", "cls", "cls_cn", "labels", "start", "length", "sample_rate_hz",
            "group_id", "split", "cv_fold", "subset", "cond",
        }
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
    splits = ["train", "gap", "validation", "test"]
    filtered = [row for row in normalized if (
        (not classes or str(row["class"]) in classes)
        and (not groups or str(row["group"]) in groups)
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


def seed_legacy(db: Session, owner_id: str) -> None:
    """Register the bundled A6 datasets once, on an empty database."""
    if db.scalar(select(DatasetVersion)):
        return
    for dataset_id in ("d1", "d2", "d3", "d4"):
        try:
            definition, rows = legacy_dataset(dataset_id)
        except (OSError, ValueError):
            continue
        prepared = split_rows(rows)
        source = dataset_root().resolve()
        data = manifest(source, dataset_id, "legacy", definition["name"], default_sample_rate_hz=A6_SAMPLE_RATE_HZ)
        data.update({
            "format": "a6_dataset_clean",
            "segment_count": len(rows),
            "window": int(rows[0]["length"]),
            "classes": [
                {"id": cls, "name": CLASS_CN[definition["subset"]].get(cls, cls), "segments": sum(r["cls"] == cls for r in rows)}
                for cls in sorted({r["cls"] for r in rows})
            ],
            "split": {
                "train": sum(r["split"] == "train" for r in prepared),
                "gap": sum(r["split"] == "gap" for r in prepared),
                "test": sum(r["split"] == "test" for r in prepared),
            },
            "validation": {"status": "validated", "errors": []},
        })
        item = DatasetVersion(id=uuid.uuid4().hex, dataset_id=dataset_id, version="legacy", name=definition["name"], source_uri=source.as_uri(), source_type="legacy_local", manifest=data, status="validated", owner_id=owner_id)
        db.add(item)
        db.commit()
        db.refresh(item)
        persist_segments(db, item)


def normalize_legacy(db: Session) -> None:
    """Refresh manifests of seeded legacy versions after a schema change."""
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
        except (OSError, ValueError):
            continue
    if changed:
        db.commit()