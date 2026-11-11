from __future__ import annotations
import csv
import hashlib, mimetypes
from pathlib import Path
import numpy as np
from app.config import settings
from app.errors import DomainError
from app.ml.dataset_spec import A6_CHANNELS

SUPPORTED = {".csv", ".npy", ".npz", ".json", ".txt", ".parquet"}

def resolve_import_path(raw: str) -> Path:
    candidate = Path(raw).expanduser().resolve()
    for root in settings.allowed_import_roots:
        try: candidate.relative_to(root); return candidate
        except ValueError: pass
    raise DomainError(403, "路径不在允许的导入目录内", code="IMPORT_PATH_FORBIDDEN", field="path")

def checksum(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024): digest.update(chunk)
    return digest.hexdigest()

def scan(path: Path, include_checksum: bool = False, default_sample_rate_hz: float | None = None) -> dict:
    if not path.is_dir(): raise DomainError(400, "数据集目录不存在", code="IMPORT_PATH_MISSING", field="path")
    files = []
    for item in sorted(p for p in path.rglob("*") if p.is_file() and p.name != "session.json" and p.suffix.lower() in SUPPORTED):
        try:
            size = item.stat().st_size
            content_type = mimetypes.guess_type(item.name)[0] or "application/octet-stream"
        except FileNotFoundError:
            # A manifest scan must not fail because a transient file vanished
            # while it was being walked.
            continue
        data = {"relative_path": str(item.relative_to(path)), "size_bytes": size, "content_type": content_type}
        if include_checksum:
            try:
                data["sha256"] = checksum(item)
            except FileNotFoundError:
                continue
        files.append(data)
    errors = [] if files else ["没有找到受支持的数据文件"]
    result = {"root": str(path), "file_count": len(files), "size_bytes": sum(x["size_bytes"] for x in files), "files": files, "validation": {"status": "scanned" if not errors else "invalid", "errors": errors}}
    segments = path / "segments.csv"
    if segments.exists():
        result["overview"] = _segment_overview(path, segments, default_sample_rate_hz)
    return result


def _signal_width(path: Path, filename: str) -> int:
    """Channel count of a normalized signal file, read from the .npy header."""
    if not filename:
        return 0
    name = filename if str(filename).endswith(".npy") else f"{filename}.npy"
    for candidate in (path / "signals" / name, path / name):
        if candidate.is_file():
            try:
                shape = np.load(candidate, mmap_mode="r").shape
            except (OSError, ValueError):
                return 0
            return int(shape[1]) if len(shape) > 1 else 1
    return 0


def _has_a6_metadata(path: Path) -> bool:
    metadata = path / "metadata.csv"
    if not metadata.is_file():
        return False
    with metadata.open(encoding="utf-8", newline="") as handle:
        header = next(csv.reader(handle), [])
    return any(name.startswith("raw_mean_Ch") for name in header)


def _row_sample_rate(rows: list[dict], default: float | None) -> float | None:
    """Prefer the rate recorded per window; fall back to the caller's default."""
    for row in rows:
        try:
            value = float(row.get("sample_rate_hz") or 0)
        except (TypeError, ValueError):
            continue
        if value > 0:
            return value
    return default


def _segment_overview(path: Path, segments: Path, default_sample_rate_hz: float | None = None) -> dict:
    with segments.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        return {"segment_count": 0, "classes": [], "files": [], "sampling_rate": default_sample_rate_hz, "channels": [], "channel_count": 0}
    labels: dict[str, dict] = {}
    for row in rows:
        key = row.get("cls", "unknown")
        item = labels.setdefault(key, {"id": key, "name": row.get("cls_cn") or key, "segments": 0, "train": 0, "gap": 0, "test": 0})
        item["segments"] += 1
    files = sorted({row.get("file", "") for row in rows if row.get("file")})
    window = int(rows[0].get("length") or 0)
    by_file: dict[str, list[dict]] = {}
    for row in rows: by_file.setdefault(row.get("file", ""), []).append(row)
    split = {"train": 0, "gap": 0, "test": 0}
    for values in by_file.values():
        ordered = sorted(values, key=lambda row: int(row.get("start") or 0))
        train = int(len(ordered) * 0.6); gap = min(max(int(len(ordered) * 0.1), 2), max(len(ordered) - train - 1, 1))
        for index, row in enumerate(ordered):
            key = row.get("cls", "unknown")
            split_name = "train" if index < train else "gap" if index < train + gap else "test"
            split[split_name] += 1
            labels[key][split_name] += 1
    sample_rate = _row_sample_rate(rows, default_sample_rate_hz)
    a6_metadata = _has_a6_metadata(path)
    if a6_metadata:
        channel_details = [channel.to_metadata() for channel in A6_CHANNELS]
    else:
        width = _signal_width(path, files[0]) if files else 0
        channel_details = [
            {"index": index, "name": f"通道 {index + 1}", "role": "signal", "unit": "", "source_column": "", "label": ""}
            for index in range(width)
        ]
    channel_stats = []
    metadata = path / "metadata.csv"
    if a6_metadata:
        with metadata.open(encoding="utf-8", newline="") as handle: metadata_rows = list(csv.DictReader(handle))
        for index, channel in enumerate(A6_CHANNELS):
            key = f"raw_mean_Ch{index + 1}"
            std_key = f"raw_std_Ch{index + 1}"
            means = [float(row[key]) for row in metadata_rows if row.get(key)]
            stds = [float(row[std_key]) for row in metadata_rows if row.get(std_key)]
            channel_stats.append({"channel": channel.name, "mean": sum(means) / len(means) if means else 0.0, "std": sum(stds) / len(stds) if stds else 0.0})
    return {"segment_count": len(rows), "file_count": len(files), "files": files, "window": window, "duration_s": round(len(rows) * window / sample_rate, 1) if window and sample_rate else 0, "sampling_rate": sample_rate, "channels": [channel["name"] for channel in channel_details], "channel_details": channel_details, "channel_count": len(channel_details), "channel_stats": channel_stats, "classes": list(labels.values()), "split": split}

def manifest(path: Path, dataset_id: str, version: str, name: str, include_checksum: bool = False, default_sample_rate_hz: float | None = None) -> dict:
    return {"dataset_id": dataset_id, "version": version, "name": name, "format": "directory", "source_uri": path.as_uri(), **scan(path, include_checksum, default_sample_rate_hz)}
