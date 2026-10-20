from __future__ import annotations
import csv
import hashlib, json, mimetypes
from pathlib import Path
from fastapi import HTTPException
from app.config import settings

SUPPORTED = {".csv", ".npy", ".npz", ".json", ".txt", ".parquet"}
CHANNELS = ["Ch1 电机振动", "Ch2 行星齿轮箱 x", "Ch3 行星齿轮箱 y", "Ch4 行星齿轮箱 z", "Ch5 电机扭矩", "Ch6 减速器 x", "Ch7 减速器 y", "Ch8 减速器 z"]

def resolve_import_path(raw: str) -> Path:
    candidate = Path(raw).expanduser().resolve()
    for root in settings.allowed_import_roots:
        try: candidate.relative_to(root); return candidate
        except ValueError: pass
    raise HTTPException(403, "路径不在允许的导入目录内")

def checksum(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024): digest.update(chunk)
    return digest.hexdigest()

def scan(path: Path, include_checksum: bool = False) -> dict:
    if not path.is_dir(): raise HTTPException(400, "数据集目录不存在")
    files = []
    for item in sorted(p for p in path.rglob("*") if p.is_file() and p.name != "session.json" and p.suffix.lower() in SUPPORTED):
        data = {"relative_path": str(item.relative_to(path)), "size_bytes": item.stat().st_size, "content_type": mimetypes.guess_type(item.name)[0] or "application/octet-stream"}
        if include_checksum: data["sha256"] = checksum(item)
        files.append(data)
    errors = [] if files else ["没有找到受支持的数据文件"]
    result = {"root": str(path), "file_count": len(files), "size_bytes": sum(x["size_bytes"] for x in files), "files": files, "validation": {"status": "scanned" if not errors else "invalid", "errors": errors}}
    segments = path / "segments.csv"
    if segments.exists():
        result["overview"] = _segment_overview(path, segments)
    return result

def _segment_overview(path: Path, segments: Path) -> dict:
    with segments.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        return {"segment_count": 0, "classes": [], "files": [], "sampling_rate": 5120, "channels": CHANNELS}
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
    channel_stats = []
    metadata = path / "metadata.csv"
    if metadata.exists():
        with metadata.open(encoding="utf-8", newline="") as handle: metadata_rows = list(csv.DictReader(handle))
        for index, channel in enumerate(CHANNELS):
            key = f"raw_mean_Ch{index + 1}"
            std_key = f"raw_std_Ch{index + 1}"
            means = [float(row[key]) for row in metadata_rows if row.get(key)]
            stds = [float(row[std_key]) for row in metadata_rows if row.get(std_key)]
            channel_stats.append({"channel": channel, "mean": sum(means) / len(means) if means else 0.0, "std": sum(stds) / len(stds) if stds else 0.0})
    return {"segment_count": len(rows), "file_count": len(files), "files": files, "window": window, "duration_s": round(len(rows) * window / 5120.0, 1) if window else 0, "sampling_rate": 5120, "channels": CHANNELS, "channel_stats": channel_stats, "classes": list(labels.values()), "split": split}

def manifest(path: Path, dataset_id: str, version: str, name: str, include_checksum: bool = False) -> dict:
    return {"dataset_id": dataset_id, "version": version, "name": name, "format": "directory", "source_uri": path.as_uri(), **scan(path, include_checksum)}
