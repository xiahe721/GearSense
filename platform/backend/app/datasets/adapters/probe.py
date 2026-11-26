"""Inspect a source tree or archive before normalizing it.

Probe output is what the import wizard and the assistant see first: file tree,
per-file shape, numeric columns, and layout hints. It must stay bounded.
"""

from __future__ import annotations

import zipfile
from pathlib import Path
from typing import Any

from app.datasets.adapters.arrays import load_array
from app.datasets.adapters.base import SUPPORTED_SUFFIXES, TABLE_SUFFIXES, TEXT_SUFFIXES
from app.datasets.adapters.labels import suggest_label, suggest_labels, suggest_metadata
from app.datasets.adapters.text import (
    archive_layout,
    numeric_columns,
    probe_text,
    read_table,
)


def probe_path(path: Path, dataset_name: str = "") -> dict[str, Any]:
    if path.is_file() and path.suffix.lower() == ".zip":
        return probe_zip(path)
    files = [path] if path.is_file() else sorted(item for item in path.rglob("*") if item.is_file() and item.suffix.lower() in SUPPORTED_SUFFIXES and not item.relative_to(path).as_posix().startswith("__MACOSX/") and not item.name.startswith("._"))
    result: list[dict[str, Any]] = []
    for item in files:
        relative = item.name if path.is_file() else str(item.relative_to(path))
        suffix = item.suffix.lower()
        entry: dict[str, Any] = {"file": relative, "kind": suffix.lstrip("."), "size_bytes": item.stat().st_size}
        try:
            if suffix in TABLE_SUFFIXES:
                layout = archive_layout(item)
                headers, rows = read_table(item, max_rows=5)
                metadata = layout["metadata"] if layout else {}
                row_count = int(metadata.get("total_data_rows", 0) or 0) or None
                entry.update({"rows": row_count, "columns": headers, "numeric_columns": numeric_columns(headers, rows), "preview": rows[:5], "metadata": metadata, "format": metadata.get("format", "table")})
            else:
                array = load_array(item)
                entry.update({"shape": list(array.shape), "dtype": str(array.dtype), "numeric_columns": [f"column_{i}" for i in range(array.shape[-1] if array.ndim > 1 else 1)]})
        except Exception as exc:
            entry["error"] = str(exc)
        entry["suggested_label"] = suggest_label(relative)
        entry["suggested_labels"] = suggest_labels(relative)
        entry["suggested_metadata"] = suggest_metadata(relative)
        result.append(entry)
    tree = []
    if path.is_dir():
        for item in sorted(path.rglob("*")):
            rel = str(item.relative_to(path))
            tree.append({"path": rel, "type": "directory" if item.is_dir() else "file", "size_bytes": item.stat().st_size if item.is_file() else 0, "supported": item.suffix.lower() in SUPPORTED_SUFFIXES if item.is_file() else None})
    else:
        tree.append({"path": path.name, "type": "file", "size_bytes": path.stat().st_size, "supported": path.suffix.lower() in SUPPORTED_SUFFIXES})
    hints = []
    haystack = " ".join([dataset_name, str(path), *(entry["file"] for entry in result)]).lower()
    if any(entry.get("format") == "daq_export" for entry in result):
        hints.append({"id": "a6_daq_archive", "name": "A6 DAQ 多通道采集导出", "confidence": 0.99, "sample_rate_hz": 5120, "channels": ["Channel1", "Channel2", "Channel3", "Channel4", "Channel5", "Channel6", "Channel7", "Channel8"], "fault_tokens": ["health", "chipped", "surface", "miss", "root"]})
    if "mcc5" in haystack or "mcc-thu" in haystack:
        hints = [{"id": "mcc5_thu_gearbox", "name": "MCC5-THU Gearbox Benchmark", "confidence": 0.9, "sample_rate_hz": 12800, "channels": ["speed", "torque", "motor_x", "motor_y", "motor_z", "gearbox_x", "gearbox_y", "gearbox_z"], "fault_tokens": ["gear_pitting", "gear_wear", "teeth_break", "teeth_crack", "inner_race", "outer_race"]}]
    return {"files": result, "tree": tree, "supported_suffixes": sorted(SUPPORTED_SUFFIXES), "file_count": len(result), "tree_file_count": sum(entry["type"] == "file" for entry in tree), "hints": hints}

#: A compressed member is never read whole beyond this size during probing.
#: A6 DAQ exports are ~80 MB each; the probe still reads only a 256 KB prefix.
MAX_PROBE_MEMBER_BYTES = 256 * 1024 * 1024


def probe_zip(path: Path, dataset_name: str = "") -> dict[str, Any]:
    result: list[dict[str, Any]] = []
    tree: list[dict[str, Any]] = []
    with zipfile.ZipFile(path) as archive:
        infos = archive.infolist()
        for info in infos:
            name = info.filename.rstrip("/")
            if not name:
                continue
            is_dir = info.is_dir()
            suffix = Path(name).suffix.lower()
            tree.append({"path": info.filename, "type": "directory" if is_dir else "file", "size_bytes": info.file_size, "supported": suffix in SUPPORTED_SUFFIXES if not is_dir else None})
            if is_dir or suffix not in SUPPORTED_SUFFIXES or name.startswith("__MACOSX/") or Path(name).name.startswith("._"):
                continue
            entry: dict[str, Any] = {"file": name, "kind": suffix.lstrip("."), "size_bytes": info.file_size}
            if info.file_size > MAX_PROBE_MEMBER_BYTES:
                entry["error"] = f"文件超过探测上限 {MAX_PROBE_MEMBER_BYTES // (1024 * 1024)} MB，已跳过"
                result.append(entry)
                continue
            try:
                if suffix in TEXT_SUFFIXES:
                    with archive.open(info) as stream:
                        text = stream.read(256 * 1024).decode("utf-8-sig", errors="replace")
                    entry.update(probe_text(text, suffix))
                elif suffix == ".parquet":
                    import pyarrow as arrow
                    import pyarrow.parquet as parquet

                    table = parquet.read_table(arrow.BufferReader(archive.read(info)))
                    headers = list(table.column_names)
                    preview_rows = [["" if value is None else str(value) for value in row.values()] for row in table.slice(0, 5).to_pylist()]
                    numeric = [field.name for field in table.schema if arrow.types.is_integer(field.type) or arrow.types.is_floating(field.type)]
                    entry.update({"rows": table.num_rows, "columns": headers, "numeric_columns": numeric, "preview": preview_rows, "format": "parquet"})
                else:
                    entry.update({"shape": None, "dtype": "deferred", "numeric_columns": []})
            except Exception as exc:
                entry["error"] = str(exc)
            entry["suggested_label"] = suggest_label(name)
            entry["suggested_labels"] = suggest_labels(name)
            entry["suggested_metadata"] = suggest_metadata(name)
            result.append(entry)
    haystack = (dataset_name + " " + path.name + " " + " ".join(item["file"] for item in result)).lower()
    hints = []
    if any(item.get("format") == "daq_export" for item in result):
        hints.append({"id": "a6_daq_archive", "name": "A6 DAQ 多通道采集导出", "confidence": 0.99, "sample_rate_hz": 5120, "channels": ["Channel1", "Channel2", "Channel3", "Channel4", "Channel5", "Channel6", "Channel7", "Channel8"], "fault_tokens": ["health", "chipped", "surface", "miss", "root"]})
    if "mcc5" in haystack or "mcc-thu" in haystack or any("circulation" in item["file"].lower() for item in result):
        hints.append({"id": "mcc5_thu_gearbox", "name": "MCC5-THU Gearbox Benchmark", "confidence": 0.98, "sample_rate_hz": 12800, "channels": ["speed", "torque", "motor_x", "motor_y", "motor_z", "gearbox_x", "gearbox_y", "gearbox_z"], "fault_tokens": ["health", "gear_pitting", "gear_wear", "miss_teeth", "teeth_break", "teeth_crack", "teeth_break_and_bearing_inner", "teeth_break_and_bearing_outer"]})
    return {"files": result, "tree": tree, "supported_suffixes": sorted(SUPPORTED_SUFFIXES), "file_count": len(result), "tree_file_count": sum(item["type"] == "file" for item in tree), "hints": hints}
