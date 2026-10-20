from __future__ import annotations

import csv
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np


TEXT_SUFFIXES = {".csv", ".txt"}
MATLAB_SUFFIXES = {".m"}
ARRAY_SUFFIXES = {".npy", ".npz", ".mat"}
SUPPORTED_SUFFIXES = TEXT_SUFFIXES | MATLAB_SUFFIXES | ARRAY_SUFFIXES
NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"


def _as_float(value: str) -> float | None:
    try:
        return float(value.strip())
    except (TypeError, ValueError):
        return None


def _delimiter(text: str, suffix: str, override: str | None = None) -> str | None:
    if override == "whitespace":
        return None
    if override:
        return override
    if suffix == ".txt":
        return None
    try:
        return csv.Sniffer().sniff(text[:8192], delimiters=",;\t|").delimiter
    except csv.Error:
        return "," if "," in text[:8192] else None


def _read_table(path: Path, max_rows: int = 5000, mapping: dict[str, Any] | None = None) -> tuple[list[str], list[list[str]]]:
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    lines = [line for line in text.splitlines() if line.strip() and not line.lstrip().startswith("#")]
    if not lines:
        return [], []
    mapping = mapping or {}
    delimiter = _delimiter(text, path.suffix.lower(), mapping.get("delimiter"))
    if delimiter is None:
        rows = [re.split(r"\s+", line.strip()) for line in lines[:max_rows]]
    else:
        rows = list(csv.reader(lines[:max_rows], delimiter=delimiter))
    rows = [[cell.strip() for cell in row] for row in rows if row]
    if not rows:
        return [], []
    numeric_first = sum(_as_float(cell) is not None for cell in rows[0])
    has_header = bool(mapping.get("has_header", numeric_first < max(1, len(rows[0]) // 2)))
    if has_header:
        headers = [cell or f"column_{index}" for index, cell in enumerate(rows[0])]
        return headers, rows[1:]
    return [f"column_{index}" for index in range(len(rows[0]))], rows


def _matlab_matrix(path: Path) -> np.ndarray:
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    candidates = re.findall(r"\[([\s\S]*?)\]", text)
    best: list[list[float]] = []
    for block in candidates:
        rows: list[list[float]] = []
        for line in re.split(r"[;\n]+", block):
            values = [float(value) for value in re.findall(NUMBER, line)]
            if values:
                rows.append(values)
        if rows and sum(map(len, rows)) > sum(map(len, best)):
            best = rows
    if not best:
        values = [float(value) for value in re.findall(NUMBER, text)]
        if values:
            best = [values]
    if not best:
        raise ValueError(f"MATLAB 文件中没有找到数值矩阵: {path.name}")
    width = max(len(row) for row in best)
    if any(len(row) != width for row in best):
        raise ValueError(f"MATLAB 矩阵行长度不一致: {path.name}")
    return np.asarray(best, dtype=np.float32)


def _array(path: Path) -> np.ndarray:
    suffix = path.suffix.lower()
    if suffix == ".m":
        return _matlab_matrix(path)
    if suffix == ".mat":
        try:
            from scipy.io import loadmat
        except ImportError as exc:
            raise ValueError("读取 .mat 需要安装 scipy") from exc
        values = [value for key, value in loadmat(path).items() if not key.startswith("__") and isinstance(value, np.ndarray) and value.ndim >= 1]
        if not values:
            raise ValueError(f"MAT 文件中没有找到数组: {path.name}")
        array = max(values, key=lambda value: value.size)
        return np.asarray(array, dtype=np.float32)
    if suffix == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            if not archive.files:
                raise ValueError(f"NPZ 文件为空: {path.name}")
            return np.asarray(archive[archive.files[0]], dtype=np.float32)
    return np.asarray(np.load(path, mmap_mode="r"), dtype=np.float32)


def _numeric_columns(headers: list[str], rows: list[list[str]]) -> list[str]:
    columns: list[str] = []
    for index, header in enumerate(headers):
        values = [row[index] for row in rows[:100] if index < len(row) and row[index] != ""]
        if values and sum(_as_float(value) is not None for value in values) >= max(1, int(len(values) * 0.8)):
            columns.append(header)
    return columns


def probe_path(path: Path) -> dict[str, Any]:
    files = [path] if path.is_file() else sorted(item for item in path.rglob("*") if item.is_file() and item.suffix.lower() in SUPPORTED_SUFFIXES)
    result: list[dict[str, Any]] = []
    for item in files:
        relative = item.name if path.is_file() else str(item.relative_to(path))
        suffix = item.suffix.lower()
        entry: dict[str, Any] = {"file": relative, "kind": suffix.lstrip("."), "size_bytes": item.stat().st_size}
        try:
            if suffix in TEXT_SUFFIXES:
                headers, rows = _read_table(item)
                entry.update({"rows": len(rows), "columns": headers, "numeric_columns": _numeric_columns(headers, rows), "preview": rows[:5]})
            else:
                array = _array(item)
                entry.update({"shape": list(array.shape), "dtype": str(array.dtype), "numeric_columns": [f"column_{i}" for i in range(array.shape[-1] if array.ndim > 1 else 1)]})
        except Exception as exc:
            entry["error"] = str(exc)
        result.append(entry)
    return {"files": result, "supported_suffixes": sorted(SUPPORTED_SUFFIXES), "file_count": len(result)}


def _resolve_columns(headers: list[str], configured: list[Any] | None) -> list[int]:
    if configured:
        result = []
        for value in configured:
            if isinstance(value, int) or str(value).isdigit():
                result.append(int(value))
            elif value in headers:
                result.append(headers.index(value))
        return result
    return [index for index, header in enumerate(headers) if header.startswith("column_")]


def _load_source(path: Path, mapping: dict[str, Any]) -> tuple[np.ndarray, list[str] | None, list[str]]:
    suffix = path.suffix.lower()
    if suffix in TEXT_SUFFIXES:
        headers, rows = _read_table(path, max_rows=10_000_000, mapping=mapping)
        channel_indices = _resolve_columns(headers, mapping.get("channel_columns"))
        if not channel_indices:
            channel_indices = [index for index in range(len(headers)) if headers[index] not in {mapping.get("label_column"), mapping.get("time_column")}]
        matrix = np.asarray([[float(row[index]) for index in channel_indices] for row in rows if all(index < len(row) and _as_float(row[index]) is not None for index in channel_indices)], dtype=np.float32)
        label_index = headers.index(mapping["label_column"]) if mapping.get("label_column") in headers else None
        labels = [rows[index][label_index] for index in range(len(rows)) if label_index is not None and label_index < len(rows[index]) and all(_as_float(rows[index][column]) is not None for column in channel_indices)] if label_index is not None else None
        return matrix, labels, [headers[index] for index in channel_indices]
    array = _array(path)
    if array.ndim == 1:
        array = array[:, None]
    if array.ndim > 2:
        array = array.reshape(array.shape[0], -1)
    if mapping.get("orientation") == "channels_by_samples":
        array = array.T
    return np.asarray(array, dtype=np.float32), None, [f"channel_{index}" for index in range(array.shape[1])]


def build_normalized_dataset(source: Path, output: Path, mapping: dict[str, Any]) -> dict[str, Any]:
    output.mkdir(parents=True, exist_ok=True)
    signals = output / "signals"
    signals.mkdir(exist_ok=True)
    candidates = [source] if source.is_file() else sorted(item for item in source.rglob("*") if item.is_file() and item.suffix.lower() in SUPPORTED_SUFFIXES)
    selected = set(mapping.get("files") or [item.name if source.is_file() else str(item.relative_to(source)) for item in candidates])
    window = max(1, int(mapping.get("window_length", 2048)))
    hop = max(1, int(mapping.get("hop_length", window)))
    sample_rate = float(mapping.get("sample_rate_hz") or 1)
    file_labels = mapping.get("file_labels") or {}
    records: list[dict[str, Any]] = []
    channel_names: list[str] = []
    for item in candidates:
        relative = item.name if source.is_file() else str(item.relative_to(source))
        if relative not in selected:
            continue
        matrix, labels, names = _load_source(item, mapping)
        if matrix.ndim != 2 or matrix.shape[1] == 0 or matrix.shape[0] < window:
            continue
        channel_names = channel_names or names
        output_name = f"{len(records):05d}_{item.stem}.npy"
        np.save(signals / output_name, matrix.astype(np.float32, copy=False))
        default_label = str(file_labels.get(relative) or mapping.get("default_label") or item.stem)
        for start in range(0, matrix.shape[0] - window + 1, hop):
            label = default_label
            if labels:
                values = labels[start:start + window]
                label = Counter(values).most_common(1)[0][0] if values else default_label
            records.append({"file": output_name, "cls": str(label), "cls_cn": str(label), "start": start, "length": window, "group_id": str(mapping.get("group_id") or item.stem), "sample_rate_hz": sample_rate})
    if not records:
        raise ValueError("没有生成有效窗口，请检查通道映射、窗口长度和文件内容")
    with (output / "segments.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    return {"format": "gearsense_normalized_v2", "sample_rate_hz": sample_rate, "window": window, "hop_length": hop, "channels": [{"id": f"ch_{i}", "name": name, "role": "signal"} for i, name in enumerate(channel_names)], "segment_count": len(records), "file_count": len({record["file"] for record in records}), "classes": [{"id": label, "name": label, "segments": sum(record["cls"] == label for record in records)} for label in sorted({record["cls"] for record in records})], "validation": {"status": "validated", "errors": []}}
