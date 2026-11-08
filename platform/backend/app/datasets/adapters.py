from __future__ import annotations

import csv
import itertools
import math
import re
import tempfile
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from app.ml.multilabel import (
    LabelFormatError,
    combination_display,
    combination_text,
    encode_labels,
    parse_labels,
)


TEXT_SUFFIXES = {".csv", ".txt"}
TABLE_SUFFIXES = TEXT_SUFFIXES | {".parquet"}
MATLAB_SUFFIXES = {".m"}
ARRAY_SUFFIXES = {".npy", ".npz", ".mat"}
SUPPORTED_SUFFIXES = TABLE_SUFFIXES | MATLAB_SUFFIXES | ARRAY_SUFFIXES
NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"

#: columns every normalized ``segments.csv`` carries; ``meta_*`` columns follow
SEGMENT_FIELDS = ("file", "cls", "cls_cn", "start", "length", "group_id", "sample_rate_hz")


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


def _split_line(line: str, delimiter: str | None) -> list[str]:
    if delimiter is None:
        return [cell for cell in re.split(r"\s+", line.strip()) if cell]
    return [cell.strip() for cell in next(csv.reader([line], delimiter=delimiter))]


def _archive_layout(path: Path, mapping: dict[str, Any] | None = None) -> dict[str, Any] | None:
    """Detect the DAQ export used by Archive.zip.

    These files contain a metadata block followed by a line containing only
    ``Data`` and then tab separated numeric samples.  The regular CSV reader
    cannot infer the channel header from that layout.
    """
    mapping = mapping or {}
    with path.open("r", encoding="utf-8-sig", errors="replace") as handle:
        lines = [line.rstrip("\r\n") for line in itertools.islice(handle, 80)]
    data_index = next((i for i, line in enumerate(lines) if line.strip().lower() in {"data", "data:"}), None)
    if data_index is None:
        return None
    delimiter = mapping.get("delimiter")
    if delimiter in {None, "auto"}:
        delimiter = "\t" if any("\t" in line for line in lines[: data_index + 2]) else ","
    if delimiter == "whitespace":
        delimiter = None
    legend_index = next((i for i, line in enumerate(lines[:data_index]) if line.lower().startswith("legend")), None)
    if legend_index is not None:
        legend = _split_line(lines[legend_index], delimiter)
        headers = [cell or f"channel_{i}" for i, cell in enumerate(legend[1:])]
    else:
        first_data = next((_split_line(line, delimiter) for line in lines[data_index + 1 :] if line.strip()), [])
        headers = [f"channel_{i}" for i in range(len(first_data))]
    metadata: dict[str, Any] = {"format": "daq_export", "data_start_line": data_index + 1, "delimiter": delimiter}
    for line in lines[:data_index]:
        cells = _split_line(line, delimiter)
        if len(cells) < 2:
            continue
        key = cells[0].rstrip(":").strip().lower().replace(" ", "_")
        value = " ".join(cell for cell in cells[1:] if cell).strip()
        if value:
            metadata[key] = value
        if len(cells) >= 4 and [cell.lower() for cell in cells[:3]] == ["total", "data", "rows"]:
            metadata["total_data_rows"] = cells[3]
    return {"headers": headers, "metadata": metadata, "delimiter": delimiter, "data_start_line": data_index + 1}


def _probe_text(text: str, suffix: str) -> dict[str, Any]:
    lines = [line.rstrip("\r\n") for line in text.splitlines() if line.strip() and not line.lstrip().startswith("#")]
    if not lines:
        return {"columns": [], "numeric_columns": [], "preview": [], "rows": 0}
    data_index = next((i for i, line in enumerate(lines) if line.strip().lower() in {"data", "data:"}), None)
    if data_index is not None:
        delimiter = "\t" if any("\t" in line for line in lines[: data_index + 2]) else ","
        legend_index = next((i for i, line in enumerate(lines[:data_index]) if line.lower().startswith("legend")), None)
        if legend_index is not None:
            legend = _split_line(lines[legend_index], delimiter)
            headers = [cell or f"channel_{i}" for i, cell in enumerate(legend[1:])]
        else:
            first = _split_line(next((line for line in lines[data_index + 1 :] if line.strip()), ""), delimiter)
            headers = [f"channel_{i}" for i in range(len(first))]
        samples = [_split_line(line, delimiter) for line in lines[data_index + 1 : data_index + 6]]
        metadata: dict[str, Any] = {"format": "daq_export", "data_start_line": data_index + 1, "delimiter": delimiter}
        for line in lines[:data_index]:
            cells = _split_line(line, delimiter)
            if len(cells) >= 2:
                key = cells[0].rstrip(":").strip().lower().replace(" ", "_")
                value = " ".join(cell for cell in cells[1:] if cell).strip()
                if value:
                    metadata[key] = value
                if len(cells) >= 4 and [cell.lower() for cell in cells[:3]] == ["total", "data", "rows"]:
                    metadata["total_data_rows"] = cells[3]
        return {"rows": int(metadata.get("total_data_rows", 0) or 0) or None, "columns": headers, "numeric_columns": _numeric_columns(headers, samples), "preview": samples, "has_header": False, "metadata": metadata, "format": "daq_export"}
    delimiter = _delimiter(text, suffix)
    rows = [re.split(r"\s+", line.strip()) for line in lines[:6]] if delimiter is None else list(csv.reader(lines[:6], delimiter=delimiter))
    rows = [[cell.strip() for cell in row] for row in rows if row]
    numeric_first = sum(_as_float(cell) is not None for cell in rows[0]) if rows else 0
    has_header = numeric_first < max(1, len(rows[0]) // 2) if rows else False
    headers = [cell or f"column_{i}" for i, cell in enumerate(rows[0])] if has_header else [f"column_{i}" for i in range(len(rows[0]))]
    samples = rows[1:6] if has_header else rows[:5]
    return {"rows": None, "columns": headers, "numeric_columns": _numeric_columns(headers, samples), "preview": samples, "has_header": has_header, "metadata": {}, "format": "table"}


def _read_table(path: Path, max_rows: int = 5000, mapping: dict[str, Any] | None = None) -> tuple[list[str], list[list[str]]]:
    if path.suffix.lower() == ".parquet":
        import pyarrow.parquet as parquet

        reader = parquet.ParquetFile(path)
        headers = list(reader.schema.names)
        rows: list[list[str]] = []
        for batch in reader.iter_batches(batch_size=min(max_rows, 4096)):
            for row in batch.to_pylist():
                rows.append(["" if row.get(header) is None else str(row[header]) for header in headers])
                if len(rows) >= max_rows:
                    return headers, rows
        return headers, rows
    archive = _archive_layout(path, mapping)
    if archive:
        rows: list[list[str]] = []
        with path.open("r", encoding="utf-8-sig", errors="replace") as handle:
            for line in itertools.islice(handle, archive["data_start_line"], archive["data_start_line"] + max_rows):
                if line.strip():
                    rows.append(_split_line(line, archive["delimiter"]))
        return archive["headers"], rows
    with path.open("r", encoding="utf-8-sig", errors="replace") as handle:
        lines = [line for line in itertools.islice(handle, max_rows + 100) if line.strip() and not line.lstrip().startswith("#")]
    if not lines:
        return [], []
    text = "".join(lines)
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


def read_table_page(path: Path, offset: int = 0, limit: int = 100) -> dict[str, Any]:
    """Read a bounded page of a delimited source table without loading it all."""
    if path.suffix.lower() == ".parquet":
        import pyarrow.parquet as parquet

        reader = parquet.ParquetFile(path)
        headers = list(reader.schema.names)
        page: list[list[str]] = []
        cursor = 0
        for batch in reader.iter_batches(batch_size=max(limit, 1024)):
            batch_rows = batch.to_pylist()
            batch_end = cursor + len(batch_rows)
            if batch_end > offset and cursor < offset + limit:
                first = max(0, offset - cursor)
                last = min(len(batch_rows), offset + limit - cursor)
                page.extend([["" if row.get(header) is None else str(row[header]) for header in headers] for row in batch_rows[first:last]])
            cursor = batch_end
        return {"columns": headers, "rows": page, "total": reader.metadata.num_rows}
    archive = _archive_layout(path)
    if archive:
        headers = archive["headers"]
        with path.open("r", encoding="utf-8-sig", errors="replace") as handle:
            rows = (_split_line(line, archive["delimiter"]) for line in itertools.islice(handle, archive["data_start_line"], None) if line.strip())
            return _table_page(headers, rows, offset, limit)

    with path.open("r", encoding="utf-8-sig", errors="replace") as handle:
        sample_lines = list(itertools.islice(handle, 8))
    sample_text = "".join(line for line in sample_lines if line.strip() and not line.lstrip().startswith("#"))
    delimiter = _delimiter(sample_text, path.suffix.lower())
    headers, _ = _read_table(path, max_rows=6)
    has_header = bool(headers and not headers[0].startswith("column_"))
    if delimiter is None:
        with path.open("r", encoding="utf-8-sig", errors="replace") as handle:
            rows = (re.split(r"\s+", line.strip()) for line in handle if line.strip() and not line.lstrip().startswith("#"))
            return _table_page(headers, rows, offset, limit, has_header)
    with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as handle:
        source = (line for line in handle if line.strip() and not line.lstrip().startswith("#"))
        return _table_page(headers, csv.reader(source, delimiter=delimiter), offset, limit, has_header)


def inspect_source_file(path: Path, offset: int = 0, limit: int = 100) -> dict[str, Any]:
    if path.suffix.lower() in TABLE_SUFFIXES:
        return {"kind": "table", "size_bytes": path.stat().st_size, **read_table_page(path, offset, limit)}
    if path.suffix.lower() == ".json":
        with path.open("r", encoding="utf-8-sig", errors="replace") as handle:
            preview = handle.read(64 * 1024)
        return {"kind": "json", "size_bytes": path.stat().st_size, "text": preview, "truncated": path.stat().st_size > len(preview.encode("utf-8"))}
    array = _array(path)
    if array.ndim == 1:
        array = array[:, None]
    if array.ndim > 2:
        array = array.reshape(array.shape[0], -1)
    values = array[offset:offset + limit]
    rows = [[float(value) if np.isfinite(value) else None for value in row] for row in values]
    return {
        "kind": "array",
        "size_bytes": path.stat().st_size,
        "shape": list(array.shape),
        "dtype": str(array.dtype),
        "columns": [f"channel_{index}" for index in range(array.shape[1])],
        "rows": rows,
        "total": int(array.shape[0]),
    }


def _table_page(headers: list[str], rows, offset: int, limit: int, has_header: bool = False) -> dict[str, Any]:
    if has_header:
        next(rows, None)
    page: list[list[str]] = []
    total = 0
    for row in rows:
        values = [str(value).strip() for value in row]
        if not values:
            continue
        if total >= offset and len(page) < limit:
            page.append(values)
        total += 1
    return {"columns": headers, "rows": page, "total": total}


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


def _suggest_label(filename: str) -> str:
    value = filename.lower()
    rules = [
        (r"(?:^|[/_])chipped(?:[_./-]|$)", "chipped"),
        (r"(?:^|[/_])surface(?:[_./-]|$)", "surface"),
        (r"(?:^|[/_])miss(?:[_./-]|$)", "miss"),
        (r"(?:^|[/_])root(?:[_./-]|$)", "root"),
        (r"teeth[_ -]?break[_ -]?and[_ -]?bearing[_ -]?(?:outer|inner)", None),
        (r"gear[_ -]?pitting", "gear_pitting"),
        (r"gear[_ -]?wear", "gear_wear"),
        (r"miss[_ -]?teeth|missing[_ -]?teeth", "miss_teeth"),
        (r"teeth[_ -]?break", "teeth_break"),
        (r"teeth[_ -]?crack|tooth[_ -]?crack|gear[_ -]?crack|root[_ -]?crack", "teeth_crack"),
        (r"bearing[_ -]?inner", "bearing_inner"),
        (r"bearing[_ -]?outer", "bearing_outer"),
        (r"pitting", "gear_pitting"),
        (r"wear", "gear_wear"),
        (r"tooth[_ -]?break|broken[_ -]?tooth", "teeth_break"),
        (r"inner[_ -]?race", "inner_race"),
        (r"outer[_ -]?race", "outer_race"),
        (r"healthy|normal|health", "normal"),
    ]
    for pattern, label in rules:
        if re.search(pattern, value):
            if label is not None:
                return label
            return re.search(r"teeth[_ -]?break[_ -]?and[_ -]?bearing[_ -]?(?:outer|inner)", value).group(0).replace("-", "_").replace(" ", "_")
    return ""


def _suggest_labels(filename: str) -> list[str]:
    """Suggest every fault token present in a filename (MCC5 compound names).

    Unlike :func:`_suggest_label`, which returns one legacy class string, this
    returns the atomic fault set so the multi-label import can offer
    ``teeth_break＋bearing_inner`` for a compound file.
    """
    value = filename.lower()
    rules = [
        (r"(?:^|[/_])chipped(?:[_./-]|$)", "chipped"),
        (r"(?:^|[/_])surface(?:[_./-]|$)", "surface"),
        (r"(?:^|[/_])root(?:[_./-]|$)", "root"),
        (r"teeth[_ -]?break|tooth[_ -]?break|broken[_ -]?tooth", "teeth_break"),
        (r"teeth[_ -]?crack|tooth[_ -]?crack|gear[_ -]?crack|root[_ -]?crack", "teeth_crack"),
        (r"miss(?:ing)?[_ -]?teeth", "miss_teeth"),
        (r"gear[_ -]?pitting", "gear_pitting"),
        (r"gear[_ -]?wear", "gear_wear"),
        (r"pitting", "gear_pitting"),
        (r"wear", "gear_wear"),
        (r"bearing[_ -]?inner|inner[_ -]?race", "bearing_inner"),
        (r"bearing[_ -]?outer|outer[_ -]?race", "bearing_outer"),
    ]
    tokens = {label for pattern, label in rules if re.search(pattern, value)}
    return sorted(tokens, key=lambda token: (token.casefold(), token))


def _suggest_metadata(filename: str) -> dict[str, str]:
    lower = filename.lower()
    result: dict[str, str] = {}
    mode = re.search(r"(?:^|_)(speed|torque)_circulation(?:_|$)", lower)
    severity = re.search(r"_([lmh])_(?:speed|torque)_", lower)
    rpm = re.search(r"(\d+)rpm", lower)
    load = re.search(r"(\d+)nm", lower)
    if mode: result["condition"] = mode.group(1) + "_circulation"
    if severity: result["severity"] = severity.group(1).upper()
    if rpm: result["speed_rpm"] = rpm.group(1)
    if load: result["load_nm"] = load.group(1)
    condition = re.search(r"(?:^|[/_])((?:20|30)_(?:0|2))(?:[._/-]|$)", lower)
    if condition:
        result["condition"] = condition.group(1)
        result.setdefault("speed_rpm", "1200" if condition.group(1).startswith("20_") else "1800")
        result.setdefault("load_nm", "0" if condition.group(1).endswith("_0") else "7.32")
        parent = Path(filename).parent.name
        result.setdefault("group", f"{parent}_{condition.group(1)}" if parent not in {"", "."} else condition.group(1))
    return result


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
                layout = _archive_layout(item)
                headers, rows = _read_table(item, max_rows=5)
                metadata = layout["metadata"] if layout else {}
                row_count = int(metadata.get("total_data_rows", 0) or 0) or None
                entry.update({"rows": row_count, "columns": headers, "numeric_columns": _numeric_columns(headers, rows), "preview": rows[:5], "metadata": metadata, "format": metadata.get("format", "table")})
            else:
                array = _array(item)
                entry.update({"shape": list(array.shape), "dtype": str(array.dtype), "numeric_columns": [f"column_{i}" for i in range(array.shape[-1] if array.ndim > 1 else 1)]})
        except Exception as exc:
            entry["error"] = str(exc)
        entry["suggested_label"] = _suggest_label(relative)
        entry["suggested_labels"] = _suggest_labels(relative)
        entry["suggested_metadata"] = _suggest_metadata(relative)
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
            try:
                if suffix in TEXT_SUFFIXES:
                    with archive.open(info) as stream:
                        text = stream.read(256 * 1024).decode("utf-8-sig", errors="replace")
                    entry.update(_probe_text(text, suffix))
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
            entry["suggested_label"] = _suggest_label(name)
            entry["suggested_labels"] = _suggest_labels(name)
            entry["suggested_metadata"] = _suggest_metadata(name)
            result.append(entry)
    haystack = (dataset_name + " " + path.name + " " + " ".join(item["file"] for item in result)).lower()
    hints = []
    if any(item.get("format") == "daq_export" for item in result):
        hints.append({"id": "a6_daq_archive", "name": "A6 DAQ 多通道采集导出", "confidence": 0.99, "sample_rate_hz": 5120, "channels": ["Channel1", "Channel2", "Channel3", "Channel4", "Channel5", "Channel6", "Channel7", "Channel8"], "fault_tokens": ["health", "chipped", "surface", "miss", "root"]})
    if "mcc5" in haystack or "mcc-thu" in haystack or any("circulation" in item["file"].lower() for item in result):
        hints.append({"id": "mcc5_thu_gearbox", "name": "MCC5-THU Gearbox Benchmark", "confidence": 0.98, "sample_rate_hz": 12800, "channels": ["speed", "torque", "motor_x", "motor_y", "motor_z", "gearbox_x", "gearbox_y", "gearbox_z"], "fault_tokens": ["health", "gear_pitting", "gear_wear", "miss_teeth", "teeth_break", "teeth_crack", "teeth_break_and_bearing_inner", "teeth_break_and_bearing_outer"]})
    return {"files": result, "tree": tree, "supported_suffixes": sorted(SUPPORTED_SUFFIXES), "file_count": len(result), "tree_file_count": sum(item["type"] == "file" for item in tree), "hints": hints}


def _resolve_columns(headers: list[str], configured: list[Any] | None) -> list[int]:
    if not configured:
        return [index for index, header in enumerate(headers) if header.startswith("column_")]
    result: list[int] = []
    missing: list[str] = []
    for value in configured:
        if isinstance(value, int) or str(value).isdigit():
            index = int(value)
            if 0 <= index < len(headers):
                result.append(index)
            else:
                missing.append(str(value))
        elif value in headers:
            result.append(headers.index(value))
        else:
            missing.append(str(value))
    if missing:
        raise ValueError(f"映射中的通道列不存在: {'、'.join(missing)}")
    return result


def _load_source(path: Path, mapping: dict[str, Any]) -> tuple[np.ndarray, list[str] | None, list[str]]:
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        import pyarrow as arrow
        import pyarrow.parquet as parquet

        headers = list(parquet.ParquetFile(path).schema.names)
        channel_names = [headers[index] for index in _resolve_columns(headers, mapping.get("channel_columns"))]
        label_name = mapping.get("label_column")
        if label_name and label_name not in headers:
            raise ValueError(f"映射中的标签列不存在: {label_name}")
        if not channel_names:
            schema = parquet.ParquetFile(path).schema_arrow
            channel_names = [name for name in headers if name != label_name and (arrow.types.is_integer(schema.field(name).type) or arrow.types.is_floating(schema.field(name).type))]
        if not channel_names:
            raise ValueError(f"Parquet 文件没有选定的数值通道: {path.name}")
        selected_columns = list(dict.fromkeys([*channel_names, *([label_name] if label_name in headers else [])]))
        table = parquet.read_table(path, columns=selected_columns)
        maximum = int(mapping.get("_max_samples") or 0)
        if maximum:
            table = table.slice(0, maximum)
        matrix = np.column_stack([table[name].to_numpy(zero_copy_only=False) for name in channel_names]).astype(np.float32, copy=False)
        labels = [str(value) for value in table[label_name].to_pylist()] if label_name in headers else None
        return matrix, labels, channel_names
    if suffix in TEXT_SUFFIXES:
        archive = _archive_layout(path, mapping)
        headers, _ = _read_table(path, max_rows=6, mapping=mapping)
        channel_indices = _resolve_columns(headers, mapping.get("channel_columns"))
        if not channel_indices:
            channel_indices = [index for index in range(len(headers)) if headers[index] not in {mapping.get("label_column"), mapping.get("time_column")}]
        label_column = mapping.get("label_column")
        label_index = headers.index(label_column) if label_column in headers else None
        if label_column and label_index is None:
            raise ValueError(f"映射中的标签列不存在: {label_column}")
        max_samples = int(mapping.get("_max_samples") or 0)
        if archive:
            kwargs = {"delimiter": archive["delimiter"], "skiprows": archive["data_start_line"], "usecols": channel_indices, "dtype": np.float32, "ndmin": 2}
            if max_samples:
                kwargs["max_rows"] = max_samples
            matrix = np.loadtxt(path, **kwargs)
            labels = None
            if label_index is not None:
                label_kwargs = {"delimiter": archive["delimiter"], "skiprows": archive["data_start_line"], "usecols": (label_index,), "dtype": str, "ndmin": 1}
                if max_samples:
                    label_kwargs["max_rows"] = max_samples
                labels = [str(value).strip() for value in np.atleast_1d(np.loadtxt(path, **label_kwargs))]
                if len(labels) != matrix.shape[0]:
                    raise ValueError(f"标签列与数据行数不一致: {path.name}")
            return matrix, labels, [headers[index] for index in channel_indices]
        with path.open(encoding="utf-8-sig", errors="replace") as header_stream:
            sample_text = "".join(itertools.islice(header_stream, 8))
        delimiter = _delimiter(sample_text, suffix, mapping.get("delimiter"))
        has_header = mapping.get("has_header")
        if has_header is None:
            has_header = bool(headers and headers[0] != "column_0")
        try:
            kwargs = {"delimiter": delimiter, "skiprows": int(bool(has_header)), "usecols": channel_indices, "dtype": np.float32, "ndmin": 2, "comments": "#", "encoding": "utf-8-sig"}
            if mapping.get("_max_samples"):
                kwargs["max_rows"] = int(mapping["_max_samples"])
            matrix = np.loadtxt(path, **kwargs)
        except (ValueError, IndexError):
            _, rows = _read_table(path, max_rows=10_000_000, mapping=mapping)
            matrix = np.asarray([[float(row[index]) for index in channel_indices] for row in rows if all(index < len(row) and _as_float(row[index]) is not None for index in channel_indices)], dtype=np.float32)
        labels = None
        if label_index is not None:
            labels = []
            with path.open(encoding="utf-8-sig", newline="", errors="replace") as handle:
                if delimiter is None:
                    source_rows = (re.split(r"\s+", line.strip()) for line in handle if line.strip() and not line.lstrip().startswith("#"))
                else:
                    source_rows = csv.reader((line for line in handle if line.strip() and not line.lstrip().startswith("#")), delimiter=delimiter)
                if has_header:
                    next(source_rows, None)
                for row in source_rows:
                    if label_index < len(row) and all(index < len(row) and _as_float(row[index]) is not None for index in channel_indices):
                        labels.append(row[label_index].strip())
        return matrix, labels, [headers[index] for index in channel_indices]
    array = _array(path)
    if array.ndim == 1:
        array = array[:, None]
    if array.ndim > 2:
        array = array.reshape(array.shape[0], -1)
    if mapping.get("orientation") == "channels_by_samples":
        array = array.T
    return np.asarray(array, dtype=np.float32), None, [f"channel_{index}" for index in range(array.shape[1])]


def _segment_fieldnames(records: list[dict[str, Any]]) -> list[str]:
    """Stable column order covering the union of optional ``meta_*`` keys."""
    extra = sorted({key for record in records for key in record} - set(SEGMENT_FIELDS))
    return [*SEGMENT_FIELDS, *extra]


def _require_sample_rate(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = 0.0
    if not math.isfinite(number) or number <= 0:
        raise ValueError("采样率必须是正数（sample_rate_hz），请在导入映射中填写采样率")
    return number


def build_normalized_dataset(source: Path, output: Path, mapping: dict[str, Any]) -> dict[str, Any]:
    output.mkdir(parents=True, exist_ok=True)
    signals = output / "signals"
    signals.mkdir(exist_ok=True)
    is_zip = source.is_file() and source.suffix.lower() == ".zip"
    if is_zip:
        with zipfile.ZipFile(source) as archive:
            candidates = [item.filename for item in archive.infolist() if not item.is_dir() and Path(item.filename).suffix.lower() in SUPPORTED_SUFFIXES and not item.filename.startswith("__MACOSX/") and not Path(item.filename).name.startswith("._")]
    else:
        candidates = [source] if source.is_file() else sorted(item for item in source.rglob("*") if item.is_file() and item.suffix.lower() in SUPPORTED_SUFFIXES and not item.relative_to(source).as_posix().startswith("__MACOSX/") and not item.name.startswith("._"))
    selected = set(mapping.get("files") or [item.name if isinstance(item, Path) and source.is_file() else str(item.relative_to(source)) if isinstance(item, Path) else item for item in candidates])
    window = max(1, int(mapping.get("window_length", 2048)))
    hop = max(1, int(mapping.get("hop_length", window)))
    sample_rate = _require_sample_rate(mapping.get("sample_rate_hz"))
    task_type = (
        "multilabel"
        if str(mapping.get("task_type") or "").strip().lower() in {"multilabel", "multi_label", "multi"}
        else "single"
    )
    file_labels = mapping.get("file_labels") or {}
    file_groups = mapping.get("file_groups") or {}
    file_metadata = mapping.get("file_metadata") or {}
    configured_channel_metadata = mapping.get("channel_metadata") or {}
    label_rules = mapping.get("label_rules") or []
    label_regex = mapping.get("label_regex")
    group_regex = mapping.get("group_regex")
    preview_only = bool(mapping.get("preview_only"))
    preview_mapping = {**mapping, "_max_samples": int(mapping.get("preview_max_samples") or 65536)} if preview_only else mapping
    max_files = int(mapping.get("preview_max_files") or 12) if preview_only else 0
    records: list[dict[str, Any]] = []
    channel_names: list[str] = []
    source_shapes: list[dict[str, Any]] = []
    expected_channels: int | None = None
    for item_number, item in enumerate(candidates):
        if max_files and item_number >= max_files:
            break
        relative = item if isinstance(item, str) else item.name if source.is_file() else str(item.relative_to(source))
        if relative not in selected:
            continue
        if is_zip:
            with zipfile.ZipFile(source) as archive:
                info = archive.getinfo(relative)
                with archive.open(info) as incoming, tempfile.NamedTemporaryFile(suffix=Path(relative).suffix, dir=output, delete=False) as temporary:
                    temporary.write(incoming.read())
                    temp_path = Path(temporary.name)
            try:
                matrix, labels, names = _load_source(temp_path, preview_mapping)
            finally:
                temp_path.unlink(missing_ok=True)
        else:
            matrix, labels, names = _load_source(item, preview_mapping)
        if matrix.ndim != 2 or matrix.shape[1] == 0 or matrix.shape[0] < window:
            continue
        if expected_channels is None:
            expected_channels = int(matrix.shape[1])
        elif matrix.shape[1] != expected_channels:
            raise ValueError(
                f"文件 {relative} 有 {matrix.shape[1]} 个通道，"
                f"与其他文件的 {expected_channels} 个通道不一致"
            )
        source_shapes.append({"file": relative, "shape": [int(matrix.shape[0]), int(matrix.shape[1])]})
        channel_names = channel_names or names
        stem = Path(relative).stem
        output_name = f"{len(records):05d}_{stem}.npy"
        np.save(signals / output_name, matrix.astype(np.float32, copy=False))
        metadata = file_metadata.get(relative, {})
        explicit_label = file_labels.get(relative) or metadata.get("label") or mapping.get("default_label")
        default_label = explicit_label or _suggest_label(relative) or stem
        if task_type == "multilabel" and not explicit_label:
            hinted = _suggest_labels(relative)
            if hinted:
                default_label = combination_text(hinted)
        for rule in label_rules:
            if re.search(str(rule.get("pattern", "")), relative, flags=re.IGNORECASE):
                default_label = rule.get("label") or default_label
        if label_regex:
            match = re.search(str(label_regex), relative, flags=re.IGNORECASE)
            if match:
                default_label = match.groupdict().get("label") or (match.group(1) if match.groups() else match.group(0))
        group_id = file_groups.get(relative) or metadata.get("group") or mapping.get("group_id") or stem
        if group_regex:
            match = re.search(str(group_regex), relative, flags=re.IGNORECASE)
            if match:
                group_id = match.groupdict().get("group") or (match.group(1) if match.groups() else match.group(0))
        parsed_cache: dict[str, tuple[str, ...]] = {}

        def parse_cell(text: str) -> tuple[str, ...]:
            if text not in parsed_cache:
                try:
                    parsed_cache[text] = parse_labels(text)
                except LabelFormatError as exc:
                    raise ValueError(f"文件 {relative} 的标签“{text}”无效：{exc}") from exc
            return parsed_cache[text]

        for start in range(0, matrix.shape[0] - window + 1, hop):
            label = default_label
            if labels:
                values = labels[start:start + window]
                label = Counter(values).most_common(1)[0][0] if values else default_label
            if task_type == "multilabel":
                tokens = parse_cell(str(label))
                records.append({
                    "file": output_name,
                    "cls": combination_text(tokens),
                    "cls_cn": combination_display(tokens),
                    "labels": encode_labels(tokens),
                    "start": start,
                    "length": window,
                    "group_id": str(group_id),
                    "sample_rate_hz": sample_rate,
                    **{f"meta_{key}": str(value) for key, value in metadata.items() if key not in {"label", "group"}},
                })
            else:
                records.append({"file": output_name, "cls": str(label), "cls_cn": str(label), "start": start, "length": window, "group_id": str(group_id), "sample_rate_hz": sample_rate, **{f"meta_{key}": str(value) for key, value in metadata.items() if key not in {"label", "group"}}})
    if not records:
        raise ValueError("没有生成有效窗口，请检查通道映射、窗口长度和文件内容")
    with (output / "segments.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=_segment_fieldnames(records), restval="")
        writer.writeheader()
        writer.writerows(records)
    channel_descriptions = []
    for index, source_name in enumerate(channel_names):
        configured = configured_channel_metadata.get(source_name, {})
        channel_descriptions.append({
            "id": f"ch_{index}",
            "name": configured.get("name") or source_name,
            "source_column": source_name,
            "role": configured.get("role") or "signal",
            "unit": configured.get("unit") or "",
        })
    recorded_duration = sum(shape["shape"][0] for shape in source_shapes) / sample_rate
    class_names = {record["cls"]: record["cls_cn"] for record in records}
    overview = {
        "format": "gearsense_normalized_v2",
        "task_type": task_type,
        "sample_rate_hz": sample_rate,
        "duration_s": round(recorded_duration, 1),
        "window": window,
        "hop_length": hop,
        "channel_count": len(channel_descriptions),
        "channels": channel_descriptions,
        "source_shapes": source_shapes,
        "segment_count": len(records),
        "file_count": len({record["file"] for record in records}),
        "group_count": len({record["group_id"] for record in records}),
        "classes": [
            {"id": label, "name": class_names.get(label, label), "segments": sum(record["cls"] == label for record in records)}
            for label in sorted(class_names)
        ],
        "validation": {"status": "validated", "errors": []},
    }
    if task_type == "multilabel":
        label_sets: dict[str, dict[str, Any]] = {}
        atomic: dict[str, dict[str, Any]] = {}
        for record in records:
            entry = label_sets.setdefault(record["cls"], {"id": record["cls"], "name": record["cls_cn"], "segments": 0})
            entry["segments"] = int(entry["segments"]) + 1
            for token in parse_labels(record["labels"]):
                item = atomic.setdefault(token, {"id": token, "name": combination_display([token]), "segments": 0})
                item["segments"] = int(item["segments"]) + 1
        overview["label_sets"] = [label_sets[key] for key in sorted(label_sets)]
        overview["atomic_labels"] = [atomic[key] for key in sorted(atomic)]
        overview["label_count"] = len(atomic)
    return overview
