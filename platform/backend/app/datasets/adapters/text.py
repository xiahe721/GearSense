"""Bounded reading of delimited and Parquet tables, plus DAQ export layout.

Nothing here loads a whole user file: previews and inspector pages are capped
by row limits, and the DAQ metadata block is detected before parsing samples.
"""

from __future__ import annotations

import csv
import itertools
import re
from pathlib import Path
from typing import Any

import numpy as np

from app.datasets.adapters.arrays import load_array
from app.datasets.adapters.base import TABLE_SUFFIXES


def as_float(value: str) -> float | None:
    try:
        return float(value.strip())
    except (TypeError, ValueError):
        return None

def delimiter(text: str, suffix: str, override: str | None = None) -> str | None:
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

def split_line(line: str, delimiter: str | None) -> list[str]:
    if delimiter is None:
        return [cell for cell in re.split(r"\s+", line.strip()) if cell]
    return [cell.strip() for cell in next(csv.reader([line], delimiter=delimiter))]

def archive_layout(path: Path, mapping: dict[str, Any] | None = None) -> dict[str, Any] | None:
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
        legend = split_line(lines[legend_index], delimiter)
        headers = [cell or f"channel_{i}" for i, cell in enumerate(legend[1:])]
    else:
        first_data = next((split_line(line, delimiter) for line in lines[data_index + 1 :] if line.strip()), [])
        headers = [f"channel_{i}" for i in range(len(first_data))]
    metadata: dict[str, Any] = {"format": "daq_export", "data_start_line": data_index + 1, "delimiter": delimiter}
    for line in lines[:data_index]:
        cells = split_line(line, delimiter)
        if len(cells) < 2:
            continue
        key = cells[0].rstrip(":").strip().lower().replace(" ", "_")
        value = " ".join(cell for cell in cells[1:] if cell).strip()
        if value:
            metadata[key] = value
        if len(cells) >= 4 and [cell.lower() for cell in cells[:3]] == ["total", "data", "rows"]:
            metadata["total_data_rows"] = cells[3]
    return {"headers": headers, "metadata": metadata, "delimiter": delimiter, "data_start_line": data_index + 1}

def probe_text(text: str, suffix: str) -> dict[str, Any]:
    lines = [line.rstrip("\r\n") for line in text.splitlines() if line.strip() and not line.lstrip().startswith("#")]
    if not lines:
        return {"columns": [], "numeric_columns": [], "preview": [], "rows": 0}
    data_index = next((i for i, line in enumerate(lines) if line.strip().lower() in {"data", "data:"}), None)
    if data_index is not None:
        delimiter = "\t" if any("\t" in line for line in lines[: data_index + 2]) else ","
        legend_index = next((i for i, line in enumerate(lines[:data_index]) if line.lower().startswith("legend")), None)
        if legend_index is not None:
            legend = split_line(lines[legend_index], delimiter)
            headers = [cell or f"channel_{i}" for i, cell in enumerate(legend[1:])]
        else:
            first = split_line(next((line for line in lines[data_index + 1 :] if line.strip()), ""), delimiter)
            headers = [f"channel_{i}" for i in range(len(first))]
        samples = [split_line(line, delimiter) for line in lines[data_index + 1 : data_index + 6]]
        metadata: dict[str, Any] = {"format": "daq_export", "data_start_line": data_index + 1, "delimiter": delimiter}
        for line in lines[:data_index]:
            cells = split_line(line, delimiter)
            if len(cells) >= 2:
                key = cells[0].rstrip(":").strip().lower().replace(" ", "_")
                value = " ".join(cell for cell in cells[1:] if cell).strip()
                if value:
                    metadata[key] = value
                if len(cells) >= 4 and [cell.lower() for cell in cells[:3]] == ["total", "data", "rows"]:
                    metadata["total_data_rows"] = cells[3]
        return {"rows": int(metadata.get("total_data_rows", 0) or 0) or None, "columns": headers, "numeric_columns": numeric_columns(headers, samples), "preview": samples, "has_header": False, "metadata": metadata, "format": "daq_export"}
    sep = delimiter(text, suffix)
    rows = [re.split(r"\s+", line.strip()) for line in lines[:6]] if sep is None else list(csv.reader(lines[:6], delimiter=sep))
    rows = [[cell.strip() for cell in row] for row in rows if row]
    numeric_first = sum(as_float(cell) is not None for cell in rows[0]) if rows else 0
    has_header = numeric_first < max(1, len(rows[0]) // 2) if rows else False
    headers = [cell or f"column_{i}" for i, cell in enumerate(rows[0])] if has_header else [f"column_{i}" for i in range(len(rows[0]))]
    samples = rows[1:6] if has_header else rows[:5]
    return {"rows": None, "columns": headers, "numeric_columns": numeric_columns(headers, samples), "preview": samples, "has_header": has_header, "metadata": {}, "format": "table"}

def read_table(path: Path, max_rows: int = 5000, mapping: dict[str, Any] | None = None) -> tuple[list[str], list[list[str]]]:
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
    archive = archive_layout(path, mapping)
    if archive:
        rows: list[list[str]] = []
        with path.open("r", encoding="utf-8-sig", errors="replace") as handle:
            for line in itertools.islice(handle, archive["data_start_line"], archive["data_start_line"] + max_rows):
                if line.strip():
                    rows.append(split_line(line, archive["delimiter"]))
        return archive["headers"], rows
    with path.open("r", encoding="utf-8-sig", errors="replace") as handle:
        lines = [line for line in itertools.islice(handle, max_rows + 100) if line.strip() and not line.lstrip().startswith("#")]
    if not lines:
        return [], []
    text = "".join(lines)
    mapping = mapping or {}
    sep = delimiter(text, path.suffix.lower(), mapping.get("delimiter"))
    if sep is None:
        rows = [re.split(r"\s+", line.strip()) for line in lines[:max_rows]]
    else:
        rows = list(csv.reader(lines[:max_rows], delimiter=sep))
    rows = [[cell.strip() for cell in row] for row in rows if row]
    if not rows:
        return [], []
    numeric_first = sum(as_float(cell) is not None for cell in rows[0])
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
    archive = archive_layout(path)
    if archive:
        headers = archive["headers"]
        with path.open("r", encoding="utf-8-sig", errors="replace") as handle:
            rows = (split_line(line, archive["delimiter"]) for line in itertools.islice(handle, archive["data_start_line"], None) if line.strip())
            return table_page(headers, rows, offset, limit)

    with path.open("r", encoding="utf-8-sig", errors="replace") as handle:
        sample_lines = list(itertools.islice(handle, 8))
    sample_text = "".join(line for line in sample_lines if line.strip() and not line.lstrip().startswith("#"))
    sep = delimiter(sample_text, path.suffix.lower())
    headers, _ = read_table(path, max_rows=6)
    has_header = bool(headers and not headers[0].startswith("column_"))
    if sep is None:
        with path.open("r", encoding="utf-8-sig", errors="replace") as handle:
            rows = (re.split(r"\s+", line.strip()) for line in handle if line.strip() and not line.lstrip().startswith("#"))
            return table_page(headers, rows, offset, limit, has_header)
    with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as handle:
        source = (line for line in handle if line.strip() and not line.lstrip().startswith("#"))
        return table_page(headers, csv.reader(source, delimiter=sep), offset, limit, has_header)

def table_page(headers: list[str], rows, offset: int, limit: int, has_header: bool = False) -> dict[str, Any]:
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

def numeric_columns(headers: list[str], rows: list[list[str]]) -> list[str]:
    columns: list[str] = []
    for index, header in enumerate(headers):
        values = [row[index] for row in rows[:100] if index < len(row) and row[index] != ""]
        if values and sum(as_float(value) is not None for value in values) >= max(1, int(len(values) * 0.8)):
            columns.append(header)
    return columns

def inspect_source_file(path: Path, offset: int = 0, limit: int = 100) -> dict[str, Any]:
    if path.suffix.lower() in TABLE_SUFFIXES:
        return {"kind": "table", "size_bytes": path.stat().st_size, **read_table_page(path, offset, limit)}
    if path.suffix.lower() == ".json":
        with path.open("r", encoding="utf-8-sig", errors="replace") as handle:
            preview = handle.read(64 * 1024)
        return {"kind": "json", "size_bytes": path.stat().st_size, "text": preview, "truncated": path.stat().st_size > len(preview.encode("utf-8"))}
    array = load_array(path)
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
