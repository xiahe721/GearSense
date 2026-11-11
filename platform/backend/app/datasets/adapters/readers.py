"""Per-format readers used by the import mapping.

Each reader returns channel columns, optional per-row labels, and channel names.
Column resolution lives here because it depends on how the source names columns.
"""

from __future__ import annotations

import csv
import itertools
import re
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from app.datasets.adapters.arrays import load_array
from app.datasets.adapters.base import (
    ARRAY_SUFFIXES,
    MATLAB_SUFFIXES,
    TEXT_SUFFIXES,
    SourceMatrix,
    read_source,
    register_reader,
)
from app.datasets.adapters.text import archive_layout, as_float, delimiter, read_table


def resolve_columns(headers: list[str], configured: list[Any] | None) -> list[int]:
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


def _read_parquet(path: Path, mapping: Mapping[str, Any]) -> SourceMatrix:
    import pyarrow as arrow
    import pyarrow.parquet as parquet

    headers = list(parquet.ParquetFile(path).schema.names)
    channel_names = [headers[index] for index in resolve_columns(headers, mapping.get("channel_columns"))]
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
    return SourceMatrix(matrix, labels, channel_names)


def _read_text(path: Path, mapping: Mapping[str, Any]) -> SourceMatrix:
    suffix = path.suffix.lower()
    archive = archive_layout(path, mapping)
    headers, _ = read_table(path, max_rows=6, mapping=mapping)
    channel_indices = resolve_columns(headers, mapping.get("channel_columns"))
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
        return SourceMatrix(matrix, labels, [headers[index] for index in channel_indices])
    with path.open(encoding="utf-8-sig", errors="replace") as header_stream:
        sample_text = "".join(itertools.islice(header_stream, 8))
    sep = delimiter(sample_text, suffix, mapping.get("delimiter"))
    has_header = mapping.get("has_header")
    if has_header is None:
        has_header = bool(headers and headers[0] != "column_0")
    try:
        kwargs = {"delimiter": sep, "skiprows": int(bool(has_header)), "usecols": channel_indices, "dtype": np.float32, "ndmin": 2, "comments": "#", "encoding": "utf-8-sig"}
        if mapping.get("_max_samples"):
            kwargs["max_rows"] = int(mapping["_max_samples"])
        matrix = np.loadtxt(path, **kwargs)
    except (ValueError, IndexError):
        _, rows = read_table(path, max_rows=10_000_000, mapping=mapping)
        matrix = np.asarray([[float(row[index]) for index in channel_indices] for row in rows if all(index < len(row) and as_float(row[index]) is not None for index in channel_indices)], dtype=np.float32)
    labels = None
    if label_index is not None:
        labels = []
        with path.open(encoding="utf-8-sig", newline="", errors="replace") as handle:
            if sep is None:
                source_rows = (re.split(r"\s+", line.strip()) for line in handle if line.strip() and not line.lstrip().startswith("#"))
            else:
                source_rows = csv.reader((line for line in handle if line.strip() and not line.lstrip().startswith("#")), delimiter=sep)
            if has_header:
                next(source_rows, None)
            for row in source_rows:
                if label_index < len(row) and all(index < len(row) and as_float(row[index]) is not None for index in channel_indices):
                    labels.append(row[label_index].strip())
    return SourceMatrix(matrix, labels, [headers[index] for index in channel_indices])


def _read_array(path: Path, mapping: Mapping[str, Any]) -> SourceMatrix:
    array = load_array(path)
    if array.ndim == 1:
        array = array[:, None]
    if array.ndim > 2:
        array = array.reshape(array.shape[0], -1)
    if mapping.get("orientation") == "channels_by_samples":
        array = array.T
    return SourceMatrix(
        np.asarray(array, dtype=np.float32),
        None,
        [f"channel_{index}" for index in range(array.shape[1])],
    )


register_reader({".parquet"}, _read_parquet)
register_reader(TEXT_SUFFIXES, _read_text)
register_reader(ARRAY_SUFFIXES | MATLAB_SUFFIXES, _read_array)

__all__ = ["read_source", "register_reader", "resolve_columns"]