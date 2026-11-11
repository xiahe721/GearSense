"""Signal-file formats, the shared matrix shape, and the reader registry.

A reader turns one source file into a ``SourceMatrix``. Register a new format
by writing a reader and calling :func:`register_reader` with its suffixes; the
import service, probe, and UI file filters all read the same registry.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np

TEXT_SUFFIXES = {".csv", ".txt"}
TABLE_SUFFIXES = TEXT_SUFFIXES | {".parquet"}
MATLAB_SUFFIXES = {".m"}
ARRAY_SUFFIXES = {".npy", ".npz", ".mat"}
SUPPORTED_SUFFIXES = TABLE_SUFFIXES | MATLAB_SUFFIXES | ARRAY_SUFFIXES

#: columns every normalized ``segments.csv`` carries; ``meta_*`` columns follow
SEGMENT_FIELDS = ("file", "cls", "cls_cn", "start", "length", "group_id", "sample_rate_hz")


@dataclass(frozen=True)
class SourceMatrix:
    """Numeric channels read from one source file, plus optional row labels."""

    matrix: np.ndarray
    labels: list[str] | None
    channel_names: list[str]


Reader = Callable[[Path, Mapping[str, Any]], SourceMatrix]

_READERS: dict[str, Reader] = {}


def register_reader(suffixes, reader: Reader) -> None:
    for suffix in suffixes:
        key = suffix.lower()
        existing = _READERS.get(key)
        if existing is not None and existing is not reader:
            raise RuntimeError(f"后缀 {key} 已被另一个读取器注册")
        _READERS[key] = reader


def read_source(path: Path, mapping: Mapping[str, Any] | None = None) -> SourceMatrix:
    reader = _READERS.get(path.suffix.lower())
    if reader is None:
        raise ValueError(f"不支持的信号文件格式: {path.name}")
    return reader(path, mapping or {})


def reader_suffixes() -> frozenset[str]:
    return frozenset(_READERS)