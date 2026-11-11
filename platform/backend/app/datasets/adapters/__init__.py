"""Source-file adapters: probe, read, and normalize user datasets.

Layout:

* :mod:`base` — suffix sets, ``SourceMatrix``, and the reader registry.
* :mod:`text` / :mod:`arrays` — bounded table and array readers.
* :mod:`readers` — mapping-aware readers registered per suffix.
* :mod:`probe` — file-tree and archive inspection before import.
* :mod:`normalize` — windowing into ``signals/`` + ``segments.csv``.
* :mod:`labels` — filename hints for the import form.

Add a format by writing a reader in :mod:`readers` and registering its
suffixes; the probe, the import service, and the UI filter follow automatically.
"""

from __future__ import annotations

from app.datasets.adapters.base import (
    ARRAY_SUFFIXES,
    MATLAB_SUFFIXES,
    SEGMENT_FIELDS,
    SUPPORTED_SUFFIXES,
    TABLE_SUFFIXES,
    TEXT_SUFFIXES,
    SourceMatrix,
    read_source,
    reader_suffixes,
    register_reader,
)
from app.datasets.adapters.normalize import build_normalized_dataset
from app.datasets.adapters.probe import probe_path, probe_zip
from app.datasets.adapters.text import inspect_source_file, read_table_page

__all__ = [
    "ARRAY_SUFFIXES",
    "MATLAB_SUFFIXES",
    "SEGMENT_FIELDS",
    "SUPPORTED_SUFFIXES",
    "TABLE_SUFFIXES",
    "TEXT_SUFFIXES",
    "SourceMatrix",
    "build_normalized_dataset",
    "inspect_source_file",
    "probe_path",
    "probe_zip",
    "read_source",
    "read_table_page",
    "reader_suffixes",
    "register_reader",
]