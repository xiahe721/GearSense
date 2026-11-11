"""Turn mapped source files into the normalized dataset layout.

The output is ``signals/*.npy`` plus ``segments.csv``: one row per window, with
class, split group, start offset, and any ``meta_*`` columns from the mapping.
Everything downstream (features, training, previews) reads only this layout.
"""

from __future__ import annotations

import csv
import math
import re
import shutil
import tempfile
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from app.datasets.adapters.base import SEGMENT_FIELDS, SUPPORTED_SUFFIXES
from app.datasets.adapters.labels import suggest_label, suggest_labels
from app.datasets.adapters.readers import read_source
from app.ml.multilabel import (
    LabelFormatError,
    combination_display,
    combination_text,
    encode_labels,
    parse_labels,
)


def segment_fieldnames(records: list[dict[str, Any]]) -> list[str]:
    """Stable column order covering the union of optional ``meta_*`` keys."""
    extra = sorted({key for record in records for key in record} - set(SEGMENT_FIELDS))
    return [*SEGMENT_FIELDS, *extra]

def require_sample_rate(value: Any) -> float:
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
    sample_rate = require_sample_rate(mapping.get("sample_rate_hz"))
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
    # Zip members are extracted beside the output, never inside it: a transient
    # file in the package would be picked up by a manifest scan.
    scratch = Path(tempfile.mkdtemp(prefix=".import-", dir=output.parent)) if is_zip else None
    for item_number, item in enumerate(candidates):
        if max_files and item_number >= max_files:
            break
        relative = item if isinstance(item, str) else item.name if source.is_file() else str(item.relative_to(source))
        if relative not in selected:
            continue
        if is_zip:
            with zipfile.ZipFile(source) as archive:
                info = archive.getinfo(relative)
                with archive.open(info) as incoming, tempfile.NamedTemporaryFile(suffix=Path(relative).suffix, dir=scratch, delete=False) as temporary:
                    temporary.write(incoming.read())
                    temp_path = Path(temporary.name)
            try:
                source_file = read_source(temp_path, preview_mapping)
            finally:
                temp_path.unlink(missing_ok=True)
        else:
            source_file = read_source(item, preview_mapping)
        matrix, labels, names = source_file.matrix, source_file.labels, source_file.channel_names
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
        default_label = explicit_label or suggest_label(relative) or stem
        if task_type == "multilabel" and not explicit_label:
            hinted = suggest_labels(relative)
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
    if scratch is not None:
        shutil.rmtree(scratch, ignore_errors=True)
    if not records:
        raise ValueError("没有生成有效窗口，请检查通道映射、窗口长度和文件内容")
    with (output / "segments.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=segment_fieldnames(records), restval="")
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
