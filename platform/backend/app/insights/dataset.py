"""Deterministic insight about one dataset: shape, labels, and quality checks.

Counts come from the same segment summary the dataset page shows, so the card
never disagrees with the table below it. When that summary is unavailable the
card falls back to the recorded manifest and skips the checks it cannot make
honestly.
"""

from __future__ import annotations

from typing import Any, Mapping

from app.ml.dataset_spec import DatasetSpecError, dataset_spec_from_manifest

MIN_SEGMENTS_PER_CLASS = 20
MIN_WINDOW_SAMPLES = 256
IMBALANCE_RATIO = 4.0
SHORT_DURATION_S = 30.0


def _issue(code: str, severity: str, message: str, hint: str | None = None) -> dict:
    return {"code": code, "severity": severity, "message": message, "hint": hint}


def _overview(manifest: Mapping[str, Any]) -> dict:
    return dict(manifest.get("overview") or manifest)


def _recorded_classes(overview: Mapping[str, Any]) -> list[dict]:
    """Classes as the manifest records them, for display names and fallbacks."""
    output = []
    for item in overview.get("classes") or []:
        entry = dict(item) if isinstance(item, Mapping) else {"id": item, "name": item}
        entry["id"] = str(entry.get("id") or entry.get("name") or "unknown")
        entry["name"] = str(entry.get("name") or entry["id"])
        entry["segments"] = int(entry.get("segments") or entry.get("count") or 0)
        output.append(entry)
    return output


def _split_counts(summary: Mapping[str, Any] | None, overview: Mapping[str, Any]) -> tuple[dict, bool]:
    if summary is not None:
        counts = {str(item["name"]): int(item["count"]) for item in summary.get("splits") or []}
        return {key: counts.get(key, 0) for key in ("train", "gap", "validation", "test")}, True
    recorded = overview.get("split")
    if isinstance(recorded, Mapping):
        return {key: int(recorded.get(key) or 0) for key in ("train", "gap", "validation", "test")}, True
    return {key: 0 for key in ("train", "gap", "validation", "test")}, False


def quality(
    overview: Mapping[str, Any],
    classes: list[dict],
    segments: int,
    splits: Mapping[str, int],
    *,
    split_known: bool,
) -> dict:
    """Rule-based checks a user can act on before training."""
    issues: list[dict] = []
    try:
        dataset_spec_from_manifest({"overview": dict(overview)})
    except DatasetSpecError as exc:
        issues.append(_issue("SAMPLE_RATE_MISSING", "error", str(exc), "重新导入时填写 sample_rate_hz"))

    if segments <= 0:
        issues.append(_issue("NO_SEGMENTS", "error", "数据集没有可用的分段记录"))
    if not classes:
        issues.append(_issue("NO_CLASSES", "error", "数据集没有类别标签", "导入时为文件指定标签"))
    if split_known and segments and splits.get("test", 0) == 0:
        issues.append(_issue("NO_TEST_SPLIT", "error", "按当前切分没有测试样本", "增加每类窗口数量，或改用按文件分组切分"))

    files = int(overview.get("file_count") or 0)
    if 0 < files < 2:
        issues.append(
            _issue(
                "SINGLE_SOURCE_FILE",
                "warning",
                "只有一个来源文件，训练与测试来自同一段采集",
                "补充独立来源文件，或接受偏乐观的指标",
            )
        )

    total = sum(entry["segments"] for entry in classes) or segments
    if len(classes) > 1 and total:
        counts = sorted(entry["segments"] for entry in classes)
        smallest, largest = counts[0], counts[-1]
        if smallest and largest / smallest >= IMBALANCE_RATIO:
            issues.append(
                _issue(
                    "CLASS_IMBALANCE",
                    "warning",
                    f"类别不均衡：最多的一类是最少的 {largest / smallest:.1f} 倍",
                    "关注 macro F1 与少数类召回率",
                )
            )
    for entry in classes:
        if 0 < entry["segments"] < MIN_SEGMENTS_PER_CLASS:
            issues.append(
                _issue(
                    "SMALL_CLASS",
                    "warning",
                    f"类别「{entry['name']}」只有 {entry['segments']} 个片段",
                    "增加该类数据，或降低测试集占比",
                )
            )
            break

    window = int(overview.get("window") or 0)
    if window and window < MIN_WINDOW_SAMPLES:
        issues.append(_issue("SHORT_WINDOW", "warning", f"窗口只有 {window} 点，频域分辨率较低", "提高窗口长度"))

    duration = float(overview.get("duration_s") or 0)
    if 0 < duration < SHORT_DURATION_S:
        issues.append(_issue("SHORT_DURATION", "info", f"记录时长约 {duration:.0f} 秒", "时长较短时指标波动较大"))

    for stat in overview.get("channel_stats") or []:
        if abs(float(stat.get("std") or 0)) <= 1e-9:
            issues.append(
                _issue("CONSTANT_CHANNEL", "warning", f"通道「{stat.get('channel')}」几乎没有变化", "检查该通道接线或量程")
            )

    severities = {issue["severity"] for issue in issues}
    return {
        "status": "error" if "error" in severities else "warning" if "warning" in severities else "ok",
        "issues": issues,
    }


def dataset_card(manifest: Mapping[str, Any], *, summary: Mapping[str, Any] | None = None) -> dict:
    """Shape, labels, channels, and quality for one dataset version.

    ``summary`` is the `segment_page` summary (class counts and split totals).
    Without it the card falls back to the manifest and marks splits unknown.
    """
    overview = _overview(manifest)
    recorded = {entry["id"]: entry["name"] for entry in _recorded_classes(overview)}
    if summary is not None:
        # The segment summary has carried both shapes over time: class rows with
        # {"id","name","segments"} and older {"name","count"} rows.
        classes = [
            {
                "id": str(item.get("id") or item.get("name") or "unknown"),
                "name": recorded.get(
                    str(item.get("id") or item.get("name")), str(item.get("name") or item.get("id") or "unknown")
                ),
                "segments": int(item.get("segments", item.get("count", 0)) or 0),
            }
            for item in summary.get("classes") or []
        ]
        segments = int(summary.get("total") or sum(entry["segments"] for entry in classes))
    else:
        classes = _recorded_classes(overview)
        segments = int(overview.get("segment_count") or 0)
    splits, split_known = _split_counts(summary, overview)

    total = sum(entry["segments"] for entry in classes) or segments or 1
    channels = overview.get("channel_details") or [
        {"name": name} if isinstance(name, str) else name for name in overview.get("channels") or []
    ]
    sample_rate = overview.get("sample_rate_hz") or overview.get("sampling_rate")
    return {
        "name": manifest.get("name"),
        "format": manifest.get("format"),
        "shape": {
            "files": int(overview.get("file_count") or manifest.get("file_count") or 0),
            "groups": int(overview.get("group_count") or overview.get("file_count") or manifest.get("file_count") or 0),
            "segments": segments,
            "channels": int(overview.get("channel_count") or len(channels)),
            "window": int(overview.get("window") or 0),
            "sample_rate_hz": float(sample_rate) if sample_rate else None,
            "duration_s": float(overview.get("duration_s") or 0),
        },
        "labels": {
            "task_type": overview.get("task_type") or "single",
            "classes": [
                {
                    "id": entry["id"],
                    "name": entry["name"],
                    "segments": entry["segments"],
                    "share": round(entry["segments"] / total, 4),
                }
                for entry in sorted(classes, key=lambda item: (-item["segments"], item["id"]))
            ],
        },
        "splits": splits,
        "channels": [dict(channel) for channel in channels],
        "quality": quality(overview, classes, segments, splits, split_known=split_known),
    }