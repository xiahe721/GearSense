"""Deterministic insight about one training run.

Normalizes the three result shapes (single-label, multi-label, CNN) into one
card: headline metric, per-class recall, the most frequent confusions, and a
short list of diagnostics. Everything is derived from the stored job record, so
it can be recomputed at any time and compared with an earlier run.
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping

LOW_MACRO_F1 = 0.5
CV_GAP = 0.2
VALIDATION_GAP = 0.15
SMALL_TEST_SET = 20
MAX_CONFUSIONS = 3


def _task_type(config: Mapping[str, Any], result: Mapping[str, Any]) -> str:
    if result.get("task_type") == "multilabel":
        return "multilabel"
    plan_task = str((((config.get("plan") or {}).get("task") or {}).get("type")) or "")
    configured = plan_task or str(config.get("task_type") or "")
    return "multilabel" if configured.lower() == "multilabel" else "single"


def _is_multilabel(config: Mapping[str, Any], result: Mapping[str, Any]) -> bool:
    return _task_type(config, result) == "multilabel"


def _per_class(task: str, result: Mapping[str, Any], metrics: Mapping[str, Any]) -> list[dict]:
    if task == "multilabel":
        return [
            {
                "id": str(item.get("label")),
                "name": str(item.get("name") or item.get("label")),
                "recall": float(item.get("recall") or 0),
                "precision": float(item.get("precision") or 0),
                "f1": float(item.get("f1") or 0),
                "support": int(item.get("support") or 0),
            }
            for item in metrics.get("per_label") or []
        ]
    identifiers = [str(value) for value in result.get("class_ids") or []]
    names = [str(value) for value in result.get("classes") or []]
    recalls = [float(value) for value in metrics.get("recall") or []]
    if not recalls and isinstance(metrics.get("confusion_matrix"), list):
        matrix = metrics.get("confusion_matrix") or []
        recalls = [
            float(row[index]) / max(float(sum(row)), 1.0)
            for index, row in enumerate(matrix)
            if isinstance(row, list) and index < len(row)
        ]
    return [
        {"id": identifier, "name": names[index] if index < len(names) else identifier, "recall": recalls[index]}
        for index, identifier in enumerate(identifiers)
        if index < len(recalls)
    ]


def _confusions(result: Mapping[str, Any], metrics: Mapping[str, Any]) -> list[dict]:
    """Most frequent off-diagonal cells of the confusion matrix."""
    matrix = metrics.get("confusion_matrix")
    if not isinstance(matrix, list) or not matrix:
        return []
    names = [str(value) for value in result.get("classes") or []]
    pairs = []
    for row_index, row in enumerate(matrix):
        for column_index, count in enumerate(row):
            if row_index != column_index and count:
                pairs.append(
                    {
                        "expected": names[row_index] if row_index < len(names) else str(row_index),
                        "predicted": names[column_index] if column_index < len(names) else str(column_index),
                        "count": int(count),
                    }
                )
    pairs.sort(key=lambda item: (-item["count"], item["expected"], item["predicted"]))
    return pairs[:MAX_CONFUSIONS]


def _issue(code: str, severity: str, message: str, hint: str | None = None) -> dict:
    return {"code": code, "severity": severity, "message": message, "hint": hint}


def _diagnostics(
    job,
    task: str,
    metrics: Mapping[str, Any],
    per_class: list[dict],
    confusion: list[dict],
) -> list[dict]:
    issues: list[dict] = []
    if job.status == "failed":
        return [_issue("RUN_FAILED", "error", job.error or "任务失败，但没有返回错误详情")]
    if job.status != "completed":
        return issues

    macro_f1 = metrics.get("macro_f1")
    if macro_f1 is not None:
        value = float(macro_f1)
        if value < LOW_MACRO_F1:
            issues.append(
                _issue(
                    "LOW_MACRO_F1",
                    "warning" if value >= 0.3 else "error",
                    f"Macro F1 只有 {value:.2f}",
                    "检查标签质量与特征模式，或改用自动优化路线",
                )
            )
    missed = [item["name"] for item in per_class if float(item.get("recall") or 0) <= 0]
    if missed:
        issues.append(
            _issue(
                "CLASS_NOT_RECALLED",
                "warning",
                f"{'、'.join(missed[:3])} 从未被正确识别",
                "确认这些类别的样本是否也出现在训练集",
            )
        )
    if confusion:
        top = confusion[0]
        issues.append(
            _issue(
                "TOP_CONFUSION",
                "info",
                f"最常见的误判：{top['expected']} → {top['predicted']}（{top['count']} 次）",
                "对比两类信号特征，或增加区分度更高的通道",
            )
        )
    if task == "single":
        cv = metrics.get("cv_macro_f1")
        if cv is not None and macro_f1 is not None and float(cv) - float(macro_f1) > CV_GAP:
            issues.append(
                _issue(
                    "CV_TEST_GAP",
                    "warning",
                    f"交叉验证 {float(cv):.2f} 明显高于测试集 {float(macro_f1):.2f}",
                    "可能过拟合或训练/测试分布不同",
                )
            )
    else:
        validation = (metrics.get("validation") or {}).get("macro_f1")
        if validation is not None and macro_f1 is not None and float(validation) - float(macro_f1) > VALIDATION_GAP:
            issues.append(
                _issue(
                    "VALIDATION_TEST_GAP",
                    "warning",
                    f"验证集 {float(validation):.2f} 明显高于测试集 {float(macro_f1):.2f}",
                    "测试集可能更难，或阈值在验证集上调得过紧",
                )
            )
    test_size = metrics.get("n_test")
    if test_size is not None and int(test_size) < SMALL_TEST_SET:
        issues.append(
            _issue("SMALL_TEST_SET", "info", f"测试集只有 {int(test_size)} 个片段", "指标波动较大，建议增加数据")
        )
    return issues


def _status(issues: Iterable[dict]) -> str:
    severities = {issue["severity"] for issue in issues}
    if "error" in severities:
        return "error"
    return "warning" if "warning" in severities else "ok"


def run_card(job, baseline=None) -> dict:
    """Summarize a job and, when given, compare it with an earlier run."""
    config = dict(job.config or {})
    result = dict(job.result or {})
    metrics = dict(result.get("metrics") or {})
    task = "multilabel" if _is_multilabel(config, result) else "single"
    per_class = _per_class(task, result, metrics)
    confusion = _confusions(result, metrics)
    issues = _diagnostics(job, task, metrics, per_class, confusion)
    macro_f1 = metrics.get("macro_f1")

    comparison = None
    if baseline is not None and macro_f1 is not None:
        baseline_metrics = dict((baseline.result or {}).get("metrics") or {})
        baseline_value = baseline_metrics.get("macro_f1")
        if baseline_value is not None:
            comparison = {
                "job_id": baseline.id,
                "name": (baseline.config or {}).get("name"),
                "metric": "macro_f1",
                "value": float(baseline_value),
                "delta": round(float(macro_f1) - float(baseline_value), 4),
            }

    return {
        "job_id": job.id,
        "status": job.status,
        "task_type": task,
        "route": result.get("route"),
        "dataset": result.get("dataset") or config.get("dataset_name") or config.get("dataset_id"),
        "model": result.get("model") or config.get("model_id") or ((config.get("plan") or {}).get("model") or {}).get("model_id"),
        "plan": {
            "feature_mode": result.get("feature_mode") or config.get("feature_mode") or (((config.get("plan") or {}).get("representation") or {}).get("features") or {}).get("family"),
            "feature_count": result.get("feature_count"),
            "channels": len(result.get("channels") or config.get("channels") or []),
            "preprocessing": config.get("preprocessing") or [step.get("op") for step in ((config.get("plan") or {}).get("preprocessing") or {}).get("steps") or [] if step.get("enabled", True)],
            "split": result.get("split"),
        },
        "headline": {
            "label": "Macro F1",
            "value": float(macro_f1) if macro_f1 is not None else None,
            "baseline": comparison["value"] if comparison else None,
            "delta": comparison["delta"] if comparison else None,
        },
        "metrics": {
            key: metrics.get(key)
            for key in ("accuracy", "macro_f1", "weighted_f1", "cv_macro_f1", "exact_match", "micro_f1", "n_train", "n_test")
            if metrics.get(key) is not None
        },
        "per_class": per_class,
        "confusions": confusion,
        "diagnostics": issues,
        "quality": {"status": _status(issues), "issues": issues},
    }