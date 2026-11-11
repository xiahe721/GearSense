"""Turn one run's diagnostics into a small, explainable set of next steps.

The rules are deterministic and only choose between options the dataset already
supports; the assistant explains them and can override a knob, but it cannot
invent a configuration. Every action names the field it changes, why, and which
diagnostic triggered it.
"""

from __future__ import annotations

from typing import Any, Mapping

LOW_MACRO_F1 = 0.6
CV_GAP = 0.2
MODEL_ROTATION = ("random_forest", "histgb", "svm_rbf")


def _available(items: list[dict]) -> dict[str, dict]:
    return {item["id"]: item for item in items if item.get("available")}


def recommend(
    card: Mapping[str, Any],
    capabilities: Mapping[str, Any],
    config: Mapping[str, Any],
) -> list[dict]:
    """Ordered actions: the first is the one we would try next."""
    metrics = card.get("metrics") or {}
    macro_f1 = metrics.get("macro_f1")
    task = str(config.get("task_type") or card.get("task_type") or "single")
    feature_mode = config.get("feature_mode") or "compact"
    actions: list[dict] = []

    if task == "multilabel":
        if macro_f1 is not None and float(macro_f1) < LOW_MACRO_F1 and config.get("multi_model") != "auto":
            actions.append(
                {
                    "code": "COMPARE_MULTILABEL_MODELS",
                    "field": "multi_model",
                    "value": "auto",
                    "reason": f"Macro F1 只有 {float(macro_f1):.2f}，让自动优化比较通道、模型与阈值",
                }
            )
    else:
        models = _available(capabilities.get("models") or [])
        if macro_f1 is not None and float(macro_f1) < LOW_MACRO_F1:
            current = str(config.get("model_id") or "random_forest")
            if current in MODEL_ROTATION:
                index = MODEL_ROTATION.index(current)
                candidate = MODEL_ROTATION[(index + 1) % len(MODEL_ROTATION)]
            else:
                candidate = "histgb"
            if candidate in models:
                actions.append(
                    {
                        "code": "TRY_OTHER_MODEL",
                        "field": "model_id",
                        "value": candidate,
                        "reason": f"{models[candidate]['label']} 是另一族模型，适合和当前结果做对照（Macro F1 {float(macro_f1):.2f}）",
                    }
                )

    cv = metrics.get("cv_macro_f1")
    splits = _available(capabilities.get("split_strategies") or [])
    if (
        cv is not None
        and macro_f1 is not None
        and float(cv) - float(macro_f1) > CV_GAP
        and str(config.get("split_strategy") or "file_temporal") == "file_temporal"
        and "random_grouped" in splits
    ):
        actions.append(
            {
                "code": "HOLD_OUT_FILES",
                "field": "split_strategy",
                "value": "random_grouped",
                "reason": f"交叉验证 {float(cv):.2f} 明显高于测试集 {float(macro_f1):.2f}，改用按文件分组切分才能验证泛化",
            }
        )

    missed = [item for item in card.get("per_class") or [] if float(item.get("recall") or 0) <= 0]
    modes = _available(capabilities.get("feature_modes") or [])
    if missed and feature_mode == "compact" and "rich" in modes:
        names = "、".join(item["name"] for item in missed[:2])
        actions.append(
            {
                "code": "WIDER_FEATURES",
                "field": "feature_mode",
                "value": "rich",
                "reason": f"{names} 从未被识别，完整手工特征维度更高，先用特征区分这些类别",
            }
        )

    return actions


def apply_actions(config: Mapping[str, Any], actions: list[dict]) -> dict:
    """Copy of the config with each action applied."""
    updated = dict(config)
    for action in actions:
        updated[action["field"]] = action["value"]
    return updated