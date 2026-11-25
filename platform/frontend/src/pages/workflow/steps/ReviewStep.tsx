import { createElement, useState } from "react";
import type { Plan, PlanPreview, PlanSchema } from "../planTypes";
import { Notice } from "../../../components/Notice";

export function ReviewStep({
  schema,
  plan,
  preview,
}: {
  schema: PlanSchema;
  plan: Plan;
  preview: PlanPreview | null;
}) {
  const [showJson, setShowJson] = useState(false);
  const family = schema.representations
    .find((item) => item.id === "features")
    ?.families?.find((item) => item.id === plan.representation.features?.family);
  const split = schema.splits.find((item) => item.id === plan.split.strategy);
  const model = schema.models.find((item) => item.id === plan.model.model_id);
  const preprocessing = plan.preprocessing.steps
    .filter((step) => step.enabled)
    .map((step) => schema.preprocessing_ops.find((item) => item.id === step.op)?.label ?? step.op)
    .join(" → ");
  return (
    <div className="form">
      <div className="review">
        <b>{plan.name}</b>
        <span>数据集：{schema.dataset.name}</span>
        <span>任务：{plan.task.type === "multilabel" ? "复合故障多标签" : "单标签分类"}</span>
        <span>表征：{plan.representation.kind === "scalogram" ? "小波 CWT + CNN" : family?.label ?? "手工特征"}</span>
        <span>预处理：{preprocessing || "无"}</span>
        <span>切分：{split?.label ?? plan.split.strategy} · 训练/空隙/验证/测试 {plan.split.ratios.train}/{plan.split.ratios.gap}/{plan.split.ratios.validation}/{plan.split.ratios.test}</span>
        <span>模型：{model?.label ?? plan.model.model_id} · seed {plan.seed}</span>
        {preview && <span>维度：{preview.resolution.dimension} · 窗口：{preview.resolution.window} · 训练/验证/测试：{preview.counts.train}/{preview.counts.validation}/{preview.counts.test}</span>}
      </div>
      {preview?.blockers.map((issue) => <Notice key={issue.code} tone="error">{issue.message}</Notice>)}
      {preview?.warnings.map((issue) => <Notice key={issue.code} tone="info">{issue.message}</Notice>)}
      <mdui-button variant="text" onClick={() => setShowJson((value) => !value)}>
        {createElement("mdui-icon-data-object", { slot: "icon" })}
        {showJson ? "收起完整 plan JSON" : "查看完整 plan JSON"}
      </mdui-button>
      {showJson && <pre className="result review-json">{JSON.stringify(plan, null, 2)}</pre>}
    </div>
  );
}
