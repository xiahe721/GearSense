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
  return (
    <div className="form">
      <div className="review">
        <b>{plan.name}</b>
        <span>数据集：{schema.dataset.name}</span>
        <span>任务：{plan.task.type === "multilabel" ? "复合故障多标签" : "单标签分类"}</span>
        <span>表征：{plan.representation.kind === "scalogram" ? "小波 CWT + CNN" : `${plan.representation.features?.family ?? "manual"} 特征`}</span>
        <span>预处理：{plan.preprocessing.steps.filter((step) => step.enabled).map((step) => step.op).join(" → ") || "无"}</span>
        <span>切分：{plan.split.strategy} · {plan.split.ratios.train}/{plan.split.ratios.gap}/{plan.split.ratios.validation}/{plan.split.ratios.test}</span>
        <span>模型：{plan.model.model_id} · seed {plan.seed}</span>
        {preview && <span>维度：{preview.resolution.dimension} · 窗口：{preview.resolution.window} · 训练/验证/测试：{preview.counts.train}/{preview.counts.validation}/{preview.counts.test}</span>}
      </div>
      {preview?.blockers.map((issue) => <Notice key={issue.code} tone="error">{issue.message}</Notice>)}
      {preview?.warnings.map((issue) => <Notice key={issue.code} tone="info">{issue.message}</Notice>)}
      <mdui-collapse>
        <mdui-collapse-item header="查看完整 plan JSON">
          <pre className="result">{JSON.stringify(plan, null, 2)}</pre>
        </mdui-collapse-item>
      </mdui-collapse>
    </div>
  );
}
