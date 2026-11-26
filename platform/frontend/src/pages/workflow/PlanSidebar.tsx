import { createElement } from "react";
import type { Plan, PlanPreview, PlanSchema } from "./planTypes";

export type WizardStep = { id: string; label: string; icon: string };

export function PlanSidebar({
  schema,
  plan,
  preview,
  steps,
  active,
  onSelect,
}: {
  schema: PlanSchema;
  plan: Plan;
  preview: PlanPreview | null;
  steps: WizardStep[];
  active: string;
  onSelect: (id: string) => void;
}) {
  const counts = preview?.counts;
  const blocked = preview?.blockers ?? [];
  const warnings = preview?.warnings ?? [];
  return (
    <aside className="plan-sidebar" aria-label="训练步骤与实时摘要">
      <div className="plan-steps">
      <mdui-card variant="outlined">
        <div className="plan-sidebar-head"><b>训练步骤</b><small>可任意跳转</small></div>
        <mdui-list>
          {steps.map((step) => (
            <mdui-list-item
              key={step.id}
              active={active === step.id}
              onClick={() => onSelect(step.id)}
              icon={step.icon}
              description={active === step.id ? "当前步骤" : "点击编辑"}
            >
              {step.label}
            </mdui-list-item>
          ))}
        </mdui-list>
      </mdui-card>
      </div>

      <div className="plan-summary">
      <mdui-card variant="filled">
        <div className="plan-sidebar-head"><b>实时摘要</b><small>{schema.dataset.name}</small></div>
        <mdui-list>
          <mdui-list-item nonclickable description="路线">
            {plan.representation.kind === "scalogram"
              ? "小波 CWT + CNN"
              : schema.representations
                  .find((item) => item.id === "features")
                  ?.families?.find((item) => item.id === plan.representation.features?.family)?.label ?? "手工特征"}
          </mdui-list-item>
          <mdui-list-item nonclickable description="维度 / 窗口">
            {preview ? `${preview.resolution.dimension} 维 · ${preview.resolution.window} 点` : "计算中…"}
          </mdui-list-item>
          <mdui-list-item nonclickable description="训练 / 验证 / 测试">
            {counts ? `${counts.train} / ${counts.validation} / ${counts.test}` : "—"}
          </mdui-list-item>
          <mdui-list-item nonclickable description="模型">
            {plan.representation.kind === "scalogram"
              ? "CNN"
              : schema.models.find((model) => model.id === plan.model.model_id)?.label ?? plan.model.model_id}
          </mdui-list-item>
          <mdui-list-item nonclickable description="预计拟合">
            {preview ? `${preview.estimate.fit_seconds} 秒 · ${preview.estimate.search_fits} 次` : "—"}
          </mdui-list-item>
        </mdui-list>
        {(blocked.length > 0 || warnings.length > 0) && <mdui-divider />}
        {(blocked.length > 0 || warnings.length > 0) && (
          <div className="plan-issues">
            {blocked.map((issue) => (
              <button type="button" className="plan-issue error" key={issue.code} onClick={() => issue.step && onSelect(issue.step)}>
                <mdui-icon name="error" aria-hidden />
                <span>{issue.message}</span>
              </button>
            ))}
            {warnings.map((issue) => (
              <button type="button" className="plan-issue warning" key={issue.code} onClick={() => issue.step && onSelect(issue.step)}>
                <mdui-icon name="warning" aria-hidden />
                <span>{issue.message}</span>
              </button>
            ))}
          </div>
        )}
      </mdui-card>
      </div>
    </aside>
  );
}
