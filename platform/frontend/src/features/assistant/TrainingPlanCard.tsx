import type { Proposal, TrainingPlanProposal } from "../../api/client";

const CHANGE_LABELS: Record<string, string> = {
  model_id: "模型",
  multi_model: "多标签模型",
  feature_mode: "特征模式",
  split_strategy: "切分方式",
};

function TrainingPlanCard({
  proposal,
  onApply,
  canApply,
}: {
  proposal: TrainingPlanProposal;
  onApply?: (proposal: Proposal) => void;
  canApply: boolean;
}) {
  const plan = proposal.plan;
  const changes = proposal.changes ?? [];
  return (
    <div className="assistant-proposal">
      <b>{proposal.source_job_id ? "下一轮配置建议" : "训练配置建议"}</b>
      <dl>
        <div>
          <dt>数据</dt>
          <dd>
            {proposal.dataset.segments} 片段 · {proposal.dataset.classes} 类
          </dd>
        </div>
        <div>
          <dt>任务</dt>
          <dd>
            {plan.task_type === "multilabel" ? "复合故障多标签" : "单标签分类"}
          </dd>
        </div>
        <div>
          <dt>特征</dt>
          <dd>
            {proposal.feature_mode.label}
            {proposal.feature_mode.dimension
              ? ` · ${proposal.feature_mode.dimension} 维`
              : ""}
          </dd>
        </div>
        <div>
          <dt>模型</dt>
          <dd>{proposal.model.label}</dd>
        </div>
        <div>
          <dt>切分</dt>
          <dd>{proposal.split.label}</dd>
        </div>
      </dl>
      {changes.length > 0 && (
        <ul className="assistant-plan-changes">
          {changes.map((change) => (
            <li key={change.code}>
              <b>{CHANGE_LABELS[change.field] ?? change.field}</b>
              <span>→ {change.value}</span>
              <small>{change.reason}</small>
            </li>
          ))}
        </ul>
      )}
      {proposal.notes.length > 0 && (
        <ul className="assistant-plan-notes">
          {proposal.notes.map((note) => (
            <li key={note}>{note}</li>
          ))}
        </ul>
      )}
      {canApply && (
        <mdui-button
          variant="tonal"
          className="compact"
          onClick={() => onApply?.(proposal)}
        >
          应用到训练表单
        </mdui-button>
      )}
    </div>
  );
}

export { TrainingPlanCard };
