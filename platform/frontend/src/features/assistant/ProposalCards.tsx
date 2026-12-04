import type {
  CustomCodeProposal,
  PlanChange,
  PlanPatchProposal,
  PlanPreview,
  Proposal,
  TrainingPlanProposal,
} from "../../api/client";

const PATH_LABELS: Record<string, string> = {
  "model.model_id": "模型",
  "model.params": "模型参数",
  "model.search": "搜索设置",
  "split.strategy": "切分方式",
  "split.ratios": "切分比例",
  "split.cv_folds": "交叉验证折数",
  "representation.features.family": "特征族",
  "representation.kind": "表征",
  "preprocessing.steps": "预处理链",
  task: "任务类型",
  seed: "随机种子",
};

function labelOf(path: string): string {
  if (PATH_LABELS[path]) return PATH_LABELS[path];
  const parts = path.split(".");
  const head = parts.slice(0, 2).join(".");
  const leaf = parts[parts.length - 1];
  const base = PATH_LABELS[head] ?? PATH_LABELS[parts[0]] ?? path;
  return parts.length > 2 && !PATH_LABELS[path] ? `${base} · ${leaf}` : base;
}

function previewLine(preview?: PlanPreview): string | null {
  if (!preview) return null;
  const counts = preview.counts;
  return `维度 ${preview.dimension} · 训练 ${counts.train} / 验证 ${counts.validation} / 测试 ${counts.test} · 预计 ${preview.estimate?.fit_seconds ?? "?"}s`;
}

const MAX_CHANGES = 8;

function ChangeList({ changes }: { changes: PlanChange[] }) {
  if (!changes.length) return null;
  const shown = changes.slice(0, MAX_CHANGES);
  return (
    <>
    <ul className="assistant-plan-changes">
      {shown.map((change, index) => (
        <li key={`${change.path}-${index}`}>
          <b>{labelOf(change.path)}</b>
          <span>
            {change.from !== undefined && change.from !== null ? (
              <>
                <s>{JSON.stringify(change.from)}</s> → {JSON.stringify(change.to)}
              </>
            ) : (
              JSON.stringify(change.to)
            )}
          </span>
        </li>
      ))}
    </ul>
    {changes.length > shown.length && (
      <small className="muted">另有 {changes.length - shown.length} 处改动</small>
    )}
    </>
  );
}

function ApplyButton({ onClick, label }: { onClick: () => void; label: string }) {
  return (
    <mdui-button variant="tonal" className="compact" onClick={onClick}>
      {label}
    </mdui-button>
  );
}

export function TrainingPlanCard({
  proposal,
  onApply,
  canApply,
}: {
  proposal: TrainingPlanProposal;
  onApply?: (proposal: Proposal) => void;
  canApply: boolean;
}) {
  const plan = proposal.plan;
  const family = plan.representation.features?.family;
  return (
    <div className="assistant-proposal">
      <b>{proposal.source_job_id ? "下一轮配置建议" : "整份训练配置"}</b>
      <dl>
        <div>
          <dt>数据</dt>
          <dd>
            {proposal.dataset.segments} 片段 · {proposal.dataset.classes} 类
          </dd>
        </div>
        <div>
          <dt>任务</dt>
          <dd>{plan.task.type === "multilabel" ? "复合故障多标签" : "单标签分类"}</dd>
        </div>
        <div>
          <dt>表征</dt>
          <dd>
            {plan.representation.kind === "scalogram"
              ? "CWT 尺度图 + CNN"
              : proposal.feature_mode.label}
            {proposal.feature_mode.dimension ? ` · ${proposal.feature_mode.dimension} 维` : ""}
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
        {family === "custom" && (
          <div>
            <dt>自定义特征</dt>
            <dd>{plan.representation.features?.custom?.output_names.join("、")}</dd>
          </div>
        )}
      </dl>
      <ChangeList changes={proposal.changes ?? []} />
      {proposal.notes.length > 0 && (
        <ul className="assistant-plan-notes">
          {proposal.notes.map((note) => (
            <li key={note}>{note}</li>
          ))}
        </ul>
      )}
      {canApply && onApply && (
        <ApplyButton label="替换当前配置" onClick={() => onApply(proposal)} />
      )}
    </div>
  );
}

export function PlanPatchCard({
  proposal,
  onApply,
  canApply,
}: {
  proposal: PlanPatchProposal;
  onApply?: (proposal: Proposal) => void;
  canApply: boolean;
}) {
  return (
    <div className="assistant-proposal">
      <b>配置修改建议</b>
      <ChangeList changes={proposal.changes ?? []} />
      <small className="muted">{previewLine(proposal.preview)}</small>
      {proposal.notes.length > 0 && (
        <ul className="assistant-plan-notes">
          {proposal.notes.map((note) => (
            <li key={note}>{note}</li>
          ))}
        </ul>
      )}
      {canApply && onApply && (
        <ApplyButton label="应用到当前配置" onClick={() => onApply(proposal)} />
      )}
    </div>
  );
}

export function CustomCodeCard({
  proposal,
  onApply,
  canApply,
}: {
  proposal: CustomCodeProposal;
  onApply?: (proposal: Proposal) => void;
  canApply: boolean;
}) {
  const sample = proposal.sample ? JSON.stringify(proposal.sample) : null;
  return (
    <div className="assistant-proposal">
      <b>{proposal.code_kind === "feature" ? "自定义特征代码" : "自定义变换代码"}</b>
      <pre className="result">{proposal.source}</pre>
      {proposal.output_names.length > 0 && (
        <small>输出名：{proposal.output_names.join("、")}</small>
      )}
      {sample && <small>真实窗口样例：{sample}</small>}
      {proposal.origin === "synthetic" && <small>（未取到真实窗口，样例来自合成信号）</small>}
      {(proposal.warnings ?? []).map((warning) => (
        <p key={warning} className="assistant-error">
          {warning}
        </p>
      ))}
      {proposal.notes.map((note) => (
        <p key={note} className="muted">
          {note}
        </p>
      ))}
      {canApply && onApply && (
        <ApplyButton
          label={proposal.code_kind === "feature" ? "应用为自定义特征" : "应用为预处理变换"}
          onClick={() => onApply(proposal)}
        />
      )}
    </div>
  );
}
