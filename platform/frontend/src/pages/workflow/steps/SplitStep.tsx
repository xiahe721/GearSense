import type { Plan, PlanPreview, PlanSchema } from "../planTypes";
import { Notice } from "../../../components/Notice";
import { MduiSelect } from "../../../components/MduiSelect";

export function SplitStep({
  schema,
  plan,
  preview,
  update,
}: {
  schema: PlanSchema;
  plan: Plan;
  preview: PlanPreview | null;
  update: (mutator: (draft: Plan) => void) => void;
}) {
  const split = plan.split;
  const ratios = split.ratios;
  const total = ratios.train + ratios.gap + ratios.validation + ratios.test;
  const selected = schema.splits.find((item) => item.id === split.strategy);
  const disjoint = schema.splits.find((item) => item.id === "file_disjoint");
  return (
    <div className="form">
      {plan.task.type === "multilabel" && disjoint?.available === false && (
        <Notice tone="info">{disjoint.reason}</Notice>
      )}
      {selected?.reason && <Notice tone="info">{selected.reason}</Notice>}
      <MduiSelect
        label="切分策略"
        variant="outlined"
        value={split.strategy}
        onChange={(event) => update((draft) => { draft.split.strategy = (event.target as HTMLInputElement).value as Plan["split"]["strategy"]; })}
      >
        {schema.splits.map((item) => (
          <mdui-menu-item
            key={item.id}
            value={item.id}
            disabled={!item.available || (plan.task.type === "multilabel" && item.id === "random_grouped")}
          >
            {item.label}
          </mdui-menu-item>
        ))}
      </MduiSelect>
      <div className="param-row">
        {(["train", "gap", "validation", "test"] as const).map((key) => (
          <mdui-text-field
            key={key}
            label={key === "train" ? "训练比例" : key === "gap" ? "空隙比例" : key === "validation" ? "验证比例" : "测试比例"}
            type="number"
            variant="outlined"
            value={String(ratios[key])}
            onInput={(event) => update((draft) => {
              const value = Number((event.target as HTMLInputElement).value);
              if (Number.isFinite(value)) draft.split.ratios[key] = value;
            })}
          />
        ))}
      </div>
      {Math.abs(total - 1) > 1e-6 && <Notice tone="error">四个比例之和必须为 1，当前为 {total.toFixed(3)}</Notice>}
      <div className={`param-row ${plan.representation.kind === "scalogram" ? "" : "three"}`}>
        <mdui-text-field label="空隙窗口数（覆盖比例）" type="number" variant="outlined" value={String(split.gap_windows)} onInput={(event) => update((draft) => { draft.split.gap_windows = Number((event.target as HTMLInputElement).value); })} />
        {plan.representation.kind !== "scalogram" && (
          <mdui-text-field label="交叉验证折数" type="number" variant="outlined" value={String(split.cv_folds)} onInput={(event) => update((draft) => { draft.split.cv_folds = Number((event.target as HTMLInputElement).value); })} />
        )}
        <mdui-text-field label="随机种子" type="number" variant="outlined" value={String(split.seed)} onInput={(event) => update((draft) => { draft.split.seed = Number((event.target as HTMLInputElement).value); })} />
      </div>
      {plan.representation.kind === "scalogram" ? (
        <Notice tone="info">CNN 尺度图路线不做交叉验证；验证集只用于早停和最佳轮次选择。</Notice>
      ) : (
        <Notice tone="info">切分以来源文件/分组为单位：同一个文件不会同时出现在训练和测试中。混标签文件也不会被拆到两个 split。</Notice>
      )}
      {preview && (
        <div className="table-scroll">
          <table>
            <thead><tr><th>类别</th><th>训练</th><th>空隙</th><th>验证</th><th>测试</th></tr></thead>
            <tbody>
              {preview.counts.per_class.map((item) => (
                <tr key={item.id}><td>{item.name}</td><td>{item.train}</td><td>{item.gap}</td><td>{item.validation}</td><td>{item.test}</td></tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
