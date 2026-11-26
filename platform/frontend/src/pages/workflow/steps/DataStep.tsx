import type { Plan, PlanSchema } from "../planTypes";
import { MultiValueFilter } from "../../datasets/MultiValueFilter";

export function DataStep({
  schema,
  plan,
  update,
}: {
  schema: PlanSchema;
  plan: Plan;
  update: (mutator: (draft: Plan) => void) => void;
}) {
  const scope = plan.dataset_scope;
  return (
    <div className="form">
      <div className="dataset-summary">
        <b>{schema.dataset.name}</b>
        <span>{schema.dataset.file_count} 文件 · {schema.dataset.class_count} 类 · {schema.dataset.window} 点窗口</span>
        <span>采样率 {schema.dataset.sample_rate_hz} Hz · 分析带宽 {schema.dataset.band_limit_hz} Hz</span>
      </div>
      <div className="eda-filters">
        <div className="plan-filter">
          <span>类别</span>
          <MultiValueFilter
            label="类别"
            showLabel={false}
            options={schema.dataset.classes.map((item) => item.id)}
            values={scope.class_filter}
            onChange={(values) => update((draft) => { draft.dataset_scope.class_filter = values; })}
          />
        </div>
        <div className="plan-filter">
          <span>工作条件 / 分组</span>
          <MultiValueFilter
            label="工作条件 / 分组"
            showLabel={false}
            options={schema.dataset.groups}
            values={scope.group_filter}
            onChange={(values) => update((draft) => { draft.dataset_scope.group_filter = values; })}
          />
        </div>
        {Object.entries(schema.dataset.metadata_facets).map(([key, values]) => (
          <label className="plan-filter" key={key}>
            <span>{schema.dataset.metadata_labels?.[key] ?? key}</span>
            <select
              value={scope.metadata_filter[key] ?? ""}
              onChange={(event) =>
                update((draft) => {
                  const next = event.target.value;
                  if (next) draft.dataset_scope.metadata_filter[key] = next;
                  else delete draft.dataset_scope.metadata_filter[key];
                })
              }
            >
              <option value="">全部</option>
              {values.map((value) => <option key={value} value={value}>{value}</option>)}
            </select>
          </label>
        ))}
      </div>
      <p className="muted">不选择表示使用全部数据。右侧摘要会实时显示筛选后的训练/验证/测试窗口数。</p>
    </div>
  );
}
