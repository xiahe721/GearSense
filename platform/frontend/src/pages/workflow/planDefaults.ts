import type { ModelDef, ParamDef, Plan, PlanSchema } from "./planTypes";

export function paramDefaults(param: ParamDef): unknown {
  if (param.default !== undefined) return param.default;
  if (param.type === "bool") return false;
  if (param.type === "edge_list") return [];
  if (param.type === "range") return [param.min ?? 0, param.max ?? 100];
  if (param.type === "select") return param.options?.[0] ?? null;
  if (param.type === "float_or_auto") return "auto";
  return null;
}

export function groupDefaults(schema: PlanSchema, familyId: string) {
  const family = schema.representations.find((item) => item.id === "features")?.families?.find((item) => item.id === familyId);
  return (family?.groups ?? []).map((group) => ({
    id: group.id,
    enabled: true,
    channels: group.channels ?? schema.dataset.channels.map((channel) => channel.index),
    features: [],
    params: Object.fromEntries(group.params.map((param) => [param.id, paramDefaults(param)])),
  }));
}

export function modelDefaults(def: ModelDef | undefined) {
  return Object.fromEntries((def?.params ?? []).map((param) => [param.id, paramDefaults(param)]));
}

export function defaultPlan(schema: PlanSchema, versionId: string): Plan {
  const family = schema.defaults.family;
  const model = schema.models.find((item) => item.id === schema.defaults.model_id) ?? schema.models[0];
  const split = schema.splits.find((item) => item.id === schema.defaults.split_strategy) ?? schema.splits[0];
  return {
    schema_version: 2,
    dataset_version_id: versionId,
    name: `${schema.dataset.name} 训练`,
    dataset_scope: { class_filter: [], group_filter: [], metadata_filter: {} },
    task: { type: schema.defaults.task_type },
    representation: {
      kind: "features",
      features: {
        family,
        channels: schema.dataset.channels.map((channel) => channel.index),
        groups: groupDefaults(schema, family),
        custom: null,
      },
      scalogram: null,
    },
    preprocessing: { steps: [] },
    split: {
      strategy: schema.defaults.split_strategy as Plan["split"]["strategy"],
      ratios: { train: 0.6, gap: 0.1, validation: 0.15, test: 0.15 },
      gap_windows: 0,
      cv_folds: 5,
      seed: 0,
    },
    model: {
      model_id: model?.id ?? "random_forest",
      params: modelDefaults(model),
      search: { mode: "none", budget: 10, metric: "macro_f1", space: {} },
    },
    seed: 0,
  };
}

export function stepsFor(schema: PlanSchema, plan: Plan) {
  const base = [
    { id: "data", label: "数据范围", icon: "filter_alt" },
    { id: "route", label: "任务与表征", icon: "alt_route" },
    { id: "preprocess", label: "预处理", icon: "tune" },
  ];
  if (plan.representation.kind === "scalogram") {
    base.push({ id: "scalogram", label: "时频与网络", icon: "blur_on" });
  } else {
    base.push({ id: "features", label: "特征构建", icon: "grid_on" });
  }
  base.push(
    { id: "split", label: "切分与评估", icon: "call_split" },
    { id: "model", label: "模型参数", icon: "tune" },
    { id: "review", label: "复核提交", icon: "task_alt" },
  );
  return base;
}
