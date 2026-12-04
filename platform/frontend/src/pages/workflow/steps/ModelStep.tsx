import { useState } from "react";
import type { Plan, PlanSchema } from "../planTypes";
import { modelDefaults } from "../planDefaults";
import { ParamField } from "../controls/ParamField";
import { MduiSegmented } from "../controls/MduiSegmented";
import { MduiSwitch } from "../controls/MduiSwitch";
import { Notice } from "../../../components/Notice";
import { MduiSelect } from "../../../components/MduiSelect";
import type { PlanPreview } from "../planTypes";
import { useAssistantAsk } from "../../../features/assistant/store";

function allowedModels(plan: Plan): string[] {
  if (plan.representation.kind === "scalogram") return ["cnn_wavelet"];
  if (plan.task.type === "multilabel") return ["random_forest", "extra_trees", "svm", "auto"];
  return ["random_forest", "svm_rbf", "knn", "logistic", "histgb"];
}

export function ModelStep({
  schema,
  plan,
  preview,
  update,
}: {
  schema: PlanSchema;
  plan: Plan;
  preview?: PlanPreview | null;
  update: (mutator: (draft: Plan) => void) => void;
}) {
  const ask = useAssistantAsk();
  const allowed = allowedModels(plan);
  const modelDefs = Array.from(
    new Map(schema.models.filter((item) => allowed.includes(item.id)).map((item) => [item.id, item])).values(),
  );
  const model = modelDefs.find((item) => item.id === plan.model.model_id);
  const [spaceText, setSpaceText] = useState(JSON.stringify(plan.model.search.space ?? {}, null, 2));
  return (
    <div className="form">
      <MduiSelect
        label="模型"
        variant="outlined"
        value={plan.model.model_id}
        onChange={(event) => {
          const next = (event.target as HTMLInputElement).value;
          const def = schema.models.find((item) => item.id === next);
          update((draft) => {
            draft.model.model_id = next;
            draft.model.params = modelDefaults(def);
            draft.model.search.space = {};
          });
          setSpaceText("{}");
        }}
      >
        {modelDefs.map((item) => (
          <mdui-menu-item key={item.id} value={item.id}>{item.label}</mdui-menu-item>
        ))}
      </MduiSelect>

      <div className="param-row auto">
        {(model?.params ?? []).map((param) => (
          <ParamField
            key={param.id}
            param={param}
            value={plan.model.params[param.id]}
            onChange={(value) => update((draft) => { draft.model.params[param.id] = value; })}
          />
        ))}
      </div>

      {plan.task.type === "multilabel" && (
        <MduiSwitch
          checked={Boolean(plan.model.params.tune_thresholds ?? true)}
          onCheckedChange={(checked) => update((draft) => {
            draft.model.params.tune_thresholds = checked;
          })}
        >
          在验证集上选择逐标签阈值
        </MduiSwitch>
      )}

      <label className="native-field"><span>超参数搜索</span></label>
      <MduiSegmented value={plan.model.search.mode} onChange={(value) => update((draft) => { draft.model.search.mode = value as Plan["model"]["search"]["mode"]; })}>
        <mdui-segmented-button value="none">不搜索</mdui-segmented-button>
        <mdui-segmented-button value="grid">网格搜索</mdui-segmented-button>
        <mdui-segmented-button value="random">随机搜索</mdui-segmented-button>
      </MduiSegmented>
      {plan.model.search.mode !== "none" && (
        <>
          <mdui-text-field
            label="搜索预算（拟合次数）"
            type="number"
            variant="outlined"
            value={String(plan.model.search.budget)}
            onInput={(event) => update((draft) => { draft.model.search.budget = Number((event.target as HTMLInputElement).value); })}
          />
          <mdui-select
            label="评分指标"
            variant="outlined"
            value={plan.model.search.metric}
            onChange={(event) => update((draft) => { draft.model.search.metric = (event.target as HTMLInputElement).value as Plan["model"]["search"]["metric"]; })}
          >
            <mdui-menu-item value="macro_f1">Macro F1</mdui-menu-item>
            <mdui-menu-item value="accuracy">Accuracy</mdui-menu-item>
            <mdui-menu-item value="weighted_f1">Weighted F1</mdui-menu-item>
          </mdui-select>
          <mdui-text-field
            label="搜索空间 JSON"
            variant="outlined"
            rows={6}
            value={spaceText}
            onInput={(event) => {
              const text = (event.target as HTMLInputElement).value;
              setSpaceText(text);
              try {
                const parsed = JSON.parse(text);
                if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
                  update((draft) => { draft.model.search.space = parsed; });
                }
              } catch {
                // keep local text; preview will reject an invalid space
              }
            }}
          />
          <div className="inline-controls">
            <mdui-button
              variant="text"
              onClick={() =>
                ask(`帮 ${plan.model.model_id} 写一个搜索空间：只选该模型可调参数，预算不超过 12，先看 plan_schema，再给我一个 patch 提案。`)
              }
            >
              让助手写搜索空间
            </mdui-button>
            {preview?.estimate && (
              <span className="muted">
                预计拟合 {preview.estimate.search_fits} 次 · 约 {preview.estimate.fit_seconds}s
              </span>
            )}
          </div>
          <Notice tone="info">搜索会增加拟合次数和耗时；预算已在上面显示，提交时不会再次确认。</Notice>
        </>
      )}
    </div>
  );
}
