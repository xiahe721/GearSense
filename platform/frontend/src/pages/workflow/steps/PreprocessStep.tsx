import { useState } from "react";
import type { Plan, PlanSchema, PreprocessOp } from "../planTypes";
import { ParamField } from "../controls/ParamField";
import { CodeField } from "../controls/CodeField";
import { useAssistantAsk } from "../../../features/assistant/store";
import { MduiSwitch } from "../controls/MduiSwitch";
import { MduiSelect } from "../../../components/MduiSelect";
import { Notice } from "../../../components/Notice";
import { SignalChart } from "../../datasets/SignalChart";
import { previewPreprocessing } from "../api";

function defaults(def: PlanSchema["preprocessing_ops"][number] | undefined): Record<string, unknown> {
  return Object.fromEntries((def?.params ?? []).map((param) => [param.id, param.default]));
}

export function PreprocessStep({
  schema,
  plan,
  update,
}: {
  schema: PlanSchema;
  plan: Plan;
  update: (mutator: (draft: Plan) => void) => void;
}) {
  const [preview, setPreview] = useState<{ original: number[]; processed: number[]; steps: string[] } | null>(null);
  const [message, setMessage] = useState("");
  const ask = useAssistantAsk();
  const steps = plan.preprocessing.steps;

  function add(opId: string) {
    const def = schema.preprocessing_ops.find((item) => item.id === opId);
    if (!def) return;
    const op: PreprocessOp = {
      op: opId,
      enabled: opId !== "trim",
      scope: opId === "trim" ? "file" : "window",
      channels: "all",
      selected_channels: [],
      params: defaults(def),
      custom: opId === "custom" ? { language: "python", api_version: 1, source: "", sha256: null } : null,
    };
    update((draft) => {
      if (opId === "trim") draft.preprocessing.steps.unshift(op);
      else if (opId === "normalize") draft.preprocessing.steps.push(op);
      else draft.preprocessing.steps.splice(Math.max(draft.preprocessing.steps.length - 1, 0), 0, op);
    });
  }

  return (
    <div className="form">
      <div className="inline-controls">
        <mdui-dropdown>
          <mdui-button slot="trigger" variant="outlined">
            <mdui-icon name="add" slot="icon" />
            添加处理步骤
          </mdui-button>
          <mdui-menu>
            {schema.preprocessing_ops.map((op) => (
              <mdui-menu-item key={op.id} onClick={() => add(op.id)}>{op.label}</mdui-menu-item>
            ))}
          </mdui-menu>
        </mdui-dropdown>
        {steps.some((step) => step.op === "trim" && step.enabled) && (
          <mdui-button
            variant="outlined"
            onClick={() => {
              const index = steps.findIndex((step) => step.op === "trim" && step.enabled);
              const file = schema.dataset.first_file;
              if (index < 0 || !file) return;
              setMessage("正在分析启动段…");
              previewPreprocessing(schema.dataset.version_id, { file, start: 0, length: 8192, channel: 0, chain: [] })
                .then((result) => {
                  const values = result.original;
                  const tail = values.slice(Math.floor(values.length * 0.8));
                  const mean = tail.reduce((sum, value) => sum + value, 0) / Math.max(tail.length, 1);
                  const dev = tail.map((value) => Math.abs(value - mean));
                  dev.sort((a, b) => a - b);
                  const mad = dev[Math.floor(dev.length / 2)] || 0;
                  const threshold = 3 * mad;
                  let run = 0;
                  const hold = Math.max(1, Math.floor(result.sample_rate_hz * 0.5));
                  let detected = 0;
                  for (let position = 0; position < values.length; position += 1) {
                    run = Math.abs(values[position] - mean) <= threshold ? run + 1 : 0;
                    if (run >= hold) { detected = position - Math.floor(hold / 2); break; }
                  }
                  update((draft) => {
                    draft.preprocessing.steps[index].params.mode = "auto_settle";
                    draft.preprocessing.steps[index].params.seconds = Math.max(0, Math.round(detected / result.sample_rate_hz * 100) / 100);
                  });
                  setMessage(detected ? `检测到启动段约 ${(detected / result.sample_rate_hz).toFixed(2)} 秒，可在参数中覆盖` : "未检测到明显启动段，保持 0 秒");
                })
                .catch((error) => setMessage(error instanceof Error ? error.message : "检测失败"));
            }}
          >
            检测启动段
          </mdui-button>
        )}
        {steps.length > 0 && (
          <mdui-button
            variant="tonal"
            onClick={() => {
              const chain = plan.preprocessing.steps.filter((step) => step.enabled && step.op !== "trim");
              const file = schema.dataset.first_file;
              if (!file) return;
              setMessage("正在生成预览…");
              previewPreprocessing(schema.dataset.version_id, { file, start: 0, length: 4096, channel: 0, chain })
                .then((result) => {
                  setPreview(result);
                  setMessage(`已处理 ${result.length} 点；步骤：${result.steps.join(" → ") || "无"}`);
                })
                .catch((error) => setMessage(error instanceof Error ? error.message : "预览失败"));
            }}
          >
            查看处理前后
          </mdui-button>
        )}
      </div>

      {steps.length === 0 ? (
        <Notice tone="info">当前没有预处理，训练使用原始窗口。启动段裁剪默认关闭，可在“添加处理步骤”里选择后主动检测。</Notice>
      ) : (
        <div className="preprocess-list">
          {steps.map((step, index) => {
            const def = schema.preprocessing_ops.find((item) => item.id === step.op);
            return (
              <mdui-card variant="outlined" className="preprocess-card" key={`${step.op}-${index}`}>
                <div className="preprocess-head">
                  <b>{index + 1}. {def?.label ?? step.op}</b>
                  <div className="inline-controls">
                    <MduiSwitch checked={step.enabled} aria-label="启用该步骤" onCheckedChange={(checked) => update((draft) => { draft.preprocessing.steps[index].enabled = checked; })} />
                    <span className="muted">启用</span>
                    <mdui-button-icon aria-label="上移" onClick={() => update((draft) => {
                      if (index > 0) [draft.preprocessing.steps[index - 1], draft.preprocessing.steps[index]] = [draft.preprocessing.steps[index], draft.preprocessing.steps[index - 1]];
                    })}><mdui-icon name="arrow_upward" /></mdui-button-icon>
                    <mdui-button-icon aria-label="下移" onClick={() => update((draft) => {
                      if (index < draft.preprocessing.steps.length - 1) [draft.preprocessing.steps[index + 1], draft.preprocessing.steps[index]] = [draft.preprocessing.steps[index], draft.preprocessing.steps[index + 1]];
                    })}><mdui-icon name="arrow_downward" /></mdui-button-icon>
                    <mdui-button variant="text" onClick={() => update((draft) => { draft.preprocessing.steps.splice(index, 1); })}>删除</mdui-button>
                  </div>
                </div>
                <div className="preprocess-editor">
                  <div className="preprocess-params">
                  <MduiSelect
                    label="作用通道"
                    variant="outlined"
                    value={step.channels}
                    onChange={(event) => update((draft) => { draft.preprocessing.steps[index].channels = (event.target as HTMLInputElement).value as PreprocessOp["channels"]; })}
                  >
                    <mdui-menu-item value="all">全部通道</mdui-menu-item>
                    <mdui-menu-item value="analysis">仅振动/分析通道</mdui-menu-item>
                    <mdui-menu-item value="selected">指定通道</mdui-menu-item>
                  </MduiSelect>
                  {(def?.params ?? []).map((param) => (
                    <ParamField
                      key={param.id}
                      param={param}
                      value={step.params[param.id]}
                      onChange={(value) => update((draft) => { draft.preprocessing.steps[index].params[param.id] = value; })}
                    />
                  ))}
                  {step.custom && (
                    <div className="preprocess-code">
                    <CodeField
                      value={step.custom.source}
                      placeholder="def transform(x, fs, meta):\n    return x - np.mean(x, axis=0)"
                      onChange={(value) => update((draft) => {
                        if (draft.preprocessing.steps[index].custom) draft.preprocessing.steps[index].custom!.source = value;
                      })}
                    />
                    <mdui-button
                      variant="text"
                      onClick={() =>
                        ask("写一个自定义预处理变换 transform(x, fs, meta)，保持形状不变；先用真实窗口校验，再给我可应用的提案。")
                      }
                    >
                      让助手写
                    </mdui-button>
                    </div>
                  )}
                  </div>
                </div>
              </mdui-card>
            );
          })}
        </div>
      )}
      {message && <Notice tone="info">{message}</Notice>}
      {preview && (
        <div className="grid">
          <div className="signal-preview"><b>原始</b><SignalChart points={preview.original.map((value, index) => ({ x: index, y: value }))} xLabel="样本" /></div>
          <div className="signal-preview"><b>处理后</b><SignalChart points={preview.processed.map((value, index) => ({ x: index, y: value }))} xLabel="样本" /></div>
        </div>
      )}
    </div>
  );
}
