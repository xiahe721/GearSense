import { createElement, useState } from "react";
import type { FormEvent } from "react";
import { useQuery } from "@tanstack/react-query";
import { request } from "../../api/client";
import type { Model } from "../../api/client";
import { featureFamilyLabel, percent, versionLabel } from "../../app/formatters";
import { MduiSelect } from "../../components/MduiSelect";
import { Notice } from "../../components/Notice";
import { Panel } from "../../components/Panel";

function scoreValues(parsed: Record<string, any>) {
  if (Array.isArray(parsed.scores)) return parsed.scores as number[];
  const rows: number[][] = Array.isArray(parsed.window_scores) ? parsed.window_scores : [];
  return (parsed.class_names ?? []).map((_: string, index: number) =>
    rows.length
      ? rows.reduce((sum, row) => sum + Number(row[index] ?? 0), 0) / rows.length
      : 0,
  );
}

function PredictPage() {
  const models = useQuery({
    queryKey: ["models"],
    queryFn: () => request<Model[]>("/api/v1/models"),
  });
  const [model, setModel] = useState("");
  const [input, setInput] = useState("");
  const [result, setResult] = useState("");
  const [parsed, setParsed] = useState<Record<string, any> | null>(null);
  const selectedModel = models.data?.find((item) => item.id === model);
  const featureSpec = selectedModel?.metadata?.feature_spec;
  const isMultilabelModel = selectedModel?.metadata?.task_type === "multilabel";
  const scores = parsed ? scoreValues(parsed) : [];
  async function submit(e: FormEvent) {
    e.preventDefault();
    try {
      const response = await request<Record<string, any>>(
        "/api/v1/predictions",
        {
          method: "POST",
          body: JSON.stringify({
            model_id: model,
            values: JSON.parse(input),
          }),
        },
      );
      setParsed(response);
      setResult(JSON.stringify(response, null, 2));
    } catch (err) {
      setParsed(null);
      setResult(err instanceof Error ? err.message : "推理失败");
    }
  }
  return (
    <section className="page">
      <div className="heading">
        <div>
          <h2>在线预测</h2>
        </div>
      </div>
      <div className="grid">
        <Panel title="输入信号">
          <form className="form" onSubmit={submit}>
            <MduiSelect
              label="模型"
              variant="outlined"
              value={model}
              onChange={(e) => setModel((e.target as HTMLInputElement).value)}
              required
            >
              <mdui-menu-item value="">请选择</mdui-menu-item>
              {models.data?.map((item) => (
                <mdui-menu-item value={item.id} key={item.id}>
                  {item.name} {versionLabel(item.version)}
                  {item.metadata?.task_type === "multilabel"
                    ? " · 复合故障"
                    : ""}
                </mdui-menu-item>
              ))}
            </MduiSelect>
            {featureSpec && (
              <div className="dataset-summary">
                <span>
                  特征路线 {featureFamilyLabel(featureSpec.family)} ·{" "}
                  {featureSpec.feature_count} 维
                </span>
                <span>
                  采样率 {featureSpec.sample_rate_hz} Hz · 要求{" "}
                  {featureSpec.channel_count} 个通道
                </span>
                <span>
                  预处理{" "}
                  {selectedModel?.metadata?.plan?.preprocessing?.steps
                    ?.filter((step: any) => step.enabled)
                    ?.map((step: any) => step.op)
                    ?.join(" → ") || "无"}
                </span>
                {isMultilabelModel && (
                  <span>
                    复合故障多标签 ·{" "}
                    {selectedModel?.metadata?.labels?.length ?? 0} 个故障 · 窗口{" "}
                    {featureSpec.window ?? "—"} 点
                  </span>
                )}
              </div>
            )}
            <mdui-text-field
              label="信号矩阵 JSON"
              variant="outlined"
              value={input}
              onInput={(e) => setInput((e.target as HTMLInputElement).value)}
              rows={10}
              placeholder={
                isMultilabelModel
                  ? "粘贴至少一个完整窗口的连续信号矩阵，例如 2048 行 × 8 列；系统按模型窗口切分并汇总逐窗口标签。"
                  : "[[0,0,0,0,0,0,0,0], ...]"
              }
              required
            />
            <mdui-button variant="filled" type="submit">
              {createElement("mdui-icon-play-arrow", { slot: "icon" })}
              运行预测
            </mdui-button>
          </form>
        </Panel>
        <Panel title="预测结果">
          {parsed?.task_type === "multilabel" ? (
            <div className="prediction-result">
              <div className="dataset-summary">
                <span>
                  分析 {parsed.windows} 个窗口 · 使用{" "}
                  {parsed.rows_used?.toLocaleString?.() ?? "—"} 行 · 窗口{" "}
                  {parsed.window_length} 点
                </span>
                <span>
                  文件检出比例阈值 {Number(parsed.window_ratio).toFixed(2)} ·
                  至少 {(Number(parsed.window_ratio) * 100).toFixed(0)}%
                  的窗口命中才判为文件级检出
                </span>
              </div>
              <div className="prediction-tags">
                {parsed.detected?.some(Boolean) ? (
                  parsed.label_names?.map((name: string, index: number) =>
                    parsed.detected[index] ? (
                      <span className="status completed" key={name}>
                        {name}
                      </span>
                    ) : null,
                  )
                ) : (
                  <Notice tone="info">
                    没有故障达到文件级检出比例；请查看下方逐故障得分。
                  </Notice>
                )}
              </div>
              <div className="table-scroll">
                <table>
                  <thead>
                    <tr>
                      <th>故障</th>
                      <th>平均得分</th>
                      <th>逐标签阈值</th>
                      <th>窗口检出比例</th>
                      <th>文件级结果</th>
                    </tr>
                  </thead>
                  <tbody>
                    {(parsed.label_names ?? []).map(
                      (name: string, index: number) => (
                        <tr key={name}>
                          <td>{name}</td>
                          <td>{percent(parsed.scores?.[index])}</td>
                          <td>
                            {Number(parsed.thresholds?.[index] ?? 0.5).toFixed(
                              2,
                            )}
                          </td>
                          <td>{percent(parsed.detection_ratio?.[index])}</td>
                          <td>
                            {parsed.detected?.[index] ? "检出" : "未检出"}
                          </td>
                        </tr>
                      ),
                    )}
                  </tbody>
                </table>
              </div>
              <details>
                <summary>逐窗口标签（最多前 200 个窗口）</summary>
                <div className="table-scroll">
                  <table>
                    <thead>
                      <tr>
                        <th>窗口</th>
                        <th>标签</th>
                      </tr>
                    </thead>
                    <tbody>
                      {(parsed.window_labels ?? []).map(
                        (labels: string[], index: number) => (
                          <tr key={index}>
                            <td>{index + 1}</td>
                            <td>
                              {labels.length ? labels.join("、") : "正常"}
                            </td>
                          </tr>
                        ),
                      )}
                    </tbody>
                  </table>
                </div>
              </details>
              <details>
                <summary>完整 JSON</summary>
                <pre className="result">{result}</pre>
              </details>
            </div>
          ) : parsed ? (
            <div className="prediction-result">
              <div className="prediction-verdict">
                <span>预测类别</span>
                <strong>
                  {parsed.class_names?.[parsed.prediction?.[0] ?? 0] ??
                    parsed.prediction?.[0] ??
                    "—"}
                </strong>
              </div>
              <div className="dataset-summary">
                <span>分析 {parsed.windows} 个窗口 · 使用 {parsed.rows_used?.toLocaleString?.() ?? "—"} 行 · 窗口 {parsed.window_length} 点</span>
                <span>输入形状 {parsed.input_shape?.join(" × ") ?? "—"}</span>
              </div>
              <div className="score-list">
                {(parsed.class_names ?? []).map((name: string, index: number) => (
                  <div className="score-row" key={name}>
                    <span>{name}</span>
                    <div className="score-track"><i style={{ width: `${Math.max(0, Math.min(1, Number(scores[index] ?? 0))) * 100}%` }} /></div>
                    <small>{percent(scores[index])}</small>
                  </div>
                ))}
              </div>
              <details>
                <summary>逐窗口标签（最多前 200 个窗口）</summary>
                <div className="table-scroll">
                  <table>
                    <thead><tr><th>窗口</th><th>标签</th></tr></thead>
                    <tbody>
                      {(parsed.window_labels ?? []).map((labels: string[], index: number) => (
                        <tr key={index}><td>{index + 1}</td><td>{labels.join("、") || "正常"}</td></tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </details>
              <details>
                <summary>完整 JSON</summary>
                <pre className="result">{result}</pre>
              </details>
            </div>
          ) : (
            <Notice tone="info">选择模型并粘贴信号矩阵后运行预测。</Notice>
          )}
        </Panel>
      </div>
    </section>
  );
}

export { PredictPage };
