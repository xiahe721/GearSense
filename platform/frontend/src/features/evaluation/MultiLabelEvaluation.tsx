import { Notice } from "../../components/Notice";
import { Panel } from "../../components/Panel";
import { Metric } from "../../components/Metric";
import { percent } from "../../app/formatters";

function MultiLabelEvaluation({
  result,
  metrics,
}: {
  result: Record<string, any>;
  metrics: Record<string, any>;
}) {
  const labels: any[] = Array.isArray(metrics.per_label)
    ? metrics.per_label
    : [];
  const candidates: any[] = Array.isArray(result.candidate_models)
    ? [...result.candidate_models].sort(
        (a, b) => Number(b.validation_macro_f1) - Number(a.validation_macro_f1),
      )
    : [];
  return (
    <>
      <div className="metric-grid">
        <Metric label="标签完全匹配" value={metrics.exact_match} />
        <Metric label="Macro F1" value={metrics.macro_f1} />
        <Metric label="Micro F1" value={metrics.micro_f1} />
        <Metric label="Hamming Loss" value={metrics.hamming_loss} />
        <Metric label="验证集 Macro F1" value={metrics.validation_macro_f1} />
        <Metric label="默认阈值 Macro F1" value={metrics.default_macro_f1} />
      </div>
      <Panel title="各故障标签（测试集）">
        <div className="table-scroll">
          <table>
            <thead>
              <tr>
                <th>故障</th>
                <th>阈值</th>
                <th>精确率</th>
                <th>召回率</th>
                <th>F1</th>
                <th>实际正例</th>
                <th>预测正例</th>
                <th>TP</th>
                <th>FP</th>
                <th>FN</th>
                <th>TN</th>
              </tr>
            </thead>
            <tbody>
              {labels.map((item) => (
                <tr key={item.label}>
                  <td>{item.name ?? item.label}</td>
                  <td>{Number(item.threshold).toFixed(2)}</td>
                  <td>{percent(item.precision)}</td>
                  <td>{percent(item.recall)}</td>
                  <td>{percent(item.f1)}</td>
                  <td>{item.support}</td>
                  <td>{item.predicted}</td>
                  <td>{item.tp}</td>
                  <td>{item.fp}</td>
                  <td>{item.fn}</td>
                  <td>{item.tn}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Panel>
      {result.model_id === "auto" && candidates.length > 0 && (
        <Panel title="自动优化候选（按验证集 Macro F1 排序）">
          <div className="table-scroll">
            <table>
              <thead>
                <tr>
                  <th>通道方案</th>
                  <th>模型</th>
                  <th>默认阈值验证 F1</th>
                  <th>逐标签阈值验证 F1</th>
                </tr>
              </thead>
              <tbody>
                {candidates.map((item, index) => (
                  <tr key={`${item.channel_set}-${item.model}-${index}`}>
                    <td>{item.channel_set}</td>
                    <td>{item.model_name ?? item.model}</td>
                    <td>{percent(item.validation_macro_f1_default)}</td>
                    <td>{percent(item.validation_macro_f1)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Panel>
      )}
      <Notice>
        评估协议：{result.split ?? "—"}
        。逐标签阈值只在验证集选择，测试集不参与选择；窗口级标签
        {result.labels?.length ? `（${result.labels.length} 个故障）` : ""}
        仍需用未参与训练的独立采集文件复核，
        不能把同一来源文件的分时结果当作独立设备准确率。
      </Notice>
    </>
  );
}

export { MultiLabelEvaluation };
