import { createElement } from "react";
import type { MutableRefObject } from "react";
import { ChevronLeft } from "lucide-react";
import type { Job, Model, RunInsights, User } from "../../api/client";
import {
  channelRoleLabel,
  featureFamilyLabel,
  jobStatusDescription,
  jobStatusLabel,
} from "../../app/formatters";
import { InsightList } from "../../components/InsightList";
import { Metric } from "../../components/Metric";
import { Notice } from "../../components/Notice";
import { Panel } from "../../components/Panel";
import { ConfusionMatrix } from "../../features/evaluation/ConfusionMatrix";
import { MultiLabelEvaluation } from "../../features/evaluation/MultiLabelEvaluation";

function JobDetail({
  selected,
  job,
  isLoading,
  errorMessage,
  insightsData,
  insightsLoading,
  user,
  registeredModel,
  registerMessage,
  containerRef,
  onClear,
  onRegister,
  onUnregister,
}: {
  selected: string;
  job: Job | null;
  isLoading: boolean;
  errorMessage: string | null;
  insightsData: RunInsights | undefined;
  insightsLoading: boolean;
  user: User;
  registeredModel: Model | undefined;
  registerMessage: string;
  containerRef: MutableRefObject<HTMLDivElement | null>;
  onClear: () => void;
  onRegister: () => void;
  onUnregister: () => void;
}) {
  const result = job?.result;
  const metrics = result?.metrics;
  const isMultilabel = result?.task_type === "multilabel";
  const detailProgress = Math.max(0, Math.min(100, Number(job?.progress) || 0));
  const resultClassNames: string[] = Array.isArray(result?.classes)
    ? result.classes.map(String)
    : [];
  const resultClassIds: string[] = Array.isArray(result?.class_ids)
    ? result.class_ids.map(String)
    : [];
  const duplicateLabels = new Set(
    resultClassNames.filter(
      (label, index) => resultClassNames.indexOf(label) !== index,
    ),
  );
  const classNameOccurrences = new Map<string, number>();
  const classDisplayNames = resultClassNames.map((label, index) => {
    if (!duplicateLabels.has(label)) return label;
    const occurrence = (classNameOccurrences.get(label) ?? 0) + 1;
    classNameOccurrences.set(label, occurrence);
    return `${label} (${occurrence})`;
  });

  return (
    <>
      {selected && isLoading && (
        <div className="detail-stack" ref={containerRef}>
          <Panel
            title="运行详情"
            action={
              <mdui-button variant="text" className="compact" onClick={onClear}>
                {createElement(ChevronLeft, { size: 18, "aria-hidden": true })}
                返回任务列表
              </mdui-button>
            }
          >
            <div className="job-list-state">正在读取运行详情…</div>
          </Panel>
        </div>
      )}
      {selected && Boolean(errorMessage) && (
        <div className="detail-stack" ref={containerRef}>
          <Panel title="运行详情">
            <div className="job-detail-error">
              <div className="job-inline-error">
                {errorMessage ?? "运行详情读取失败"}
              </div>
              <mdui-button variant="text" onClick={onClear}>
                返回任务列表
              </mdui-button>
            </div>
          </Panel>
        </div>
      )}
      {job && (
        <div className="detail-stack" ref={containerRef}>
          <Panel
            title="运行详情"
            action={
              <mdui-button variant="text" className="compact" onClick={onClear}>
                {createElement(ChevronLeft, { size: 18, "aria-hidden": true })}
                返回任务列表
              </mdui-button>
            }
          >
            <div className="metadata-grid">
              <div>
                <b>实验</b>
                <span>{job.config.name ?? job.id}</span>
              </div>
              <div>
                <b>模型</b>
                <span>{result?.model ?? job.config.model_id ?? "—"}</span>
              </div>
              <div>
                <b>数据集</b>
                <span>
                  {result?.dataset ??
                    job.config.dataset_name ??
                    job.config.dataset_id ??
                    "—"}
                </span>
              </div>
              <div>
                <b>任务类型</b>
                <span>
                  {isMultilabel
                    ? `复合故障多标签 · ${result?.labels?.length ?? 0} 个故障`
                    : "单标签分类"}
                </span>
              </div>
              <div>
                <b>状态</b>
                <span>{jobStatusDescription(job)}</span>
              </div>
            </div>
            {["queued", "running"].includes(job.status) && (
              <div className="job-progress">
                {job.status === "running" && (
                  <>
                    <div className="job-progress-meta">
                      <span>训练进度</span>
                      <strong>{detailProgress}%</strong>
                    </div>
                    <div
                      className="job-progress-track"
                      role="progressbar"
                      aria-label="训练进度"
                      aria-valuemin={0}
                      aria-valuemax={100}
                      aria-valuenow={detailProgress}
                    >
                      <span style={{ width: `${detailProgress}%` }} />
                    </div>
                  </>
                )}
                <div className="job-progress-stage">
                  {job.stage?.trim() &&
                  job.stage !== job.status &&
                  job.stage !== jobStatusLabel(job.status)
                    ? job.stage
                    : job.status === "queued"
                      ? "等待训练资源"
                      : "正在处理任务"}
                </div>
              </div>
            )}
            {result && (
              <div className="metadata-grid">
                <div>
                  <b>评估协议</b>
                  <span>{result.split ?? "—"}</span>
                </div>
                <div>
                  <b>特征</b>
                  <span>
                    {featureFamilyLabel(
                      result.feature_spec?.family ?? result.feature_mode,
                    )}{" "}
                    ·{" "}
                    {result.feature_spec?.feature_count ??
                      result.feature_count ??
                      "—"}{" "}
                    维
                  </span>
                </div>
                {result.feature_spec && (
                  <>
                    <div>
                      <b>采样率 / 通道</b>
                      <span>
                        {result.feature_spec.sample_rate_hz ?? "—"} Hz ·{" "}
                        {result.feature_spec.channel_count ?? "—"} 通道
                      </span>
                    </div>
                    <div>
                      <b>通道角色</b>
                      <span>
                        {(result.feature_spec.channel_details ?? [])
                          .map(
                            (channel: any) =>
                              `${channel.name} (${channelRoleLabel(channel.role)})`,
                          )
                          .join("、") || "—"}
                      </span>
                    </div>
                  </>
                )}
                <div>
                  <b>训练 / 验证 / 测试</b>
                  <span>
                    {metrics?.n_train ?? "—"} /{" "}
                    {metrics?.n_validation ?? "—"} /{" "}
                    {metrics?.n_test ?? "—"}
                  </span>
                </div>
                <div>
                  <b>最优参数</b>
                  <span>
                    {result.best_params && Object.keys(result.best_params).length
                      ? JSON.stringify(result.best_params)
                      : "—"}
                  </span>
                </div>
              </div>
            )}
            {job.error && <Notice tone="error">{job.error}</Notice>}
            {job.status === "failed" && !job.error && (
              <Notice tone="error">任务失败，但没有返回错误详情。</Notice>
            )}
            {job.status === "completed" && !result && (
              <Notice tone="info">任务已完成，但没有返回评估结果。</Notice>
            )}
            {job.status === "completed" && result && !metrics && (
              <Notice tone="info">此运行未提供评估指标。</Notice>
            )}
          </Panel>
          {!["queued", "running"].includes(job.status) && (
            <Panel
              title="结果诊断"
              action={
                insightsData?.headline.delta != null ? (
                  <span
                    className={`status ${insightsData.headline.delta >= 0 ? "completed" : "queued"}`}
                  >
                    较上次 {insightsData.headline.delta >= 0 ? "+" : ""}
                    {insightsData.headline.delta.toFixed(2)}
                  </span>
                ) : undefined
              }
            >
              {insightsLoading ? (
                <span className="muted">正在诊断…</span>
              ) : insightsData ? (
                <InsightList issues={insightsData.diagnostics} />
              ) : (
                <span className="muted">诊断暂不可用。</span>
              )}
            </Panel>
          )}
          {metrics && (
            <>
              {isMultilabel ? (
                <MultiLabelEvaluation result={result} metrics={metrics} />
              ) : (
                <>
                  <div className="metric-grid">
                    <Metric label="准确率" value={metrics.accuracy} />
                    <Metric label="Macro F1" value={metrics.macro_f1} />
                    <Metric label="加权 F1" value={metrics.weighted_f1} />
                    <Metric
                      label="交叉验证 Macro F1"
                      value={metrics.cv_macro_f1}
                      emptyLabel="未计算"
                    />
                  </div>
                  <div
                    className={`grid ${
                      (result.classes?.length ?? 0) > 8
                        ? "grid-wide-matrix"
                        : ""
                    }`}
                  >
                    <Panel title="混淆矩阵">
                      {Array.isArray(metrics.confusion_matrix) &&
                      metrics.confusion_matrix.length > 0 ? (
                        <ConfusionMatrix
                          matrix={metrics.confusion_matrix}
                          labels={classDisplayNames}
                          identifiers={resultClassIds}
                        />
                      ) : (
                        <div className="job-list-state">
                          此运行未提供混淆矩阵。
                        </div>
                      )}
                    </Panel>
                    <Panel title="各类别召回率">
                      {Array.isArray(metrics.recall) &&
                      metrics.recall.length > 0 ? (
                        <div className="recall-list">
                          {metrics.recall.map(
                            (value: number, index: number) => (
                              <div className="recall-row" key={index}>
                                <span>
                                  {classDisplayNames[index] ??
                                    `类别 ${index + 1}`}
                                </span>
                                <div className="bar">
                                  <i
                                    style={{
                                      width: `${Math.max(0, Math.min(1, value)) * 100}%`,
                                    }}
                                  />
                                </div>
                                <b>{(value * 100).toFixed(1)}%</b>
                              </div>
                            ),
                          )}
                        </div>
                      ) : (
                        <div className="job-list-state">
                          此运行未提供分类召回率。
                        </div>
                      )}
                    </Panel>
                  </div>
                </>
              )}
              {result.history?.length > 0 && (
                <Panel title="训练过程">
                  <div className="list">
                    {result.history.map((item: any) => {
                      const score =
                        item.validation_macro_f1 ?? item.test_macro_f1;
                      const finite =
                        typeof score === "number" && Number.isFinite(score);
                      return (
                        <div className="row" key={item.epoch}>
                          <span>Epoch {item.epoch}</span>
                          <small>
                            loss {Number(item.train_loss).toFixed(4)} ·{" "}
                            {item.validation_macro_f1 != null
                              ? "验证 F1"
                              : "测试 F1"}{" "}
                            {finite ? score.toFixed(4) : "—"}
                          </small>
                        </div>
                      );
                    })}
                  </div>
                </Panel>
              )}
              {user.role !== "viewer" &&
                (registeredModel ? (
                  <mdui-button variant="outlined" onClick={onUnregister}>
                    {createElement("mdui-icon-cancel", { slot: "icon" })}
                    注销已注册模型
                  </mdui-button>
                ) : (
                  <mdui-button variant="outlined" onClick={onRegister}>
                    {createElement("mdui-icon-check-circle", {
                      slot: "icon",
                    })}
                    注册此模型
                  </mdui-button>
                ))}
              {registerMessage && (
                <Notice
                  tone={
                    registerMessage.includes("失败") ||
                    registerMessage.includes("已经") ||
                    registerMessage.includes("无法")
                      ? "error"
                      : "success"
                  }
                >
                  {registerMessage}
                </Notice>
              )}
            </>
          )}
        </div>
      )}
    </>
  );
}

export { JobDetail };
