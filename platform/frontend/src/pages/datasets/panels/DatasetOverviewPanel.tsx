import { createElement } from "react";
import type { Dataset } from "../../../api/client";
import { Panel } from "../../../components/Panel";
import { Stat } from "../../../components/Stat";

export function DatasetOverviewPanel({
  dataset,
  overview,
  classCount,
  channelCount,
  splitText,
  canTrain,
  onTrain,
}: {
  dataset: Dataset;
  overview: Record<string, any>;
  classCount: number;
  channelCount: number;
  splitText: string;
  canTrain: boolean;
  onTrain: () => void;
}) {
  return (
    <Panel
      title="数据集概览"
      action={<span className="status completed">{dataset.status}</span>}
    >
      <div className="detail-stats">
        <Stat label="片段数" value={overview.segment_count ?? "未提供"} />
        <Stat
          label="文件数"
          value={overview.file_count ?? dataset.manifest.file_count ?? 0}
        />
        <Stat
          label="采样率"
          value={
            (overview.sample_rate_hz ?? overview.sampling_rate) != null
              ? `${overview.sample_rate_hz ?? overview.sampling_rate} Hz`
              : "未提供"
          }
        />
        <Stat label="窗口" value={overview.window ?? "未提供"} />
        <Stat label="类别" value={classCount || "未提供"} />
        <Stat
          label="通道"
          value={overview.channel_count ?? (channelCount || "未提供")}
        />
      </div>
      <div className="metadata-grid">
        <div>
          <b>来源</b>
          <span>{dataset.source_type}</span>
        </div>
        <div>
          <b>格式</b>
          <span>{dataset.manifest.format ?? "directory"}</span>
        </div>
        <div>
          <b>校验</b>
          <span>{dataset.manifest.validation?.status ?? dataset.status}</span>
        </div>
        <div>
          <b>切分</b>
          <span>{splitText}</span>
        </div>
        <div>
          <b>数据时长</b>
          <span>
            {overview.duration_s != null &&
            Number.isFinite(Number(overview.duration_s))
              ? `${Number(overview.duration_s).toLocaleString()} s`
              : "未提供"}
          </span>
        </div>
        <div>
          <b>分组数</b>
          <span>{overview.group_count ?? "未提供"}</span>
        </div>
        <div>
          <b>训练任务类型</b>
          <span>
            {overview.task_type === "multilabel"
              ? `复合故障多标签 · ${overview.atomic_labels?.length ?? 0} 个故障`
              : "单故障分类"}
          </span>
        </div>
      </div>
      {canTrain && (
        <div className="dataset-actions">
          <span className="muted">
            当前类别、工作条件和元数据筛选将带入训练配置。
          </span>
          <mdui-button variant="filled" onClick={onTrain}>
            {createElement("mdui-icon-auto-awesome", { slot: "icon" })}
            使用此组合配置训练
          </mdui-button>
        </div>
      )}
    </Panel>
  );
}
