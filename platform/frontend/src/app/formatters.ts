import type { Job } from "../api/client";

const jobStatusLabels: Record<string, string> = {
  queued: "排队中",
  running: "运行中",
  completed: "已完成",
  failed: "失败",
  cancelled: "已取消",
};

export function jobStatusLabel(status: string) {
  return jobStatusLabels[status] ?? status;
}

export function jobStageLabel(job: Pick<Job, "status" | "stage">) {
  const stage = job.stage?.trim();
  return stage && stage !== job.status && stage !== jobStatusLabel(job.status)
    ? stage
    : "";
}

const featureFamilyLabels: Record<string, string> = {
  compact: "旧版 A6 特征（只读）",
  rich: "完整手工特征",
  manual: "完整手工特征",
  compound: "复合故障特征 (MCC5 v2)",
  custom: "自定义特征",
  scalogram: "小波 CWT + CNN",
  wavelet: "小波 CWT + CNN",
};

export function featureFamilyLabel(id?: string) {
  return id ? (featureFamilyLabels[id] ?? id) : "—";
}

export function jobStatusDescription(job: Pick<Job, "status" | "progress">) {
  return job.status === "running" && job.progress > 0
    ? `${jobStatusLabel(job.status)} ${job.progress}%`
    : jobStatusLabel(job.status);
}

export function qualityLabel(status: "ok" | "warning" | "error") {
  return status === "error"
    ? "需要注意"
    : status === "warning"
      ? "有提示"
      : "通过";
}

export function formatMeasure(value: number | null | undefined, digits = 4) {
  return typeof value === "number" && Number.isFinite(value)
    ? value.toFixed(digits)
    : "—";
}

export function percent(value: number | undefined | null) {
  return typeof value === "number" && Number.isFinite(value)
    ? `${(value * 100).toFixed(1)}%`
    : "—";
}
