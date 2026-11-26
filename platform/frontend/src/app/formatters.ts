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

const channelRoleLabels: Record<string, string> = {
  vibration: "振动",
  speed: "转速",
  torque: "扭矩",
  current: "电流",
  temperature: "温度",
  signal: "信号",
};

export function channelRoleLabel(role?: string) {
  return role ? (channelRoleLabels[role] ?? role) : "";
}

export function featureFamilyLabel(id?: string) {
  return id ? (featureFamilyLabels[id] ?? id) : "—";
}

const datasetStatusLabels: Record<string, string> = {
  validated: "已验证",
  registered: "已登记",
  importing: "导入中",
  failed: "导入失败",
};

export function datasetStatusLabel(status: string) {
  return datasetStatusLabels[status] ?? jobStatusLabel(status);
}

const sourceTypeLabels: Record<string, string> = {
  mounted_path: "挂载目录",
  browser_upload: "浏览器上传",
  legacy_local: "内置数据",
  directory: "目录",
};

export function sourceTypeLabel(source?: string) {
  return source ? (sourceTypeLabels[source] ?? source) : "—";
}

const roleLabels: Record<string, string> = {
  admin: "管理员",
  researcher: "研究员",
  viewer: "只读",
};

export function roleLabel(role?: string) {
  return role ? (roleLabels[role] ?? role) : "—";
}

const optionLabels: Record<string, string> = {
  sqrt: "平方根",
  log2: "log2",
  balanced: "平衡",
  balanced_subsample: "子样本平衡",
  scale: "自动",
  uniform: "均匀",
  distance: "距离",
  cosine: "余弦",
  step: "阶梯",
  ptwt: "ptwt（PyTorch/GPU）",
  pywt: "PyWavelets（CPU）",
  auto: "自动（GPU 优先）",
  none: "无",
  manual: "手动",
  auto_settle: "自动检测",
  constant: "常数",
  linear: "线性",
  poly: "多项式",
  rolling_mean: "滑动均值",
  sigma: "Sigma",
  percentile: "百分位",
  absolute: "绝对值",
  zscore: "Z-score",
  robust: "稳健",
  minmax: "Min-Max",
  window: "窗口",
  file: "文件",
};

export function optionLabel(value: unknown) {
  if (value == null || value === "") return "默认";
  return optionLabels[String(value)] ?? String(value);
}

const metadataLabels: Record<string, string> = {
  condition: "工况",
  load_nm: "负载 (N·m)",
  speed_rpm: "转速 (rpm)",
  severity: "严重度",
  subset: "子集",
  cond: "条件",
};

export function metadataLabel(key: string) {
  return metadataLabels[key] ?? key;
}

const splitLabels: Record<string, string> = {
  train: "训练",
  gap: "间隔",
  validation: "验证",
  test: "测试",
};

export function splitLabel(value: string) {
  return splitLabels[value] ?? value;
}

export function dateTimeLabel(value?: string | null) {
  if (!value) return "—";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return "—";
  return new Intl.DateTimeFormat("zh-CN", {
    year: "numeric",
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
  }).format(date);
}

export function versionLabel(version?: string) {
  const value = (version ?? "").trim();
  if (!value) return "—";
  return value.startsWith("v") || value.startsWith("V") ? value : `v${value}`;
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
