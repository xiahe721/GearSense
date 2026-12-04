export type User = {
  id: string;
  username: string;
  role: string;
  is_active: boolean;
  created_at?: string;
};
export type Dataset = {
  id: string;
  dataset_id: string;
  version: string;
  name: string;
  source_uri: string;
  source_type: string;
  status: string;
  owner_id: string;
  created_at: string;
  manifest: Record<string, any>;
};
export type Job = {
  id: string;
  kind: string;
  status: string;
  progress: number;
  stage: string;
  config: Record<string, any>;
  result: Record<string, any> | null;
  error: string | null;
  cancel_requested: boolean;
  owner_id?: string;
  created_at: string;
  updated_at: string;
};
export type Model = {
  id: string;
  name: string;
  version: string;
  job_id: string;
  artifact_uri: string;
  metadata: Record<string, any>;
  is_active: boolean;
  created_at: string;
  owner_id?: string;
};
const API = import.meta.env.VITE_API_URL ?? "";
export const uploadMetadataSchema = z.object({
  dataset_id: z.string().min(1).max(120),
  version: z.string().min(1).max(64),
  name: z.string().min(1).max(255),
});

export function token() {
  return localStorage.getItem("gearsense_token");
}
let unauthorizedHandler: (() => void) | null = null;

/** Register what to do when the API rejects the current session. */
export function onUnauthorized(handler: (() => void) | null) {
  unauthorizedHandler = handler;
}

export function clearSession() {
  localStorage.removeItem("gearsense_token");
  localStorage.removeItem("gearsense_user");
}

export async function request<T>(
  path: string,
  init: RequestInit = {},
): Promise<T> {
  const headers = new Headers(init.headers);
  if (!(init.body instanceof FormData))
    headers.set("Content-Type", "application/json");
  const access = token();
  if (access) headers.set("Authorization", `Bearer ${access}`);
  const response = await fetch(
    /^[a-z][a-z\d+.-]*:\/\//i.test(path) ? path : `${API}${path}`,
    { ...init, headers },
  );
  if (!response.ok) {
    if (response.status === 401) {
      clearSession();
      unauthorizedHandler?.();
    }
    throw new Error(
      (await response.json().catch(() => ({}))).detail ||
        `请求失败 (${response.status})`,
    );
  }
  return response.json();
}
export async function currentUser() {
  return request<User>("/api/v1/auth/me");
}

export async function signIn(username: string, password: string) {
  const result = await request<{ access_token: string; user: User }>(
    "/api/v1/auth/login",
    { method: "POST", body: JSON.stringify({ username, password }) },
  );
  localStorage.setItem("gearsense_token", result.access_token);
  localStorage.setItem("gearsense_user", JSON.stringify(result.user));
  return result.user;
}
export async function createUpload(filename: string) {
  return request<{
    upload_id: string;
    upload_url: string;
    upload_mode: string;
  }>(
    `/api/v1/datasets/upload-sessions?filename=${encodeURIComponent(filename)}`,
    { method: "POST" },
  );
}
export async function uploadFile(uploadUrl: string, file: File) {
  if (/^[a-z][a-z\d+.-]*:\/\//i.test(uploadUrl)) {
    const response = await fetch(uploadUrl, {
      method: "PUT",
      body: file,
      headers: { "Content-Type": file.type || "application/octet-stream" },
    });
    if (!response.ok) throw new Error(`上传失败 (${response.status})`);
    return response;
  }
  const body = new FormData();
  body.append("file", file);
  return request(uploadUrl, { method: "PUT", body });
}
export type DatasetProbe = {
  upload_id: string;
  root: string;
  file_count: number;
  supported_suffixes: string[];
  tree: Array<{ path: string; type: "file" | "directory"; size_bytes: number; supported: boolean | null }>;
  tree_file_count: number;
  hints: Array<{ id: string; name: string; confidence: number; sample_rate_hz?: number; channels?: string[]; fault_tokens?: string[] }>;
  files: Array<{
    file: string;
    kind: string;
    size_bytes: number;
    rows?: number;
    columns?: string[];
    numeric_columns?: string[];
    preview?: string[][];
    shape?: number[];
    error?: string;
    suggested_label?: string;
    suggested_labels?: string[];
    suggested_metadata?: Record<string, string>;
  }>;
};
export async function probeUpload(uploadId: string) {
  return request<DatasetProbe>(`/api/v1/datasets/upload-sessions/${uploadId}/probe`, { method: "POST" });
}
export type DatasetPreview = {
  overview: Record<string, any>;
  head: Array<Record<string, string>>;
  signal_stats: Array<{ channel: string; role: string; unit: string; mean: number; std: number; min: number; max: number }>;
};
export type DatasetSegment = {
  id: string;
  file: string;
  class: string;
  label: string;
  group: string;
  split: string;
  start: number;
  length: number;
  sample_rate_hz: number;
  metadata: Record<string, string>;
};
export type DatasetSegments = {
  rows: DatasetSegment[];
  total: number;
  columns: string[];
  facets: { classes: string[]; groups: string[]; splits: string[] };
  metadata_facets: Record<string, string[]>;
  summary: { classes: Array<{ name: string; count: number }>; splits: Array<{ name: string; count: number }> };
  files: Array<{ file: string; segments: number; classes: string[]; groups: string[] }>;
};
export type DatasetSourceFiles = {
  files: Array<{ file: string; format: string; size_bytes: number }>;
  file?: string;
  kind?: "table" | "array" | "json";
  columns?: string[];
  rows?: Array<Array<string | number | null>>;
  total?: number;
  size_bytes?: number;
  shape?: number[];
  dtype?: string;
  text?: string;
  truncated?: boolean;
};
export type SignalPreview = {
  file: string;
  channel: number;
  start: number;
  length: number;
  sample_rate_hz: number;
  summary: { mean: number; std: number; min: number; max: number; rms: number; kurtosis: number; skewness: number; crest_factor: number; p95_abs: number; valid_samples: number; non_finite_samples: number };
  values: Array<number | null>;
  times_s: number[];
  spectrum: Array<{ frequency_hz?: number; frequency_per_sample?: number; amplitude: number }>;
  histogram: Array<{ value: number; count: number; lower: number; upper: number }>;
  frequency_unit: string;
};
export type FeatureGroupOption = { id: string; label: string };
export type FeatureOption = {
  id: string;
  label: string;
  groups: FeatureGroupOption[];
  dimension: number | null;
  available: boolean;
  reason: string | null;
};
export type DatasetFeatureOptions = {
  options: FeatureOption[];
  sample_rate_hz: number;
  band_limit_hz: number;
  channel_count: number;
  channels: Array<{ index: number; name: string; role: string; unit: string; source_column: string; label: string }>;
};
export type Insight = {
  code: string;
  severity: "error" | "warning" | "info";
  message: string;
  hint: string | null;
};
export type DatasetInsights = {
  dataset_version_id: string;
  name: string | null;
  format: string | null;
  shape: {
    files: number;
    groups: number;
    segments: number;
    channels: number;
    window: number;
    sample_rate_hz: number | null;
    duration_s: number;
  };
  labels: {
    task_type: string;
    classes: Array<{ id: string; name: string; segments: number; share: number }>;
  };
  splits: { train: number; gap: number; validation: number; test: number };
  channels: Array<{ name?: string; role?: string; unit?: string }>;
  quality: { status: "ok" | "warning" | "error"; issues: Insight[] };
};
export type RunInsights = {
  job_id: string;
  status: string;
  task_type: "single" | "multilabel";
  route: string | null;
  dataset: string | null;
  model: string | null;
  plan: {
    feature_mode: string | null;
    feature_count: number | null;
    channels: number;
    preprocessing: string | null;
    split: string | null;
  };
  headline: { label: string; value: number | null; baseline: number | null; delta: number | null };
  metrics: Record<string, number>;
  per_class: Array<{ id: string; name: string; recall: number; support?: number }>;
  confusions: Array<{ expected: string; predicted: string; count: number }>;
  diagnostics: Insight[];
  quality: { status: "ok" | "warning" | "error"; issues: Insight[] };
};
export async function datasetInsights(versionId: string) {
  return request<DatasetInsights>(`/api/v1/datasets/${versionId}/insights`);
}
export async function jobInsights(jobId: string) {
  return request<RunInsights>(`/api/v1/jobs/${jobId}/insights`);
}
export type AssistantConfigView = {
  enabled: boolean;
  source: "database" | "environment" | "none";
  provider: string;
  model: string;
  base_url: string | null;
  api_key_set: boolean;
  api_key_label: string | null;
  updated_at: string | null;
  providers: string[];
};
export type AssistantConfigPayload = {
  provider: string;
  model: string;
  base_url?: string | null;
  api_key?: string;
  label?: string | null;
};
export function assistantConfig() {
  return request<AssistantConfigView>("/api/v1/admin/assistant");
}
export function saveAssistantConfig(payload: AssistantConfigPayload) {
  return request<AssistantConfigView>("/api/v1/admin/assistant", {
    method: "PUT",
    body: JSON.stringify(payload),
  });
}
export function clearAssistantKey() {
  return request<AssistantConfigView>("/api/v1/admin/assistant/key", { method: "DELETE" });
}
export function verifyAssistant() {
  return request<{ ok: boolean; message: string }>("/api/v1/admin/assistant/verify", { method: "POST" });
}
export type AssistantStatus = { enabled: boolean; model: string | null; source: string; offline: boolean };
export type ImportProposal = {
  kind: "import_mapping";
  upload_id: string;
  mapping: {
    channel_columns: string[];
    sample_rate_hz: number;
    window_length: number;
    hop_length: number;
    task_type: string;
    label_column?: string | null;
    channel_metadata?: Record<string, { role?: string }>;
  };
  file_labels: Record<string, string>;
  channel_roles: Record<string, string>;
  preview: {
    segments: number | null;
    files: number | null;
    channels: number | null;
    classes: Array<{ id: string; name: string; segments: number }>;
    window: number | null;
    sample_rate_hz: number | null;
    duration_s: number | null;
    sampled: boolean;
  };
  notes: string[];
};
export type PlanV2 = {
  schema_version: 2;
  dataset_version_id: string;
  name: string;
  dataset_scope: {
    class_filter: string[];
    group_filter: string[];
    metadata_filter: Record<string, string>;
  };
  task: { type: "single" | "multilabel" };
  representation: {
    kind: "features" | "scalogram";
    features?: {
      family: "manual" | "compound" | "custom";
      channels: number[];
      groups: Array<{
        id: string;
        enabled: boolean;
        channels: number[];
        features: string[];
        params: Record<string, unknown>;
      }>;
      custom?: {
        language: "python";
        api_version: 1;
        source: string;
        output_names: string[];
        sha256: string | null;
      } | null;
    } | null;
    scalogram?: {
      channels: number[];
      wavelet: string;
      n_scales: number;
      f_lo_hz: number;
      f_hi_hz: number | null;
      t_bins: number;
    } | null;
  };
  preprocessing: {
    steps: Array<{
      op: string;
      enabled: boolean;
      scope: string;
      channels: string;
      selected_channels: number[];
      params: Record<string, unknown>;
      custom?: {
        language: "python";
        api_version: 1;
        source: string;
        sha256: string | null;
      } | null;
    }>;
  };
  split: {
    strategy: string;
    ratios: Record<string, number>;
    gap_windows: number;
    cv_folds: number;
    seed: number;
  };
  model: {
    model_id: string;
    params: Record<string, unknown>;
    search: {
      mode: "none" | "grid" | "random";
      budget: number;
      metric: string;
      space: Record<string, unknown[]>;
    };
  };
  seed: number;
};

export type PlanIssue = {
  code: string;
  severity: "warning" | "error";
  step: string;
  message: string;
  hint?: string | null;
};

export type PlanPreview = {
  route: string;
  dimension: number;
  window: number;
  counts: {
    train: number;
    validation: number;
    test: number;
    gap: number;
    files: number;
    groups: number;
  };
  warnings: PlanIssue[];
  blockers: PlanIssue[];
  estimate: { fit_seconds: number; search_fits: number; dimension: number; windows: number };
  [key: string]: unknown;
};

export type PlanChange = {
  path: string;
  from?: unknown;
  to?: unknown;
};

export type TrainingPlanProposal = {
  kind: "training_plan";
  base_rev?: string | null;
  source_job_id?: string;
  name?: string;
  dataset: { version_id: string; segments: number; files: number; classes: number };
  plan: PlanV2;
  route: string;
  feature_mode: { id: string; label: string; dimension: number | null };
  model: { id: string; label: string };
  split: { id: string; label: string };
  changes?: PlanChange[];
  requirements?: string[];
  notes: string[];
  blocked: string[];
};

export type CustomCodeProposal = {
  kind: "custom_code";
  target: string;
  base_rev?: string | null;
  code_kind: "feature" | "transform";
  source: string;
  output_names: string[];
  sample?: Record<string, number> | null;
  shape?: number[] | null;
  origin?: string | null;
  warnings?: string[];
  notes: string[];
};

export type PlanPatchProposal = {
  kind: "plan_patch";
  target?: string;
  base_rev?: string | null;
  patch: Array<{ path: string; value: unknown }>;
  changes: PlanChange[];
  plan: PlanV2;
  preview?: PlanPreview;
  notes: string[];
};

export type Proposal = ImportProposal | TrainingPlanProposal | CustomCodeProposal | PlanPatchProposal;
export type AssistantEvent =
  | {
      type: "start";
      scope: {
        dataset_version_id: string | null;
        job_id: string | null;
        upload_id: string | null;
        step: string | null;
      };
      draft_rev: string | null;
    }
  | { type: "tool_call"; id?: string | null; name: string; arguments: Record<string, unknown> }
  | {
      type: "tool_result";
      id?: string | null;
      name: string;
      ok: boolean;
      error: string | null;
      hint: string | null;
    }
  | { type: "text"; delta: string }
  | { type: "proposal"; proposal: Proposal }
  | {
      type: "done";
      message: string;
      tools: Array<{ id?: string | null; name: string; ok: boolean | null; error?: string }>;
    }
  | { type: "error"; code: string; message: string };
export function assistantStatus() {
  return request<AssistantStatus>("/api/v1/assistant/status");
}
export async function streamAssistantMessage(
  payload: {
    message: string;
    dataset_version_id?: string;
    job_id?: string;
    upload_id?: string;
    step?: string;
    plan_draft?: Record<string, unknown>;
    draft_rev?: string;
  },
  onEvent: (event: AssistantEvent) => void,
  signal?: AbortSignal,
) {
  const headers = new Headers({ "Content-Type": "application/json" });
  const access = token();
  if (access) headers.set("Authorization", `Bearer ${access}`);
  const response = await fetch(`${API}/api/v1/assistant/messages`, {
    method: "POST",
    headers,
    body: JSON.stringify(payload),
    signal,
  });
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(typeof body.detail === "string" ? body.detail : `请求失败 (${response.status})`);
  }
  if (!response.body) throw new Error("浏览器不支持流式响应");
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let boundary = buffer.indexOf("\n\n");
    while (boundary >= 0) {
      const block = buffer.slice(0, boundary);
      buffer = buffer.slice(boundary + 2);
      boundary = buffer.indexOf("\n\n");
      const event = /^event: (.+)$/m.exec(block)?.[1];
      const data = /^data: (.+)$/m.exec(block)?.[1];
      if (!event || !data) continue;
      try {
        onEvent({ type: event, ...JSON.parse(data) } as AssistantEvent);
      } catch {
        // A malformed frame must not stop the rest of the stream.
      }
    }
  }
}
export async function datasetFeatureOptions(versionId: string) {
  return request<DatasetFeatureOptions>(`/api/v1/datasets/${versionId}/feature-options`);
}
export async function previewUpload(uploadId: string, mapping: Record<string, unknown>, signal?: AbortSignal) {
  return request<DatasetPreview>(`/api/v1/datasets/upload-sessions/${uploadId}/preview`, {
    method: "POST",
    body: JSON.stringify({ mapping }),
    signal,
  });
}
export async function completeUpload(
  uploadId: string,
  payload: { dataset_id: string; version: string; name: string; mapping?: Record<string, unknown> },
  signal?: AbortSignal,
) {
  const safePayload = uploadMetadataSchema.parse(payload);
  return request<Dataset>(
    `/api/v1/datasets/upload-sessions/${uploadId}/complete`,
    { method: "POST", body: JSON.stringify({ ...safePayload, ...(payload.mapping ? { mapping: payload.mapping } : {}) }), signal },
  );
}
import { z } from "zod";
