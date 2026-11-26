import { request } from "../../api/client";
import type { Plan, PlanPreview, PlanSchema } from "./planTypes";

export function loadPlanSchema(versionId: string) {
  return request<PlanSchema>(`/api/v1/datasets/${versionId}/plan-schema`);
}

export function previewPlan(versionId: string, plan: Plan, signal?: AbortSignal) {
  return request<PlanPreview>(`/api/v1/datasets/${versionId}/plan-preview`, {
    method: "POST",
    body: JSON.stringify({ plan }),
    signal,
  });
}

export function previewPreprocessing(
  versionId: string,
  payload: { file: string; start: number; length: number; channel: number; chain: Plan["preprocessing"]["steps"] },
) {
  return request<{
    file: string;
    start: number;
    length: number;
    channel: number;
    original: number[];
    processed: number[];
    steps: string[];
    sample_rate_hz: number;
  }>(`/api/v1/datasets/${versionId}/preprocess-preview`, {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function submitPlan(plan: Plan) {
  return request<{ id: string }>("/api/v1/jobs", {
    method: "POST",
    body: JSON.stringify({ name: plan.name, plan }),
  });
}
