import { useEffect, useState } from "react";
import type { Plan, PlanPreview } from "./planTypes";
import { previewPlan } from "./api";
import type { PlanIssue } from "./planTypes";

export function usePlanPreview(plan: Plan | null, versionId: string) {
  const [preview, setPreview] = useState<PlanPreview | null>(null);
  const [error, setError] = useState<PlanIssue | null>(null);
  const [pending, setPending] = useState(false);

  useEffect(() => {
    if (!plan || !versionId) return;
    const controller = new AbortController();
    const timer = window.setTimeout(() => {
      setPending(true);
      setError(null);
      previewPlan(versionId, plan, controller.signal)
        .then((value) => setPreview(value))
        .catch((reason) => {
          if (controller.signal.aborted) return;
          setError({ code: "PREVIEW_FAILED", message: reason instanceof Error ? reason.message : "预览失败", step: "plan" });
        })
        .finally(() => {
          if (!controller.signal.aborted) setPending(false);
        });
    }, 400);
    return () => {
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [plan, versionId]);

  return { preview, error, pending };
}
