import { useCallback, useEffect, useMemo, useState } from "react";
import type { Plan, PlanSchema } from "./planTypes";
import { defaultPlan } from "./planDefaults";

function storageKey(versionId: string) {
  return `gearsense_plan_v2_${versionId}`;
}

export function usePlanDraft(schema: PlanSchema | undefined, versionId: string) {
  const [plan, setPlan] = useState<Plan | null>(null);
  const [step, setStep] = useState("data");

  useEffect(() => {
    if (!schema || !versionId) return;
    const raw = localStorage.getItem(storageKey(versionId));
    if (raw) {
      try {
        const parsed = JSON.parse(raw) as Plan;
        if (parsed.schema_version === 2 && parsed.dataset_version_id === versionId) {
          setPlan(parsed);
          return;
        }
      } catch {
        // fall through to defaults
      }
    }
    setPlan(defaultPlan(schema, versionId));
  }, [schema, versionId]);

  useEffect(() => {
    if (!plan) return;
    localStorage.setItem(storageKey(plan.dataset_version_id), JSON.stringify(plan));
  }, [plan]);

  const update = useCallback((mutator: (draft: Plan) => void) => {
    setPlan((current) => {
      if (!current) return current;
      const next = JSON.parse(JSON.stringify(current)) as Plan;
      mutator(next);
      return next;
    });
  }, []);

  return useMemo(() => ({ plan, setPlan, update, step, setStep }), [plan, step, update]);
}
