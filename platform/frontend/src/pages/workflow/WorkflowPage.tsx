import { createElement, useEffect, useRef, useState } from "react";
import { useLocation, useNavigate } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import { request } from "../../api/client";
import type {
  CustomCodeProposal,
  Dataset,
  PlanPatchProposal,
  TrainingPlanProposal,
} from "../../api/client";
import type { Plan } from "./planTypes";
import { MduiSelect } from "../../components/MduiSelect";
import { Notice } from "../../components/Notice";
import { Panel } from "../../components/Panel";
import { PlanSidebar } from "./PlanSidebar";
import { stepsFor } from "./planDefaults";
import { submitPlan } from "./api";
import { usePlanDraft } from "./usePlanDraft";
import { usePlanPreview } from "./usePlanPreview";
import type { PlanSchema } from "./planTypes";
import { DataStep } from "./steps/DataStep";
import { RouteStep } from "./steps/RouteStep";
import { PreprocessStep } from "./steps/PreprocessStep";
import { FeatureStep } from "./steps/FeatureStep";
import { ScalogramStep } from "./steps/ScalogramStep";
import { SplitStep } from "./steps/SplitStep";
import { ModelStep } from "./steps/ModelStep";
import { ReviewStep } from "./steps/ReviewStep";

function useSchema(versionId: string) {
  return useQuery({
    queryKey: ["plan-schema", versionId],
    queryFn: () => request<PlanSchema>(`/api/v1/datasets/${versionId}/plan-schema`),
    enabled: Boolean(versionId),
  });
}

export function WorkflowPage({
  onSubmitted,
  appliedPlan,
  onPlanApplied,
  appliedCode,
  onCodeApplied,
  appliedPatch,
  onPatchApplied,
  onAssistantContext,
}: {
  onSubmitted: () => void;
  appliedPlan: TrainingPlanProposal | null;
  onPlanApplied: () => void;
  appliedCode: CustomCodeProposal | null;
  onCodeApplied: () => void;
  appliedPatch: PlanPatchProposal | null;
  onPatchApplied: () => void;
  onAssistantContext: (context: { step?: string; plan: Plan | null }) => void;
}) {
  const location = useLocation();
  const navigate = useNavigate();
  const [dataset, setDataset] = useState(
    () => new URLSearchParams(location.search).get("dataset") ?? "",
  );
  const datasets = useQuery({
    queryKey: ["datasets"],
    queryFn: () => request<Dataset[]>("/api/v1/datasets/versions"),
  });
  const schema = useSchema(dataset);
  const draft = usePlanDraft(schema.data, dataset);
  const preview = usePlanPreview(draft.plan, dataset);
  const [message, setMessage] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [jumpAfterApply, setJumpAfterApply] = useState(false);
  const pageRef = useRef<HTMLElement | null>(null);
  const steps = schema.data && draft.plan ? stepsFor(schema.data, draft.plan) : [];

  // The assistant derives its scope from the URL, so a dataset picked in the
  // select must land there too; otherwise the scope stays "global" and the draft
  // is never attached.
  function chooseDataset(value: string) {
    setDataset(value);
    draft.setStep("data");
    const params = new URLSearchParams(location.search);
    if (value) params.set("dataset", value);
    else params.delete("dataset");
    const query = params.toString();
    navigate(`/workflow${query ? `?${query}` : ""}`, { replace: true });
  }

  useEffect(() => {
    if (!steps.length) return;
    if (!steps.some((step) => step.id === draft.step)) draft.setStep(steps[0].id);
  }, [steps, draft]);

  useEffect(() => {
    pageRef.current?.scrollIntoView({ block: "start", behavior: "smooth" });
  }, [draft.step]);

  useEffect(() => {
    onAssistantContext({ step: draft.step, plan: draft.plan });
  }, [draft.step, draft.plan, onAssistantContext]);

  useEffect(() => {
    return () => onAssistantContext({ step: undefined, plan: null });
  }, [onAssistantContext]);

  // Applying a suggested plan replaces the whole draft; patches merge into it.
  useEffect(() => {
    if (appliedPlan?.plan) {
      draft.setPlan(appliedPlan.plan as unknown as Plan);
      setMessage("已应用助手给出的整份配置，请复核后提交。");
      setJumpAfterApply(true);
      onPlanApplied();
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [appliedPlan]);

  useEffect(() => {
    if (appliedPatch?.plan) {
      draft.setPlan(appliedPatch.plan as unknown as Plan);
      setMessage(`已应用 ${appliedPatch.changes?.length ?? appliedPatch.patch?.length ?? 0} 处配置修改。`);
      setJumpAfterApply(true);
      onPatchApplied();
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [appliedPatch]);

  useEffect(() => {
    if (!appliedCode) return;
    draft.update((next) => {
      if (appliedCode.code_kind === "feature") {
        next.representation.kind = "features";
        next.representation.features = {
          family: "custom",
          channels:
            next.representation.features?.channels ??
            schema.data!.dataset.channels.map((channel) => channel.index),
          groups: [],
          custom: {
            language: "python",
            api_version: 1,
            source: appliedCode.source,
            output_names: appliedCode.output_names,
            sha256: null,
          },
        };
      } else {
        const existing = next.preprocessing.steps.find((step) => step.op === "custom");
        const op = existing ?? {
          op: "custom",
          enabled: true,
          scope: "window" as const,
          channels: "all" as const,
          selected_channels: [],
          params: {},
          custom: null,
        };
        if (!existing) next.preprocessing.steps.push(op);
        op.custom = {
          language: "python",
          api_version: 1,
          source: appliedCode.source,
          sha256: null,
        };
      }
    });
    draft.setStep(appliedCode.code_kind === "feature" ? "features" : "preprocess");
    setMessage("已应用助手生成的代码。");
    onCodeApplied();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [appliedCode]);

  // A proposal that still has blockers is not silently accepted: show it and
  // jump to the step that owns the blocker.
  useEffect(() => {
    if (!jumpAfterApply || !preview.preview) return;
    const blocker = preview.preview.blockers?.[0];
    if (blocker?.step && steps.some((step) => step.id === blocker.step)) {
      draft.setStep(blocker.step);
      setMessage(blocker.message);
    }
    setJumpAfterApply(false);
  }, [jumpAfterApply, preview.preview, steps, draft]);

  useEffect(() => {
    const plan = draft.plan;
    if (!plan || plan.task.type !== "multilabel" || plan.split.strategy !== "file_disjoint") return;
    const disjoint = schema.data?.splits.find((item) => item.id === "file_disjoint");
    if (disjoint?.available === false) {
      draft.update((draft) => { draft.split.strategy = "file_temporal"; });
    }
  }, [draft, schema.data]);

  function renderStep() {
    if (!schema.data || !draft.plan) return null;
    switch (draft.step) {
      case "data": return <DataStep schema={schema.data!} plan={draft.plan} update={draft.update} />;
      case "route": return <RouteStep schema={schema.data!} plan={draft.plan} update={draft.update} />;
      case "preprocess": return <PreprocessStep schema={schema.data!} plan={draft.plan} update={draft.update} />;
      case "features": return <FeatureStep schema={schema.data!} plan={draft.plan} update={draft.update} />;
      case "scalogram": return <ScalogramStep schema={schema.data!} plan={draft.plan} update={draft.update} />;
      case "split": return <SplitStep schema={schema.data!} plan={draft.plan} preview={preview.preview} update={draft.update} />;
      case "model": return <ModelStep schema={schema.data!} plan={draft.plan} preview={preview.preview} update={draft.update} />;
      case "review": return <ReviewStep schema={schema.data!} plan={draft.plan} preview={preview.preview} />;
      default: return null;
    }
  }

  async function submit() {
    if (!draft.plan) return;
    if (preview.preview?.blockers.length) {
      setMessage(preview.preview.blockers[0].message);
      return;
    }
    setSubmitting(true);
    setMessage("");
    try {
      await submitPlan(draft.plan);
      onSubmitted();
    } catch (error) {
      setMessage(error instanceof Error ? error.message : "提交失败");
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <section className="page workflow-page" ref={pageRef}>
      <div className="heading">
        <div>
          <h2>配置一次训练</h2>
          <p>数据、预处理、特征/时频、切分、模型与参数都在右侧实时汇总。</p>
        </div>
      </div>
      <div className="workflow-topbar">
        <MduiSelect
          label="数据集版本"
          variant="outlined"
          value={dataset}
          onChange={(event) => chooseDataset((event.target as HTMLInputElement).value)}
        >
          <mdui-menu-item value="">请选择</mdui-menu-item>
          {datasets.data?.map((item) => (
            <mdui-menu-item value={item.id} key={item.id}>
              {item.name} · {item.version}
            </mdui-menu-item>
          ))}
        </MduiSelect>
        {preview.pending && <span className="muted">正在更新预览…</span>}
        {preview.error && <span className="error">{preview.error.message}</span>}
      </div>

      {!dataset ? (
        <Notice tone="info">请选择一个数据集版本开始配置。</Notice>
      ) : schema.isLoading ? (
        <div className="eda-table-state">正在读取数据集能力…</div>
      ) : schema.isError ? (
        <Notice tone="error">{schema.error instanceof Error ? schema.error.message : "数据集能力读取失败"}</Notice>
      ) : !draft.plan ? (
        <div className="eda-table-state">正在准备默认配置…</div>
      ) : (
        <>
          <div className="workflow-layout">
            <div className="workflow-editor">
              <Panel title={steps.find((step) => step.id === draft.step)?.label ?? "配置"}>
                {renderStep()}
              </Panel>
              <div className="workflow-actions">
                <mdui-button
                  variant="outlined"
                  disabled={draft.step === steps[0]?.id}
                  onClick={() => {
                    const index = steps.findIndex((step) => step.id === draft.step);
                    if (index > 0) draft.setStep(steps[index - 1].id);
                  }}
                >
                  {createElement("mdui-icon-arrow-back", { slot: "icon" })}
                  上一步
                </mdui-button>
                {draft.step !== "review" ? (
                  <mdui-button
                    variant="filled"
                    onClick={() => {
                      const index = steps.findIndex((step) => step.id === draft.step);
                      if (index >= 0 && index < steps.length - 1) draft.setStep(steps[index + 1].id);
                    }}
                  >
                    下一步
                    {createElement("mdui-icon-arrow-forward", { slot: "icon" })}
                  </mdui-button>
                ) : (
                  <mdui-button variant="filled" disabled={submitting} onClick={() => void submit()}>
                    {createElement("mdui-icon-play-arrow", { slot: "icon" })}
                    {submitting ? "提交中…" : "提交训练"}
                  </mdui-button>
                )}
              </div>
              {message && <Notice tone="error">{message}</Notice>}
            </div>
            <PlanSidebar
              schema={schema.data!}
              plan={draft.plan}
              preview={preview.preview}
              steps={steps}
              active={draft.step}
              onSelect={draft.setStep}
            />
          </div>
        </>
      )}
    </section>
  );
}
