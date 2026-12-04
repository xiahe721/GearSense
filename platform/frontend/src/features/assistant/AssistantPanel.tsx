import { Suspense, lazy, useEffect, useRef, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { Sparkles, X } from "lucide-react";
import { assistantStatus, streamAssistantMessage } from "../../api/client";
import type { AssistantEvent, Proposal } from "../../api/client";
import {
  CustomCodeCard,
  PlanPatchCard,
  TrainingPlanCard,
} from "./ProposalCards";
import {
  draftRev,
  scopeKeyOf,
  scopeLabelOf,
  useAssistant,
} from "./store";

// Markdown pulls in the remark/unified stack; load it only when an answer exists,
// so the main bundle stays small for users who never open the assistant.
const Markdown = lazy(() =>
  import("../../components/Markdown").then((module) => ({ default: module.Markdown })),
);

function TurnStatus({
  turn,
}: {
  turn: { pending?: boolean; startedAt?: number; text: string; tools: Array<{ name: string; ok: boolean | null }> };
}) {
  const [seconds, setSeconds] = useState(0);
  useEffect(() => {
    if (!turn.pending) return;
    const started = turn.startedAt ?? Date.now();
    setSeconds(Math.max(0, Math.round((Date.now() - started) / 1000)));
    const timer = window.setInterval(
      () => setSeconds(Math.max(0, Math.round((Date.now() - started) / 1000))),
      1000,
    );
    return () => window.clearInterval(timer);
  }, [turn.pending, turn.startedAt]);

  if (!turn.pending) return null;
  const running = [...turn.tools].reverse().find((tool) => tool.ok === null);
  const label = running
    ? `正在调用 ${running.name}`
    : turn.text
      ? "正在生成回答"
      : "正在分析";
  return (
    <div className="assistant-status" role="status" aria-live="polite">
      <mdui-circular-progress />
      <span>{label}…</span>
      <small>{seconds}s</small>
      {turn.text && <span className="assistant-caret" aria-hidden="true" />}
    </div>
  );
}

type Scope = {
  dataset?: string;
  job?: string;
  upload?: string;
  step?: string;
};

function scopeFromKey(key: string, scope: Scope) {
  const [kind, id] = key.split(":");
  if (kind === "dataset") return { dataset: id };
  if (kind === "job") return { job: id };
  if (kind === "upload") return { upload: id };
  return { dataset: scope.dataset };
}

function AssistantPanel({
  scope,
  draft,
  requireDraft,
  suggestions,
  onApplyProposal,
  applyProposalKinds,
}: {
  scope: Scope;
  draft?: Record<string, unknown> | null;
  /** the wizard is open, so a draft is expected; do not send without one */
  requireDraft?: boolean;
  suggestions: string[];
  onApplyProposal?: (proposal: Proposal) => void;
  applyProposalKinds?: Proposal["kind"][];
}) {
  const status = useQuery({
    queryKey: ["assistant-status"],
    queryFn: assistantStatus,
    staleTime: 60_000,
  });
  const store = useAssistant();
  const { open, setOpen, threads, order, append, updateLast, activeKey, setActiveKey } = store;
  const currentKey = scopeKeyOf(scope);
  const [viewKey, setViewKey] = useState(currentKey);
  const viewKeyRef = useRef(viewKey);
  const threadsRef = useRef(threads);
  viewKeyRef.current = viewKey;
  threadsRef.current = threads;
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const logRef = useRef<HTMLDivElement | null>(null);
  const turns = threads[viewKey]?.turns ?? [];

  useEffect(() => {
    const map = threadsRef.current;
    const nextEmpty = (map[currentKey]?.turns.length ?? 0) === 0;
    const viewingEmpty = (map[viewKeyRef.current]?.turns.length ?? 0) === 0;
    // Keep showing a conversation the user was reading when the new page has no
    // history yet; the header then offers "回到当前页面".
    if (!nextEmpty || viewingEmpty) setViewKey(currentKey);
    setActiveKey(currentKey, scopeLabelOf(currentKey));
  }, [currentKey, setActiveKey]);

  useEffect(() => {
    const element = logRef.current;
    if (element) element.scrollTop = element.scrollHeight;
  }, [turns, open, viewKey]);

  useEffect(() => {
    if (!open) return;
    const close = (event: KeyboardEvent) => {
      if (event.key === "Escape") setOpen(false);
    };
    window.addEventListener("keydown", close);
    return () => window.removeEventListener("keydown", close);
  }, [open, setOpen]);

  const applyKinds = applyProposalKinds ?? [];
  const canApply = (kind: Proposal["kind"]) =>
    Boolean(onApplyProposal) && applyKinds.includes(kind);

  function apply(event: AssistantEvent) {
    updateLast(viewKey, (last) => {
      if (last.role !== "assistant") return last;
      if (event.type === "tool_call") {
        return {
          ...last,
          tools: [...last.tools, { id: event.id ?? null, name: event.name, ok: null }],
        };
      }
      if (event.type === "tool_result") {
        // Parallel calls answer out of order, so match the call id first.
        const byId = event.id
          ? last.tools.findIndex((tool) => tool.id === event.id && tool.ok === null)
          : -1;
        const index =
          byId >= 0 ? byId : last.tools.findIndex((tool) => tool.name === event.name && tool.ok === null);
        if (index < 0) return last;
        const tools = [...last.tools];
        tools[index] = { ...tools[index], ok: event.ok, hint: event.hint };
        return { ...last, tools };
      }
      if (event.type === "text") return { ...last, text: last.text + event.delta };
      if (event.type === "proposal") return { ...last, proposal: event.proposal };
      if (event.type === "done") {
        return {
          ...last,
          text: event.message || last.text,
          tools: event.tools,
          pending: false,
        };
      }
      if (event.type === "error") {
        return { ...last, error: event.message, pending: false };
      }
      return last;
    });
  }

  async function send(value = input, key = viewKey) {
    const text = value.trim();
    if (!text || busy) return;
    setInput("");
    setBusy(true);
    append(key, scopeLabelOf(key), { role: "user", text });
    append(key, scopeLabelOf(key), {
      role: "assistant",
      text: "",
      tools: [],
      pending: true,
      startedAt: Date.now(),
    });
    const payload: Parameters<typeof streamAssistantMessage>[0] = { message: text };
    const mapped = scopeFromKey(key, scope);
    if (mapped.dataset) payload.dataset_version_id = mapped.dataset;
    if (mapped.job) payload.job_id = mapped.job;
    if (mapped.upload) payload.upload_id = mapped.upload;
    // Step and draft only belong to the page the user is on right now.
    if (key === currentKey && payload.dataset_version_id) {
      if (scope.step) payload.step = scope.step;
      if (draft) {
        payload.plan_draft = draft as unknown as Record<string, unknown>;
        payload.draft_rev = draftRev(draft);
      }
    }
    try {
      await streamAssistantMessage(payload, apply);
    } catch (error) {
      updateLast(key, (last) =>
        last.role === "assistant"
          ? {
              ...last,
              error: error instanceof Error ? error.message : "请求失败",
              pending: false,
            }
          : last,
      );
    } finally {
      setBusy(false);
    }
  }

  useEffect(() => {
    if (!open) return;
    const pending = store.takePending();
    if (pending) void send(pending, currentKey);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open, currentKey, store.takePending]);

  if (!status.data?.enabled) return null;

  const viewingOther = viewKey !== currentKey;
  const draftState = !requireDraft || draft || viewingOther ? null : scope.dataset ? "loading" : "missing";
  const waitingForDraft = draftState !== null;

  return (
    <>
      {!open && (
        <button
          type="button"
          className="assistant-fab"
          aria-label="打开数据分析助手"
          onClick={() => setOpen(true)}
        >
          <Sparkles size={20} aria-hidden />
        </button>
      )}
      {open && (
        <section className="assistant-panel" aria-label="数据分析助手">
          <header>
            <div>
              <strong>数据分析助手</strong>
              <small>
                {scopeLabelOf(viewKey)}
                {viewingOther ? " · 历史会话" : scope.step ? ` · ${scope.step}` : ""}
                {status.data.offline ? " · 离线模拟" : ""}
              </small>
            </div>
            <mdui-button
              variant="text"
              className="compact"
              onClick={() => setOpen(false)}
              aria-label="关闭助手"
            >
              <X size={18} aria-hidden />
            </mdui-button>
          </header>
          {order.length > 1 && (
            <div className="assistant-scope">
              <select
                aria-label="切换会话范围"
                value={viewKey}
                onChange={(event) => setViewKey(event.target.value)}
              >
                {order.map((key) => (
                  <option key={key} value={key}>
                    {threads[key]?.label ?? scopeLabelOf(key)}
                  </option>
                ))}
              </select>
              {viewingOther && (
                <mdui-button
                  variant="text"
                  className="compact"
                  onClick={() => setViewKey(currentKey)}
                >
                  回到当前页面
                </mdui-button>
              )}
            </div>
          )}
          <div className="assistant-log" ref={logRef}>
            {turns.length === 0 && (
              <div className="assistant-empty">
                <p className="assistant-hint">
                  助手只读取数据、只提出建议；配置和提交都需要你确认。
                </p>
                <div className="assistant-suggestions">
                  {suggestions.map((suggestion) => (
                    <button
                      type="button"
                      key={suggestion}
                      className="assistant-chip"
                      onClick={() => void send(suggestion)}
                    >
                      {suggestion}
                    </button>
                  ))}
                </div>
              </div>
            )}
            {turns.map((turn, index) =>
              turn.role === "user" ? (
                <div className="assistant-turn user" key={index}>
                  {turn.text}
                </div>
              ) : (
                <div
                  className={`assistant-turn assistant${turn.pending ? " pending" : ""}`}
                  key={index}
                >
                  {turn.tools.length > 0 && (
                    <ul className="assistant-tools">
                      {turn.tools.map((tool, position) => (
                        <li
                          key={position}
                          className={
                            tool.ok === false ? "failed" : tool.ok ? "ok" : "pending"
                          }
                        >
                          <span className="assistant-tool-name">{tool.name}</span>
                          <span className="assistant-tool-state">
                            {tool.ok === null ? (
                              <>
                                <mdui-circular-progress />
                                调用中
                              </>
                            ) : tool.ok ? (
                              "完成"
                            ) : (
                              "失败"
                            )}
                          </span>
                        </li>
                      ))}
                    </ul>
                  )}
                  {turn.proposal?.kind === "import_mapping" && (
                    <div className="assistant-proposal">
                      <b>字段映射建议</b>
                      <dl>
                        <div>
                          <dt>通道</dt>
                          <dd>
                            {(turn.proposal.mapping.channel_columns ?? []).join("、") || "—"}
                          </dd>
                        </div>
                        <div>
                          <dt>标签列</dt>
                          <dd>{turn.proposal.mapping.label_column || "—"}</dd>
                        </div>
                        <div>
                          <dt>采样率</dt>
                          <dd>{turn.proposal.mapping.sample_rate_hz} Hz</dd>
                        </div>
                        <div>
                          <dt>预计片段</dt>
                          <dd>{turn.proposal.preview.segments ?? "—"}</dd>
                        </div>
                      </dl>
                      {canApply("import_mapping") &&
                        turn.proposal.upload_id === scope.upload && (
                          <mdui-button
                            variant="tonal"
                            className="compact"
                            onClick={() => onApplyProposal?.(turn.proposal!)}
                          >
                            应用到导入表单
                          </mdui-button>
                        )}
                    </div>
                  )}
                  {turn.proposal?.kind === "custom_code" && (
                    <CustomCodeCard
                      proposal={turn.proposal}
                      onApply={onApplyProposal}
                      canApply={canApply("custom_code")}
                    />
                  )}
                  {turn.proposal?.kind === "plan_patch" && (
                    <PlanPatchCard
                      proposal={turn.proposal}
                      onApply={onApplyProposal}
                      canApply={canApply("plan_patch")}
                    />
                  )}
                  {turn.proposal?.kind === "training_plan" && (
                    <TrainingPlanCard
                      proposal={turn.proposal}
                      onApply={onApplyProposal}
                      canApply={canApply("training_plan")}
                    />
                  )}
                  {turn.text && (
                    <Suspense fallback={<p className="assistant-plain">{turn.text}</p>}>
                      <Markdown streaming={turn.pending}>{turn.text}</Markdown>
                    </Suspense>
                  )}
                  <TurnStatus turn={turn} />
                  {turn.error && <p className="assistant-error">{turn.error}</p>}

                </div>
              ),
            )}
          </div>
          <form
            className="assistant-input"
            onSubmit={(event) => {
              event.preventDefault();
              void send();
            }}
          >
            <input
              value={input}
              onChange={(event) => setInput(event.target.value)}
              placeholder={
                viewingOther
                  ? "这段会话属于另一个数据集"
                  : draftState === "missing"
                    ? "先在向导里选择一个数据集"
                    : draftState === "loading"
                      ? "正在准备训练草稿…"
                      : "描述你想了解的内容"
              }
              aria-label="给助手发消息"
              disabled={busy || waitingForDraft}
            />
            <mdui-button
              type="submit"
              variant="filled"
              disabled={busy || waitingForDraft || !input.trim()}
            >
              {busy ? "生成中…" : "发送"}
            </mdui-button>
          </form>
        </section>
      )}
    </>
  );
}

export { AssistantPanel };
