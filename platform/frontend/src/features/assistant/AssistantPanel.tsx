import { useEffect, useRef, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { Sparkles, X } from "lucide-react";
import { assistantStatus, streamAssistantMessage } from "../../api/client";
import type { AssistantEvent, Proposal } from "../../api/client";
import { TrainingPlanCard } from "./TrainingPlanCard";

type AssistantTurn =
  | { role: "user"; text: string }
  | {
      role: "assistant";
      text: string;
      tools: Array<{ name: string; ok: boolean | null }>;
      proposal?: Proposal;
      error?: string;
    };
function AssistantPanel({
  scope,
  suggestions,
  onApplyProposal,
  applyProposalKind,
}: {
  scope: { dataset?: string; job?: string; upload?: string };
  suggestions: string[];
  onApplyProposal?: (proposal: Proposal) => void;
  applyProposalKind?: Proposal["kind"];
}) {
  const status = useQuery({
    queryKey: ["assistant-status"],
    queryFn: assistantStatus,
    staleTime: 60_000,
  });
  const [open, setOpen] = useState(false);
  const [input, setInput] = useState("");
  const [turns, setTurns] = useState<AssistantTurn[]>([]);
  const [busy, setBusy] = useState(false);
  const logRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const element = logRef.current;
    if (element) element.scrollTop = element.scrollHeight;
  }, [turns, open]);

  useEffect(() => {
    if (!open) return;
    const close = (event: KeyboardEvent) => {
      if (event.key === "Escape") setOpen(false);
    };
    window.addEventListener("keydown", close);
    return () => window.removeEventListener("keydown", close);
  }, [open]);

  if (!status.data?.enabled) return null;

  function apply(event: AssistantEvent) {
    setTurns((current) => {
      const next = [...current];
      const last = next[next.length - 1];
      if (!last || last.role !== "assistant") return next;
      if (event.type === "tool_call") {
        next[next.length - 1] = {
          ...last,
          tools: [...last.tools, { name: event.name, ok: null }],
        };
      } else if (event.type === "tool_result") {
        const tools = last.tools.map((tool) =>
          tool.name === event.name && tool.ok === null
            ? { ...tool, ok: event.ok }
            : tool,
        );
        next[next.length - 1] = { ...last, tools };
      } else if (event.type === "text") {
        next[next.length - 1] = { ...last, text: last.text + event.delta };
      } else if (event.type === "proposal") {
        next[next.length - 1] = { ...last, proposal: event.proposal };
      } else if (event.type === "done") {
        next[next.length - 1] = {
          ...last,
          text: event.message || last.text,
          tools: event.tools,
        };
      } else if (event.type === "error") {
        next[next.length - 1] = { ...last, error: event.message };
      }
      return next;
    });
  }

  async function send(value = input) {
    const text = value.trim();
    if (!text || busy) return;
    setInput("");
    setBusy(true);
    setTurns((current) => [
      ...current,
      { role: "user", text },
      { role: "assistant", text: "", tools: [] },
    ]);
    try {
      await streamAssistantMessage(
        {
          message: text,
          dataset_version_id: scope.dataset,
          job_id: scope.job,
          upload_id: scope.upload,
        },
        apply,
      );
    } catch (error) {
      setTurns((current) => {
        const next = [...current];
        const last = next[next.length - 1];
        if (last?.role === "assistant")
          next[next.length - 1] = {
            ...last,
            error: error instanceof Error ? error.message : "请求失败",
          };
        return next;
      });
    } finally {
      setBusy(false);
    }
  }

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
                {scope.upload
                  ? "当前导入"
                  : scope.dataset
                    ? "当前数据集"
                    : scope.job
                      ? "当前任务"
                      : "未指定上下文"}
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
          <div className="assistant-log" ref={logRef}>
            {turns.length === 0 && (
              <div className="assistant-empty">
                <p className="assistant-hint">
                  助手只读取数据，不会修改；建议也需要你确认后才会应用。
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
                <div className="assistant-turn assistant" key={index}>
                  {turn.tools.length > 0 && (
                    <ul className="assistant-tools">
                      {turn.tools.map((tool, position) => (
                        <li
                          key={position}
                          className={
                            tool.ok === false
                              ? "failed"
                              : tool.ok
                                ? "ok"
                                : "pending"
                          }
                        >
                          <span className="assistant-tool-name">
                            {tool.name}
                          </span>
                          <span className="assistant-tool-state">
                            {tool.ok === null
                              ? "调用中…"
                              : tool.ok
                                ? "完成"
                                : "失败"}
                          </span>
                        </li>
                      ))}
                    </ul>
                  )}
                  {turn.proposal && turn.proposal.kind === "import_mapping" && (
                    <div className="assistant-proposal">
                      <b>字段映射建议</b>
                      <dl>
                        <div>
                          <dt>通道</dt>
                          <dd>
                            {(turn.proposal.mapping.channel_columns ?? []).join(
                              "、",
                            ) || "—"}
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
                          <dt>窗口</dt>
                          <dd>{turn.proposal.mapping.window_length}</dd>
                        </div>
                        <div>
                          <dt>预计片段</dt>
                          <dd>{turn.proposal.preview.segments ?? "—"}</dd>
                        </div>
                        <div>
                          <dt>类别</dt>
                          <dd>
                            {(turn.proposal.preview.classes ?? [])
                              .map((item) => item.name)
                              .join("、") || "—"}
                          </dd>
                        </div>
                      </dl>
                      {onApplyProposal &&
                        turn.proposal.kind === applyProposalKind &&
                        turn.proposal.upload_id === scope.upload && (
                          <mdui-button
                            variant="tonal"
                            className="compact"
                            onClick={() => onApplyProposal(turn.proposal!)}
                          >
                            应用到导入表单
                          </mdui-button>
                        )}
                    </div>
                  )}
                  {turn.proposal && turn.proposal.kind === "custom_code" && (
                    <div className="assistant-proposal">
                      <b>自定义代码建议</b>
                      <pre className="result">{turn.proposal.source}</pre>
                      {turn.proposal.output_names.length > 0 && (
                        <small>输出名：{turn.proposal.output_names.join("、")}</small>
                      )}
                      {turn.proposal.notes.map((note) => <p key={note} className="muted">{note}</p>)}
                    </div>
                  )}
                  {turn.proposal && turn.proposal.kind === "plan_patch" && (
                    <div className="assistant-proposal">
                      <b>配置修改建议</b>
                      <pre className="result">{JSON.stringify(turn.proposal.patch ?? [], null, 2)}</pre>
                      {turn.proposal.notes.map((note) => <p key={note} className="muted">{note}</p>)}
                    </div>
                  )}
                  {turn.proposal && turn.proposal.kind === "training_plan" && (
                    <TrainingPlanCard
                      proposal={turn.proposal}
                      onApply={onApplyProposal}
                      canApply={
                        Boolean(onApplyProposal) &&
                        turn.proposal.kind === applyProposalKind
                      }
                    />
                  )}
                  {turn.text && <p>{turn.text}</p>}
                  {turn.error && (
                    <p className="assistant-error">{turn.error}</p>
                  )}
                  {!turn.text && !turn.error && turn.tools.length === 0 && (
                    <p className="muted">思考中…</p>
                  )}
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
              placeholder="描述你想了解的内容"
              aria-label="给助手发消息"
              disabled={busy}
            />
            <mdui-button
              type="submit"
              variant="filled"
              disabled={busy || !input.trim()}
            >
              发送
            </mdui-button>
          </form>
        </section>
      )}
    </>
  );
}

export { AssistantPanel };
