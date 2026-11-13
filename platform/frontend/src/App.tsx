import { createElement, useCallback, useEffect, useRef, useState } from "react";
import type { FormEvent, ReactNode } from "react";
import { useQuery } from "@tanstack/react-query";
import { Navigate, useLocation, useNavigate } from "react-router-dom";
import { BarChart3, ChevronLeft, ChevronRight, Database, MoreVertical, Settings2, Sparkles, X } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  AssistantEvent,
  assistantConfig,
  assistantStatus,
  clearAssistantKey,
  saveAssistantConfig,
  verifyAssistant,
  clearSession,
  completeUpload,
  createUpload,
  currentUser,
  onUnauthorized,
  Dataset,
  datasetFeatureOptions,
  datasetInsights,
  Insight,
  jobInsights,
  RunInsights,
  FeatureOption,
  ImportProposal,
  Proposal,
  TrainingPlanProposal,
  DatasetSegment,
  DatasetSegments,
  DatasetProbe,
  DatasetPreview,
  Job,
  Model,
  probeUpload,
  previewUpload,
  request,
  SignalPreview,
  signIn,
  streamAssistantMessage,
  uploadFile,
  User,
} from "./api/client";
import {
  applyAppearance,
  COLOR_PRESETS,
  ColorPresetId,
  readAppearance,
  ThemePreference,
} from "./appearance";

type Page =
  | "dashboard"
  | "datasets"
  | "dataset-import"
  | "workflow"
  | "jobs"
  | "models"
  | "predict"
  | "profile"
  | "admin";
// Pages where the assistant has something useful to say; elsewhere it stays out of the way.
const ASSISTANT_PAGES = new Set<Page>(["datasets", "workflow", "jobs"]);
const nav: Array<[Page, string, string]> = [
  ["dashboard", "概览", "dashboard"],
  ["datasets", "数据总览", "storage"],
  ["dataset-import", "导入数据集", "upload"],
  ["workflow", "训练工作流", "auto_awesome"],
  ["jobs", "任务与评估", "monitor-heart"],
  ["models", "模型列表", "model_training"],
  ["predict", "在线预测", "play_arrow"],
  ["profile", "账户", "account_circle"],
  ["admin", "管理", "admin_panel_settings"],
];
function NavIcon({ name }: { name: string }) {
  const icons: Record<string, ReactNode> = {
    dashboard: createElement("mdui-icon-dashboard", { slot: "icon" }),
    storage: createElement("mdui-icon-storage", { slot: "icon" }),
    auto_awesome: createElement("mdui-icon-auto-awesome", { slot: "icon" }),
    "monitor-heart": createElement("mdui-icon-monitor-heart", { slot: "icon" }),
    model_training: createElement("mdui-icon-model-training", { slot: "icon" }),
    play_arrow: createElement("mdui-icon-play-arrow", { slot: "icon" }),
    account_circle: createElement("mdui-icon-account-circle", { slot: "icon" }),
    admin_panel_settings: createElement("mdui-icon-admin-panel-settings", {
      slot: "icon",
    }),
    upload: createElement("mdui-icon-upload", { slot: "icon" }),
  };
  return icons[name] ?? null;
}
function routeToPage(pathname: string): Page {
  const value = pathname.replace(/^\/+/, "") as Page;
  return nav.some(([id]) => id === value) ? value : "dashboard";
}

const jobStatusLabels: Record<string, string> = {
  queued: "排队中",
  running: "运行中",
  completed: "已完成",
  failed: "失败",
  cancelled: "已取消",
};

function jobStatusLabel(status: string) {
  return jobStatusLabels[status] ?? status;
}

function jobStageLabel(job: Pick<Job, "status" | "stage">) {
  const stage = job.stage?.trim();
  return stage && stage !== job.status && stage !== jobStatusLabel(job.status)
    ? stage
    : "";
}

const featureFamilyLabels: Record<string, string> = {
  compact: "A6 实验选择特征",
  rich: "完整手工特征",
  compound: "复合故障特征 (MCC5 v2)",
  wavelet: "小波 CWT",
};

function featureFamilyLabel(id?: string) {
  return id ? featureFamilyLabels[id] ?? id : "—";
}

function jobStatusDescription(job: Pick<Job, "status" | "progress">) {
  return job.status === "running" && job.progress > 0
    ? `${jobStatusLabel(job.status)} ${job.progress}%`
    : jobStatusLabel(job.status);
}

function ThemeIcon({ theme }: { theme: ThemePreference }) {
  return createElement(
    theme === "dark"
      ? "mdui-icon-dark-mode"
      : theme === "light"
        ? "mdui-icon-light-mode"
        : "mdui-icon-brightness-auto",
  );
}

function MduiSelect({
  value,
  onChange,
  children,
  ...rest
}: {
  value?: string;
  onChange?: (event: any) => void;
  children: ReactNode;
  [key: string]: any;
}) {
  const ref = useRef<any>(null);
  useEffect(() => {
    const element = ref.current;
    if (element && value !== undefined && element.value !== value) {
      element.value = value;
    }
  }, [value]);
  useEffect(() => {
    const element = ref.current;
    if (!element) return;
    // React 18 does not forward custom-element events, so listen directly.
    const handler = () => onChange?.({ target: element, currentTarget: element });
    element.addEventListener("change", handler);
    return () => element.removeEventListener("change", handler);
  }, [onChange]);
  return createElement("mdui-select", { ...rest, ref, value }, children);
}
function Panel({
  title,
  children,
  action,
}: {
  title: string;
  children: ReactNode;
  action?: ReactNode;
}) {
  return (
    <mdui-card variant="outlined" className="panel">
      <div className="panel-head">
        <h3>{title}</h3>
        {action}
      </div>
      {children}
    </mdui-card>
  );
}
function Notice({
  children,
  tone = "info",
}: {
  children: ReactNode;
  tone?: "info" | "error" | "success";
}) {
  return (
    <mdui-card variant="filled" className={`notice ${tone}`}>
      {children}
    </mdui-card>
  );
}

function InsightList({ issues }: { issues: Insight[] }) {
  if (!issues.length) {
    return <div className="insight-empty">未发现需要处理的问题。</div>;
  }
  return (
    <ul className="insight-list">
      {issues.map((issue, index) => (
        <li className={`insight-item ${issue.severity}`} key={`${issue.code}-${index}`}>
          <span className={`insight-badge ${issue.severity}`}>
            {issue.severity === "error" ? "错误" : issue.severity === "warning" ? "注意" : "提示"}
          </span>
          <div className="insight-copy">
            <span>{issue.message}</span>
            {issue.hint && <small>{issue.hint}</small>}
          </div>
        </li>
      ))}
    </ul>
  );
}

function qualityLabel(status: "ok" | "warning" | "error") {
  return status === "error" ? "需要注意" : status === "warning" ? "有提示" : "通过";
}

type AssistantTurn =
  | { role: "user"; text: string }
  | {
      role: "assistant";
      text: string;
      tools: Array<{ name: string; ok: boolean | null }>;
      proposal?: Proposal;
      error?: string;
    };

const CHANGE_LABELS: Record<string, string> = {
  model_id: "模型",
  multi_model: "多标签模型",
  feature_mode: "特征模式",
  split_strategy: "切分方式",
};

function TrainingPlanCard({
  proposal,
  onApply,
  canApply,
}: {
  proposal: TrainingPlanProposal;
  onApply?: (proposal: Proposal) => void;
  canApply: boolean;
}) {
  const plan = proposal.plan;
  const changes = proposal.changes ?? [];
  return (
    <div className="assistant-proposal">
      <b>{proposal.source_job_id ? "下一轮配置建议" : "训练配置建议"}</b>
      <dl>
        <div><dt>数据</dt><dd>{proposal.dataset.segments} 片段 · {proposal.dataset.classes} 类</dd></div>
        <div>
          <dt>任务</dt>
          <dd>{plan.task_type === "multilabel" ? "复合故障多标签" : "单标签分类"}</dd>
        </div>
        <div>
          <dt>特征</dt>
          <dd>
            {proposal.feature_mode.label}
            {proposal.feature_mode.dimension ? ` · ${proposal.feature_mode.dimension} 维` : ""}
          </dd>
        </div>
        <div><dt>模型</dt><dd>{proposal.model.label}</dd></div>
        <div><dt>切分</dt><dd>{proposal.split.label}</dd></div>
      </dl>
      {changes.length > 0 && (
        <ul className="assistant-plan-changes">
          {changes.map((change) => (
            <li key={change.code}>
              <b>{CHANGE_LABELS[change.field] ?? change.field}</b>
              <span>→ {change.value}</span>
              <small>{change.reason}</small>
            </li>
          ))}
        </ul>
      )}
      {proposal.notes.length > 0 && (
        <ul className="assistant-plan-notes">
          {proposal.notes.map((note) => <li key={note}>{note}</li>)}
        </ul>
      )}
      {canApply && (
        <mdui-button variant="tonal" className="compact" onClick={() => onApply?.(proposal)}>
          应用到训练表单
        </mdui-button>
      )}
    </div>
  );
}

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
  const status = useQuery({ queryKey: ["assistant-status"], queryFn: assistantStatus, staleTime: 60_000 });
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
        next[next.length - 1] = { ...last, tools: [...last.tools, { name: event.name, ok: null }] };
      } else if (event.type === "tool_result") {
        const tools = last.tools.map((tool) =>
          tool.name === event.name && tool.ok === null ? { ...tool, ok: event.ok } : tool,
        );
        next[next.length - 1] = { ...last, tools };
      } else if (event.type === "text") {
        next[next.length - 1] = { ...last, text: last.text + event.delta };
      } else if (event.type === "proposal") {
        next[next.length - 1] = { ...last, proposal: event.proposal };
      } else if (event.type === "done") {
        next[next.length - 1] = { ...last, text: event.message || last.text, tools: event.tools };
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
    setTurns((current) => [...current, { role: "user", text }, { role: "assistant", text: "", tools: [] }]);
    try {
      await streamAssistantMessage(
        { message: text, dataset_version_id: scope.dataset, job_id: scope.job, upload_id: scope.upload },
        apply,
      );
    } catch (error) {
      setTurns((current) => {
        const next = [...current];
        const last = next[next.length - 1];
        if (last?.role === "assistant") next[next.length - 1] = { ...last, error: error instanceof Error ? error.message : "请求失败" };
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
                {scope.upload ? "当前导入" : scope.dataset ? "当前数据集" : scope.job ? "当前任务" : "未指定上下文"}
                {status.data.offline ? " · 离线模拟" : ""}
              </small>
            </div>
            <mdui-button variant="text" className="compact" onClick={() => setOpen(false)} aria-label="关闭助手">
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
                <div className="assistant-turn user" key={index}>{turn.text}</div>
              ) : (
                <div className="assistant-turn assistant" key={index}>
                  {turn.tools.length > 0 && (
                    <ul className="assistant-tools">
                      {turn.tools.map((tool, position) => (
                        <li key={position} className={tool.ok === false ? "failed" : tool.ok ? "ok" : "pending"}>
                          <span className="assistant-tool-name">{tool.name}</span>
                          <span className="assistant-tool-state">
                            {tool.ok === null ? "调用中…" : tool.ok ? "完成" : "失败"}
                          </span>
                        </li>
                      ))}
                    </ul>
                  )}
                  {turn.proposal && turn.proposal.kind === "import_mapping" && (
                    <div className="assistant-proposal">
                      <b>字段映射建议</b>
                      <dl>
                        <div><dt>通道</dt><dd>{(turn.proposal.mapping.channel_columns ?? []).join("、") || "—"}</dd></div>
                        <div><dt>标签列</dt><dd>{turn.proposal.mapping.label_column || "—"}</dd></div>
                        <div><dt>采样率</dt><dd>{turn.proposal.mapping.sample_rate_hz} Hz</dd></div>
                        <div><dt>窗口</dt><dd>{turn.proposal.mapping.window_length}</dd></div>
                        <div><dt>预计片段</dt><dd>{turn.proposal.preview.segments ?? "—"}</dd></div>
                        <div><dt>类别</dt><dd>{(turn.proposal.preview.classes ?? []).map((item) => item.name).join("、") || "—"}</dd></div>
                      </dl>
                      {onApplyProposal && turn.proposal.kind === applyProposalKind && turn.proposal.upload_id === scope.upload && (
                        <mdui-button variant="tonal" className="compact" onClick={() => onApplyProposal(turn.proposal!)}>
                          应用到导入表单
                        </mdui-button>
                      )}
                    </div>
                  )}
                  {turn.proposal && turn.proposal.kind === "training_plan" && (
                    <TrainingPlanCard
                      proposal={turn.proposal}
                      onApply={onApplyProposal}
                      canApply={Boolean(onApplyProposal) && turn.proposal.kind === applyProposalKind}
                    />
                  )}
                  {turn.text && <p>{turn.text}</p>}
                  {turn.error && <p className="assistant-error">{turn.error}</p>}
                  {!turn.text && !turn.error && turn.tools.length === 0 && <p className="muted">思考中…</p>}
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
            <mdui-button type="submit" variant="filled" disabled={busy || !input.trim()}>
              发送
            </mdui-button>
          </form>
        </section>
      )}
    </>
  );
}

function RecordActions({
  name,
  deleteNotice,
  onRename,
  onDelete,
}: {
  name: string;
  deleteNotice: string;
  onRename: (name: string) => Promise<void>;
  onDelete: () => Promise<void>;
}) {
  const [mode, setMode] = useState<"rename" | "delete" | null>(null);
  const [value, setValue] = useState("");
  const [error, setError] = useState("");
  const [pending, setPending] = useState(false);
  const matchesName = mode === "delete" && value === name;
  const canRename = mode === "rename" && value.trim().length > 0 && value.trim() !== name;
  const confirmDisabled = pending || (mode === "delete" ? !matchesName : !canRename);

  function open(nextMode: "rename" | "delete") {
    setValue(nextMode === "rename" ? name : "");
    setError("");
    setMode(nextMode);
  }

  async function confirm() {
    if (pending || (mode === "delete" && !matchesName) || (mode === "rename" && !canRename)) return;
    setPending(true);
    setError("");
    try {
      if (mode === "rename") await onRename(value.trim());
      else await onDelete();
      setMode(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "操作失败");
    } finally {
      setPending(false);
    }
  }

  return (
    <div className="record-actions" onClick={(event) => event.stopPropagation()} onKeyDown={(event) => event.stopPropagation()}>
      <mdui-dropdown trigger="click" placement="bottom-end">
        <mdui-button
          slot="trigger"
          variant="text"
          className="record-more compact"
          title="更多操作"
          aria-label={`更多操作：${name}`}
        >
          <span slot="icon">
            {createElement(MoreVertical, { size: 19, "aria-hidden": true })}
          </span>
        </mdui-button>
        <mdui-menu>
          <mdui-menu-item onClick={() => open("rename")}>重命名</mdui-menu-item>
          <mdui-menu-item onClick={() => open("delete")}>删除</mdui-menu-item>
        </mdui-menu>
      </mdui-dropdown>
      <mdui-dialog
        open={mode !== null}
        headline={mode === "delete" ? `删除${name}` : `重命名${name}`}
        close-on-esc={false}
        close-on-overlay-click={false}
        className={mode === "delete" ? "record-dialog record-delete-dialog" : "record-dialog"}
      >
        <div className="record-dialog-content">
          {mode === "delete" ? (
            <>
              <div className="record-delete-alert" role="alert">
                <strong>此操作无法撤销。</strong>
                <span>{deleteNotice}</span>
              </div>
              <p>输入项目名称以确认删除：</p>
              <mdui-text-field
                label="项目名称"
                variant="outlined"
                value={value}
                onInput={(event) => setValue((event.target as HTMLInputElement).value)}
                autocomplete="off"
              />
            </>
          ) : (
            <mdui-text-field
              label="名称"
              variant="outlined"
              value={value}
              maxlength={255}
              onInput={(event) => setValue((event.target as HTMLInputElement).value)}
              autocomplete="off"
            />
          )}
          {error && <div className="record-dialog-error" role="alert">{error}</div>}
        </div>
        <div slot="action" className="record-dialog-actions">
          <mdui-button variant="text" disabled={pending ? true : undefined} onClick={() => setMode(null)}>取消</mdui-button>
          <mdui-button
            variant="filled"
            className={mode === "delete" ? `record-delete-confirm ${confirmDisabled ? "confirm-disabled" : ""}` : ""}
            disabled={confirmDisabled ? true : undefined}
            onClick={confirm}
          >
            {pending ? "处理中…" : mode === "delete" ? "删除" : "保存"}
          </mdui-button>
        </div>
      </mdui-dialog>
    </div>
  );
}

function Login({ onLogin }: { onLogin: (user: User) => void }) {
  const [username, setUsername] = useState("admin");
  const [password, setPassword] = useState("");
  const [error, setError] = useState("");
  async function submit(e: FormEvent) {
    e.preventDefault();
    try {
      onLogin(await signIn(username, password));
    } catch (err) {
      setError(err instanceof Error ? err.message : "登录失败");
    }
  }
  return (
    <main className="login">
      <mdui-card variant="elevated" className="login-card">
        <div className="login-mark" aria-hidden="true">
          {createElement("mdui-icon-analytics")}
        </div>
        <h1>旋转机械故障诊断平台</h1>
        <p>数据版本、训练任务、评估结果和模型文件统一留存。</p>
        <form className="form" onSubmit={submit}>
          <mdui-text-field
            label="用户名"
            variant="outlined"
            value={username}
            autocomplete="username"
            onInput={(e) => setUsername((e.target as HTMLInputElement).value)}
          />
          <mdui-text-field
            label="密码"
            variant="outlined"
            type="password"
            toggle-password
            value={password}
            autocomplete="current-password"
            onInput={(e) => setPassword((e.target as HTMLInputElement).value)}
          />
          {error && <div className="error">{error}</div>}
          <mdui-button type="submit" variant="filled">
            {createElement("mdui-icon-login", { slot: "icon" })}
            登录
          </mdui-button>
        </form>
      </mdui-card>
    </main>
  );
}
function App() {
  const location = useLocation();
  const navigate = useNavigate();
  const [appearance, setAppearance] = useState(readAppearance);
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [drawerCollapsed, setDrawerCollapsed] = useState(false);
  const [isScrolled, setIsScrolled] = useState(false);
  const scrollRef = useRef<HTMLElement | null>(null);
  const appBarRef = useRef<HTMLElement | null>(null);
  const mobileAppBarRef = useRef<HTMLElement | null>(null);
  const viewportIsMobile = useRef(window.matchMedia("(max-width: 959px)").matches);
  const [user, setUser] = useState<User | null>(() => {
    const raw = localStorage.getItem("gearsense_user");
    return raw ? JSON.parse(raw) : null;
  });
  // A stored user record outlives an expired token, so the session is confirmed
  // against the API before any page renders.
  const [checkingSession, setCheckingSession] = useState(() => Boolean(localStorage.getItem("gearsense_token")));
  useEffect(() => {
    let cancelled = false;
    if (!localStorage.getItem("gearsense_token")) {
      setCheckingSession(false);
      return;
    }
    currentUser()
      .then((me) => {
        if (cancelled) return;
        localStorage.setItem("gearsense_user", JSON.stringify(me));
        setUser(me);
      })
      .catch(() => {
        if (cancelled) return;
        clearSession();
        setUser(null);
      })
      .finally(() => {
        if (!cancelled) setCheckingSession(false);
      });
    return () => {
      cancelled = true;
    };
  }, []);
  useEffect(() => {
    onUnauthorized(() => setUser(null));
    return () => onUnauthorized(null);
  }, []);
  const [importDraftActive, setImportDraftActive] = useState(false);
  const [assistantUpload, setAssistantUpload] = useState<string | null>(null);
  const [assistantProposal, setAssistantProposal] = useState<ImportProposal | null>(null);
  const [assistantPlan, setAssistantPlan] = useState<TrainingPlanProposal | null>(null);
  const clearProposal = useCallback(() => setAssistantProposal(null), []);
  const clearPlan = useCallback(() => setAssistantPlan(null), []);
  const routePage = routeToPage(location.pathname);
  const page: Page = user && (
    (routePage === "admin" && user.role !== "admin") ||
    (routePage === "workflow" && user.role === "viewer") ||
    (routePage === "dataset-import" && user.role === "viewer")
  ) ? "dashboard" : routePage;
  const pageTitle = nav.find(([id]) => id === page)?.[1] ?? "概览";
  const assistantParams = new URLSearchParams(location.search);
  const assistantDataset = assistantParams.get("dataset") ?? undefined;
  const assistantJob = assistantParams.get("job") ?? undefined;
  const assistantVisible = ASSISTANT_PAGES.has(page) || (page === "dataset-import" && Boolean(assistantUpload));
  const applyProposal = useCallback(
    (proposal: Proposal) => {
      if (proposal.kind === "import_mapping") {
        setAssistantProposal(proposal);
        return;
      }
      setAssistantPlan(proposal);
      // Applied from a result page: take the user to the form it fills in.
      if (page !== "workflow") {
        navigate(`/workflow?dataset=${encodeURIComponent(proposal.plan.dataset_version_id)}`);
      }
    },
    [navigate, page],
  );

  const assistantSuggestions =
    page === "dataset-import"
      ? ["帮我推断字段映射", "哪些列适合作为通道？"]
      : page === "jobs"
      ? assistantJob
        ? ["这次结果为什么不好？", "下一轮该怎么改？"]
        : ["有哪些数据集？"]
      : assistantDataset
        ? ["这个数据集的质量有什么问题？", "它能做什么？", "推荐一个训练配置"]
        : ["有哪些数据集？"];
  useEffect(() => {
    applyAppearance(appearance.theme, appearance.colorId);
  }, [appearance]);
  useEffect(() => {
    const scrollElement = scrollRef.current;
    if (!scrollElement) return;
    const updateScrollState = () => {
      const isMobile = window.matchMedia("(max-width: 959px)").matches;
      const appBar = isMobile ? mobileAppBarRef.current : appBarRef.current;
      if (!appBar) return;
      const title = scrollElement.querySelector<HTMLElement>(
        page === "dashboard" ? ".desktop-page-title" : ".page > .heading h2",
      );
      if (!title) {
        setIsScrolled(false);
        return;
      }
      const titleRect = title.getBoundingClientRect();
      const appBarBottom = appBar.getBoundingClientRect().bottom;
      const height = Math.max(titleRect.height, 1);
      const visibleHeight = Math.max(
        0,
        titleRect.bottom - Math.max(titleRect.top, appBarBottom),
      );
      const visibleRatio = Math.min(1, visibleHeight / height);
      title.style.opacity = String(visibleRatio);
      const titleIsCovered = titleRect.top < appBarBottom && visibleRatio <= 0.08;
      setIsScrolled((current) => current === titleIsCovered ? current : titleIsCovered);
    };
    scrollElement.addEventListener("scroll", updateScrollState, { passive: true });
    window.addEventListener("scroll", updateScrollState, { passive: true });
    window.addEventListener("resize", updateScrollState);
    updateScrollState();
    return () => {
      scrollElement.removeEventListener("scroll", updateScrollState);
      window.removeEventListener("scroll", updateScrollState);
      window.removeEventListener("resize", updateScrollState);
    };
  }, [user, page]);
  useEffect(() => {
    const title = scrollRef.current?.querySelector<HTMLElement>(
      page === "dashboard" ? ".desktop-page-title" : ".page > .heading h2",
    );
    if (title) title.style.opacity = "1";
    if (window.matchMedia("(max-width: 959px)").matches) {
      window.scrollTo(0, 0);
    } else if (scrollRef.current) {
      scrollRef.current.scrollTop = 0;
    }
    setIsScrolled(false);
  }, [location.pathname, page]);
  useEffect(() => {
    const mediaQuery = window.matchMedia("(max-width: 959px)");
    const syncDrawerToViewport = () => {
      const isMobile = mediaQuery.matches;
      if (isMobile === viewportIsMobile.current) return;
      viewportIsMobile.current = isMobile;
      setDrawerOpen(false);
      if (isMobile) setDrawerCollapsed(false);
    };
    mediaQuery.addEventListener("change", syncDrawerToViewport);
    window.addEventListener("resize", syncDrawerToViewport);
    return () => {
      mediaQuery.removeEventListener("change", syncDrawerToViewport);
      window.removeEventListener("resize", syncDrawerToViewport);
    };
  }, []);
  useEffect(() => {
    if (!drawerOpen) return;
    const closeOnEscape = (event: KeyboardEvent) => {
      if (event.key === "Escape") setDrawerOpen(false);
    };
    window.addEventListener("keydown", closeOnEscape);
    return () => window.removeEventListener("keydown", closeOnEscape);
  }, [drawerOpen]);
  const isLoginRoute = location.pathname === "/login";
  if (checkingSession) {
    return (
      <main className="login">
        <mdui-circular-progress />
      </main>
    );
  }
  if (!user) {
    if (!isLoginRoute) return <Navigate to="/login" replace />;
    return (
      <Login
        onLogin={(next) => {
          setUser(next);
          navigate("/", { replace: true });
        }}
      />
    );
  }
  if (isLoginRoute) return <Navigate to="/" replace />;
  function setPage(next: Page, skipImportPrompt = false) {
    if (!skipImportPrompt && page === "dataset-import" && next !== "dataset-import" && importDraftActive) {
      const leave = window.confirm("当前数据集导入尚未完成，离开页面会丢失已上传文件和映射设置。确定离开吗？");
      if (!leave) return;
      setImportDraftActive(false);
    }
    navigate(next === "dashboard" ? "/" : `/${next}`);
    if (window.matchMedia("(max-width: 959px)").matches) {
      setDrawerOpen(false);
    }
  }
  function logout() {
    clearSession();
    setUser(null);
    navigate("/login", { replace: true });
  }
  function closeMobileDrawer() {
    setDrawerOpen(false);
  }
  const visibleNav = nav.filter(
    ([id]) =>
      (id !== "admin" || user.role === "admin") &&
      (id !== "workflow" || user.role !== "viewer") &&
      (id !== "dataset-import" || user.role !== "viewer"),
  );
  const navigationItems = visibleNav.map(([id, label, icon]) => (
    <mdui-list-item
      active={page === id}
      onClick={() => setPage(id)}
      key={id}
      title={label}
    >
      <NavIcon name={icon} />
      <span className="nav-label">{label}</span>
    </mdui-list-item>
  ));
  return (
    <div className={`app-shell${drawerCollapsed ? " drawer-collapsed" : ""}`}>
      <aside className="desktop-drawer" aria-label="主导航">
        <div className="drawer-brand">
          <mdui-avatar label="GearSense">
            {createElement("mdui-icon-analytics")}
          </mdui-avatar>
          <div className="brand-copy">
            <b>GearSense</b>
            <span>旋转机械诊断</span>
          </div>
        </div>
        <mdui-divider />
        <mdui-list>{navigationItems}</mdui-list>
        <div className="drawer-footer">
          <mdui-button-icon
            aria-label={drawerCollapsed ? "展开导航栏" : "收起导航栏"}
            title={drawerCollapsed ? "展开导航栏" : "收起导航栏"}
            onClick={() => setDrawerCollapsed((collapsed) => !collapsed)}
          >
            {createElement(drawerCollapsed ? ChevronRight : ChevronLeft, { size: 20 })}
          </mdui-button-icon>
        </div>
      </aside>
      <div className="app-content-region">
      <mdui-top-app-bar ref={appBarRef} className={`desktop-app-bar${isScrolled ? " is-scrolled" : ""}`} variant="small">
        {isScrolled && <mdui-top-app-bar-title>{pageTitle}</mdui-top-app-bar-title>}
        <div className="app-bar-spacer" />
        <div className="top-bar-actions">
          <mdui-dropdown placement="bottom-end">
            <mdui-button-icon slot="trigger" aria-label="选择主题色" className="top-bar-icon">
              {createElement("mdui-icon-palette")}
            </mdui-button-icon>
            <mdui-menu>
              <mdui-menu-item disabled>主题色</mdui-menu-item>
              {COLOR_PRESETS.map((preset) => (
                <mdui-menu-item key={preset.id} onClick={() => setAppearance((current) => ({ ...current, colorId: preset.id as ColorPresetId }))}>
                  <span slot="icon" className="color-swatch" style={{ backgroundColor: preset.hex }} />
                  {preset.label}
                  {appearance.colorId === preset.id && <span slot="end-icon">{createElement("mdui-icon-check")}</span>}
                </mdui-menu-item>
              ))}
            </mdui-menu>
          </mdui-dropdown>
          <mdui-dropdown placement="bottom-end">
            <mdui-button-icon slot="trigger" aria-label="切换主题模式" className="top-bar-icon"><ThemeIcon theme={appearance.theme} /></mdui-button-icon>
            <mdui-menu>
              {(["light", "dark", "auto"] as const).map((theme) => (
                <mdui-menu-item key={theme} onClick={() => setAppearance((current) => ({ ...current, theme }))}>
                  {theme === "light" ? createElement("mdui-icon-light-mode", { slot: "icon" }) : theme === "dark" ? createElement("mdui-icon-dark-mode", { slot: "icon" }) : createElement("mdui-icon-brightness-auto", { slot: "icon" })}
                  {theme === "light" ? "浅色模式" : theme === "dark" ? "深色模式" : "跟随系统"}
                  {appearance.theme === theme && <span slot="end-icon">{createElement("mdui-icon-check")}</span>}
                </mdui-menu-item>
              ))}
            </mdui-menu>
          </mdui-dropdown>
          <mdui-dropdown placement="bottom-end">
            <mdui-button-icon slot="trigger" aria-label="打开账户菜单" className="account-trigger"><mdui-avatar label={user.username}>{createElement("mdui-icon-person")}</mdui-avatar></mdui-button-icon>
            <mdui-menu>
              <mdui-menu-item onClick={() => setPage("profile")}>{createElement("mdui-icon-account-circle", { slot: "icon" })}账户详情</mdui-menu-item>
              <mdui-divider />
              <mdui-menu-item onClick={logout}>{createElement("mdui-icon-logout", { slot: "icon" })}退出登录</mdui-menu-item>
            </mdui-menu>
          </mdui-dropdown>
        </div>
      </mdui-top-app-bar>
      <mdui-layout className="app-layout">
      <mdui-top-app-bar ref={mobileAppBarRef} className={`mobile-app-bar${isScrolled ? " is-scrolled" : ""}`} variant="small" scroll-behavior="elevate">
        <mdui-button-icon
          aria-label="打开导航菜单"
          onClick={() => setDrawerOpen((open) => !open)}
        >
          {createElement("mdui-icon-menu")}
        </mdui-button-icon>
        {isScrolled && <mdui-top-app-bar-title>{pageTitle}</mdui-top-app-bar-title>}
        <div className="app-bar-spacer" />
        <div className="top-bar-actions">
          <mdui-dropdown placement="bottom-end">
            <mdui-button-icon
              slot="trigger"
              aria-label="选择主题色"
              className="top-bar-icon"
            >
              {createElement("mdui-icon-palette")}
            </mdui-button-icon>
            <mdui-menu>
              <mdui-menu-item disabled>主题色</mdui-menu-item>
              {COLOR_PRESETS.map((preset) => (
                <mdui-menu-item
                  key={preset.id}
                  onClick={() =>
                    setAppearance((current) => ({
                      ...current,
                      colorId: preset.id as ColorPresetId,
                    }))
                  }
                >
                  <span
                    slot="icon"
                    className="color-swatch"
                    style={{ backgroundColor: preset.hex }}
                  />
                  {preset.label}
                  {appearance.colorId === preset.id && (
                    <span slot="end-icon">
                      {createElement("mdui-icon-check")}
                    </span>
                  )}
                </mdui-menu-item>
              ))}
            </mdui-menu>
          </mdui-dropdown>
          <mdui-dropdown placement="bottom-end">
            <mdui-button-icon
              slot="trigger"
              aria-label="切换主题模式"
              className="top-bar-icon"
            >
              <ThemeIcon theme={appearance.theme} />
            </mdui-button-icon>
            <mdui-menu>
              <mdui-menu-item
                onClick={() =>
                  setAppearance((current) => ({ ...current, theme: "light" }))
                }
              >
                {createElement("mdui-icon-light-mode", { slot: "icon" })}
                浅色模式
                {appearance.theme === "light" && (
                  <span slot="end-icon">
                    {createElement("mdui-icon-check")}
                  </span>
                )}
              </mdui-menu-item>
              <mdui-menu-item
                onClick={() =>
                  setAppearance((current) => ({ ...current, theme: "dark" }))
                }
              >
                {createElement("mdui-icon-dark-mode", { slot: "icon" })}
                深色模式
                {appearance.theme === "dark" && (
                  <span slot="end-icon">
                    {createElement("mdui-icon-check")}
                  </span>
                )}
              </mdui-menu-item>
              <mdui-menu-item
                onClick={() =>
                  setAppearance((current) => ({ ...current, theme: "auto" }))
                }
              >
                {createElement("mdui-icon-brightness-auto", { slot: "icon" })}
                跟随系统
                {appearance.theme === "auto" && (
                  <span slot="end-icon">
                    {createElement("mdui-icon-check")}
                  </span>
                )}
              </mdui-menu-item>
            </mdui-menu>
          </mdui-dropdown>
          <mdui-dropdown placement="bottom-end">
            <mdui-button-icon
              slot="trigger"
              aria-label="打开账户菜单"
              className="account-trigger"
            >
              <mdui-avatar label={user.username}>
                {createElement("mdui-icon-person")}
              </mdui-avatar>
            </mdui-button-icon>
            <mdui-menu>
              <mdui-menu-item onClick={() => setPage("profile")}>
                {createElement("mdui-icon-account-circle", { slot: "icon" })}
                账户详情
              </mdui-menu-item>
              <mdui-divider />
              <mdui-menu-item onClick={logout}>
                {createElement("mdui-icon-logout", { slot: "icon" })}
                退出登录
              </mdui-menu-item>
            </mdui-menu>
          </mdui-dropdown>
        </div>
      </mdui-top-app-bar>
      <button
        type="button"
        className={`mobile-drawer-backdrop${drawerOpen ? " is-open" : ""}`}
        aria-label="关闭导航菜单"
        aria-hidden={!drawerOpen}
        tabIndex={drawerOpen ? 0 : -1}
        onClick={closeMobileDrawer}
      />
      <aside
        className={`mobile-navigation-drawer${drawerOpen ? " is-open" : ""}`}
        aria-label="主导航"
        aria-hidden={!drawerOpen}
      >
        <div className="drawer-brand">
          <mdui-avatar label="GearSense">
            {createElement("mdui-icon-analytics")}
          </mdui-avatar>
          <div>
            <b>GearSense</b>
            <span>旋转机械诊断</span>
          </div>
          <mdui-button-icon
            className="mobile-drawer-close"
            aria-label="关闭导航菜单"
            title="关闭导航菜单"
            onClick={closeMobileDrawer}
          >
            {createElement(X, { size: 20 })}
          </mdui-button-icon>
        </div>
        <mdui-divider />
        <mdui-list>{navigationItems}</mdui-list>
        <div className="drawer-footer">
          <mdui-button variant="text" onClick={logout}>
            {createElement("mdui-icon-logout", { slot: "icon" })}
            退出登录
          </mdui-button>
        </div>
      </aside>
      <mdui-layout-main id="app-scroll" className="app-main app-scroll" ref={scrollRef}>
        {page === "dashboard" && <div className="desktop-page-title">{pageTitle}</div>}
        {page === "dashboard" && (
          <Dashboard go={setPage} canTrain={user.role !== "viewer"} />
        )}
        {page === "datasets" && <Datasets user={user} onImport={() => setPage("dataset-import")} onTrain={(datasetId, selection) => {
          const params = new URLSearchParams({ dataset: datasetId });
          selection.classes.forEach((value) => params.append("class", value));
          selection.groups.forEach((value) => params.append("group", value));
          if (Object.keys(selection.metadata).length) params.set("meta", JSON.stringify(selection.metadata));
          navigate(`/workflow?${params.toString()}`);
        }} />}
        {page === "dataset-import" && (
          <DatasetImportWizard
            user={user}
            onBack={() => setPage("datasets")}
            onComplete={() => { setImportDraftActive(false); setPage("datasets", true); }}
            onDirtyChange={setImportDraftActive}
            onUploadChange={setAssistantUpload}
            appliedProposal={assistantProposal}
            onProposalApplied={clearProposal}
          />
        )}
        {page === "workflow" && (
          <Workflow
            onSubmitted={() => setPage("jobs")}
            appliedPlan={assistantPlan}
            onPlanApplied={clearPlan}
          />
        )}
        {page === "jobs" && <Jobs user={user} />}
        {page === "models" && <Models />}
        {page === "predict" && <Predict />}
        {page === "profile" && <Profile user={user} />}
        {page === "admin" && <Admin />}
      </mdui-layout-main>
    </mdui-layout>
      {assistantVisible && (
        <AssistantPanel
          scope={{ dataset: assistantDataset, job: assistantJob, upload: assistantUpload ?? undefined }}
          suggestions={assistantSuggestions}
          onApplyProposal={
            page === "dataset-import" || page === "workflow" || page === "jobs" ? applyProposal : undefined
          }
          applyProposalKind={
            page === "dataset-import" ? "import_mapping" : page === "workflow" || page === "jobs" ? "training_plan" : undefined
          }
        />
      )}
      </div>
    </div>
  );
}

function Dashboard({
  go,
  canTrain,
}: {
  go: (page: Page) => void;
  canTrain: boolean;
}) {
  const datasets = useQuery({
    queryKey: ["datasets"],
    queryFn: () => request<Dataset[]>("/api/v1/datasets/versions"),
  });
  const jobs = useQuery({
    queryKey: ["jobs"],
    queryFn: () => request<Job[]>("/api/v1/jobs"),
  });
  return (
    <section className="page">
      <div className="hero">
        <div>
          <h2>从数据到诊断结果，一条工作流完成。</h2>
          <p>数据版本、参数、评估指标和模型文件都留在可追溯的任务记录里。</p>
        </div>
        {canTrain && (
          <mdui-button variant="filled" onClick={() => go("workflow")}>
            {createElement("mdui-icon-auto-awesome", { slot: "icon" })}
            开始训练
          </mdui-button>
        )}
      </div>
      <div className="stats">
        <Stat label="数据集版本" value={datasets.data?.length ?? 0} />
        <Stat label="训练任务" value={jobs.data?.length ?? 0} />
        <Stat
          label="已完成"
          value={jobs.data?.filter((j) => j.status === "completed").length ?? 0}
        />
        <Stat
          label="失败任务"
          value={jobs.data?.filter((j) => j.status === "failed").length ?? 0}
        />
      </div>
      <div className="grid">
        <Panel title="最近任务">
          <div className="list">
            {jobs.data?.slice(0, 5).map((job) => (
              <div className="row" key={job.id}>
                <div>
                  <b>{job.config.name ?? job.id.slice(0, 8)}</b>
                  <small>
                    {job.config.dataset_name ?? job.config.dataset_id} ·{" "}
                    {job.stage}
                  </small>
                </div>
                <span className={`status ${job.status}`}>
                  {job.status === "running" ? `${job.progress}%` : job.status}
                </span>
              </div>
            ))}
          </div>
        </Panel>
        <Panel title="使用路径">
          <div className="path">
            <p>
              <Database size={17} />
              登记或上传数据版本
            </p>
            <p>
              <Settings2 size={17} />
              按步骤配置训练工作流
            </p>
            <p>
              <BarChart3 size={17} />
              查看评估并注册模型
            </p>
          </div>
        </Panel>
      </div>
    </section>
  );
}
function Stat({ label, value }: { label: string; value: string | number }) {
  return (
    <div className="stat">
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}

function Datasets({ user, onImport, onTrain }: { user: User; onImport: () => void; onTrain: (datasetId: string, selection: { classes: string[]; groups: string[]; metadata: Record<string, string> }) => void }) {
  const navigate = useNavigate();
  const location = useLocation();
  const data = useQuery({
    queryKey: ["datasets"],
    queryFn: () => request<Dataset[]>("/api/v1/datasets/versions"),
  });
  const [selected, setSelected] = useState(() => new URLSearchParams(location.search).get("dataset") ?? "");
  const select = (id: string) => {
    setSelected(id);
    navigate(id ? `/datasets?dataset=${encodeURIComponent(id)}` : "/datasets", { replace: true });
  };
  const detail = useQuery({
    queryKey: ["dataset", selected],
    queryFn: () => request<Dataset>(`/api/v1/datasets/${selected}`),
    enabled: Boolean(selected),
  });
  return (
    <section className="page">
      <div className="heading">
        <div>
          <h2>数据总览</h2>
          <p>查看已登记的数据集版本、类别分布、切分统计和信号预览。</p>
        </div>
        {user.role !== "viewer" && <mdui-button variant="filled" onClick={onImport}>{createElement("mdui-icon-upload", { slot: "icon" })}导入数据集</mdui-button>}
      </div>
      <Panel title="已登记版本">
        <div className="list">
          {data.data?.length ? data.data.map((item) => (
            <div
              className={`row selectable ${selected === item.id ? "selected" : ""}`}
              key={item.id}
              onClick={() => select(item.id)}
              onKeyDown={(event) => {
                if (event.key === "Enter" || event.key === " ") {
                  event.preventDefault();
                  select(item.id);
                }
              }}
              role="button"
              tabIndex={0}
              aria-current={selected === item.id ? "true" : undefined}
            >
              <div className="dataset-version-copy"><b>{item.name}</b><small>{item.dataset_id} · {item.version} · {item.source_type}</small></div>
              <div className="row-actions">
                <span className="status completed">{item.status}</span>
                {(user.role === "admin" || item.owner_id === user.id) && user.role !== "viewer" && (
                  <RecordActions
                    name={item.name}
                    deleteNotice={item.source_type === "browser_upload" ? "应用保存的上传文件也会删除；外部挂载目录不会改动。" : "仅删除数据集记录；外部挂载或历史数据文件不会改动。"}
                    onRename={async (name) => {
                      await request(`/api/v1/datasets/${item.id}`, { method: "PATCH", body: JSON.stringify({ name }) });
                      await Promise.all([data.refetch(), detail.refetch()]);
                    }}
                    onDelete={async () => {
                      await request(`/api/v1/datasets/${item.id}`, { method: "DELETE" });
                      if (selected === item.id) select("");
                      await data.refetch();
                    }}
                  />
                )}
              </div>
            </div>
          )) : <Notice>还没有登记的数据集版本。点击右上角开始导入。</Notice>}
        </div>
      </Panel>
      {selected && detail.data && <DatasetDetail key={selected} dataset={detail.data} canTrain={user.role !== "viewer"} onTrain={(selection) => onTrain(selected, selection)} />}
    </section>
  );
}

function ProgressDialog({
  open,
  title,
  detail,
  onCancel,
}: {
  open: boolean;
  title: string;
  detail: string;
  onCancel: () => void;
}) {
  const [seconds, setSeconds] = useState(0);
  useEffect(() => {
    if (!open) return;
    setSeconds(0);
    const timer = window.setInterval(() => setSeconds((value) => value + 1), 1000);
    return () => window.clearInterval(timer);
  }, [open, title]);
  return (
    <mdui-dialog
      open={open}
      headline={title}
      description={detail}
      close-on-esc={false}
      close-on-overlay-click={false}
      className="progress-dialog"
    >
      <div className="progress-body">
        <mdui-circular-progress />
        <span className="progress-elapsed" aria-live="polite">
          已等待 {seconds} 秒
        </span>
      </div>
      <div slot="action" className="progress-actions">
        <mdui-button variant="text" onClick={onCancel}>取消等待</mdui-button>
      </div>
    </mdui-dialog>
  );
}

function DatasetImportWizard({
  user,
  onBack,
  onComplete,
  onDirtyChange,
  onUploadChange,
  appliedProposal,
  onProposalApplied,
}: {
  user: User;
  onBack: () => void;
  onComplete: () => void;
  onDirtyChange: (dirty: boolean) => void;
  onUploadChange: (uploadId: string | null) => void;
  appliedProposal: ImportProposal | null;
  onProposalApplied: () => void;
}) {
  const [mode, setMode] = useState<"mounted" | "upload">("upload");
  const [name, setName] = useState("");
  const [datasetId, setDatasetId] = useState("");
  const [version, setVersion] = useState("v1");
  const [path, setPath] = useState("");
  const [file, setFile] = useState<File | null>(null);
  const fileInput = useRef<HTMLInputElement>(null);
  const [probe, setProbe] = useState<DatasetProbe | null>(null);
  const [uploadId, setUploadId] = useState("");
  const [selectedFiles, setSelectedFiles] = useState<string[]>([]);
  const [previewFile, setPreviewFile] = useState("");
  const [fileSearch, setFileSearch] = useState("");
  const [fileMetadata, setFileMetadata] = useState<Record<string, { label?: string; group?: string; [key: string]: any }>>({});
  const [channelMetadata, setChannelMetadata] = useState<Record<string, { name?: string; role?: string; unit?: string }>>({});
  const [mapping, setMapping] = useState<Record<string, any>>({
    channel_columns: [],
    label_column: "",
    sample_rate_hz: 25600,
    window_length: 2048,
    hop_length: 1024,
    default_label: "",
  });
  const [advancedMapping, setAdvancedMapping] = useState("");
  const [taskType, setTaskType] = useState<"single" | "multilabel">("single");
  const [message, setMessage] = useState("");
  const [step, setStep] = useState(1);
  const [processedPreview, setProcessedPreview] = useState<DatasetPreview | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [waiting, setWaiting] = useState<{ title: string; detail: string } | null>(null);
  const waitAbort = useRef<AbortController | null>(null);
  const draftActive = Boolean(file || uploadId || probe || processedPreview || name.trim() || datasetId.trim() || path.trim());
  useEffect(() => {
    onDirtyChange(draftActive);
  }, [draftActive, onDirtyChange]);
  useEffect(() => {
    onUploadChange(uploadId || null);
    return () => onUploadChange(null);
  }, [uploadId, onUploadChange]);
  useEffect(() => {
    if (!draftActive) return;
    const handleBeforeUnload = (event: BeforeUnloadEvent) => {
      event.preventDefault();
      event.returnValue = "";
    };
    window.addEventListener("beforeunload", handleBeforeUnload);
    return () => window.removeEventListener("beforeunload", handleBeforeUnload);
  }, [draftActive]);
  const activeProbeFile = probe?.files.find((item) => item.file === previewFile) ?? probe?.files[0];
  const availableColumns = activeProbeFile?.numeric_columns ?? [];
  const allFiles = probe?.files ?? [];
  const visibleFiles = allFiles.filter((item) => item.file.toLowerCase().includes(fileSearch.toLowerCase()));
  function updateMapping(key: string, value: any) {
    setMapping((current) => ({ ...current, [key]: value }));
  }
  function changeTaskType(value: "single" | "multilabel") {
    setTaskType(value);
    updateMapping("task_type", value);
    setFileMetadata((current) =>
      Object.fromEntries(
        allFiles.map((item) => {
          const currentLabel = current[item.file]?.label ?? "";
          const singleSuggestion = item.suggested_label || "";
          const multiSuggestion = (item.suggested_labels ?? []).join("＋");
          const keepManual =
            currentLabel && currentLabel !== singleSuggestion && currentLabel !== multiSuggestion;
          const label = keepManual
            ? currentLabel
            : value === "multilabel"
              ? multiSuggestion || singleSuggestion
              : singleSuggestion;
          return [item.file, { ...current[item.file], label }];
        }),
      ),
    );
  }
  async function uploadAndProbe() {
    if (!file) throw new Error("请选择 ZIP、CSV、TXT、MATLAB .m 或 NPY 文件");
    const session = await createUpload(file.name);
    await uploadFile(session.upload_url, file);
    const result = await probeUpload(session.upload_id);
    setUploadId(session.upload_id);
    setProbe(result);
    const eligible = result.files.filter((item) => !item.error);
    const first = eligible[0] ?? result.files[0];
    const vibrationColumns = (first?.numeric_columns ?? []).filter((column) => /vib|accel|accelerat/i.test(column));
    const defaultSignalColumns = vibrationColumns.length ? vibrationColumns : (first?.numeric_columns ?? []).slice(0, 8);
    setSelectedFiles(eligible.map((item) => item.file));
    setPreviewFile(first?.file ?? "");
    setFileMetadata(Object.fromEntries(eligible.map((item) => [item.file, { label: item.suggested_label || "", group: item.file.replace(/\.[^.]+$/, ""), ...(item.suggested_metadata ?? {}) }])));
    setChannelMetadata(Object.fromEntries((first?.numeric_columns ?? []).map((column) => {
      const lower = column.toLowerCase();
      const role = /vib|accel|accelerat/.test(lower) ? "vibration" : /speed|rpm/.test(lower) ? "speed" : /torque/.test(lower) ? "torque" : "signal";
      const name = column.replace(/^motor_vibration_/, "Motor vibration ").replace(/^gearbox_vibration_/, "Gearbox vibration ").replace(/_/g, " ");
      return [column, { name, role, unit: role === "vibration" ? "g" : role === "torque" ? "Nm" : "" }];
    })));
    if (result.hints?.[0]?.sample_rate_hz) updateMapping("sample_rate_hz", result.hints[0].sample_rate_hz);
    updateMapping("channel_columns", defaultSignalColumns);
    setStep(2);
    return { uploadId: session.upload_id, probe: result };
  }
  useEffect(() => {
    if (!appliedProposal) return;
    const proposed = appliedProposal.mapping;
    setTaskType(proposed.task_type === "multilabel" ? "multilabel" : "single");
    setMapping((current) => ({
      ...current,
      task_type: proposed.task_type,
      channel_columns: proposed.channel_columns ?? [],
      label_column: proposed.label_column ?? "",
      sample_rate_hz: proposed.sample_rate_hz ?? current.sample_rate_hz,
      window_length: proposed.window_length ?? current.window_length,
      hop_length: proposed.hop_length ?? current.hop_length,
    }));
    if (Object.keys(appliedProposal.file_labels ?? {}).length) {
      setFileMetadata((current) => {
        const next = { ...current };
        for (const [name, label] of Object.entries(appliedProposal.file_labels)) {
          next[name] = { ...(next[name] ?? {}), label };
        }
        return next;
      });
    }
    if (Object.keys(appliedProposal.channel_roles ?? {}).length) {
      setChannelMetadata((current) => {
        const next = { ...current };
        for (const [column, role] of Object.entries(appliedProposal.channel_roles)) {
          next[column] = { ...(next[column] ?? {}), role };
        }
        return next;
      });
    }
    setMessage("已应用助手建议的映射，请核对后再继续。");
    setStep(2);
    onProposalApplied();
  }, [appliedProposal, onProposalApplied]);

  async function withProgress<T>(
    title: string,
    detail: string,
    task: (signal: AbortSignal) => Promise<T>,
  ): Promise<T | null> {
    const controller = new AbortController();
    waitAbort.current = controller;
    setWaiting({ title, detail });
    setMessage("");
    try {
      return await task(controller.signal);
    } catch (error) {
      if (controller.signal.aborted) {
        setMessage("已取消等待。");
        return null;
      }
      throw error;
    } finally {
      waitAbort.current = null;
      setWaiting(null);
    }
  }

  function configuredMapping() {
    const currentFiles = selectedFiles.length ? selectedFiles : allFiles.map((item) => item.file);
    let result: Record<string, any> = { ...mapping, task_type: taskType, files: currentFiles, file_metadata: fileMetadata, channel_metadata: channelMetadata };
    if (advancedMapping.trim()) {
      try { result = { ...result, ...JSON.parse(advancedMapping) }; }
      catch { throw new Error("高级映射 JSON 格式不正确"); }
    }
    return result;
  }
  async function makePreview(advance = true, automatic = false) {
    if (mode === "mounted") { if (advance) setStep(3); return; }
    if (!uploadId || !probe) throw new Error("请先上传并探测数据");
    const payload = { ...configuredMapping(), preview_only: true, preview_max_samples: 65536, preview_max_files: 12 };
    const result = automatic
      ? await previewUpload(uploadId, payload)
      : await withProgress("正在生成预览", "后端正在按当前映射归一化文件并统计分段，请稍等。", (signal) =>
          previewUpload(uploadId, payload, signal),
        );
    if (!result) return; // the user stopped waiting
    setProcessedPreview(result);
    if (advance) setStep(3);
  }
  const mappingFingerprint = JSON.stringify({ mapping, selectedFiles, fileMetadata, channelMetadata, advancedMapping });
  useEffect(() => {
    if (step !== 2 || mode !== "upload" || !uploadId || !probe) return;
    const timer = window.setTimeout(() => {
      void makePreview(false, true).catch((err) => setMessage(err instanceof Error ? err.message : "预览失败"));
    }, 700);
    return () => window.clearTimeout(timer);
  }, [step, mode, uploadId, probe, mappingFingerprint]);
  async function submit(e: FormEvent) {
    e.preventDefault();
    if (step !== 3) return;
    setMessage("");
    try {
      const id = datasetId || name.toLowerCase().trim().replace(/\s+/g, "-");
      if (mode === "mounted") {
        await request("/api/v1/datasets/import", {
          method: "POST",
          body: JSON.stringify({
            dataset_id: id,
            name,
            version,
            path,
            checksum: true,
            sample_rate_hz: Number(mapping.sample_rate_hz) || undefined,
          }),
        });
      } else {
        const prepared = probe ? { uploadId, probe } : await uploadAndProbe();
        const currentUploadId = prepared.uploadId;
        const configured = configuredMapping();
        const registered = await withProgress(
          "正在登记数据集",
          "后端正在写入信号文件、生成清单并登记版本，请不要关闭页面。",
          (signal) =>
            completeUpload(currentUploadId, { dataset_id: id, version, name, mapping: configured }, signal),
        );
        if (!registered) {
          setMessage("已停止等待。导入可能仍在后台完成，可稍后在数据总览查看。");
          return;
        }
      }
      setMessage("数据集版本已登记");
      setName("");
      setDatasetId("");
      setPath("");
      setFile(null);
      setProbe(null);
      setUploadId("");
      setSelectedFiles([]);
      setPreviewFile("");
      setFileSearch("");
      setFileMetadata({});
      setChannelMetadata({});
      setMapping({ channel_columns: [], label_column: "", sample_rate_hz: 25600, window_length: 2048, hop_length: 1024, default_label: "" });
      setTaskType("single");
      setAdvancedMapping("");
      setProcessedPreview(null);
      setStep(1);
      onComplete();
    } catch (err) {
      setMessage(err instanceof Error ? err.message : "导入失败");
    } finally {
      setSubmitting(false);
    }
  }
  return (
    <section className="page">
      <ProgressDialog
        open={waiting !== null}
        title={waiting?.title ?? ""}
        detail={waiting?.detail ?? ""}
        onCancel={() => waitAbort.current?.abort()}
      />
      <div className="heading">
        <div>
          <h2>导入数据集</h2>
          <p>按步骤上传、识别、映射并确认规范化结果，确认无误后才会登记为数据集版本。</p>
        </div>
        <mdui-button variant="outlined" onClick={onBack}>{createElement("mdui-icon-arrow-back", { slot: "icon" })}返回数据集概览</mdui-button>
      </div>
      <div className="wizard-steps" aria-label="导入步骤">
        {["基本信息", "文件识别与映射", "结果确认"].map((label, index) => <div className={`wizard-step ${step === index + 1 ? "active" : ""} ${step > index + 1 ? "done" : ""}`} key={label}><span>{index + 1}</span><b>{label}</b></div>)}
      </div>
      <div className="grid dataset-page-layout">
        {user.role !== "viewer" ? (
          <Panel title={step === 1 ? "1. 基本信息与数据源" : step === 2 ? "2. 文件识别与字段映射" : "3. 结果确认"}>
            <div className="segmented">
              <mdui-button
                variant={mode === "upload" ? "tonal" : "outlined"}
                className={mode === "upload" ? "active" : ""}
                onClick={() => setMode("upload")}
              >
                {createElement("mdui-icon-upload", { slot: "icon" })}
                浏览器 ZIP 上传
              </mdui-button>
              <mdui-button
                variant={mode === "mounted" ? "tonal" : "outlined"}
                className={mode === "mounted" ? "active" : ""}
                onClick={() => setMode("mounted")}
              >
                {createElement("mdui-icon-storage", { slot: "icon" })}
                服务器目录登记
              </mdui-button>
            </div>
            <form className="form" onSubmit={submit}>
              <mdui-text-field
                label="显示名称"
                variant="outlined"
                value={name}
                onInput={(e) => setName((e.target as HTMLInputElement).value)}
                required
              />
              <mdui-text-field
                label="数据集 ID"
                variant="outlined"
                value={datasetId}
                onInput={(e) =>
                  setDatasetId((e.target as HTMLInputElement).value)
                }
                placeholder="例如 custom-bearing"
              />
              <mdui-text-field
                label="版本"
                variant="outlined"
                value={version}
                onInput={(e) =>
                  setVersion((e.target as HTMLInputElement).value)
                }
                required
              />
              {mode === "upload" ? (
                <div className="file-picker">
                  <input
                    ref={fileInput}
                    className="file-input"
                    type="file"
                    accept=".zip,.csv,.txt,.m,.npy,.npz,.mat"
                    onChange={(e) => { setFile(e.target.files?.[0] ?? null); setProbe(null); setUploadId(""); setSelectedFiles([]); setFileMetadata({}); setPreviewFile(""); }}
                  />
                  <mdui-button
                    variant="outlined"
                    type="button"
                    onClick={() => fileInput.current?.click()}
                  >
                    {createElement("mdui-icon-folder-open", { slot: "icon" })}
                    {file?.name ?? "选择数据文件或 ZIP"}
                  </mdui-button>
                  <small>
                    {createElement("mdui-icon-archive", { slot: "icon" })}
                    可上传单文件，也可上传包含多个 CSV/TXT/MATLAB 文件的 ZIP
                  </small>
                </div>
              ) : (
                <mdui-text-field
                  label="服务器路径"
                  variant="outlined"
                  value={path}
                  onInput={(e) => setPath((e.target as HTMLInputElement).value)}
                  placeholder="/data/imports/example"
                  required
                />
              )}
              {mode === "upload" && file && !probe && (
                <mdui-button type="button" variant="outlined" onClick={() => void (async () => { try { setMessage("正在探测文件…"); await uploadAndProbe(); setMessage("探测完成，请确认字段映射"); } catch (err) { setMessage(err instanceof Error ? err.message : "探测失败"); } })()}>
                  {createElement("mdui-icon-search", { slot: "icon" })}
                  上传并探测字段
                </mdui-button>
              )}
              {step === 2 && mode === "upload" && probe && (
                <div className="dataset-mapper">
                  <div className="mapper-toolbar">
                    <b>字段映射</b>
                    <small>{probe.file_count} 个可读数据文件 / 压缩包共 {probe.tree_file_count} 个文件 · {probe.supported_suffixes.join("、")}</small>
                  </div>
                  {probe.hints?.map((hint) => <div className="dataset-detection" key={hint.id}><b>自动识别：{hint.name}</b><span>置信度 {Math.round(hint.confidence * 100)}% · 建议采样率 {hint.sample_rate_hz} Hz</span><small>建议通道：{hint.channels?.join(" / ")}；文件名类别关键词：{hint.fault_tokens?.join("、")}</small></div>)}
                  <details className="archive-tree"><summary>压缩包完整目录结构（{probe.tree.length} 项）</summary><div className="tree-list">{probe.tree.map((entry) => <div className={!entry.supported && entry.type === "file" ? "unsupported" : ""} key={entry.path}><code>{entry.type === "directory" ? "▸ " : "  "}{entry.path}</code><small>{entry.type === "file" ? `${(entry.size_bytes / 1024).toFixed(1)} KB${entry.supported ? " · 可识别" : " · 暂不解析"}` : "目录"}</small></div>)}</div></details>
                  <label>参与导入的文件
                    <div className="mapper-toolbar"><input value={fileSearch} onChange={(event) => setFileSearch(event.target.value)} placeholder="按文件名或目录筛选" /><span><button type="button" className="text-action" onClick={() => setSelectedFiles((current) => [...new Set([...current, ...visibleFiles.filter((item) => !item.error).map((item) => item.file)])])}>全选筛选结果</button><button type="button" className="text-action" onClick={() => setSelectedFiles((current) => current.filter((value) => !visibleFiles.some((item) => item.file === value)))}>取消筛选结果</button></span></div>
                    <div className="check-grid">
                      {visibleFiles.map((item) => <label className="check-item" key={item.file}><input type="checkbox" checked={selectedFiles.includes(item.file)} disabled={Boolean(item.error)} onChange={(event) => setSelectedFiles((current) => event.target.checked ? [...current, item.file] : current.filter((value) => value !== item.file))} />{item.file}{taskType === "multilabel" ? (item.suggested_labels?.length ? ` · ${item.suggested_labels.join("＋")}` : "") : item.suggested_label ? ` · ${item.suggested_label}` : ""}{item.error ? `（${item.error}）` : ""}</label>)}
                    </div>
                  </label>
                  <label>预览文件<select value={activeProbeFile?.file ?? ""} onChange={(event) => setPreviewFile(event.target.value)}>{allFiles.map((item) => <option value={item.file} key={item.file}>{item.file}</option>)}</select></label>
                  <label>信号列（可多选）
                    <select multiple value={mapping.channel_columns ?? []} onChange={(event) => updateMapping("channel_columns", Array.from(event.target.selectedOptions, (option) => option.value))}>{availableColumns.map((column) => <option value={column} key={column}>{column}</option>)}</select>
                  </label>
                  <details className="archive-tree"><summary>通道语义、单位和角色</summary><div className="table-scroll file-metadata"><table><thead><tr><th>源列</th><th>显示名称</th><th>角色</th><th>单位</th></tr></thead><tbody>{(mapping.channel_columns ?? []).map((column: string) => <tr key={column}><td>{column}</td><td><input value={channelMetadata[column]?.name ?? column} onChange={(event) => setChannelMetadata((current) => ({ ...current, [column]: { ...current[column], name: event.target.value } }))} /></td><td><select value={channelMetadata[column]?.role ?? "signal"} onChange={(event) => setChannelMetadata((current) => ({ ...current, [column]: { ...current[column], role: event.target.value } }))}><option value="vibration">振动</option><option value="speed">转速 / 键相信号</option><option value="torque">扭矩</option><option value="current">电流</option><option value="temperature">温度</option><option value="signal">其他信号</option></select></td><td><input value={channelMetadata[column]?.unit ?? ""} onChange={(event) => setChannelMetadata((current) => ({ ...current, [column]: { ...current[column], unit: event.target.value } }))} placeholder="g、m/s²、Nm" /></td></tr>)}</tbody></table></div></details>
                  <label>标签识别方式<select value={taskType} onChange={(event) => changeTaskType(event.target.value as "single" | "multilabel")}><option value="single">单标签（每个窗口一个类别，原有路线）</option><option value="multilabel">多标签复合故障（同一窗口可包含多个故障）</option></select></label>
                  {taskType === "multilabel" && <Notice>复合故障路线按文件名或“人工标签”列读取故障集合：多个故障用 ＋ 分隔，例如 teeth_break＋bearing_inner；正常文件填“正常”。每个故障都需要同时有出现和不出现的训练样本，能否识别复合故障还取决于数据是否真正覆盖这些状态。</Notice>}
                  <label>标签列<select value={mapping.label_column ?? ""} onChange={(event) => updateMapping("label_column", event.target.value)}><option value="">无，使用文件名/默认标签</option>{(activeProbeFile?.columns ?? []).map((column) => <option value={column} key={column}>{column}</option>)}</select></label>
                  <div className="param-row"><label>文本分隔符<select value={mapping.delimiter ?? "auto"} onChange={(event) => updateMapping("delimiter", event.target.value === "auto" ? undefined : event.target.value)}><option value="auto">自动探测</option><option value=",">逗号</option><option value=";">分号</option><option value="\t">Tab</option><option value="whitespace">空白</option></select></label><label className="check-item"><input type="checkbox" checked={mapping.has_header !== false} onChange={(event) => updateMapping("has_header", event.target.checked)} />首行是列名</label></div>
                  <label>矩阵方向<select value={mapping.orientation ?? "samples_by_channels"} onChange={(event) => updateMapping("orientation", event.target.value)}><option value="samples_by_channels">每行一个采样点</option><option value="channels_by_samples">每行一个通道</option></select></label>
                  <div className="param-row"><mdui-text-field label="采样率 Hz" type="number" variant="outlined" value={String(mapping.sample_rate_hz)} onInput={(event) => updateMapping("sample_rate_hz", Number((event.target as HTMLInputElement).value))} /><mdui-text-field label="窗口点数" type="number" variant="outlined" value={String(mapping.window_length)} onInput={(event) => updateMapping("window_length", Number((event.target as HTMLInputElement).value))} /><mdui-text-field label="步长点数" type="number" variant="outlined" value={String(mapping.hop_length)} onInput={(event) => updateMapping("hop_length", Number((event.target as HTMLInputElement).value))} /></div>
                  <mdui-text-field label="没有标签时的默认类别" variant="outlined" value={mapping.default_label ?? ""} onInput={(event) => updateMapping("default_label", (event.target as HTMLInputElement).value)} placeholder="留空则使用文件名" />
                  <label>高级映射 JSON（可选）<textarea rows={7} value={advancedMapping} onChange={(event) => setAdvancedMapping(event.target.value)} placeholder={'例如：{\n  "file_labels": {"run_01.csv": "normal"},\n  "group_id": "machine_01"\n}'} /></label>
                  {activeProbeFile?.preview && <div className="table-scroll"><table><thead><tr>{(activeProbeFile.columns ?? []).map((column) => <th key={column}>{column}</th>)}</tr></thead><tbody>{activeProbeFile.preview.map((row, index) => <tr key={index}>{row.map((cell, cellIndex) => <td key={cellIndex}>{cell}</td>)}</tr>)}</tbody></table></div>}
                  <details className="archive-tree"><summary>按文件编辑类别、试验分组及工况 metadata（{selectedFiles.length} 个已选）</summary><div className="table-scroll file-metadata"><table><thead><tr><th>文件</th><th>自动标签</th><th>人工标签</th><th>分组 / 试验 ID</th><th>工况</th><th>严重程度</th><th>转速 RPM</th><th>负载 Nm</th></tr></thead><tbody>{allFiles.filter((item) => selectedFiles.includes(item.file)).map((item) => <tr key={item.file}><td>{item.file}</td>{(["label", "group", "condition", "severity", "speed_rpm", "load_nm"] as const).map((field) => <td key={field}><input aria-label={`${item.file} ${field}`} value={fileMetadata[item.file]?.[field] ?? ""} onChange={(event) => setFileMetadata((current) => ({ ...current, [item.file]: { ...current[item.file], [field]: event.target.value } }))} placeholder={field === "label" ? (taskType === "multilabel" ? item.suggested_labels?.join("＋") || "例如 teeth_break＋bearing_inner" : item.suggested_label || "文件名") : field === "group" ? "同一设备或试验分同组" : "手动标注"} /></td>)}</tr>)}</tbody></table></div></details>
                  <mdui-button type="button" variant="tonal" onClick={() => void (async () => { try { await makePreview(); } catch (err) { setMessage(err instanceof Error ? err.message : "预览失败"); } })()}>{createElement("mdui-icon-play-arrow", { slot: "icon" })}生成处理预览</mdui-button>
                </div>
              )}
              {step === 2 && mode === "mounted" && (
                <>
                  <mdui-text-field
                    label="采样率 Hz"
                    type="number"
                    variant="outlined"
                    value={String(mapping.sample_rate_hz)}
                    onInput={(event) => updateMapping("sample_rate_hz", Number((event.target as HTMLInputElement).value))}
                  />
                  <Notice>
                    服务器目录登记不转换文件。目录中的 segments.csv 若已声明采样率，以文件中的值为准；否则使用这里填写的采样率。
                  </Notice>
                  <mdui-button type="button" variant="tonal" onClick={() => void (async () => { try { await makePreview(); } catch (err) { setMessage(err instanceof Error ? err.message : "预览失败"); } })()}>下一步：确认登记</mdui-button>
                </>
              )}
              {processedPreview && <div className="processed-preview">
                <div className="mapper-toolbar"><b>处理结果确认</b><small>以下内容来自临时规范化结果，确认后才会正式登记。</small></div>
                <>
                  <div className="stats preview-stats"><Stat label="处理窗口" value={processedPreview.overview.segment_count ?? 0} /><Stat label="信号文件" value={processedPreview.overview.file_count ?? 0} /><Stat label="采样率" value={`${processedPreview.overview.sample_rate_hz ?? 0} Hz`} /><Stat label="通道数" value={processedPreview.overview.channels?.length ?? 0} /><Stat label="输入 shape" value={processedPreview.overview.source_shapes?.[0]?.shape?.join(" × ") ?? "—"} /></div>
                  <div className="preview-class-list"><b>类别统计</b>{(processedPreview.overview.classes ?? []).map((item: any) => <span key={item.id}>{item.name}: {item.segments}</span>)}</div>
                  <div className="table-scroll"><table><thead><tr>{Object.keys(processedPreview.head[0] ?? {}).map((key) => <th key={key}>{key}</th>)}</tr></thead><tbody>{processedPreview.head.map((row, index) => <tr key={index}>{Object.keys(processedPreview.head[0] ?? {}).map((key) => <td key={key}>{row[key]}</td>)}</tr>)}</tbody></table></div>
                  <div className="table-scroll"><table><thead><tr><th>通道</th><th>角色</th><th>单位</th><th>均值</th><th>标准差</th><th>最小值</th><th>最大值</th></tr></thead><tbody>{processedPreview.signal_stats.map((item) => <tr key={item.channel}><td>{item.channel}</td><td>{item.role}</td><td>{item.unit || "—"}</td><td>{item.mean}</td><td>{item.std}</td><td>{item.min}</td><td>{item.max}</td></tr>)}</tbody></table></div>
                </>
                <div className="wizard-actions">
                  {step === 3 ? <mdui-button type="button" variant="outlined" onClick={() => setStep(2)}>返回修改</mdui-button> : <mdui-button type="button" variant="outlined" onClick={() => setStep(3)}>打开完整确认</mdui-button>}
                  {step === 3 && <mdui-button variant="filled" type="submit" disabled={submitting}>{createElement("mdui-icon-check", { slot: "icon" })}确认并登记</mdui-button>}
                </div>
              </div>}
              {step === 3 && mode === "mounted" && <div className="processed-preview">
                <div className="mapper-toolbar"><b>登记确认</b><small>服务器目录将按当前路径直接登记。</small></div>
                <Notice>服务器目录登记不经过文件转换，确认名称、版本和路径后即可登记。</Notice>
                <div className="wizard-actions"><mdui-button type="button" variant="outlined" onClick={() => setStep(2)}>返回修改</mdui-button><mdui-button variant="filled" type="submit" disabled={submitting}>{createElement("mdui-icon-check", { slot: "icon" })}确认并登记</mdui-button></div>
              </div>}
              {step === 1 && mode === "mounted" && <mdui-button type="button" variant="tonal" onClick={() => setStep(2)}>下一步：确认路径</mdui-button>}
              {message && (
                <Notice tone={message.includes("失败") ? "error" : "success"}>
                  {message}
                </Notice>
              )}
            </form>
          </Panel>
        ) : (
          <Panel title="数据集权限">
            <Notice>查看者可以浏览已登记版本，但不能添加或上传数据集。</Notice>
          </Panel>
        )}
      </div>
    </section>
  );
}
function DatasetDetail({ dataset, canTrain, onTrain }: { dataset: Dataset; canTrain: boolean; onTrain: (selection: { classes: string[]; groups: string[]; metadata: Record<string, string> }) => void }) {
  const overview = dataset.manifest.overview ?? dataset.manifest;
  const [classFilters, setClassFilters] = useState<string[]>([]);
  const [groupFilters, setGroupFilters] = useState<string[]>([]);
  const [splitFilter, setSplitFilter] = useState("all");
  const [metadataFilters, setMetadataFilters] = useState<Record<string, string>>({});
  const [search, setSearch] = useState("");
  const [offset, setOffset] = useState(0);
  const [view, setView] = useState<"segments" | "files">("segments");
  const [selectedRow, setSelectedRow] = useState<DatasetSegment | null>(null);
  const [selectedChannel, setSelectedChannel] = useState(0);
  const [signalMode, setSignalMode] = useState<"waveform" | "spectrum">("waveform");
  const classes = (overview.classes ?? []).map((item: any) =>
    typeof item === "string"
      ? { id: item, name: item, segments: 0 }
      : item,
  );
  const channels = (overview.channels ?? []).map((item: any, index: number) =>
    typeof item === "string"
      ? { id: `ch_${index}`, name: item, source_column: item, role: "signal", unit: "" }
      : item,
  );
  const segmentParams = new URLSearchParams({ limit: "100", offset: String(offset) });
  classFilters.forEach((value) => segmentParams.append("class", value));
  groupFilters.forEach((value) => segmentParams.append("group", value));
  if (splitFilter !== "all") segmentParams.set("split", splitFilter);
  if (search.trim()) segmentParams.set("search", search.trim());
  const activeMetadataFilters = Object.fromEntries(Object.entries(metadataFilters).filter(([, value]) => value));
  const activeMetadataFilterKey = JSON.stringify(activeMetadataFilters);
  if (Object.keys(activeMetadataFilters).length) segmentParams.set("meta", activeMetadataFilterKey);
  const insights = useQuery({
    queryKey: ["dataset-insights", dataset.id],
    queryFn: () => datasetInsights(dataset.id),
    enabled: Boolean(dataset.id),
  });
  const segments = useQuery({
    queryKey: ["dataset-segments", dataset.id, classFilters, groupFilters, splitFilter, search, activeMetadataFilterKey, offset],
    queryFn: () => request<DatasetSegments>(`/api/v1/datasets/${dataset.id}/segments?${segmentParams.toString()}`),
    enabled: Boolean(dataset.id),
  });
  useEffect(() => {
    setSelectedRow(null);
  }, [dataset.id, classFilters, groupFilters, splitFilter, activeMetadataFilterKey, search, offset]);
  const activeRow = selectedRow ?? segments.data?.rows[0] ?? null;
  const signal = useQuery({
    queryKey: ["signal", dataset.id, activeRow?.id, selectedChannel],
    queryFn: () => {
      const params = new URLSearchParams({ channel: String(selectedChannel) });
      if (activeRow) {
        params.set("file", activeRow.file);
        params.set("start", String(activeRow.start));
        params.set("length", String(activeRow.length));
      }
      return request<SignalPreview>(`/api/v1/datasets/${dataset.id}/signal?${params.toString()}`);
    },
    enabled: Boolean(activeRow) && channels.length > 0,
  });
  const classChart = (segments.data?.summary.classes ?? classes.map((item: any) => ({ name: String(item.id ?? item.name), count: Number(item.segments ?? item.count ?? 0), train: Number(item.train ?? 0), gap: Number(item.gap ?? 0), test: Number(item.test ?? 0) }))).map((item: any) => ({
    name: String(classes.find((entry: any) => String(entry.id) === String(item.name))?.name ?? item.name),
    count: Number(item.count),
    train: Number(item.train ?? 0),
    gap: Number(item.gap ?? 0),
    test: Number(item.test ?? 0),
  }));
  const splitTotals = segments.data?.summary.splits ?? (overview.split ? ["train", "gap", "test"].map((key) => ({ name: key, count: Number(overview.split?.[key] ?? 0) })) : null);
  const splitText = splitTotals
    ? `训练 ${Number(splitTotals.find((item: any) => item.name === "train")?.count ?? 0)} / 间隔 ${Number(splitTotals.find((item: any) => item.name === "gap")?.count ?? 0)} / 测试 ${Number(splitTotals.find((item: any) => item.name === "test")?.count ?? 0)}`
    : "未提供";
  const splitChart = (splitTotals ?? []).map((item: any) => ({
    name: item.name === "train" ? "训练" : item.name === "gap" ? "间隔" : "测试",
    count: Number(item.count),
  }));
  const classFacetOptions: string[] = segments.data?.facets.classes ?? classes.map((item: any) => String(item.id));
  function resetFilters() {
    setClassFilters([]);
    setGroupFilters([]);
    setSplitFilter("all");
    setMetadataFilters({});
    setSearch("");
    setOffset(0);
  }
  function chooseRow(row: DatasetSegment) {
    setSelectedRow(row);
    setView("segments");
  }
  return (
    <div className="detail-stack">
      <Panel title="数据集概览" action={<span className="status completed">{dataset.status}</span>}>
        <div className="detail-stats">
          <Stat label="片段数" value={overview.segment_count ?? "未提供"} />
          <Stat
            label="文件数"
            value={overview.file_count ?? dataset.manifest.file_count ?? 0}
          />
          <Stat label="采样率" value={(overview.sample_rate_hz ?? overview.sampling_rate) != null ? `${overview.sample_rate_hz ?? overview.sampling_rate} Hz` : "未提供"} />
          <Stat label="窗口" value={overview.window ?? "未提供"} />
          <Stat label="类别" value={classes.length || "未提供"} />
          <Stat label="通道" value={overview.channel_count ?? (channels.length || "未提供")} />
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
            <span>{overview.duration_s != null && Number.isFinite(Number(overview.duration_s)) ? `${Number(overview.duration_s).toLocaleString()} s` : "未提供"}</span>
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
        {canTrain && <div className="dataset-actions"><span className="muted">当前类别、工作条件和元数据筛选将带入训练配置。</span><mdui-button variant="filled" onClick={() => onTrain({ classes: classFilters, groups: groupFilters, metadata: activeMetadataFilters })}>{createElement("mdui-icon-auto-awesome", { slot: "icon" })}使用此组合配置训练</mdui-button></div>}
      </Panel>
      <Panel
        title="数据检查"
        action={
          insights.data ? (
            <span className={`status ${insights.data.quality.status === "error" ? "failed" : insights.data.quality.status === "warning" ? "running" : "completed"}`}>
              {qualityLabel(insights.data.quality.status)}
            </span>
          ) : undefined
        }
      >
        {insights.isLoading ? (
          <span className="muted">正在检查…</span>
        ) : insights.data ? (
          <InsightList issues={insights.data.quality.issues} />
        ) : (
          <span className="muted">检查暂不可用。</span>
        )}
      </Panel>
      <div className="grid eda-chart-grid">
        <Panel title="类别分布">
          <div className="eda-chart" style={{ height: `${Math.min(440, Math.max(240, classChart.length * 32))}px` }}><ResponsiveContainer width="100%" height="100%">
            <BarChart data={classChart} layout="vertical" margin={{ top: 8, right: 16, left: 4, bottom: 8 }}>
              <CartesianGrid strokeDasharray="3 3" horizontal={false} stroke="rgb(var(--mdui-color-outline-variant))" />
              <XAxis type="number" allowDecimals={false} tick={{ fontSize: 11, fill: "rgb(var(--mdui-color-on-surface-variant))" }} />
              <YAxis type="category" dataKey="name" width={124} tick={{ fontSize: 10, fill: "rgb(var(--mdui-color-on-surface-variant))" }} />
              <Tooltip formatter={(value, name) => [value, name === "train" ? "训练" : name === "gap" ? "间隔" : "测试"]} />
              <Legend formatter={(value) => value === "train" ? "训练" : value === "gap" ? "间隔" : "测试"} />
              <Bar dataKey="train" stackId="split" fill="rgb(var(--mdui-color-primary))" />
              <Bar dataKey="gap" stackId="split" fill="rgb(var(--mdui-color-tertiary))" />
              <Bar dataKey="test" stackId="split" fill="rgb(var(--mdui-color-secondary))" radius={[0, 4, 4, 0]} />
            </BarChart>
          </ResponsiveContainer></div>
        </Panel>
        <Panel title="切分分布">
          <div className="eda-chart"><ResponsiveContainer width="100%" height={240}>
            <BarChart data={splitChart} margin={{ top: 8, right: 8, left: -18, bottom: 8 }}>
              <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="rgb(var(--mdui-color-outline-variant))" />
              <XAxis dataKey="name" tick={{ fontSize: 12, fill: "rgb(var(--mdui-color-on-surface-variant))" }} />
              <YAxis allowDecimals={false} tick={{ fontSize: 11, fill: "rgb(var(--mdui-color-on-surface-variant))" }} />
              <Tooltip formatter={(value) => [value, "片段"]} />
              <Bar dataKey="count" fill="rgb(var(--mdui-color-tertiary))" radius={[4, 4, 0, 0]} />
            </BarChart>
          </ResponsiveContainer></div>
        </Panel>
      </div>
      <Panel title="信号与统计" action={<div className="inline-controls">
        <div className="segmented compact-segmented">
          <mdui-button variant={signalMode === "waveform" ? "filled" : "text"} className="compact" onClick={() => setSignalMode("waveform")}>时域</mdui-button>
          <mdui-button variant={signalMode === "spectrum" ? "filled" : "text"} className="compact" onClick={() => setSignalMode("spectrum")}>频谱</mdui-button>
        </div>
        <label className="inline-field">通道
          <select value={selectedChannel} onChange={(event) => setSelectedChannel(Number(event.target.value))}>
            {channels.map((channel: any, index: number) => <option key={channel.id ?? index} value={index}>{channel.name ?? channel.source_column ?? `通道 ${index + 1}`}</option>)}
          </select>
        </label>
      </div>}>
        <div className="signal-analysis">
          <div className="signal-plot-stack">
            <div className="signal-preview signal-chart-large">
            {signal.data ? <SignalChart points={signalMode === "waveform"
              ? signal.data.values.map((value, index) => ({ x: signal.data!.times_s[index], y: value }))
              : signal.data.spectrum.map((point) => ({ x: point.frequency_hz ?? point.frequency_per_sample ?? 0, y: point.amplitude }))}
              xLabel={signalMode === "waveform" ? "时间 (s)" : `频率 (${signal.data.frequency_unit})`}
            /> : <span className="muted">选择一个分段记录以查看信号预览。</span>}
            </div>
            <div className="signal-distribution">
              <b>幅值分布</b>
              {signal.data?.histogram.length ? <ResponsiveContainer width="100%" height="100%">
                <BarChart data={signal.data.histogram} margin={{ top: 8, right: 12, left: 0, bottom: 4 }}>
                  <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="rgb(var(--mdui-color-outline-variant))" />
                  <XAxis dataKey="value" type="number" domain={["dataMin", "dataMax"]} tick={{ fontSize: 10, fill: "rgb(var(--mdui-color-on-surface-variant))" }} />
                  <YAxis allowDecimals={false} width={48} tick={{ fontSize: 10, fill: "rgb(var(--mdui-color-on-surface-variant))" }} />
                  <Tooltip labelFormatter={(value) => `幅值 ${Number(value).toPrecision(5)}`} formatter={(value) => [value, "样本数"]} />
                  <Bar dataKey="count" fill="rgb(var(--mdui-color-tertiary))" />
                </BarChart>
              </ResponsiveContainer> : <span className="muted">暂无有效信号样本。</span>}
            </div>
          </div>
          <div className="signal-summary">
            <div><b>当前记录</b><span>{signal.data?.file ?? activeRow?.file ?? "未选择"}</span></div>
            <div><b>区间</b><span>{signal.data ? `${signal.data.start} – ${signal.data.start + signal.data.length}` : "—"}</span></div>
            <div><b>均值 / 标准差</b><span>{signal.data ? `${formatMeasure(signal.data.summary.mean)} / ${formatMeasure(signal.data.summary.std)}` : "—"}</span></div>
            <div><b>范围 / RMS</b><span>{signal.data ? `${formatMeasure(signal.data.summary.min)} … ${formatMeasure(signal.data.summary.max)} / ${formatMeasure(signal.data.summary.rms)}` : "—"}</span></div>
            <div><b>偏度 / 超额峭度</b><span>{signal.data ? `${formatMeasure(signal.data.summary.skewness, 3)} / ${formatMeasure(signal.data.summary.kurtosis, 3)}` : "—"}</span></div>
            <div><b>峰值因子 / |幅值| P95</b><span>{signal.data ? `${formatMeasure(signal.data.summary.crest_factor, 3)} / ${formatMeasure(signal.data.summary.p95_abs)}` : "—"}</span></div>
            <div><b>有效 / 非有限样本</b><span>{signal.data ? `${signal.data.summary.valid_samples.toLocaleString()} / ${signal.data.summary.non_finite_samples.toLocaleString()}` : "—"}</span></div>
          </div>
        </div>
      </Panel>
      <Panel title="数据表" action={<div className="segmented compact-segmented">
        <mdui-button variant={view === "segments" ? "filled" : "text"} className="compact" onClick={() => setView("segments")}>分段记录</mdui-button>
        <mdui-button variant={view === "files" ? "filled" : "text"} className="compact" onClick={() => setView("files")}>源文件</mdui-button>
      </div>}>
        {view === "segments" ? <>
          <div className="eda-filters">
            <MultiValueFilter label="类别" options={classFacetOptions} values={classFilters} onChange={(values) => { setClassFilters(values); setOffset(0); }} />
            <MultiValueFilter label="工作条件 / 分组" options={segments.data?.facets.groups ?? []} values={groupFilters} onChange={(values) => { setGroupFilters(values); setOffset(0); }} />
            <label>切分<select value={splitFilter} onChange={(event) => { setSplitFilter(event.target.value); setOffset(0); }}><option value="all">全部切分</option>{(segments.data?.facets.splits ?? ["train", "gap", "test"]).map((value) => <option key={value} value={value}>{value === "train" ? "训练" : value === "gap" ? "间隔" : "测试"}</option>)}</select></label>
            {Object.entries(segments.data?.metadata_facets ?? {}).map(([key, values]) => <label key={key}>{key}<select value={metadataFilters[key] ?? ""} onChange={(event) => { setMetadataFilters((current) => ({ ...current, [key]: event.target.value })); setOffset(0); }}><option value="">全部</option>{values.map((value) => <option key={value} value={value}>{value}</option>)}</select></label>)}
            <label className="search-field">搜索<input value={search} placeholder="文件、类别或分组" onChange={(event) => { setSearch(event.target.value); setOffset(0); }} /></label>
            <mdui-button variant="text" className="compact" onClick={resetFilters}>{createElement("mdui-icon-refresh", { slot: "icon" })}重置</mdui-button>
          </div>
          {segments.isError && <Notice tone="error">{segments.error instanceof Error ? segments.error.message : "数据表读取失败"}</Notice>}
          {segments.isLoading ? <div className="eda-table-state">正在读取数据表…</div> : !segments.data?.rows.length ? <div className="eda-table-state">没有符合条件的记录。</div> : <div className="table-scroll eda-table-scroll"><table><thead><tr><th>文件</th><th>类别</th><th>分组</th><th>切分</th><th>起点</th><th>长度</th><th>采样率</th>{Object.keys(segments.data.metadata_facets ?? {}).map((key) => <th key={key}>{key}</th>)}</tr></thead><tbody>
            {(segments.data?.rows ?? []).map((row) => <tr key={row.id} tabIndex={0} aria-selected={selectedRow?.id === row.id} className={selectedRow?.id === row.id ? "selected-row" : ""} onClick={() => chooseRow(row)} onKeyDown={(event) => { if (event.key === "Enter" || event.key === " ") { event.preventDefault(); chooseRow(row); } }}><td title={row.file}>{row.file}</td><td>{row.label}</td><td>{row.group || "—"}</td><td>{row.split === "train" ? "训练" : row.split === "gap" ? "间隔" : "测试"}</td><td>{row.start.toLocaleString()}</td><td>{row.length.toLocaleString()}</td><td>{row.sample_rate_hz ? `${row.sample_rate_hz} Hz` : "—"}</td>{Object.keys(segments.data?.metadata_facets ?? {}).map((key) => <td key={key}>{row.metadata[key] ?? "—"}</td>)}</tr>)}
          </tbody></table></div>}
          <div className="table-footer"><span>显示 {segments.data?.rows.length ?? 0} / {segments.data?.total ?? 0} 条记录</span><div className="row-actions"><mdui-button variant="text" className="compact" disabled={offset === 0 ? true : undefined} onClick={() => setOffset(Math.max(0, offset - 100))}>上一页</mdui-button><mdui-button variant="text" className="compact" disabled={offset + 100 >= (segments.data?.total ?? 0) ? true : undefined} onClick={() => setOffset(offset + 100)}>下一页</mdui-button></div></div>
        </> : <div className="table-scroll eda-table-scroll"><table><thead><tr><th>源文件</th><th>片段</th><th>类别</th><th>分组</th></tr></thead><tbody>{(segments.data?.files ?? []).map((file) => <tr key={file.file}><td>{file.file}</td><td>{file.segments.toLocaleString()}</td><td>{file.classes.join("、")}</td><td>{file.groups.join("、") || "—"}</td></tr>)}</tbody></table></div>}
      </Panel>
      <Panel title="通道定义">
        {channels.length ? <div className="table-scroll"><table><thead><tr><th>通道</th><th>来源字段</th><th>角色</th><th>单位</th></tr></thead><tbody>{channels.map((channel: any, index: number) => <tr key={channel.id ?? index}><td>{channel.name ?? `通道 ${index + 1}`}</td><td>{channel.source_column ?? "—"}</td><td>{channel.role ?? "signal"}</td><td>{channel.unit || "—"}</td></tr>)}</tbody></table></div> : <Notice>该数据集没有保存通道定义。</Notice>}
      </Panel>
    </div>
  );
}
function MultiValueFilter({ label, options, values, onChange }: { label: string; options: string[]; values: string[]; onChange: (values: string[]) => void }) {
  return (
    <details className="eda-multi-filter">
      <summary>
        <span>{label}</span>
        <small>{values.length ? `已选 ${values.length}` : "全部"}</small>
      </summary>
      <div className="eda-multi-options" role="group" aria-label={label}>
        {options.length ? options.map((value) => (
          <label key={value} title={value}>
            <input
              type="checkbox"
              checked={values.includes(value)}
              onChange={(event) => onChange(event.target.checked ? [...values, value] : values.filter((item) => item !== value))}
            />
            <span>{value}</span>
          </label>
        )) : <span className="muted">没有可筛选项</span>}
        {values.length > 0 && <button type="button" className="eda-filter-clear" onClick={() => onChange([])}>清除选择</button>}
      </div>
    </details>
  );
}

function formatMeasure(value: number | null | undefined, digits = 4) {
  return typeof value === "number" && Number.isFinite(value) ? value.toFixed(digits) : "—";
}

function SignalChart({ points, xLabel }: { points: Array<{ x: number; y: number | null }>; xLabel: string }) {
  const data = points;
  return (
    <ResponsiveContainer width="100%" height="100%">
      <LineChart data={data} margin={{ top: 8, right: 12, left: 0, bottom: 4 }}>
        <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="rgb(var(--mdui-color-outline-variant))" />
        <XAxis dataKey="x" type="number" domain={["dataMin", "dataMax"]} tick={{ fontSize: 10, fill: "rgb(var(--mdui-color-on-surface-variant))" }} label={{ value: xLabel, position: "insideBottom", offset: -2, fontSize: 10 }} />
        <YAxis width={64} tick={{ fontSize: 10, fill: "rgb(var(--mdui-color-on-surface-variant))" }} />
        <Tooltip labelFormatter={(value) => `${xLabel.split(" (")[0]} ${Number(value).toPrecision(5)}`} formatter={(value) => [Number(value).toPrecision(5), "幅值"]} />
        <Line dataKey="y" type="linear" dot={false} connectNulls={false} stroke="rgb(var(--mdui-color-primary))" strokeWidth={1.5} isAnimationActive={false} />
      </LineChart>
    </ResponsiveContainer>
  );
}

function Workflow({
  onSubmitted,
  appliedPlan,
  onPlanApplied,
}: {
  onSubmitted: () => void;
  appliedPlan: TrainingPlanProposal | null;
  onPlanApplied: () => void;
}) {
  const location = useLocation();
  const datasets = useQuery({
    queryKey: ["datasets"],
    queryFn: () => request<Dataset[]>("/api/v1/datasets/versions"),
  });
  const workflows = useQuery({
    queryKey: ["workflows"],
    queryFn: () =>
      request<Array<{ id: string; name: string; config: Record<string, any> }>>(
        "/api/v1/workflows",
      ),
  });
  const [step, setStep] = useState(1);
  const [dataset, setDataset] = useState(() => new URLSearchParams(location.search).get("dataset") ?? "");
  const [selectedClasses] = useState(() => new URLSearchParams(location.search).getAll("class"));
  const [selectedDataGroups] = useState(() => new URLSearchParams(location.search).getAll("group"));
  const [selectedMetadata] = useState<Record<string, string>>(() => {
    try {
      const value = new URLSearchParams(location.search).get("meta");
      const parsed = value ? JSON.parse(value) : {};
      return parsed && typeof parsed === "object" && !Array.isArray(parsed) ? parsed : {};
    } catch {
      return {};
    }
  });
  const [featureMode, setFeatureMode] = useState("compact");
  const [groups, setGroups] = useState(["channel_std", "impulse", "spectrum"]);
  const [channels, setChannels] = useState<number[]>([]);
  const [featureOptionsDataset, setFeatureOptionsDataset] = useState("");
  const [model, setModel] = useState("random_forest");
  const [name, setName] = useState("GearSense 训练");
  const [preprocessing, setPreprocessing] = useState("dataset_default");
  const [splitStrategy, setSplitStrategy] = useState("file_temporal");
  const [epochs, setEpochs] = useState(8);
  const [sampleLimit, setSampleLimit] = useState(1200);
  const [batchSize, setBatchSize] = useState(64);
  const [taskType, setTaskType] = useState<"single" | "multilabel">("single");
  const [multiModel, setMultiModel] = useState("random_forest");
  const [tuneThresholds, setTuneThresholds] = useState(true);
  const [message, setMessage] = useState("");
  const selectedDataset = datasets.data?.find((item) => item.id === dataset);
  const featureOptions = useQuery({
    queryKey: ["dataset-feature-options", dataset],
    queryFn: () => datasetFeatureOptions(dataset),
    enabled: Boolean(dataset),
  });
  const featureOptionsData = featureOptions.data;
  const activeFeatureOption = featureOptionsData?.options.find(
    (option) => option.id === featureMode,
  );
  const featureModeOptions: FeatureOption[] = featureOptionsData?.options ?? [
    { id: "compact", label: "A6 实验选择特征", groups: [], dimension: null, available: true, reason: null },
    { id: "rich", label: "完整手工特征", groups: [], dimension: null, available: true, reason: null },
    { id: "compound", label: "复合故障特征 (MCC5 v2)", groups: [], dimension: null, available: true, reason: null },
  ];
  const selectedOverview =
    selectedDataset?.manifest.overview ?? selectedDataset?.manifest;
  const dataSelectionParts = [
    selectedClasses.length ? `类别 ${selectedClasses.join("、")}` : "",
    selectedDataGroups.length ? `分组 ${selectedDataGroups.join("、")}` : "",
    ...Object.entries(selectedMetadata).map(([key, value]) => `${key} ${value}`),
  ].filter(Boolean);
  const dataSelectionSummary = dataSelectionParts.join(" · ") || "全部数据";
  const manifestChannels = Array.isArray(selectedOverview?.channels)
    ? selectedOverview.channels
    : [];
  const channelSource = manifestChannels.length
    ? manifestChannels
    : Array.isArray(selectedOverview?.channel_stats)
      ? selectedOverview.channel_stats
      : [];
  const availableChannels: Array<{ index: number; label: string; role: string }> = channelSource.map((channel: any, index: number) => ({
    index,
    label: typeof channel === "string"
      ? channel
      : channel.name ?? channel.channel ?? channel.source_column ?? `通道 ${index + 1}`,
    role: typeof channel === "string" ? "signal" : channel.role ?? "signal",
  }));
  const specChannels = featureOptionsData?.channels ?? [];
  const channelChoices = specChannels.length
    ? specChannels.map((channel) => ({ index: channel.index, label: channel.name, role: channel.role }))
    : availableChannels;
  useEffect(() => {
    if (!featureOptionsData || featureOptionsDataset === dataset) return;
    const usable = featureOptionsData.options.filter((option) => option.available);
    if (!usable.length) return;
    const next = usable.find((option) => option.id === featureMode) ?? usable[0];
    setFeatureMode(next.id);
    setGroups(next.groups.map((group) => group.id));
    setChannels(featureOptionsData.channels.map((channel) => channel.index));
    setFeatureOptionsDataset(dataset);
  }, [featureOptionsData, dataset, featureOptionsDataset]);
  useEffect(() => {
    if (!selectedDataset || featureOptionsData) return;
    const indices = availableChannels.map((channel: { index: number; label: string; role: string }) => channel.index);
    setChannels(indices.length ? indices : [0, 1, 2, 3, 4, 5, 6, 7]);
  }, [selectedDataset?.id]);
  useEffect(() => {
    if (taskType !== "multilabel" || !featureOptionsData) return;
    const option = featureOptionsData.options.find(
      (item) => item.id === "compound" && item.available,
    );
    if (!option) return;
    setFeatureMode("compound");
    setGroups(option.groups.map((group) => group.id));
  }, [taskType, dataset, featureOptionsData]);
  const toggle = (
    list: string[],
    value: string,
    setter: (next: string[]) => void,
  ) =>
    setter(
      list.includes(value)
        ? list.filter((item) => item !== value)
        : [...list, value],
    );
  const toggleChannel = (value: number) =>
    setChannels(
      channels.includes(value)
        ? channels.filter((item) => item !== value)
        : [...channels, value],
    );
  function changeTaskType(value: "single" | "multilabel") {
    setTaskType(value);
    if (value === "multilabel") {
      setSplitStrategy("file_disjoint");
      setFeatureMode("compound");
      const option = featureOptionsData?.options.find((item) => item.id === "compound");
      setGroups(option?.groups.map((group) => group.id) ?? ["time", "spectrum", "envelope"]);
    } else {
      setSplitStrategy("file_temporal");
      const readable =
        featureOptionsData?.options.find((item) => item.id === "compact" && item.available) ??
        featureOptionsData?.options.find((item) => item.available && item.id !== "compound");
      setFeatureMode(readable?.id ?? "compact");
      setGroups(
        readable?.groups.map((group) => group.id) ??
          (readable?.id === "rich" ? ["time", "frequency", "envelope"] : ["channel_std", "impulse", "spectrum"]),
      );
    }
  }
  useEffect(() => {
    if (!appliedPlan) return;
    const plan = appliedPlan.plan;
    if (plan.dataset_version_id !== dataset) setDataset(plan.dataset_version_id);
    if (plan.task_type !== taskType) changeTaskType(plan.task_type);
    setFeatureMode(plan.feature_mode);
    setModel(plan.model_id);
    setMultiModel(plan.multi_model);
    setPreprocessing(plan.preprocessing);
    setSplitStrategy(plan.split_strategy);
    setTuneThresholds(plan.tune_thresholds);
    if (appliedPlan.name) setName(appliedPlan.name);
    setMessage("已应用助手建议的训练配置，请检查后提交。");
    setStep(3);
    onPlanApplied();
  }, [appliedPlan]);

  const effectiveModel = taskType === "multilabel" ? multiModel : model;
  const effectiveFeatureMode = taskType === "multilabel" ? "compound" : featureMode;
  async function submit() {
    if (!dataset) return setMessage("请选择数据集版本");
    try {
      const workflow = await request<{ id: string }>("/api/v1/workflows", {
        method: "POST",
        body: JSON.stringify({
          name,
          config: {
            dataset_version_id: dataset,
            class_filter: selectedClasses,
            group_filter: selectedDataGroups,
            metadata_filter: selectedMetadata,
            model_id: effectiveModel,
            feature_mode: effectiveFeatureMode,
            feature_groups: groups,
            channels,
            preprocessing,
            split_strategy: splitStrategy,
            task_type: taskType,
            multi_model: multiModel,
            tune_thresholds: tuneThresholds,
            epochs,
            sample_limit: sampleLimit,
            batch_size: batchSize,
          },
        }),
      });
      await request("/api/v1/jobs", {
        method: "POST",
        body: JSON.stringify({
          name,
          workflow_id: workflow.id,
          dataset_version_id: dataset,
          class_filter: selectedClasses,
          group_filter: selectedDataGroups,
          metadata_filter: selectedMetadata,
          model_id: effectiveModel,
          feature_mode: effectiveFeatureMode,
          feature_groups: groups,
          channels,
          preprocessing,
          split_strategy: splitStrategy,
          task_type: taskType,
          multi_model: multiModel,
          tune_thresholds: tuneThresholds,
          epochs,
          sample_limit: sampleLimit,
          batch_size: batchSize,
        }),
      });
      setMessage("任务已提交");
      workflows.refetch();
      onSubmitted();
    } catch (err) {
      setMessage(err instanceof Error ? err.message : "提交失败");
    }
  }
  return (
    <section className="page">
      <div className="heading">
        <div>
          <h2>配置一次训练</h2>
          <p>按数据、预处理、特征、模型、提交五步保存可复现配置。</p>
        </div>
      </div>
      <div className="stepper">
        {["数据版本", "预处理与切分", "特征路线", "模型参数", "提交训练"].map(
          (label, index) => (
            <mdui-button
              key={label}
              type="button"
              variant={step === index + 1 ? "tonal" : "outlined"}
              className={
                step === index + 1 ? "active" : step > index + 1 ? "done" : ""
              }
              onClick={() => setStep(index + 1)}
            >
              <span>{index + 1}</span>
              {label}
            </mdui-button>
          ),
        )}
      </div>
      <Panel title={`步骤 ${step}`}>
        <div className="form">
          {step === 1 && (
            <>
              <label className="native-field">
                <span>数据集版本</span>
                <select
                  value={dataset}
                  onChange={(e) => setDataset(e.target.value)}
                  required
                >
                  <option value="">请选择</option>
                {datasets.data?.map((item) => (
                  <option value={item.id} key={item.id}>
                    {item.name} · {item.version}
                  </option>
                ))}
                </select>
              </label>
              <MduiSelect
                label="训练任务类型"
                variant="outlined"
                value={taskType}
                onChange={(e) =>
                  changeTaskType((e.target as HTMLInputElement).value as "single" | "multilabel")
                }
              >
                <mdui-menu-item value="single">单故障分类（原有路线）</mdui-menu-item>
                <mdui-menu-item value="multilabel">复合故障多标签（MCC5 路线）</mdui-menu-item>
              </MduiSelect>
              {taskType === "multilabel" && (
                <Notice>
                  一个窗口可以同时属于多个故障。默认使用复合故障特征、按标签组合留出整份来源文件，并在验证集上为每个故障选择阈值；原有单故障模型和评估界面不受影响。
                </Notice>
              )}
              {selectedDataset && (
                <div className="dataset-summary">
                  <b>{selectedDataset.name}</b>
                  <span>
                    {selectedOverview?.segment_count ?? 0} 段 ·{" "}
                    {selectedOverview?.file_count ?? 0} 文件 ·{" "}
                    {selectedOverview?.classes?.length ?? 0} 类
                  </span>
                  <span>
                    采样率 {selectedOverview?.sample_rate_hz ?? selectedOverview?.sampling_rate ?? "—"} Hz · 窗口{" "}
                    {selectedOverview?.window ?? "—"}
                  </span>
                  {dataSelectionParts.length > 0 && <span>数据组合：{dataSelectionSummary}</span>}
                </div>
              )}
            </>
          )}
          {step === 2 && (
            <>
              <MduiSelect
                label="预处理"
                variant="outlined"
                value={preprocessing}
                onChange={(e) =>
                  setPreprocessing((e.target as HTMLInputElement).value)
                }
              >
                <mdui-menu-item value="dataset_default">
                  沿用数据集版本配置
                </mdui-menu-item>
                <mdui-menu-item value="zscore">Z-score 标准化</mdui-menu-item>
                <mdui-menu-item value="detrend_zscore">
                  去趋势 + Z-score
                </mdui-menu-item>
              </MduiSelect>
              <MduiSelect
                label="切分策略"
                variant="outlined"
                value={splitStrategy}
                onChange={(e) =>
                  setSplitStrategy((e.target as HTMLInputElement).value)
                }
              >
                {taskType === "multilabel" ? (
                  <>
                    <mdui-menu-item value="file_disjoint">
                      按标签组合留出整份文件（推荐）
                    </mdui-menu-item>
                    <mdui-menu-item value="file_temporal">
                      文件内时间切分（60/10/15/15）
                    </mdui-menu-item>
                  </>
                ) : (
                  <>
                    <mdui-menu-item value="file_temporal">
                      文件内时间切分（60/10/30）
                    </mdui-menu-item>
                    <mdui-menu-item value="random_grouped">
                      按文件分组随机切分
                    </mdui-menu-item>
                  </>
                )}
              </MduiSelect>
              {taskType === "multilabel" && (
                <>
                  <Notice>
                    整份文件留出需要每个标签组合至少有 3 份不同来源文件；不足时该组合自动改为文件内时间切分。验证集只用于选择逐标签阈值，测试集不参与选择。
                  </Notice>
                  <mdui-checkbox
                    className="check-item"
                    checked={tuneThresholds}
                    onChange={() => setTuneThresholds((current) => !current)}
                  >
                    在验证集上自动选择每个故障的判定阈值（否则统一 0.50）
                  </mdui-checkbox>
                </>
              )}
            </>
          )}
          {step === 3 && (
            <>
              <MduiSelect
                label="特征路线"
                variant="outlined"
                value={featureMode}
                onChange={(e) => {
                  const value = (e.target as HTMLInputElement).value;
                  const option = featureOptionsData?.options.find(
                    (item) => item.id === value,
                  );
                  setFeatureMode(value);
                  setGroups(
                    option?.groups.map((group) => group.id) ??
                      (value === "compact"
                        ? ["channel_std", "impulse", "spectrum"]
                        : ["time", "frequency", "envelope"]),
                  );
                }}
              >
                {featureModeOptions.map((option) => (
                  <mdui-menu-item
                    key={option.id}
                    value={option.id}
                    disabled={!option.available}
                  >
                    {option.label}
                    {option.dimension ? `（${option.dimension} 维）` : ""}
                    {option.available ? "" : " · 当前数据集不可用"}
                  </mdui-menu-item>
                ))}
              </MduiSelect>
              {activeFeatureOption && !activeFeatureOption.available && (
                <Notice tone="error">
                  {activeFeatureOption.reason ?? "当前数据集不支持该特征路线"}
                </Notice>
              )}
              {featureOptionsData && (
                <div className="dataset-summary">
                  <span>
                    特征维度 {activeFeatureOption?.dimension ?? "—"} · 采样率{" "}
                    {featureOptionsData.sample_rate_hz} Hz · 分析带宽{" "}
                    {featureOptionsData.band_limit_hz} Hz
                  </span>
                </div>
              )}
              <fieldset>
                <legend>特征组</legend>
                <div className="check-grid">
                  {(activeFeatureOption?.groups ??
                    (featureMode === "compact"
                      ? [
                          { id: "channel_std", label: "通道标准差" },
                          { id: "impulse", label: "冲击指标" },
                          { id: "spectrum", label: "频谱指标" },
                        ]
                      : [
                          { id: "time", label: "时域" },
                          { id: "frequency", label: "频域" },
                          { id: "envelope", label: "包络域" },
                        ])
                  ).map((group) => (
                    <mdui-checkbox
                      className="check-item"
                      key={group.id}
                      checked={groups.includes(group.id)}
                      onChange={() => toggle(groups, group.id, setGroups)}
                    >
                      {group.label}
                    </mdui-checkbox>
                  ))}
                </div>
              </fieldset>
              <fieldset>
                <legend>通道</legend>
                {selectedDataset && channelChoices.length ? <div className="check-grid channels">
                  {channelChoices.map(({ label, index, role }: { index: number; label: string; role: string }) => (
                    <mdui-checkbox
                      className="check-item"
                      key={`${index}-${label}`}
                      checked={channels.includes(index)}
                      onChange={() => toggleChannel(index)}
                    >
                      {label}{role !== "signal" ? ` · ${role}` : ""}
                    </mdui-checkbox>
                  ))}
                </div> : <Notice>请先在步骤 1 选择数据集版本，系统会显示该数据集的实际通道名称。</Notice>}
              </fieldset>
            </>
          )}
          {step === 4 && (
            <>
              <mdui-text-field
                label="实验名称"
                variant="outlined"
                value={name}
                onInput={(e) => setName((e.target as HTMLInputElement).value)}
                required
              />
              {taskType === "multilabel" ? (
                <>
                  <MduiSelect
                    label="多标签模型"
                    variant="outlined"
                    value={multiModel}
                    onChange={(e) => setMultiModel((e.target as HTMLInputElement).value)}
                  >
                    <mdui-menu-item value="random_forest">随机森林（逐故障二分类）</mdui-menu-item>
                    <mdui-menu-item value="extra_trees">极端随机树</mdui-menu-item>
                    <mdui-menu-item value="svm">SVM (RBF)</mdui-menu-item>
                    <mdui-menu-item value="auto">
                      自动优化（通道 + 模型 + 阈值）
                    </mdui-menu-item>
                  </MduiSelect>
                  <Notice>
                    自动优化会在验证集上比较全部通道、振动通道、齿轮箱通道和马达通道，以及随机森林、极端随机树、SVM 与三模型平均融合；测试集只用于最终评估。
                  </Notice>
                </>
              ) : (
                <MduiSelect
                  label="模型"
                  variant="outlined"
                  value={model}
                  onChange={(e) => setModel((e.target as HTMLInputElement).value)}
                >
                  <mdui-menu-item value="random_forest">随机森林</mdui-menu-item>
                  <mdui-menu-item value="svm_rbf">SVM (RBF)</mdui-menu-item>
                  <mdui-menu-item value="logistic">逻辑回归</mdui-menu-item>
                  <mdui-menu-item value="knn">KNN</mdui-menu-item>
                  <mdui-menu-item value="histgb">梯度提升</mdui-menu-item>
                  <mdui-menu-item value="cnn_wavelet">
                    小波 CWT + CNN
                  </mdui-menu-item>
                </MduiSelect>
              )}
              {taskType === "single" && (
                <div className="param-row">
                  <mdui-text-field
                    label="Epochs"
                    variant="outlined"
                    type="number"
                    min={1}
                    max={100}
                    value={String(epochs)}
                    onInput={(e) =>
                      setEpochs(Number((e.target as HTMLInputElement).value))
                    }
                  />
                  <mdui-text-field
                    label="样本上限"
                    variant="outlined"
                    type="number"
                    min={200}
                    max={6000}
                    value={String(sampleLimit)}
                    onInput={(e) =>
                      setSampleLimit(Number((e.target as HTMLInputElement).value))
                    }
                  />
                  <mdui-text-field
                    label="Batch size"
                    variant="outlined"
                    type="number"
                    min={8}
                    max={256}
                    value={String(batchSize)}
                    onInput={(e) =>
                      setBatchSize(Number((e.target as HTMLInputElement).value))
                    }
                  />
                </div>
              )}
            </>
          )}
          {step === 5 && (
            <>
              <div className="review">
                <b>{name}</b>
                <span>
                  数据集：
                  {datasets.data?.find((item) => item.id === dataset)?.name ??
                    "未选择"}
                </span>
                <span>数据组合：{dataSelectionSummary}</span>
                <span>
                  预处理：{preprocessing} · 切分：{splitStrategy}
                </span>
                <span>
                  任务类型：
                  {taskType === "multilabel" ? "复合故障多标签（MCC5 路线）" : "单故障分类"}
                </span>
                <span>
                  模型：
                  {taskType === "multilabel"
                    ? multiModel === "auto"
                      ? "自动优化（通道 + 模型 + 阈值）"
                      : multiModel === "extra_trees"
                        ? "极端随机树"
                        : multiModel === "svm"
                          ? "SVM (RBF)"
                          : "随机森林"
                    : model}
                </span>
                <span>
                  特征：{activeFeatureOption?.label ?? effectiveFeatureMode} ·{" "}
                  {groups.join("、")}
                  {activeFeatureOption?.dimension
                    ? ` · ${activeFeatureOption.dimension} 维`
                    : ""}
                </span>
                <span>
                  通道：{channels.length} 个
                  {taskType === "multilabel"
                    ? ` · 逐标签阈值：${tuneThresholds ? "验证集自动" : "统一 0.50"}`
                    : ` · Epochs：${epochs} · 样本：${sampleLimit}`}
                </span>
              </div>
              <mdui-button variant="filled" onClick={submit}>
                {createElement("mdui-icon-play-arrow", { slot: "icon" })}
                提交训练
              </mdui-button>
            </>
          )}
          {step < 5 && (
            <mdui-button variant="filled" onClick={() => setStep(step + 1)}>
              {createElement("mdui-icon-arrow-forward", { slot: "icon" })}
              下一步
            </mdui-button>
          )}
          {step > 1 && step < 5 && (
            <mdui-button variant="outlined" onClick={() => setStep(step - 1)}>
              {createElement("mdui-icon-arrow-back", { slot: "icon" })}
              上一步
            </mdui-button>
          )}
          {message && (
            <Notice tone={message.includes("失败") ? "error" : "success"}>
              {message}
            </Notice>
          )}
        </div>
      </Panel>
      <Panel title="已保存工作流">
        <div className="list">
          {workflows.data?.length ? (
            workflows.data.slice(0, 5).map((item) => (
              <div className="row" key={item.id}>
                <div>
                  <b>{item.name}</b>
                  <small>
                    {item.config.model_id ?? "—"} ·{" "}
                    {item.config.split_strategy ?? "file_temporal"}
                  </small>
                </div>
                <span className="status completed">已保存</span>
              </div>
            ))
          ) : (
            <span className="muted">还没有保存的工作流。</span>
          )}
        </div>
      </Panel>
    </section>
  );
}

function Jobs({ user }: { user: User }) {
  const location = useLocation();
  const navigate = useNavigate();
  const detailRef = useRef<HTMLDivElement | null>(null);
  const data = useQuery({
    queryKey: ["jobs"],
    queryFn: () => request<Job[]>("/api/v1/jobs"),
    refetchInterval: (query) =>
      query.state.data?.some((job) => ["queued", "running"].includes(job.status))
        ? 2500
        : false,
  });
  const models = useQuery({
    queryKey: ["models"],
    queryFn: () => request<Model[]>("/api/v1/models"),
  });
  const [selected, setSelected] = useState(
    () => new URLSearchParams(location.search).get("job") ?? "",
  );
  const [registerMessage, setRegisterMessage] = useState("");
  const [jobActionMessage, setJobActionMessage] = useState("");
  const [pendingJobActions, setPendingJobActions] = useState<Record<string, "cancel" | "retry">>({});
  const [detailScrollSpace, setDetailScrollSpace] = useState<{
    jobId: string;
    height: number;
  } | null>(null);
  useEffect(() => {
    setSelected(new URLSearchParams(location.search).get("job") ?? "");
    setRegisterMessage("");
    setJobActionMessage("");
  }, [location.search]);
  const insights = useQuery({
    queryKey: ["job-insights", selected],
    queryFn: () => jobInsights(selected!),
    enabled: Boolean(selected),
    refetchInterval: (query) =>
      query.state.data && ["queued", "running"].includes(query.state.data.status) ? 2500 : false,
  });
  const detail = useQuery({
    queryKey: ["job", selected],
    queryFn: () => request<Job>(`/api/v1/jobs/${selected}`),
    enabled: Boolean(selected),
    refetchInterval: (query) =>
      query.state.data && ["queued", "running"].includes(query.state.data.status)
        ? 2500
        : false,
  });
  useEffect(() => {
    if (!selected || detail.isLoading || (!detail.data && !detail.isError)) return;
    const syncScrollSpace = () => {
      const detailElement = detailRef.current;
      const main = document.querySelector<HTMLElement>("#app-scroll");
      if (!detailElement || !main) return;
      const isMobile = window.matchMedia("(max-width: 960px)").matches;
      const scrollElement = isMobile
        ? (document.scrollingElement as HTMLElement | null)
        : main;
      if (!scrollElement) return;
      const currentSpace = detailScrollSpace?.jobId === selected ? detailScrollSpace.height : 0;
      const rect = detailElement.getBoundingClientRect();
      const scrollTop = isMobile ? window.scrollY : main.scrollTop;
      const scrollportTop = isMobile ? 0 : main.getBoundingClientRect().top;
      const contentTop = rect.top - scrollportTop + scrollTop;
      const scrollHeight = Math.max(0, scrollElement.scrollHeight - currentSpace);
      const viewportHeight = isMobile ? window.innerHeight : main.clientHeight;
      const scrollMargin = isMobile ? 80 : 16;
      const requiredHeight = Math.max(
        0,
        viewportHeight - (scrollHeight - contentTop) - scrollMargin,
      );
      const height = requiredHeight <= viewportHeight * 0.45
        ? Math.ceil(requiredHeight)
        : 0;
      setDetailScrollSpace((current) =>
        current?.jobId === selected && Math.abs(current.height - height) < 1
          ? current
          : { jobId: selected, height },
      );
    };
    const frame = window.requestAnimationFrame(syncScrollSpace);
    window.addEventListener("resize", syncScrollSpace);
    return () => {
      window.cancelAnimationFrame(frame);
      window.removeEventListener("resize", syncScrollSpace);
    };
  }, [
    selected,
    detail.isLoading,
    detail.isError,
    detail.data?.id,
    detail.data?.status,
    Boolean(detail.data?.result),
    detailScrollSpace,
  ]);
  useEffect(() => {
    if (
      !selected ||
      detail.isLoading ||
      (!detail.data && !detail.isError) ||
      detailScrollSpace?.jobId !== selected
    ) return;
    const frame = window.requestAnimationFrame(() => {
      detailRef.current?.scrollIntoView({
        behavior: window.matchMedia("(prefers-reduced-motion: reduce)").matches
          ? "instant"
          : "smooth",
        block: "start",
      });
    });
    return () => window.cancelAnimationFrame(frame);
  }, [
    selected,
    detail.isLoading,
    detail.isError,
    detail.data?.id,
    detail.data?.status,
    Boolean(detail.data?.result),
    detailScrollSpace,
  ]);
  function selectJob(id: string) {
    setSelected(id);
    setRegisterMessage("");
    setJobActionMessage("");
    navigate(`/jobs?job=${encodeURIComponent(id)}`);
  }
  function clearSelection() {
    setSelected("");
    setRegisterMessage("");
    setJobActionMessage("");
    navigate("/jobs");
  }
  async function cancel(id: string) {
    if (pendingJobActions[id] || data.data?.find((job) => job.id === id)?.cancel_requested) return;
    setJobActionMessage("");
    setPendingJobActions((current) => ({ ...current, [id]: "cancel" }));
    try {
      await request(`/api/v1/jobs/${id}/cancel`, { method: "POST" });
      await Promise.all([data.refetch(), selected === id ? detail.refetch() : Promise.resolve()]);
    } catch (err) {
      setJobActionMessage(err instanceof Error ? err.message : "取消任务失败");
    } finally {
      setPendingJobActions((current) => {
        const next = { ...current };
        delete next[id];
        return next;
      });
    }
  }
  async function retry(id: string) {
    if (pendingJobActions[id]) return;
    setJobActionMessage("");
    setPendingJobActions((current) => ({ ...current, [id]: "retry" }));
    try {
      const next = await request<Job>(`/api/v1/jobs/${id}/retry`, {
        method: "POST",
      });
      selectJob(next.id);
      await data.refetch();
    } catch (err) {
      setJobActionMessage(err instanceof Error ? err.message : "重试任务失败");
    } finally {
      setPendingJobActions((current) => {
        const next = { ...current };
        delete next[id];
        return next;
      });
    }
  }
  async function register() {
    if (!detail.data) return;
    try {
      await request("/api/v1/models", {
        method: "POST",
        body: JSON.stringify({
          name: detail.data.config.name ?? "GearSense 模型",
          version: "1",
          job_id: detail.data.id,
          metadata: { registered_from: user.username },
        }),
      });
      setRegisterMessage("模型已注册");
      await models.refetch();
    } catch (err) {
      setRegisterMessage(err instanceof Error ? err.message : "注册失败");
    }
  }
  async function unregister() {
    const registered = models.data?.find((item) => item.job_id === selected);
    if (!registered) return;
    if (!window.confirm("确认注销这个已注册模型吗？")) return;
    try {
      await request(`/api/v1/models/${registered.id}`, { method: "DELETE" });
      setRegisterMessage("模型已注销");
      await models.refetch();
    } catch (err) {
      setRegisterMessage(err instanceof Error ? err.message : "注销失败");
    }
  }
  const result = detail.data?.result;
  const metrics = result?.metrics;
  const isMultilabel = result?.task_type === "multilabel";
  const detailProgress = Math.max(0, Math.min(100, Number(detail.data?.progress) || 0));
  const resultClassNames: string[] = Array.isArray(result?.classes)
    ? result.classes.map(String)
    : [];
  const resultClassIds: string[] = Array.isArray(result?.class_ids)
    ? result.class_ids.map(String)
    : [];
  const duplicateLabels = new Set(
    resultClassNames.filter((label, index) => resultClassNames.indexOf(label) !== index),
  );
  const classNameOccurrences = new Map<string, number>();
  const classDisplayNames = resultClassNames.map((label, index) => {
    if (!duplicateLabels.has(label)) return label;
    const occurrence = (classNameOccurrences.get(label) ?? 0) + 1;
    classNameOccurrences.set(label, occurrence);
    return `${label} (${occurrence})`;
  });
  const registeredModel = selected
    ? models.data?.find((item) => item.job_id === selected)
    : undefined;
  return (
    <section className="page">
      <div className="heading">
        <div>
          <h2>任务与评估</h2>
          <p>点击任务查看指标、混淆矩阵和模型注册操作。</p>
        </div>
      </div>
      <Panel title="训练任务">
        <div className="list job-list">
          {data.isLoading ? (
            <div className="job-list-state">正在读取任务…</div>
          ) : data.isError ? (
            <div className="job-inline-error">
              {data.error instanceof Error ? data.error.message : "任务列表读取失败"}
            </div>
          ) : data.data?.length ? data.data.map((job) => (
            <div
              className={`row selectable ${selected === job.id ? "selected" : ""}`}
              key={job.id}
              onClick={() => selectJob(job.id)}
              onKeyDown={(event) => {
                if (event.key === "Enter" || event.key === " ") {
                  event.preventDefault();
                  selectJob(job.id);
                }
              }}
              role="button"
              tabIndex={0}
              aria-current={selected === job.id ? "true" : undefined}
            >
              <div>
                <b>{job.config.name ?? job.id}</b>
                <small>
                  {job.config.dataset_name ?? job.config.dataset_id}
                  {jobStageLabel(job) && ` · ${jobStageLabel(job)}`}
                </small>
              </div>
              <div className="row-actions">
                <span className={`status ${job.status}`}>
                  {job.status === "running" ? `${job.progress}%` : jobStatusLabel(job.status)}
                </span>
                {["queued", "running"].includes(job.status) && (
                  job.cancel_requested || pendingJobActions[job.id] === "cancel" ? (
                    <span className="status cancelling">正在取消</span>
                  ) : (
                    <mdui-button
                      variant="outlined"
                      className="compact"
                      onKeyDown={(event) => event.stopPropagation()}
                      onClick={(event) => {
                        event.stopPropagation();
                        cancel(job.id);
                      }}
                    >
                      {createElement("mdui-icon-cancel", { slot: "icon" })}
                      取消
                    </mdui-button>
                  )
                )}
                {user.role !== "viewer" &&
                  ["failed", "cancelled"].includes(job.status) && (
                    <mdui-button
                      variant="outlined"
                      className="compact"
                      disabled={pendingJobActions[job.id] === "retry"}
                      onKeyDown={(event) => event.stopPropagation()}
                      onClick={(event) => {
                        event.stopPropagation();
                        retry(job.id);
                      }}
                    >
                      {createElement("mdui-icon-refresh", { slot: "icon" })}
                      重试
                    </mdui-button>
                  )}
                {user.role !== "viewer" && (user.role === "admin" || job.owner_id === user.id) && (
                  <RecordActions
                    name={job.config.name ?? job.id}
                    deleteNotice="此训练记录和本地训练产物将一并删除。若模型仍已注册，需先删除该模型。"
                    onRename={async (name) => {
                      await request(`/api/v1/jobs/${job.id}`, { method: "PATCH", body: JSON.stringify({ name }) });
                      await Promise.all([data.refetch(), detail.refetch()]);
                    }}
                    onDelete={async () => {
                      await request(`/api/v1/jobs/${job.id}`, { method: "DELETE" });
                      if (selected === job.id) clearSelection();
                      await Promise.all([data.refetch(), models.refetch()]);
                    }}
                  />
                )}
              </div>
            </div>
          )) : <div className="job-list-state">还没有训练任务。</div>}
        </div>
        {jobActionMessage && <Notice tone="error">{jobActionMessage}</Notice>}
      </Panel>
      {selected && detail.isLoading && (
        <div className="detail-stack" ref={detailRef}>
          <Panel
            title="运行详情"
            action={
              <mdui-button variant="text" className="compact" onClick={clearSelection}>
                {createElement(ChevronLeft, { size: 18, "aria-hidden": true })}
                返回任务列表
              </mdui-button>
            }
          >
            <div className="job-list-state">正在读取运行详情…</div>
          </Panel>
        </div>
      )}
      {selected && detail.isError && (
        <div className="detail-stack" ref={detailRef}>
          <Panel title="运行详情">
            <div className="job-detail-error">
              <div className="job-inline-error">
                {detail.error instanceof Error ? detail.error.message : "运行详情读取失败"}
              </div>
              <mdui-button variant="text" onClick={clearSelection}>返回任务列表</mdui-button>
            </div>
          </Panel>
        </div>
      )}
      {detail.data && (
        <div className="detail-stack" ref={detailRef}>
          <Panel
            title="运行详情"
            action={
              <mdui-button variant="text" className="compact" onClick={clearSelection}>
                {createElement(ChevronLeft, { size: 18, "aria-hidden": true })}
                返回任务列表
              </mdui-button>
            }
          >
            <div className="metadata-grid">
              <div>
                <b>实验</b>
                <span>{detail.data.config.name ?? detail.data.id}</span>
              </div>
              <div>
                <b>模型</b>
                <span>{result?.model ?? detail.data.config.model_id ?? "—"}</span>
              </div>
              <div>
                <b>数据集</b>
                <span>
                  {result?.dataset ?? detail.data.config.dataset_name ?? detail.data.config.dataset_id ?? "—"}
                </span>
              </div>
              <div>
                <b>任务类型</b>
                <span>
                  {isMultilabel
                    ? `复合故障多标签 · ${result?.labels?.length ?? 0} 个故障`
                    : "单故障分类"}
                </span>
              </div>
              <div>
                <b>状态</b>
                <span>{jobStatusDescription(detail.data)}</span>
              </div>
            </div>
            {["queued", "running"].includes(detail.data.status) && (
              <div className="job-progress">
                {detail.data.status === "running" && (
                  <>
                    <div className="job-progress-meta">
                      <span>训练进度</span>
                      <strong>{detailProgress}%</strong>
                    </div>
                    <div
                      className="job-progress-track"
                      role="progressbar"
                      aria-label="训练进度"
                      aria-valuemin={0}
                      aria-valuemax={100}
                      aria-valuenow={detailProgress}
                    >
                      <span style={{ width: `${detailProgress}%` }} />
                    </div>
                  </>
                )}
                <div className="job-progress-stage">
                  {detail.data.stage?.trim() && detail.data.stage !== detail.data.status && detail.data.stage !== jobStatusLabel(detail.data.status)
                    ? detail.data.stage
                    : detail.data.status === "queued" ? "等待训练资源" : "正在处理任务"}
                </div>
              </div>
            )}
            {result && (
              <div className="metadata-grid">
                <div>
                  <b>评估协议</b>
                  <span>{result.split ?? "—"}</span>
                </div>
                <div>
                  <b>特征</b>
                  <span>
                    {featureFamilyLabel(
                      result.feature_spec?.family ?? result.feature_mode,
                    )}{" "}
                    ·{" "}
                    {result.feature_spec?.feature_count ?? result.feature_count ?? "—"}{" "}
                    维
                  </span>
                </div>
                {result.feature_spec && (
                  <>
                    <div>
                      <b>采样率 / 通道</b>
                      <span>
                        {result.feature_spec.sample_rate_hz ?? "—"} Hz ·{" "}
                        {result.feature_spec.channel_count ?? "—"} 通道
                      </span>
                    </div>
                    <div>
                      <b>通道角色</b>
                      <span>
                        {(result.feature_spec.channel_details ?? [])
                          .map((channel: any) => `${channel.name} (${channel.role})`)
                          .join("、") || "—"}
                      </span>
                    </div>
                  </>
                )}
                <div>
                  <b>训练 / 验证 / 测试</b>
                  <span>
                    {metrics?.n_train ?? "—"} / {isMultilabel ? metrics?.n_validation ?? "—" : "—"} / {metrics?.n_test ?? "—"}
                  </span>
                </div>
                <div>
                  <b>最优参数</b>
                  <span>
                    {result.best_params
                      ? JSON.stringify(result.best_params)
                      : "—"}
                  </span>
                </div>
              </div>
            )}
            {detail.data.error && (
              <Notice tone="error">{detail.data.error}</Notice>
            )}
            {detail.data.status === "failed" && !detail.data.error && (
              <Notice tone="error">任务失败，但没有返回错误详情。</Notice>
            )}
            {detail.data.status === "completed" && !result && (
              <Notice tone="info">任务已完成，但没有返回评估结果。</Notice>
            )}
            {detail.data.status === "completed" && result && !metrics && (
              <Notice tone="info">此运行未提供评估指标。</Notice>
            )}
          </Panel>
          {!["queued", "running"].includes(detail.data.status) && (
            <Panel
              title="结果诊断"
              action={
                insights.data?.headline.delta != null ? (
                  <span className={`status ${insights.data.headline.delta >= 0 ? "completed" : "queued"}`}>
                    较上次 {insights.data.headline.delta >= 0 ? "+" : ""}
                    {insights.data.headline.delta.toFixed(2)}
                  </span>
                ) : undefined
              }
            >
              {insights.isLoading ? (
                <span className="muted">正在诊断…</span>
              ) : insights.data ? (
                <InsightList issues={insights.data.diagnostics} />
              ) : (
                <span className="muted">诊断暂不可用。</span>
              )}
            </Panel>
          )}
          {metrics && (
            <>
              {isMultilabel ? (
                <MultiLabelEvaluation result={result} metrics={metrics} />
              ) : (
                <>
              <div className="metric-grid">
                <Metric label="Accuracy" value={metrics.accuracy} />
                <Metric label="Macro F1" value={metrics.macro_f1} />
                <Metric label="Weighted F1" value={metrics.weighted_f1} />
                <Metric label="CV Macro F1" value={metrics.cv_macro_f1} />
              </div>
              <div
                className={`grid ${
                  (result.classes?.length ?? 0) > 8 ? "grid-wide-matrix" : ""
                }`}
              >
                <Panel title="混淆矩阵">
                  {Array.isArray(metrics.confusion_matrix) && metrics.confusion_matrix.length > 0 ? (
                    <ConfusionMatrix
                      matrix={metrics.confusion_matrix}
                      labels={classDisplayNames}
                      identifiers={resultClassIds}
                    />
                  ) : <div className="job-list-state">此运行未提供混淆矩阵。</div>}
                </Panel>
                <Panel title="各类别召回率">
                  {Array.isArray(metrics.recall) && metrics.recall.length > 0 ? (
                    <div className="recall-list">
                      {metrics.recall.map(
                        (value: number, index: number) => (
                          <div className="recall-row" key={index}>
                            <span>
                              {classDisplayNames[index] ?? `类别 ${index + 1}`}
                            </span>
                            <div className="bar">
                              <i
                                style={{
                                  width: `${Math.max(0, Math.min(1, value)) * 100}%`,
                                }}
                              />
                            </div>
                            <b>{(value * 100).toFixed(1)}%</b>
                          </div>
                        ),
                      )}
                    </div>
                  ) : <div className="job-list-state">此运行未提供分类召回率。</div>}
                </Panel>
              </div>
                </>
              )}
              {result.history?.length > 0 && (
                <Panel title="训练过程">
                  <div className="list">
                    {result.history.map((item: any) => (
                      <div className="row" key={item.epoch}>
                        <span>Epoch {item.epoch}</span>
                        <small>
                          loss {Number(item.train_loss).toFixed(4)} · test F1{" "}
                          {Number(item.test_macro_f1).toFixed(4)}
                        </small>
                      </div>
                    ))}
                  </div>
                </Panel>
              )}
              {user.role !== "viewer" &&
                (registeredModel ? (
                  <mdui-button variant="outlined" onClick={unregister}>
                    {createElement("mdui-icon-cancel", { slot: "icon" })}
                    注销已注册模型
                  </mdui-button>
                ) : (
                  <mdui-button variant="outlined" onClick={register}>
                    {createElement("mdui-icon-check-circle", {
                      slot: "icon",
                    })}
                    注册此模型
                  </mdui-button>
                ))}
              {registerMessage && (
                <Notice
                  tone={
                    registerMessage.includes("失败") ||
                    registerMessage.includes("已经") ||
                    registerMessage.includes("无法")
                      ? "error"
                      : "success"
                  }
                >
                  {registerMessage}
                </Notice>
              )}
            </>
          )}
        </div>
      )}
      {selected && detail.data && (
        <div
          className="detail-scroll-space"
          aria-hidden="true"
          style={{
            height: `${detailScrollSpace?.jobId === selected ? detailScrollSpace.height : 0}px`,
          }}
        />
      )}
    </section>
  );
}
function Metric({ label, value }: { label: string; value: number }) {
  return (
    <div className="metric">
      <span>{label}</span>
      <strong>
        {typeof value === "number" && Number.isFinite(value)
          ? `${(value * 100).toFixed(1)}%`
          : "—"}
      </strong>
    </div>
  );
}
function percent(value: number | undefined | null) {
  return typeof value === "number" && Number.isFinite(value)
    ? `${(value * 100).toFixed(1)}%`
    : "—";
}
function MultiLabelEvaluation({
  result,
  metrics,
}: {
  result: Record<string, any>;
  metrics: Record<string, any>;
}) {
  const labels: any[] = Array.isArray(metrics.per_label) ? metrics.per_label : [];
  const candidates: any[] = Array.isArray(result.candidate_models)
    ? [...result.candidate_models].sort(
        (a, b) => Number(b.validation_macro_f1) - Number(a.validation_macro_f1),
      )
    : [];
  return (
    <>
      <div className="metric-grid">
        <Metric label="标签完全匹配" value={metrics.exact_match} />
        <Metric label="Macro F1" value={metrics.macro_f1} />
        <Metric label="Micro F1" value={metrics.micro_f1} />
        <Metric label="Hamming Loss" value={metrics.hamming_loss} />
        <Metric label="验证集 Macro F1" value={metrics.validation_macro_f1} />
        <Metric label="默认阈值 Macro F1" value={metrics.default_macro_f1} />
      </div>
      <Panel title="各故障标签（测试集）">
        <div className="table-scroll">
          <table>
            <thead>
              <tr>
                <th>故障</th>
                <th>阈值</th>
                <th>精确率</th>
                <th>召回率</th>
                <th>F1</th>
                <th>实际正例</th>
                <th>预测正例</th>
                <th>TP</th>
                <th>FP</th>
                <th>FN</th>
                <th>TN</th>
              </tr>
            </thead>
            <tbody>
              {labels.map((item) => (
                <tr key={item.label}>
                  <td>{item.name ?? item.label}</td>
                  <td>{Number(item.threshold).toFixed(2)}</td>
                  <td>{percent(item.precision)}</td>
                  <td>{percent(item.recall)}</td>
                  <td>{percent(item.f1)}</td>
                  <td>{item.support}</td>
                  <td>{item.predicted}</td>
                  <td>{item.tp}</td>
                  <td>{item.fp}</td>
                  <td>{item.fn}</td>
                  <td>{item.tn}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Panel>
      {result.model_id === "auto" && candidates.length > 0 && (
        <Panel title="自动优化候选（按验证集 Macro F1 排序）">
          <div className="table-scroll">
            <table>
              <thead>
                <tr>
                  <th>通道方案</th>
                  <th>模型</th>
                  <th>默认阈值验证 F1</th>
                  <th>逐标签阈值验证 F1</th>
                </tr>
              </thead>
              <tbody>
                {candidates.map((item, index) => (
                  <tr key={`${item.channel_set}-${item.model}-${index}`}>
                    <td>{item.channel_set}</td>
                    <td>{item.model_name ?? item.model}</td>
                    <td>{percent(item.validation_macro_f1_default)}</td>
                    <td>{percent(item.validation_macro_f1)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Panel>
      )}
      <Notice>
        评估协议：{result.split ?? "—"}。逐标签阈值只在验证集选择，测试集不参与选择；窗口级标签
        {result.labels?.length ? `（${result.labels.length} 个故障）` : ""}仍需用未参与训练的独立采集文件复核，
        不能把同一来源文件的分时结果当作独立设备准确率。
      </Notice>
    </>
  );
}
function ConfusionMatrix({
  matrix,
  labels,
  identifiers,
}: {
  matrix: number[][];
  labels: string[];
  identifiers: string[];
}) {
  const dimension = Math.max(matrix.length, ...matrix.map((row) => row.length));
  const matrixLabels = Array.from(
    { length: dimension },
    (_, index) => labels[index] ?? `类别 ${index + 1}`,
  );
  return (
    <div
      className={`matrix ${matrix[0]?.length <= 4 ? "matrix-fit" : ""}`}
      style={{ ["--cols" as string]: matrix[0]?.length ?? 1 }}
      role="table"
      aria-label="混淆矩阵，行是真实类别，列是预测类别"
    >
      <div className="matrix-row matrix-header" role="row">
        <span className="matrix-cell label" role="columnheader">真实 / 预测</span>
        {matrix[0]?.map((_, index) => (
          <span className="matrix-cell axis" role="columnheader" title={identifiers[index] ? `${matrixLabels[index]} · ${identifiers[index]}` : matrixLabels[index]} key={index}>{matrixLabels[index]}</span>
        ))}
      </div>
      {matrix.map((row, i) => (
        <div className="matrix-row" role="row" key={i}>
          <span className="matrix-cell label" role="rowheader" title={identifiers[i] ? `${matrixLabels[i]} · ${identifiers[i]}` : matrixLabels[i]}>{matrixLabels[i]}</span>
          {row.map((value, j) => (
            <span
              className={`matrix-cell ${value ? "hot" : ""}`}
              role="cell"
              aria-label={`${matrixLabels[i]}，预测为 ${matrixLabels[j]}：${value}`}
              key={j}
            >
              {value}
            </span>
          ))}
        </div>
      ))}
    </div>
  );
}

function Models() {
  const navigate = useNavigate();
  const user = JSON.parse(
    localStorage.getItem("gearsense_user") ?? "null",
  ) as User | null;
  const data = useQuery({
    queryKey: ["models"],
    queryFn: () => request<Model[]>("/api/v1/models"),
  });
  async function activate(id: string) {
    await request(`/api/v1/models/${id}/activate`, { method: "POST" });
    data.refetch();
  }
  return (
    <section className="page">
      <div className="heading">
        <div>
          <h2>模型列表</h2>
        </div>
      </div>
      <Panel title="已注册模型">
        <div className="list">
          {data.data?.map((model) => (
            <div className="row" key={model.id}>
              <div>
                <b>
                  {model.name} v{model.version}
                </b>
                <small>{model.metadata?.dataset ?? model.artifact_uri}</small>
              </div>
              {user?.role !== "viewer" && (
                <div className="row-actions">
                  <mdui-button
                    variant={model.is_active ? "tonal" : "outlined"}
                    className={model.is_active ? "status completed" : "compact"}
                    onClick={() => activate(model.id)}
                  >
                    {model.is_active ? "active" : "启用"}
                  </mdui-button>
                  <mdui-button
                    variant="outlined"
                    className="compact"
                    onClick={() =>
                      navigate(`/jobs?job=${encodeURIComponent(model.job_id)}`)
                    }
                  >
                    {createElement("mdui-icon-open-in-new", { slot: "icon" })}
                    训练详情
                  </mdui-button>
                  {user && (user.role === "admin" || model.owner_id === user.id) && (
                    <RecordActions
                      name={model.name}
                      deleteNotice="该模型的预测记录和本地推理缓存将被删除；关联训练任务和共享模型文件会保留。"
                      onRename={async (name) => {
                        await request(`/api/v1/models/${model.id}`, { method: "PATCH", body: JSON.stringify({ name }) });
                        await data.refetch();
                      }}
                      onDelete={async () => {
                        await request(`/api/v1/models/${model.id}`, { method: "DELETE" });
                        await data.refetch();
                      }}
                    />
                  )}
                </div>
              )}
              {user?.role === "viewer" && (
                <mdui-button
                  variant="outlined"
                  className="compact"
                  onClick={() =>
                    navigate(`/jobs?job=${encodeURIComponent(model.job_id)}`)
                  }
                >
                  {createElement("mdui-icon-open-in-new", { slot: "icon" })}
                  训练详情
                </mdui-button>
              )}
            </div>
          ))}
        </div>
      </Panel>
    </section>
  );
}
function Predict() {
  const models = useQuery({
    queryKey: ["models"],
    queryFn: () => request<Model[]>("/api/v1/models"),
  });
  const [model, setModel] = useState("");
  const [input, setInput] = useState("");
  const [result, setResult] = useState("");
  const [parsed, setParsed] = useState<Record<string, any> | null>(null);
  const selectedModel = models.data?.find((item) => item.id === model);
  const featureSpec = selectedModel?.metadata?.feature_spec;
  const isMultilabelModel = selectedModel?.metadata?.task_type === "multilabel";
  async function submit(e: FormEvent) {
    e.preventDefault();
    try {
      const response = await request<Record<string, any>>("/api/v1/predictions", {
        method: "POST",
        body: JSON.stringify({
          model_id: model,
          values: JSON.parse(input),
        }),
      });
      setParsed(response);
      setResult(JSON.stringify(response, null, 2));
    } catch (err) {
      setParsed(null);
      setResult(err instanceof Error ? err.message : "推理失败");
    }
  }
  return (
    <section className="page">
      <div className="heading">
        <div>
          <h2>在线预测</h2>
        </div>
      </div>
      <div className="grid">
        <Panel title="输入信号">
          <form className="form" onSubmit={submit}>
            <MduiSelect
              label="模型"
              variant="outlined"
              value={model}
              onChange={(e) => setModel((e.target as HTMLInputElement).value)}
              required
            >
              <mdui-menu-item value="">请选择</mdui-menu-item>
              {models.data?.map((item) => (
                <mdui-menu-item value={item.id} key={item.id}>
                  {item.name} v{item.version}
                  {item.metadata?.task_type === "multilabel" ? " · 复合故障" : ""}
                </mdui-menu-item>
              ))}
            </MduiSelect>
            {featureSpec && (
              <div className="dataset-summary">
                <span>
                  特征路线 {featureFamilyLabel(featureSpec.family)} ·{" "}
                  {featureSpec.feature_count} 维
                </span>
                <span>
                  采样率 {featureSpec.sample_rate_hz} Hz · 要求{" "}
                  {featureSpec.channel_count} 个通道
                </span>
                <span>
                  预处理{" "}
                  {selectedModel?.metadata?.config?.preprocessing ??
                    "dataset_default"}
                </span>
                {isMultilabelModel && (
                  <span>
                    复合故障多标签 · {selectedModel?.metadata?.labels?.length ?? 0} 个故障 · 窗口{" "}
                    {featureSpec.window ?? "—"} 点
                  </span>
                )}
              </div>
            )}
            <mdui-text-field
              label="信号矩阵 JSON"
              variant="outlined"
              value={input}
              onInput={(e) => setInput((e.target as HTMLInputElement).value)}
              rows={10}
              placeholder={
                isMultilabelModel
                  ? "粘贴至少一个完整窗口的连续信号矩阵，例如 2048 行 × 8 列；系统按模型窗口切分并汇总逐窗口标签。"
                  : "[[0,0,0,0,0,0,0,0], ...]"
              }
              required
            />
            <mdui-button variant="filled" type="submit">
              {createElement("mdui-icon-play-arrow", { slot: "icon" })}
              运行预测
            </mdui-button>
          </form>
        </Panel>
        <Panel title="预测结果">
          {parsed?.task_type === "multilabel" ? (
            <div className="prediction-result">
              <div className="dataset-summary">
                <span>
                  分析 {parsed.windows} 个窗口 · 使用 {parsed.rows_used?.toLocaleString?.() ?? "—"} 行 ·
                  窗口 {parsed.window_length} 点
                </span>
                <span>
                  文件检出比例阈值 {Number(parsed.window_ratio).toFixed(2)} ·
                  至少 {(Number(parsed.window_ratio) * 100).toFixed(0)}% 的窗口命中才判为文件级检出
                </span>
              </div>
              <div className="prediction-tags">
                {parsed.detected?.some(Boolean) ? (
                  parsed.label_names?.map((name: string, index: number) =>
                    parsed.detected[index] ? (
                      <span className="status completed" key={name}>{name}</span>
                    ) : null,
                  )
                ) : (
                  <Notice tone="info">没有故障达到文件级检出比例；请查看下方逐故障得分。</Notice>
                )}
              </div>
              <div className="table-scroll">
                <table>
                  <thead>
                    <tr><th>故障</th><th>平均得分</th><th>逐标签阈值</th><th>窗口检出比例</th><th>文件级结果</th></tr>
                  </thead>
                  <tbody>
                    {(parsed.label_names ?? []).map((name: string, index: number) => (
                      <tr key={name}>
                        <td>{name}</td>
                        <td>{percent(parsed.scores?.[index])}</td>
                        <td>{Number(parsed.thresholds?.[index] ?? 0.5).toFixed(2)}</td>
                        <td>{percent(parsed.detection_ratio?.[index])}</td>
                        <td>{parsed.detected?.[index] ? "检出" : "未检出"}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <details>
                <summary>逐窗口标签（最多前 200 个窗口）</summary>
                <div className="table-scroll">
                  <table>
                    <thead><tr><th>窗口</th><th>标签</th></tr></thead>
                    <tbody>
                      {(parsed.window_labels ?? []).map((labels: string[], index: number) => (
                        <tr key={index}><td>{index + 1}</td><td>{labels.length ? labels.join("、") : "正常"}</td></tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </details>
              <details>
                <summary>完整 JSON</summary>
                <pre className="result">{result}</pre>
              </details>
            </div>
          ) : (
            <pre className="result">{result || "结果将在这里显示。"}</pre>
          )}
        </Panel>
      </div>
    </section>
  );
}

function Profile({ user }: { user: User }) {
  return (
    <section className="page">
      <div className="heading">
        <div>
          <h2>账户信息</h2>
          <p>当前登录账户和权限范围。</p>
        </div>
      </div>
      <Panel title="当前账户">
        <div className="metadata-grid">
          <div>
            <b>用户名</b>
            <span>{user.username}</span>
          </div>
          <div>
            <b>角色</b>
            <span>{user.role}</span>
          </div>
          <div>
            <b>状态</b>
            <span>{user.is_active ? "active" : "disabled"}</span>
          </div>
          <div>
            <b>账户创建</b>
            <span>
              {user.created_at
                ? new Date(user.created_at).toLocaleString()
                : "—"}
            </span>
          </div>
        </div>
        <Notice>
          权限由管理员分配。数据、任务、模型和预测记录会按账户权限隔离。
        </Notice>
      </Panel>
    </section>
  );
}

function AssistantSettings() {
  const config = useQuery({ queryKey: ["assistant-config"], queryFn: assistantConfig });
  const [provider, setProvider] = useState("openai-compatible");
  const [model, setModel] = useState("");
  const [baseUrl, setBaseUrl] = useState("");
  const [apiKey, setApiKey] = useState("");
  const [label, setLabel] = useState("");
  const [message, setMessage] = useState("");
  const [busy, setBusy] = useState(false);
  const [loaded, setLoaded] = useState(false);
  useEffect(() => {
    if (!config.data || loaded) return;
    setProvider(config.data.provider);
    setModel(config.data.model);
    setBaseUrl(config.data.base_url ?? "");
    setLabel(config.data.api_key_label ?? "");
    setLoaded(true);
  }, [config.data, loaded]);

  async function run(action: () => Promise<string>) {
    setBusy(true);
    try {
      setMessage(await action());
      setApiKey("");
      await config.refetch();
    } catch (error) {
      setMessage(error instanceof Error ? error.message : "操作失败");
    } finally {
      setBusy(false);
    }
  }

  function save(event: FormEvent) {
    event.preventDefault();
    void run(async () => {
      await saveAssistantConfig({
        provider,
        model,
        base_url: baseUrl.trim() || null,
        label,
        ...(apiKey.trim() ? { api_key: apiKey.trim() } : {}),
      });
      return "已保存";
    });
  }

  const source = config.data?.source;
  return (
    <Panel
      title="助手模型"
      action={
        config.data ? (
          <span className={`status ${config.data.enabled ? "completed" : "queued"}`}>
            {source === "database" ? "数据库配置" : source === "environment" ? "环境变量" : "未配置"}
          </span>
        ) : undefined
      }
    >
      <form className="form" onSubmit={save}>
        <label className="native-field">
          <span>服务类型</span>
          <select value={provider} onChange={(event) => setProvider(event.target.value)}>
            <option value="openai-compatible">OpenAI 兼容接口</option>
            <option value="ollama">本地 Ollama</option>
            <option value="mock">离线模拟（演示用）</option>
          </select>
        </label>
        <mdui-text-field
          label="模型名称"
          variant="outlined"
          value={model}
          onInput={(event) => setModel((event.target as HTMLInputElement).value)}
          required
        />
        <mdui-text-field
          label="接口地址（可选）"
          variant="outlined"
          value={baseUrl}
          onInput={(event) => setBaseUrl((event.target as HTMLInputElement).value)}
          placeholder="https://api.deepseek.com/v1"
        />
        <p className="muted">
          留空使用官方地址；使用中转或本地模型时，填以 /v1 结尾的地址。
        </p>
        <mdui-text-field
          label={config.data?.api_key_set ? "API 密钥（留空表示不修改）" : "API 密钥"}
          variant="outlined"
          type="password"
          autocomplete="new-password"
          value={apiKey}
          onInput={(event) => setApiKey((event.target as HTMLInputElement).value)}
        />
        <mdui-text-field
          label="密钥备注（可选）"
          variant="outlined"
          value={label}
          onInput={(event) => setLabel((event.target as HTMLInputElement).value)}
          placeholder="例如：团队 key A"
        />
        <div className="inline-controls">
          <mdui-button type="submit" variant="filled" disabled={busy}>保存配置</mdui-button>
          <mdui-button
            type="button"
            variant="outlined"
            disabled={busy || !config.data?.enabled}
            onClick={() => void run(async () => (await verifyAssistant()).message)}
          >
            测试连接
          </mdui-button>
          {config.data?.api_key_set && (
            <mdui-button
              type="button"
              variant="text"
              disabled={busy}
              onClick={() => {
                if (!window.confirm("确认清除已保存的 API 密钥吗？")) return;
                void run(async () => {
                  await clearAssistantKey();
                  return "密钥已清除";
                });
              }}
            >
              清除密钥
            </mdui-button>
          )}
        </div>
        <p className="muted">
          密钥保存后不会再显示，只能覆盖或清除。{config.data?.api_key_set ? "当前已保存一枚密钥。" : ""}
          {source === "environment" ? " 当前生效的是环境变量配置，保存后会优先使用数据库配置。" : ""}
        </p>
        {message && <Notice tone="info">{message}</Notice>}
      </form>
    </Panel>
  );
}

function Admin() {
  const users = useQuery({
    queryKey: ["users"],
    queryFn: () => request<User[]>("/api/v1/users"),
  });
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [role, setRole] = useState("researcher");
  const [message, setMessage] = useState("");
  async function create(e: FormEvent) {
    e.preventDefault();
    try {
      await request("/api/v1/users", {
        method: "POST",
        body: JSON.stringify({ username, password, role }),
      });
      setUsername("");
      setPassword("");
      setMessage("用户已创建");
      users.refetch();
    } catch (err) {
      setMessage(err instanceof Error ? err.message : "创建失败");
    }
  }
  async function toggle(item: User) {
    await request(`/api/v1/users/${item.id}`, {
      method: "PATCH",
      body: JSON.stringify({ is_active: !item.is_active }),
    });
    users.refetch();
  }
  async function changeRole(item: User, nextRole: string) {
    await request(`/api/v1/users/${item.id}`, {
      method: "PATCH",
      body: JSON.stringify({ role: nextRole }),
    });
    users.refetch();
  }
  return (
    <section className="page">
      <div className="heading">
        <div>
          <h2>用户与运行管理</h2>
          <p>管理员可以创建账户、调整角色、停用账户，并配置分析助手使用的模型。</p>
        </div>
      </div>
      <div className="grid">
        <Panel title="创建用户">
          <form className="form" onSubmit={create}>
            <mdui-text-field
              label="用户名"
              variant="outlined"
              value={username}
              onInput={(e) => setUsername((e.target as HTMLInputElement).value)}
              required
              minlength={3}
            />
            <mdui-text-field
              label="初始密码"
              variant="outlined"
              type="password"
              toggle-password
              value={password}
              onInput={(e) => setPassword((e.target as HTMLInputElement).value)}
              required
              minlength={8}
            />
            <MduiSelect
              label="角色"
              variant="outlined"
              value={role}
              onChange={(e) => setRole((e.target as HTMLInputElement).value)}
            >
              <mdui-menu-item value="researcher">researcher</mdui-menu-item>
              <mdui-menu-item value="viewer">viewer</mdui-menu-item>
              <mdui-menu-item value="admin">admin</mdui-menu-item>
            </MduiSelect>
            <mdui-button variant="filled" type="submit">
              {createElement("mdui-icon-add", { slot: "icon" })}
              创建账户
            </mdui-button>
            {message && (
              <Notice tone={message.includes("失败") ? "error" : "success"}>
                {message}
              </Notice>
            )}
          </form>
        </Panel>
        <Panel title="账户列表">
          <div className="list">
            {users.data?.map((item) => (
              <div className="row" key={item.id}>
                <div>
                  <b>{item.username}</b>
                  <small>{item.is_active ? "active" : "disabled"}</small>
                </div>
                <div className="row-actions">
                  <MduiSelect
                    className="compact role-select"
                    variant="outlined"
                    value={item.role}
                    onChange={(event) =>
                      changeRole(item, (event.target as HTMLInputElement).value)
                    }
                  >
                    <mdui-menu-item value="researcher">
                      researcher
                    </mdui-menu-item>
                    <mdui-menu-item value="viewer">viewer</mdui-menu-item>
                    <mdui-menu-item value="admin">admin</mdui-menu-item>
                  </MduiSelect>
                  <mdui-button
                    variant={item.is_active ? "outlined" : "tonal"}
                    className={item.is_active ? "compact" : "status completed"}
                    onClick={() => toggle(item)}
                  >
                    {item.is_active ? (
                      <>
                        {createElement("mdui-icon-cancel", { slot: "icon" })}
                        停用
                      </>
                    ) : (
                      <>
                        {createElement("mdui-icon-check-circle", {
                          slot: "icon",
                        })}
                        启用
                      </>
                    )}
                  </mdui-button>
                </div>
              </div>
            ))}
          </div>
        </Panel>
        <AssistantSettings />
      </div>
    </section>
  );
}

export default App;
