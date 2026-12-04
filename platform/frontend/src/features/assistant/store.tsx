import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import type { ReactNode } from "react";
import type { Proposal } from "../../api/client";

export type AssistantTurn =
  | { role: "user"; text: string }
  | {
      role: "assistant";
      text: string;
      tools: Array<{ id?: string | null; name: string; ok: boolean | null; hint?: string | null }>;
      proposal?: Proposal;
      error?: string;
      /** true until the stream reports done or error */
      pending?: boolean;
      startedAt?: number;
    };

export type AssistantThread = {
  key: string;
  label: string;
  turns: AssistantTurn[];
  updatedAt: number;
};

type StoreValue = {
  threads: Record<string, AssistantThread>;
  order: string[];
  open: boolean;
  setOpen: (open: boolean) => void;
  activeKey: string;
  setActiveKey: (key: string, label: string) => void;
  clearThread: (key: string) => void;
  ask: (text: string) => void;
  takePending: () => string | null;
  append: (key: string, label: string, turn: AssistantTurn) => void;
  updateLast: (
    key: string,
    update: (turn: AssistantTurn) => AssistantTurn,
  ) => void;
  unread: number;
  markRead: () => void;
};

const STORAGE_KEY = "gearsense_assistant_threads_v1";
const MAX_TURNS = 60;

const AssistantStore = createContext<StoreValue | null>(null);

function loadThreads(): Record<string, AssistantThread> {
  try {
    const raw = sessionStorage.getItem(STORAGE_KEY);
    if (!raw) return {};
    const parsed = JSON.parse(raw) as Record<string, AssistantThread>;
    if (!parsed || typeof parsed !== "object") return {};
    // A tab closed mid-stream leaves a pending turn behind; it is not running.
    for (const thread of Object.values(parsed)) {
      thread.turns = (thread.turns ?? []).map((turn) =>
        turn.role === "assistant" && turn.pending
          ? { ...turn, pending: false, error: turn.error ?? "回答被中断（页面已刷新或关闭）" }
          : turn,
      );
    }
    return parsed;
  } catch {
    return {};
  }
}

function orderOf(threads: Record<string, AssistantThread>): string[] {
  return Object.values(threads)
    .sort((left, right) => right.updatedAt - left.updatedAt)
    .map((thread) => thread.key);
}

export function scopeKeyOf(scope: {
  dataset?: string;
  job?: string;
  upload?: string;
}): string {
  if (scope.upload) return `upload:${scope.upload}`;
  if (scope.job) return `job:${scope.job}`;
  if (scope.dataset) return `dataset:${scope.dataset}`;
  return "global";
}

export function scopeLabelOf(key: string): string {
  const [kind, id = ""] = key.split(":");
  const short = id.length > 8 ? `${id.slice(0, 8)}…` : id;
  if (kind === "dataset") return `数据集 ${short}`;
  if (kind === "job") return `任务 ${short}`;
  if (kind === "upload") return `导入 ${short}`;
  return "全局";
}

export function draftRev(plan: unknown): string {
  const text = JSON.stringify(plan ?? null);
  let hash = 5381;
  for (let index = 0; index < text.length; index += 1) {
    hash = ((hash << 5) + hash + text.charCodeAt(index)) | 0;
  }
  return `rev-${Math.abs(hash).toString(36)}`;
}

export function AssistantProvider({ children }: { children: ReactNode }) {
  const [threads, setThreads] = useState<Record<string, AssistantThread>>(loadThreads);
  const [open, setOpen] = useState(false);
  const [activeKey, setActive] = useState("global");
  const [pending, setPending] = useState<{ text: string; id: number } | null>(null);
  const [unread, setUnread] = useState(0);
  const seq = useRef(0);

  useEffect(() => {
    try {
      sessionStorage.setItem(STORAGE_KEY, JSON.stringify(threads));
    } catch {
      // A full or disabled storage must not break the panel.
    }
  }, [threads]);

  const setActiveKey = useCallback((key: string, label: string) => {
    setActive(key);
    setThreads((current) =>
      current[key]
        ? current
        : { ...current, [key]: { key, label, turns: [], updatedAt: Date.now() } },
    );
  }, []);

  const append = useCallback((key: string, label: string, turn: AssistantTurn) => {
    setThreads((current) => {
      const thread = current[key] ?? { key, label, turns: [], updatedAt: Date.now() };
      const turns = [...thread.turns, turn].slice(-MAX_TURNS);
      return { ...current, [key]: { ...thread, label, turns, updatedAt: Date.now() } };
    });
  }, []);

  const updateLast = useCallback(
    (key: string, update: (turn: AssistantTurn) => AssistantTurn) => {
      setThreads((current) => {
        const thread = current[key];
        if (!thread || !thread.turns.length) return current;
        const turns = [...thread.turns];
        const last = turns[turns.length - 1];
        turns[turns.length - 1] = update(last);
        return { ...current, [key]: { ...thread, turns, updatedAt: Date.now() } };
      });
    },
    [],
  );

  const clearThread = useCallback((key: string) => {
    setThreads((current) => {
      if (!current[key]) return current;
      const next = { ...current };
      delete next[key];
      return next;
    });
  }, []);

  const ask = useCallback((text: string) => {
    seq.current += 1;
    setPending({ text, id: seq.current });
    setOpen(true);
  }, []);

  const takePending = useCallback(() => {
    if (!pending) return null;
    const text = pending.text;
    setPending(null);
    return text;
  }, [pending]);

  const value = useMemo<StoreValue>(
    () => ({
      threads,
      order: orderOf(threads),
      open,
      setOpen,
      activeKey,
      setActiveKey,
      clearThread,
      ask,
      takePending,
      append,
      updateLast,
      unread,
      markRead: () => setUnread(0),
    }),
    [threads, open, activeKey, setActiveKey, clearThread, ask, takePending, append, updateLast, unread],
  );

  return <AssistantStore.Provider value={value}>{children}</AssistantStore.Provider>;
}

export function useAssistant(): StoreValue {
  const value = useContext(AssistantStore);
  if (!value) throw new Error("useAssistant must be used inside AssistantProvider");
  return value;
}

export function useAssistantAsk() {
  return useAssistant().ask;
}
