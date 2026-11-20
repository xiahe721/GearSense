import { useEffect, useRef, useState } from "react";
import { useLocation, useNavigate } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import { jobInsights, request } from "../../api/client";
import type { Job, Model, User } from "../../api/client";
import { JobDetail } from "./JobDetail";
import { JobList } from "./JobList";

function JobsPage({ user }: { user: User }) {
  const location = useLocation();
  const navigate = useNavigate();
  const detailRef = useRef<HTMLDivElement | null>(null);
  const data = useQuery({
    queryKey: ["jobs"],
    queryFn: () => request<Job[]>("/api/v1/jobs"),
    refetchInterval: (query) =>
      query.state.data?.some((job) =>
        ["queued", "running"].includes(job.status),
      )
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
  const registered = selected
    ? models.data?.find((item) => item.job_id === selected)
    : undefined;
  const [registerMessage, setRegisterMessage] = useState("");
  const [jobActionMessage, setJobActionMessage] = useState("");
  const [pendingJobActions, setPendingJobActions] = useState<
    Record<string, "cancel" | "retry">
  >({});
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
      query.state.data &&
      ["queued", "running"].includes(query.state.data.status)
        ? 2500
        : false,
  });
  const detail = useQuery({
    queryKey: ["job", selected],
    queryFn: () => request<Job>(`/api/v1/jobs/${selected}`),
    enabled: Boolean(selected),
    refetchInterval: (query) =>
      query.state.data &&
      ["queued", "running"].includes(query.state.data.status)
        ? 2500
        : false,
  });
  useEffect(() => {
    if (!selected || detail.isLoading || (!detail.data && !detail.isError))
      return;
    const syncScrollSpace = () => {
      const detailElement = detailRef.current;
      const main = document.querySelector<HTMLElement>("#app-scroll");
      if (!detailElement || !main) return;
      const isMobile = window.matchMedia("(max-width: 960px)").matches;
      const scrollElement = isMobile
        ? (document.scrollingElement as HTMLElement | null)
        : main;
      if (!scrollElement) return;
      const currentSpace =
        detailScrollSpace?.jobId === selected ? detailScrollSpace.height : 0;
      const rect = detailElement.getBoundingClientRect();
      const scrollTop = isMobile ? window.scrollY : main.scrollTop;
      const scrollportTop = isMobile ? 0 : main.getBoundingClientRect().top;
      const contentTop = rect.top - scrollportTop + scrollTop;
      const scrollHeight = Math.max(
        0,
        scrollElement.scrollHeight - currentSpace,
      );
      const viewportHeight = isMobile ? window.innerHeight : main.clientHeight;
      const scrollMargin = isMobile ? 80 : 16;
      const requiredHeight = Math.max(
        0,
        viewportHeight - (scrollHeight - contentTop) - scrollMargin,
      );
      const height =
        requiredHeight <= viewportHeight * 0.45 ? Math.ceil(requiredHeight) : 0;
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
    )
      return;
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
    if (
      pendingJobActions[id] ||
      data.data?.find((job) => job.id === id)?.cancel_requested
    )
      return;
    setJobActionMessage("");
    setPendingJobActions((current) => ({ ...current, [id]: "cancel" }));
    try {
      await request(`/api/v1/jobs/${id}/cancel`, { method: "POST" });
      await Promise.all([
        data.refetch(),
        selected === id ? detail.refetch() : Promise.resolve(),
      ]);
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
  return (
    <section className="page">
      <div className="heading">
        <div>
          <h2>任务与评估</h2>
          <p>点击任务查看指标、混淆矩阵和模型注册操作。</p>
        </div>
      </div>
      <JobList
        user={user}
        jobs={data.data ?? []}
        isLoading={data.isLoading}
        errorMessage={
          data.isError
            ? data.error instanceof Error
              ? data.error.message
              : "任务列表读取失败"
            : null
        }
        selected={selected}
        pendingJobActions={pendingJobActions}
        jobActionMessage={jobActionMessage}
        onSelect={selectJob}
        onCancel={(id) => void cancel(id)}
        onRetry={(id) => void retry(id)}
        onRename={async (id, name) => {
          await request(`/api/v1/jobs/${id}`, {
            method: "PATCH",
            body: JSON.stringify({ name }),
          });
          await Promise.all([data.refetch(), detail.refetch()]);
        }}
        onDelete={async (id) => {
          await request(`/api/v1/jobs/${id}`, { method: "DELETE" });
          if (selected === id) clearSelection();
          await Promise.all([data.refetch(), models.refetch()]);
        }}
      />
      <JobDetail
        selected={selected}
        job={detail.data ?? null}
        isLoading={detail.isLoading}
        errorMessage={
          detail.isError
            ? detail.error instanceof Error
              ? detail.error.message
              : "运行详情读取失败"
            : null
        }
        insightsData={insights.data}
        insightsLoading={insights.isLoading}
        user={user}
        registeredModel={registered}
        registerMessage={registerMessage}
        containerRef={detailRef}
        onClear={clearSelection}
        onRegister={() => void register()}
        onUnregister={() => void unregister()}
      />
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

export { JobsPage };
