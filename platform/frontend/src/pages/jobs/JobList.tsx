import { createElement } from "react";
import type { Job, User } from "../../api/client";
import { jobStageLabel, jobStatusLabel } from "../../app/formatters";
import { Notice } from "../../components/Notice";
import { Panel } from "../../components/Panel";
import { RecordActions } from "../../components/RecordActions";

type PendingJobAction = "cancel" | "retry";

function JobList({
  user,
  jobs,
  isLoading,
  errorMessage,
  selected,
  pendingJobActions,
  jobActionMessage,
  onSelect,
  onCancel,
  onRetry,
  onRename,
  onDelete,
}: {
  user: User;
  jobs: Job[];
  isLoading: boolean;
  errorMessage: string | null;
  selected: string;
  pendingJobActions: Record<string, PendingJobAction>;
  jobActionMessage: string;
  onSelect: (id: string) => void;
  onCancel: (id: string) => void;
  onRetry: (id: string) => void;
  onRename: (id: string, name: string) => Promise<void>;
  onDelete: (id: string) => Promise<void>;
}) {
  return (
    <Panel title="训练任务">
      <div className="list job-list">
        {isLoading ? (
          <div className="job-list-state">正在读取任务…</div>
        ) : Boolean(errorMessage) ? (
          <div className="job-inline-error">
            {errorMessage ?? "任务列表读取失败"}
          </div>
        ) : jobs.length ? (
          jobs.map((job) => (
            <div
              className={`row selectable ${selected === job.id ? "selected" : ""}`}
              key={job.id}
              onClick={() => onSelect(job.id)}
              onKeyDown={(event) => {
                if (event.key === "Enter" || event.key === " ") {
                  event.preventDefault();
                  onSelect(job.id);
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
                  {job.status === "running"
                    ? `${job.progress}%`
                    : jobStatusLabel(job.status)}
                </span>
                {["queued", "running"].includes(job.status) &&
                  (job.cancel_requested ||
                  pendingJobActions[job.id] === "cancel" ? (
                    <span className="status cancelling">正在取消</span>
                  ) : (
                    <mdui-button
                      variant="outlined"
                      className="compact"
                      onKeyDown={(event) => event.stopPropagation()}
                      onClick={(event) => {
                        event.stopPropagation();
                        onCancel(job.id);
                      }}
                    >
                      {createElement("mdui-icon-cancel", { slot: "icon" })}
                      取消
                    </mdui-button>
                  ))}
                {user.role !== "viewer" &&
                  ["failed", "cancelled"].includes(job.status) && (
                    <mdui-button
                      variant="outlined"
                      className="compact"
                      disabled={pendingJobActions[job.id] === "retry"}
                      onKeyDown={(event) => event.stopPropagation()}
                      onClick={(event) => {
                        event.stopPropagation();
                        onRetry(job.id);
                      }}
                    >
                      {createElement("mdui-icon-refresh", { slot: "icon" })}
                      重试
                    </mdui-button>
                  )}
                {user.role !== "viewer" &&
                  (user.role === "admin" || job.owner_id === user.id) && (
                    <RecordActions
                      name={job.config.name ?? job.id}
                      deleteNotice="此训练记录和本地训练产物将一并删除。若模型仍已注册，需先删除该模型。"
                      onRename={async (name) => onRename(job.id, name)}
                      onDelete={async () => onDelete(job.id)}
                    />
                  )}
              </div>
            </div>
          ))
        ) : (
          <div className="job-list-state">还没有训练任务。</div>
        )}
      </div>
      {jobActionMessage && <Notice tone="error">{jobActionMessage}</Notice>}
    </Panel>
  );
}

export { JobList };
