import { createElement } from "react";
import { useQuery } from "@tanstack/react-query";
import { BarChart3, Database, Settings2 } from "lucide-react";
import { request } from "../../api/client";
import type { Dataset, Job } from "../../api/client";
import type { Page } from "../../app/navigation";
import { jobStatusLabel } from "../../app/formatters";
import { Notice } from "../../components/Notice";
import { Panel } from "../../components/Panel";
import { Stat } from "../../components/Stat";

function DashboardPage({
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
            {jobs.data?.length ? jobs.data.slice(0, 5).map((job) => (
              <div className="row" key={job.id}>
                <div>
                  <b>{job.config.name ?? job.id.slice(0, 8)}</b>
                  <small>
                    {job.config.dataset_name ?? job.config.dataset_id} ·{" "}
                    {job.stage}
                  </small>
                </div>
                <span className={`status ${job.status}`}>
                  {job.status === "running" ? `${job.progress}%` : jobStatusLabel(job.status)}
                </span>
              </div>
            )) : <Notice>还没有训练任务。完成第一次训练后，评估和模型会出现在这里。</Notice>}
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

export { DashboardPage };
