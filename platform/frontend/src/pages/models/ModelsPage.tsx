import { createElement } from "react";
import { useNavigate } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import { request } from "../../api/client";
import type { Model, User } from "../../api/client";
import { versionLabel } from "../../app/formatters";
import { Notice } from "../../components/Notice";
import { Panel } from "../../components/Panel";
import { RecordActions } from "../../components/RecordActions";

function ModelsPage({ user }: { user: User }) {
  const navigate = useNavigate();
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
          {data.data?.length ? data.data.map((model) => (
            <div className="row" key={model.id}>
              <div>
                <b>
                  {model.name} {versionLabel(model.version)}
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
                    {model.is_active ? "启用中" : "启用"}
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
                  {user &&
                    (user.role === "admin" || model.owner_id === user.id) && (
                      <RecordActions
                        name={model.name}
                        deleteNotice="该模型的预测记录和本地推理缓存将被删除；关联训练任务和共享模型文件会保留。"
                        onRename={async (name) => {
                          await request(`/api/v1/models/${model.id}`, {
                            method: "PATCH",
                            body: JSON.stringify({ name }),
                          });
                          await data.refetch();
                        }}
                        onDelete={async () => {
                          await request(`/api/v1/models/${model.id}`, {
                            method: "DELETE",
                          });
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
          )) : <Notice>还没有注册模型。在任务详情中查看评估结果后即可注册。</Notice>}
        </div>
      </Panel>
    </section>
  );
}

export { ModelsPage };
