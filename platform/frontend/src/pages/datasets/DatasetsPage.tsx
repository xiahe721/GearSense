import { createElement, useState } from "react";
import { useLocation, useNavigate } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import { request } from "../../api/client";
import { datasetStatusLabel, sourceTypeLabel } from "../../app/formatters";
import type { Dataset, User } from "../../api/client";
import { Notice } from "../../components/Notice";
import { Panel } from "../../components/Panel";
import { RecordActions } from "../../components/RecordActions";
import { DatasetDetail } from "./DatasetDetail";

function DatasetsPage({
  user,
  onImport,
  onTrain,
}: {
  user: User;
  onImport: () => void;
  onTrain: (
    datasetId: string,
    selection: {
      classes: string[];
      groups: string[];
      metadata: Record<string, string>;
    },
  ) => void;
}) {
  const navigate = useNavigate();
  const location = useLocation();
  const data = useQuery({
    queryKey: ["datasets"],
    queryFn: () => request<Dataset[]>("/api/v1/datasets/versions"),
  });
  const [selected, setSelected] = useState(
    () => new URLSearchParams(location.search).get("dataset") ?? "",
  );
  const select = (id: string) => {
    setSelected(id);
    navigate(id ? `/datasets?dataset=${encodeURIComponent(id)}` : "/datasets", {
      replace: true,
    });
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
        {user.role !== "viewer" && (
          <mdui-button variant="filled" onClick={onImport}>
            {createElement("mdui-icon-upload", { slot: "icon" })}导入数据集
          </mdui-button>
        )}
      </div>
      <Panel title="已登记版本">
        <div className="list">
          {data.data?.length ? (
            data.data.map((item) => (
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
                <div className="dataset-version-copy">
                  <b>{item.name}</b>
                  <small>
                    {item.dataset_id} · {item.version} · {sourceTypeLabel(item.source_type)}
                  </small>
                </div>
                <div className="row-actions">
                  <span className={`status ${item.status === "validated" ? "completed" : item.status}`}>
                    {datasetStatusLabel(item.status)}
                  </span>
                  {(user.role === "admin" || item.owner_id === user.id) &&
                    user.role !== "viewer" && (
                      <RecordActions
                        name={item.name}
                        deleteNotice={
                          item.source_type === "browser_upload"
                            ? "应用保存的上传文件也会删除；外部挂载目录不会改动。"
                            : "仅删除数据集记录；外部挂载或历史数据文件不会改动。"
                        }
                        onRename={async (name) => {
                          await request(`/api/v1/datasets/${item.id}`, {
                            method: "PATCH",
                            body: JSON.stringify({ name }),
                          });
                          await Promise.all([data.refetch(), detail.refetch()]);
                        }}
                        onDelete={async () => {
                          await request(`/api/v1/datasets/${item.id}`, {
                            method: "DELETE",
                          });
                          if (selected === item.id) select("");
                          await data.refetch();
                        }}
                      />
                    )}
                </div>
              </div>
            ))
          ) : (
            <Notice>还没有登记的数据集版本。点击右上角开始导入。</Notice>
          )}
        </div>
      </Panel>
      {selected && detail.data && (
        <DatasetDetail
          key={selected}
          dataset={detail.data}
          canTrain={user.role !== "viewer"}
          onTrain={(selection) => onTrain(selected, selection)}
        />
      )}
    </section>
  );
}

export { DatasetsPage };
