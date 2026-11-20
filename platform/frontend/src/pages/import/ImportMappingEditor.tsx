import { createElement } from "react";
import type { Dispatch, SetStateAction } from "react";
import type { DatasetProbe } from "../../api/client";
import { Notice } from "../../components/Notice";
import type { ChannelMetadata, FileMetadata, Mapping } from "./types";

type ProbeFile = DatasetProbe["files"][number];

export function ImportMappingEditor({
  probe,
  activeProbeFile,
  availableColumns,
  allFiles,
  visibleFiles,
  selectedFiles,
  setSelectedFiles,
  setPreviewFile,
  fileSearch,
  setFileSearch,
  mapping,
  updateMapping,
  channelMetadata,
  setChannelMetadata,
  taskType,
  changeTaskType,
  fileMetadata,
  setFileMetadata,
  advancedMapping,
  setAdvancedMapping,
  onPreview,
}: {
  probe: DatasetProbe;
  activeProbeFile: ProbeFile | undefined;
  availableColumns: string[];
  allFiles: ProbeFile[];
  visibleFiles: ProbeFile[];
  selectedFiles: string[];
  setSelectedFiles: Dispatch<SetStateAction<string[]>>;
  setPreviewFile: Dispatch<SetStateAction<string>>;
  fileSearch: string;
  setFileSearch: Dispatch<SetStateAction<string>>;
  mapping: Mapping;
  updateMapping: (key: string, value: any) => void;
  channelMetadata: Record<string, ChannelMetadata>;
  setChannelMetadata: Dispatch<SetStateAction<Record<string, ChannelMetadata>>>;
  taskType: "single" | "multilabel";
  changeTaskType: (value: "single" | "multilabel") => void;
  fileMetadata: Record<string, FileMetadata>;
  setFileMetadata: Dispatch<SetStateAction<Record<string, FileMetadata>>>;
  advancedMapping: string;
  setAdvancedMapping: Dispatch<SetStateAction<string>>;
  onPreview: () => void;
}) {
  return (
    <div className="dataset-mapper">
      <div className="mapper-toolbar">
        <b>字段映射</b>
        <small>
          {probe.file_count} 个可读数据文件 / 压缩包共 {probe.tree_file_count}{" "}
          个文件 · {probe.supported_suffixes.join("、")}
        </small>
      </div>
      {probe.hints?.map((hint) => (
        <div className="dataset-detection" key={hint.id}>
          <b>自动识别：{hint.name}</b>
          <span>
            置信度 {Math.round(hint.confidence * 100)}% · 建议采样率{" "}
            {hint.sample_rate_hz} Hz
          </span>
          <small>
            建议通道：{hint.channels?.join(" / ")}
            ；文件名类别关键词：{hint.fault_tokens?.join("、")}
          </small>
        </div>
      ))}
      <details className="archive-tree">
        <summary>压缩包完整目录结构（{probe.tree.length} 项）</summary>
        <div className="tree-list">
          {probe.tree.map((entry) => (
            <div
              className={
                !entry.supported && entry.type === "file" ? "unsupported" : ""
              }
              key={entry.path}
            >
              <code>
                {entry.type === "directory" ? "▸ " : "  "}
                {entry.path}
              </code>
              <small>
                {entry.type === "file"
                  ? `${(entry.size_bytes / 1024).toFixed(1)} KB${entry.supported ? " · 可识别" : " · 暂不解析"}`
                  : "目录"}
              </small>
            </div>
          ))}
        </div>
      </details>
      <label>
        参与导入的文件
        <div className="mapper-toolbar">
          <input
            value={fileSearch}
            onChange={(event) => setFileSearch(event.target.value)}
            placeholder="按文件名或目录筛选"
          />
          <span>
            <button
              type="button"
              className="text-action"
              onClick={() =>
                setSelectedFiles((current) => [
                  ...new Set([
                    ...current,
                    ...visibleFiles
                      .filter((item) => !item.error)
                      .map((item) => item.file),
                  ]),
                ])
              }
            >
              全选筛选结果
            </button>
            <button
              type="button"
              className="text-action"
              onClick={() =>
                setSelectedFiles((current) =>
                  current.filter(
                    (value) =>
                      !visibleFiles.some((item) => item.file === value),
                  ),
                )
              }
            >
              取消筛选结果
            </button>
          </span>
        </div>
        <div className="check-grid">
          {visibleFiles.map((item) => (
            <label className="check-item" key={item.file}>
              <input
                type="checkbox"
                checked={selectedFiles.includes(item.file)}
                disabled={Boolean(item.error)}
                onChange={(event) =>
                  setSelectedFiles((current) =>
                    event.target.checked
                      ? [...current, item.file]
                      : current.filter((value) => value !== item.file),
                  )
                }
              />
              {item.file}
              {taskType === "multilabel"
                ? item.suggested_labels?.length
                  ? ` · ${item.suggested_labels.join("＋")}`
                  : ""
                : item.suggested_label
                  ? ` · ${item.suggested_label}`
                  : ""}
              {item.error ? `（${item.error}）` : ""}
            </label>
          ))}
        </div>
      </label>
      <label>
        预览文件
        <select
          value={activeProbeFile?.file ?? ""}
          onChange={(event) => setPreviewFile(event.target.value)}
        >
          {allFiles.map((item) => (
            <option value={item.file} key={item.file}>
              {item.file}
            </option>
          ))}
        </select>
      </label>
      <label>
        信号列（可多选）
        <select
          multiple
          value={mapping.channel_columns ?? []}
          onChange={(event) =>
            updateMapping(
              "channel_columns",
              Array.from(
                event.target.selectedOptions,
                (option) => option.value,
              ),
            )
          }
        >
          {availableColumns.map((column) => (
            <option value={column} key={column}>
              {column}
            </option>
          ))}
        </select>
      </label>
      <details className="archive-tree">
        <summary>通道语义、单位和角色</summary>
        <div className="table-scroll file-metadata">
          <table>
            <thead>
              <tr>
                <th>源列</th>
                <th>显示名称</th>
                <th>角色</th>
                <th>单位</th>
              </tr>
            </thead>
            <tbody>
              {(mapping.channel_columns ?? []).map((column: string) => (
                <tr key={column}>
                  <td>{column}</td>
                  <td>
                    <input
                      value={channelMetadata[column]?.name ?? column}
                      onChange={(event) =>
                        setChannelMetadata((current) => ({
                          ...current,
                          [column]: {
                            ...current[column],
                            name: event.target.value,
                          },
                        }))
                      }
                    />
                  </td>
                  <td>
                    <select
                      value={channelMetadata[column]?.role ?? "signal"}
                      onChange={(event) =>
                        setChannelMetadata((current) => ({
                          ...current,
                          [column]: {
                            ...current[column],
                            role: event.target.value,
                          },
                        }))
                      }
                    >
                      <option value="vibration">振动</option>
                      <option value="speed">转速 / 键相信号</option>
                      <option value="torque">扭矩</option>
                      <option value="current">电流</option>
                      <option value="temperature">温度</option>
                      <option value="signal">其他信号</option>
                    </select>
                  </td>
                  <td>
                    <input
                      value={channelMetadata[column]?.unit ?? ""}
                      onChange={(event) =>
                        setChannelMetadata((current) => ({
                          ...current,
                          [column]: {
                            ...current[column],
                            unit: event.target.value,
                          },
                        }))
                      }
                      placeholder="g、m/s²、Nm"
                    />
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
      <label>
        标签识别方式
        <select
          value={taskType}
          onChange={(event) =>
            changeTaskType(event.target.value as "single" | "multilabel")
          }
        >
          <option value="single">单标签（每个窗口一个类别，原有路线）</option>
          <option value="multilabel">
            多标签复合故障（同一窗口可包含多个故障）
          </option>
        </select>
      </label>
      {taskType === "multilabel" && (
        <Notice>
          复合故障路线按文件名或“人工标签”列读取故障集合：多个故障用 ＋
          分隔，例如
          teeth_break＋bearing_inner；正常文件填“正常”。每个故障都需要同时有出现和不出现的训练样本，能否识别复合故障还取决于数据是否真正覆盖这些状态。
        </Notice>
      )}
      <label>
        标签列
        <select
          value={mapping.label_column ?? ""}
          onChange={(event) =>
            updateMapping("label_column", event.target.value)
          }
        >
          <option value="">无，使用文件名/默认标签</option>
          {(activeProbeFile?.columns ?? []).map((column) => (
            <option value={column} key={column}>
              {column}
            </option>
          ))}
        </select>
      </label>
      <div className="param-row">
        <label>
          文本分隔符
          <select
            value={mapping.delimiter ?? "auto"}
            onChange={(event) =>
              updateMapping(
                "delimiter",
                event.target.value === "auto" ? undefined : event.target.value,
              )
            }
          >
            <option value="auto">自动探测</option>
            <option value=",">逗号</option>
            <option value=";">分号</option>
            <option value="\t">Tab</option>
            <option value="whitespace">空白</option>
          </select>
        </label>
        <label className="check-item">
          <input
            type="checkbox"
            checked={mapping.has_header !== false}
            onChange={(event) =>
              updateMapping("has_header", event.target.checked)
            }
          />
          首行是列名
        </label>
      </div>
      <label>
        矩阵方向
        <select
          value={mapping.orientation ?? "samples_by_channels"}
          onChange={(event) => updateMapping("orientation", event.target.value)}
        >
          <option value="samples_by_channels">每行一个采样点</option>
          <option value="channels_by_samples">每行一个通道</option>
        </select>
      </label>
      <div className="param-row">
        <mdui-text-field
          label="采样率 Hz"
          type="number"
          variant="outlined"
          value={String(mapping.sample_rate_hz)}
          onInput={(event) =>
            updateMapping(
              "sample_rate_hz",
              Number((event.target as HTMLInputElement).value),
            )
          }
        />
        <mdui-text-field
          label="窗口点数"
          type="number"
          variant="outlined"
          value={String(mapping.window_length)}
          onInput={(event) =>
            updateMapping(
              "window_length",
              Number((event.target as HTMLInputElement).value),
            )
          }
        />
        <mdui-text-field
          label="步长点数"
          type="number"
          variant="outlined"
          value={String(mapping.hop_length)}
          onInput={(event) =>
            updateMapping(
              "hop_length",
              Number((event.target as HTMLInputElement).value),
            )
          }
        />
      </div>
      <mdui-text-field
        label="没有标签时的默认类别"
        variant="outlined"
        value={mapping.default_label ?? ""}
        onInput={(event) =>
          updateMapping(
            "default_label",
            (event.target as HTMLInputElement).value,
          )
        }
        placeholder="留空则使用文件名"
      />
      <label>
        高级映射 JSON（可选）
        <textarea
          rows={7}
          value={advancedMapping}
          onChange={(event) => setAdvancedMapping(event.target.value)}
          placeholder={
            '例如：{\n  "file_labels": {"run_01.csv": "normal"},\n  "group_id": "machine_01"\n}'
          }
        />
      </label>
      {activeProbeFile?.preview && (
        <div className="table-scroll">
          <table>
            <thead>
              <tr>
                {(activeProbeFile.columns ?? []).map((column) => (
                  <th key={column}>{column}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {activeProbeFile.preview.map((row, index) => (
                <tr key={index}>
                  {row.map((cell, cellIndex) => (
                    <td key={cellIndex}>{cell}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      <details className="archive-tree">
        <summary>
          按文件编辑类别、试验分组及工况 metadata（
          {selectedFiles.length} 个已选）
        </summary>
        <div className="table-scroll file-metadata">
          <table>
            <thead>
              <tr>
                <th>文件</th>
                <th>自动标签</th>
                <th>人工标签</th>
                <th>分组 / 试验 ID</th>
                <th>工况</th>
                <th>严重程度</th>
                <th>转速 RPM</th>
                <th>负载 Nm</th>
              </tr>
            </thead>
            <tbody>
              {allFiles
                .filter((item) => selectedFiles.includes(item.file))
                .map((item) => (
                  <tr key={item.file}>
                    <td>{item.file}</td>
                    {(
                      [
                        "label",
                        "group",
                        "condition",
                        "severity",
                        "speed_rpm",
                        "load_nm",
                      ] as const
                    ).map((field) => (
                      <td key={field}>
                        <input
                          aria-label={`${item.file} ${field}`}
                          value={fileMetadata[item.file]?.[field] ?? ""}
                          onChange={(event) =>
                            setFileMetadata((current) => ({
                              ...current,
                              [item.file]: {
                                ...current[item.file],
                                [field]: event.target.value,
                              },
                            }))
                          }
                          placeholder={
                            field === "label"
                              ? taskType === "multilabel"
                                ? item.suggested_labels?.join("＋") ||
                                  "例如 teeth_break＋bearing_inner"
                                : item.suggested_label || "文件名"
                              : field === "group"
                                ? "同一设备或试验分同组"
                                : "手动标注"
                          }
                        />
                      </td>
                    ))}
                  </tr>
                ))}
            </tbody>
          </table>
        </div>
      </details>
      <mdui-button type="button" variant="tonal" onClick={onPreview}>
        {createElement("mdui-icon-play-arrow", { slot: "icon" })}
        生成处理预览
      </mdui-button>
    </div>
  );
}
