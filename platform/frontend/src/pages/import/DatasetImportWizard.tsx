import { createElement, useEffect, useRef, useState } from "react";
import type { FormEvent } from "react";
import {
  completeUpload,
  createUpload,
  previewUpload,
  probeUpload,
  request,
  uploadFile,
} from "../../api/client";
import type {
  DatasetPreview,
  DatasetProbe,
  ImportProposal,
  User,
} from "../../api/client";
import { Notice } from "../../components/Notice";
import { Panel } from "../../components/Panel";
import { ProgressDialog } from "../../components/ProgressDialog";
import { ImportMappingEditor } from "./ImportMappingEditor";
import { ProcessedPreview } from "./ProcessedPreview";
import type { ChannelMetadata, FileMetadata, Mapping } from "./types";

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
  const [fileMetadata, setFileMetadata] = useState<
    Record<string, FileMetadata>
  >({});
  const [channelMetadata, setChannelMetadata] = useState<
    Record<string, ChannelMetadata>
  >({});
  const [mapping, setMapping] = useState<Mapping>({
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
  const [processedPreview, setProcessedPreview] =
    useState<DatasetPreview | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [waiting, setWaiting] = useState<{
    title: string;
    detail: string;
  } | null>(null);
  const waitAbort = useRef<AbortController | null>(null);
  const draftActive = Boolean(
    file ||
    uploadId ||
    probe ||
    processedPreview ||
    name.trim() ||
    datasetId.trim() ||
    path.trim(),
  );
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
  const activeProbeFile =
    probe?.files.find((item) => item.file === previewFile) ?? probe?.files[0];
  const availableColumns = activeProbeFile?.numeric_columns ?? [];
  const allFiles = probe?.files ?? [];
  const visibleFiles = allFiles.filter((item) =>
    item.file.toLowerCase().includes(fileSearch.toLowerCase()),
  );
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
            currentLabel &&
            currentLabel !== singleSuggestion &&
            currentLabel !== multiSuggestion;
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
    const vibrationColumns = (first?.numeric_columns ?? []).filter((column) =>
      /vib|accel|accelerat/i.test(column),
    );
    const defaultSignalColumns = vibrationColumns.length
      ? vibrationColumns
      : (first?.numeric_columns ?? []).slice(0, 8);
    setSelectedFiles(eligible.map((item) => item.file));
    setPreviewFile(first?.file ?? "");
    setFileMetadata(
      Object.fromEntries(
        eligible.map((item) => [
          item.file,
          {
            label: item.suggested_label || "",
            group: item.file.replace(/\.[^.]+$/, ""),
            ...(item.suggested_metadata ?? {}),
          },
        ]),
      ),
    );
    setChannelMetadata(
      Object.fromEntries(
        (first?.numeric_columns ?? []).map((column) => {
          const lower = column.toLowerCase();
          const role = /vib|accel|accelerat/.test(lower)
            ? "vibration"
            : /speed|rpm/.test(lower)
              ? "speed"
              : /torque/.test(lower)
                ? "torque"
                : "signal";
          const name = column
            .replace(/^motor_vibration_/, "Motor vibration ")
            .replace(/^gearbox_vibration_/, "Gearbox vibration ")
            .replace(/_/g, " ");
          return [
            column,
            {
              name,
              role,
              unit: role === "vibration" ? "g" : role === "torque" ? "Nm" : "",
            },
          ];
        }),
      ),
    );
    if (result.hints?.[0]?.sample_rate_hz)
      updateMapping("sample_rate_hz", result.hints[0].sample_rate_hz);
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
        for (const [name, label] of Object.entries(
          appliedProposal.file_labels,
        )) {
          next[name] = { ...(next[name] ?? {}), label };
        }
        return next;
      });
    }
    if (Object.keys(appliedProposal.channel_roles ?? {}).length) {
      setChannelMetadata((current) => {
        const next = { ...current };
        for (const [column, role] of Object.entries(
          appliedProposal.channel_roles,
        )) {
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
    const currentFiles = selectedFiles.length
      ? selectedFiles
      : allFiles.map((item) => item.file);
    let result: Record<string, any> = {
      ...mapping,
      task_type: taskType,
      files: currentFiles,
      file_metadata: fileMetadata,
      channel_metadata: channelMetadata,
    };
    if (advancedMapping.trim()) {
      try {
        result = { ...result, ...JSON.parse(advancedMapping) };
      } catch {
        throw new Error("高级映射 JSON 格式不正确");
      }
    }
    return result;
  }
  async function makePreview(advance = true, automatic = false) {
    if (mode === "mounted") {
      if (advance) setStep(3);
      return;
    }
    if (!uploadId || !probe) throw new Error("请先上传并探测数据");
    const payload = {
      ...configuredMapping(),
      preview_only: true,
      preview_max_samples: 65536,
      preview_max_files: 12,
    };
    const result = automatic
      ? await previewUpload(uploadId, payload)
      : await withProgress(
          "正在生成预览",
          "后端正在按当前映射归一化文件并统计分段，请稍等。",
          (signal) => previewUpload(uploadId, payload, signal),
        );
    if (!result) return; // the user stopped waiting
    setProcessedPreview(result);
    if (advance) setStep(3);
  }
  const mappingFingerprint = JSON.stringify({
    mapping,
    selectedFiles,
    fileMetadata,
    channelMetadata,
    advancedMapping,
  });
  useEffect(() => {
    if (step !== 2 || mode !== "upload" || !uploadId || !probe) return;
    const timer = window.setTimeout(() => {
      void makePreview(false, true).catch((err) =>
        setMessage(err instanceof Error ? err.message : "预览失败"),
      );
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
            completeUpload(
              currentUploadId,
              { dataset_id: id, version, name, mapping: configured },
              signal,
            ),
        );
        if (!registered) {
          setMessage(
            "已停止等待。导入可能仍在后台完成，可稍后在数据总览查看。",
          );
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
      setMapping({
        channel_columns: [],
        label_column: "",
        sample_rate_hz: 25600,
        window_length: 2048,
        hop_length: 1024,
        default_label: "",
      });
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
          <p>
            按步骤上传、识别、映射并确认规范化结果，确认无误后才会登记为数据集版本。
          </p>
        </div>
        <mdui-button variant="outlined" onClick={onBack}>
          {createElement("mdui-icon-arrow-back", { slot: "icon" })}
          返回数据集概览
        </mdui-button>
      </div>
      <div className="wizard-steps" aria-label="导入步骤">
        {["基本信息", "文件识别与映射", "结果确认"].map((label, index) => (
          <div
            className={`wizard-step ${step === index + 1 ? "active" : ""} ${step > index + 1 ? "done" : ""}`}
            key={label}
          >
            <span>{index + 1}</span>
            <b>{label}</b>
          </div>
        ))}
      </div>
      <div className="grid dataset-page-layout">
        {user.role !== "viewer" ? (
          <Panel
            title={
              step === 1
                ? "1. 基本信息与数据源"
                : step === 2
                  ? "2. 文件识别与字段映射"
                  : "3. 结果确认"
            }
          >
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
                    onChange={(e) => {
                      setFile(e.target.files?.[0] ?? null);
                      setProbe(null);
                      setUploadId("");
                      setSelectedFiles([]);
                      setFileMetadata({});
                      setPreviewFile("");
                    }}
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
                <mdui-button
                  type="button"
                  variant="outlined"
                  onClick={() =>
                    void (async () => {
                      try {
                        setMessage("正在探测文件…");
                        await uploadAndProbe();
                        setMessage("探测完成，请确认字段映射");
                      } catch (err) {
                        setMessage(
                          err instanceof Error ? err.message : "探测失败",
                        );
                      }
                    })()
                  }
                >
                  {createElement("mdui-icon-search", { slot: "icon" })}
                  上传并探测字段
                </mdui-button>
              )}
              {step === 2 && mode === "upload" && probe && (
                <ImportMappingEditor
                  probe={probe}
                  activeProbeFile={activeProbeFile}
                  availableColumns={availableColumns}
                  allFiles={allFiles}
                  visibleFiles={visibleFiles}
                  selectedFiles={selectedFiles}
                  setSelectedFiles={setSelectedFiles}
                  setPreviewFile={setPreviewFile}
                  fileSearch={fileSearch}
                  setFileSearch={setFileSearch}
                  mapping={mapping}
                  updateMapping={updateMapping}
                  channelMetadata={channelMetadata}
                  setChannelMetadata={setChannelMetadata}
                  taskType={taskType}
                  changeTaskType={changeTaskType}
                  fileMetadata={fileMetadata}
                  setFileMetadata={setFileMetadata}
                  advancedMapping={advancedMapping}
                  setAdvancedMapping={setAdvancedMapping}
                  onPreview={() =>
                    void (async () => {
                      try {
                        await makePreview();
                      } catch (err) {
                        setMessage(
                          err instanceof Error ? err.message : "预览失败",
                        );
                      }
                    })()
                  }
                />
              )}
              {step === 2 && mode === "mounted" && (
                <>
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
                  <Notice>
                    服务器目录登记不转换文件。目录中的 segments.csv
                    若已声明采样率，以文件中的值为准；否则使用这里填写的采样率。
                  </Notice>
                  <mdui-button
                    type="button"
                    variant="tonal"
                    onClick={() =>
                      void (async () => {
                        try {
                          await makePreview();
                        } catch (err) {
                          setMessage(
                            err instanceof Error ? err.message : "预览失败",
                          );
                        }
                      })()
                    }
                  >
                    下一步：确认登记
                  </mdui-button>
                </>
              )}
              {processedPreview && (
                <ProcessedPreview
                  preview={processedPreview}
                  step={step}
                  submitting={submitting}
                  onBack={() => setStep(2)}
                  onAdvance={() => setStep(3)}
                />
              )}
              {step === 3 && mode === "mounted" && (
                <div className="processed-preview">
                  <div className="mapper-toolbar">
                    <b>登记确认</b>
                    <small>服务器目录将按当前路径直接登记。</small>
                  </div>
                  <Notice>
                    服务器目录登记不经过文件转换，确认名称、版本和路径后即可登记。
                  </Notice>
                  <div className="wizard-actions">
                    <mdui-button
                      type="button"
                      variant="outlined"
                      onClick={() => setStep(2)}
                    >
                      返回修改
                    </mdui-button>
                    <mdui-button
                      variant="filled"
                      type="submit"
                      disabled={submitting}
                    >
                      {createElement("mdui-icon-check", { slot: "icon" })}
                      确认并登记
                    </mdui-button>
                  </div>
                </div>
              )}
              {step === 1 && mode === "mounted" && (
                <mdui-button
                  type="button"
                  variant="tonal"
                  onClick={() => setStep(2)}
                >
                  下一步：确认路径
                </mdui-button>
              )}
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

export { DatasetImportWizard };
