import { createElement, useEffect, useState } from "react";
import { useLocation } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import { datasetFeatureOptions, request } from "../../api/client";
import type {
  Dataset,
  FeatureOption,
  TrainingPlanProposal,
} from "../../api/client";
import { MduiSelect } from "../../components/MduiSelect";
import { Notice } from "../../components/Notice";
import { Panel } from "../../components/Panel";

function WorkflowPage({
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
  const [dataset, setDataset] = useState(
    () => new URLSearchParams(location.search).get("dataset") ?? "",
  );
  const [selectedClasses] = useState(() =>
    new URLSearchParams(location.search).getAll("class"),
  );
  const [selectedDataGroups] = useState(() =>
    new URLSearchParams(location.search).getAll("group"),
  );
  const [selectedMetadata] = useState<Record<string, string>>(() => {
    try {
      const value = new URLSearchParams(location.search).get("meta");
      const parsed = value ? JSON.parse(value) : {};
      return parsed && typeof parsed === "object" && !Array.isArray(parsed)
        ? parsed
        : {};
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
    {
      id: "compact",
      label: "A6 实验选择特征",
      groups: [],
      dimension: null,
      available: true,
      reason: null,
    },
    {
      id: "rich",
      label: "完整手工特征",
      groups: [],
      dimension: null,
      available: true,
      reason: null,
    },
    {
      id: "compound",
      label: "复合故障特征 (MCC5 v2)",
      groups: [],
      dimension: null,
      available: true,
      reason: null,
    },
  ];
  const selectedOverview =
    selectedDataset?.manifest.overview ?? selectedDataset?.manifest;
  const dataSelectionParts = [
    selectedClasses.length ? `类别 ${selectedClasses.join("、")}` : "",
    selectedDataGroups.length ? `分组 ${selectedDataGroups.join("、")}` : "",
    ...Object.entries(selectedMetadata).map(
      ([key, value]) => `${key} ${value}`,
    ),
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
  const availableChannels: Array<{
    index: number;
    label: string;
    role: string;
  }> = channelSource.map((channel: any, index: number) => ({
    index,
    label:
      typeof channel === "string"
        ? channel
        : (channel.name ??
          channel.channel ??
          channel.source_column ??
          `通道 ${index + 1}`),
    role: typeof channel === "string" ? "signal" : (channel.role ?? "signal"),
  }));
  const specChannels = featureOptionsData?.channels ?? [];
  const channelChoices = specChannels.length
    ? specChannels.map((channel) => ({
        index: channel.index,
        label: channel.name,
        role: channel.role,
      }))
    : availableChannels;
  useEffect(() => {
    if (!featureOptionsData || featureOptionsDataset === dataset) return;
    const usable = featureOptionsData.options.filter(
      (option) => option.available,
    );
    if (!usable.length) return;
    const next =
      usable.find((option) => option.id === featureMode) ?? usable[0];
    setFeatureMode(next.id);
    setGroups(next.groups.map((group) => group.id));
    setChannels(featureOptionsData.channels.map((channel) => channel.index));
    setFeatureOptionsDataset(dataset);
  }, [featureOptionsData, dataset, featureOptionsDataset]);
  useEffect(() => {
    if (!selectedDataset || featureOptionsData) return;
    const indices = availableChannels.map(
      (channel: { index: number; label: string; role: string }) =>
        channel.index,
    );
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
      const option = featureOptionsData?.options.find(
        (item) => item.id === "compound",
      );
      setGroups(
        option?.groups.map((group) => group.id) ?? [
          "time",
          "spectrum",
          "envelope",
        ],
      );
    } else {
      setSplitStrategy("file_temporal");
      const readable =
        featureOptionsData?.options.find(
          (item) => item.id === "compact" && item.available,
        ) ??
        featureOptionsData?.options.find(
          (item) => item.available && item.id !== "compound",
        );
      setFeatureMode(readable?.id ?? "compact");
      setGroups(
        readable?.groups.map((group) => group.id) ??
          (readable?.id === "rich"
            ? ["time", "frequency", "envelope"]
            : ["channel_std", "impulse", "spectrum"]),
      );
    }
  }
  useEffect(() => {
    if (!appliedPlan) return;
    const plan = appliedPlan.plan;
    if (plan.dataset_version_id !== dataset)
      setDataset(plan.dataset_version_id);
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
  const effectiveFeatureMode =
    taskType === "multilabel" ? "compound" : featureMode;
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
                  changeTaskType(
                    (e.target as HTMLInputElement).value as
                      "single" | "multilabel",
                  )
                }
              >
                <mdui-menu-item value="single">
                  单故障分类（原有路线）
                </mdui-menu-item>
                <mdui-menu-item value="multilabel">
                  复合故障多标签（MCC5 路线）
                </mdui-menu-item>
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
                    采样率{" "}
                    {selectedOverview?.sample_rate_hz ??
                      selectedOverview?.sampling_rate ??
                      "—"}{" "}
                    Hz · 窗口 {selectedOverview?.window ?? "—"}
                  </span>
                  {dataSelectionParts.length > 0 && (
                    <span>数据组合：{dataSelectionSummary}</span>
                  )}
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
                    整份文件留出需要每个标签组合至少有 3
                    份不同来源文件；不足时该组合自动改为文件内时间切分。验证集只用于选择逐标签阈值，测试集不参与选择。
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
                  {(
                    activeFeatureOption?.groups ??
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
                {selectedDataset && channelChoices.length ? (
                  <div className="check-grid channels">
                    {channelChoices.map(
                      ({
                        label,
                        index,
                        role,
                      }: {
                        index: number;
                        label: string;
                        role: string;
                      }) => (
                        <mdui-checkbox
                          className="check-item"
                          key={`${index}-${label}`}
                          checked={channels.includes(index)}
                          onChange={() => toggleChannel(index)}
                        >
                          {label}
                          {role !== "signal" ? ` · ${role}` : ""}
                        </mdui-checkbox>
                      ),
                    )}
                  </div>
                ) : (
                  <Notice>
                    请先在步骤 1
                    选择数据集版本，系统会显示该数据集的实际通道名称。
                  </Notice>
                )}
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
                    onChange={(e) =>
                      setMultiModel((e.target as HTMLInputElement).value)
                    }
                  >
                    <mdui-menu-item value="random_forest">
                      随机森林（逐故障二分类）
                    </mdui-menu-item>
                    <mdui-menu-item value="extra_trees">
                      极端随机树
                    </mdui-menu-item>
                    <mdui-menu-item value="svm">SVM (RBF)</mdui-menu-item>
                    <mdui-menu-item value="auto">
                      自动优化（通道 + 模型 + 阈值）
                    </mdui-menu-item>
                  </MduiSelect>
                  <Notice>
                    自动优化会在验证集上比较全部通道、振动通道、齿轮箱通道和马达通道，以及随机森林、极端随机树、SVM
                    与三模型平均融合；测试集只用于最终评估。
                  </Notice>
                </>
              ) : (
                <MduiSelect
                  label="模型"
                  variant="outlined"
                  value={model}
                  onChange={(e) =>
                    setModel((e.target as HTMLInputElement).value)
                  }
                >
                  <mdui-menu-item value="random_forest">
                    随机森林
                  </mdui-menu-item>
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
                      setSampleLimit(
                        Number((e.target as HTMLInputElement).value),
                      )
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
                  {taskType === "multilabel"
                    ? "复合故障多标签（MCC5 路线）"
                    : "单故障分类"}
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

export { WorkflowPage };
