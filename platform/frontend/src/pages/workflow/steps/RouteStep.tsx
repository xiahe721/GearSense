import { useEffect } from "react";
import type { Plan, PlanSchema } from "../planTypes";
import { groupDefaults, modelDefaults } from "../planDefaults";
import { MduiSegmented } from "../controls/MduiSegmented";
import { Notice } from "../../../components/Notice";

export function RouteStep({
  schema,
  plan,
  update,
}: {
  schema: PlanSchema;
  plan: Plan;
  update: (mutator: (draft: Plan) => void) => void;
}) {
  const multilabel = schema.tasks.find((item) => item.id === "multilabel");
  const featuresAvailable = schema.representations.find((item) => item.id === "features")?.available ?? false;
  const scalogram = schema.representations.find((item) => item.id === "scalogram");

  function changeTask(value: string) {
    update((draft) => {
      draft.task.type = value as Plan["task"]["type"];
      if (value === "multilabel") {
        draft.representation.kind = "features";
        if (draft.representation.features) {
          draft.representation.features.family = "compound";
          draft.representation.features.groups = groupDefaults(schema, "compound");
        }
        const disjoint = schema.splits.find((item) => item.id === "file_disjoint");
        draft.split.strategy = disjoint?.available === false ? "file_temporal" : "file_disjoint";
        draft.model.model_id = "random_forest";
        draft.model.params = {};
      }
    });
  }

  function changeRepresentation(value: string) {
    update((draft) => {
      draft.representation.kind = value as Plan["representation"]["kind"];
      if (value === "scalogram") {
        draft.task.type = "single";
        const vibrationChannels = schema.dataset.channels
          .filter((channel) => channel.role === "vibration")
          .map((channel) => channel.index);
        draft.representation.features = null;
        draft.representation.scalogram = {
          channels: vibrationChannels.length ? vibrationChannels : schema.dataset.channels.map((channel) => channel.index),
          engine: "auto",
          wavelet: "cmor1.5-1.0",
          n_scales: 40,
          f_lo_hz: 15,
          f_hi_hz: schema.dataset.band_limit_hz,
          t_bins: 128,
        };
        draft.model.model_id = "cnn_wavelet";
        draft.model.params = modelDefaults(schema.models.find((item) => item.id === "cnn_wavelet"));
        draft.split.strategy = "file_temporal";
        draft.split.cv_folds = 0;
      } else {
        draft.representation.features = {
          family: "manual",
          channels: schema.dataset.channels.map((channel) => channel.index),
          groups: groupDefaults(schema, "manual"),
          custom: null,
        };
        draft.representation.scalogram = null;
        draft.model.model_id = "random_forest";
        draft.model.params = modelDefaults(schema.models.find((item) => item.id === "random_forest"));
      }
    });
  }

  useEffect(() => {
    if (plan.task.type === "multilabel" && plan.representation.kind === "scalogram") {
      update((draft) => { draft.task.type = "single"; });
    }
  }, [plan.task.type, plan.representation.kind, update]);

  return (
    <div className="form">
      <label className="native-field"><span>任务类型</span></label>
      <MduiSegmented value={plan.task.type} onChange={changeTask}>
        <mdui-segmented-button value="single">单标签分类</mdui-segmented-button>
        <mdui-segmented-button value="multilabel" disabled={!multilabel?.available}>
          复合故障多标签
        </mdui-segmented-button>
      </MduiSegmented>
      {!multilabel?.available && <Notice tone="info">{multilabel?.reason ?? "该数据集不支持复合故障多标签"}</Notice>}

      <label className="native-field"><span>表征方式</span></label>
      <MduiSegmented value={plan.representation.kind} onChange={changeRepresentation}>
        <mdui-segmented-button value="features" disabled={!featuresAvailable}>手工特征</mdui-segmented-button>
        <mdui-segmented-button value="scalogram" disabled={!scalogram?.available}>小波 CWT + CNN</mdui-segmented-button>
      </MduiSegmented>

      {plan.representation.kind === "scalogram" ? (
        <Notice tone="info">时频 CNN 路线不经过特征选择；下一步直接配置小波、尺度图、网络与训练参数。</Notice>
      ) : plan.task.type === "multilabel" ? (
        <Notice tone="info">复合故障路线保留逐标签二分类与验证集阈值；特征族建议使用 compound，也可改用手工特征或自定义特征。</Notice>
      ) : (
        <Notice tone="info">一次训练只使用一个特征族。手工特征可精确选择通道、组、频带与特征；compound 保持 52 维/通道的当前定义。</Notice>
      )}
    </div>
  );
}
