import type { Plan, PlanSchema } from "../planTypes";
import { ParamField } from "../controls/ParamField";
import { channelRoleLabel } from "../../../app/formatters";
import { Notice } from "../../../components/Notice";

export function ScalogramStep({
  schema,
  plan,
  update,
}: {
  schema: PlanSchema;
  plan: Plan;
  update: (mutator: (draft: Plan) => void) => void;
}) {
  const scalogram = plan.representation.scalogram;
  if (!scalogram) return <Notice tone="error">当前不是时频路线，请返回上一步切换表征方式。</Notice>;
  return (
    <div className="form">
      <Notice tone="info">每个窗口生成一张“通道 × 尺度 × 时间”的尺度图；下一步的 CNN 使用这些图像训练。</Notice>
      <label className="native-field"><span>输入通道</span></label>
      <div className="check-grid channels">
        {schema.dataset.channels.filter((channel) => channel.role !== "speed" && channel.role !== "torque").map((channel) => (
          <mdui-checkbox
            key={channel.index}
            className="check-item"
            checked={scalogram.channels.includes(channel.index)}
            onChange={(event) => update((draft) => {
              const target = draft.representation.scalogram;
              if (!target) return;
              const enabled = (event.target as HTMLInputElement).checked;
              const next = new Set(target.channels);
              if (enabled) next.add(channel.index); else next.delete(channel.index);
              target.channels = [...next];
            })}
          >
            {channel.name}{channel.role !== "signal" ? ` · ${channelRoleLabel(channel.role)}` : ""}
          </mdui-checkbox>
        ))}
      </div>
      <div className="scalogram-params">
        {(schema.representations.find((item) => item.id === "scalogram")?.params ?? []).map((param) => (
          <ParamField
            key={param.id}
            param={param}
            value={(scalogram as unknown as Record<string, unknown>)[param.id]}
            onChange={(value) => update((draft) => {
              const target = draft.representation.scalogram as unknown as Record<string, unknown> | undefined;
              if (target) target[param.id] = value;
            })}
          />
        ))}
      </div>
      <div className="dataset-summary">
        <span>尺度数 {scalogram.n_scales} · 时间分箱 {scalogram.t_bins} · 频率 {scalogram.f_lo_hz}–{scalogram.f_hi_hz ?? schema.dataset.band_limit_hz} Hz</span>
        <span>输入形状：{scalogram.channels.length} 通道 × {scalogram.n_scales} 尺度 × {scalogram.t_bins} 时间</span>
      </div>
    </div>
  );
}
