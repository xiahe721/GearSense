import { useState } from "react";
import type { FeatureGroupSpec, Plan, PlanSchema } from "../planTypes";
import { groupDefaults } from "../planDefaults";
import { MduiSegmented } from "../controls/MduiSegmented";
import { ParamField } from "../controls/ParamField";
import { CodeField } from "../controls/CodeField";
import { Notice } from "../../../components/Notice";
import { request } from "../../../api/client";
import { channelRoleLabel } from "../../../app/formatters";
import { useAssistantAsk } from "../../../features/assistant/store";

export function FeatureStep({
  schema,
  plan,
  update,
}: {
  schema: PlanSchema;
  plan: Plan;
  update: (mutator: (draft: Plan) => void) => void;
}) {
  const ask = useAssistantAsk();
  const features = plan.representation.features;
  const [outputNames, setOutputNames] = useState((features?.custom?.output_names ?? []).join(", "));
  const [codeStatus, setCodeStatus] = useState("");
  if (!features) return <Notice tone="error">当前不是特征路线，请返回上一步切换表征方式。</Notice>;
  const familyDef = schema.representations.find((item) => item.id === "features")?.families?.find((item) => item.id === features.family);

  function setFamily(value: string) {
    update((draft) => {
      if (!draft.representation.features) return;
      draft.representation.features.family = value as "manual" | "compound" | "custom";
      draft.representation.features.groups = groupDefaults(schema, value);
      draft.representation.features.custom = value === "custom"
        ? { language: "python", api_version: 1, source: "", output_names: [], sha256: null }
        : null;
      draft.model.model_id = value === "compound" ? "random_forest" : "random_forest";
    });
  }

  function setGroup(index: number, mutator: (group: FeatureGroupSpec) => void) {
    update((draft) => {
      const group = draft.representation.features?.groups[index];
      if (group) mutator(group);
    });
  }

  return (
    <div className="form">
      <label className="native-field"><span>特征族</span></label>
      <MduiSegmented value={features.family} onChange={setFamily}>
        {(schema.representations.find((item) => item.id === "features")?.families ?? []).map((family) => (
          <mdui-segmented-button key={family.id} value={family.id} disabled={!family.available}>
            {family.label}
          </mdui-segmented-button>
        ))}
      </MduiSegmented>

      {features.family === "custom" ? (
        <>
          <Notice tone="info">自定义特征按窗口执行。代码必须返回 dict，键与下面的 output names 一致；维度自动计算。</Notice>
          <mdui-text-field
            label="输出名（逗号分隔）"
            variant="outlined"
            value={outputNames}
            onInput={(event) => {
              const value = (event.target as HTMLInputElement).value;
              setOutputNames(value);
              const names = value.split(",").map((item) => item.trim()).filter(Boolean);
              update((draft) => {
                if (draft.representation.features?.custom) draft.representation.features.custom.output_names = names;
              });
            }}
          />
          <CodeField
            value={features.custom?.source ?? ""}
            placeholder={'def extract(x, fs, meta):\n    return {"crest": float(np.max(np.abs(x[:, 0])))}'}
            onChange={(source) => update((draft) => {
              if (draft.representation.features?.custom) draft.representation.features.custom.source = source;
            })}
          />
          <div className="inline-controls">
            <mdui-button
              variant="outlined"
              onClick={() => {
                const source = features.custom?.source ?? "";
                const names = outputNames.split(",").map((item) => item.trim()).filter(Boolean);
                if (!source || !names.length) return;
                request("/api/v1/assistant/custom-code/validate", {
                  method: "POST",
                  body: JSON.stringify({ kind: "feature", source, output_names: names }),
                })
                  .then((result: any) => setCodeStatus(`校验通过：${Object.keys(result.sample ?? {}).join("、")}`))
                  .catch((error) => setCodeStatus(error instanceof Error ? error.message : "校验失败"));
              }}
            >
              校验代码
            </mdui-button>
            <mdui-button
              variant="text"
              onClick={() =>
                ask("写一个自定义特征 extract(x, fs, meta)：2–4 个有物理意义的指标，先用真实窗口校验，再给我可应用的提案。")
              }
            >
              让助手写
            </mdui-button>
            {codeStatus && <span className="muted">{codeStatus}</span>}
          </div>
        </>
      ) : (
        <>
          <div
            className="channel-matrix"
            style={{ gridTemplateColumns: `minmax(150px, 1.5fr) repeat(${schema.dataset.channels.length}, minmax(96px, 1fr))` }}
          >
            <div className="channel-matrix-head">特征组</div>
            {schema.dataset.channels.map((channel) => (
              <div className="channel-matrix-head" key={channel.index}>
                {channel.name}
                <small>{channelRoleLabel(channel.role)}</small>
              </div>
            ))}
            {(familyDef?.groups ?? []).map((group, groupIndex) => {
              const configured = features.groups.find((item) => item.id === group.id) ?? {
                id: group.id,
                enabled: true,
                channels: group.channels ?? schema.dataset.channels.map((channel) => channel.index),
                features: [],
                params: {},
              };
              return (
                <div className="channel-matrix-row" key={group.id}>
                  <div className="channel-matrix-cell group">
                    <mdui-checkbox
                      checked={configured.enabled}
                      onChange={(event) => setGroup(groupIndex, (draft) => { draft.enabled = (event.target as HTMLInputElement).checked; })}
                    >
                      {group.label}
                    </mdui-checkbox>
                  </div>
                  {schema.dataset.channels.map((channel) => {
                    const analysis = !["speed", "torque", "current", "temperature"].includes(channel.role);
                    const disabled = group.id !== "time" && !analysis;
                    const checked = configured.channels.includes(channel.index);
                    return (
                      <div className="channel-matrix-cell" key={channel.index}>
                        <mdui-checkbox
                          checked={checked}
                          disabled={disabled}
                          title={disabled ? "过程量通道不参与频域/包络特征" : channel.name}
                          onChange={(event) => update((draft) => {
                            const item = draft.representation.features?.groups.find((entry) => entry.id === group.id);
                            if (!item) return;
                            const enabled = (event.target as HTMLInputElement).checked;
                            const next = new Set(item.channels);
                            if (enabled) next.add(channel.index); else next.delete(channel.index);
                            item.channels = [...next];
                          })}
                        >
                          <span className="visually-hidden">{group.label} {channel.name}</span>
                        </mdui-checkbox>
                      </div>
                    );
                  })}
                </div>
              );
            })}
          </div>
          <div className="feature-groups">
            {(familyDef?.groups ?? []).map((group) => {
              const item = features.groups.find((entry) => entry.id === group.id);
              if (!item) return null;
              return (
                <mdui-card variant="outlined" className="feature-group-card" key={group.id}>
                  <div className="feature-group-head">
                    <b>{group.label}</b>
                    <small>{group.features.length} 项特征</small>
                  </div>
                  <div className="check-grid">
                    {group.features.map((feature) => (
                      <mdui-checkbox
                        key={feature}
                        className="check-item"
                        checked={!item.features.length || item.features.includes(feature)}
                        onChange={() => update((draft) => {
                          const configured = draft.representation.features?.groups.find((entry) => entry.id === group.id);
                          if (!configured) return;
                          const current = configured.features.length ? configured.features : [...group.features];
                          configured.features = current.includes(feature) ? current.filter((value) => value !== feature) : [...current, feature];
                        })}
                      >
                        {feature}
                      </mdui-checkbox>
                    ))}
                  </div>
                  {group.params.map((param) => (
                    <ParamField
                      key={param.id}
                      param={param}
                      value={item.params[param.id]}
                      onChange={(value) => update((draft) => {
                        const configured = draft.representation.features?.groups.find((entry) => entry.id === group.id);
                        if (configured) configured.params[param.id] = value;
                      })}
                    />
                  ))}
                </mdui-card>
              );
            })}
          </div>
        </>
      )}
    </div>
  );
}
