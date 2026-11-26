import { createElement, useState } from "react";
import type { ParamDef } from "../planTypes";
import { MduiRangeSlider } from "./MduiRangeSlider";
import { optionLabel } from "../../../app/formatters";
import { MduiSelect } from "../../../components/MduiSelect";
import { MduiSegmented } from "./MduiSegmented";
import { MduiSwitch } from "./MduiSwitch";

function numeric(value: unknown, fallback = 0) {
  const number = Number(value);
  return Number.isFinite(number) ? number : fallback;
}

export function ParamField({
  param,
  value,
  onChange,
  labelPrefix,
}: {
  param: ParamDef;
  value: unknown;
  onChange: (value: unknown) => void;
  labelPrefix?: string;
}) {
  const base = param.label ?? param.id;
  const label = labelPrefix ? `${labelPrefix} · ${base}` : base;
  const [draft, setDraft] = useState("");
  if (param.type === "bool") {
    return (
      <div className="param-field">
        <MduiSwitch checked={Boolean(value ?? param.default)} onCheckedChange={(next) => onChange(next)}>
          {label}
        </MduiSwitch>
      </div>
    );
  }
  if (param.type === "select") {
    return (
      <MduiSelect
        label={label}
        variant="outlined"
        value={value == null ? "" : String(value)}
        onChange={(event) => {
          const raw = (event.target as HTMLInputElement).value;
          const match = (param.options ?? []).find((option) => String(option) === raw);
          onChange(match === undefined ? (raw === "" ? null : raw) : match);
        }}
      >
        {(param.options ?? []).map((option) => (
          <mdui-menu-item value={option == null ? "" : String(option)} key={String(option)}>
            {optionLabel(option)}
          </mdui-menu-item>
        ))}
      </MduiSelect>
    );
  }
  if (param.type === "edge_list") {
    const edges = Array.isArray(value) ? (value as Array<[number, number]>) : [];
    return (
      <div className="param-field">
        <label className="native-field"><span>{label}</span></label>
        <div className="edge-list">
          {edges.map((edge, index) => (
            <mdui-chip
              key={`${edge[0]}-${edge[1]}-${index}`}
              deletable
              onClick={(event) => {
                if ((event.target as HTMLElement).tagName === "MDUI-CHIP" && event.type === "click") return;
                const next = edges.filter((_, position) => position !== index);
                onChange(next);
              }}
            >
              {edge[0]}–{edge[1]} Hz
            </mdui-chip>
          ))}
        </div>
        <div className="edge-add">
          <mdui-text-field
            label="下限 Hz"
            type="number"
            variant="outlined"
            value={draft.split(",")[0] ?? ""}
            onInput={(event) =>
              setDraft(`${(event.target as HTMLInputElement).value},${draft.split(",")[1] ?? ""}`)
            }
          />
          <mdui-text-field
            label="上限 Hz"
            type="number"
            variant="outlined"
            value={draft.split(",")[1] ?? ""}
            onInput={(event) =>
              setDraft(`${draft.split(",")[0] ?? ""},${(event.target as HTMLInputElement).value}`)
            }
          />
          <mdui-button
            variant="outlined"
            onClick={() => {
              const [low, high] = draft.split(",").map((item) => Number(item));
              if (Number.isFinite(low) && Number.isFinite(high) && low < high) {
                onChange([...edges, [low, high]]);
                setDraft("");
              }
            }}
          >
            添加频带
          </mdui-button>
        </div>
      </div>
    );
  }
  if (param.type === "range") {
    const [low, high] = Array.isArray(value) ? value : [param.min ?? 0, param.max ?? 100];
    return (
      <div className="param-field">
        <label className="native-field"><span>{label}</span></label>
        <MduiRangeSlider
          min={Number(param.min ?? 0)}
          max={Number(param.max ?? 100)}
          step={1}
          value={[numeric(low), numeric(high)] as [number, number]}
          onChange={(next) => onChange(next)}
        />
      </div>
    );
  }
  if (param.type === "multi_select") {
    return (
      <MduiSelect
        multiple
        label={label}
        variant="outlined"
        value={Array.isArray(value) ? value.map(String) : []}
        onChange={(event) => {
          const element = event.target as unknown as { value: string | string[] };
          onChange(Array.isArray(element.value) ? element.value : [element.value]);
        }}
      >
        {(param.options ?? []).map((option) => (
          <mdui-menu-item value={String(option)} key={String(option)}>{optionLabel(option)}</mdui-menu-item>
        ))}
      </MduiSelect>
    );
  }
  if (param.type === "float_or_auto") {
    return (
      <MduiSelect
        label={label}
        variant="outlined"
        value={value === "auto" ? "auto" : String(value ?? "")}
        onChange={(event) => onChange((event.target as HTMLInputElement).value)}
      >
        <mdui-menu-item value="auto">自动（转速通道）</mdui-menu-item>
        {(value !== "auto" ? [String(value ?? param.default ?? "")] : []).map((item) => (
          <mdui-menu-item value={item} key={item}>{item}</mdui-menu-item>
        ))}
      </MduiSelect>
    );
  }
  return (
    <mdui-text-field
      label={label}
      type="number"
      variant="outlined"
      placeholder={param.type === "int_or_null" ? "不限制" : undefined}
      value={value == null ? "" : String(value)}
      min={typeof param.min === "number" ? param.min : undefined}
      max={typeof param.max === "number" ? param.max : undefined}
      onInput={(event) => {
        const raw = (event.target as HTMLInputElement).value;
        if (param.type === "int" || param.type === "int_or_null") {
          onChange(raw === "" && param.type === "int_or_null" ? null : Number(raw));
        } else {
          onChange(raw === "" ? null : Number(raw));
        }
      }}
    />
  );
}
