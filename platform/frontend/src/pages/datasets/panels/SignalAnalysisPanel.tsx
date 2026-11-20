import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { DatasetSegment, SignalPreview } from "../../../api/client";
import { formatMeasure } from "../../../app/formatters";
import { Panel } from "../../../components/Panel";
import { SignalChart } from "../SignalChart";

export function SignalAnalysisPanel({
  signal,
  activeRow,
  channels,
  selectedChannel,
  onChannelChange,
  signalMode,
  onSignalModeChange,
}: {
  signal: SignalPreview | undefined;
  activeRow: DatasetSegment | null;
  channels: any[];
  selectedChannel: number;
  onChannelChange: (channel: number) => void;
  signalMode: "waveform" | "spectrum";
  onSignalModeChange: (mode: "waveform" | "spectrum") => void;
}) {
  return (
    <Panel
      title="信号与统计"
      action={
        <div className="inline-controls">
          <div className="segmented compact-segmented">
            <mdui-button
              variant={signalMode === "waveform" ? "filled" : "text"}
              className="compact"
              onClick={() => onSignalModeChange("waveform")}
            >
              时域
            </mdui-button>
            <mdui-button
              variant={signalMode === "spectrum" ? "filled" : "text"}
              className="compact"
              onClick={() => onSignalModeChange("spectrum")}
            >
              频谱
            </mdui-button>
          </div>
          <label className="inline-field">
            通道
            <select
              value={selectedChannel}
              onChange={(event) => onChannelChange(Number(event.target.value))}
            >
              {channels.map((channel: any, index: number) => (
                <option key={channel.id ?? index} value={index}>
                  {channel.name ?? channel.source_column ?? `通道 ${index + 1}`}
                </option>
              ))}
            </select>
          </label>
        </div>
      }
    >
      <div className="signal-analysis">
        <div className="signal-plot-stack">
          <div className="signal-preview signal-chart-large">
            {signal ? (
              <SignalChart
                points={
                  signalMode === "waveform"
                    ? signal.values.map((value, index) => ({
                        x: signal!.times_s[index],
                        y: value,
                      }))
                    : signal.spectrum.map((point) => ({
                        x:
                          point.frequency_hz ?? point.frequency_per_sample ?? 0,
                        y: point.amplitude,
                      }))
                }
                xLabel={
                  signalMode === "waveform"
                    ? "时间 (s)"
                    : `频率 (${signal.frequency_unit})`
                }
              />
            ) : (
              <span className="muted">选择一个分段记录以查看信号预览。</span>
            )}
          </div>
          <div className="signal-distribution">
            <b>幅值分布</b>
            {signal?.histogram.length ? (
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={signal.histogram}
                  margin={{ top: 8, right: 12, left: 0, bottom: 4 }}
                >
                  <CartesianGrid
                    strokeDasharray="3 3"
                    vertical={false}
                    stroke="rgb(var(--mdui-color-outline-variant))"
                  />
                  <XAxis
                    dataKey="value"
                    type="number"
                    domain={["dataMin", "dataMax"]}
                    tick={{
                      fontSize: 10,
                      fill: "rgb(var(--mdui-color-on-surface-variant))",
                    }}
                  />
                  <YAxis
                    allowDecimals={false}
                    width={48}
                    tick={{
                      fontSize: 10,
                      fill: "rgb(var(--mdui-color-on-surface-variant))",
                    }}
                  />
                  <Tooltip
                    labelFormatter={(value) =>
                      `幅值 ${Number(value).toPrecision(5)}`
                    }
                    formatter={(value) => [value, "样本数"]}
                  />
                  <Bar dataKey="count" fill="rgb(var(--mdui-color-tertiary))" />
                </BarChart>
              </ResponsiveContainer>
            ) : (
              <span className="muted">暂无有效信号样本。</span>
            )}
          </div>
        </div>
        <div className="signal-summary">
          <div>
            <b>当前记录</b>
            <span>{signal?.file ?? activeRow?.file ?? "未选择"}</span>
          </div>
          <div>
            <b>区间</b>
            <span>
              {signal
                ? `${signal.start} – ${signal.start + signal.length}`
                : "—"}
            </span>
          </div>
          <div>
            <b>均值 / 标准差</b>
            <span>
              {signal
                ? `${formatMeasure(signal.summary.mean)} / ${formatMeasure(signal.summary.std)}`
                : "—"}
            </span>
          </div>
          <div>
            <b>范围 / RMS</b>
            <span>
              {signal
                ? `${formatMeasure(signal.summary.min)} … ${formatMeasure(signal.summary.max)} / ${formatMeasure(signal.summary.rms)}`
                : "—"}
            </span>
          </div>
          <div>
            <b>偏度 / 超额峭度</b>
            <span>
              {signal
                ? `${formatMeasure(signal.summary.skewness, 3)} / ${formatMeasure(signal.summary.kurtosis, 3)}`
                : "—"}
            </span>
          </div>
          <div>
            <b>峰值因子 / |幅值| P95</b>
            <span>
              {signal
                ? `${formatMeasure(signal.summary.crest_factor, 3)} / ${formatMeasure(signal.summary.p95_abs)}`
                : "—"}
            </span>
          </div>
          <div>
            <b>有效 / 非有限样本</b>
            <span>
              {signal
                ? `${signal.summary.valid_samples.toLocaleString()} / ${signal.summary.non_finite_samples.toLocaleString()}`
                : "—"}
            </span>
          </div>
        </div>
      </div>
    </Panel>
  );
}
