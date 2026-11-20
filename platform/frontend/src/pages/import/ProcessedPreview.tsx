import { createElement } from "react";
import type { DatasetPreview } from "../../api/client";
import { Stat } from "../../components/Stat";

export function ProcessedPreview({
  preview,
  step,
  submitting,
  onBack,
  onAdvance,
}: {
  preview: DatasetPreview;
  step: number;
  submitting: boolean;
  onBack: () => void;
  onAdvance: () => void;
}) {
  return (
    <div className="processed-preview">
      <div className="mapper-toolbar">
        <b>处理结果确认</b>
        <small>以下内容来自临时规范化结果，确认后才会正式登记。</small>
      </div>
      <>
        <div className="stats preview-stats">
          <Stat label="处理窗口" value={preview.overview.segment_count ?? 0} />
          <Stat label="信号文件" value={preview.overview.file_count ?? 0} />
          <Stat
            label="采样率"
            value={`${preview.overview.sample_rate_hz ?? 0} Hz`}
          />
          <Stat label="通道数" value={preview.overview.channels?.length ?? 0} />
          <Stat
            label="输入 shape"
            value={
              preview.overview.source_shapes?.[0]?.shape?.join(" × ") ?? "—"
            }
          />
        </div>
        <div className="preview-class-list">
          <b>类别统计</b>
          {(preview.overview.classes ?? []).map((item: any) => (
            <span key={item.id}>
              {item.name}: {item.segments}
            </span>
          ))}
        </div>
        <div className="table-scroll">
          <table>
            <thead>
              <tr>
                {Object.keys(preview.head[0] ?? {}).map((key) => (
                  <th key={key}>{key}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {preview.head.map((row, index) => (
                <tr key={index}>
                  {Object.keys(preview.head[0] ?? {}).map((key) => (
                    <td key={key}>{row[key]}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <div className="table-scroll">
          <table>
            <thead>
              <tr>
                <th>通道</th>
                <th>角色</th>
                <th>单位</th>
                <th>均值</th>
                <th>标准差</th>
                <th>最小值</th>
                <th>最大值</th>
              </tr>
            </thead>
            <tbody>
              {preview.signal_stats.map((item) => (
                <tr key={item.channel}>
                  <td>{item.channel}</td>
                  <td>{item.role}</td>
                  <td>{item.unit || "—"}</td>
                  <td>{item.mean}</td>
                  <td>{item.std}</td>
                  <td>{item.min}</td>
                  <td>{item.max}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </>
      <div className="wizard-actions">
        {step === 3 ? (
          <mdui-button type="button" variant="outlined" onClick={onBack}>
            返回修改
          </mdui-button>
        ) : (
          <mdui-button type="button" variant="outlined" onClick={onAdvance}>
            打开完整确认
          </mdui-button>
        )}
        {step === 3 && (
          <mdui-button variant="filled" type="submit" disabled={submitting}>
            {createElement("mdui-icon-check", { slot: "icon" })}
            确认并登记
          </mdui-button>
        )}
      </div>
    </div>
  );
}
