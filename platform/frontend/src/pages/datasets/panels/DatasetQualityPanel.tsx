import type { DatasetInsights } from "../../../api/client";
import { qualityLabel } from "../../../app/formatters";
import { InsightList } from "../../../components/InsightList";
import { Panel } from "../../../components/Panel";

export function DatasetQualityPanel({
  insights,
  isLoading,
}: {
  insights: DatasetInsights | undefined;
  isLoading: boolean;
}) {
  return (
    <Panel
      title="数据检查"
      action={
        insights ? (
          <span
            className={`status ${insights.quality.status === "error" ? "failed" : insights.quality.status === "warning" ? "running" : "completed"}`}
          >
            {qualityLabel(insights.quality.status)}
          </span>
        ) : undefined
      }
    >
      {isLoading ? (
        <span className="muted">正在检查…</span>
      ) : insights ? (
        <InsightList issues={insights.quality.issues} />
      ) : (
        <span className="muted">检查暂不可用。</span>
      )}
    </Panel>
  );
}
