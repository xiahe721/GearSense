import type { Insight } from "../api/client";

export function InsightList({ issues }: { issues: Insight[] }) {
  if (!issues.length) {
    return <div className="insight-empty">未发现需要处理的问题。</div>;
  }
  return (
    <ul className="insight-list">
      {issues.map((issue, index) => (
        <li
          className={`insight-item ${issue.severity}`}
          key={`${issue.code}-${index}`}
        >
          <span className={`insight-badge ${issue.severity}`}>
            {issue.severity === "error"
              ? "错误"
              : issue.severity === "warning"
                ? "注意"
                : "提示"}
          </span>
          <div className="insight-copy">
            <span>{issue.message}</span>
            {issue.hint && <small>{issue.hint}</small>}
          </div>
        </li>
      ))}
    </ul>
  );
}
