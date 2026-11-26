import { percent } from "../app/formatters";

export function Metric({
  label,
  value,
  emptyLabel = "—",
}: {
  label: string;
  value: number | null | undefined;
  emptyLabel?: string;
}) {
  const text =
    typeof value === "number" && Number.isFinite(value)
      ? percent(value)
      : emptyLabel;
  return (
    <div className="metric">
      <span>{label}</span>
      <strong>{text}</strong>
    </div>
  );
}
