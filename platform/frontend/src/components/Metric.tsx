import { percent } from "../app/formatters";

export function Metric({ label, value }: { label: string; value: number }) {
  return (
    <div className="metric">
      <span>{label}</span>
      <strong>{percent(value)}</strong>
    </div>
  );
}
