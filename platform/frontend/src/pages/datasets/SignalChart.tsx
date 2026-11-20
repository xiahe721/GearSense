import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

function SignalChart({
  points,
  xLabel,
}: {
  points: Array<{ x: number; y: number | null }>;
  xLabel: string;
}) {
  const data = points;
  return (
    <ResponsiveContainer width="100%" height="100%">
      <LineChart data={data} margin={{ top: 8, right: 12, left: 0, bottom: 4 }}>
        <CartesianGrid
          strokeDasharray="3 3"
          vertical={false}
          stroke="rgb(var(--mdui-color-outline-variant))"
        />
        <XAxis
          dataKey="x"
          type="number"
          domain={["dataMin", "dataMax"]}
          tick={{
            fontSize: 10,
            fill: "rgb(var(--mdui-color-on-surface-variant))",
          }}
          label={{
            value: xLabel,
            position: "insideBottom",
            offset: -2,
            fontSize: 10,
          }}
        />
        <YAxis
          width={64}
          tick={{
            fontSize: 10,
            fill: "rgb(var(--mdui-color-on-surface-variant))",
          }}
        />
        <Tooltip
          labelFormatter={(value) =>
            `${xLabel.split(" (")[0]} ${Number(value).toPrecision(5)}`
          }
          formatter={(value) => [Number(value).toPrecision(5), "幅值"]}
        />
        <Line
          dataKey="y"
          type="linear"
          dot={false}
          connectNulls={false}
          stroke="rgb(var(--mdui-color-primary))"
          strokeWidth={1.5}
          isAnimationActive={false}
        />
      </LineChart>
    </ResponsiveContainer>
  );
}

export { SignalChart };
