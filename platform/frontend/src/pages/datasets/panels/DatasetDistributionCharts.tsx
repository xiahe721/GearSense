import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Panel } from "../../../components/Panel";

type ClassDatum = {
  name: string;
  count: number;
  train: number;
  gap: number;
  test: number;
};

export function DatasetDistributionCharts({
  classChart,
  splitChart,
}: {
  classChart: ClassDatum[];
  splitChart: Array<{ name: string; count: number }>;
}) {
  return (
    <div className="grid eda-chart-grid">
      <Panel title="类别分布">
        <div
          className="eda-chart"
          style={{
            height: `${Math.min(440, Math.max(240, classChart.length * 32))}px`,
          }}
        >
          <ResponsiveContainer width="100%" height="100%">
            <BarChart
              data={classChart}
              layout="vertical"
              margin={{ top: 8, right: 16, left: 4, bottom: 8 }}
            >
              <CartesianGrid
                strokeDasharray="3 3"
                horizontal={false}
                stroke="rgb(var(--mdui-color-outline-variant))"
              />
              <XAxis
                type="number"
                allowDecimals={false}
                tick={{
                  fontSize: 11,
                  fill: "rgb(var(--mdui-color-on-surface-variant))",
                }}
              />
              <YAxis
                type="category"
                dataKey="name"
                width={124}
                tick={{
                  fontSize: 10,
                  fill: "rgb(var(--mdui-color-on-surface-variant))",
                }}
              />
              <Tooltip
                formatter={(value, name) => [
                  value,
                  name === "train" ? "训练" : name === "gap" ? "间隔" : "测试",
                ]}
              />
              <Legend
                formatter={(value) =>
                  value === "train" ? "训练" : value === "gap" ? "间隔" : "测试"
                }
              />
              <Bar
                dataKey="train"
                stackId="split"
                fill="rgb(var(--mdui-color-primary))"
              />
              <Bar
                dataKey="gap"
                stackId="split"
                fill="rgb(var(--mdui-color-tertiary))"
              />
              <Bar
                dataKey="test"
                stackId="split"
                fill="rgb(var(--mdui-color-secondary))"
                radius={[0, 4, 4, 0]}
              />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </Panel>
      <Panel title="切分分布">
        <div className="eda-chart">
          <ResponsiveContainer width="100%" height={240}>
            <BarChart
              data={splitChart}
              margin={{ top: 8, right: 8, left: -18, bottom: 8 }}
            >
              <CartesianGrid
                strokeDasharray="3 3"
                vertical={false}
                stroke="rgb(var(--mdui-color-outline-variant))"
              />
              <XAxis
                dataKey="name"
                tick={{
                  fontSize: 12,
                  fill: "rgb(var(--mdui-color-on-surface-variant))",
                }}
              />
              <YAxis
                allowDecimals={false}
                tick={{
                  fontSize: 11,
                  fill: "rgb(var(--mdui-color-on-surface-variant))",
                }}
              />
              <Tooltip formatter={(value) => [value, "片段"]} />
              <Bar
                dataKey="count"
                fill="rgb(var(--mdui-color-tertiary))"
                radius={[4, 4, 0, 0]}
              />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </Panel>
    </div>
  );
}
