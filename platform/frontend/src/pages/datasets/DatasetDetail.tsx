import { useEffect, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { datasetInsights, request } from "../../api/client";
import type {
  Dataset,
  DatasetSegment,
  DatasetSegments,
  SignalPreview,
} from "../../api/client";
import { ChannelDefinitionPanel } from "./panels/ChannelDefinitionPanel";
import { DatasetDistributionCharts } from "./panels/DatasetDistributionCharts";
import { DatasetOverviewPanel } from "./panels/DatasetOverviewPanel";
import { DatasetQualityPanel } from "./panels/DatasetQualityPanel";
import { DatasetRecordsPanel } from "./panels/DatasetRecordsPanel";
import { SignalAnalysisPanel } from "./panels/SignalAnalysisPanel";

function DatasetDetail({
  dataset,
  canTrain,
  onTrain,
}: {
  dataset: Dataset;
  canTrain: boolean;
  onTrain: (selection: {
    classes: string[];
    groups: string[];
    metadata: Record<string, string>;
  }) => void;
}) {
  const overview = dataset.manifest.overview ?? dataset.manifest;
  const [classFilters, setClassFilters] = useState<string[]>([]);
  const [groupFilters, setGroupFilters] = useState<string[]>([]);
  const [splitFilter, setSplitFilter] = useState("all");
  const [metadataFilters, setMetadataFilters] = useState<
    Record<string, string>
  >({});
  const [search, setSearch] = useState("");
  const [offset, setOffset] = useState(0);
  const [view, setView] = useState<"segments" | "files">("segments");
  const [selectedRow, setSelectedRow] = useState<DatasetSegment | null>(null);
  const [selectedChannel, setSelectedChannel] = useState(0);
  const [signalMode, setSignalMode] = useState<"waveform" | "spectrum">(
    "waveform",
  );
  const classes = (overview.classes ?? []).map((item: any) =>
    typeof item === "string" ? { id: item, name: item, segments: 0 } : item,
  );
  const channels = (overview.channels ?? []).map((item: any, index: number) =>
    typeof item === "string"
      ? {
          id: `ch_${index}`,
          name: item,
          source_column: item,
          role: "signal",
          unit: "",
        }
      : item,
  );
  const segmentParams = new URLSearchParams({
    limit: "100",
    offset: String(offset),
  });
  classFilters.forEach((value) => segmentParams.append("class", value));
  groupFilters.forEach((value) => segmentParams.append("group", value));
  if (splitFilter !== "all") segmentParams.set("split", splitFilter);
  if (search.trim()) segmentParams.set("search", search.trim());
  const activeMetadataFilters = Object.fromEntries(
    Object.entries(metadataFilters).filter(([, value]) => value),
  );
  const activeMetadataFilterKey = JSON.stringify(activeMetadataFilters);
  if (Object.keys(activeMetadataFilters).length)
    segmentParams.set("meta", activeMetadataFilterKey);
  const insights = useQuery({
    queryKey: ["dataset-insights", dataset.id],
    queryFn: () => datasetInsights(dataset.id),
    enabled: Boolean(dataset.id),
  });
  const segments = useQuery({
    queryKey: [
      "dataset-segments",
      dataset.id,
      classFilters,
      groupFilters,
      splitFilter,
      search,
      activeMetadataFilterKey,
      offset,
    ],
    queryFn: () =>
      request<DatasetSegments>(
        `/api/v1/datasets/${dataset.id}/segments?${segmentParams.toString()}`,
      ),
    enabled: Boolean(dataset.id),
  });
  useEffect(() => {
    setSelectedRow(null);
  }, [
    dataset.id,
    classFilters,
    groupFilters,
    splitFilter,
    activeMetadataFilterKey,
    search,
    offset,
  ]);
  const activeRow = selectedRow ?? segments.data?.rows[0] ?? null;
  const signal = useQuery({
    queryKey: ["signal", dataset.id, activeRow?.id, selectedChannel],
    queryFn: () => {
      const params = new URLSearchParams({ channel: String(selectedChannel) });
      if (activeRow) {
        params.set("file", activeRow.file);
        params.set("start", String(activeRow.start));
        params.set("length", String(activeRow.length));
      }
      return request<SignalPreview>(
        `/api/v1/datasets/${dataset.id}/signal?${params.toString()}`,
      );
    },
    enabled: Boolean(activeRow) && channels.length > 0,
  });
  const classChart = (
    segments.data?.summary.classes ??
    classes.map((item: any) => ({
      name: String(item.id ?? item.name),
      count: Number(item.segments ?? item.count ?? 0),
      train: Number(item.train ?? 0),
      gap: Number(item.gap ?? 0),
      test: Number(item.test ?? 0),
    }))
  ).map((item: any) => ({
    name: String(
      classes.find((entry: any) => String(entry.id) === String(item.name))
        ?.name ?? item.name,
    ),
    count: Number(item.count),
    train: Number(item.train ?? 0),
    gap: Number(item.gap ?? 0),
    test: Number(item.test ?? 0),
  }));
  const splitTotals =
    segments.data?.summary.splits ??
    (overview.split
      ? ["train", "gap", "validation", "test"].map((key) => ({
          name: key,
          count: Number(overview.split?.[key] ?? 0),
        }))
      : null);
  const splitText = splitTotals
    ? `训练 ${Number(splitTotals.find((item: any) => item.name === "train")?.count ?? 0)} / 间隔 ${Number(splitTotals.find((item: any) => item.name === "gap")?.count ?? 0)} / 验证 ${Number(splitTotals.find((item: any) => item.name === "validation")?.count ?? 0)} / 测试 ${Number(splitTotals.find((item: any) => item.name === "test")?.count ?? 0)}`
    : "未提供";
  const splitChart = (splitTotals ?? []).map((item: any) => ({
    name:
      item.name === "train" ? "训练" : item.name === "gap" ? "间隔" : item.name === "validation" ? "验证" : "测试",
    count: Number(item.count),
  }));
  const classFacetOptions: string[] =
    segments.data?.facets.classes ??
    classes.map((item: any) => String(item.id));
  function resetFilters() {
    setClassFilters([]);
    setGroupFilters([]);
    setSplitFilter("all");
    setMetadataFilters({});
    setSearch("");
    setOffset(0);
  }
  function chooseRow(row: DatasetSegment) {
    setSelectedRow(row);
    setView("segments");
  }
  return (
    <div className="detail-stack">
      <DatasetOverviewPanel
        dataset={dataset}
        overview={overview}
        classCount={classes.length}
        channelCount={channels.length}
        splitText={splitText}
        groupCount={segments.data?.facets?.groups?.length ?? overview.groups?.length ?? overview.group_count}
        canTrain={canTrain}
        onTrain={() =>
          onTrain({
            classes: classFilters,
            groups: groupFilters,
            metadata: activeMetadataFilters,
          })
        }
      />
      <DatasetQualityPanel
        insights={insights.data}
        isLoading={insights.isLoading}
      />
      <DatasetDistributionCharts
        classChart={classChart}
        splitChart={splitChart}
      />
      <SignalAnalysisPanel
        signal={signal.data}
        activeRow={activeRow}
        channels={channels}
        selectedChannel={selectedChannel}
        onChannelChange={setSelectedChannel}
        signalMode={signalMode}
        onSignalModeChange={setSignalMode}
      />
      <DatasetRecordsPanel
        segments={segments.data}
        isLoading={segments.isLoading}
        errorMessage={
          segments.isError
            ? segments.error instanceof Error
              ? segments.error.message
              : "数据表读取失败"
            : null
        }
        view={view}
        onViewChange={setView}
        classFacetOptions={classFacetOptions}
        classFilters={classFilters}
        onClassFiltersChange={(values) => {
          setClassFilters(values);
          setOffset(0);
        }}
        groupFilters={groupFilters}
        onGroupFiltersChange={(values) => {
          setGroupFilters(values);
          setOffset(0);
        }}
        splitFilter={splitFilter}
        onSplitFilterChange={(value) => {
          setSplitFilter(value);
          setOffset(0);
        }}
        metadataFilters={metadataFilters}
        onMetadataFilterChange={(key, value) => {
          setMetadataFilters((current) => ({ ...current, [key]: value }));
          setOffset(0);
        }}
        search={search}
        onSearchChange={(value) => {
          setSearch(value);
          setOffset(0);
        }}
        offset={offset}
        onOffsetChange={setOffset}
        selectedRow={selectedRow}
        onChooseRow={chooseRow}
        onResetFilters={resetFilters}
      />
      <ChannelDefinitionPanel channels={channels} />
    </div>
  );
}

export { DatasetDetail };
