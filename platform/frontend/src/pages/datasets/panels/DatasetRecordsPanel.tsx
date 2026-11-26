import { createElement } from "react";
import type { DatasetSegment, DatasetSegments } from "../../../api/client";
import { metadataLabel, splitLabel } from "../../../app/formatters";
import { Notice } from "../../../components/Notice";
import { Panel } from "../../../components/Panel";
import { MultiValueFilter } from "../MultiValueFilter";

export function DatasetRecordsPanel({
  segments,
  isLoading,
  errorMessage,
  view,
  onViewChange,
  classFacetOptions,
  classFilters,
  onClassFiltersChange,
  groupFilters,
  onGroupFiltersChange,
  splitFilter,
  onSplitFilterChange,
  metadataFilters,
  onMetadataFilterChange,
  search,
  onSearchChange,
  offset,
  onOffsetChange,
  selectedRow,
  onChooseRow,
  onResetFilters,
}: {
  segments: DatasetSegments | undefined;
  isLoading: boolean;
  errorMessage: string | null;
  view: "segments" | "files";
  onViewChange: (view: "segments" | "files") => void;
  classFacetOptions: string[];
  classFilters: string[];
  onClassFiltersChange: (values: string[]) => void;
  groupFilters: string[];
  onGroupFiltersChange: (values: string[]) => void;
  splitFilter: string;
  onSplitFilterChange: (value: string) => void;
  metadataFilters: Record<string, string>;
  onMetadataFilterChange: (key: string, value: string) => void;
  search: string;
  onSearchChange: (value: string) => void;
  offset: number;
  onOffsetChange: (offset: number) => void;
  selectedRow: DatasetSegment | null;
  onChooseRow: (row: DatasetSegment) => void;
  onResetFilters: () => void;
}) {
  return (
    <Panel
      title="数据表"
      action={
        <div className="segmented compact-segmented">
          <mdui-button
            variant={view === "segments" ? "filled" : "text"}
            className="compact"
            onClick={() => onViewChange("segments")}
          >
            分段记录
          </mdui-button>
          <mdui-button
            variant={view === "files" ? "filled" : "text"}
            className="compact"
            onClick={() => onViewChange("files")}
          >
            源文件
          </mdui-button>
        </div>
      }
    >
      {view === "segments" ? (
        <>
          <div className="eda-filters">
            <MultiValueFilter
              label="类别"
              options={classFacetOptions}
              values={classFilters}
              onChange={onClassFiltersChange}
            />
            <MultiValueFilter
              label="工作条件 / 分组"
              options={segments?.facets.groups ?? []}
              values={groupFilters}
              onChange={onGroupFiltersChange}
            />
            <label>
              切分
              <select
                value={splitFilter}
                onChange={(event) => onSplitFilterChange(event.target.value)}
              >
                <option value="all">全部切分</option>
                {(segments?.facets.splits ?? ["train", "gap", "validation", "test"]).map(
                  (value) => (
                    <option key={value} value={value}>
                      {splitLabel(value)}
                    </option>
                  ),
                )}
              </select>
            </label>
            {Object.entries(segments?.metadata_facets ?? {}).map(
              ([key, values]) => (
                <label key={key}>
                  {metadataLabel(key)}
                  <select
                    value={metadataFilters[key] ?? ""}
                    onChange={(event) =>
                      onMetadataFilterChange(key, event.target.value)
                    }
                  >
                    <option value="">全部</option>
                    {values.map((value) => (
                      <option key={value} value={value}>
                        {value}
                      </option>
                    ))}
                  </select>
                </label>
              ),
            )}
            <label className="search-field">
              搜索
              <input
                value={search}
                placeholder="文件、类别或分组"
                onChange={(event) => onSearchChange(event.target.value)}
              />
            </label>
            <mdui-button
              variant="text"
              className="compact"
              onClick={onResetFilters}
            >
              {createElement("mdui-icon-refresh", { slot: "icon" })}重置
            </mdui-button>
          </div>
          {errorMessage && <Notice tone="error">{errorMessage}</Notice>}
          {isLoading ? (
            <div className="eda-table-state">正在读取数据表…</div>
          ) : !segments?.rows.length ? (
            <div className="eda-table-state">没有符合条件的记录。</div>
          ) : (
            <div className="table-scroll eda-table-scroll">
              <table>
                <thead>
                  <tr>
                    <th>文件</th>
                    <th>类别</th>
                    <th>分组</th>
                    <th>切分</th>
                    <th>起点</th>
                    <th>长度</th>
                    <th>采样率</th>
                    {Object.keys(segments.metadata_facets ?? {}).map((key) => (
                      <th key={key}>{metadataLabel(key)}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {(segments?.rows ?? []).map((row) => {
                    const rowKey = row.id || `${row.file}:${row.start}`;
                    const selectedKey = selectedRow
                      ? selectedRow.id || `${selectedRow.file}:${selectedRow.start}`
                      : "";
                    return (
                    <tr
                      key={rowKey}
                      tabIndex={0}
                      aria-selected={selectedKey === rowKey}
                      className={selectedKey === rowKey ? "selected-row" : ""}
                      onClick={() => onChooseRow(row)}
                      onKeyDown={(event) => {
                        if (event.key === "Enter" || event.key === " ") {
                          event.preventDefault();
                          onChooseRow(row);
                        }
                      }}
                    >
                      <td title={row.file}>{row.file}</td>
                      <td>{row.label}</td>
                      <td>{row.group || "—"}</td>
                      <td>{splitLabel(row.split)}</td>
                      <td>{row.start.toLocaleString()}</td>
                      <td>{row.length.toLocaleString()}</td>
                      <td>
                        {row.sample_rate_hz ? `${row.sample_rate_hz} Hz` : "—"}
                      </td>
                      {Object.keys(segments?.metadata_facets ?? {}).map(
                        (key) => (
                          <td key={key}>{row.metadata[key] ?? "—"}</td>
                        ),
                      )}
                    </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
          <div className="table-footer">
            <span>
              显示 {segments?.rows.length ?? 0} / {segments?.total ?? 0} 条记录
            </span>
            <div className="row-actions">
              <mdui-button
                variant="text"
                className="compact"
                disabled={offset === 0 ? true : undefined}
                onClick={() => onOffsetChange(Math.max(0, offset - 100))}
              >
                上一页
              </mdui-button>
              <mdui-button
                variant="text"
                className="compact"
                disabled={
                  offset + 100 >= (segments?.total ?? 0) ? true : undefined
                }
                onClick={() => onOffsetChange(offset + 100)}
              >
                下一页
              </mdui-button>
            </div>
          </div>
        </>
      ) : (
        <div className="table-scroll eda-table-scroll">
          <table>
            <thead>
              <tr>
                <th>源文件</th>
                <th>片段</th>
                <th>类别</th>
                <th>分组</th>
              </tr>
            </thead>
            <tbody>
              {(segments?.files ?? []).map((file) => (
                <tr key={file.file}>
                  <td>{file.file}</td>
                  <td>{file.segments.toLocaleString()}</td>
                  <td>{file.classes.join("、")}</td>
                  <td>{file.groups.join("、") || "—"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </Panel>
  );
}
