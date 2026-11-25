function MultiValueFilter({
  label,
  options,
  values,
  onChange,
  showLabel = true,
}: {
  label: string;
  options: string[];
  values: string[];
  onChange: (values: string[]) => void;
  showLabel?: boolean;
}) {
  return (
    <details className="eda-multi-filter">
      <summary>
        {showLabel && <span>{label}</span>}
        <small>{values.length ? `已选 ${values.length}` : "全部"}</small>
      </summary>
      <div className="eda-multi-options" role="group" aria-label={label}>
        {options.length ? (
          options.map((value) => (
            <label key={value} title={value}>
              <input
                type="checkbox"
                checked={values.includes(value)}
                onChange={(event) =>
                  onChange(
                    event.target.checked
                      ? [...values, value]
                      : values.filter((item) => item !== value),
                  )
                }
              />
              <span>{value}</span>
            </label>
          ))
        ) : (
          <span className="muted">没有可筛选项</span>
        )}
        {values.length > 0 && (
          <button
            type="button"
            className="eda-filter-clear"
            onClick={() => onChange([])}
          >
            清除选择
          </button>
        )}
      </div>
    </details>
  );
}

export { MultiValueFilter };
