function ConfusionMatrix({
  matrix,
  labels,
  identifiers,
}: {
  matrix: number[][];
  labels: string[];
  identifiers: string[];
}) {
  const dimension = Math.max(matrix.length, ...matrix.map((row) => row.length));
  const matrixLabels = Array.from(
    { length: dimension },
    (_, index) => labels[index] ?? `类别 ${index + 1}`,
  );
  return (
    <div
      className={`matrix ${matrix[0]?.length <= 4 ? "matrix-fit" : ""}`}
      style={{ ["--cols" as string]: matrix[0]?.length ?? 1 }}
      role="table"
      aria-label="混淆矩阵，行是真实类别，列是预测类别"
    >
      <div className="matrix-row matrix-header" role="row">
        <span className="matrix-cell label" role="columnheader">
          真实 / 预测
        </span>
        {matrix[0]?.map((_, index) => (
          <span
            className="matrix-cell axis"
            role="columnheader"
            title={
              identifiers[index]
                ? `${matrixLabels[index]} · ${identifiers[index]}`
                : matrixLabels[index]
            }
            key={index}
          >
            {matrixLabels[index]}
          </span>
        ))}
      </div>
      {matrix.map((row, i) => (
        <div className="matrix-row" role="row" key={i}>
          <span
            className="matrix-cell label"
            role="rowheader"
            title={
              identifiers[i]
                ? `${matrixLabels[i]} · ${identifiers[i]}`
                : matrixLabels[i]
            }
          >
            {matrixLabels[i]}
          </span>
          {row.map((value, j) => (
            <span
              className={`matrix-cell ${value ? "hot" : ""}`}
              role="cell"
              aria-label={`${matrixLabels[i]}，预测为 ${matrixLabels[j]}：${value}`}
              key={j}
            >
              {value}
            </span>
          ))}
        </div>
      ))}
    </div>
  );
}

export { ConfusionMatrix };
