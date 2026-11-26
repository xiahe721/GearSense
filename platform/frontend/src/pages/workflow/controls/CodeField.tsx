import { useState } from "react";

export function CodeField({
  value,
  onChange,
  placeholder,
}: {
  value: string;
  onChange: (value: string) => void;
  placeholder?: string;
}) {
  const [error, setError] = useState("");
  return (
    <div className="code-field">
      <mdui-text-field
        label="Python 代码"
        variant="outlined"
        rows={12}
        value={value}
        placeholder={placeholder}
        onInput={(event) => {
          setError("");
          onChange((event.target as HTMLInputElement).value);
        }}
      />
      <div className="code-field-actions">
        <small className="muted">可用名称：np、x、fs、meta；禁止 import / while / 双下划线属性。</small>
        {error && <span className="error">{error}</span>}
      </div>
    </div>
  );
}
