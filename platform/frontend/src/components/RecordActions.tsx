import { createElement, useState } from "react";
import { MoreVertical } from "lucide-react";

function RecordActions({
  name,
  deleteNotice,
  onRename,
  onDelete,
}: {
  name: string;
  deleteNotice: string;
  onRename: (name: string) => Promise<void>;
  onDelete: () => Promise<void>;
}) {
  const [mode, setMode] = useState<"rename" | "delete" | null>(null);
  const [value, setValue] = useState("");
  const [error, setError] = useState("");
  const [pending, setPending] = useState(false);
  const matchesName = mode === "delete" && value === name;
  const canRename =
    mode === "rename" && value.trim().length > 0 && value.trim() !== name;
  const confirmDisabled =
    pending || (mode === "delete" ? !matchesName : !canRename);

  function open(nextMode: "rename" | "delete") {
    setValue(nextMode === "rename" ? name : "");
    setError("");
    setMode(nextMode);
  }

  async function confirm() {
    if (
      pending ||
      (mode === "delete" && !matchesName) ||
      (mode === "rename" && !canRename)
    )
      return;
    setPending(true);
    setError("");
    try {
      if (mode === "rename") await onRename(value.trim());
      else await onDelete();
      setMode(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "操作失败");
    } finally {
      setPending(false);
    }
  }

  return (
    <div
      className="record-actions"
      onClick={(event) => event.stopPropagation()}
      onKeyDown={(event) => event.stopPropagation()}
    >
      <mdui-dropdown trigger="click" placement="bottom-end">
        <mdui-button
          slot="trigger"
          variant="text"
          className="record-more compact"
          title="更多操作"
          aria-label={`更多操作：${name}`}
        >
          <span slot="icon">
            {createElement(MoreVertical, { size: 19, "aria-hidden": true })}
          </span>
        </mdui-button>
        <mdui-menu>
          <mdui-menu-item onClick={() => open("rename")}>重命名</mdui-menu-item>
          <mdui-menu-item onClick={() => open("delete")}>删除</mdui-menu-item>
        </mdui-menu>
      </mdui-dropdown>
      <mdui-dialog
        open={mode !== null}
        headline={mode === "delete" ? `删除${name}` : `重命名${name}`}
        close-on-esc={false}
        close-on-overlay-click={false}
        className={
          mode === "delete"
            ? "record-dialog record-delete-dialog"
            : "record-dialog"
        }
      >
        <div className="record-dialog-content">
          {mode === "delete" ? (
            <>
              <div className="record-delete-alert" role="alert">
                <strong>此操作无法撤销。</strong>
                <span>{deleteNotice}</span>
              </div>
              <p>输入项目名称以确认删除：</p>
              <mdui-text-field
                label="项目名称"
                variant="outlined"
                value={value}
                onInput={(event) =>
                  setValue((event.target as HTMLInputElement).value)
                }
                autocomplete="off"
              />
            </>
          ) : (
            <mdui-text-field
              label="名称"
              variant="outlined"
              value={value}
              maxlength={255}
              onInput={(event) =>
                setValue((event.target as HTMLInputElement).value)
              }
              autocomplete="off"
            />
          )}
          {error && (
            <div className="record-dialog-error" role="alert">
              {error}
            </div>
          )}
        </div>
        <div slot="action" className="record-dialog-actions">
          <mdui-button
            variant="text"
            disabled={pending ? true : undefined}
            onClick={() => setMode(null)}
          >
            取消
          </mdui-button>
          <mdui-button
            variant="filled"
            className={
              mode === "delete"
                ? `record-delete-confirm ${confirmDisabled ? "confirm-disabled" : ""}`
                : ""
            }
            disabled={confirmDisabled ? true : undefined}
            onClick={confirm}
          >
            {pending ? "处理中…" : mode === "delete" ? "删除" : "保存"}
          </mdui-button>
        </div>
      </mdui-dialog>
    </div>
  );
}

export { RecordActions };
