import { useEffect, useState } from "react";

export function ProgressDialog({
  open,
  title,
  detail,
  onCancel,
}: {
  open: boolean;
  title: string;
  detail: string;
  onCancel: () => void;
}) {
  const [seconds, setSeconds] = useState(0);
  useEffect(() => {
    if (!open) return;
    setSeconds(0);
    const timer = window.setInterval(
      () => setSeconds((value) => value + 1),
      1000,
    );
    return () => window.clearInterval(timer);
  }, [open, title]);
  return (
    <mdui-dialog
      open={open}
      headline={title}
      description={detail}
      close-on-esc={false}
      close-on-overlay-click={false}
      className="progress-dialog"
    >
      <div className="progress-body">
        <mdui-circular-progress />
        <span className="progress-elapsed" aria-live="polite">
          已等待 {seconds} 秒
        </span>
      </div>
      <div slot="action" className="progress-actions">
        <mdui-button variant="text" onClick={onCancel}>
          取消等待
        </mdui-button>
      </div>
    </mdui-dialog>
  );
}
