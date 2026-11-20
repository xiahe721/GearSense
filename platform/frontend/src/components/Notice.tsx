import type { ReactNode } from "react";

export function Notice({
  children,
  tone = "info",
}: {
  children: ReactNode;
  tone?: "info" | "error" | "success";
}) {
  return (
    <mdui-card variant="filled" className={`notice ${tone}`}>
      {children}
    </mdui-card>
  );
}
