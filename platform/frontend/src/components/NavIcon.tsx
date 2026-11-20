import { createElement } from "react";
import type { ReactNode } from "react";

export function NavIcon({ name }: { name: string }) {
  const icons: Record<string, ReactNode> = {
    dashboard: createElement("mdui-icon-dashboard", { slot: "icon" }),
    storage: createElement("mdui-icon-storage", { slot: "icon" }),
    auto_awesome: createElement("mdui-icon-auto-awesome", { slot: "icon" }),
    "monitor-heart": createElement("mdui-icon-monitor-heart", { slot: "icon" }),
    model_training: createElement("mdui-icon-model-training", { slot: "icon" }),
    play_arrow: createElement("mdui-icon-play-arrow", { slot: "icon" }),
    account_circle: createElement("mdui-icon-account-circle", { slot: "icon" }),
    admin_panel_settings: createElement("mdui-icon-admin-panel-settings", {
      slot: "icon",
    }),
    upload: createElement("mdui-icon-upload", { slot: "icon" }),
  };
  return icons[name] ?? null;
}
