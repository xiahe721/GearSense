import { createElement } from "react";
import type { User } from "../api/client";
import { COLOR_PRESETS } from "../appearance";
import type { ColorPresetId, ThemePreference } from "../appearance";
import { ThemeIcon } from "../components/ThemeIcon";

//: Public documentation site. Opened in a new tab so the wizard state is kept.
export const DOCS_URL = "https://xiahe721.github.io/GearSenseDocs/";

export function DocsButton() {
  return (
    <mdui-button-icon
      aria-label="打开文档（新窗口）"
      title="文档"
      className="top-bar-icon"
      onClick={() =>
        window.open(DOCS_URL, "_blank", "noopener,noreferrer")
      }
    >
      {createElement("mdui-icon-menu-book--outlined")}
    </mdui-button-icon>
  );
}

export function ColorPresetMenu({
  colorId,
  onSelect,
}: {
  colorId: ColorPresetId;
  onSelect: (colorId: ColorPresetId) => void;
}) {
  return (
    <mdui-dropdown placement="bottom-end">
      <mdui-button-icon
        slot="trigger"
        aria-label="选择主题色"
        className="top-bar-icon"
      >
        {createElement("mdui-icon-palette")}
      </mdui-button-icon>
      <mdui-menu>
        <mdui-menu-item disabled>主题色</mdui-menu-item>
        {COLOR_PRESETS.map((preset) => (
          <mdui-menu-item key={preset.id} onClick={() => onSelect(preset.id)}>
            <span
              slot="icon"
              className="color-swatch"
              style={{ backgroundColor: preset.hex }}
            />
            {preset.label}
            {colorId === preset.id && (
              <span slot="end-icon">{createElement("mdui-icon-check")}</span>
            )}
          </mdui-menu-item>
        ))}
      </mdui-menu>
    </mdui-dropdown>
  );
}

export function ThemeModeMenu({
  theme,
  onSelect,
}: {
  theme: ThemePreference;
  onSelect: (theme: ThemePreference) => void;
}) {
  return (
    <mdui-dropdown placement="bottom-end">
      <mdui-button-icon
        slot="trigger"
        aria-label="切换主题模式"
        className="top-bar-icon"
      >
        <ThemeIcon theme={theme} />
      </mdui-button-icon>
      <mdui-menu>
        {(["light", "dark", "auto"] as const).map((value) => (
          <mdui-menu-item key={value} onClick={() => onSelect(value)}>
            {value === "light"
              ? createElement("mdui-icon-light-mode", { slot: "icon" })
              : value === "dark"
                ? createElement("mdui-icon-dark-mode", { slot: "icon" })
                : createElement("mdui-icon-brightness-auto", { slot: "icon" })}
            {value === "light"
              ? "浅色模式"
              : value === "dark"
                ? "深色模式"
                : "跟随系统"}
            {theme === value && (
              <span slot="end-icon">{createElement("mdui-icon-check")}</span>
            )}
          </mdui-menu-item>
        ))}
      </mdui-menu>
    </mdui-dropdown>
  );
}

export function AccountMenu({
  user,
  onProfile,
  onLogout,
}: {
  user: User;
  onProfile: () => void;
  onLogout: () => void;
}) {
  return (
    <mdui-dropdown placement="bottom-end">
      <mdui-button-icon
        slot="trigger"
        aria-label="打开账户菜单"
        className="account-trigger"
      >
        <mdui-avatar label={user.username}>
          {createElement("mdui-icon-person")}
        </mdui-avatar>
      </mdui-button-icon>
      <mdui-menu>
        <mdui-menu-item onClick={onProfile}>
          {createElement("mdui-icon-account-circle", { slot: "icon" })}
          账户详情
        </mdui-menu-item>
        <mdui-divider />
        <mdui-menu-item onClick={onLogout}>
          {createElement("mdui-icon-logout", { slot: "icon" })}
          退出登录
        </mdui-menu-item>
      </mdui-menu>
    </mdui-dropdown>
  );
}
