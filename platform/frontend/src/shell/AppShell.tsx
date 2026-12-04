import { createElement } from "react";
import type { MutableRefObject, ReactNode } from "react";
import { ChevronLeft, ChevronRight, X } from "lucide-react";
import { nav } from "../app/navigation";
import type { Page } from "../app/navigation";
import type { User } from "../api/client";
import type { ColorPresetId, ThemePreference } from "../appearance";
import { NavIcon } from "../components/NavIcon";
import {
  AccountMenu,
  ColorPresetMenu,
  DocsButton,
  ThemeModeMenu,
} from "./AppMenus";

export type AppearanceState = {
  theme: ThemePreference;
  colorId: ColorPresetId;
};

type TopBarActionsProps = {
  user: User;
  appearance: AppearanceState;
  onColorChange: (colorId: ColorPresetId) => void;
  onThemeChange: (theme: ThemePreference) => void;
  onProfile: () => void;
  onLogout: () => void;
};

function TopBarActions({
  user,
  appearance,
  onColorChange,
  onThemeChange,
  onProfile,
  onLogout,
}: TopBarActionsProps) {
  return (
    <div className="top-bar-actions">
      <DocsButton />
      <ColorPresetMenu colorId={appearance.colorId} onSelect={onColorChange} />
      <ThemeModeMenu theme={appearance.theme} onSelect={onThemeChange} />
      <AccountMenu user={user} onProfile={onProfile} onLogout={onLogout} />
    </div>
  );
}

export function AppShell({
  user,
  page,
  pageTitle,
  appearance,
  isScrolled,
  drawerOpen,
  drawerCollapsed,
  scrollRef,
  appBarRef,
  mobileAppBarRef,
  assistant,
  children,
  onNavigate,
  onLogout,
  onColorChange,
  onThemeChange,
  onOpenDrawer,
  onCloseDrawer,
  onToggleCollapse,
}: {
  user: User;
  page: Page;
  pageTitle: string;
  appearance: AppearanceState;
  isScrolled: boolean;
  drawerOpen: boolean;
  drawerCollapsed: boolean;
  scrollRef: MutableRefObject<HTMLElement | null>;
  appBarRef: MutableRefObject<HTMLElement | null>;
  mobileAppBarRef: MutableRefObject<HTMLElement | null>;
  assistant?: ReactNode;
  children: ReactNode;
  onNavigate: (page: Page) => void;
  onLogout: () => void;
  onColorChange: (colorId: ColorPresetId) => void;
  onThemeChange: (theme: ThemePreference) => void;
  onOpenDrawer: () => void;
  onCloseDrawer: () => void;
  onToggleCollapse: () => void;
}) {
  const visibleNav = nav.filter(
    ([id]) =>
      (id !== "admin" || user.role === "admin") &&
      (id !== "workflow" || user.role !== "viewer") &&
      (id !== "dataset-import" || user.role !== "viewer"),
  );
  const navigationItems = visibleNav.map(([id, label, icon]) => (
    <mdui-list-item
      active={page === id}
      onClick={() => onNavigate(id)}
      key={id}
      title={label}
    >
      <NavIcon name={icon} />
      <span className="nav-label">{label}</span>
    </mdui-list-item>
  ));
  const topBarActions = (
    <TopBarActions
      user={user}
      appearance={appearance}
      onColorChange={onColorChange}
      onThemeChange={onThemeChange}
      onProfile={() => onNavigate("profile")}
      onLogout={onLogout}
    />
  );

  return (
    <div className={`app-shell${drawerCollapsed ? " drawer-collapsed" : ""}`}>
      <aside className="desktop-drawer" aria-label="主导航">
        <div className="drawer-brand">
          <mdui-avatar label="GearSense">
            {createElement("mdui-icon-analytics")}
          </mdui-avatar>
          <div className="brand-copy">
            <b>GearSense</b>
            <span>旋转机械诊断</span>
          </div>
        </div>
        <mdui-divider />
        <mdui-list>{navigationItems}</mdui-list>
        <div className="drawer-footer">
          <mdui-button-icon
            aria-label={drawerCollapsed ? "展开导航栏" : "收起导航栏"}
            title={drawerCollapsed ? "展开导航栏" : "收起导航栏"}
            onClick={onToggleCollapse}
          >
            {createElement(drawerCollapsed ? ChevronRight : ChevronLeft, {
              size: 20,
            })}
          </mdui-button-icon>
        </div>
      </aside>
      <div className="app-content-region">
        <mdui-top-app-bar
          ref={appBarRef}
          className={`desktop-app-bar${isScrolled ? " is-scrolled" : ""}`}
          variant="small"
        >
          {isScrolled && (
            <mdui-top-app-bar-title>{pageTitle}</mdui-top-app-bar-title>
          )}
          <div className="app-bar-spacer" />
          {topBarActions}
        </mdui-top-app-bar>
        <mdui-layout className="app-layout">
          <mdui-top-app-bar
            ref={mobileAppBarRef}
            className={`mobile-app-bar${isScrolled ? " is-scrolled" : ""}`}
            variant="small"
            scroll-behavior="elevate"
          >
            <mdui-button-icon aria-label="打开导航菜单" onClick={onOpenDrawer}>
              {createElement("mdui-icon-menu")}
            </mdui-button-icon>
            {isScrolled && (
              <mdui-top-app-bar-title>{pageTitle}</mdui-top-app-bar-title>
            )}
            <div className="app-bar-spacer" />
            {topBarActions}
          </mdui-top-app-bar>
          <button
            type="button"
            className={`mobile-drawer-backdrop${drawerOpen ? " is-open" : ""}`}
            aria-label="关闭导航菜单"
            aria-hidden={!drawerOpen}
            tabIndex={drawerOpen ? 0 : -1}
            onClick={onCloseDrawer}
          />
          <aside
            className={`mobile-navigation-drawer${drawerOpen ? " is-open" : ""}`}
            aria-label="主导航"
            aria-hidden={!drawerOpen}
          >
            <div className="drawer-brand">
              <mdui-avatar label="GearSense">
                {createElement("mdui-icon-analytics")}
              </mdui-avatar>
              <div>
                <b>GearSense</b>
                <span>旋转机械诊断</span>
              </div>
              <mdui-button-icon
                className="mobile-drawer-close"
                aria-label="关闭导航菜单"
                title="关闭导航菜单"
                onClick={onCloseDrawer}
              >
                {createElement(X, { size: 20 })}
              </mdui-button-icon>
            </div>
            <mdui-divider />
            <mdui-list>{navigationItems}</mdui-list>
            <div className="drawer-footer">
              <mdui-button variant="text" onClick={onLogout}>
                {createElement("mdui-icon-logout", { slot: "icon" })}
                退出登录
              </mdui-button>
            </div>
          </aside>
          <mdui-layout-main
            id="app-scroll"
            className="app-main app-scroll"
            ref={scrollRef}
          >
            {page === "dashboard" && (
              <div className="desktop-page-title">{pageTitle}</div>
            )}
            {children}
          </mdui-layout-main>
        </mdui-layout>
        {assistant}
      </div>
    </div>
  );
}
