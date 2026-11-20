import { createElement } from "react";
import type { ThemePreference } from "../appearance";

export function ThemeIcon({ theme }: { theme: ThemePreference }) {
  return createElement(
    theme === "dark"
      ? "mdui-icon-dark-mode"
      : theme === "light"
        ? "mdui-icon-light-mode"
        : "mdui-icon-brightness-auto",
  );
}
