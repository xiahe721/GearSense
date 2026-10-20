import { setColorScheme, setTheme } from "mdui";

export type ThemePreference = "light" | "dark" | "auto";

export const COLOR_PRESETS = [
  { id: "indigo", label: "靛蓝", hex: "#6750a4" },
  { id: "blue", label: "蓝色", hex: "#0061a4" },
  { id: "teal", label: "青绿色", hex: "#006a60" },
  { id: "rose", label: "玫红", hex: "#984061" },
  { id: "amber", label: "琥珀", hex: "#795900" },
] as const;

export type ColorPresetId = (typeof COLOR_PRESETS)[number]["id"];

const DEFAULT_COLOR: ColorPresetId = "indigo";
const DEFAULT_THEME: ThemePreference = "auto";
const COLOR_STORAGE_KEY = "gearsense_color";
const THEME_STORAGE_KEY = "gearsense_theme";

function colorPreset(id: string | null | undefined) {
  return (
    COLOR_PRESETS.find((preset) => preset.id === id) ??
    COLOR_PRESETS.find((preset) => preset.id === DEFAULT_COLOR)!
  );
}

export function readAppearance() {
  const storedTheme = localStorage.getItem(THEME_STORAGE_KEY);
  const theme: ThemePreference =
    storedTheme === "light" || storedTheme === "dark" || storedTheme === "auto"
      ? storedTheme
      : DEFAULT_THEME;
  const color = colorPreset(localStorage.getItem(COLOR_STORAGE_KEY));
  return { theme, colorId: color.id, colorHex: color.hex };
}

export function applyAppearance(
  theme: ThemePreference,
  colorId: ColorPresetId,
) {
  const color = colorPreset(colorId);
  setColorScheme(color.hex);
  setTheme(theme);
  localStorage.setItem(THEME_STORAGE_KEY, theme);
  localStorage.setItem(COLOR_STORAGE_KEY, color.id);
}

export function initializeAppearance() {
  const appearance = readAppearance();
  setColorScheme(appearance.colorHex);
  setTheme(appearance.theme);
}
