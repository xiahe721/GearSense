import { createElement, useEffect, useRef } from "react";
import type { ReactNode } from "react";

export function MduiSegmented({
  value,
  onChange,
  children,
  ...rest
}: {
  value: string;
  onChange: (value: string) => void;
  children: ReactNode;
  [key: string]: any;
}) {
  const ref = useRef<any>(null);
  useEffect(() => {
    if (ref.current && ref.current.value !== value) ref.current.value = value;
  }, [value]);
  useEffect(() => {
    const element = ref.current;
    if (!element) return;
    const handler = () => onChange(String(element.value));
    element.addEventListener("change", handler);
    return () => element.removeEventListener("change", handler);
  }, [onChange]);
  return createElement(
    "mdui-segmented-button-group",
    { ...rest, ref, selects: "single", value },
    children,
  );
}
