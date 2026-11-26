import { createElement, useEffect, useRef } from "react";
import type { ReactNode } from "react";

/**
 * React 18 does not forward custom-element events, so bridge `change` manually
 * and keep the reflected MDUI value in sync with the controlled prop.
 */
export function MduiSelect({
  value,
  onChange,
  children,
  ...rest
}: {
  value?: string | string[];
  onChange?: (event: any) => void;
  children: ReactNode;
  [key: string]: any;
}) {
  const ref = useRef<any>(null);
  useEffect(() => {
    const element = ref.current;
    if (element && value !== undefined && element.value !== value) {
      element.value = value;
    }
  }, [value]);
  useEffect(() => {
    const element = ref.current;
    if (!element) return;
    const handler = () =>
      onChange?.({ target: element, currentTarget: element });
    element.addEventListener("change", handler);
    return () => element.removeEventListener("change", handler);
  }, [onChange]);
  return createElement("mdui-select", { ...rest, ref, value }, children);
}
