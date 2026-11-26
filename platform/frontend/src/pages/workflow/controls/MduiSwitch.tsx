import { createElement, useEffect, useRef } from "react";
import type { ReactNode } from "react";

/** React 18 does not forward custom-element events; bridge checked/change. */
export function MduiSwitch({
  checked,
  onCheckedChange,
  children,
  ...rest
}: {
  checked: boolean;
  onCheckedChange: (checked: boolean) => void;
  children?: ReactNode;
  [key: string]: any;
}) {
  const ref = useRef<any>(null);
  useEffect(() => {
    if (ref.current && ref.current.checked !== checked) ref.current.checked = checked;
  }, [checked]);
  useEffect(() => {
    const element = ref.current;
    if (!element) return;
    const handler = () => onCheckedChange(Boolean(element.checked));
    element.addEventListener("change", handler);
    return () => element.removeEventListener("change", handler);
  }, [onCheckedChange]);
  return createElement("mdui-switch", { ...rest, ref, checked }, children);
}
