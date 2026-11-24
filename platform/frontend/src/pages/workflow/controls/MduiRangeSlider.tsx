import { createElement, useEffect, useRef } from "react";

export function MduiRangeSlider({
  value,
  onChange,
  ...rest
}: {
  value: [number, number];
  onChange: (value: [number, number]) => void;
  [key: string]: any;
}) {
  const ref = useRef<any>(null);
  useEffect(() => {
    if (ref.current && ref.current.value !== value) ref.current.value = value;
  }, [value]);
  useEffect(() => {
    const element = ref.current;
    if (!element) return;
    const handler = () => {
      const next = Array.isArray(element.value) ? element.value : value;
      onChange([Number(next[0]), Number(next[1])]);
    };
    element.addEventListener("change", handler);
    return () => element.removeEventListener("change", handler);
  }, [onChange, value]);
  return createElement("mdui-range-slider", { ...rest, ref, value });
}
