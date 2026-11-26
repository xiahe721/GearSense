"""Ordered preprocessing chain for v2 plans.

File-level trim is handled by the loader (it changes which raw rows are
eligible).  Everything else here works on one window and returns a new array;
the effective sample rate is returned separately because ``resample`` changes
the frequency geometry.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from app.custom_code.sandbox import run_transform


class PreprocessError(ValueError):
    pass


@dataclass(frozen=True)
class ChainResult:
    values: np.ndarray
    sample_rate_hz: float
    steps: tuple[str, ...]


def _channels(segment: np.ndarray, op: Mapping[str, Any]) -> list[int]:
    scope = str(op.get("channels") or "all")
    selected = [int(value) for value in op.get("selected_channels") or []]
    count = segment.shape[1] if segment.ndim == 2 else 1
    if scope == "selected":
        return [value for value in selected if 0 <= value < count]
    return list(range(count))


def _detrend(values: np.ndarray, fs: float, params: Mapping[str, Any]) -> np.ndarray:
    method = str(params.get("method") or "linear")
    if method == "constant":
        return values - values.mean(axis=0, keepdims=True)
    if method == "linear":
        t = np.linspace(-1.0, 1.0, values.shape[0], dtype=np.float64)[:, None]
        centered_t = t - t.mean(axis=0)
        centered_x = values - values.mean(axis=0, keepdims=True)
        slope = (centered_t * centered_x).sum(axis=0, keepdims=True) / max(
            (centered_t * centered_t).sum(), 1e-8
        )
        return centered_x - centered_t * slope
    if method == "poly":
        order = int(params.get("order") or 1)
        t = np.linspace(-1.0, 1.0, values.shape[0], dtype=np.float64)
        out = values.astype(np.float64).copy()
        for channel in range(values.shape[1]):
            coefficients = np.polyfit(t, out[:, channel], min(order, max(len(t) - 1, 1)))
            out[:, channel] -= np.polyval(coefficients, t)
        return out
    if method == "rolling_mean":
        seconds = float(params.get("window_seconds") or 0.5)
        size = max(3, int(round(seconds * fs)))
        size = min(size, values.shape[0] // 2 + 1)
        kernel = np.ones(size) / size
        return values - np.apply_along_axis(lambda column: np.convolve(column, kernel, mode="same"), 0, values)
    raise PreprocessError(f"未知的去趋势方式: {method}")


def _bandpass(values: np.ndarray, fs: float, params: Mapping[str, Any]) -> np.ndarray:
    from scipy.signal import butter, sosfiltfilt

    low = float(params.get("low_hz") or 0)
    high = float(params.get("high_hz") or fs / 2.0)
    high = min(high, fs / 2.0 * 0.99)
    if low <= 0 or high <= low or values.shape[0] < 16:
        return values
    order = max(1, min(int(params.get("order") or 4), 8))
    sos = butter(order, [low, high], btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, values, axis=0)


def _notch(values: np.ndarray, fs: float, params: Mapping[str, Any], meta: Mapping[str, Any]) -> np.ndarray:
    from scipy.signal import iirnotch, filtfilt

    base = params.get("base_hz")
    if base in (None, "auto"):
        rpm = meta.get("speed_rpm") or meta.get("rpm")
        base = float(rpm) / 60.0 if rpm else 0
    if not base or values.shape[0] < 16:
        return values
    quality = max(5.0, min(float(params.get("quality") or 30), 100.0))
    harmonics = max(1, min(int(params.get("harmonics") or 3), 10))
    out = values
    for harmonic in range(1, harmonics + 1):
        frequency = float(base) * harmonic
        if frequency <= 0 or frequency >= fs / 2.0:
            continue
        b, a = iirnotch(frequency, quality, fs=fs)
        out = filtfilt(b, a, out, axis=0)
    return out


def _resample(values: np.ndarray, fs: float, params: Mapping[str, Any]) -> tuple[np.ndarray, float]:
    from scipy.signal import resample

    target = float(params.get("target_hz") or fs)
    if target <= 0 or abs(target - fs) < 1e-9 or values.shape[0] < 2:
        return values, fs
    count = max(2, int(round(values.shape[0] * target / fs)))
    return resample(values, count, axis=0), target


def _clip(values: np.ndarray, params: Mapping[str, Any]) -> np.ndarray:
    mode = str(params.get("mode") or "sigma")
    value = float(params.get("value") or 5)
    if mode == "absolute":
        limit = abs(value)
        return np.clip(values, -limit, limit)
    if mode == "percentile":
        limit = float(np.percentile(np.abs(values), max(0, min(value, 100))))
        return np.clip(values, -limit, limit)
    mean = values.mean(axis=0, keepdims=True)
    std = values.std(axis=0, keepdims=True)
    return np.clip(values, mean - value * std, mean + value * std)


def _normalize(values: np.ndarray, params: Mapping[str, Any]) -> np.ndarray:
    method = str(params.get("method") or "zscore")
    if method == "none":
        return values
    if method == "zscore":
        mean = values.mean(axis=0, keepdims=True)
        std = values.std(axis=0, keepdims=True)
    elif method == "robust":
        mean = np.median(values, axis=0, keepdims=True)
        q1, q3 = np.percentile(values, [25, 75], axis=0)
        std = (q3 - q1).reshape(1, -1)
    elif method == "minmax":
        low = values.min(axis=0, keepdims=True)
        high = values.max(axis=0, keepdims=True)
        return (values - low) / np.where(high - low > 1e-12, high - low, 1.0)
    else:
        raise PreprocessError(f"未知的归一化方式: {method}")
    return (values - mean) / np.where(std > 1e-12, std, 1.0)


def apply_window(
    segment: np.ndarray,
    sample_rate_hz: float,
    chain: list[Mapping[str, Any]] | None,
    *,
    meta: Mapping[str, Any] | None = None,
) -> ChainResult:
    values = np.asarray(segment, dtype=np.float64).copy()
    fs = float(sample_rate_hz)
    steps: list[str] = []
    for op in chain or []:
        if not op.get("enabled", True):
            continue
        name = str(op.get("op") or "")
        params = dict(op.get("params") or {})
        channels = _channels(values, op)
        if not channels:
            continue
        if name == "trim":
            # Trim is file-level and handled before windows; ignore here.
            continue
        if name == "detrend":
            values[:, channels] = _detrend(values[:, channels], fs, params)
        elif name == "bandpass":
            values[:, channels] = _bandpass(values[:, channels], fs, params)
        elif name == "notch":
            values[:, channels] = _notch(values[:, channels], fs, params, meta or {})
        elif name == "resample":
            values, fs = _resample(values, fs, params)
            if values.shape[1] != len(channels):
                pass
        elif name == "clip":
            values[:, channels] = _clip(values[:, channels], params)
        elif name == "normalize":
            values[:, channels] = _normalize(values[:, channels], params)
        elif name == "custom":
            source = op.get("custom") or {}
            text = source.get("source") if isinstance(source, Mapping) else None
            if text:
                values = run_transform(text, values.astype(np.float32), {**(meta or {}), "sample_rate_hz": fs})
        else:
            raise PreprocessError(f"未知的预处理操作: {name}")
        steps.append(name)
    return ChainResult(values=np.asarray(values, dtype=np.float32), sample_rate_hz=fs, steps=tuple(steps))


def compile_chain(chain: list[Mapping[str, Any]] | None) -> list[dict[str, Any]]:
    """Validate ordering and required parameters; returns normalised steps."""
    steps = [dict(step) for step in (chain or []) if step.get("enabled", True)]
    if len(steps) > 12:
        raise PreprocessError("预处理链最多 12 步")
    seen_normalize = False
    for index, step in enumerate(steps):
        name = str(step.get("op") or "")
        if name == "trim" and index != 0:
            raise PreprocessError("trim 必须是预处理链的第一步")
        if name == "normalize":
            if seen_normalize:
                raise PreprocessError("normalize 只能出现一次")
            seen_normalize = True
            if index != len(steps) - 1:
                raise PreprocessError("normalize 必须是预处理链的最后一步")
        if name == "custom" and step.get("scope") != "window":
            raise PreprocessError("custom 预处理只支持 window scope")
    return steps


def trim_samples(
    signal: np.ndarray,
    sample_rate_hz: float,
    step: Mapping[str, Any],
) -> int:
    """Return how many leading samples the trim step removes."""
    if not step or not step.get("enabled", True):
        return 0
    params = dict(step.get("params") or {})
    if str(params.get("mode") or "manual") == "manual":
        seconds = float(params.get("seconds") or 0)
        return max(0, min(int(round(seconds * sample_rate_hz)), max(signal.shape[0] - 1, 0)))
    # auto_settle: rolling RMS stays inside tolerance*MAD of the tail baseline.
    max_seconds = float(params.get("max_seconds") or 2)
    settle_seconds = float(params.get("settle_seconds") or 0.5)
    tolerance = float(params.get("tolerance") or 3)
    limit = min(int(round(max_seconds * sample_rate_hz)), max(int(signal.shape[0] * 0.2), 1))
    if limit <= 8:
        return 0
    window = max(8, int(round(sample_rate_hz * 0.02)))
    column = np.asarray(signal[: limit + window, 0], dtype=np.float64)
    if column.size < window * 4:
        return 0
    rms = np.sqrt(np.convolve(column ** 2, np.ones(window) / window, mode="valid"))
    tail = rms[int(len(rms) * 0.8) :]
    baseline = float(np.median(tail))
    mad = float(np.median(np.abs(tail - baseline)))
    hold = max(1, int(round(settle_seconds * sample_rate_hz)))
    threshold = tolerance * mad if mad > 1e-12 else 1e-9
    stable = np.abs(rms - baseline) <= threshold
    run = 0
    for index, value in enumerate(stable[:limit]):
        run = run + 1 if value else 0
        if run >= hold:
            return max(0, index - hold // 2)
    return 0


__all__ = ["ChainResult", "PreprocessError", "apply_window", "compile_chain", "trim_samples"]
