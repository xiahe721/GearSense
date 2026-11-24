"""Full manual feature library (time, frequency, and envelope domains).

The feature set is derived from a ``DatasetSpec`` and an optional group
configuration.  With no configuration it keeps the historical 202-feature A6
layout; with one it honours selected feature keys, custom frequency edges, and
an envelope band.  The A6 preset itself is no longer a special case here.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from app.ml.dataset_spec import DatasetSpec

TIME_FEATS: tuple[str, ...] = (
    "mean", "std", "rms", "skew", "kurtosis", "peak", "p2p", "crest",
    "impulse", "clearance", "shape", "zcr", "entropy",
)
FREQ_SCALARS: tuple[str, ...] = ("dom_freq", "spec_centroid", "spec_spread", "spec_entropy")
ENV_FEATS: tuple[str, ...] = ("env_mean", "env_std", "env_kurt", "env_dom_freq", "env_entropy")

BAND_FRACTIONS: tuple[float, ...] = (0.1, 0.25, 0.5, 0.75, 1.0)

GROUPS: tuple[tuple[str, str], ...] = (
    ("time", "时域"),
    ("frequency", "频域"),
    ("envelope", "包络域"),
)


def _group_config(config: Mapping[str, Any] | None, group_id: str) -> dict[str, Any]:
    for item in (config or {}).get("groups") or []:
        if str(item.get("id")) == group_id and item.get("enabled", True):
            return dict(item)
    return {}


def _enabled(config: Mapping[str, Any] | None, group_id: str) -> bool:
    if config is None:
        return True
    return bool(_group_config(config, group_id)) and bool(_group_config(config, group_id).get("enabled", True))


def _selected(defaults: tuple[str, ...], configured: list[str] | None) -> tuple[str, ...]:
    if not configured:
        return defaults
    return tuple(key for key in defaults if key in configured)


def _band_edges(config: dict[str, Any], band_limit_hz: float) -> tuple[tuple[float, float], ...]:
    params = dict(config.get("params") or {})
    raw = params.get("bands")
    if raw:
        edges: list[tuple[float, float]] = []
        for value in raw:
            try:
                low, high = float(value[0]), float(value[1])
            except (TypeError, ValueError, IndexError):
                continue
            if low < high and 0 <= low and high <= band_limit_hz:
                edges.append((low, high))
        if edges:
            return tuple(edges)
    return band_edges(band_limit_hz)


def band_edges(band_limit_hz: float) -> tuple[tuple[float, float], ...]:
    edges: list[tuple[float, float]] = []
    previous = 0.0
    for fraction in BAND_FRACTIONS:
        upper = round(band_limit_hz * fraction, 6)
        edges.append((previous, upper))
        previous = upper
    return tuple(edges)


def _edge_label(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else f"{value:g}"


def band_names(band_limit_hz: float) -> tuple[str, ...]:
    return tuple(f"band_{_edge_label(low)}_{_edge_label(high)}" for low, high in band_edges(band_limit_hz))


def frequency_keys(band_limit_hz: float) -> tuple[str, ...]:
    return (*FREQ_SCALARS, *band_names(band_limit_hz))


def _group_channels(config: dict[str, Any], spec: DatasetSpec, group_id: str, *, analysis_only: bool = False) -> tuple[int, ...]:
    configured = [int(value) for value in config.get("channels") or []]
    allowed = [channel.index for channel in (spec.analysis_channels if analysis_only else spec.channels)]
    if configured:
        return tuple(value for value in configured if value in allowed)
    return tuple(allowed)


def _configured_frequency_keys(config: dict[str, Any], band_limit_hz: float) -> tuple[str, ...]:
    scalars = _selected(FREQ_SCALARS, config.get("features"))
    edges = _band_edges(config, band_limit_hz)
    return (*scalars, *(f"band_{_edge_label(low)}_{_edge_label(high)}" for low, high in edges))


def _configured_envelope_keys(config: dict[str, Any]) -> tuple[str, ...]:
    return _selected(ENV_FEATS, config.get("features"))


def layout(spec: DatasetSpec, config: Mapping[str, Any] | None = None) -> tuple[tuple[str, int, str], ...]:
    """``(group, channel index, feature key)`` for every enabled feature, in order."""
    plan: list[tuple[str, int, str]] = []
    time_config = _group_config(config, "time")
    frequency_config = _group_config(config, "frequency")
    envelope_config = _group_config(config, "envelope")
    if config is None:
        time_config = frequency_config = envelope_config = {"id": "default", "enabled": True, "features": [], "params": {}}
    if _enabled(config, "time"):
        time_keys = _selected(TIME_FEATS, time_config.get("features"))
        for channel_index in _group_channels(time_config, spec, "time"):
            plan.extend(("time", channel_index, key) for key in time_keys)
    if _enabled(config, "frequency"):
        keys = _configured_frequency_keys(frequency_config, spec.band_limit_hz)
        for channel_index in _group_channels(frequency_config, spec, "frequency", analysis_only=True):
            plan.extend(("frequency", channel_index, key) for key in keys)
    if _enabled(config, "envelope"):
        keys = _configured_envelope_keys(envelope_config)
        for channel_index in _group_channels(envelope_config, spec, "envelope", analysis_only=True):
            plan.extend(("envelope", channel_index, key) for key in keys)
    return tuple(plan)


def names(spec: DatasetSpec, config: Mapping[str, Any] | None = None) -> tuple[str, ...]:
    labels = {channel.index: label for channel, label in zip(spec.channels, spec.feature_labels())}
    return tuple(f"{key}_{labels[index]}" for _, index, key in layout(spec, config))


def _time_values(x: np.ndarray) -> dict[str, float]:
    n = x.size
    mean = float(x.mean())
    centered = x - mean
    std = float(centered.std())
    rms = float(np.sqrt((x * x).mean()))
    second = float((centered * centered).mean())
    third = float((centered**3).mean())
    fourth = float((centered**4).mean())
    skew = third / (second**1.5) if second > 0 else 0.0
    kurtosis = fourth / (second * second) - 3.0 if second > 0 else 0.0
    peak = float(np.abs(x).max())
    peak_to_peak = float(x.max() - x.min())
    absolute_mean = float(np.abs(x).mean())
    root_mean = float(np.sqrt(np.abs(x)).mean())
    crest = peak / rms if rms > 0 else 0.0
    impulse = peak / absolute_mean if absolute_mean > 0 else 0.0
    clearance = peak / (root_mean**2) if root_mean > 0 else 0.0
    shape = rms / absolute_mean if absolute_mean > 0 else 0.0
    zero_crossings = float(np.mean(np.diff(np.signbit(x)))) if n > 1 else 0.0
    histogram, _ = np.histogram(x, bins=32)
    probability = histogram / max(histogram.sum(), 1)
    probability = probability[probability > 0]
    entropy = float(-(probability * np.log(probability)).sum())
    return dict(zip(TIME_FEATS, [mean, std, rms, skew, kurtosis, peak, peak_to_peak, crest, impulse, clearance, shape, zero_crossings, entropy]))


def _hilbert_envelope(x: np.ndarray) -> np.ndarray:
    size = x.size
    spectrum = np.fft.fft(x)
    window = np.zeros(size)
    window[0] = 1.0
    if size % 2 == 0:
        window[size // 2] = 1.0
    window[1 : (size + 1) // 2] = 2.0
    return np.abs(np.fft.ifft(spectrum * window))


def _frequency_values(x: np.ndarray, sample_rate_hz: float, spec: DatasetSpec, config: dict[str, Any]) -> dict[str, float]:
    size = x.size
    centered = x - x.mean()
    window = np.hanning(size)
    amplitude = np.abs(np.fft.rfft(centered * window)) / size * 2.0
    frequencies = np.fft.rfftfreq(size, 1.0 / sample_rate_hz)
    power = amplitude**2
    total = float(power.sum()) or 1.0
    dominant = float(frequencies[int(np.argmax(power))])
    probability = power / total
    centroid = float((frequencies * probability).sum())
    spread = float(np.sqrt(((frequencies - centroid) ** 2 * probability).sum()))
    nonzero = probability[probability > 0]
    entropy = float(-(nonzero * np.log(nonzero)).sum())
    result = dict(zip(FREQ_SCALARS, [dominant, centroid, spread, entropy]))
    for low, high in _band_edges(config, spec.band_limit_hz):
        result[f"band_{_edge_label(low)}_{_edge_label(high)}"] = float(
            power[(frequencies >= low) & (frequencies < high)].sum() / total
        )
    return result


def _envelope_values(x: np.ndarray, sample_rate_hz: float, config: dict[str, Any]) -> dict[str, float]:
    size = x.size
    params = dict(config.get("params") or {})
    band = params.get("band_hz")
    if band:
        low, high = float(band[0]), float(band[1])
        spectrum = np.fft.rfft(x - x.mean())
        frequencies = np.fft.rfftfreq(size, 1.0 / sample_rate_hz)
        spectrum[(frequencies < low) | (frequencies > high)] = 0
        x = np.fft.irfft(spectrum, n=size)
    window = np.hanning(size)
    envelope = _hilbert_envelope(x - x.mean())
    envelope_mean = float(envelope.mean())
    envelope = envelope - envelope_mean
    amplitude = np.abs(np.fft.rfft(envelope * window)) / size * 2.0
    power = amplitude**2
    total = float(power.sum()) or 1.0
    probability = power / total
    nonzero = probability[probability > 0]
    frequencies = np.fft.rfftfreq(size, 1.0 / sample_rate_hz)
    std = float(envelope.std())
    return dict(
        zip(
            ENV_FEATS,
            [
                envelope_mean,
                std,
                float(((envelope - envelope.mean()) ** 4).mean() / max(std**4, 1e-30) - 3.0),
                float(frequencies[int(np.argmax(power))]),
                float(-(nonzero * np.log(nonzero)).sum()),
            ],
        )
    )


def extract(segment: np.ndarray, spec: DatasetSpec, config: Mapping[str, Any] | None = None) -> np.ndarray:
    """Compute every enabled feature of one window ``(samples, channels)``."""
    if segment.ndim != 2 or segment.shape[1] != spec.channel_count:
        actual = segment.shape[1] if segment.ndim == 2 else 0
        raise ValueError(f"信号窗口有 {actual} 个通道，但数据集定义为 {spec.channel_count} 个通道")
    groups = {
        str(item.get("id")): item for item in (config or {}).get("groups") or []
    } if config is not None else {}
    time_config = groups.get("time", {"enabled": True, "features": [], "params": {}})
    frequency_config = groups.get("frequency", {"enabled": True, "features": [], "params": {}})
    envelope_config = groups.get("envelope", {"enabled": True, "features": [], "params": {}})
    values: list[float] = []
    if config is None or _enabled(config, "time"):
        selected_time = _selected(TIME_FEATS, time_config.get("features"))
        for channel_index in _group_channels(time_config, spec, "time"):
            row = _time_values(segment[:, channel_index].astype(np.float64))
            values.extend(row[key] for key in selected_time)
    if config is None or _enabled(config, "frequency"):
        selected_frequency = _configured_frequency_keys(frequency_config, spec.band_limit_hz)
        for channel_index in _group_channels(frequency_config, spec, "frequency", analysis_only=True):
            row = _frequency_values(segment[:, channel_index].astype(np.float64), spec.sample_rate_hz, spec, frequency_config)
            values.extend(row[key] for key in selected_frequency)
    if config is None or _enabled(config, "envelope"):
        selected_envelope = _configured_envelope_keys(envelope_config)
        for channel_index in _group_channels(envelope_config, spec, "envelope", analysis_only=True):
            row = _envelope_values(segment[:, channel_index].astype(np.float64), spec.sample_rate_hz, envelope_config)
            values.extend(row[key] for key in selected_envelope)
    return np.asarray(values, dtype=np.float64)
