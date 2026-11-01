"""Full manual feature library (time, frequency, and envelope domains).

The feature set is derived from a :class:`~app.ml.dataset_spec.DatasetSpec`:

* time-domain statistics for every channel;
* frequency and envelope statistics for channels that observe vibration
  (``analysis_channels``);
* frequency bands that scale to the dataset's analysis bandwidth, so the same
  feature family is meaningful for 5.12 kHz and 12.8 kHz acquisitions.

The A6 preset (8 channels, 2 kHz analysis band) still yields the historical
202 features with unchanged names.
"""

from __future__ import annotations

import numpy as np

from app.ml.dataset_spec import DatasetSpec

TIME_FEATS: tuple[str, ...] = (
    "mean",
    "std",
    "rms",
    "skew",
    "kurtosis",
    "peak",
    "p2p",
    "crest",
    "impulse",
    "clearance",
    "shape",
    "zcr",
    "entropy",
)
FREQ_SCALARS: tuple[str, ...] = ("dom_freq", "spec_centroid", "spec_spread", "spec_entropy")
ENV_FEATS: tuple[str, ...] = ("env_mean", "env_std", "env_kurt", "env_dom_freq", "env_entropy")

#: band boundaries as fractions of the analysis bandwidth; the A6 preset
#: (2 kHz) reproduces the historical 200/500/1000/1500/2000 Hz bands
BAND_FRACTIONS: tuple[float, ...] = (0.1, 0.25, 0.5, 0.75, 1.0)

GROUPS: tuple[tuple[str, str], ...] = (
    ("time", "时域"),
    ("frequency", "频域"),
    ("envelope", "包络域"),
)


def band_edges(band_limit_hz: float) -> tuple[tuple[float, float], ...]:
    """Return the analysis bands as absolute ``(low, high)`` Hz pairs."""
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
    return tuple(
        f"band_{_edge_label(low)}_{_edge_label(high)}"
        for low, high in band_edges(band_limit_hz)
    )


def frequency_keys(band_limit_hz: float) -> tuple[str, ...]:
    return (*FREQ_SCALARS, *band_names(band_limit_hz))


def layout(spec: DatasetSpec) -> tuple[tuple[str, int, str], ...]:
    """``(group, channel index, feature key)`` for every feature, in order."""
    plan: list[tuple[str, int, str]] = []
    for channel in spec.channels:
        plan.extend(("time", channel.index, key) for key in TIME_FEATS)
    keys = frequency_keys(spec.band_limit_hz)
    for channel in spec.analysis_channels:
        plan.extend(("frequency", channel.index, key) for key in keys)
    for channel in spec.analysis_channels:
        plan.extend(("envelope", channel.index, key) for key in ENV_FEATS)
    return tuple(plan)


def names(spec: DatasetSpec) -> tuple[str, ...]:
    labels = {channel.index: label for channel, label in zip(spec.channels, spec.feature_labels())}
    return tuple(f"{key}_{labels[index]}" for _, index, key in layout(spec))


def _time_values(x: np.ndarray) -> list[float]:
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
    return [
        mean,
        std,
        rms,
        skew,
        kurtosis,
        peak,
        peak_to_peak,
        crest,
        impulse,
        clearance,
        shape,
        zero_crossings,
        entropy,
    ]


def _hilbert_envelope(x: np.ndarray) -> np.ndarray:
    """Analytic-signal envelope via FFT, so SciPy is not required."""
    size = x.size
    spectrum = np.fft.fft(x)
    window = np.zeros(size)
    window[0] = 1.0
    if size % 2 == 0:
        window[size // 2] = 1.0
    window[1 : (size + 1) // 2] = 2.0
    return np.abs(np.fft.ifft(spectrum * window))


def _frequency_values(x: np.ndarray, sample_rate_hz: float, spec: DatasetSpec) -> list[float]:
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
    bands = [
        float(power[(frequencies >= low) & (frequencies < high)].sum() / total)
        for low, high in band_edges(spec.band_limit_hz)
    ]
    return [dominant, centroid, spread, entropy, *bands]


def _envelope_values(x: np.ndarray, sample_rate_hz: float) -> list[float]:
    size = x.size
    window = np.hanning(size)
    envelope = _hilbert_envelope(x - x.mean())
    # The mean is taken before centering on purpose: it is the envelope level.
    envelope_mean = float(envelope.mean())
    envelope = envelope - envelope_mean
    amplitude = np.abs(np.fft.rfft(envelope * window)) / size * 2.0
    power = amplitude**2
    total = float(power.sum()) or 1.0
    probability = power / total
    nonzero = probability[probability > 0]
    frequencies = np.fft.rfftfreq(size, 1.0 / sample_rate_hz)
    std = float(envelope.std())
    return [
        envelope_mean,
        std,
        float(((envelope - envelope.mean()) ** 4).mean() / max(std**4, 1e-30) - 3.0),
        float(frequencies[int(np.argmax(power))]),
        float(-(nonzero * np.log(nonzero)).sum()),
    ]


def extract(segment: np.ndarray, spec: DatasetSpec) -> np.ndarray:
    """Compute every manual feature of one window ``(samples, channels)``."""
    if segment.ndim != 2 or segment.shape[1] != spec.channel_count:
        actual = segment.shape[1] if segment.ndim == 2 else 0
        raise ValueError(
            f"信号窗口有 {actual} 个通道，但数据集定义为 {spec.channel_count} 个通道"
        )
    values: list[float] = []
    for channel in spec.channels:
        values.extend(_time_values(segment[:, channel.index].astype(np.float64)))
    for channel in spec.analysis_channels:
        values.extend(
            _frequency_values(
                segment[:, channel.index].astype(np.float64), spec.sample_rate_hz, spec
            )
        )
    for channel in spec.analysis_channels:
        values.extend(
            _envelope_values(segment[:, channel.index].astype(np.float64), spec.sample_rate_hz)
        )
    return np.asarray(values, dtype=np.float64)
