"""MCC5-THU v2 compound-fault features (52 per channel).

Ported from the MCC5 project's ``compound_features``.  Every channel produces
time-domain statistics, a Hann-windowed power spectrum (16 fixed relative
bands) and a Hilbert-envelope spectrum (16 fixed relative bands).  The bands are
defined by normalized frequency and do not depend on labels, so the extractor
cannot leak label information.

``FeatureSelection`` still slices the resulting matrix by group and channel; the
feature order below is the exact order returned by :func:`extract`.
"""

from __future__ import annotations

import numpy as np

from app.ml.dataset_spec import DatasetSpec

TIME_KEYS: tuple[str, ...] = (
    "mean",
    "std",
    "rms",
    "maxabs",
    "p2p",
    "kurtosis",
    "crest",
    "shape",
    "impulse",
    "skew",
)
BASE_SPECTRUM_KEYS: tuple[str, ...] = ("spec_peak_ratio", "spec_peak_index")
SPECTRUM_KEYS: tuple[str, ...] = (
    "spec_centroid",
    "spec_bandwidth",
    "spec_entropy",
    "spec_peak_ratio_band",
    *(f"spec_band{index}" for index in range(16)),
)
ENVELOPE_KEYS: tuple[str, ...] = (
    "env_centroid",
    "env_bandwidth",
    "env_entropy",
    "env_peak_ratio",
    *(f"env_band{index}" for index in range(16)),
)

#: order produced for one channel by :func:`extract`
FEATURE_ORDER: tuple[str, ...] = (
    "mean",
    "std",
    "rms",
    "maxabs",
    "p2p",
    "kurtosis",
    "spec_peak_ratio",
    "spec_peak_index",
    "crest",
    "shape",
    "impulse",
    "skew",
    *SPECTRUM_KEYS,
    *ENVELOPE_KEYS,
)

GROUPS: tuple[tuple[str, str], ...] = (
    ("time", "时域与无量纲指标"),
    ("spectrum", "功率谱"),
    ("envelope", "包络谱"),
)

_GROUP_OF: dict[str, str] = {
    **{key: "time" for key in ("mean", "std", "rms", "maxabs", "p2p", "kurtosis", "crest", "shape", "impulse", "skew")},
    **{key: "spectrum" for key in BASE_SPECTRUM_KEYS},
    **{key: "spectrum" for key in SPECTRUM_KEYS},
    **{key: "envelope" for key in ENVELOPE_KEYS},
}


def layout(spec: DatasetSpec) -> tuple[tuple[str, int, str], ...]:
    """``(group, channel index, feature key)`` for every feature, in order."""
    plan: list[tuple[str, int, str]] = []
    for channel in spec.channels:
        plan.extend((_GROUP_OF[key], channel.index, key) for key in FEATURE_ORDER)
    return tuple(plan)


def names(spec: DatasetSpec) -> tuple[str, ...]:
    labels = {channel.index: label for channel, label in zip(spec.channels, spec.feature_labels())}
    return tuple(f"{key}_{labels[channel]}" for _, channel, key in layout(spec))


def _hilbert_envelope(values: np.ndarray) -> np.ndarray:
    """Analytic-signal envelope via FFT (no SciPy dependency)."""
    size = values.shape[0]
    spectrum = np.fft.fft(values, axis=0)
    window = np.zeros(size)
    window[0] = 1.0
    if size % 2 == 0:
        window[size // 2] = 1.0
    window[1 : (size + 1) // 2] = 2.0
    return np.abs(np.fft.ifft(spectrum * window[:, None], axis=0))


def _spectral_features(power: np.ndarray) -> np.ndarray:
    """20 spectral descriptors for every channel of a ``(bins, channels)`` power matrix."""
    total = power.sum(axis=0) + 1e-24
    probability = power / total
    frequency = np.linspace(0.0, 1.0, power.shape[0])[:, None]
    centroid = np.sum(probability * frequency, axis=0)
    bandwidth = np.sqrt(np.sum(probability * (frequency - centroid) ** 2, axis=0))
    entropy = -np.sum(probability * np.log(probability + 1e-24), axis=0) / np.log(power.shape[0])
    peak_ratio = probability.max(axis=0)
    bands = [
        np.log1p(power[band, :].sum(axis=0) / total * 1000.0)
        for band in np.array_split(np.arange(1, power.shape[0]), 16)
    ]
    return np.column_stack([centroid, bandwidth, entropy, peak_ratio, *bands])


def extract(segment: np.ndarray, spec: DatasetSpec) -> np.ndarray:
    """Compute 52 features per channel of one window ``(samples, channels)``."""
    values = np.asarray(segment, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != spec.channel_count:
        actual = values.shape[1] if values.ndim == 2 else 0
        raise ValueError(
            f"信号窗口有 {actual} 个通道，但数据集定义为 {spec.channel_count} 个通道"
        )
    if values.shape[0] < 16:
        raise ValueError("复合故障特征至少需要 16 个采样点")
    centered = values - values.mean(axis=0, keepdims=True)
    channel_count = values.shape[1]
    rms = np.sqrt(np.mean(centered**2, axis=0)) + 1e-12
    absolute_mean = np.mean(np.abs(centered), axis=0) + 1e-12
    peak = np.max(np.abs(centered), axis=0)
    second = np.mean(centered**2, axis=0) + 1e-12
    kurtosis = np.mean(centered**4, axis=0) / (second**2 + 1e-12) - 3.0
    skewness = np.mean(centered**3, axis=0) / rms**3

    raw_spectrum = np.abs(np.fft.rfft(centered, axis=0))
    raw_total = raw_spectrum.sum(axis=0) + 1e-12
    spectrum_peak_ratio = raw_spectrum.max(axis=0) / raw_total
    spectrum_peak_index = raw_spectrum.argmax(axis=0) / raw_spectrum.shape[0]

    taper = np.hanning(values.shape[0])[:, None]
    power = np.abs(np.fft.rfft(centered * taper, axis=0)) ** 2
    power[0, :] = 0.0
    envelope = _hilbert_envelope(centered)
    envelope = envelope - envelope.mean(axis=0, keepdims=True)
    envelope_power = np.abs(np.fft.rfft(envelope * taper, axis=0)) ** 2
    envelope_power[0, :] = 0.0

    spectrum = _spectral_features(power)
    envelope_features = _spectral_features(envelope_power)

    output = np.zeros((channel_count, len(FEATURE_ORDER)), dtype=np.float64)
    output[:, 0] = values.mean(axis=0)
    output[:, 1] = values.std(axis=0)
    output[:, 2] = np.sqrt(np.mean(values**2, axis=0))
    output[:, 3] = np.max(np.abs(values), axis=0)
    output[:, 4] = np.ptp(values, axis=0)
    output[:, 5] = kurtosis
    output[:, 6] = spectrum_peak_ratio
    output[:, 7] = spectrum_peak_index
    output[:, 8] = peak / rms
    output[:, 9] = rms / absolute_mean
    output[:, 10] = peak / absolute_mean
    output[:, 11] = skewness
    output[:, 12:32] = spectrum
    output[:, 32:52] = envelope_features
    return np.nan_to_num(output, nan=0.0, posinf=0.0, neginf=0.0).reshape(-1)
