"""Configurable CWT scalograms and a small CNN.

The old module kept a module-level sample rate, wavelet, scale count, and time
bins.  Those are now values on the plan; importing this module does not import
torch or pywt until a route actually needs them.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ScalogramConfig:
    wavelet: str = "cmor1.5-1.0"
    n_scales: int = 40
    f_lo_hz: float = 15.0
    f_hi_hz: float | None = None
    t_bins: int = 128


def make_scales(config: ScalogramConfig, sample_rate_hz: float) -> tuple[np.ndarray, np.ndarray]:
    import pywt

    upper = min(float(config.f_hi_hz or sample_rate_hz / 2.0), float(sample_rate_hz) / 2.0)
    upper = max(upper, float(config.f_lo_hz) * 1.01)
    frequencies = np.logspace(np.log10(upper), np.log10(max(float(config.f_lo_hz), 1e-6)), int(config.n_scales))
    central = pywt.central_frequency(config.wavelet)
    return central * float(sample_rate_hz) / frequencies, frequencies


def scalogram(x: np.ndarray, config: ScalogramConfig, sample_rate_hz: float, scales: np.ndarray | None = None) -> np.ndarray:
    import pywt

    if scales is None:
        scales, _ = make_scales(config, sample_rate_hz)
    # FFT convolution is substantially faster than pywt's default direct
    # convolution for the 512-2048 sample windows used here, and the
    # difference is at floating-point noise level.
    coefficients, _ = pywt.cwt(
        x,
        scales,
        config.wavelet,
        sampling_period=1.0 / float(sample_rate_hz),
        method="fft",
    )
    amplitude = np.abs(coefficients)
    step = max(amplitude.shape[1] // int(config.t_bins), 1)
    usable = (amplitude.shape[1] // step) * step
    amplitude = amplitude[:, :usable].reshape(amplitude.shape[0], usable // step, step).mean(axis=2)
    if amplitude.shape[1] > config.t_bins:
        amplitude = amplitude[:, : config.t_bins]
    elif amplitude.shape[1] < config.t_bins:
        amplitude = np.pad(amplitude, ((0, 0), (0, config.t_bins - amplitude.shape[1])), mode="edge")
    return np.log1p(amplitude * 100.0).astype(np.float32)


def build_cnn(in_channels: int, classes: int, depth: int = 3, base_channels: int = 32, dropout: float = 0.3):
    import torch.nn as nn

    class SmallCNN(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            blocks = []
            current = in_channels
            for level in range(max(2, min(depth, 6))):
                width = min(256, max(8, base_channels * (2 ** min(level, 3))))
                blocks.extend(
                    [
                        nn.Conv2d(current, width, 3, padding=1),
                        nn.BatchNorm2d(width),
                        nn.ReLU(),
                        nn.Conv2d(width, width, 3, padding=1),
                        nn.BatchNorm2d(width),
                        nn.ReLU(),
                        nn.MaxPool2d(2),
                    ]
                )
                current = width
            self.features = nn.Sequential(*blocks)
            self.head = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Dropout(dropout),
                nn.Linear(current, 64),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(64, classes),
            )

        def forward(self, value):
            return self.head(self.features(value))

    return SmallCNN()


__all__ = ["ScalogramConfig", "build_cnn", "make_scales", "scalogram"]
