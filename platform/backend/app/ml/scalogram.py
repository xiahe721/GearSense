"""Configurable CWT scalograms and a small CNN.

The old module kept a module-level sample rate, wavelet, scale count, and time
bins.  Those are now values on the plan; importing this module does not import
torch or pywt until a route actually needs them.

Two CWT engines are available:

* ``pywt`` — PyWavelets, the compatibility path for old artifacts.
* ``ptwt`` — PyTorch Wavelet Toolbox.  It is a port of PyWavelets' CWT with the
  same wavelet/scale semantics, but evaluates a whole batch of channels/windows
  at once and can run on CUDA.  This is the preferred path for new training.

``engine="auto"`` selects ptwt when it is installed, otherwise pywt.  The
chosen engine is written into the artifact so prediction is reproducible.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class ScalogramConfig:
    wavelet: str = "cmor1.5-1.0"
    n_scales: int = 40
    f_lo_hz: float = 15.0
    f_hi_hz: float | None = None
    t_bins: int = 128
    engine: str = "pywt"


def make_scales(config: ScalogramConfig, sample_rate_hz: float) -> tuple[np.ndarray, np.ndarray]:
    import pywt

    upper = min(float(config.f_hi_hz or sample_rate_hz / 2.0), float(sample_rate_hz) / 2.0)
    upper = max(upper, float(config.f_lo_hz) * 1.01)
    frequencies = np.logspace(np.log10(upper), np.log10(max(float(config.f_lo_hz), 1e-6)), int(config.n_scales))
    central = pywt.central_frequency(config.wavelet)
    return central * float(sample_rate_hz) / frequencies, frequencies


def scalogram_engine(config: ScalogramConfig) -> str:
    """Resolve ``auto`` and fail clearly if the requested engine is missing."""
    requested = str(config.engine or "auto").lower()
    if requested not in {"auto", "ptwt", "pywt"}:
        raise ValueError(f"unknown scalogram engine: {config.engine}")
    if requested == "pywt":
        return "pywt"
    try:
        import ptwt  # noqa: F401
    except ImportError:
        if requested == "auto":
            return "pywt"
        raise RuntimeError("ptwt 未安装；请安装 ptwt 或改用 pywt") from None
    return "ptwt"


def _torch_device(device: str | None):
    import torch

    if device and device != "auto":
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _time_bin_torch(amplitude, t_bins: int):
    """Mean-pool the time axis to ``t_bins`` and apply the existing log scale."""
    import torch
    import torch.nn.functional as functional

    step = max(int(amplitude.shape[-1]) // int(t_bins), 1)
    usable = (int(amplitude.shape[-1]) // step) * step
    amplitude = amplitude[..., :usable].reshape(
        amplitude.shape[0], amplitude.shape[1], usable // step, step
    ).mean(dim=-1)
    if amplitude.shape[-1] > t_bins:
        amplitude = amplitude[..., :t_bins]
    elif amplitude.shape[-1] < t_bins:
        amplitude = functional.pad(amplitude, (0, t_bins - amplitude.shape[-1]), mode="replicate")
    return torch.log1p(amplitude * 100.0)


def scalogram_batch_ptwt(
    windows: np.ndarray,
    config: ScalogramConfig,
    sample_rate_hz: float,
    scales: np.ndarray | None = None,
    *,
    device: str | None = None,
    chunk: int = 256,
    progress: Callable[[int, int], None] | None = None,
    cancel: Callable[[], bool] | None = None,
) -> np.ndarray:
    """Batch-render CWT images with ptwt.

    ``windows`` has shape ``(windows, time, channels)``.  The output is
    ``(windows, channels, n_scales, t_bins)``.  Multiple windows/channels are
    flattened into one ``[batch, time]`` tensor so PyTorch can use its batched
    CPU FFT or CUDA kernels instead of a Python loop.
    """
    import torch
    import ptwt

    if scales is None:
        scales, _ = make_scales(config, sample_rate_hz)
    values = np.asarray(windows, dtype=np.float32)
    if values.ndim != 3:
        raise ValueError("windows must have shape (windows, time, channels)")
    n_windows, time_length, channels = values.shape
    rows = np.ascontiguousarray(values.transpose(0, 2, 1).reshape(n_windows * channels, time_length))
    result = np.zeros(
        (n_windows, channels, int(config.n_scales), int(config.t_bins)),
        dtype=np.float32,
    )
    batch = max(1, int(chunk))
    torch_device = _torch_device(device)
    with torch.no_grad():
        for start in range(0, rows.shape[0], batch):
            if cancel is not None and cancel():
                raise RuntimeError("任务已取消")
            end = min(start + batch, rows.shape[0])
            data = torch.from_numpy(rows[start:end]).to(torch_device)
            coefficients, _ = ptwt.cwt(
                data,
                np.asarray(scales, dtype=np.float64),
                config.wavelet,
                sampling_period=1.0 / float(sample_rate_hz),
                precision=12,
            )
            # ptwt returns [scales, batch, time] for a 2-D input.
            amplitude = torch.abs(coefficients).permute(1, 0, 2)
            amplitude = _time_bin_torch(amplitude, int(config.t_bins))
            block = amplitude.cpu().numpy().astype(np.float32)
            result.reshape(n_windows * channels, int(config.n_scales), int(config.t_bins))[
                start:end
            ] = block
            if progress is not None:
                progress(end, rows.shape[0])
    return result


def scalogram(x: np.ndarray, config: ScalogramConfig, sample_rate_hz: float, scales: np.ndarray | None = None) -> np.ndarray:
    engine = scalogram_engine(config)
    if engine == "ptwt":
        values = np.asarray(x, dtype=np.float32)
        if values.ndim == 1:
            values = values[:, None]
        if values.ndim != 2:
            raise ValueError("scalogram input must be 1-D or (time, channels)")
        return scalogram_batch_ptwt(
            values[None, :, :],
            config,
            sample_rate_hz,
            scales,
            device="auto",
            chunk=1,
        )[0, 0]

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


__all__ = [
    "ScalogramConfig",
    "build_cnn",
    "make_scales",
    "scalogram",
    "scalogram_batch_ptwt",
    "scalogram_engine",
]
