"""Small import-safe subset of the experiment CNN pipeline for the web app."""

from __future__ import annotations

import numpy as np
import pywt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

FS = 5120.0
WAVELET = "cmor1.5-1.0"
F_LO, F_HI = 15.0, 2000.0
N_SCALES = 40
T_BINS = 128
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_scales(sample_rate_hz: float = FS, band_limit_hz: float = F_HI) -> tuple[np.ndarray, np.ndarray]:
    """CWT scales for a dataset's sampling rate and analysis bandwidth."""
    fc = pywt.central_frequency(WAVELET)
    upper = max(min(float(band_limit_hz), float(sample_rate_hz) / 2.0), F_LO * 1.01)
    freqs = np.logspace(np.log10(upper), np.log10(F_LO), N_SCALES)
    return fc * float(sample_rate_hz) / freqs, freqs


def scalogram(x: np.ndarray, scales: np.ndarray, sample_rate_hz: float = FS) -> np.ndarray:
    coef, _ = pywt.cwt(x, scales, WAVELET, sampling_period=1.0 / float(sample_rate_hz))
    amplitude = np.abs(coef)
    step = max(amplitude.shape[1] // T_BINS, 1)
    usable = (amplitude.shape[1] // step) * step
    amplitude = amplitude[:, :usable].reshape(amplitude.shape[0], usable // step, step).mean(axis=2)
    if amplitude.shape[1] > T_BINS:
        amplitude = amplitude[:, :T_BINS]
    elif amplitude.shape[1] < T_BINS:
        amplitude = np.pad(amplitude, ((0, 0), (0, T_BINS - amplitude.shape[1])), mode="edge")
    return np.log1p(amplitude * 100.0).astype(np.float32)


class SmallCNN(nn.Module):
    def __init__(self, in_ch: int, n_cls: int, drop: float = 0.3):
        super().__init__()

        def block(i: int, o: int):
            return nn.Sequential(
                nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                nn.MaxPool2d(2),
            )

        self.features = nn.Sequential(block(in_ch, 32), block(32, 64), block(64, 128))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(drop), nn.Linear(128, 64), nn.ReLU(), nn.Dropout(drop), nn.Linear(64, n_cls))

    def forward(self, x):
        return self.head(self.features(x))


def make_loader(S: np.ndarray, y: np.ndarray, idx: np.ndarray, batch_size: int, shuffle: bool, seed: int = 0):
    dataset = TensorDataset(torch.from_numpy(np.ascontiguousarray(S[idx])), torch.from_numpy(y[idx].astype(np.int64)))
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0, generator=generator if shuffle else None)


@torch.no_grad()
def predict(model: nn.Module, S: np.ndarray, idx: np.ndarray, batch_size: int = 256) -> np.ndarray:
    model.eval(); output = []
    for start in range(0, len(idx), batch_size):
        batch = torch.from_numpy(np.ascontiguousarray(S[idx[start:start + batch_size]])).to(DEVICE)
        output.append(model(batch).argmax(1).cpu().numpy())
    return np.concatenate(output) if output else np.zeros(0, dtype=np.int64)
