#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
A6 第三步 —— 手工特征库(时域 / 频域 / 包络域)
================================================================================

由平台训练流程直接使用。

特征设计原则
--------------------------------------------------------------------------------
* **时域**: 对全部 8 个通道各算 13 个统计量(含扭矩通道, 它有独立的物理含义);
* **频域**: 只对 7 个振动通道算(扭矩谱意义不同), 9 个量;
* **包络域**: 只对 7 个振动通道算, 5 个量 —— 轴承故障的冲击是调制在载波上的,
  包络谱比原始谱更能反映故障, 这是轴承诊断最重要的一类特征。

合计 13*8 + 9*7 + 5*7 = 202 维。

注意: 数据有效分析带宽约 0-2000 Hz, 因此频带划分与包络分析都限制在该范围内。
"""

from __future__ import annotations

import numpy as np

FS = 5120.0
N_CHANNELS = 8

CHANNELS = ["电机振动", "行星齿轮箱 x", "行星齿轮箱 y", "行星齿轮箱 z",
            "电机扭矩", "减速器 x", "减速器 y", "减速器 z"]
CH_SHORT = ["Ch1电机", "Ch2行星x", "Ch3行星y", "Ch4行星z",
            "Ch5扭矩", "Ch6减速x", "Ch7减速y", "Ch8减速z"]
VIB = [0, 1, 2, 3, 5, 6, 7]        # 振动通道(不含扭矩 Ch5 -> 索引 4)

# 频带划分(Hz): 覆盖整个有效带宽 0-2000 Hz
BANDS = [(0, 200), (200, 500), (500, 1000), (1000, 1500), (1500, 2000)]

TIME_FEATS = ["mean", "std", "rms", "skew", "kurtosis", "peak", "p2p",
              "crest", "impulse", "clearance", "shape", "zcr", "entropy"]
FREQ_FEATS = ["dom_freq", "spec_centroid", "spec_spread", "spec_entropy",
              "band_0_200", "band_200_500", "band_500_1000",
              "band_1000_1500", "band_1500_2000"]
ENV_FEATS = ["env_mean", "env_std", "env_kurt", "env_dom_freq", "env_entropy"]


def feature_names() -> list[str]:
    names = [f"{f}_{CH_SHORT[c]}" for c in range(N_CHANNELS) for f in TIME_FEATS]
    names += [f"{f}_{CH_SHORT[c]}" for c in VIB for f in FREQ_FEATS]
    names += [f"{f}_{CH_SHORT[c]}" for c in VIB for f in ENV_FEATS]
    return names


def _time_feats(x: np.ndarray) -> list[float]:
    """一个通道的 13 个时域统计量。"""
    n = x.size
    mean = float(x.mean())
    xc = x - mean
    std = float(xc.std())
    rms = float(np.sqrt((x * x).mean()))
    s2 = float((xc * xc).mean())
    s3 = float((xc ** 3).mean())
    s4 = float((xc ** 4).mean())
    skew = s3 / (s2 ** 1.5) if s2 > 0 else 0.0
    kurt = s4 / (s2 * s2) - 3.0 if s2 > 0 else 0.0
    peak = float(np.abs(x).max())
    p2p = float(x.max() - x.min())
    abs_mean = float(np.abs(x).mean())
    sqrt_mean = float(np.sqrt(np.abs(x)).mean())
    crest = peak / rms if rms > 0 else 0.0
    impulse = peak / abs_mean if abs_mean > 0 else 0.0
    clearance = peak / (sqrt_mean ** 2) if sqrt_mean > 0 else 0.0
    shape = rms / abs_mean if abs_mean > 0 else 0.0
    zcr = float(np.mean(np.diff(np.signbit(x)))) if n > 1 else 0.0
    # 幅值分布熵(32 个分箱, 归一化): 刻画波形的"复杂/随机"程度
    hist, _ = np.histogram(x, bins=32)
    p = hist / max(hist.sum(), 1)
    p = p[p > 0]
    ent = float(-(p * np.log(p)).sum())
    return [mean, std, rms, skew, kurt, peak, p2p, crest, impulse,
            clearance, shape, zcr, ent]


def _hilbert_envelope(x: np.ndarray) -> np.ndarray:
    """FFT 法求解析信号包络(不依赖 scipy)。"""
    n = x.size
    X = np.fft.fft(x)
    h = np.zeros(n)
    h[0] = 1.0
    if n % 2 == 0:
        h[n // 2] = 1.0
    h[1:(n + 1) // 2] = 2.0
    return np.abs(np.fft.ifft(X * h))


def _freq_env_feats(x: np.ndarray, fs: float = FS):
    """一个振动通道的 9 个频域 + 5 个包络域特征。"""
    n = x.size
    xc = x - x.mean()
    w = np.hanning(n)
    A = np.abs(np.fft.rfft(xc * w)) / n * 2.0
    fr = np.fft.rfftfreq(n, 1.0 / fs)
    P = A ** 2
    tot = float(P.sum()) or 1.0

    dom = float(fr[int(np.argmax(P))])
    p = P / tot
    centroid = float((fr * p).sum())
    spread = float(np.sqrt(((fr - centroid) ** 2 * p).sum()))
    pp = p[p > 0]
    spec_ent = float(-(pp * np.log(pp)).sum())
    bands = []
    for lo, hi in BANDS:
        m = (fr >= lo) & (fr < hi)
        bands.append(float(P[m].sum() / tot))

    # 包络域: 对解析信号包络再做一次谱分析
    env = _hilbert_envelope(xc)
    # 注意: env_mean 必须在去均值【之前】取, 否则恒为 0(等于废特征)。
    # 它的物理含义是"包络的平均幅值", 即振动冲击的整体强度水平。
    env_mean = float(env.mean())
    env = env - env_mean
    Ae = np.abs(np.fft.rfft(env * w)) / n * 2.0
    Pe = Ae ** 2
    tote = float(Pe.sum()) or 1.0
    pe = Pe / tote
    pe_nz = pe[pe > 0]
    env_feats = [
        env_mean, float(env.std()),
        float(((env - env.mean()) ** 4).mean() / max(env.std() ** 4, 1e-30) - 3.0),
        float(fr[int(np.argmax(Pe))]),
        float(-(pe_nz * np.log(pe_nz)).sum()),
    ]
    return [dom, centroid, spread, spec_ent] + bands, env_feats


def window_features(seg: np.ndarray, fs: float = FS) -> np.ndarray:
    """
    一个窗 (window, 8) -> 202 维特征向量。

    全部用 numpy 实现, 单个窗约 30 次 2048 点 FFT, 足够快。
    """
    out: list[float] = []
    # 顺序必须与 feature_names() 完全一致:
    #   时域 13 x 8  ->  频域 9 x 7  ->  包络域 5 x 7
    for c in range(N_CHANNELS):
        out.extend(_time_feats(seg[:, c].astype(np.float64)))
    # 每个振动通道算一次, 分别收集频域与包络域, 最后按"先频域后包络域"拼接
    freqs: list[list[float]] = []
    envs: list[list[float]] = []
    for c in VIB:
        f, e = _freq_env_feats(seg[:, c].astype(np.float64), fs)
        freqs.append(f)
        envs.append(e)
    for f in freqs:
        out.extend(f)
    for e in envs:
        out.extend(e)
    return np.asarray(out, dtype=np.float64)


def features_batch(X, fs: float = FS, verbose_every: int = 0) -> np.ndarray:
    """对一批窗(X 可为 mmap)算特征, 返回 (n, 202)。"""
    n = X.shape[0]
    F = np.zeros((n, len(feature_names())), dtype=np.float32)
    for i in range(n):
        F[i] = window_features(np.asarray(X[i]), fs)
        if verbose_every and (i + 1) % verbose_every == 0:
            print(f"    特征提取 {i + 1}/{n}", flush=True)
    return F
