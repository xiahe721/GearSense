#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
A6 —— 共享工具: A6 预设常量、段级紧凑特征、可分性度量、文件内时间划分
================================================================================

平台训练、预测与数据分析流程共用这些函数, 避免同一段逻辑抄两遍。紧凑特征集
(17 维) 是 A6 实验的固定定义, 只有 A6 通道布局的数据集可以使用; 其他数据集
使用 :mod:`app.ml.feature_registry` 中按数据集规格生成的完整手工特征。

只依赖 numpy + matplotlib 的字体设置(不引入 scipy/sklearn)。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from app.datasets.legacy_a6 import A6_BAND_LIMIT_HZ, A6_CHANNELS, A6_CHANNEL_LABELS, A6_SAMPLE_RATE_HZ

# ---- A6 preset constants (shared by experiments and the compact feature set) ----
FS = A6_SAMPLE_RATE_HZ
BAND_LIMIT = A6_BAND_LIMIT_HZ
N_CHANNELS = len(A6_CHANNELS)
CH_SHORT = list(A6_CHANNEL_LABELS)

CLASS_CN = {
    "bearingset": {"health": "健康", "inner": "内圈", "outer": "外圈",
                   "ball": "滚子", "comb": "复合"},
    "gearset": {"Health": "健康", "Chipped": "缺齿", "Miss": "断齿",
                "Root": "齿根裂纹", "Surface": "齿面磨损"},
}

# 四份数据集的定义
DATASETS = [
    ("D1", "bearingset", "20_0"),
    ("D2", "bearingset", "30_2"),
    ("D3", "gearset", "20_0"),
    ("D4", "gearset", "30_2"),
]
COND_LABEL = {"20_0": "20-0 (1200 rpm, 0.00 N·m)",
              "30_2": "30-2 (1800 rpm, 7.32 N·m)"}
SUB_LABEL = {"bearingset": "轴承箱", "gearset": "齿轮箱"}


def build_feature_names() -> list[str]:
    names = [f"std_{CH_SHORT[c]}" for c in range(N_CHANNELS)]                       # 8
    names += ["kurt_Ch1", "crest_Ch1", "kurt_Ch6", "crest_Ch6"]           # 4
    names += ["band0_500_Ch6", "band500_1000_Ch6",
              "band1000_1500_Ch6", "band1500_2000_Ch6"]                   # 4
    names += ["spec_entropy_Ch6"]                                          # 1
    return names


def seg_features(seg: np.ndarray, fs: float = FS) -> np.ndarray:
    """一个窗(2048 x 8) -> 17 维特征。"""
    f = []
    # 1) 各通道标准差
    f.extend(seg.std(axis=0).tolist())
    # 2) Ch1 / Ch6 的峭度与峰值因子
    for c in (0, 5):
        x = seg[:, c].astype(np.float64)
        xc = x - x.mean()
        s2 = float((xc * xc).mean())
        kurt = float((xc ** 4).mean() / (s2 * s2) - 3.0) if s2 > 0 else 0.0
        rms = float(np.sqrt((x ** 2).mean()))
        crest = float(np.abs(x).max() / rms) if rms > 0 else 0.0
        f.extend([kurt, crest])
    # 3) Ch6 四个频带的能量占比 + 谱熵
    x = seg[:, 5].astype(np.float64)
    x = x - x.mean()
    X = np.abs(np.fft.rfft(x * np.hanning(x.size)))
    P = X ** 2
    tot = float(P.sum()) or 1.0
    fr = np.fft.rfftfreq(x.size, 1 / max(float(fs), 1.0))
    for lo, hi in ((0, 500), (500, 1000), (1000, 1500), (1500, 2000)):
        m = (fr >= lo) & (fr < hi)
        f.append(float(P[m].sum() / tot))
    p = P / tot
    p = p[p > 0]
    f.append(float(-(p * np.log(p)).sum()))
    return np.asarray(f, dtype=np.float64)


# ==============================================================================
# 2. 载入某一份数据集的段与特征
# ==============================================================================

def load_dataset(subset: str, cond: str, segs_all: list[dict],
                 signal_dir: str | Path) -> dict:
    """
    载入某一份数据集的所有段并计算特征。

    返回 {"X": 特征, "y": 类别, "order": 段起始样本(时间序), "files": 来源文件}。
    signal_dir 需显式传入, 以便本模块不绑定具体目录结构。
    """
    rows = [r for r in segs_all if r["subset"] == subset and r["cond"] == cond]
    if not rows:
        return {}
    by_file: dict = {}
    for r in rows:
        by_file.setdefault(r["file"], []).append(r)
    X, y, order, files = [], [], [], []
    for f in sorted(by_file):
        rs = sorted(by_file[f], key=lambda r: int(r["start"]))
        sig = np.load(Path(signal_dir) / f"{f}.npy")
        for r in rs:
            a, L = int(r["start"]), int(r["length"])
            X.append(seg_features(sig[a:a + L, :]))
            y.append(r["cls"])
            order.append(a)
            files.append(f)
        del sig
    return {"X": np.asarray(X), "y": np.asarray(y),
            "order": np.asarray(order), "files": np.asarray(files),
            "n": len(X)}


def temporal_split(files: np.ndarray, order: np.ndarray,
                   frac_train=0.6, frac_gap=0.1):
    """
    文件内按时间划分: 每个文件的前 frac_train 段做训练, 中间留 frac_gap 段空隙,
    其余做测试。返回布尔掩码 (is_train, is_test)。

    为什么必须这样切: 一份数据集只有 5 个文件(每类 1 个), 按文件留出会让被留出的
    类别完全没有训练样本。只能按时间切; 留出空隙是为了避免 50% 重叠的相邻窗
    同时落入训练与测试(那正是"数据泄漏")。
    """
    is_tr = np.zeros(files.size, dtype=bool)
    is_te = np.zeros(files.size, dtype=bool)
    for f in np.unique(files):
        idx = np.where(files == f)[0]
        idx = idx[np.argsort(order[idx])]
        n = idx.size
        n_tr = int(n * frac_train)
        n_gap = int(n * frac_gap)
        is_tr[idx[:n_tr]] = True
        is_te[idx[n_tr + n_gap:]] = True
    return is_tr, is_te


# ==============================================================================
# 3. 评估
# ==============================================================================

def fisher_ratio(X: np.ndarray, y: np.ndarray) -> float:
    """Fisher 判别比 trace(Sb)/trace(Sw): 越大越好分。"""
    mu = X.mean(axis=0)
    Sb = np.zeros((X.shape[1], X.shape[1]))
    Sw = np.zeros((X.shape[1], X.shape[1]))
    for c in np.unique(y):
        Xc = X[y == c]
        mc = Xc.mean(axis=0)
        d = (mc - mu).reshape(-1, 1)
        Sb += Xc.shape[0] * (d @ d.T)
        Z = Xc - mc
        Sw += Z.T @ Z
    return float(np.trace(Sb) / max(np.trace(Sw), 1e-12))


def nearest_centroid_eval(Xtr, ytr, Xte, yte) -> tuple[float, float, np.ndarray]:
    """标准化 + 最近质心分类。返回 (准确率, 宏平均F1, 混淆矩阵)。"""
    mu, sd = Xtr.mean(axis=0), Xtr.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    Ztr, Zte = (Xtr - mu) / sd, (Xte - mu) / sd
    classes = np.unique(ytr)
    cent = np.stack([Ztr[ytr == c].mean(axis=0) for c in classes])
    d = ((Zte[:, None, :] - cent[None, :, :]) ** 2).sum(axis=2)
    pred = classes[np.argmin(d, axis=1)]
    acc = float((pred == yte).mean())
    f1s, cm = [], np.zeros((classes.size, classes.size), dtype=int)
    ci = {c: i for i, c in enumerate(classes)}
    for c in classes:
        tp = int(((pred == c) & (yte == c)).sum())
        fp = int(((pred == c) & (yte != c)).sum())
        fn = int(((pred != c) & (yte == c)).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
        for p, t in zip(pred, yte):
            cm[ci[t], ci[p]] += 1
    return acc, float(np.mean(f1s)), cm


