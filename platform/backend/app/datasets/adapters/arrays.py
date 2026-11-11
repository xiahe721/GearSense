"""In-memory array formats: MATLAB (``.m``, ``.mat``), NumPy (``.npy``, ``.npz``)."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"


def matlab_matrix(path: Path) -> np.ndarray:
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    candidates = re.findall(r"\[([\s\S]*?)\]", text)
    best: list[list[float]] = []
    for block in candidates:
        rows: list[list[float]] = []
        for line in re.split(r"[;\n]+", block):
            values = [float(value) for value in re.findall(NUMBER, line)]
            if values:
                rows.append(values)
        if rows and sum(map(len, rows)) > sum(map(len, best)):
            best = rows
    if not best:
        values = [float(value) for value in re.findall(NUMBER, text)]
        if values:
            best = [values]
    if not best:
        raise ValueError(f"MATLAB 文件中没有找到数值矩阵: {path.name}")
    width = max(len(row) for row in best)
    if any(len(row) != width for row in best):
        raise ValueError(f"MATLAB 矩阵行长度不一致: {path.name}")
    return np.asarray(best, dtype=np.float32)

def load_array(path: Path) -> np.ndarray:
    suffix = path.suffix.lower()
    if suffix == ".m":
        return matlab_matrix(path)
    if suffix == ".mat":
        try:
            from scipy.io import loadmat
        except ImportError as exc:
            raise ValueError("读取 .mat 需要安装 scipy") from exc
        values = [value for key, value in loadmat(path).items() if not key.startswith("__") and isinstance(value, np.ndarray) and value.ndim >= 1]
        if not values:
            raise ValueError(f"MAT 文件中没有找到数组: {path.name}")
        array = max(values, key=lambda value: value.size)
        return np.asarray(array, dtype=np.float32)
    if suffix == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            if not archive.files:
                raise ValueError(f"NPZ 文件为空: {path.name}")
            return np.asarray(archive[archive.files[0]], dtype=np.float32)
    return np.asarray(np.load(path, mmap_mode="r"), dtype=np.float32)
