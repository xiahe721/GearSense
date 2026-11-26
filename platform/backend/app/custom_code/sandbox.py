"""Run one validated custom snippet in a short-lived child process.

The guard is static; this layer is the OS boundary.  Production should move
this child into a dedicated sandbox container, but the in-process version here
still has no secrets, a temporary cwd, CPU/memory/file-size limits, and a hard
wall-clock timeout.
"""

from __future__ import annotations

import json
import os
import resource
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from app.custom_code.ast_guard import CodeError, source_hash, validate_feature_source, validate_transform_source

TIMEOUT_SECONDS = 3
MEMORY_LIMIT_BYTES = 512 * 1024 * 1024
FILE_LIMIT_BYTES = 64 * 1024 * 1024

_FEATURE_HARNESS = r"""
import json, sys
import numpy as np
input_path, source_path, meta_path, output_path = sys.argv[1:5]
x = np.load(input_path, allow_pickle=False)
meta = json.loads(open(meta_path, encoding="utf-8").read())
source = open(source_path, encoding="utf-8").read()
namespace = {"np": np}
exec(compile(source, "<custom-feature>", "exec"), namespace)
result = namespace["extract"](x, float(meta["sample_rate_hz"]), meta)
if not isinstance(result, dict):
    raise ValueError("extract 必须返回 dict")
if not all(isinstance(key, str) for key in result):
    raise ValueError("extract 的键必须是字符串")
payload = {key: float(value) for key, value in result.items()}
if not all(np.isfinite(value) for value in payload.values()):
    raise ValueError("extract 返回了非有限值")
with open(output_path, "w", encoding="utf-8") as handle:
    json.dump(payload, handle, ensure_ascii=False)
"""

_TRANSFORM_HARNESS = r"""
import json, sys
import numpy as np
input_path, source_path, meta_path, output_path, shape_path = sys.argv[1:6]
x = np.load(input_path, allow_pickle=False)
meta = json.loads(open(meta_path, encoding="utf-8").read())
source = open(source_path, encoding="utf-8").read()
namespace = {"np": np}
exec(compile(source, "<custom-transform>", "exec"), namespace)
result = np.asarray(namespace["transform"](x, float(meta["sample_rate_hz"]), meta), dtype=np.float32)
expected = tuple(json.load(open(shape_path, encoding="utf-8")))
if result.shape != expected:
    raise ValueError(f"transform 返回形状 {result.shape}，期望 {expected}")
if not np.isfinite(result).all():
    raise ValueError("transform 返回了非有限值")
np.save(output_path, result)
"""


class CustomCodeError(RuntimeError):
    def __init__(self, message: str, *, code: str = "CUSTOM_CODE_FAILED") -> None:
        super().__init__(message)
        self.code = code


def _limits() -> None:
    resource.setrlimit(resource.RLIMIT_CPU, (TIMEOUT_SECONDS, TIMEOUT_SECONDS + 1))
    resource.setrlimit(resource.RLIMIT_AS, (MEMORY_LIMIT_BYTES, MEMORY_LIMIT_BYTES))
    resource.setrlimit(resource.RLIMIT_FSIZE, (FILE_LIMIT_BYTES, FILE_LIMIT_BYTES))
    resource.setrlimit(resource.RLIMIT_NOFILE, (32, 32))


def _run(harness: str, args: list[str], directory: Path) -> None:
    environment = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "PYTHONHASHSEED": "0",
        "HOME": str(directory),
    }
    try:
        completed = subprocess.run(
            [sys.executable, "-I", "-c", harness, *args],
            cwd=directory,
            env=environment,
            capture_output=True,
            text=True,
            timeout=TIMEOUT_SECONDS,
            preexec_fn=_limits,
        )
    except subprocess.TimeoutExpired as exc:
        raise CustomCodeError(f"自定义代码超过 {TIMEOUT_SECONDS} 秒", code="CUSTOM_CODE_TIMEOUT") from exc
    if completed.returncode != 0:
        message = (completed.stderr or completed.stdout or "自定义代码执行失败").strip().splitlines()[-1]
        raise CustomCodeError(message[-500:], code="CUSTOM_CODE_ERROR")


def _prepare(source: str, expected: str) -> str:
    try:
        return validate_transform_source(source) if expected == "transform" else validate_feature_source(source)
    except CodeError as exc:
        raise CustomCodeError(str(exc), code="CUSTOM_CODE_REJECTED") from exc


def run_feature(source: str, x: np.ndarray, output_names: list[str] | tuple[str, ...], meta: dict[str, Any] | None = None) -> dict[str, float]:
    normalized = _prepare(source, "extract")
    meta = dict(meta or {})
    meta.setdefault("sample_rate_hz", 1.0)
    meta.setdefault("file", "")
    meta.setdefault("group", "")
    meta.setdefault("channels", [])
    names = [str(name) for name in output_names]
    with tempfile.TemporaryDirectory(prefix="gear-code-") as raw:
        directory = Path(raw)
        input_path = directory / "input.npy"
        source_path = directory / "snippet.py"
        meta_path = directory / "meta.json"
        output_path = directory / "output.json"
        np.save(input_path, np.asarray(x, dtype=np.float32))
        source_path.write_text(normalized, encoding="utf-8")
        meta_path.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
        _run(_FEATURE_HARNESS, [str(input_path), str(source_path), str(meta_path), str(output_path)], directory)
        payload = json.loads(output_path.read_text(encoding="utf-8"))
    if set(payload) != set(names):
        raise CustomCodeError(
            f"extract 返回的键与 output_names 不一致：{sorted(payload)} != {sorted(names)}",
            code="CUSTOM_CODE_KEYS_MISMATCH",
        )
    return payload


def run_transform(source: str, x: np.ndarray, meta: dict[str, Any] | None = None) -> np.ndarray:
    normalized = _prepare(source, "transform")
    meta = dict(meta or {})
    meta.setdefault("sample_rate_hz", 1.0)
    meta.setdefault("file", "")
    meta.setdefault("group", "")
    meta.setdefault("channels", [])
    with tempfile.TemporaryDirectory(prefix="gear-code-") as raw:
        directory = Path(raw)
        input_path = directory / "input.npy"
        source_path = directory / "snippet.py"
        meta_path = directory / "meta.json"
        shape_path = directory / "shape.json"
        output_path = directory / "output.npy"
        np.save(input_path, np.asarray(x, dtype=np.float32))
        source_path.write_text(normalized, encoding="utf-8")
        meta_path.write_text(json.dumps(meta or {}, ensure_ascii=False), encoding="utf-8")
        shape_path.write_text(json.dumps(list(np.asarray(x).shape)), encoding="utf-8")
        _run(
            _TRANSFORM_HARNESS,
            [str(input_path), str(source_path), str(meta_path), str(output_path), str(shape_path)],
            directory,
        )
        return np.load(output_path, allow_pickle=False)


def code_hash(source: str) -> str:
    return source_hash(source)


__all__ = ["CustomCodeError", "code_hash", "run_feature", "run_transform"]
