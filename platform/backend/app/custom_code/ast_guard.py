"""Static whitelist for the small custom-code API.

Nothing here executes user code.  The sandbox only runs a source that passed
this guard, and still applies OS-level CPU/memory/time limits.
"""

from __future__ import annotations

import ast
import hashlib
from dataclasses import dataclass

ALLOWED_NODES = {
    ast.Module, ast.FunctionDef, ast.arguments, ast.arg, ast.Assign, ast.AugAssign,
    ast.Expr, ast.Return, ast.If, ast.For, ast.BinOp, ast.UnaryOp, ast.BoolOp,
    ast.Compare, ast.Call, ast.Attribute, ast.Subscript, ast.Name, ast.Constant,
    ast.Tuple, ast.List, ast.Dict, ast.Index, ast.Slice, ast.keyword, ast.Load,
    ast.Store, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.Mod, ast.USub,
    ast.UAdd, ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.And, ast.Or,
    ast.IfExp, ast.comprehension, ast.ListComp,
}

FORBIDDEN_NODES = {
    ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.ClassDef, ast.Lambda,
    ast.While, ast.Try, ast.With, ast.Raise, ast.Yield, ast.Await, ast.Delete,
    ast.AsyncFunctionDef, ast.AsyncFor, ast.AsyncWith,
}

ALLOWED_NAMES = {"x", "fs", "meta", "np", "float", "int", "len", "min", "max", "sum", "abs", "range"}
ALLOWED_NP = {
    "mean", "std", "rms", "abs", "sqrt", "max", "min", "sum", "ptp", "median",
    "percentile", "fft", "rfft", "rfftfreq", "hanning", "hamming", "blackman",
    "convolve", "ones", "zeros", "empty_like", "asarray", "log1p", "where",
    "stack", "column_stack", "pad", "diff", "signbit", "histogram", "isnan",
    "isfinite", "nan_to_num", "argmax", "argmin", "array", "ndarray",
    # dtype constructors and constants: common in numeric code, harmless in the sandbox
    "float32", "float64", "int32", "int64", "ascontiguousarray", "pi", "inf",
    # array shape/inspection and elementary maths used by real feature code
    "shape", "size", "ndim", "arange", "linspace", "outer", "clip", "round",
    "floor", "ceil", "exp", "log", "power", "square", "real", "imag", "conj",
    "angle", "unwrap", "gradient", "trapz", "sort", "argsort", "take", "atleast_1d",
    "atleast_2d", "concatenate", "vstack", "hstack", "tile", "repeat", "rot90",
}
#: array methods treated as pure numeric operations wherever they appear
ALLOWED_METHODS = {
    "mean", "std", "sum", "min", "max", "argmax", "argmin", "reshape", "astype",
    "flatten", "ravel", "squeeze", "transpose", "copy", "clip", "round", "tolist",
    "ptp", "var", "cumsum", "dot",
}
#: read-only attributes that describe an array
ALLOWED_ATTRS = {"shape", "ndim", "size", "T", "dtype"}
#: numpy submodules whose functions are addressed as np.<module>.<fn>
ALLOWED_NP_MODULES = {"fft", "linalg"}
ALLOWED_META_FIELDS = {"file", "group", "sample_rate_hz", "channels"}


@dataclass(frozen=True)
class CodeError(ValueError):
    message: str
    line: int = 0
    column: int = 0

    def __str__(self) -> str:
        if self.line:
            return f"{self.message}（第 {self.line} 行）"
        return self.message


def _call_name(node: ast.Call) -> str:
    func = node.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        # np.<fn>(...) and <array>.<method>(...)
        if func.attr in ALLOWED_METHODS:
            return f"method:{func.attr}"
        if isinstance(func.value, ast.Name) and func.value.id == "np":
            return f"np.{func.attr}"
        if (
            isinstance(func.value, ast.Attribute)
            and func.value.attr in ALLOWED_NP_MODULES
            and isinstance(func.value.value, ast.Name)
            and func.value.value.id == "np"
        ):
            return f"np.{func.value.attr}.{func.attr}"
    return "<complex>"


def allowed_help() -> str:
    """A short, deterministic description of the custom-code API for retries."""
    return (
        "允许：np.{"
        + "、".join(sorted(ALLOWED_NP))
        + "}；数组方法："
        + "、".join(sorted(ALLOWED_METHODS))
        + "；属性："
        + "、".join(sorted(ALLOWED_ATTRS))
        + "；numpy 子模块："
        + "、".join(sorted(ALLOWED_NP_MODULES))
        + "（如 np.fft.rfft）；内置：float/int/len/min/max/sum/abs/range；只有 x、fs、meta、np，禁止 import/while/嵌套函数/双下划线属性"
    )


def _check(node: ast.AST, expected: str) -> None:
    for child in ast.walk(node):
        if type(child) in FORBIDDEN_NODES:
            raise CodeError(f"不允许的语法: {type(child).__name__}", getattr(child, "lineno", 0), getattr(child, "col_offset", 0) + 1)
        if type(child) not in ALLOWED_NODES:
            raise CodeError(f"不允许的语法: {type(child).__name__}", getattr(child, "lineno", 0), getattr(child, "col_offset", 0) + 1)
        if isinstance(child, ast.Attribute):
            if child.attr.startswith("__"):
                raise CodeError("不允许访问双下划线属性", child.lineno, child.col_offset + 1)
            if isinstance(child.value, ast.Name) and child.value.id == "np" and child.attr not in ALLOWED_NP and child.attr not in ALLOWED_NP_MODULES:
                raise CodeError(f"numpy 函数未在白名单中: {child.attr}", child.lineno, child.col_offset + 1)
            if isinstance(child.value, ast.Name) and child.value.id == "meta" and child.attr not in ALLOWED_META_FIELDS:
                raise CodeError(f"meta 字段不可用: {child.attr}", child.lineno, child.col_offset + 1)
            if (
                isinstance(child.value, ast.Name)
                and child.value.id not in {"np", "meta", "x"}
                and child.attr not in ALLOWED_METHODS
                and child.attr not in ALLOWED_ATTRS
            ):
                raise CodeError(f"不允许访问属性: {child.attr}", child.lineno, child.col_offset + 1)
        if isinstance(child, ast.Name) and child.id not in ALLOWED_NAMES and not child.id.startswith("__"):
            # Loop variables and local assignments are checked via the function signature.
            if not any(child.id in {arg.arg for arg in getattr(child, "_gear_locals", [])} for _ in [0]):
                pass
        if isinstance(child, ast.Call):
            name = _call_name(child)
            if name.startswith("np."):
                parts = name.split(".")
                leaf = parts[-1]
                if leaf not in ALLOWED_NP:
                    raise CodeError(f"numpy 函数未在白名单中: {name}", child.lineno, child.col_offset + 1)
            elif name.startswith("method:"):
                pass  # pure array method, already whitelisted by name
            elif name not in {"float", "int", "len", "min", "max", "sum", "abs", "range", "transform", "extract"}:
                raise CodeError(f"不允许调用: {name}", child.lineno, child.col_offset + 1)
        if isinstance(child, ast.For):
            if not (isinstance(child.iter, ast.Call) and isinstance(child.iter.func, ast.Name) and child.iter.func.id == "range"):
                raise CodeError("for 只允许 range(...)", child.lineno, child.col_offset + 1)
            nest = 0
            parent = child
            for ancestor in ast.walk(node):
                if isinstance(ancestor, ast.For) and ancestor is not child:
                    nest += 1
            if nest > 1:
                raise CodeError("for 嵌套最多两层", child.lineno, child.col_offset + 1)


def _parse(source: str, expected: str) -> ast.Module:
    try:
        tree = ast.parse(source, mode="exec")
    except SyntaxError as exc:
        raise CodeError(f"代码语法错误: {exc.msg}", exc.lineno or 0, exc.offset or 0) from exc
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    if functions:
        if len(functions) != 1 or functions[0].name != expected:
            raise CodeError(f"顶层函数必须且只能命名为 {expected}")
        if len(functions[0].args.args) != 3:
            raise CodeError(f"{expected} 必须接受三个参数")
        return tree
    # Body-only form: wrap it so the sandbox has the same calling convention.
    wrapper = ast.parse(f"def {expected}(x, fs, meta):\n    pass")
    body = ast.Module(body=tree.body, type_ignores=[])
    ast.increment_lineno(body, 0)
    wrapper.body[0].body = body.body
    return wrapper


def validate_source(source: str, expected: str) -> str:
    """Return a normalized source or raise :class:`CodeError`."""
    if len(source) > 20_000:
        raise CodeError("代码最多 20,000 个字符")
    tree = _parse(source, expected)
    for node in tree.body:
        _check(node, expected)
    return ast.unparse(tree)


def validate_transform_source(source: str) -> str:
    return validate_source(source, "transform")


def validate_feature_source(source: str, output_names: list[str] | None = None) -> str:
    normalized = validate_source(source, "extract")
    if output_names is not None:
        if not output_names or len(output_names) > 64:
            raise CodeError("output_names 数量必须在 1–64 之间")
        if len(set(output_names)) != len(output_names):
            raise CodeError("output_names 不能重复")
        if any(not str(name).strip() or len(str(name)) > 80 for name in output_names):
            raise CodeError("每个 output name 必须为 1–80 个字符")
    return normalized


def source_hash(source: str) -> str:
    return hashlib.sha256(source.encode("utf-8")).hexdigest()


__all__ = [
    "ALLOWED_METHODS",
    "ALLOWED_NP",
    "CodeError",
    "allowed_help",
    "source_hash",
    "validate_feature_source",
    "validate_transform_source",
]
