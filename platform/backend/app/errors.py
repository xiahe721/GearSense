"""Errors shared by routes, services, and request validation.

``DomainError`` subclasses ``HTTPException`` so responses keep the existing
``{"detail": message}`` body. The extra ``code`` gives callers (the UI, and
later assistant tools) a stable handle on the kind of failure instead of
matching message text.

Request-body validation errors normally render as a list of Pydantic objects.
The installed handler turns the first one into the same string body the rest of
the API uses, with Chinese wording for the fields users actually see.
"""

from __future__ import annotations

from fastapi import HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse


class DomainError(HTTPException):
    def __init__(
        self,
        status_code: int,
        message: str,
        *,
        code: str,
        field: str | None = None,
        hint: str | None = None,
    ) -> None:
        super().__init__(status_code=status_code, detail=message)
        self.code = code
        self.field = field
        self.hint = hint


FIELD_MESSAGES = {
    "task_type": "任务类型必须是 single（单标签）或 multilabel（复合故障）",
    "preprocessing": "预处理方式必须是 dataset_default、zscore 或 detrend_zscore",
    "split_strategy": "切分策略必须是 file_temporal、random_grouped 或 file_disjoint",
    "dataset_version_id": "请选择数据集版本",
    "model_id": "请选择模型",
    "role": "角色必须是 admin、researcher 或 viewer",
}


def message_for_validation(error: RequestValidationError | Exception) -> tuple[str, str | None]:
    """First validation error as ``(chinese message, field)``."""
    errors = getattr(error, "errors", lambda: [])()
    if not errors:
        return "请求参数无效", None
    first = errors[0]
    location = [part for part in first.get("loc", []) if part != "body"]
    field = str(location[-1]) if location else None
    if field in FIELD_MESSAGES:
        return FIELD_MESSAGES[field], field
    if first.get("type") == "missing":
        return f"{field} 为必填项" if field else "缺少必填参数", field
    return f"{field}: {first.get('msg')}" if field else first.get("msg", "请求参数无效"), field


async def request_validation_handler(_: Request, exc: RequestValidationError) -> JSONResponse:
    message, field = message_for_validation(exc)
    return JSONResponse(
        status_code=422,
        content={"detail": message, "code": "VALIDATION_ERROR", "field": field, "step": None},
    )


async def domain_error_handler(_: Request, exc: DomainError) -> JSONResponse:
    content = {"detail": exc.detail, "code": exc.code, "field": exc.field, "step": None}
    # The hint is written for the caller (the wizard or the assistant), not for
    # the end user's prose; include it when a service provides one.
    hint = getattr(exc, "hint", None)
    if hint:
        content["hint"] = hint
    return JSONResponse(status_code=exc.status_code, content=content)


def install(app) -> None:
    """Register the error handlers this API renders with."""
    app.add_exception_handler(DomainError, domain_error_handler)
    app.add_exception_handler(RequestValidationError, request_validation_handler)