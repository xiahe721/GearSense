"""Domain errors that still render as ordinary HTTP errors.

``DomainError`` subclasses ``HTTPException`` so responses keep the existing
``{"detail": message}`` body. The extra ``code`` gives callers (the UI, and
later assistant tools) a stable handle on the kind of failure instead of
matching message text.
"""

from __future__ import annotations

from fastapi import HTTPException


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