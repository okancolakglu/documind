"""Mapping from errors to the HTTP error envelope ``{"error": {code, message, request_id}}``."""

from __future__ import annotations

from http import HTTPStatus

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from documind.core.errors import (
    ConflictError,
    DependencyUnavailableError,
    DocuMindError,
    InvalidInputError,
    NotFoundError,
    PayloadTooLargeError,
    ProviderError,
    UnsupportedMediaTypeError,
)
from documind.schemas.errors import ErrorDetail, ErrorEnvelope

# Most specific class first; the first isinstance match wins.
_STATUS_BY_ERROR: tuple[tuple[type[DocuMindError], int], ...] = (
    (NotFoundError, 404),
    (ConflictError, 409),
    (UnsupportedMediaTypeError, 415),
    (PayloadTooLargeError, 413),
    (InvalidInputError, 422),
    (DependencyUnavailableError, 503),
    (ProviderError, 502),
)

_HTTP_CODES = {
    401: "unauthorized",
    403: "forbidden",
    404: "not_found",
    405: "method_not_allowed",
    413: "payload_too_large",
    429: "rate_limited",
}


def status_for(error: DocuMindError) -> int:
    for error_cls, status in _STATUS_BY_ERROR:
        if isinstance(error, error_cls):
            return status
    return 500


def envelope(code: str, message: str, request_id: str | None) -> ErrorEnvelope:
    return ErrorEnvelope(error=ErrorDetail(code=code, message=message, request_id=request_id))


def envelope_bytes(code: str, message: str, request_id: str | None) -> bytes:
    return envelope(code, message, request_id).model_dump_json().encode("utf-8")


def request_id_of(request: Request) -> str | None:
    value = getattr(request.state, "request_id", None)
    return value if isinstance(value, str) else None


def _json(status: int, code: str, message: str, request: Request) -> JSONResponse:
    body = envelope(code, message, request_id_of(request))
    return JSONResponse(status_code=status, content=body.model_dump(mode="json"))


async def _documind_error(request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, DocuMindError)  # noqa: S101 - narrowed by registration
    return _json(status_for(exc), exc.code, exc.message, request)


async def _validation_error(request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, RequestValidationError)  # noqa: S101 - narrowed by registration
    errors = exc.errors()
    first = errors[0] if errors else {}
    location = ".".join(str(part) for part in first.get("loc", ()))
    detail = first.get("msg", "invalid request")
    message = f"{location}: {detail}" if location else str(detail)
    return _json(422, "validation_error", message, request)


async def _http_error(request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, StarletteHTTPException)  # noqa: S101 - narrowed by registration
    code = _HTTP_CODES.get(exc.status_code, "http_error")
    message = str(exc.detail) if exc.detail else HTTPStatus(exc.status_code).phrase
    response = _json(exc.status_code, code, message, request)
    if exc.headers:
        response.headers.update(exc.headers)
    return response


def register_exception_handlers(app: FastAPI) -> None:
    """Expected errors become envelopes here. Unexpected exceptions are handled by
    ``RequestContextMiddleware``, which logs them with a traceback and returns a 500 envelope."""
    app.add_exception_handler(DocuMindError, _documind_error)
    app.add_exception_handler(RequestValidationError, _validation_error)
    app.add_exception_handler(StarletteHTTPException, _http_error)
