"""Pure ASGI middleware: request id, access log, last-resort error envelope.

This is a plain ASGI callable on purpose, not ``BaseHTTPMiddleware``. That avoids its known
costs: streaming bodies are buffered through an extra task, and contextvars set inside the
endpoint do not propagate back.
"""

from __future__ import annotations

import re
import time
import uuid

import structlog
from starlette.datastructures import MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from documind.api.errors import envelope_bytes
from documind.core.logging import get_logger

REQUEST_ID_HEADER = "X-Request-ID"
_REQUEST_ID_HEADER_BYTES = REQUEST_ID_HEADER.lower().encode("latin-1")
# Accept only short, log-safe ids. Anything else (CR/LF, quotes, very long values) is replaced,
# so a client cannot inject content into our logs or response headers.
_VALID_REQUEST_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")

access_logger = get_logger("documind.access")
error_logger = get_logger("documind.errors")


def new_request_id() -> str:
    return uuid.uuid4().hex


def resolve_request_id(raw: str | None) -> str:
    """Use the caller's id when it is valid, otherwise generate a new one."""
    if raw is not None and _VALID_REQUEST_ID.fullmatch(raw):
        return raw
    return new_request_id()


def _incoming_request_id(scope: Scope) -> str | None:
    for name, value in scope.get("headers", []):
        if name == _REQUEST_ID_HEADER_BYTES:
            # latin-1 maps every byte, so decoding cannot fail; validation happens afterwards.
            return str(value.decode("latin-1"))
    return None


class RequestContextMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        request_id = resolve_request_id(_incoming_request_id(scope))
        # Shared with request.state, so exception handlers can put it in the envelope.
        scope.setdefault("state", {})["request_id"] = request_id

        started = time.perf_counter()
        status_code = 500
        response_started = False

        async def send_with_request_id(message: Message) -> None:
            nonlocal status_code, response_started
            if message["type"] == "http.response.start":
                response_started = True
                status_code = message["status"]
                headers = MutableHeaders(scope=message)
                headers[REQUEST_ID_HEADER] = request_id
            await send(message)

        with structlog.contextvars.bound_contextvars(request_id=request_id):
            try:
                await self.app(scope, receive, send_with_request_id)
            except Exception as exc:
                # Never swallowed silently: logged with the full traceback.
                error_logger.error(
                    "unhandled_exception",
                    method=scope.get("method"),
                    path=scope.get("path"),
                    exc_info=exc,
                )
                if response_started:
                    # Headers are already on the wire; let the server abort the connection.
                    raise
                await self._send_internal_error(send_with_request_id, request_id)
            finally:
                access_logger.info(
                    "http_request",
                    method=scope.get("method"),
                    path=scope.get("path"),
                    status_code=status_code,
                    duration_ms=round((time.perf_counter() - started) * 1000, 2),
                )

    @staticmethod
    async def _send_internal_error(send: Send, request_id: str) -> None:
        body = envelope_bytes("internal_error", "Internal server error", request_id)
        await send(
            {
                "type": "http.response.start",
                "status": 500,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode("latin-1")),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})
