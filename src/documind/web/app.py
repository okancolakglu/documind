"""Web frontend process: ``uvicorn documind.web.app:create_app --factory`` (ADR-0017).

It serves the static page and forwards a fixed list of calls to the API, adding the API key on
the server. The browser never sees a key and cannot reach any other API route.
"""

from __future__ import annotations

import json
import mimetypes
from collections.abc import AsyncIterator, Iterable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
from starlette.applications import Starlette
from starlette.datastructures import MutableHeaders
from starlette.middleware import Middleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.requests import ClientDisconnect, Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from documind.web import evaluation
from documind.web.settings import WebSettings

STATIC_DIR = Path(__file__).parent / "static"
API_KEY_HEADER = "X-API-Key"
# Another site cannot add this header without a CORS preflight, and none is ever approved.
UI_HEADER = "X-DocuMind-UI"
MAX_JSON_BYTES = 128 * 1024
MULTIPART_OVERHEAD_BYTES = 64 * 1024
# On Windows the registry can map .js to text/plain, which browsers refuse as a module.
mimetypes.add_type("text/javascript", ".js")
WINDOWS = frozenset({"1h", "24h", "7d"})

SECURITY_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'none'; script-src 'self'; connect-src 'self'; img-src 'self' data:; "
        "style-src 'self' https://fonts.googleapis.com; font-src https://fonts.gstatic.com; "
        "base-uri 'none'; form-action 'self'; frame-ancestors 'none'"
    ),
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
}


class SecurityHeadersMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self._app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return
        cache = "no-store" if scope["path"].startswith("/api/") else "no-cache"

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                headers.update(SECURITY_HEADERS)
                headers["Cache-Control"] = cache
            await send(message)

        await self._app(scope, receive, send_with_headers)


class ProxyError(Exception):
    """A request refused here, reported in the API's own error envelope."""

    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


async def _proxy_error(_: Request, exc: Exception) -> Response:
    assert isinstance(exc, ProxyError)  # noqa: S101 - registered for this type only
    error = {"code": exc.code, "message": exc.message, "request_id": None}
    return JSONResponse({"error": error}, status_code=exc.status)


def _settings(request: Request) -> WebSettings:
    settings: WebSettings = request.app.state.settings
    return settings


async def _forward(
    request: Request, method: str, path: str, *, admin: bool = False, **kwargs: Any
) -> Response:
    settings = _settings(request)
    client: httpx.AsyncClient = request.app.state.client
    key = (settings.admin_api_key if admin else settings.api_key).get_secret_value().strip()
    headers = {**kwargs.pop("headers", {}), **({API_KEY_HEADER: key} if key else {})}
    try:
        upstream = await client.request(method, path, headers=headers, **kwargs)
    except httpx.TimeoutException as exc:
        raise ProxyError(504, "api_timeout", "the API did not answer in time") from exc
    except httpx.TransportError as exc:
        raise ProxyError(502, "api_unreachable", "the API is not reachable") from exc
    try:
        payload = upstream.json()
    except ValueError as exc:
        raise ProxyError(502, "bad_api_response", "the API sent an unreadable response") from exc
    retry = upstream.headers.get("Retry-After")
    return JSONResponse(
        payload,
        status_code=upstream.status_code,
        headers={"Retry-After": retry} if retry else None,
    )


def _require_ui(request: Request) -> None:
    if request.headers.get(UI_HEADER) != "1":
        raise ProxyError(403, "forbidden", f"missing {UI_HEADER} header")


async def _json_fields(request: Request, allowed: Iterable[str]) -> dict[str, Any]:
    """The allowed fields of a JSON object body; anything else is dropped, not forwarded."""
    _require_ui(request)
    raw = bytearray()
    async for chunk in request.stream():
        raw += chunk
        if len(raw) > MAX_JSON_BYTES:
            raise ProxyError(413, "payload_too_large", "request body is too large")
    try:
        body = json.loads(raw)
    except ValueError as exc:
        raise ProxyError(400, "bad_request", "body is not valid JSON") from exc
    if not isinstance(body, dict):
        raise ProxyError(400, "bad_request", "body must be a JSON object")
    return {k: body[k] for k in allowed if k in body}


async def index(_: Request) -> Response:
    return FileResponse(STATIC_DIR / "index.html")


async def healthz(_: Request) -> Response:
    return JSONResponse({"status": "ok"})


async def config(request: Request) -> Response:
    s = _settings(request)
    return JSONResponse(
        {
            "evidence_threshold": s.evidence_threshold,
            "max_upload_mb": s.max_upload_mb,
            "poll_seconds": s.poll_seconds,
        }
    )


def evaluation_report(request: Request) -> Response:
    summary = evaluation.load(_settings(request).results_dir)
    if summary is None:
        raise ProxyError(404, "evaluation_unavailable", "no evaluation report found")
    return JSONResponse(summary)


async def list_collections(request: Request) -> Response:
    return await _forward(request, "GET", "/v1/collections", params={"limit": 200})


async def create_collection(request: Request) -> Response:
    body = await _json_fields(request, ("name", "ts_config"))
    return await _forward(request, "POST", "/v1/collections", json=body)


async def list_documents(request: Request) -> Response:
    path = f"/v1/collections/{request.path_params['collection_id']}/documents"
    return await _forward(request, "GET", path, params={"limit": 200})


async def upload_document(request: Request) -> Response:
    """Streams the multipart body through; the API validates the file itself."""
    _require_ui(request)
    content_type = request.headers.get("Content-Type", "")
    if not content_type.startswith("multipart/form-data"):
        raise ProxyError(415, "unsupported_media_type", "expected multipart/form-data")
    length = request.headers.get("Content-Length", "")
    if not length.isdecimal():
        raise ProxyError(411, "length_required", "Content-Length is required")
    if int(length) > _settings(request).max_upload_mb * 1024 * 1024 + MULTIPART_OVERHEAD_BYTES:
        raise ProxyError(413, "payload_too_large", "file is larger than the upload limit")
    path = f"/v1/collections/{request.path_params['collection_id']}/documents"
    headers = {"Content-Type": content_type, "Content-Length": length}
    try:
        return await _forward(request, "POST", path, content=request.stream(), headers=headers)
    except ClientDisconnect as exc:
        raise ProxyError(400, "upload_aborted", "the upload was interrupted") from exc


async def get_document(request: Request) -> Response:
    return await _forward(request, "GET", f"/v1/documents/{request.path_params['document_id']}")


async def query(request: Request) -> Response:
    # bypass_cache is not forwarded: it needs the admin key (ADR-0015).
    body = await _json_fields(request, ("collection_id", "question", "mode"))
    return await _forward(request, "POST", "/v1/query", json=body)


async def search(request: Request) -> Response:
    body = await _json_fields(request, ("collection_id", "query", "mode", "top_k"))
    return await _forward(request, "POST", "/v1/search", json=body)


async def metrics(request: Request) -> Response:
    window = request.query_params.get("window", "1h")
    if window not in WINDOWS:
        raise ProxyError(400, "bad_request", "window must be 1h, 24h or 7d")
    return await _forward(request, "GET", "/v1/metrics", admin=True, params={"window": window})


def create_app(
    settings: WebSettings | None = None, transport: httpx.AsyncBaseTransport | None = None
) -> Starlette:
    settings = settings or WebSettings()

    @asynccontextmanager
    async def lifespan(app: Starlette) -> AsyncIterator[None]:
        timeout = httpx.Timeout(settings.timeout_seconds, connect=settings.connect_timeout_seconds)
        async with httpx.AsyncClient(
            base_url=settings.api_url.rstrip("/"),
            timeout=timeout,
            transport=transport,
            trust_env=False,
        ) as client:
            app.state.client = client
            yield

    documents = "/api/v1/collections/{collection_id:uuid}/documents"
    app = Starlette(
        routes=[
            Route("/", index),
            Route("/healthz", healthz),
            Route("/api/config", config),
            Route("/api/evaluation", evaluation_report),
            Route("/api/v1/collections", list_collections, methods=["GET"]),
            Route("/api/v1/collections", create_collection, methods=["POST"]),
            Route(documents, list_documents, methods=["GET"]),
            Route(documents, upload_document, methods=["POST"]),
            Route("/api/v1/documents/{document_id:uuid}", get_document, methods=["GET"]),
            Route("/api/v1/query", query, methods=["POST"]),
            Route("/api/v1/search", search, methods=["POST"]),
            Route("/api/v1/metrics", metrics, methods=["GET"]),
            Mount("/static", StaticFiles(directory=STATIC_DIR)),
        ],
        middleware=[
            Middleware(SecurityHeadersMiddleware),
            Middleware(TrustedHostMiddleware, allowed_hosts=settings.host_list),
        ],
        exception_handlers={ProxyError: _proxy_error},
        lifespan=lifespan,
    )
    app.state.settings = settings
    return app
