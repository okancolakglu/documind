"""Web frontend proxy against a fake API: no real API, no network."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

import httpx
import pytest
from pydantic import SecretStr
from starlette.testclient import TestClient

from documind.web import evaluation
from documind.web.app import MAX_JSON_BYTES, STATIC_DIR, create_app
from documind.web.settings import WebSettings

KEY = "client-key-never-shown"
ADMIN = "admin-key-never-shown"
ID = "6f1c1c1e-0000-4000-8000-000000000001"
UI = {"X-DocuMind-UI": "1"}
RESULTS = Path(__file__).parents[2] / "docs" / "results" / "phase6" / "full"
type Handler = Callable[[httpx.Request], httpx.Response]


class Api:
    """Records what reached the API and answers with ``handler``."""

    def __init__(self, handler: Handler | None = None) -> None:
        self.requests: list[httpx.Request] = []
        self._handler = handler or (lambda _: httpx.Response(200, json={"items": []}))

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        await request.aread()
        self.requests.append(request)
        return self._handler(request)


@contextmanager
def web(api: Api, *, admin: str = ADMIN, max_upload_mb: int = 50) -> Iterator[TestClient]:
    settings = WebSettings(
        api_url="http://api.test",
        api_key=SecretStr(KEY),
        admin_api_key=SecretStr(admin),
        results_dir=RESULTS,
        allowed_hosts="localhost",
        max_upload_mb=max_upload_mb,
    )
    app = create_app(settings, transport=httpx.MockTransport(api))
    with TestClient(app, base_url="http://localhost") as client:
        yield client


@pytest.mark.parametrize(
    ("method", "path", "upstream"),
    [
        ("GET", "/api/v1/collections", "/v1/collections"),
        ("GET", f"/api/v1/collections/{ID}/documents", f"/v1/collections/{ID}/documents"),
        ("GET", f"/api/v1/documents/{ID}", f"/v1/documents/{ID}"),
        ("POST", "/api/v1/collections", "/v1/collections"),
        ("POST", "/api/v1/query", "/v1/query"),
        ("POST", "/api/v1/search", "/v1/search"),
    ],
)
def test_client_routes_use_the_client_key(method: str, path: str, upstream: str) -> None:
    api = Api()
    with web(api) as client:
        response = client.request(method, path, headers=UI, json={} if method == "POST" else None)
    assert response.status_code == 200
    assert api.requests[0].url.path == upstream
    assert api.requests[0].headers["X-API-Key"] == KEY


def test_metrics_uses_the_admin_key_and_checks_the_window() -> None:
    api = Api()
    with web(api) as client:
        assert client.get("/api/v1/metrics?window=24h&collection_id=x").status_code == 200
        assert client.get("/api/v1/metrics?window=1y").status_code == 400
    assert len(api.requests) == 1
    assert api.requests[0].headers["X-API-Key"] == ADMIN
    assert dict(api.requests[0].url.params) == {"window": "24h"}


def test_metrics_without_an_admin_key_never_falls_back_to_the_client_key() -> None:
    api = Api()
    with web(api, admin="") as client:
        client.get("/api/v1/metrics")
    assert "X-API-Key" not in api.requests[0].headers


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("DELETE", f"/api/v1/documents/{ID}"),
        ("GET", "/api/ready"),
        ("GET", "/api/openapi.json"),
        ("GET", "/api/v1/documents/not-a-uuid"),
        ("GET", "/api/v1/collections/..%2f..%2fready/documents"),
        ("PUT", "/api/v1/collections"),
    ],
)
def test_other_calls_never_reach_the_api(method: str, path: str) -> None:
    api = Api()
    with web(api) as client:
        assert client.request(method, path, headers=UI).status_code in {404, 405}
    assert api.requests == []


def test_query_drops_fields_the_ui_may_not_set() -> None:
    api = Api()
    body = {"collection_id": ID, "question": "Soru?", "mode": "hybrid"}
    with web(api) as client:
        client.post("/api/v1/query", headers=UI, json=body | {"bypass_cache": True, "x": 1})
    assert json.loads(api.requests[0].content) == body


def test_the_caller_cannot_choose_the_key() -> None:
    api = Api()
    with web(api) as client:
        client.get("/api/v1/collections", headers={"X-API-Key": "chosen", "Cookie": "a=b"})
    assert api.requests[0].headers["X-API-Key"] == KEY
    assert "Cookie" not in api.requests[0].headers


@pytest.mark.parametrize(
    "path", ["/api/v1/collections", f"/api/v1/collections/{ID}/documents", "/api/v1/query"]
)
def test_posts_need_the_ui_header(path: str) -> None:
    api = Api()
    with web(api) as client:
        assert client.post(path, json={}).status_code == 403
        preflight = client.options(path, headers={"Origin": "http://evil.test"})
    assert "access-control-allow-origin" not in preflight.headers
    assert api.requests == []


def test_unknown_host_is_rejected() -> None:
    api = Api()
    with web(api) as client:
        response = client.get("/api/v1/collections", headers={"Host": "evil.test"})
    assert response.status_code == 400
    assert api.requests == []


@pytest.mark.parametrize("content", [b"not json", b"[1]", b"\xff"])
def test_bad_bodies_are_refused(content: bytes) -> None:
    api = Api()
    with web(api) as client:
        assert client.post("/api/v1/query", headers=UI, content=content).status_code == 400
        big = b'"' + b"a" * MAX_JSON_BYTES + b'"'
        assert client.post("/api/v1/query", headers=UI, content=big).status_code == 413
    assert api.requests == []


def test_upload_is_streamed_through_unchanged() -> None:
    api = Api(lambda _: httpx.Response(202, json={"document_id": ID, "status": "PENDING"}))
    path = f"/api/v1/collections/{ID}/documents"
    with web(api) as client:
        response = client.post(path, headers=UI, files={"file": ("a.md", b"# Merhaba")})
    assert response.status_code == 202
    sent = api.requests[0]
    assert b'filename="a.md"' in sent.content
    assert b"# Merhaba" in sent.content
    assert sent.headers["Content-Length"] == str(len(sent.content))
    assert "Transfer-Encoding" not in sent.headers


def test_upload_limits() -> None:
    api = Api()
    path = f"/api/v1/collections/{ID}/documents"
    with web(api, max_upload_mb=1) as client:
        too_big = client.post(path, headers=UI, files={"file": ("a.pdf", b"x" * 1_200_000)})
        wrong_type = client.post(path, headers=UI, json={})
    assert (too_big.status_code, wrong_type.status_code) == (413, 415)
    assert api.requests == []


def test_api_errors_and_retry_after_pass_through() -> None:
    envelope = {"error": {"code": "rate_limited", "message": "slow down", "request_id": "r1"}}
    api = Api(lambda _: httpx.Response(429, json=envelope, headers={"Retry-After": "7"}))
    with web(api) as client:
        response = client.get("/api/v1/collections")
    assert response.status_code == 429
    assert response.headers["Retry-After"] == "7"
    assert response.json() == envelope


def _raise(error: Exception) -> Handler:
    def handler(_: httpx.Request) -> httpx.Response:
        raise error

    return handler


@pytest.mark.parametrize(
    ("handler", "status", "code"),
    [
        (_raise(httpx.ConnectError("http://api.test refused")), 502, "api_unreachable"),
        (_raise(httpx.ReadTimeout("slow")), 504, "api_timeout"),
        (lambda _: httpx.Response(500, text="<html>trace</html>"), 502, "bad_api_response"),
    ],
)
def test_transport_failures_use_the_error_envelope(
    handler: Handler, status: int, code: str
) -> None:
    with web(Api(handler)) as client:
        response = client.get("/api/v1/collections")
    assert response.status_code == status
    assert response.json()["error"]["code"] == code
    assert "api.test" not in response.text
    assert "trace" not in response.text


def test_no_response_contains_a_key_and_all_carry_the_security_headers() -> None:
    paths = ["/", "/healthz", "/api/config", "/api/evaluation", "/api/v1/collections"]
    paths += [f"/static/{p.name}" for p in STATIC_DIR.iterdir()]
    with web(Api()) as client:
        for path in paths:
            response = client.get(path)
            assert response.status_code == 200, path
            assert KEY not in response.text
            assert ADMIN not in response.text
            policy = response.headers["Content-Security-Policy"]
            assert "script-src 'self';" in policy
            assert "unsafe" not in policy
            assert response.headers["X-Content-Type-Options"] == "nosniff"


def test_scripts_are_served_as_javascript() -> None:
    with web(Api()) as client:
        content_type = client.get("/static/app.js").headers["Content-Type"]
    assert content_type.startswith("text/javascript")


def test_scripts_have_no_html_sinks_and_the_page_fits_the_policy() -> None:
    sinks = re.compile(r"innerHTML|outerHTML|insertAdjacentHTML|document\.write|\beval\(|srcdoc")
    for script in STATIC_DIR.glob("*.js"):
        assert not sinks.search(script.read_text(encoding="utf-8")), script.name
    page = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    assert not re.search(r"\sstyle=|\son\w+=|<style", page)
    assert re.findall(r"<script[^>]*>", page) == ['<script type="module" src="/static/app.js">']


def test_evaluation_shows_the_frozen_numbers() -> None:
    with web(Api()) as client:
        body = client.get("/api/evaluation").json()
    assert body["datasets"]["qa_v1"]["hit5"]["hybrid_rerank"]["mean"] == 1.0
    assert body["datasets"]["holdout"]["hit5"]["hybrid_rerank"]["mean"] == 0.75
    assert (body["judge"]["caught"], body["judge"]["human_against"]) == (0, 6)


def test_evaluation_missing_or_malformed(tmp_path: Path) -> None:
    assert evaluation.load(tmp_path) is None
    (tmp_path / "report.json").write_text("{}", encoding="utf-8")
    assert evaluation.load(tmp_path) is None
