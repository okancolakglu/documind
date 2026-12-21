"""Streamlit UI against a fake HTTP API (respx): no real API, no LLM."""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx
from streamlit.testing.v1 import AppTest

from documind.ui import view
from documind.ui.settings import get_ui_settings

API = "http://api.test"
COLLECTION = {
    "id": "6f1c1c1e-0000-4000-8000-000000000001",
    "name": "mevzuat",
    "ts_config": "turkish",
    "corpus_version": 3,
    "structural_markers": [],
    "created_at": "2026-12-21T00:00:00Z",
}
SECRET = "sk-ui-test-key-never-shown"


@pytest.fixture(autouse=True)
def ui_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("UI_API_URL", API)
    monkeypatch.setenv("UI_API_KEY", SECRET)
    monkeypatch.delenv("UI_ADMIN_API_KEY", raising=False)
    get_ui_settings.cache_clear()
    yield
    get_ui_settings.cache_clear()


def _answer(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "answer": "Bir saat.",
        "answerable": True,
        "citations": [
            {
                "source_id": "S1",
                "chunk_id": "6f1c1c1e-0000-4000-8000-0000000000c1",
                "document_id": "6f1c1c1e-0000-4000-8000-0000000000d1",
                "document_name": "is_kanunu_4857.pdf",
                "page_start": 33,
                "page_end": 33,
                "section_path": "Madde 68",
                "quote": "Yedibuçuk saatten fazla süreli işlerde bir saat",
            }
        ],
        "cache_status": "MISS",
        "cache_similarity": None,
        "guardrail_verdict": "PASSED",
        "guard_decision": "pass",
        "retrieval_mode": "hybrid_rerank",
        "top_rerank_score": 0.93,
        "dropped_citations": 0,
        "unsupported_numbers": [],
        "numeric_repair_attempted": False,
        "llm_called": True,
        "timings": {"embed": 11.0, "retrieve": 20.0, "rerank": 110.0, "llm": 2100.0},
        "usage": {
            "model": "qwen3.5:4b",
            "prompt_tokens": 2000,
            "completion_tokens": 50,
            "total_tokens": 2050,
        },
        "est_cost_usd": "0",
        "request_id": "req-1",
    }
    return base | overrides


def _ask_app() -> None:
    from documind.ui import pages

    pages.ask_page()


def _metrics_app() -> None:
    from documind.ui import pages

    pages.metrics_page()


def _ask(answer: dict[str, Any] | Exception) -> tuple[AppTest, respx.Route]:
    respx.get(f"{API}/v1/collections").respond(json={"items": [COLLECTION], "next_cursor": None})
    route = respx.post(f"{API}/v1/query")
    if isinstance(answer, Exception):
        route.side_effect = answer
    else:
        route.respond(json=answer)
    at = AppTest.from_function(_ask_app, default_timeout=10).run()
    at.text_area[0].input("Ara dinlenmesi ne kadar?")
    at.button[0].click()
    return at.run(), route


def _texts(at: AppTest) -> list[str]:
    return [t.value for t in at.text]


def _markup(at: AppTest) -> str:
    """Everything rendered through a Markdown-parsing element."""
    parts = [m.value for m in at.markdown] + [c.value for c in at.caption]
    for kind in ("info", "success", "warning", "error"):
        parts += [e.value for e in getattr(at, kind)]
    return "\n".join(str(p) for p in parts)


@respx.mock
def test_an_answer_shows_server_side_citations() -> None:
    at, route = _ask(_answer())
    assert not at.exception
    assert [s.value for s in at.success] == ["Answered (PASSED)"]
    texts = _texts(at)
    assert "S1 · is_kanunu_4857.pdf · p. 33 · Madde 68" in texts
    assert "Yedibuçuk saatten fazla süreli işlerde bir saat" in texts
    assert route.calls.last.request.headers["X-API-Key"] == SECRET


@respx.mock
def test_a_refusal_is_its_own_state_not_an_error() -> None:
    at, _ = _ask(
        _answer(
            answer="Bu bilgi yüklenen belgelerde bulunmuyor.",
            answerable=False,
            citations=[],
            guardrail_verdict="NOT_ANSWERABLE",
        )
    )
    assert not at.exception
    assert not at.error
    assert [i.value for i in at.info] == [
        "Refused: the sources do not answer this (NOT_ANSWERABLE)"
    ]
    assert "Bu bilgi yüklenen belgelerde bulunmuyor." in _texts(at)


@respx.mock
def test_document_text_is_never_rendered_as_html_or_markdown() -> None:
    hostile = '<img src=x onerror="alert(1)"> **bold** ![beacon](http://evil.example/p.png)'
    cited = _answer()["citations"][0] | {"quote": hostile, "document_name": "<b>x</b>.pdf"}
    at, _ = _ask(_answer(answer=hostile, citations=[cited]))
    assert not at.exception
    assert hostile in _texts(at)  # shown verbatim, as plain text
    markup = _markup(at)
    for needle in ("<img", "evil.example", "<b>"):
        assert needle not in markup


def test_no_ui_module_allows_html() -> None:
    ui_dir = Path(__file__).parents[2] / "src" / "documind" / "ui"
    for path in ui_dir.glob("*.py"):
        source = path.read_text(encoding="utf-8")
        assert not re.search(r"unsafe_allow_html\s*=|st\.html\(|components\.html", source), path


@respx.mock
def test_an_unreachable_api_gives_an_understandable_error() -> None:
    at, _ = _ask(httpx.ConnectError("connection refused"))
    assert not at.exception
    assert [e.value for e in at.error] == ["The DocuMind API is not reachable. Is it running?"]


@respx.mock
def test_an_api_error_envelope_is_shown_as_text() -> None:
    respx.get(f"{API}/v1/collections").respond(
        429,
        json={"error": {"code": "rate_limited", "message": "slow down", "request_id": "r9"}},
    )
    at = AppTest.from_function(_ask_app, default_timeout=10).run()
    assert not at.exception
    assert [e.value for e in at.error] == ["The API refused the request (HTTP 429)."]
    assert "rate_limited: slow down" in _texts(at)


@respx.mock
def test_the_key_stays_out_of_session_state_and_the_page() -> None:
    at, _ = _ask(_answer())
    state = repr(at.session_state)  # shows every key and value
    assert "collection_id" in state
    assert SECRET not in state
    assert SECRET not in "\n".join(_texts(at)) + _markup(at)


@respx.mock(assert_all_called=False)
def test_metrics_are_disabled_without_an_admin_key(tmp_path: Path) -> None:
    metrics = respx.get(f"{API}/v1/metrics")
    at = AppTest.from_function(_metrics_app, default_timeout=10).run()
    assert not at.exception
    assert "Disabled: no admin key configured (UI_ADMIN_API_KEY)." in [i.value for i in at.info]
    assert not metrics.called


def test_view_labels_and_verdicts() -> None:
    cite = {"source_id": "S2", "document_name": None, "page_start": 3, "page_end": 4}
    assert view.citation_label(cite) == "S2 · unknown document · pp. 3-4"
    assert view.verdict_view("NO_EVIDENCE").kind == "refused"
    assert view.verdict_view("BLOCKED_INPUT").kind == "blocked"
    assert view.verdict_view("SOMETHING_NEW").kind == "error"


def test_every_page_is_reachable_and_the_default_opens_at_the_root() -> None:
    from documind.ui.app import PAGES

    defaults = [p for p in PAGES if p.default]
    assert len(defaults) == 1
    assert defaults[0].url_path is None  # served at "/"; a url_path there is a dead link
    paths = [p.url_path for p in PAGES if not p.default]
    assert all(paths)
    assert len(set(paths)) == len(paths)


@respx.mock
def test_the_app_opens_on_the_documents_page() -> None:
    respx.get(f"{API}/v1/collections").respond(json={"items": [COLLECTION], "next_cursor": None})
    respx.get(f"{API}/v1/collections/{COLLECTION['id']}/documents").respond(
        json={"items": [], "next_cursor": None}
    )
    app = Path(__file__).parents[2] / "src" / "documind" / "ui" / "app.py"
    at = AppTest.from_file(str(app), default_timeout=10).run()
    assert not at.exception
    assert [t.value for t in at.title] == ["Documents"]


@respx.mock
def test_the_bypass_option_needs_the_admin_key(monkeypatch: pytest.MonkeyPatch) -> None:
    at, _ = _ask(_answer())
    assert not at.checkbox  # no admin key: not offered
    monkeypatch.setenv("UI_ADMIN_API_KEY", "admin-key")
    get_ui_settings.cache_clear()
    respx.get(f"{API}/v1/collections").respond(json={"items": [COLLECTION], "next_cursor": None})
    route = respx.post(f"{API}/v1/query").respond(json=_answer(cache_status="BYPASS"))
    at = AppTest.from_function(_ask_app, default_timeout=10).run()
    at.text_area[0].input("Ara dinlenmesi ne kadar?")
    at.checkbox[0].check()
    at.button[0].click()
    at.run()
    assert not at.exception
    sent = route.calls.last.request
    assert sent.headers["X-API-Key"] == "admin-key"
    assert b'"bypass_cache":true' in sent.content.replace(b" ", b"")
