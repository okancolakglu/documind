"""The four Streamlit pages. Each page calls the API through ``ApiClient`` only.

Rendering rule: text that comes from documents, answers, file names or API error messages is
shown with ``st.text`` or inside ``st.dataframe``, never with ``st.markdown`` or a component
that parses Markdown (``st.info`` and friends get only fixed strings written here). No page
uses ``unsafe_allow_html``.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

import streamlit as st

from documind.ui import view
from documind.ui.client import ApiClient, ApiError, ApiUnavailableError
from documind.ui.settings import get_ui_settings

MODES = ("hybrid_rerank", "hybrid", "vector")
DATASET_LABEL = {"qa_v1": "qa_v1 (25 questions)", "holdout": "holdout (15 questions)"}
SESSION_COLLECTION = "collection_id"  # the selected collection id; the only state kept


def client() -> ApiClient:
    return ApiClient(get_ui_settings())


def call[T](action: Callable[[], T]) -> T | None:
    """Run one API call; show an understandable error instead of a traceback."""
    try:
        return action()
    except ApiUnavailableError as exc:
        st.error("The DocuMind API is not reachable. Is it running?")
        st.text(str(exc))
    except ApiError as exc:
        st.error(f"The API refused the request (HTTP {exc.status}).")
        st.text(f"{exc.code}: {exc.message}")
        if exc.request_id:
            st.text(f"request id {exc.request_id}")
    return None


def pick_collection(api: ApiClient) -> dict[str, Any] | None:
    collections = call(api.list_collections)
    if collections is None:
        return None
    if not collections:
        st.info("No collection yet. Create one on the Documents page.")
        return None
    ids = [c["id"] for c in collections]
    by_id = {c["id"]: c for c in collections}
    current = st.session_state.get(SESSION_COLLECTION)
    chosen = st.selectbox(
        "Collection",
        ids,
        index=ids.index(current) if current in ids else 0,
        format_func=lambda cid: f"{by_id[cid]['name']} ({by_id[cid]['ts_config']})",
    )
    st.session_state[SESSION_COLLECTION] = chosen
    return by_id[chosen]


# ------------------------------------------------------------------ 1. documents


def documents_page() -> None:
    st.title("Documents")
    api = client()
    with st.expander("New collection"), st.form("new_collection", clear_on_submit=True):
        name = st.text_input("Name", max_chars=200)
        ts_config = st.selectbox("Text-search language", ("turkish", "english", "simple"))
        if st.form_submit_button("Create") and name.strip():
            created = call(lambda: api.create_collection(name.strip(), ts_config))
            if created:
                st.session_state[SESSION_COLLECTION] = created["id"]
                st.success("Collection created.")
    collection = pick_collection(api)
    if collection is None:
        return
    uploaded = st.file_uploader("Upload a PDF or Markdown file", type=["pdf", "md"])
    if uploaded is not None and st.button("Upload"):
        mime = uploaded.type or "application/octet-stream"
        result = call(
            lambda: api.upload(collection["id"], uploaded.name, uploaded.getvalue(), mime)
        )
        if result:
            st.success("Uploaded. Ingestion runs in the background.")
            st.text(f"status {result['status']}, new version: {result['new_version']}")
    document_status(collection["id"])


@st.fragment(run_every=get_ui_settings().poll_seconds)
def document_status(collection_id: str) -> None:
    """Re-runs on its own every few seconds, so PENDING / PROCESSING move without a click."""
    api = client()
    documents = call(lambda: api.list_documents(collection_id))
    if documents is None:
        return
    if not documents:
        st.caption("No documents in this collection yet.")
        return
    st.dataframe(view.document_rows(documents), hide_index=True)
    for doc in documents:
        if doc["status"] == "FAILED" or doc["status"] in view.IN_PROGRESS:
            detail = call(partial(api.get_document, doc["id"]))
            job = (detail or {}).get("latest_job")
            if job:
                st.text(
                    f"{doc['filename']}: job {job['status']}, attempt {job['attempts']}/"
                    f"{job['max_attempts']}"
                    + (f", last error: {job['last_error']}" if job.get("last_error") else "")
                )


# ------------------------------------------------------------------ 2. ask


def ask_page() -> None:
    st.title("Ask")
    api = client()
    collection = pick_collection(api)
    if collection is None:
        return
    with st.form("ask"):
        question = st.text_area("Question", max_chars=2000)
        mode = st.selectbox("Retrieval", MODES)
        # Only offered with an admin key: the API refuses a client key's bypass (403).
        bypass = (
            st.checkbox("Bypass the answer cache") if get_ui_settings().has_admin_key else False
        )
        submitted = st.form_submit_button("Ask")
    if not submitted or not question.strip():
        return
    with st.spinner("Retrieving and answering..."):
        response = call(
            lambda: api.query(collection["id"], question.strip(), mode, bypass_cache=bypass)
        )
    if response is not None:
        render_answer(response)


def render_answer(response: dict[str, Any]) -> None:
    verdict = view.verdict_view(response["guardrail_verdict"])
    show = {"answered": st.success, "refused": st.info, "blocked": st.warning}.get(
        verdict.kind, st.error
    )
    show(f"{verdict.title} ({response['guardrail_verdict']})")
    st.caption(verdict.explanation)
    st.subheader("Answer")
    st.text(response["answer"])
    if response["citations"]:
        st.subheader("Citations")
        for citation in response["citations"]:
            with st.container(border=True):
                st.text(view.citation_label(citation))
                st.text(citation["quote"])
    if response.get("dropped_citations"):
        st.caption(f"{response['dropped_citations']} citation(s) dropped: not found in source")
    if response.get("unsupported_numbers"):
        st.text("Numbers not in the cited sources: " + ", ".join(response["unsupported_numbers"]))
    st.subheader("Details")
    cols = st.columns(3)
    cols[0].metric("Cache", response["cache_status"])
    top = response.get("top_rerank_score")
    cols[1].metric("Top rerank score", "—" if top is None else f"{top:.3f}")
    cols[2].metric("LLM called", "yes" if response["llm_called"] else "no")
    st.text(view.cache_line(response))
    st.dataframe(view.timing_rows(response["timings"]), hide_index=True)
    usage = response.get("usage")
    if usage:
        st.text(
            f"{usage['model']}: {usage['prompt_tokens']} prompt + "
            f"{usage['completion_tokens']} completion tokens, "
            f"cost {response.get('est_cost_usd')} USD"
        )
    if response.get("request_id"):
        st.text(f"request id {response['request_id']}")


# ------------------------------------------------------------------ 3. search (debug)


def search_page() -> None:
    st.title("Search (debug)")
    st.caption("Raw retrieval stages and scores. Disabled by the API in staging/production.")
    api = client()
    collection = pick_collection(api)
    if collection is None:
        return
    with st.form("search"):
        query = st.text_input("Query", max_chars=2000)
        mode = st.selectbox("Retrieval", MODES)
        top_k = st.number_input("Results (empty = server default)", 1, 50, value=None)
        submitted = st.form_submit_button("Search")
    if not submitted or not query.strip():
        return
    result = call(
        lambda: api.search(collection["id"], query.strip(), mode, int(top_k) if top_k else None)
    )
    if result is None:
        return
    st.subheader("Final ranking")
    st.dataframe(view.search_rows(result["results"]), hide_index=True)
    tabs = st.tabs(["vector", "lexical", "RRF fused"])
    for tab, stage in zip(tabs, ("vector", "lexical", "fused"), strict=True):
        with tab:
            st.dataframe(view.search_rows(result["stages"][stage]), hide_index=True)
    st.dataframe(view.timing_rows(result["timings_ms"]), hide_index=True)


# ------------------------------------------------------------------ 4. metrics + evaluation


def metrics_page() -> None:
    st.title("Metrics and evaluation")
    settings = get_ui_settings()
    st.subheader("Live metrics (GET /v1/metrics)")
    if not settings.has_admin_key:
        st.info("Disabled: no admin key configured (UI_ADMIN_API_KEY).")
    else:
        window = st.selectbox("Window", ("1h", "15m", "6h", "24h", "7d"))
        report = call(lambda: client().metrics(window, None))
        if report is not None:
            render_metrics(report)
    st.subheader("Last evaluation run (docs/results)")
    render_eval_report(settings.results_dir / "report.json")


def render_metrics(report: dict[str, Any]) -> None:
    latency = report["latency_ms"].get("total") or {}
    cache = report["cache"]
    cols = st.columns(4)
    cols[0].metric("Queries", report["queries"])
    p95 = latency.get("p95")
    cols[1].metric("P95 total (ms)", "—" if p95 is None else f"{p95:.0f}")
    rate = cache.get("hit_rate")
    cols[2].metric("Cache hit rate", "—" if rate is None else f"{rate:.1%}")
    cols[3].metric("Cost (USD)", report["cost"]["total_usd"])
    st.dataframe([{"stage": k} | v for k, v in report["latency_ms"].items()], hide_index=True)
    st.text(
        f"L2 shadow: {cache['shadow_would_hits']}/{cache['shadow_lookups']} would-be hits "
        "(logged, not served)"
    )
    st.dataframe([{"verdict": k, "count": v} for k, v in report["verdicts"].items()])
    for note in report.get("notes", []):
        st.text(note)


def render_eval_report(path: Path) -> None:
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        st.info("No evaluation report found.")
        st.text(str(path))
        return
    git = report.get("git", {})
    st.text(f"created {report.get('created')}, git {git.get('sha')}")
    st.write(
        "Main results rest on deterministic metrics: retrieval, rule-based abstention and "
        "citation verification."
    )
    for name, dataset in report.get("datasets", {}).items():
        st.subheader(f"Dataset {DATASET_LABEL.get(name, 'other')}")
        st.dataframe(view.retrieval_table(dataset), hide_index=True)
        st.dataframe(view.abstention_table(dataset), hide_index=True)
    st.subheader("Appendix: LLM-judge metrics")
    st.warning(
        "Appendix only. Lenient judge: faithfulness and context recall are upper bounds, "
        "not estimates (ADR-0016)."
    )
    for line in view.agreement_lines(report):
        st.text(line)
    st.dataframe(view.judge_table(report), hide_index=True)
