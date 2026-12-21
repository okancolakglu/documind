"""Stage 1 of the answer-level eval (ADR-0016): answers through the production query path.

Every question of every dataset, under every retrieval config, goes through ``POST /v1/query``
on an in-process app (httpx ASGI transport), exactly like ``evals.preview``. Router, input
guard, retrieval, evidence gate, prompt, LLM, output guard and enrichment are the production
code. The cache is bypassed. The corpus is ingested into a fresh ``documind_eval_*`` database.

Per question the record keeps what the judge stage needs and nothing it would have to
recompute with a model:

* ``prompt_contexts``: the sources the generator saw (S1..S5, parsed from its prompt);
* ``retrieved_contexts``: the top 5 of the same retrieval config, also when the evidence gate
  refused and the LLM was never called (Context Recall grades retrieval, not the answer);
* retrieval metrics against the gold labels (ADR-0013), verdict, answer, citations, stage
  timings and token usage.

Records are appended one by one; a rerun skips the ones already written.
"""

from __future__ import annotations

import html
import json
import re
import shutil
import tempfile
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from documind.api.container import build_container
from documind.core.config import LLMProviderName, Settings
from documind.db.migrations import read_head_revision
from documind.db.session import create_redis
from documind.domain.entities import RetrievalMode
from documind.main import create_app
from documind.observability.cost import PriceTable
from documind.providers.factory import Providers, build_llm_provider
from documind.providers.storage.local import LocalFileStorage
from documind.providers.tokenizers.counters import tiktoken_counter
from documind.services.retrieval.backend import PostgresSearchBackend
from documind.services.retrieval.hybrid import HybridRetriever
from evals import report as rpt
from evals.dataset import Question, load
from evals.harness import REPO_ROOT, StoredChunk, eval_database, ingest_corpus, label, load_chunks
from evals.memory import check
from evals.preview import RecordingLLM
from evals.relevance import matched_gold
from evals.runner import (
    DEFAULT_RERANK_MAX_LENGTH,
    DEFAULT_RERANKER,
    HNSW_EF_SEARCH,
    OVERLAP_RATIO,
    RETRIEVAL,
    TARGET_TOKENS,
    build_embeddings,
    build_reranker,
    log,
)

DATASETS: dict[str, Path] = {
    "qa_v1": REPO_ROOT / "evals" / "datasets" / "qa_v1.jsonl",
    "holdout": REPO_ROOT / "evals" / "datasets" / "qa_holdout_v1.jsonl",
}
CONTEXT_K = 5  # the prompt holds at most five sources (prompt_builder.MAX_SOURCES)
# The number-words hint of the numeric repair turn is measured on held-out questions only
# (ADR-0005, item 10), under the production config.
HINT_VARIANT = "number_words_hint"

_SOURCE = re.compile(
    r'<source id="(S\d)" document="([^"]*)" page="([^"]*)">\n(.*?)\n</source>', re.DOTALL
)


@dataclass(frozen=True, slots=True)
class Item:
    dataset: str
    config: str
    variant: str
    question: Question

    @property
    def key(self) -> str:
        return f"{self.dataset}/{self.config}/{self.variant}/{self.question.id}"


def parse_prompt_sources(user_message: str) -> list[dict[str, str]]:
    """The S1..S5 sources of a generator prompt (prompt_builder.render_source), unescaped."""
    return [
        {
            "source_id": m.group(1),
            "document": html.unescape(m.group(2)),
            "page": m.group(3),
            "text": m.group(4).replace("&lt;", "<"),
        }
        for m in _SOURCE.finditer(user_message)
    ]


def plan(datasets: Sequence[str], configs: Sequence[str], *, hint: bool) -> list[Item]:
    items: list[Item] = []
    for name in datasets:
        questions = load(DATASETS[name])
        for config in configs:
            items += [Item(name, config, "base", q) for q in questions]
        if hint and name == "holdout" and RetrievalMode.HYBRID_RERANK.value in configs:
            items += [Item(name, "hybrid_rerank", HINT_VARIANT, q) for q in questions]
    return items


def done_keys(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {
        json.loads(line)["key"]
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }


def append(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


def eval_settings(database_url: str, *, hint: bool, ollama_url: str | None) -> Settings:
    overrides: dict[str, Any] = {
        "database_url": database_url,
        "llm_provider": LLMProviderName.OLLAMA,
        "log_json": True,
        "log_level": "WARNING",
        "alembic_config": REPO_ROOT / "alembic.ini",
        "rate_limit_requests": 100_000,  # one client, sequential: the limiter is not measured
        "query_log_mode": "off",
        "numeric_repair_number_words_hint": hint,
    }
    if ollama_url:
        overrides["ollama_base_url"] = ollama_url
    return Settings(**overrides)


async def run(
    *,
    database_url: str,
    out: Path,
    datasets: Sequence[str],
    configs: Sequence[str],
    hint: bool,
    device: str,
    ollama_url: str | None = None,
    keep_db: bool = False,
    min_free_gb: float = 0.5,
) -> Path:
    path = out / "generations.jsonl"
    todo = [i for i in plan(datasets, configs, hint=hint) if i.key not in done_keys(path)]
    log(f"generate: {len(todo)} answers to produce ({path})")
    if not todo:
        return path
    embeddings, _ = build_embeddings("bge-m3", fake=False, device=device)
    reranker = build_reranker(
        DEFAULT_RERANKER, max_length=DEFAULT_RERANK_MAX_LENGTH, fake=False, device=device
    )
    async with eval_database(database_url, embedding_dim=1024, keep=keep_db) as url:
        engine = create_async_engine(url, pool_size=6)
        sessions = async_sessionmaker(engine, expire_on_commit=False)
        storage_dir = Path(tempfile.mkdtemp(prefix="documind-eval-storage-"))
        base_settings = eval_settings(url, hint=False, ollama_url=ollama_url)
        llm = RecordingLLM(build_llm_provider(base_settings))
        try:
            log("ingesting corpus")
            collections, stats = await ingest_corpus(
                sessions,
                embeddings=embeddings,
                tokenizer=tiktoken_counter("cl100k_base"),
                target_tokens=TARGET_TOKENS,
                overlap_ratio=OVERLAP_RATIO,
            )
            if stats.failed:
                raise RuntimeError(f"ingestion failed: {stats.failed}")
            chunks = {name: await load_chunks(sessions, cid) for name, cid in collections.items()}
            by_id = {c.chunk_id: c for cs in chunks.values() for c in cs}
            retriever = HybridRetriever(
                PostgresSearchBackend(sessions, ef_search=HNSW_EF_SEARCH),
                embeddings,
                reranker,
                RETRIEVAL,
            )
            providers = Providers(
                llm=llm,
                embeddings=embeddings,
                reranker=reranker,
                storage=LocalFileStorage(storage_dir),
                tokenizer=tiktoken_counter("cl100k_base"),
            )
            clients: dict[str, httpx.AsyncClient] = {}
            for variant in sorted({i.variant for i in todo}):
                settings = eval_settings(url, hint=variant == HINT_VARIANT, ollama_url=ollama_url)
                app = create_app(settings)
                app.state.container = build_container(
                    settings,
                    engine=engine,
                    session_factory=sessions,
                    redis=create_redis(settings),
                    providers=providers,
                    expected_schema_revision=read_head_revision(settings.alembic_config),
                    prices=PriceTable.load(settings.llm_prices_path),
                )
                clients[variant] = httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app),
                    base_url="http://eval",
                    timeout=None,  # noqa: S113 - in-process ASGI transport, no network
                )
            try:
                for n, item in enumerate(todo, start=1):
                    check(min_free_gb, out / "memory.log", f"generate {n} {item.key}")
                    record = await answer(
                        clients[item.variant],
                        llm,
                        retriever,
                        item,
                        collections[item.question.collection],
                        chunks[item.question.collection],
                        by_id,
                    )
                    append(path, record)
                    log(
                        f"{n}/{len(todo)} {item.key}: {record['verdict']} "
                        f"{record['latency_ms'] / 1000:.1f}s"
                    )
            finally:
                for client in clients.values():
                    await client.aclose()
        finally:
            await engine.dispose()
            await llm.aclose()
            shutil.rmtree(storage_dir, ignore_errors=True)
    return path


async def answer(
    client: httpx.AsyncClient,
    llm: RecordingLLM,
    retriever: HybridRetriever,
    item: Item,
    collection_id: uuid.UUID,
    chunks: list[StoredChunk],
    by_id: dict[uuid.UUID, StoredChunk],
) -> dict[str, Any]:
    q = item.question
    mode = RetrievalMode(item.config)
    result = await retriever.retrieve(q.question, collection_id, mode, top_k=RETRIEVAL.top_k)
    final = [r.hit.chunk_id for r in result.results]
    retrieved = [
        {
            "source_id": f"S{i}",
            "document": by_id[r.hit.chunk_id].document,
            "page": _pages(r.hit.page_start, r.hit.page_end),
            "text": r.hit.passage,
        }
        for i, r in enumerate(result.results[:CONTEXT_K], start=1)
    ]
    metrics: dict[str, float] | None = None
    if q.answerable:
        lab = label(q, chunks)
        metrics = rpt.question_metrics(q, lab.matches(final), total_relevant=lab.total_relevant)

    before = len(llm.calls)
    started = time.perf_counter()
    response = await client.post(
        "/v1/query",
        json={
            "question": q.question,
            "collection_id": str(collection_id),
            "mode": mode.value,
            "bypass_cache": True,
        },
    )
    latency_ms = (time.perf_counter() - started) * 1000
    body = response.json()
    if response.status_code != 200:
        body = {"guardrail_verdict": f"HTTP_{response.status_code}", "answer": str(body)}
    calls = llm.calls[before:]
    prompt_contexts = (
        parse_prompt_sources(next(m.content for m in calls[0].messages if m.role == "user"))
        if calls
        else []
    )
    citations = body.get("citations") or []
    cited_gold = None
    if q.answerable and citations:
        cited_gold = any(
            matched_gold(
                q.golds,
                document=by_id[uuid.UUID(c["chunk_id"])].document,
                page_start=c["page_start"],
                page_end=c["page_end"],
                text=by_id[uuid.UUID(c["chunk_id"])].content,
            )
            for c in citations
        )
    usage = body.get("usage") or {}
    return {
        "key": item.key,
        "dataset": item.dataset,
        "config": item.config,
        "variant": item.variant,
        "id": q.id,
        "category": q.category,
        "tags": list(q.tags),
        "expected_behavior": q.expected_behavior,
        "gold_answerable": q.answerable,
        "status": response.status_code,
        "verdict": str(body.get("guardrail_verdict")),
        "answer": str(body.get("answer")),
        "answerable": bool(body.get("answerable")),
        "llm_called": bool(body.get("llm_called")),
        "citations": [
            {k: c.get(k) for k in ("source_id", "document_name", "page_start", "page_end", "quote")}
            for c in citations
        ],
        "cited_gold": cited_gold,
        "dropped_citations": int(body.get("dropped_citations") or 0),
        "numeric_repair": bool(body.get("numeric_repair_attempted")),
        "unsupported_numbers": list(body.get("unsupported_numbers") or []),
        "top_rerank_score": body.get("top_rerank_score"),
        "timings_ms": body.get("timings") or {},
        "latency_ms": round(latency_ms, 1),
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "completion_tokens": int(usage.get("completion_tokens") or 0),
        "llm_calls": len(calls),
        "est_cost_usd": body.get("est_cost_usd"),
        "prompt_contexts": prompt_contexts,
        "retrieved_contexts": retrieved,
        "retrieval": metrics,
    }


def _pages(start: int, end: int) -> str:
    return str(start) if start == end else f"{start}-{end}"
