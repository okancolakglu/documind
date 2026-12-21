"""Retrieval evaluation: ablation A/B/C, lexical any/all, candidate recall, reranker matrix.

    uv run python -m evals.runner --stage retrieval --configs vector,hybrid,hybrid_rerank
    uv run python -m evals.runner --stage retrieval --lexical-match any,all --rerank-matrix
    uv run python -m evals.runner --stage retrieval --fake      # wiring check, no models

Every run ingests the frozen corpus into a fresh database ``documind_eval_<ts>`` on the
configured Postgres server and drops it at the end, also on failure (``--keep-db`` keeps it).
There is no answer cache. Embeddings come from a disk cache whose key covers model, revision
and settings (``evals/embedding_cache.py``), so a rerun gives identical vectors and identical
results. Reports go to ``evals/reports/<timestamp>/{report.json,summary.md}``.

Paid APIs are never called: real runs use local sentence-transformers models pinned to a
commit; ``--fake`` uses the deterministic fake providers.
"""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import sys
import time
import uuid
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import anyio
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from documind.core.config import get_settings
from documind.core.logging import configure_logging
from documind.domain.entities import ChunkHit, RetrievalMode
from documind.domain.ports import EmbeddingProvider, Reranker
from documind.providers.embeddings.fake import FakeEmbeddingProvider
from documind.providers.reranker.fake import FakeReranker
from documind.providers.tokenizers.counters import tiktoken_counter
from documind.services.retrieval.backend import PostgresSearchBackend
from documind.services.retrieval.fusion import reciprocal_rank_fusion
from documind.services.retrieval.hybrid import (
    HybridRetriever,
    RetrievalResult,
    RetrievalSettings,
    sigmoid,
)
from evals import report as rpt
from evals.corpus import DATASET_PATH
from evals.dataset import Question, content_sha256, load
from evals.embedding_cache import CachedEmbeddings, EmbeddingFingerprint, EmbeddingStore
from evals.harness import Labels, StoredChunk, eval_database, ingest_corpus, label, load_chunks
from evals.metrics.retrieval import first_relevant_rank

EVALS_DIR = Path(__file__).resolve().parent
REPORTS_DIR = EVALS_DIR / "reports"
CACHE_PATH = EVALS_DIR / ".cache" / "embeddings.sqlite"
# fp16 vectors differ from the CPU float32 ones in the last digits: never mix them in one cache.
CUDA_CACHE_PATH = EVALS_DIR / ".cache" / "embeddings.cuda-fp16.sqlite"


@dataclass(frozen=True, slots=True)
class ModelSpec:
    model: str
    revision: str
    trust_remote_code: bool = False


@dataclass(frozen=True, slots=True)
class EmbeddingSpec:
    model: str
    revision: str
    dim: int
    max_seq_length: int
    batch_size: int


EMBEDDINGS: dict[str, EmbeddingSpec] = {
    # The production model (nightly / dispatch tier, ADR-0008).
    "bge-m3": EmbeddingSpec(
        "BAAI/bge-m3", "5617a9f61b028005a4858fdac845db406aefb181", 1024, 1024, 16
    ),
    # PR-gate tier: 118M parameters, multilingual, fast on a CI runner. 128 = the length it was
    # trained with; it is a regression detector for the pipeline, not a quality claim.
    "minilm": EmbeddingSpec(
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        "e8f8c211226b894fcb81acc59f3b34ba3efd5f42",
        384,
        128,
        32,
    ),
}
DEFAULT_EMBEDDING = "bge-m3"
RERANKERS: dict[str, ModelSpec] = {
    "bge-reranker-v2-m3": ModelSpec(
        "BAAI/bge-reranker-v2-m3", "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"
    ),
    "mmarco-mMiniLMv2-L12": ModelSpec(
        "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1", "1427fd652930e4ba29e8149678df786c240d8825"
    ),
    # Loads with native transformers code at this revision (model_type "gte"): no remote code.
    "gte-multilingual-reranker-base": ModelSpec(
        "Alibaba-NLP/gte-multilingual-reranker-base", "9ba3cad4568fc0c9299265c963d1eb11df23840d"
    ),
}
DEFAULT_RERANKER = "gte-multilingual-reranker-base"  # ADR-0012
DEFAULT_RERANK_MAX_LENGTH = 512
MATRIX_CANDIDATES = (20, 30)
MATRIX_MAX_LENGTHS = (256, 512)
RETRIEVAL = RetrievalSettings(
    vector_top_k=50, lexical_top_k=50, rrf_k=60, fusion_top_k=20, top_k=10
)
HNSW_EF_SEARCH = 100
TARGET_TOKENS, OVERLAP_RATIO = 450, 0.15


def log(message: str) -> None:
    print(f"[{datetime.now(UTC):%H:%M:%S}] {message}", file=sys.stderr, flush=True)


# --------------------------------------------------------------------------- providers


def build_embeddings(
    name: str, *, fake: bool, device: str = "cpu"
) -> tuple[EmbeddingProvider, EmbeddingProvider | None]:
    """(provider used by the run, uncached model for latency measurement or None)."""
    spec = EMBEDDINGS[name]
    if fake:
        return FakeEmbeddingProvider(dim=spec.dim), None
    from documind.providers.embeddings.sentence_transformers import (
        SentenceTransformerEmbeddingProvider,
    )

    model = SentenceTransformerEmbeddingProvider(
        spec.model,
        dim=spec.dim,
        batch_size=spec.batch_size,
        device=device,
        max_seq_length=spec.max_seq_length,
        revision=spec.revision,
        cuda_fp16=True,  # CPU always loads float32 (adapter); CUDA float16, checked in ADR-0012
    )
    fingerprint = EmbeddingFingerprint(
        spec.model, spec.revision, normalize=True, max_seq_length=spec.max_seq_length
    )
    store = EmbeddingStore(CACHE_PATH if device == "cpu" else CUDA_CACHE_PATH)
    return CachedEmbeddings(model, fingerprint, store), model


def build_reranker(name: str, *, max_length: int, fake: bool, device: str = "cpu") -> Reranker:
    if fake:
        return FakeReranker()
    from documind.providers.reranker.cross_encoder import CrossEncoderReranker

    spec = RERANKERS[name]
    return CrossEncoderReranker(
        spec.model,
        max_length=max_length,
        batch_size=16,
        device=device,
        concurrency=1,
        revision=spec.revision,
        trust_remote_code=spec.trust_remote_code,
        cuda_fp16=True,
    )


# --------------------------------------------------------------------------- records


@dataclass
class Record:
    """One question under one configuration."""

    qid: str
    final: list[uuid.UUID]
    fused: list[uuid.UUID]
    vector: list[uuid.UUID]
    lexical: list[uuid.UUID]
    timings_ms: dict[str, float]
    top_rerank: float | None
    candidates: list[ChunkHit]


def to_record(qid: str, result: RetrievalResult, cfg: RetrievalSettings) -> Record:
    """``fused`` / ``candidates`` are the *unlimited* fusion of the two lists, with the
    retriever's own k and weights: the first ``fusion_top_k`` equal ``result.fused``, and the
    rest let the candidate-recall table and the reranker matrix look past the production cut."""
    top = result.results[0].rerank_score if result.results else None
    full = reciprocal_rank_fusion(
        {"vector": result.vector_hits, "lexical": result.lexical_hits},
        k=cfg.rrf_k,
        weights={"lexical": cfg.lexical_weight},
    )
    return Record(
        qid=qid,
        final=[r.hit.chunk_id for r in result.results],
        fused=[c.hit.chunk_id for c in full],
        vector=[h.chunk_id for h in result.vector_hits],
        lexical=[h.chunk_id for h in result.lexical_hits],
        timings_ms=result.timings_ms,
        top_rerank=top,
        candidates=[c.hit for c in full],
    )


# --------------------------------------------------------------------------- the run


async def run_configs(
    retriever: HybridRetriever,
    questions: Sequence[Question],
    collections: dict[str, uuid.UUID],
    query_vectors: dict[str, list[float]],
    configs: Sequence[str],
    cfg: RetrievalSettings,
) -> dict[str, dict[str, Record]]:
    out: dict[str, dict[str, Record]] = {}
    for config in configs:
        mode = RetrievalMode(config)
        out[config] = {}
        for q in questions:
            result = await retriever.retrieve(
                q.question,
                collections[q.collection],
                mode,
                query_embedding=query_vectors[q.id],
                top_k=RETRIEVAL.top_k,
            )
            out[config][q.id] = to_record(q.id, result, cfg)
    return out


async def rerank_matrix(
    questions: Sequence[Question],
    candidates: dict[str, list[ChunkHit]],
    labels: dict[str, Labels],
    *,
    names: Sequence[str],
    fake: bool,
    device: str = "cpu",
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for name in names:
        for max_length in MATRIX_MAX_LENGTHS:
            log(f"rerank matrix: {name} max_length={max_length}")
            loaded = time.perf_counter()
            reranker = build_reranker(name, max_length=max_length, fake=fake, device=device)
            load_s = time.perf_counter() - loaded
            await reranker.rerank(
                "warm up", [h.passage for h in next(iter(candidates.values()))[:4]]
            )
            for n in MATRIX_CANDIDATES:
                latencies: list[float] = []
                per_q: dict[str, dict[str, float]] = {}
                top: dict[str, float] = {}
                for q in questions:
                    pool = candidates[q.id][:n]
                    started = time.perf_counter()
                    logits = await reranker.rerank(q.question, [h.passage for h in pool])
                    latencies.append((time.perf_counter() - started) * 1000)
                    order = sorted(range(len(pool)), key=lambda i: (-logits[i], i))
                    ranked_ids = [pool[i].chunk_id for i in order][: RETRIEVAL.top_k]
                    top[q.id] = sigmoid(logits[order[0]]) if order else 0.0
                    if q.answerable:
                        lab = labels[q.id]
                        per_q[q.id] = rpt.question_metrics(
                            q, lab.matches(ranked_ids), total_relevant=lab.total_relevant
                        )
                answerable = [top[q.id] for q in questions if q.answerable]
                unanswerable = [top[q.id] for q in questions if not q.answerable]
                rows.append(
                    {
                        "reranker": name,
                        "candidates": n,
                        "max_length": max_length,
                        "load_seconds": load_s,
                        "latency_ms": {
                            "p50": rpt.percentile(latencies, 50),
                            "p95": rpt.percentile(latencies, 95),
                        },
                        "metrics": rpt.grouped(questions, per_q)["overall"]["all"],
                        "top_score": {
                            "answerable": rpt.score_distribution(answerable),
                            "unanswerable": rpt.score_distribution(unanswerable),
                        },
                        "per_question_top_score": top,
                        "per_question": per_q,  # for paired comparisons between rerankers
                    }
                )
            del reranker
            gc.collect()
    return rows


async def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    questions = load(args.dataset)
    settings = get_settings()
    server_url = args.database_url or settings.database_url.get_secret_value()
    embeddings, uncached = build_embeddings(args.embedding, fake=args.fake, device=args.device)
    report: dict[str, Any] = {"meta": run_meta(args, questions)}

    async with eval_database(server_url, embedding_dim=embeddings.dim, keep=args.keep_db) as url:
        report["meta"]["database"] = url.rsplit("/", 1)[-1]
        engine = create_async_engine(url, pool_size=4)
        sessions = async_sessionmaker(engine, expire_on_commit=False)
        try:
            log("ingesting corpus")
            collections, ingest = await ingest_corpus(
                sessions,
                embeddings=embeddings,
                tokenizer=tiktoken_counter("cl100k_base"),
                target_tokens=TARGET_TOKENS,
                overlap_ratio=OVERLAP_RATIO,
            )
            if ingest.failed:
                raise RuntimeError(f"ingestion failed: {ingest.failed}")
            report["ingest"] = asdict(ingest)
            log(f"ingested {ingest.chunks} in {ingest.seconds:.1f}s")
            chunks: dict[str, list[StoredChunk]] = {
                name: await load_chunks(sessions, cid) for name, cid in collections.items()
            }
            labels = {q.id: label(q, chunks[q.collection]) for q in questions if q.answerable}
            unlabeled = [qid for qid, lab in labels.items() if lab.total_relevant == 0]
            if unlabeled:
                raise RuntimeError(f"no stored chunk is relevant for {unlabeled}")
            query_vectors = {q.id: await embeddings.embed_query(q.question) for q in questions}
            report["embed_query_ms"] = await measure_query_embedding(uncached, questions)

            # The cross-encoder is loaded only if a config uses it (the PR gate does not).
            reranker: Reranker = FakeReranker()
            if "hybrid_rerank" in args.configs:
                reranker = build_reranker(
                    DEFAULT_RERANKER,
                    max_length=DEFAULT_RERANK_MAX_LENGTH,
                    fake=args.fake,
                    device=args.device,
                )
            runs: dict[str, dict[str, dict[str, Record]]] = {}
            plan = variants(args.lexical_match, args.lexical_weights)
            for i, (variant, match, weight) in enumerate(plan):
                backend = PostgresSearchBackend(
                    sessions, ef_search=HNSW_EF_SEARCH, lexical_match_all=match == "all"
                )
                cfg = replace(RETRIEVAL, lexical_weight=weight)
                retriever = HybridRetriever(backend, embeddings, reranker, cfg)
                # Lexical settings cannot change the vector config: run it once.
                configs = [c for c in args.configs if not (i > 0 and c == "vector")]
                log(f"retrieval configs {configs} ({variant})")
                runs[variant] = await run_configs(
                    retriever, questions, collections, query_vectors, configs, cfg
                )
            del reranker
            gc.collect()

            report["results"] = summarise(questions, labels, runs)
            report["details"] = details(questions, labels, runs, chunks)
            if args.rerank_matrix:
                base = runs[next(iter(runs))]["hybrid"]
                candidates = {qid: rec.candidates for qid, rec in base.items()}
                names = ["fake"] if args.fake else args.rerankers
                report["rerank_matrix"] = await rerank_matrix(
                    questions, candidates, labels, names=names, fake=args.fake, device=args.device
                )
            if isinstance(embeddings, CachedEmbeddings):
                report["meta"]["embedding_cache"] = {
                    "hits": embeddings.hits,
                    "misses": embeddings.misses,
                }
        finally:
            await engine.dispose()
    return report


def variants(matches: Sequence[str], weights: Sequence[float]) -> list[tuple[str, str, float]]:
    """(label, lexical match, RRF lexical weight). The first is the main run. A weight other
    than 1 is an experiment (ADR-0004), never a default."""
    out = [
        (m if w == 1.0 else f"{m}, lexical weight {w:g}", m, w) for m in matches for w in weights
    ]
    return sorted(out, key=lambda v: (v[1] != matches[0], v[2] != 1.0))


async def measure_query_embedding(
    model: EmbeddingProvider | None, questions: Sequence[Question]
) -> dict[str, float]:
    """Query embedding latency on the uncached model (the cache would hide it)."""
    if model is None:
        return {}
    await model.embed_query("warm up")
    samples = []
    for q in questions:
        started = time.perf_counter()
        await model.embed_query(q.question)
        samples.append((time.perf_counter() - started) * 1000)
    return {"p50": rpt.percentile(samples, 50), "p95": rpt.percentile(samples, 95)}


# --------------------------------------------------------------------------- aggregation


def summarise(
    questions: Sequence[Question],
    labels: dict[str, Labels],
    runs: dict[str, dict[str, dict[str, Record]]],
) -> dict[str, Any]:
    answerable = [q for q in questions if q.answerable]
    out: dict[str, Any] = {}
    for match, by_config in runs.items():
        out[match] = {}
        for config, records in by_config.items():
            per_q = {
                q.id: rpt.question_metrics(
                    q,
                    labels[q.id].matches(records[q.id].final),
                    total_relevant=labels[q.id].total_relevant,
                )
                for q in answerable
            }
            stages: dict[str, list[float]] = defaultdict(list)
            for rec in records.values():
                for stage, ms in rec.timings_ms.items():
                    stages[stage].append(ms)
            entry: dict[str, Any] = {
                "per_question": per_q,
                "groups": rpt.grouped(answerable, per_q),
                "latency_ms": rpt.latency_summary(stages),
                "lexical_nonempty": sum(1 for r in records.values() if r.lexical) / len(records),
            }
            if config != "vector":
                entry["candidate_recall"] = candidate_recalls(answerable, labels, records)
            if config == "hybrid_rerank":
                entry["top_rerank"] = top_scores(questions, records)
            out[match][config] = entry
    return out


def candidate_recalls(
    questions: Sequence[Question], labels: dict[str, Labels], records: dict[str, Record]
) -> dict[str, Any]:
    per_q: dict[str, dict[str, float]] = {}
    for q in questions:
        rec, lab = records[q.id], labels[q.id]
        pool = list(dict.fromkeys([*rec.vector, *rec.lexical]))
        per_q[q.id] = {
            "fused@20": rpt.candidate_recall(q, lab.matches(rec.fused), 20),
            "fused@30": rpt.candidate_recall(q, lab.matches(rec.fused), 30),
            "pool@100": rpt.candidate_recall(q, lab.matches(pool), len(pool) or 1),
            "vector@50": rpt.candidate_recall(q, lab.matches(rec.vector), 50),
            "lexical@50": rpt.candidate_recall(q, lab.matches(rec.lexical), 50),
        }
    return {"per_question": per_q, "groups": rpt.grouped(questions, per_q)}


def top_scores(questions: Sequence[Question], records: dict[str, Record]) -> dict[str, Any]:
    rows = [
        {
            "id": q.id,
            "answerable": q.answerable,
            "category": q.category,
            "top": records[q.id].top_rerank,
        }
        for q in questions
    ]
    pick = [t for q in questions if q.answerable and (t := records[q.id].top_rerank) is not None]
    rest = [
        t for q in questions if not q.answerable and (t := records[q.id].top_rerank) is not None
    ]
    return {
        "answerable": rpt.score_distribution(pick),
        "unanswerable": rpt.score_distribution(rest),
        "per_question": rows,
    }


def details(
    questions: Sequence[Question],
    labels: dict[str, Labels],
    runs: dict[str, dict[str, dict[str, Record]]],
    chunks: dict[str, list[StoredChunk]],
) -> dict[str, Any]:
    """Per-question diagnostics for the main run: where relevant chunks sit in each list and
    what was returned at rank 1."""
    by_id = {c.chunk_id: c for cs in chunks.values() for c in cs}
    main = runs[next(iter(runs))]
    out: dict[str, Any] = {}
    for q in questions:
        entry: dict[str, Any] = {}
        for config, records in main.items():
            rec = records[q.id]
            top = by_id.get(rec.final[0]) if rec.final else None
            entry[config] = {
                "top1": None
                if top is None
                else f"{top.document} p{top.page_start}-{top.page_end} [{top.section_path}]",
            }
            if q.answerable:
                lab = labels[q.id]
                entry[config] |= {
                    "first_relevant_final": first_relevant_rank(lab.matches(rec.final)),
                    "first_relevant_vector": first_relevant_rank(lab.matches(rec.vector)),
                    "first_relevant_lexical": first_relevant_rank(lab.matches(rec.lexical)),
                    "first_relevant_fused": first_relevant_rank(lab.matches(rec.fused)),
                }
        out[q.id] = entry
    return out


# --------------------------------------------------------------------------- output


def git_state() -> dict[str, Any]:
    def git(*cmd: str) -> str:
        try:
            return subprocess.run(  # noqa: S603 - fixed git commands
                ["git", *cmd],  # noqa: S607
                capture_output=True,
                text=True,
                check=False,
                cwd=EVALS_DIR.parent,
            ).stdout.strip()
        except OSError:  # no git binary (e.g. a slim container): record it as unknown
            return ""

    return {"sha": git("rev-parse", "--short", "HEAD"), "dirty": bool(git("status", "--porcelain"))}


def run_meta(args: argparse.Namespace, questions: Sequence[Question]) -> dict[str, Any]:
    return {
        "started": datetime.now(UTC).isoformat(timespec="seconds"),
        "git": git_state(),
        "dataset": {
            "path": args.dataset.resolve().relative_to(EVALS_DIR.parent).as_posix(),
            "sha256": content_sha256(args.dataset),
            "questions": len(questions),
            "answerable": sum(q.answerable for q in questions),
        },
        "fake": args.fake,
        # Not in the gate fingerprint: a device change must not move the metrics (ADR-0012).
        "device": args.device,
        "embedding_name": args.embedding,
        "embedding": None if args.fake else asdict(EMBEDDINGS[args.embedding]),
        "configs": args.configs,
        "lexical_match": args.lexical_match,
        "default_reranker": None
        if args.fake or "hybrid_rerank" not in args.configs
        else asdict(RERANKERS[DEFAULT_RERANKER]),
        "rerank_max_length": DEFAULT_RERANK_MAX_LENGTH,
        "retrieval": asdict(RETRIEVAL),
        "hnsw_ef_search": HNSW_EF_SEARCH,
        "chunking": {"tokenizer": "cl100k_base", "target": TARGET_TOKENS, "overlap": OVERLAP_RATIO},
    }


def _json_default(value: object) -> object:
    if isinstance(value, uuid.UUID):
        return str(value)
    raise TypeError(type(value).__name__)


def write_report(report: dict[str, Any], directory: Path) -> Path:
    from evals.summary import render

    directory.mkdir(parents=True, exist_ok=True)
    (directory / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, default=_json_default), encoding="utf-8"
    )
    (directory / "summary.md").write_text(render(report), encoding="utf-8")
    return directory


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--stage",
        choices=["retrieval", "full"],
        default="retrieval",
        help="full: the staged answer-level eval of evals.full (all steps)",
    )
    parser.add_argument("--configs", default="vector,hybrid,hybrid_rerank")
    parser.add_argument("--embedding", choices=sorted(EMBEDDINGS), default=DEFAULT_EMBEDDING)
    parser.add_argument("--lexical-match", default="any", help="comma list of any,all")
    parser.add_argument(
        "--lexical-weights",
        default="1",
        help="comma list of RRF lexical weights; values other than 1 are an experiment",
    )
    parser.add_argument("--rerank-matrix", action="store_true")
    parser.add_argument(
        "--rerankers", default=",".join(RERANKERS), help="comma list for --rerank-matrix"
    )
    parser.add_argument("--fake", action="store_true", help="fake providers (wiring check)")
    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cpu",
        help="cuda: float16 models, a separate embedding cache (needs a CUDA torch)",
    )
    parser.add_argument("--keep-db", action="store_true")
    parser.add_argument("--database-url", help="Postgres server URL (default: DATABASE_URL)")
    parser.add_argument("--dataset", type=Path, default=DATASET_PATH)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    args.configs = [RetrievalMode(c).value for c in args.configs.split(",")]
    args.rerankers = args.rerankers.split(",")
    unknown = sorted(set(args.rerankers) - set(RERANKERS))
    if unknown:
        parser.error(f"unknown rerankers {unknown}; choose from {sorted(RERANKERS)}")
    args.lexical_match = [m for m in args.lexical_match.split(",") if m]
    try:
        args.lexical_weights = [float(w) for w in args.lexical_weights.split(",") if w]
    except ValueError:
        parser.error("--lexical-weights takes numbers, e.g. 1,0.5")
    if 1.0 not in args.lexical_weights or any(w < 0 for w in args.lexical_weights):
        parser.error("--lexical-weights must include 1 (the main run) and be >= 0")
    if not set(args.lexical_match) <= {"any", "all"}:
        parser.error("--lexical-match takes any, all")
    if args.rerank_matrix and "hybrid" not in args.configs:
        parser.error("--rerank-matrix needs the hybrid config (its fused candidates)")
    return args


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if "--stage" in argv and argv[argv.index("--stage") + 1 :][:1] == ["full"]:
        from evals import full

        rest = [a for i, a in enumerate(argv) if a != "--stage" and argv[i - 1] != "--stage"]
        return full.main(["all", *rest])
    args = parse_args(argv)
    configure_logging("WARNING", json_logs=False)
    report = anyio.run(evaluate, args)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out = write_report(report, args.out or REPORTS_DIR / stamp)
    print(f"report: {out / 'summary.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
