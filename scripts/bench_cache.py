"""Cache latency benchmark: a full RAG miss vs an L1 exact hit vs an L2 semantic hit (ADR-0006).

    # the ml profile (bge-m3 + gte) with Ollama on the host
    uv run python scripts/bench_cache.py --api-url http://localhost:8001 \
        --collections tr=eval-tr,en=eval-en --redis-url redis://localhost:6379/0 --flush

For every question (answerable qa_v1 questions that have a paraphrase in cache_pairs_v1):

1. the question            -> expected MISS: embed, retrieve, rerank, LLM, guards, cache write;
2. the same question again -> expected EXACT_HIT: L1, no embedding;
3. the paraphrase          -> SEMANTIC_HIT if its similarity reaches the server's threshold.

Requests go through the real HTTP API, one at a time. The tables group the requests by the
``cache_status`` the server reported (not by the step), because a miss whose answer was refused
is not cached and its repeat is another miss. Client wall time and the server's own stage
timings are reported as p50 / p95 (nearest-rank on small samples is noisy; n is printed).

``--flush`` deletes this server's ``cache:*`` keys first (only in the Redis database given by
``--redis-url``), so the first round really misses. Needs no paid API; the LLM is whatever the
server is configured with.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
from redis import Redis

QA_PATH = Path("evals/datasets/qa_v1.jsonl")
PAIRS_PATH = Path("evals/datasets/cache_pairs_v1.jsonl")
STAGES = (
    "corpus_version",
    "cache_exact",
    "embed",
    "cache_semantic",
    "retrieval",
    "rerank",
    "llm",
    "llm_repair",
    "output_guard",
    "cache_write",
    "total",
)


@dataclass
class Sample:
    step: str
    question_id: str
    status: str
    verdict: str
    client_ms: float
    timings: dict[str, float] = field(default_factory=dict)


def percentile(values: Sequence[float], q: float) -> float:
    """Linear interpolation, the same definition as Postgres percentile_cont."""
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * q
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


def load_questions(limit: int | None) -> list[tuple[str, str, str, str]]:
    """(qa id, collection, question, paraphrase) for answerable questions with a paraphrase."""
    qa = {
        q["id"]: q
        for q in (json.loads(line) for line in QA_PATH.read_text(encoding="utf-8").splitlines())
    }
    pairs = [json.loads(line) for line in PAIRS_PATH.read_text(encoding="utf-8").splitlines()]
    out = []
    for pair in pairs:
        qid = pair["note"]
        if pair["category"] != "paraphrase" or qid not in qa or not qa[qid]["answerable"]:
            continue
        if qa[qid]["question"] != pair["a"]:
            continue
        out.append((qid, qa[qid]["collection"], pair["a"], pair["b"]))
    return out[:limit] if limit else out


def resolve_collections(client: httpx.Client, mapping: str) -> dict[str, str]:
    names = dict(part.split("=", 1) for part in mapping.split(","))
    found: dict[str, str] = {}
    cursor: str | None = None
    while True:
        params: dict[str, Any] = {"limit": 100}
        if cursor:
            params["cursor"] = cursor
        page = client.get("/v1/collections", params=params).raise_for_status().json()
        for item in page["items"]:
            for key, name in names.items():
                if item["name"] == name:
                    found[key] = item["id"]
        cursor = page.get("next_cursor")
        if not cursor:
            break
    missing = set(names) - set(found)
    if missing:
        msg = f"collections not found: {sorted(names[m] for m in missing)}"
        raise SystemExit(msg)
    return found


def flush_cache(redis_url: str) -> int:
    redis = Redis.from_url(redis_url)
    deleted = 0
    for pattern in ("cache:exact:*", "cache:sem:*"):
        batch = list(redis.scan_iter(match=pattern, count=500))
        if batch:
            deleted += int(redis.delete(*batch))
    return deleted


def entry_sizes(redis_url: str) -> dict[str, float]:
    """Average ``MEMORY USAGE`` of L1 and L2 entries (bytes), for the maxmemory sizing."""
    redis = Redis.from_url(redis_url)
    sizes: dict[str, list[int]] = {"exact": [], "semantic": []}
    for kind, pattern in (("exact", "cache:exact:*"), ("semantic", "cache:sem:*")):
        for key in redis.scan_iter(match=pattern, count=500):
            usage = redis.memory_usage(key, samples=0)
            if usage:
                sizes[kind].append(int(usage))
    return {k: (statistics.mean(v) if v else 0.0) for k, v in sizes.items()} | {
        f"{k}_n": float(len(v)) for k, v in sizes.items()
    }


def ask(client: httpx.Client, step: str, qid: str, question: str, collection: str) -> Sample:
    started = time.perf_counter()
    response = client.post("/v1/query", json={"question": question, "collection_id": collection})
    elapsed = (time.perf_counter() - started) * 1000
    response.raise_for_status()
    body = response.json()
    return Sample(
        step=step,
        question_id=qid,
        status=body["cache_status"],
        verdict=body["guardrail_verdict"],
        client_ms=elapsed,
        timings=body.get("timings") or {},
    )


def render(samples: Sequence[Sample]) -> str:
    groups: dict[str, list[Sample]] = defaultdict(list)
    for s in samples:
        groups[s.status].append(s)
    lines = [
        "| cache_status | n | client p50 ms | client p95 ms | server total p50 | "
        "server total p95 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    order = ("MISS", "EXACT_HIT", "SEMANTIC_HIT", "BYPASS")
    for status in [s for s in order if s in groups]:
        rows = groups[status]
        client = [r.client_ms for r in rows]
        total = [r.timings.get("total", 0.0) for r in rows]
        lines.append(
            f"| {status} | {len(rows)} | {percentile(client, 0.5):.1f} | "
            f"{percentile(client, 0.95):.1f} | {percentile(total, 0.5):.1f} | "
            f"{percentile(total, 0.95):.1f} |"
        )
    lines += ["", "Stage breakdown, server timings in ms (p50 / p95; '-' = stage did not run):", ""]
    present = [s for s in order if s in groups]
    lines.append("| stage | " + " | ".join(present) + " |")
    lines.append("|---|" + "---:|" * len(present))
    for stage in STAGES:
        cells = []
        for status in present:
            values = [r.timings[stage] for r in groups[status] if stage in r.timings]
            cells.append(
                f"{percentile(values, 0.5):.1f} / {percentile(values, 0.95):.1f}" if values else "-"
            )
        lines.append(f"| {stage} | " + " | ".join(cells) + " |")
    verdicts: dict[str, int] = defaultdict(int)
    for s in samples:
        verdicts[f"{s.step}:{s.status}:{s.verdict}"] += 1
    lines += ["", "Requests by step, cache status and verdict:", ""]
    lines += [f"- {k}: {v}" for k, v in sorted(verdicts.items())]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--api-url", default="http://localhost:8001")
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--collections", default="tr=eval-tr,en=eval-en")
    parser.add_argument("--redis-url", default=None, help="the server's Redis database")
    parser.add_argument("--flush", action="store_true", help="delete cache:* keys first")
    parser.add_argument("--limit", type=int, default=None, help="at most this many questions")
    parser.add_argument("--repeats", type=int, default=1, help="exact-hit repeats per question")
    parser.add_argument("--out", type=Path, default=None, help="write samples as JSON")
    parser.add_argument("--timeout", type=float, default=600.0)
    args = parser.parse_args(argv)

    headers = {"X-API-Key": args.api_key} if args.api_key else {}
    if args.flush:
        if not args.redis_url:
            parser.error("--flush needs --redis-url")
        sys.stderr.write(f"flushed {flush_cache(args.redis_url)} cache keys\n")
    samples: list[Sample] = []
    with httpx.Client(base_url=args.api_url, headers=headers, timeout=args.timeout) as client:
        collections = resolve_collections(client, args.collections)
        questions = load_questions(args.limit)
        for i, (qid, coll, question, paraphrase) in enumerate(questions, start=1):
            target = collections[coll]
            steps = [("first", question)]
            steps += [("repeat", question)] * args.repeats
            steps += [("paraphrase", paraphrase)]
            for step, text in steps:
                sample = ask(client, step, qid, text, target)
                samples.append(sample)
                sys.stderr.write(
                    f"{i}/{len(questions)} {qid} {step}: {sample.status} {sample.verdict} "
                    f"{sample.client_ms:.0f} ms\n"
                )
    print(render(samples))
    if args.redis_url:
        sizes = entry_sizes(args.redis_url)
        print(
            f"\nRedis MEMORY USAGE per entry: L1 {sizes['exact']:.0f} B "
            f"(n={sizes['exact_n']:.0f}), L2 {sizes['semantic']:.0f} B "
            f"(n={sizes['semantic_n']:.0f})"
        )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps([s.__dict__ for s in samples], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
