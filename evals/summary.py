"""Render report.json as summary.md."""

from __future__ import annotations

from typing import Any

from evals.report import METRICS, SHORT_METRICS, group_table, metrics_table, table


def _overall(entry: dict[str, Any]) -> dict[str, float]:
    result: dict[str, float] = entry["groups"]["overall"]["all"]
    return result


def render(report: dict[str, Any]) -> str:
    meta = report["meta"]
    results: dict[str, dict[str, Any]] = report["results"]
    main_match = next(iter(results))
    main = results[main_match]
    out: list[str] = [
        "# Retrieval evaluation",
        "",
        f"- started: {meta['started']}, git {meta['git']['sha']}"
        f"{' (dirty)' if meta['git']['dirty'] else ''}, "
        f"database `{meta.get('database')}` (dropped)",
        f"- dataset: `{meta['dataset']['path']}` sha256 {meta['dataset']['sha256'][:12]}…, "
        f"{meta['dataset']['questions']} questions ({meta['dataset']['answerable']} answerable)",
        f"- embedding: {meta['embedding']}; reranker: {meta['default_reranker']} "
        f"max_length {meta['rerank_max_length']}"
        + (" — **FAKE PROVIDERS**" if meta["fake"] else ""),
        f"- retrieval: {meta['retrieval']}, ef_search {meta['hnsw_ef_search']}; "
        f"chunking {meta['chunking']}",
        f"- ingest: {report['ingest']['chunks']} chunks in {report['ingest']['seconds']:.1f}s; "
        f"embedding cache {meta.get('embedding_cache', '—')}",
        "",
        f"## A/B/C (lexical match: {main_match}), answerable questions",
        "",
        metrics_table({c: _overall(e) for c, e in main.items()}, METRICS),
        "",
        "### By category",
        "",
        group_table({c: e["groups"]["category"] for c, e in main.items()}, SHORT_METRICS),
        "",
        "### By tag (a question can carry several tags)",
        "",
        group_table({c: e["groups"]["tag"] for c, e in main.items()}, SHORT_METRICS),
        "",
        "## Latency per stage (ms, p50 / p95)",
        "",
    ]
    stages = sorted({s for e in main.values() for s in e["latency_ms"]})
    out.append(
        table(
            ["config", *stages],
            [
                [
                    c,
                    *(
                        f"{e['latency_ms'][s]['p50']:.1f} / {e['latency_ms'][s]['p95']:.1f}"
                        if s in e["latency_ms"]
                        else "—"
                        for s in stages
                    ),
                ]
                for c, e in main.items()
            ],
        )
    )
    embed = report.get("embed_query_ms") or {}
    if embed:
        out += [
            "",
            f"Query embedding (uncached model): p50 {embed['p50']:.1f} / p95 {embed['p95']:.1f} ms",
        ]

    if "hybrid" in main:
        cr = main["hybrid"]["candidate_recall"]["groups"]
        names = ["vector@50", "lexical@50", "pool@100", "fused@20", "fused@30"]
        out += [
            "",
            "## Candidate recall (coverage, gold_match aware): the reranker's ceiling",
            "",
            table(
                ["group", *names],
                [["overall", *(cr["overall"]["all"].get(n) for n in names)]]
                + [[g, *(v.get(n) for n in names)] for g, v in cr["category"].items()],
            ),
        ]

    if len(results) > 1:
        rows = []
        for match, by_config in results.items():
            for c, e in by_config.items():
                rows.append(
                    [match, c, e["lexical_nonempty"], *(_overall(e).get(m) for m in SHORT_METRICS)]
                )
        out += [
            "",
            "## Lexical variants (LEXICAL_MATCH, RRF lexical weight)",
            "",
            "The first variant is the main run. A lexical weight other than 1 is an experiment "
            "on the same questions, not a tuned default (ADR-0004).",
            "",
            table(["variant", "config", "lexical list non-empty", *SHORT_METRICS], rows),
        ]

    if "rerank_matrix" in report:
        rows = []
        for r in report["rerank_matrix"]:
            m, ts = r["metrics"], r["top_score"]
            rows.append(
                [
                    r["reranker"],
                    r["candidates"],
                    r["max_length"],
                    r["latency_ms"]["p50"],
                    r["latency_ms"]["p95"],
                    *(m.get(n) for n in SHORT_METRICS),
                    ts["answerable"].get("median"),
                    ts["unanswerable"].get("max"),
                ]
            )
        out += [
            "",
            "## Reranker matrix (candidates = hybrid fused list)",
            "",
            table(
                [
                    "reranker",
                    "N",
                    "max_len",
                    "p50 ms",
                    "p95 ms",
                    *SHORT_METRICS,
                    "top1 median (answerable)",
                    "top1 max (unanswerable)",
                ],
                rows,
            ),
        ]

    if "hybrid_rerank" in main:
        tr = main["hybrid_rerank"]["top_rerank"]
        out += [
            "",
            "## Top-1 rerank score (sigmoid) — input for the evidence gate (ADR-0005)",
            "",
            table(
                ["group", "min", "median", "max", "n"],
                [
                    [g, *(tr[g].get(k) for k in ("min", "median", "max", "n"))]
                    for g in ("answerable", "unanswerable")
                ],
            ),
            "",
            table(
                ["id", "answerable", "category", "top-1 score", "hit@5"],
                [
                    [
                        r["id"],
                        r["answerable"],
                        r["category"],
                        r["top"],
                        main["hybrid_rerank"]["per_question"].get(r["id"], {}).get("hit@5", "—"),
                    ]
                    for r in sorted(tr["per_question"], key=lambda r: -(r["top"] or 0))
                ],
            ),
        ]

    if "hybrid_rerank" in main:
        per_q = main["hybrid_rerank"]["per_question"]
        worst = sorted(
            per_q, key=lambda q: (per_q[q]["cov_ndcg@5"], per_q[q]["recall@5"], per_q[q]["mrr@10"])
        )[:5]
        rows = []
        for qid in worst:
            d = report["details"][qid]
            rows.append(
                [
                    qid,
                    per_q[qid]["cov_ndcg@5"],
                    per_q[qid]["recall@5"],
                    d["hybrid_rerank"].get("first_relevant_vector"),
                    d["hybrid_rerank"].get("first_relevant_lexical"),
                    d["hybrid_rerank"].get("first_relevant_fused"),
                    d["hybrid_rerank"].get("first_relevant_final"),
                    d["hybrid_rerank"]["top1"],
                ]
            )
        out += [
            "",
            "## Worst 5 (hybrid_rerank, by coverage nDCG@5)",
            "",
            table(
                [
                    "id",
                    "cov_ndcg@5",
                    "recall@5",
                    "vector rank",
                    "lexical rank",
                    "fused rank",
                    "final rank",
                    "top-1 returned",
                ],
                rows,
            ),
        ]
    return "\n".join(out) + "\n"
