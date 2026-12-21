"""Pure presentation logic: API JSON in, plain values out. No Streamlit, no I/O.

Everything here returns plain strings and rows. The pages render them with ``st.text`` and
``st.dataframe``, never as Markdown or HTML: document text and answers are data (indirect prompt
injection, Markdown image beacons), not markup.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

type Kind = Literal["answered", "refused", "blocked", "error"]


@dataclass(frozen=True, slots=True)
class VerdictView:
    kind: Kind
    title: str
    explanation: str


# A refusal is a designed outcome, not a failure: it is shown as its own state.
VERDICTS: dict[str, VerdictView] = {
    "PASSED": VerdictView("answered", "Answered", "Every citation was verified in its source."),
    "NO_EVIDENCE": VerdictView(
        "refused",
        "Refused: no evidence",
        "No retrieved passage scored above the evidence gate, so the LLM was not called.",
    ),
    "NOT_ANSWERABLE": VerdictView(
        "refused",
        "Refused: the sources do not answer this",
        "The LLM read the retrieved passages and said they do not contain the answer.",
    ),
    "CITATION_FAILED": VerdictView(
        "refused",
        "Refused: citations could not be verified",
        "The answer's quotes were not found in the cited passages, so it is not shown.",
    ),
    "NUMERIC_MISMATCH": VerdictView(
        "refused",
        "Refused: numbers not in the sources",
        "The answer contained numbers its cited passages do not give, even after one repair.",
    ),
    "BLOCKED_INPUT": VerdictView(
        "blocked",
        "Blocked by the input guardrail",
        "The question looked like a prompt injection or was too long.",
    ),
    "OUTPUT_LEAK": VerdictView(
        "blocked",
        "Blocked by the output guardrail",
        "The answer reproduced protected instructions and was withheld.",
    ),
    "SCHEMA_INVALID": VerdictView(
        "error",
        "No valid answer",
        "The model returned no schema-valid output, even after the repair turn.",
    ),
}

STATUS_HINT = {
    "PENDING": "queued for ingestion",
    "PROCESSING": "being parsed, chunked and embedded",
    "READY": "searchable",
    "FAILED": "ingestion failed",
}
IN_PROGRESS = frozenset({"PENDING", "PROCESSING"})


def verdict_view(verdict: str) -> VerdictView:
    return VERDICTS.get(verdict, VerdictView("error", verdict, "Unknown guardrail verdict."))


def citation_label(citation: dict[str, Any]) -> str:
    """``S1 · kvkk.pdf · p. 9 · section``; every part comes from the server, not the LLM."""
    start, end = citation["page_start"], citation["page_end"]
    pages = f"p. {start}" if start == end else f"pp. {start}-{end}"
    parts = [citation["source_id"], citation.get("document_name") or "unknown document", pages]
    if citation.get("section_path"):
        parts.append(citation["section_path"])
    return " · ".join(str(p) for p in parts)


def cache_line(response: dict[str, Any]) -> str:
    status = response["cache_status"]
    line = {
        "MISS": "cache miss: answered fresh",
        "EXACT_HIT": "L1 exact cache hit",
        "SEMANTIC_HIT": "L2 semantic cache hit",
        "BYPASS": "cache bypassed",
    }.get(status, status)
    if response.get("cache_similarity") is not None:
        line += f" (similarity {response['cache_similarity']:.3f})"
    return line


def timing_rows(timings: dict[str, float]) -> list[dict[str, Any]]:
    return [{"stage": k, "ms": round(v, 1)} for k, v in timings.items()]


def document_rows(documents: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "filename": d["filename"],
            "status": d["status"],
            "meaning": STATUS_HINT.get(d["status"], ""),
            "version": d["version"],
            "pages": d.get("page_count"),
            "chunks": d.get("chunk_count"),
            "error": d.get("error_message") or "",
            "updated": d["updated_at"],
        }
        for d in documents
    ]


def search_rows(hits: list[dict[str, Any]]) -> list[dict[str, Any]]:
    keys = ("rank", "score", "rrf_score", "rerank_score", "vector_rank", "lexical_rank")
    return [
        {k: h[k] for k in keys if k in h}
        | {
            "document": h.get("document") or "",
            "pages": f"{h['page_start']}-{h['page_end']}",
            "section": h.get("section_path") or "",
            "preview": h["preview"],
        }
        for h in hits
    ]


# ------------------------------------------------------------------ evaluation report


def _iv(interval: dict[str, Any] | None) -> str:
    if not interval or not interval.get("n"):
        return "—"
    return (
        f"{interval['mean']:.3f} [{interval['low']:.3f}, {interval['high']:.3f}] "
        f"(n={int(interval['n'])})"
    )


CONFIG_LABEL = {"vector": "A vector", "hybrid": "B hybrid", "hybrid_rerank": "C hybrid_rerank"}
RETRIEVAL_KEYS = ("hit@5", "mrr@10", "recall@5", "cov_ndcg@5")


def retrieval_table(dataset: dict[str, Any]) -> list[dict[str, str]]:
    rows = []
    for config, metrics in dataset["retrieval"]["configs"].items():
        rows.append(
            {"config": CONFIG_LABEL.get(config, config)}
            | {k: _iv(metrics.get(k)) for k in RETRIEVAL_KEYS}
        )
    for pair, metrics in dataset["retrieval"]["paired"].items():
        rows.append({"config": f"paired {pair}"} | {k: _iv(metrics.get(k)) for k in RETRIEVAL_KEYS})
    return rows


def abstention_table(dataset: dict[str, Any]) -> list[dict[str, str]]:
    rows = []
    for config, ab in dataset["abstention"].items():
        g = dataset["guardrails"][config]
        rate = g.get("citation_verification_rate")
        rows.append(
            {
                "config": CONFIG_LABEL.get(config, config),
                "abstention accuracy (rule)": _iv(ab["accuracy"]),
                "citation verified": "—" if rate is None else f"{rate:.3f}",
                "verdicts": ", ".join(f"{k} {v}" for k, v in sorted(g["verdicts"].items())),
            }
        )
    return rows


def judge_table(report: dict[str, Any]) -> list[dict[str, str]]:
    rows = []
    for name, m in report.get("judge_metrics", {}).items():
        rows.append(
            {
                "dataset": name,
                "faithfulness (upper bound)": _iv(m["faithfulness"]["score"]),
                "context recall (upper bound)": _iv(m["context_recall"]["score"]),
                "answer relevancy": _iv(m["answer_relevancy"]["score"]),
                "leaks": f"{m['parametric_leak']['leaks']}/{m['parametric_leak']['n']}",
            }
        )
    return rows


def agreement_lines(report: dict[str, Any]) -> list[str]:
    a = report.get("human_agreement") or {}
    if a.get("status") != "ok":
        return ["Human validation: not available."]
    return [
        f"Judge decided against the system in {a['judge_against']}/{a['n']} human-labelled "
        f"items; the human in {a['human_against']}/{a['n']}.",
        f"Of the human's {a['human_against']} 'against' items the judge caught "
        f"{a['judge_catches_human_against']}.",
        f"Cohen's kappa {_iv(a['kappa'])}: pre-registered class '{a['class']}' (ADR-0016).",
    ]
