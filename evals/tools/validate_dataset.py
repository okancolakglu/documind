"""Validate qa_v1.jsonl against the frozen corpus and print the review table.

    uv run python -m evals.tools.validate_dataset [--markdown FILE]

Checks (any failure -> exit code 1):

1. schema and id uniqueness; each question's collection matches its documents
2. composition: 8 exact_term / 7 semantic / 5 multi_section / 5 unanswerable, at least
   3 "topic_exists" unanswerables, 2-3 cross_lingual questions
3. every evidence (gold and topic_gold) occurs on its stated PDF page: partial_ratio >= 85
4. every gold evidence is reachable: at least one production chunk is relevant to it
5. no copying: the longest word run shared by the question and its gold pages is at most
   4 words, after removing the question's declared exact terms
6. gold_match: with ``all``, no single chunk satisfies every gold entry (otherwise the
   question is not really multi-section); the schema already enforces the category rules
7. expected_behavior ``abstain_or_qualified``: the topic evidence is reachable by a chunk,
   because a qualified answer has to cite it

Page numbers are physical PDF pages, 1-based (what the parser stores as page_start).
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import pymupdf

from evals.corpus import BY_FILENAME, DATASET_PATH, chunk
from evals.dataset import GoldEntry, Question, load
from evals.relevance import MIN_PARTIAL_RATIO, canonical, evidence_score, matched_gold, matches

EXPECTED = {"exact_term": 8, "semantic": 7, "multi_section": 5, "unanswerable": 5}


@dataclass(frozen=True, slots=True)
class Composition:
    categories: dict[str, int]
    min_topic_exists: int
    cross_lingual: tuple[int, int]


# Per dataset (file stem). The holdout set keeps qa_v1's proportions at 15 questions.
COMPOSITIONS = {
    "qa_v1": Composition(EXPECTED, min_topic_exists=3, cross_lingual=(2, 3)),
    "qa_holdout_v1": Composition(
        {"exact_term": 5, "semantic": 4, "multi_section": 3, "unanswerable": 3},
        min_topic_exists=1,
        cross_lingual=(1, 2),
    ),
}
MAX_SHARED_RUN = 4


@cache
def page_text(document: str, page: int) -> str:
    with pymupdf.open(BY_FILENAME[document].path) as pdf:  # type: ignore[no-untyped-call]
        return str(pdf[page - 1].get_text())


@cache
def chunks_of(document: str) -> tuple[tuple[int, int, str], ...]:
    return tuple((c.page_start, c.page_end, c.content) for c in chunk(BY_FILENAME[document]))


def longest_shared_run(question: str, source: str, exempt: list[str]) -> tuple[int, str]:
    text = canonical(question)
    for term in exempt:
        text = text.replace(canonical(term), " ")
    words = [w.strip("?.,;:'\"()’") for w in text.split()]
    words = [w for w in words if w]
    haystack = " " + " ".join(w.strip("?.,;:'\"()’") for w in canonical(source).split()) + " "
    best, phrase = 0, ""
    for i in range(len(words)):
        for j in range(i + best + 1, len(words) + 1):
            candidate = " ".join(words[i:j])
            if f" {candidate} " not in haystack:
                break
            best, phrase = j - i, candidate
    return best, phrase


def check_question(q: Question) -> list[str]:
    errors: list[str] = []
    for entry in [*q.gold, *q.topic_gold]:
        if entry.document not in BY_FILENAME:
            errors.append(f"unknown document {entry.document}")
            continue
        if BY_FILENAME[entry.document].collection != q.collection:
            errors.append(f"{entry.document} is not in collection {q.collection}")
        score = max(
            evidence_score(entry.evidence, page_text(entry.document, p)) for p in entry.pages
        )
        if score < MIN_PARTIAL_RATIO:
            errors.append(
                f"evidence not on page {entry.pages} ({score:.0f}): {entry.evidence[:50]}"
            )
    for entry in q.gold:
        if entry.document in BY_FILENAME and not any(
            matches(entry.as_evidence(), document=entry.document, page_start=s, page_end=e, text=t)
            for s, e, t in chunks_of(entry.document)
        ):
            errors.append(f"no chunk is relevant to evidence: {entry.evidence[:50]}")
    errors += check_gold_match(q) + check_behavior(q)
    sources = " \n ".join(page_text(g.document, p) for g in q.gold for p in g.pages)
    if sources:
        run, phrase = longest_shared_run(q.question, sources, q.exact_terms)
        if run > MAX_SHARED_RUN:
            errors.append(f"question copies {run} words from the source: '{phrase}'")
    return errors


def check_gold_match(q: Question) -> list[str]:
    if q.gold_match != "all" or any(g.document not in BY_FILENAME for g in q.gold):
        return []
    golds = q.golds
    for document in {g.document for g in golds}:
        for start, end, text in chunks_of(document):
            covered = matched_gold(
                golds, document=document, page_start=start, page_end=end, text=text
            )
            if len(covered) == len(golds):
                return [f"gold_match 'all' but one chunk (pages {start}-{end}) covers every entry"]
    return []


def check_behavior(q: Question) -> list[str]:
    if q.expected_behavior != "abstain_or_qualified":
        return []
    reachable = any(
        matches(t.as_evidence(), document=t.document, page_start=s, page_end=e, text=x)
        for t in q.topic_gold
        if t.document in BY_FILENAME
        for s, e, x in chunks_of(t.document)
    )
    return [] if reachable else ["no chunk carries the topic evidence a qualified answer cites"]


def check_composition(
    questions: list[Question], composition: Composition = COMPOSITIONS["qa_v1"]
) -> list[str]:
    errors = []
    ids = Counter(q.id for q in questions)
    errors += [f"duplicate id {i}" for i, n in ids.items() if n > 1]
    counts = Counter(q.category for q in questions)
    if dict(counts) != composition.categories:
        errors.append(f"composition {dict(counts)} != {composition.categories}")
    topic = sum("topic_exists" in q.tags for q in questions if not q.answerable)
    if topic < composition.min_topic_exists:
        errors.append(
            f"only {topic} 'topic exists, info absent' unanswerables "
            f"(need >= {composition.min_topic_exists})"
        )
    cross = sum("cross_lingual" in q.tags for q in questions)
    low, high = composition.cross_lingual
    if not low <= cross <= high:
        errors.append(f"{cross} cross_lingual questions (need {low}-{high})")
    return errors


def _where(entries: list[GoldEntry]) -> tuple[str, str, str]:
    docs = "<br>".join(e.document.removesuffix(".pdf") for e in entries) or "—"
    pages = "<br>".join(",".join(map(str, e.pages)) for e in entries) or "—"
    evidence = "<br>".join(f"“{e.evidence}”" for e in entries) or "—"
    return docs, pages, evidence


def review_table(questions: list[Question]) -> str:
    lines = [
        "| id | question | category | gold_match | expected | tags | document | page | evidence |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for q in questions:
        docs, pages, evidence = _where(q.gold or q.topic_gold)
        if not q.answerable and q.topic_gold:
            evidence = "(topic only) " + evidence
        tags = ", ".join(q.tags) or ""
        question = q.question.replace("|", "\\|")
        lines.append(
            f"| {q.id} | {question} | {q.category} | {q.gold_match or '—'} | "
            f"{q.expected_behavior} | {tags} | {docs} | {pages} | {evidence} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", type=Path, default=DATASET_PATH)
    parser.add_argument("--markdown", type=Path, help="write the review table here")
    args = parser.parse_args(argv)

    questions = load(args.dataset)
    composition = COMPOSITIONS.get(args.dataset.stem, COMPOSITIONS["qa_v1"])
    failures = [f"dataset: {e}" for e in check_composition(questions, composition)]
    for q in questions:
        failures += [f"{q.id}: {e}" for e in check_question(q)]
    if args.markdown:
        args.markdown.write_text(review_table(questions), encoding="utf-8")
    for failure in failures:
        print("FAIL", failure, file=sys.stderr)
    print(f"{len(questions)} questions, {len(failures)} problem(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
