"""Calibrate ``CACHE_SIMILARITY_THRESHOLD`` for the L2 semantic cache (ADR-0006).

    uv sync --extra ml
    uv run python -m evals.tools.calibrate_cache            # bge-m3, CPU, pinned revision

Input: ``evals/datasets/cache_pairs_v1.jsonl``. Each pair is a question ``a`` (as if cached) and
a question ``b`` (as if asked later), with the expected outcome:

* ``paraphrase``: the same question in other words, same language and numbers -> should hit;
* ``number``: a different article, year, count or version ("Madde 17" / "Madde 18") -> miss;
* ``antonym``: same words, opposite direction ("en az" / "en çok", "önce" / "sonra") -> miss;
* ``negation``: one of the two is negated ("feshedilebilir" / "feshedilemez") -> miss;
* ``language``: the same question in Turkish and English -> miss (the answer language differs);
* ``different_question``: same topic, another question -> miss.

For each threshold 0.90 .. 0.99 the tool reports hits on positives and false hits on negatives,
per category, under four rule sets:

1. ``cosine``: similarity only;
2. ``+numbers``: plus the number/date signature (production rule);
3. ``+numbers+language``: plus the language tag (production rules, the default report);
4. ``+numbers+language+negation``: plus a *candidate* negation signature (count of negation
   markers), measured here only;
5. ``...+direction``: plus a *candidate* direction signature ("en az"/"en çok", "önce"/
   "sonra", "alt"/"üst sınır" as classes; synonyms share a class).

Candidates 4 and 5 are not implemented in the cache; whether to add them is decided from this
measurement.

The reported threshold is the lowest grid point with **zero** false hits under the production
rules; the table also gives the highest negative each rule set lets through. The set is small
(n = 75) and hand-written, and the threshold is chosen on the same set it is evaluated on: an
in-sample result, written as such in ADR-0006.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import sys
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from documind.core.config import EmbeddingProviderName, Settings
from documind.domain.cache_keys import direction_signature, negation_signature, query_signature
from documind.domain.language import detect_language
from documind.providers.factory import build_embedding_provider

PAIRS_PATH = Path("evals/datasets/cache_pairs_v1.jsonl")
REPORT_DIR = Path("evals/reports/cache-calibration")
# 0.90 .. 0.99 in steps of 0.01, plus 0.995 (the zero-false-hit point may lie above 0.99).
THRESHOLDS = (*(round(0.90 + 0.01 * i, 2) for i in range(10)), 0.995)
# bge-m3 revision of the ml compose profile (docker-compose.yml, EMBEDDING_REVISION).
BGE_M3_REVISION = "9a0624b896d81da7492a910ffa53731274b6cf3d"
CATEGORIES = (
    "paraphrase",
    "number",
    "antonym",
    "negation",
    "language",
    "different_question",
)
RULESETS = (
    "cosine",
    "+numbers",
    "+numbers+language",
    "+numbers+language+negation",
    "+numbers+language+negation+direction",
)
PRODUCTION = "+numbers+language"


@dataclass(frozen=True, slots=True)
class Pair:
    id: str
    category: str
    a: str
    b: str
    expected: str
    note: str


@dataclass(frozen=True, slots=True)
class Scored:
    pair: Pair
    cosine: float
    same_numbers: bool
    same_language: bool
    same_negation: bool
    same_direction: bool
    language_a: str
    language_b: str


def load_pairs(path: Path) -> list[Pair]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [Pair(**json.loads(line)) for line in lines if line.strip()]


def cosine(u: Sequence[float], v: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(u, v, strict=True))
    return dot / (math.sqrt(sum(x * x for x in u)) * math.sqrt(sum(y * y for y in v)))


def score(pair: Pair, ea: Sequence[float], eb: Sequence[float]) -> Scored:
    la, lb = detect_language(pair.a), detect_language(pair.b)
    return Scored(
        pair=pair,
        cosine=cosine(ea, eb),
        same_numbers=query_signature(pair.a, la) == query_signature(pair.b, lb),
        same_language=la == lb,
        same_negation=negation_signature(pair.a) == negation_signature(pair.b),
        same_direction=direction_signature(pair.a) == direction_signature(pair.b),
        language_a=la,
        language_b=lb,
    )


RULES: dict[str, Callable[[Scored], bool]] = {
    "cosine": lambda s: True,
    "+numbers": lambda s: s.same_numbers,
    "+numbers+language": lambda s: s.same_numbers and s.same_language,
    "+numbers+language+negation": lambda s: s.same_numbers and s.same_language and s.same_negation,
    "+numbers+language+negation+direction": lambda s: (
        s.same_numbers and s.same_language and s.same_negation and s.same_direction
    ),
}


def hits(items: Sequence[Scored], threshold: float, ruleset: str) -> list[Scored]:
    rule = RULES[ruleset]
    return [s for s in items if s.cosine >= threshold and rule(s)]


def sweep(items: Sequence[Scored]) -> dict[str, list[dict[str, Any]]]:
    """Per rule set and threshold: hit rate on positives, false hits per negative category."""
    result: dict[str, list[dict[str, Any]]] = {}
    positives = [s for s in items if s.pair.expected == "hit"]
    for ruleset in RULESETS:
        rows = []
        for t in THRESHOLDS:
            hit = {s.pair.id for s in hits(items, t, ruleset)}
            per_category = {
                c: sum(s.pair.id in hit for s in items if s.pair.category == c) for c in CATEGORIES
            }
            false_hits = sorted(
                s.pair.id for s in items if s.pair.expected == "miss" and s.pair.id in hit
            )
            rows.append(
                {
                    "threshold": t,
                    "hit_rate": round(per_category["paraphrase"] / len(positives), 4),
                    "false_hits": len(false_hits),
                    "per_category": per_category,
                    "false_hit_ids": false_hits,
                }
            )
        result[ruleset] = rows
    return result


def choose(rows: Sequence[dict[str, Any]]) -> float | None:
    """The lowest grid threshold with zero false hits; None if no threshold works. No extra
    margin: the grid point already lies above the highest passing negative (``max_negative``)."""
    zero = [r["threshold"] for r in rows if r["false_hits"] == 0]
    return min(zero) if zero else None


def max_negative(items: Sequence[Scored], ruleset: str) -> float | None:
    """The highest cosine of a negative pair the rules let through: the zero-false-hit
    threshold must lie above it."""
    rule = RULES[ruleset]
    values = [s.cosine for s in items if s.pair.expected == "miss" and rule(s)]
    return round(max(values), 4) if values else None


def category_stats(items: Sequence[Scored]) -> dict[str, dict[str, float]]:
    stats = {}
    for c in CATEGORIES:
        values = sorted(s.cosine for s in items if s.pair.category == c)
        if values:
            stats[c] = {
                "n": len(values),
                "min": round(values[0], 4),
                "median": round(values[len(values) // 2], 4),
                "max": round(values[-1], 4),
            }
    return stats


def render(
    items: Sequence[Scored],
    table: dict[str, list[dict[str, Any]]],
    chosen: float | None,
    dataset: str = PAIRS_PATH.stem,
) -> str:
    out = [f"# Semantic cache threshold calibration ({dataset}, bge-m3)", ""]
    out.append(f"Lowest zero-false-hit threshold, production rules ({PRODUCTION}): **{chosen}**")
    out.append("")
    if dataset == PAIRS_PATH.stem:
        out.append(f"In-sample: chosen and evaluated on the same {len(items)} hand-written pairs.")
    else:
        out.append(
            f"Out-of-sample: {len(items)} pairs written independently of {PAIRS_PATH.stem} "
            "and committed before this measurement; the thresholds were not tuned on them."
        )
    out += ["", "## Zero-false-hit point per rule set", ""]
    out.append(
        "| rules | highest passing negative | lowest zero-FH threshold | paraphrase hit rate |"
    )
    out.append("|---|---:|---:|---:|")
    for ruleset in RULESETS:
        best = choose(table[ruleset])
        rate = next((r["hit_rate"] for r in table[ruleset] if r["threshold"] == best), None)
        out.append(f"| {ruleset} | {max_negative(items, ruleset)} | {best} | {rate} |")
    out += ["", "## Cosine distribution per category", ""]
    out.append("| category | n | min | median | max |")
    out.append("|---|---:|---:|---:|---:|")
    for c, st in category_stats(items).items():
        out.append(f"| {c} | {st['n']} | {st['min']} | {st['median']} | {st['max']} |")
    header = "| threshold | hit rate (paraphrase) | false hits | " + " | ".join(CATEGORIES) + " |"
    for ruleset in RULESETS:
        out += ["", f"## Rules: {ruleset}", "", header, "|" + "---:|" * (3 + len(CATEGORIES))]
        for r in table[ruleset]:
            cells = " | ".join(str(r["per_category"][c]) for c in CATEGORIES)
            out.append(
                f"| {r['threshold']:.3f} | {r['hit_rate']:.3f} | {r['false_hits']} | {cells} |"
            )
    out += ["", "## Pairs (sorted by cosine)", ""]
    out.append(
        "| id | category | cosine | numbers equal | lang a/b | negation equal | "
        "direction equal | a | b |"
    )
    out.append("|---|---|---:|:-:|:-:|:-:|:-:|---|---|")
    for s in sorted(items, key=lambda x: -x.cosine):
        out.append(
            f"| {s.pair.id} | {s.pair.category} | {s.cosine:.4f} | "
            f"{'y' if s.same_numbers else 'n'} | {s.language_a}/{s.language_b} | "
            f"{'y' if s.same_negation else 'n'} | {'y' if s.same_direction else 'n'} | "
            f"{s.pair.a} | {s.pair.b} |"
        )
    return "\n".join(out) + "\n"


async def embed_all(settings: Settings, texts: Sequence[str]) -> list[list[float]]:
    provider = build_embedding_provider(settings)
    return [await provider.embed_query(t) for t in texts]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pairs", type=Path, default=PAIRS_PATH)
    parser.add_argument("--out", type=Path, default=REPORT_DIR)
    parser.add_argument("--revision", default=BGE_M3_REVISION)
    args = parser.parse_args(argv)

    pairs = load_pairs(args.pairs)
    settings = Settings(
        _env_file=None,
        embedding_provider=EmbeddingProviderName.SENTENCE_TRANSFORMERS,
        embedding_revision=args.revision,
        device="cpu",
    )
    texts = sorted({t for p in pairs for t in (p.a, p.b)})
    vectors = dict(zip(texts, asyncio.run(embed_all(settings, texts)), strict=True))
    items = [score(p, vectors[p.a], vectors[p.b]) for p in pairs]
    table = sweep(items)
    chosen = choose(table[PRODUCTION])

    args.out.mkdir(parents=True, exist_ok=True)
    report = {
        "model": f"{settings.embedding_model}@{args.revision}",
        "pairs": str(args.pairs),
        "n": len(items),
        "chosen_threshold": chosen,
        "zero_false_hit": {
            r: {"threshold": choose(table[r]), "max_negative": max_negative(items, r)}
            for r in RULESETS
        },
        "category_stats": category_stats(items),
        "sweep": table,
        "items": [
            {**asdict(s.pair), **{k: v for k, v in asdict(s).items() if k != "pair"}} for s in items
        ],
    }
    (args.out / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    markdown = render(items, table, chosen, args.pairs.stem)
    (args.out / "summary.md").write_text(markdown, encoding="utf-8")
    sys.stdout.write(markdown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
