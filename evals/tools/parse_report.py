"""Parsing quality per corpus document: chunk count, empty section paths, leaked page furniture.

    uv run python -m evals.tools.parse_report [--samples 2]

"Leaked furniture" is measured independently of the parser's own decisions. Repeated margin
lines (running headers and footers in the outer 15 % of the page, on at least 3 pages) and
"Page N" labels are collected from the *raw* PDF. The tool then counts how often that text
still occurs inside chunk content. A clean parse gives 0.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import defaultdict
from dataclasses import dataclass

import pymupdf

from documind.domain.entities import ChunkDraft
from evals.corpus import DOCUMENTS, CorpusDocument, chunk

BAND = 0.15
MIN_PAGES = 3
_LABEL = re.compile(r"\b(?:page|sayfa)\s+(?:\d+|[ivxlc]+)\b", re.IGNORECASE)


@dataclass(frozen=True)
class DocumentStats:
    document: str
    chunks: int
    empty_section_share: float
    leaked: int
    leaked_examples: tuple[str, ...]


def furniture_patterns(document: CorpusDocument) -> list[re.Pattern[str]]:
    pages_by_key: dict[str, set[int]] = defaultdict(set)
    with pymupdf.open(document.path) as pdf:  # type: ignore[no-untyped-call]
        for number, page in enumerate(pdf, start=1):
            height = page.rect.height
            for block in page.get_text("blocks"):
                text = " ".join(str(block[4]).split())
                in_band = block[1] / height <= BAND or block[3] / height >= 1 - BAND
                if in_band and 4 <= len(text) <= 120 and not _LABEL.fullmatch(text):
                    pages_by_key[re.sub(r"\d+", "#", text)].add(number)
    patterns = [
        re.compile(r"\s*".join(re.escape(p).replace("\\#", r"\d+") for p in key.split()))
        for key, pages in pages_by_key.items()
        if len(pages) >= MIN_PAGES
    ]
    return [*patterns, _LABEL]


def stats(document: CorpusDocument, drafts: list[ChunkDraft]) -> DocumentStats:
    patterns = furniture_patterns(document)
    leaked: list[str] = []
    for draft in drafts:
        flat = " ".join(draft.content.split())
        for pattern in patterns:
            leaked += [m.group(0) for m in pattern.finditer(flat)]
    empty = sum(1 for d in drafts if not d.section_path)
    return DocumentStats(
        document.filename,
        len(drafts),
        empty / len(drafts) if drafts else 0.0,
        len(leaked),
        tuple(dict.fromkeys(leaked))[:5],
    )


def preview(draft: ChunkDraft, width: int = 120) -> str:
    return " ".join(draft.content.split())[:width]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--samples", type=int, default=2)
    args = parser.parse_args(argv)
    print("| document | chunks | empty section_path | leaked furniture |")
    print("|---|---|---|---|")
    samples: dict[str, list[ChunkDraft]] = {}
    for document in DOCUMENTS:
        drafts = chunk(document)
        s = stats(document, drafts)
        examples = list(s.leaked_examples)
        share = f"{s.empty_section_share:.1%}"
        print(f"| {s.document} | {s.chunks} | {share} | {s.leaked} {examples} |")
        step = max(1, len(drafts) // (args.samples + 1))
        samples[document.filename] = [drafts[step * (i + 1)] for i in range(args.samples)]
    print()
    for filename, drafts in samples.items():
        for d in drafts:
            print(f"{filename} | p{d.page_start}-{d.page_end} | {d.section_path} | {preview(d)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
