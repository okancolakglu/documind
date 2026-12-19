"""The frozen eval corpus and how it is chunked.

Each document belongs to one eval collection. Turkish and English documents live in separate
collections because the text-search configuration is per collection (ADR-0004, ADR-0011).
Chunking here uses the production parser, chunker and default settings, so gold relevance is
judged on the same chunks the retriever returns.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from documind.domain.entities import ChunkDraft, DocumentType
from documind.domain.text import fold_language_for
from documind.providers.tokenizers.counters import tiktoken_counter
from documind.services.ingestion.chunker import ChunkingRules, chunk_document
from documind.services.ingestion.markers import DEFAULT_STRUCTURAL_MARKERS, compile_markers
from documind.services.ingestion.parsers import parse

CORPUS_DIR = Path(__file__).resolve().parent / "datasets" / "corpus"
DATASET_PATH = Path(__file__).resolve().parent / "datasets" / "qa_v1.jsonl"

COLLECTIONS: dict[str, str] = {"tr": "turkish", "en": "english"}  # name -> ts_config


@dataclass(frozen=True, slots=True)
class CorpusDocument:
    filename: str
    collection: str  # key of COLLECTIONS

    @property
    def path(self) -> Path:
        return CORPUS_DIR / self.filename

    @property
    def ts_config(self) -> str:
        return COLLECTIONS[self.collection]


DOCUMENTS: tuple[CorpusDocument, ...] = (
    CorpusDocument("is_kanunu_4857.pdf", "tr"),
    CorpusDocument("kvkk_6698.pdf", "tr"),
    CorpusDocument("nist_csf_2_0.pdf", "en"),
    CorpusDocument("nist_ai_rmf_1_0.pdf", "en"),
)
BY_FILENAME = {d.filename: d for d in DOCUMENTS}


def chunk(
    document: CorpusDocument,
    *,
    tokenizer: str = "cl100k_base",
    target_tokens: int = 450,
    overlap_ratio: float = 0.15,
) -> list[ChunkDraft]:
    parsed = parse(document.path.read_bytes(), DocumentType.PDF)
    rules = ChunkingRules(
        compile_markers(DEFAULT_STRUCTURAL_MARKERS), fold_language_for(document.ts_config)
    )
    return chunk_document(
        parsed,
        count_tokens=tiktoken_counter(tokenizer).count,
        target_tokens=target_tokens,
        overlap_ratio=overlap_ratio,
        rules=rules,
    )


def chunk_all() -> Iterator[tuple[CorpusDocument, list[ChunkDraft]]]:
    for document in DOCUMENTS:
        yield document, chunk(document)
