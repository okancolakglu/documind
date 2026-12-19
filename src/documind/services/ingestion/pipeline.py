"""Ingestion pipeline: parse, chunk, embed, then the atomic swap (ADR-0002).

Everything expensive (reading the file, parsing, chunking, embedding) happens **outside** any
database transaction. Only the final swap runs in one short transaction:

    lock document → fence job (RUNNING + locked_by = me → SUCCEEDED)
    → delete old chunks → insert new chunks → document READY, version + 1
    → collections.corpus_version + 1

If anything in it fails, nothing changes: the old chunks keep being served.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

import anyio.to_thread
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from documind.core.errors import LeaseLostError, PermanentIngestionError, ProviderError
from documind.core.logging import get_logger
from documind.domain.entities import ChunkDraft, ClaimedJob, DocumentType, ParsedDocument
from documind.domain.ports import EmbeddingProvider, FileStorage, TokenCounter
from documind.domain.text import fold_case, fold_language_for
from documind.repositories import chunk_repo, collection_repo, document_repo, job_repo
from documind.services.ingestion.chunker import ChunkingRules, chunk_document
from documind.services.ingestion.markers import compile_markers
from documind.services.ingestion.parsers import parse

logger = get_logger(__name__)

type Parser = Callable[[bytes, DocumentType], ParsedDocument]
type Chunker = Callable[[ParsedDocument, ChunkingRules], list[ChunkDraft]]

_TYPE_BY_MIME = {t.mime_type: t for t in DocumentType}


@dataclass(frozen=True, slots=True)
class PipelineResult:
    outcome: Literal["indexed", "superseded", "document_deleted"]
    chunk_count: int = 0
    corpus_version: int | None = None
    document_version: int | None = None


class IngestionPipeline:
    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        *,
        storage: FileStorage,
        embeddings: EmbeddingProvider,
        tokenizer: TokenCounter,
        target_tokens: int,
        overlap_ratio: float,
        parser: Parser = parse,
        chunker: Chunker | None = None,
    ) -> None:
        self._sessions = session_factory
        self._storage = storage
        self._embeddings = embeddings
        self._parser = parser
        self._chunker: Chunker = chunker or (
            lambda doc, rules: chunk_document(
                doc,
                count_tokens=tokenizer.count,
                target_tokens=target_tokens,
                overlap_ratio=overlap_ratio,
                rules=rules,
            )
        )

    async def process(self, job: ClaimedJob) -> PipelineResult:
        async with self._sessions() as session:
            document = await document_repo.get(session, job.document_id)
            if document is None:
                return PipelineResult("document_deleted")
            settings = await collection_repo.chunking_settings(session, document.collection_id)
        processed_sha = document.content_sha256
        document_type = _TYPE_BY_MIME.get(document.mime_type)
        if document_type is None or settings is None:
            msg = f"cannot process document with MIME type {document.mime_type!r}"
            raise PermanentIngestionError(msg)
        ts_config, marker_patterns = settings
        rules = ChunkingRules(
            structural_markers=compile_markers(marker_patterns),
            fold_language=fold_language_for(ts_config),
        )

        data = await self._storage.get(document.storage_uri)
        parsed = await anyio.to_thread.run_sync(self._parser, data, document_type)
        drafts = await anyio.to_thread.run_sync(self._chunker, parsed, rules)
        if not drafts:
            msg = "document contains no extractable text (scanned PDFs need OCR, out of scope)"
            raise PermanentIngestionError(msg)

        vectors = await self._embeddings.embed_documents([d.embed_text for d in drafts])
        if len(vectors) != len(drafts):
            msg = f"embedding provider returned {len(vectors)} vectors for {len(drafts)} chunks"
            raise ProviderError(msg)

        language = fold_language_for(ts_config)
        rows = [
            _chunk_row(
                draft,
                vector,
                document.id,
                document.collection_id,
                ts_config,
                language,
                self._embeddings.model_name,
            )
            for draft, vector in zip(drafts, vectors, strict=True)
        ]
        return await self._swap(job, processed_sha, rows, parsed.page_count)

    async def _swap(
        self, job: ClaimedJob, processed_sha: str, rows: list[dict[str, Any]], page_count: int
    ) -> PipelineResult:
        async with self._sessions() as session, session.begin():
            document = await document_repo.get_for_update(session, job.document_id)
            if document is None:
                return PipelineResult("document_deleted")
            if not await job_repo.mark_succeeded(session, job.id, job.locked_by):
                msg = f"lease on job {job.id} was lost; discarding results"
                raise LeaseLostError(msg)
            if document.content_sha256 != processed_sha:
                # A newer version was uploaded while we worked; its own job will index it.
                return PipelineResult("superseded")
            await chunk_repo.replace_for_document(session, document.id, rows)
            version = await document_repo.mark_ready(
                session, document.id, page_count=page_count, chunk_count=len(rows)
            )
            corpus_version = await collection_repo.bump_corpus_version(
                session, document.collection_id
            )
        return PipelineResult("indexed", len(rows), corpus_version, version)


def _chunk_row(
    draft: ChunkDraft,
    vector: list[float],
    document_id: Any,
    collection_id: Any,
    ts_config: str,
    language: Any,
    model_name: str,
) -> dict[str, Any]:
    return {
        "document_id": document_id,
        "collection_id": collection_id,
        "chunk_index": draft.index,
        "content": draft.content,
        "section_path": draft.section_path,
        "search_section": fold_case(draft.section_path, language) if draft.section_path else None,
        "search_text": fold_case(draft.content, language),
        "page_start": draft.page_start,
        "page_end": draft.page_end,
        "token_count": draft.token_count,
        "embedding_model": model_name,
        "embedding": vector,
        "ts_config": ts_config,
        "metadata_": {},
    }
