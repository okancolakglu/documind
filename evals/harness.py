"""Eval infrastructure: an isolated database, corpus ingestion through the production pipeline,
and relevance labels for every stored chunk (ADR-0013)."""

from __future__ import annotations

import hashlib
import shutil
import tempfile
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import anyio.to_thread
from alembic import command
from alembic.config import Config
from sqlalchemy import make_url, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from documind.domain.ports import EmbeddingProvider, TokenCounter
from documind.providers.storage.local import LocalFileStorage
from documind.services.collections import CollectionService
from documind.services.ingestion.pipeline import IngestionPipeline
from documind.services.ingestion.upload import StagedUpload, UploadService
from documind.workers.ingestion_worker import IngestionWorker
from evals.corpus import COLLECTIONS, DOCUMENTS
from evals.dataset import Question
from evals.relevance import matched_gold

REPO_ROOT = Path(__file__).resolve().parents[1]


def eval_database_name(now: datetime | None = None) -> str:
    stamp = (now or datetime.now(UTC)).strftime("%Y%m%d_%H%M%S")
    return f"documind_eval_{stamp}_{uuid.uuid4().hex[:6]}"


async def _admin(url: str, sql: str) -> None:
    admin_url = make_url(url).set(database="postgres")
    engine = create_async_engine(admin_url, isolation_level="AUTOCOMMIT")
    try:
        async with engine.connect() as conn:
            await conn.execute(text(sql))
    finally:
        await engine.dispose()


def _migrate(url: str, embedding_dim: int) -> None:
    cfg = Config(str(REPO_ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(REPO_ROOT / "migrations"))
    cfg.attributes.update(url=url, embedding_dim=embedding_dim, configure_logging=False)
    command.upgrade(cfg, "head")


@asynccontextmanager
async def eval_database(
    server_url: str, *, embedding_dim: int, keep: bool = False
) -> AsyncIterator[str]:
    """Create ``documind_eval_<ts>``, migrate it to head, yield its URL, and drop it in
    ``finally``, so also when the run fails, unless ``keep``. ``WITH (FORCE)`` closes any
    connection still open, so a failed run cannot leave the database behind."""
    name = eval_database_name()
    url = make_url(server_url).set(database=name).render_as_string(hide_password=False)
    await _admin(server_url, f'CREATE DATABASE "{name}"')
    try:
        # Alembic's env runs its own event loop: keep it off this one.
        await anyio.to_thread.run_sync(_migrate, url, embedding_dim)
        yield url
    finally:
        if not keep:
            await _admin(server_url, f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')


@dataclass
class IngestStats:
    seconds: float = 0.0
    chunks: dict[str, int] = field(default_factory=dict)
    failed: list[str] = field(default_factory=list)


def _stage(path: Path, staging: Path) -> StagedUpload:
    target = staging / f"{uuid.uuid4().hex}.part"
    shutil.copyfile(path, target)
    data = target.read_bytes()
    return StagedUpload(
        path=target,
        filename=path.name,
        content_type="application/pdf",
        size=len(data),
        sha256=hashlib.sha256(data).hexdigest(),
        head=data[:16],
        is_utf8=False,
        has_nul=b"\x00" in data,
    )


async def ingest_corpus(
    sessions: async_sessionmaker[AsyncSession],
    *,
    embeddings: EmbeddingProvider,
    tokenizer: TokenCounter,
    target_tokens: int,
    overlap_ratio: float,
) -> tuple[dict[str, uuid.UUID], IngestStats]:
    """Ingest through upload -> job queue -> worker -> pipeline, i.e. the production path."""
    stats = IngestStats()
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="documind-eval-") as tmp:
        root = Path(tmp)
        storage = LocalFileStorage(root / "storage")
        staging = root / "staging"
        staging.mkdir()
        collections: dict[str, uuid.UUID] = {}
        for name, ts_config in COLLECTIONS.items():
            created = await CollectionService(sessions).create(
                name=f"eval-{name}", ts_config=ts_config
            )
            collections[name] = created.id
        uploads = UploadService(sessions, storage, max_attempts=1)
        for document in DOCUMENTS:
            await uploads.upload(collections[document.collection], _stage(document.path, staging))
        pipeline = IngestionPipeline(
            sessions,
            storage=storage,
            embeddings=embeddings,
            tokenizer=tokenizer,
            target_tokens=target_tokens,
            overlap_ratio=overlap_ratio,
        )
        worker = IngestionWorker(
            sessions,
            pipeline,
            lease_seconds=3600,
            backoff_base_seconds=1,
            backoff_max_seconds=1,
            poll_interval_seconds=0.1,
        )
        while await worker.run_once():
            pass
    async with sessions() as session:
        rows = await session.execute(
            text(
                "SELECT d.filename, d.status::text, coalesce(d.chunk_count, 0), d.error_message "
                "FROM documents d ORDER BY d.filename"
            )
        )
        for filename, status, count, error in rows:
            stats.chunks[filename] = int(count)
            if status != "READY":
                stats.failed.append(f"{filename}: {status} {error}")
    stats.seconds = time.perf_counter() - started
    return collections, stats


@dataclass(frozen=True, slots=True)
class StoredChunk:
    chunk_id: uuid.UUID
    document: str
    page_start: int
    page_end: int
    section_path: str | None
    content: str


async def load_chunks(
    sessions: async_sessionmaker[AsyncSession], collection_id: uuid.UUID
) -> list[StoredChunk]:
    async with sessions() as session:
        rows = await session.execute(
            text(
                "SELECT c.id, d.filename, c.page_start, c.page_end, c.section_path, c.content "
                "FROM chunks c JOIN documents d ON d.id = c.document_id "
                "WHERE c.collection_id = :c ORDER BY d.filename, c.chunk_index"
            ),
            {"c": collection_id},
        )
        return [StoredChunk(*row) for row in rows]


@dataclass(frozen=True, slots=True)
class Labels:
    """Which stored chunks satisfy which gold entries, for one question."""

    by_chunk: dict[uuid.UUID, frozenset[int]]
    total_relevant: int

    def matches(self, chunk_ids: list[uuid.UUID]) -> list[frozenset[int]]:
        return [self.by_chunk.get(c, frozenset()) for c in chunk_ids]


def label(question: Question, chunks: list[StoredChunk]) -> Labels:
    golds = question.golds
    by_chunk: dict[uuid.UUID, frozenset[int]] = {}
    for c in chunks:
        covered = matched_gold(
            golds, document=c.document, page_start=c.page_start, page_end=c.page_end, text=c.content
        )
        if covered:
            by_chunk[c.chunk_id] = frozenset(covered)
    return Labels(by_chunk, len(by_chunk))
