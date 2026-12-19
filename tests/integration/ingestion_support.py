"""Helpers shared by the ingestion integration tests."""

from __future__ import annotations

import hashlib
import uuid
from collections import Counter
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import anyio
from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from documind.domain.entities import ClaimedJob
from documind.providers.embeddings.fake import FakeEmbeddingProvider
from documind.providers.storage.local import LocalFileStorage
from documind.providers.tokenizers.counters import WhitespaceCounter
from documind.services.collections import CollectionService
from documind.services.ingestion.pipeline import IngestionPipeline
from documind.services.ingestion.upload import StagedUpload, UploadOutcome, UploadService
from documind.workers.ingestion_worker import IngestionWorker, JobProcessor
from tests.integration.conftest import EMBEDDING_DIM

MIME = {".pdf": "application/pdf", ".md": "text/markdown"}


def stage(directory: Path, filename: str, data: bytes) -> StagedUpload:
    path = directory / f"{uuid.uuid4().hex}.part"
    path.write_bytes(data)
    suffix = Path(filename).suffix.lower()
    try:
        data.decode("utf-8")
        is_utf8 = True
    except UnicodeDecodeError:
        is_utf8 = False
    return StagedUpload(
        path=path,
        filename=filename,
        content_type=MIME.get(suffix, "application/octet-stream"),
        size=len(data),
        sha256=hashlib.sha256(data).hexdigest(),
        head=data[:16],
        is_utf8=is_utf8,
        has_nul=b"\x00" in data,
    )


@dataclass
class CountingProcessor:
    """Wraps the real pipeline and counts how often each document is processed."""

    inner: JobProcessor
    delay_seconds: float = 0.0
    calls: Counter[uuid.UUID] = field(default_factory=Counter)

    async def process(self, job: ClaimedJob) -> object:
        self.calls[job.document_id] += 1
        if self.delay_seconds:
            await anyio.sleep(self.delay_seconds)  # widen the window for races
        return await self.inner.process(job)


@dataclass
class Env:
    url: str
    engine: AsyncEngine
    sessions: async_sessionmaker[AsyncSession]
    storage: LocalFileStorage
    staging: Path
    embeddings: FakeEmbeddingProvider = field(
        default_factory=lambda: FakeEmbeddingProvider(dim=EMBEDDING_DIM)
    )

    def uploads(self, max_attempts: int = 5) -> UploadService:
        return UploadService(self.sessions, self.storage, max_attempts=max_attempts)

    def collections(self) -> CollectionService:
        return CollectionService(self.sessions)

    def pipeline(self, **overrides: Any) -> IngestionPipeline:
        options: dict[str, Any] = {
            "storage": self.storage,
            "embeddings": self.embeddings,
            "tokenizer": WhitespaceCounter(),
            "target_tokens": 60,
            "overlap_ratio": 0.15,
        }
        options.update(overrides)
        return IngestionPipeline(self.sessions, **options)

    def worker(
        self,
        processor: JobProcessor | None = None,
        *,
        worker_id: str,
        sessions: async_sessionmaker[AsyncSession] | None = None,
        lease_seconds: float = 300,
    ) -> IngestionWorker:
        return IngestionWorker(
            sessions or self.sessions,
            processor or self.pipeline(),
            worker_id=worker_id,
            lease_seconds=lease_seconds,
            backoff_base_seconds=0.01,
            backoff_max_seconds=0.02,
            poll_interval_seconds=0.05,
        )

    async def upload(
        self, collection_id: uuid.UUID, filename: str, data: bytes, *, max_attempts: int = 5
    ) -> UploadOutcome:
        return await self.uploads(max_attempts).upload(
            collection_id, stage(self.staging, filename, data)
        )

    async def scalar(self, sql: str, **params: Any) -> Any:
        async with self.sessions() as session:
            return await session.scalar(text(sql), params)

    async def rows(self, sql: str, **params: Any) -> list[Any]:
        async with self.sessions() as session:
            return list((await session.execute(text(sql), params)).all())

    async def execute(self, sql: str, **params: Any) -> None:
        async with self.sessions() as session, session.begin():
            await session.execute(text(sql), params)

    async def expire_leases(self) -> None:
        await self.execute(
            "UPDATE ingestion_jobs SET locked_at = now() - interval '1 hour' "
            "WHERE status = 'RUNNING'"
        )


@asynccontextmanager
async def ingestion_env(url: str, tmp_path: Path) -> AsyncIterator[Env]:
    engine = create_async_engine(url, pool_size=10)
    try:
        yield Env(
            url=url,
            engine=engine,
            sessions=async_sessionmaker(engine, expire_on_commit=False),
            storage=LocalFileStorage(tmp_path / "storage"),
            staging=_mkdir(tmp_path / "staging"),
        )
    finally:
        await engine.dispose()


def _mkdir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def markdown(title: str, *paragraphs: str) -> bytes:
    body = "\n\n".join(paragraphs)
    return f"# {title}\n\n{body}\n".encode()


def numbered_doc(n: int) -> bytes:
    return markdown(f"Belge {n}", f"Bu {n} numaralı belgedir. İçerik ılık ve ışıklıdır.")


Predicate = Callable[[], Any]
