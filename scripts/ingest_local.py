"""Ingest local files through the real upload → queue → worker path and report timings.

Uses the same UploadService, IngestionWorker and IngestionPipeline as the API and the worker
container, with providers chosen by settings (.env / environment). Example, real bge-m3:

    uv sync --extra ml
    EMBEDDING_PROVIDER=sentence_transformers \\
      uv run python scripts/ingest_local.py --collection mevzuat --ts-config turkish \\
      data/corpus/is_kanunu_4857.pdf

Reports parse, chunk and embed time per document, chunk count and peak process memory.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import time
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import anyio
import anyio.to_thread
from sqlalchemy import select, text

from documind.core.config import get_settings
from documind.core.logging import configure_logging
from documind.db.session import create_engine, create_session_factory
from documind.domain.entities import ChunkDraft, DocumentType, ParsedDocument
from documind.domain.ports import EmbeddingProvider
from documind.models import Collection
from documind.providers.factory import build_providers
from documind.services.collections import CollectionService
from documind.services.ingestion.chunker import ChunkingRules, chunk_document
from documind.services.ingestion.parsers import parse
from documind.services.ingestion.pipeline import IngestionPipeline
from documind.services.ingestion.upload import StagedUpload, UploadService
from documind.workers.ingestion_worker import IngestionWorker


def peak_memory_mb() -> float:
    """Peak resident memory of this process so far."""
    if sys.platform == "win32":
        import psutil  # installed with the ml extra

        return float(psutil.Process().memory_info().peak_wset) / (1024 * 1024)
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024  # KiB on Linux


class Timings:
    def __init__(self) -> None:
        self.stages: dict[str, float] = {}

    def add(self, stage: str, seconds: float) -> None:
        self.stages[stage] = self.stages.get(stage, 0.0) + seconds


class TimedEmbeddings:
    def __init__(self, inner: EmbeddingProvider, timings: Timings) -> None:
        self._inner = inner
        self._timings = timings
        self.model_name = inner.model_name
        self.dim = inner.dim

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        started = time.perf_counter()
        try:
            return await self._inner.embed_documents(texts)
        finally:
            self._timings.add("embed", time.perf_counter() - started)

    async def embed_query(self, text_: str) -> list[float]:
        return await self._inner.embed_query(text_)


def stage_file(path: Path, staging: Path) -> StagedUpload:
    data = path.read_bytes()
    target = staging / f"{uuid.uuid4().hex}.part"
    target.write_bytes(data)
    suffix = path.suffix.lower()
    return StagedUpload(
        path=target,
        filename=path.name,
        content_type="application/pdf" if suffix == ".pdf" else "text/markdown",
        size=len(data),
        sha256=hashlib.sha256(data).hexdigest(),
        head=data[:16],
        is_utf8=suffix != ".pdf",
        has_nul=b"\x00" in data,
    )


async def run(args: argparse.Namespace) -> int:
    settings = get_settings()
    configure_logging("WARNING", json_logs=False)
    started = time.perf_counter()
    providers = await anyio.to_thread.run_sync(build_providers, settings)
    load_s = time.perf_counter() - started
    print(
        f"providers: embeddings={providers.embeddings.model_name} dim={providers.embeddings.dim} "
        f"tokenizer={providers.tokenizer.name} load={load_s:.1f}s rss_peak={peak_memory_mb():.0f}MB"
    )
    engine = create_engine(settings)
    sessions = create_session_factory(engine)
    try:
        async with sessions() as session:
            existing = await session.scalar(
                select(Collection).where(Collection.name == args.collection)
            )
        collection = existing or await CollectionService(sessions).create(
            name=args.collection, ts_config=args.ts_config
        )
        uploads = UploadService(sessions, providers.storage, max_attempts=settings.job_max_attempts)
        staging = settings.storage_root / ".incoming"
        staging.mkdir(parents=True, exist_ok=True)

        for path in args.files:
            timings = Timings()

            def timed_parse(
                data: bytes, kind: DocumentType, t: Timings = timings
            ) -> ParsedDocument:
                t0 = time.perf_counter()
                try:
                    return parse(data, kind)
                finally:
                    t.add("parse", time.perf_counter() - t0)

            def timed_chunk(
                doc: ParsedDocument, rules: ChunkingRules, t: Timings = timings
            ) -> list[ChunkDraft]:
                t0 = time.perf_counter()
                try:
                    return chunk_document(
                        doc,
                        count_tokens=providers.tokenizer.count,
                        target_tokens=settings.chunk_target_tokens,
                        overlap_ratio=settings.chunk_overlap_ratio,
                        rules=rules,
                    )
                finally:
                    t.add("chunk", time.perf_counter() - t0)

            pipeline = IngestionPipeline(
                sessions,
                storage=providers.storage,
                embeddings=TimedEmbeddings(providers.embeddings, timings),
                tokenizer=providers.tokenizer,
                target_tokens=settings.chunk_target_tokens,
                overlap_ratio=settings.chunk_overlap_ratio,
                parser=timed_parse,
                chunker=timed_chunk,
            )
            worker = IngestionWorker(
                sessions,
                pipeline,
                lease_seconds=settings.job_lease_seconds,
                backoff_base_seconds=settings.job_backoff_base_seconds,
                backoff_max_seconds=settings.job_backoff_max_seconds,
                poll_interval_seconds=settings.worker_poll_interval_seconds,
            )
            outcome = await uploads.upload(collection.id, stage_file(path, staging))
            t0 = time.perf_counter()
            while await worker.run_once():
                pass
            total = time.perf_counter() - t0
            async with sessions() as session:
                row: Any = (
                    await session.execute(
                        text(
                            "SELECT status::text, page_count, chunk_count, "
                            "(SELECT round(avg(token_count)) FROM chunks WHERE document_id = d.id) "
                            "FROM documents d WHERE id = :id"
                        ),
                        {"id": outcome.document.id},
                    )
                ).one()
                version = await session.scalar(
                    text("SELECT corpus_version FROM collections WHERE id = :id"),
                    {"id": collection.id},
                )
            stages = " ".join(f"{k}={v:.1f}s" for k, v in timings.stages.items())
            print(
                f"{path.name}: status={row[0]} pages={row[1]} chunks={row[2]} avg_tokens={row[3]} "
                f"total={total:.1f}s [{stages}] corpus_version={version} "
                f"rss_peak={peak_memory_mb():.0f}MB"
            )
    finally:
        await providers.aclose()
        await engine.dispose()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--collection", required=True)
    parser.add_argument("--ts-config", choices=["simple", "turkish", "english"], default="simple")
    parser.add_argument("files", nargs="+", type=Path)
    return anyio.run(run, parser.parse_args())


if __name__ == "__main__":
    sys.exit(main())
