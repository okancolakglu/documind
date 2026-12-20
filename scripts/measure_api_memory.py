"""Measure the API's memory inside a container with the production models loaded.

    uv run python scripts/measure_api_memory.py --image documind:ml-measure
    uv run python scripts/measure_api_memory.py --limit 3g --concurrency 5 --rounds 3

Steps: create a scratch database ``documind_apimem_*`` on the compose Postgres, migrate it and
ingest the eval corpus from the host (bge-m3 vectors come from the eval embedding cache, so the
host does not need to load the model); start the API image on the compose network with real
bge-m3 embeddings, the gte reranker and the fake LLM (the LLM runs outside the API, in Ollama or
a paid service, so it is not part of this budget); then read the container's cgroup memory:

* ``startup``: after ``/health`` answers (models load lazily);
* ``idle``: after one warm-up query, so both models are resident;
* ``load``: ``memory.peak`` after ``--rounds`` waves of ``--concurrency`` parallel
  ``POST /v1/query`` requests.

``--limit`` runs with ``--memory`` and no swap, to check a ``mem_limit`` candidate; an OOM kill
shows up as exit 137 and failed requests. The database and the container are always removed.
"""

from __future__ import annotations

import argparse
import asyncio
import subprocess
import sys
import time
import uuid
from pathlib import Path

import httpx
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evals.corpus import DATASET_PATH
from evals.dataset import load
from evals.harness import ingest_corpus
from evals.preview import cached_bge_m3
from evals.runner import OVERLAP_RATIO, TARGET_TOKENS
from scripts.measure_worker_memory import admin, migrate

from documind.providers.tokenizers.counters import tiktoken_counter

EMBEDDING_REVISION = "5617a9f61b028005a4858fdac845db406aefb181"


def docker(*args: str) -> str:
    done = subprocess.run(["docker", *args], capture_output=True, text=True, check=False)  # noqa: S603, S607
    if done.returncode != 0:
        msg = f"docker {' '.join(args[:2])} failed: {done.stderr.strip()[-500:]}"
        raise RuntimeError(msg)
    return done.stdout.strip()


def cgroup_mib(container: str, name: str) -> float:
    return int(docker("exec", container, "cat", f"/sys/fs/cgroup/{name}")) / 2**20


async def ingest(url: str) -> dict[str, uuid.UUID]:
    engine = create_async_engine(url)
    try:
        sessions = async_sessionmaker(engine, expire_on_commit=False)
        collections, stats = await ingest_corpus(
            sessions,
            embeddings=cached_bge_m3(),
            tokenizer=tiktoken_counter("cl100k_base"),
            target_tokens=TARGET_TOKENS,
            overlap_ratio=OVERLAP_RATIO,
        )
        if stats.failed:
            raise RuntimeError(f"ingestion failed: {stats.failed}")
        return collections
    finally:
        await engine.dispose()


async def wait_healthy(base: str, wait_seconds: float) -> None:
    deadline = time.monotonic() + wait_seconds
    async with httpx.AsyncClient(base_url=base, timeout=5) as client:
        while time.monotonic() < deadline:
            try:
                if (await client.get("/health")).status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            await asyncio.sleep(1)
    raise RuntimeError("API did not become healthy")


async def query_wave(
    base: str, items: list[tuple[str, uuid.UUID]]
) -> tuple[list[int], list[float]]:
    async with httpx.AsyncClient(base_url=base, timeout=600) as client:

        async def one(question: str, collection: uuid.UUID) -> tuple[int, float]:
            started = time.perf_counter()
            try:
                response = await client.post(
                    "/v1/query", json={"question": question, "collection_id": str(collection)}
                )
                code = response.status_code
            except httpx.HTTPError:
                code = -1
            return code, time.perf_counter() - started

        results = await asyncio.gather(*(one(q, c) for q, c in items))
    return [c for c, _ in results], [s for _, s in results]


def run_api(args: argparse.Namespace, db: str) -> str:
    cmd = [
        "run", "-d",
        "--network", args.network,
        "-p", f"{args.port}:8000",
        "-e", f"DATABASE_URL=postgresql+asyncpg://documind:documind@postgres:5432/{db}",
        "-e", "REDIS_URL=redis://redis:6379/0",
        "-e", "EMBEDDING_PROVIDER=sentence_transformers",
        "-e", f"EMBEDDING_REVISION={EMBEDDING_REVISION}",
        "-e", "RERANKER_PROVIDER=cross_encoder",
        "-e", "LLM_PROVIDER=fake",
        "-e", "HF_HUB_OFFLINE=1",
        "-e", "TOKENIZERS_PARALLELISM=false",
        "-e", "LOG_LEVEL=WARNING",
        "-v", f"{args.hf_cache}:/app/.cache/huggingface:ro",
    ]  # fmt: skip
    if args.limit:
        cmd += ["--memory", args.limit, "--memory-swap", args.limit]
    return docker(*cmd, args.image)


async def measure(args: argparse.Namespace) -> int:
    db = f"documind_apimem_{uuid.uuid4().hex[:8]}"
    db_url = args.server_url.rsplit("/", 1)[0] + f"/{db}"
    base = f"http://localhost:{args.port}"
    container = ""
    await admin(args.server_url, f'CREATE DATABASE "{db}"')
    try:
        await asyncio.to_thread(migrate, db_url)
        print("ingesting corpus on the host (cached bge-m3 vectors)", file=sys.stderr)
        collections = await ingest(db_url)
        questions = [(q.question, collections[q.collection]) for q in load(DATASET_PATH)]
        container = run_api(args, db)
        await wait_healthy(base, wait_seconds=300)
        startup = cgroup_mib(container, "memory.current")
        codes, _ = await query_wave(base, questions[:1])
        if codes != [200]:
            raise RuntimeError(
                f"warm-up query failed: {codes}; logs: {docker('logs', container)[-1500:]}"
            )
        idle = cgroup_mib(container, "memory.current")
        idle_peak = cgroup_mib(container, "memory.peak")
        all_codes: list[int] = []
        seconds: list[float] = []
        for wave in range(args.rounds):
            start = (wave * args.concurrency) % len(questions)
            items = [questions[(start + i) % len(questions)] for i in range(args.concurrency)]
            codes, secs = await query_wave(base, items)
            all_codes += codes
            seconds += secs
        state = docker(
            "inspect", "-f", "{{.State.Status}} {{.State.ExitCode}} {{.State.OOMKilled}}", container
        )
        running = state.startswith("running")
        peak = cgroup_mib(container, "memory.peak") if running else float("nan")
        after = cgroup_mib(container, "memory.current") if running else float("nan")
    finally:
        if container:
            docker("rm", "-f", container)
        await admin(args.server_url, f'DROP DATABASE IF EXISTS "{db}" WITH (FORCE)')

    ok = sum(c == 200 for c in all_codes)
    seconds.sort()
    print(
        "| limit | startup MiB | idle MiB (peak) | load peak MiB | after MiB | ok | p50 s "
        "| max s | state |"
    )
    print("|---|---|---|---|---|---|---|---|---|")
    print(
        f"| {args.limit or 'none'} | {startup:.0f} | {idle:.0f} ({idle_peak:.0f}) | {peak:.0f} | "
        f"{after:.0f} | {ok}/{len(all_codes)} | {seconds[len(seconds) // 2]:.1f} | "
        f"{seconds[-1]:.1f} | {state} |"
    )
    return 0 if ok == len(all_codes) else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--image", default="documind:ml-measure")
    parser.add_argument("--limit", help="docker --memory value, e.g. 3g")
    parser.add_argument("--concurrency", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--port", type=int, default=8011)
    parser.add_argument("--network", default="documind-rag_default")
    parser.add_argument("--hf-cache", default=str(Path.home() / ".cache" / "huggingface"))
    parser.add_argument(
        "--server-url", default="postgresql+asyncpg://documind:documind@localhost:5432/postgres"
    )
    return asyncio.run(measure(parser.parse_args(argv)))


if __name__ == "__main__":
    sys.exit(main())
