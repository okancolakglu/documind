"""Measure the ingestion worker's memory inside a container, per embedding batch size.

    uv run python scripts/measure_worker_memory.py --image documind:ml-measure --batches 8,16,32
    uv run python scripts/measure_worker_memory.py --batches 16 --limit 3g

For each batch size it creates a scratch database ``documind_memtest_*`` on the compose
Postgres, migrates it, runs ``scripts/ingest_local.py`` on the whole eval corpus inside a
container on the compose network, reads the container's cgroup ``memory.peak``, and drops the
database. ``--limit`` runs with ``--memory`` (and no swap) to check that the chosen
``mem_limit`` really is enough; the run exits 137 if the kernel OOM-kills it.

Why cgroup ``memory.peak`` and not only RSS: the limit Docker enforces is the cgroup's, and that
also counts page cache, such as the memory-mapped model weights. The process RSS peak
(``ru_maxrss``) is printed alongside it.
"""

from __future__ import annotations

import argparse
import asyncio
import re
import subprocess
import sys
import uuid
from pathlib import Path

from alembic import command
from alembic.config import Config
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

REPO = Path(__file__).resolve().parents[1]
CORPUS = REPO / "evals" / "datasets" / "corpus"
FILES = ("is_kanunu_4857.pdf", "kvkk_6698.pdf", "nist_csf_2_0.pdf", "nist_ai_rmf_1_0.pdf")


async def admin(url: str, sql: str) -> None:
    engine = create_async_engine(url, isolation_level="AUTOCOMMIT")
    try:
        async with engine.connect() as conn:
            await conn.execute(text(sql))
    finally:
        await engine.dispose()


def migrate(url: str) -> None:
    cfg = Config(str(REPO / "alembic.ini"))
    cfg.set_main_option("script_location", str(REPO / "migrations"))
    cfg.attributes.update(url=url, embedding_dim=1024, configure_logging=False)
    command.upgrade(cfg, "head")


def run_container(args: argparse.Namespace, db: str, batch: int) -> tuple[int, str]:
    inner = (
        "python /scripts/ingest_local.py --collection mem --ts-config simple "
        + " ".join(f"/corpus/{f}" for f in FILES)
        + "; status=$?; echo memory.peak=$(cat /sys/fs/cgroup/memory.peak); exit $status"
    )
    cmd = [
        "docker", "run", "--rm",
        "--network", args.network,
        "-e", f"DATABASE_URL=postgresql+asyncpg://documind:documind@postgres:5432/{db}",
        "-e", "EMBEDDING_PROVIDER=sentence_transformers",
        "-e", f"EMBEDDING_BATCH_SIZE={batch}",
        "-e", "HF_HUB_OFFLINE=1",
        "-e", "TOKENIZERS_PARALLELISM=false",
        "-v", f"{args.hf_cache}:/app/.cache/huggingface:ro",
        "-v", f"{CORPUS}:/corpus:ro",
        "-v", f"{REPO / 'scripts'}:/scripts:ro",
    ]  # fmt: skip
    if args.limit:
        cmd += ["--memory", args.limit, "--memory-swap", args.limit]
    cmd += ["--entrypoint", "sh", args.image, "-c", inner]
    done = subprocess.run(cmd, capture_output=True, text=True, check=False)  # noqa: S603
    return done.returncode, done.stdout + done.stderr


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--image", default="documind:ml-measure")
    parser.add_argument("--batches", default="8,16,32")
    parser.add_argument("--limit", help="docker --memory value, e.g. 3g")
    parser.add_argument("--network", default="documind-rag_default")
    parser.add_argument("--hf-cache", default=str(Path.home() / ".cache" / "huggingface"))
    parser.add_argument(
        "--server-url", default="postgresql+asyncpg://documind:documind@localhost:5432/postgres"
    )
    args = parser.parse_args(argv)

    print("| batch | limit | exit | memory.peak MiB | process RSS peak MiB | total s |")
    print("|---|---|---|---|---|---|")
    for batch in (int(b) for b in args.batches.split(",")):
        db = f"documind_memtest_{batch}_{uuid.uuid4().hex[:6]}"
        db_url = args.server_url.rsplit("/", 1)[0] + f"/{db}"
        asyncio.run(admin(args.server_url, f'CREATE DATABASE "{db}"'))
        try:
            migrate(db_url)
            code, output = run_container(args, db, batch)
        finally:
            asyncio.run(admin(args.server_url, f'DROP DATABASE IF EXISTS "{db}" WITH (FORCE)'))
        peak = re.search(r"memory\.peak=(\d+)", output)
        rss = [float(x) for x in re.findall(r"rss_peak=(\d+)MB", output)]
        totals = [float(x) for x in re.findall(r"total=([\d.]+)s", output)]
        peak_mib = f"{int(peak.group(1)) / 2**20:.0f}" if peak else "—"
        print(
            f"| {batch} | {args.limit or 'none'} | {code} | {peak_mib} | "
            f"{max(rss) if rss else '—'} | {sum(totals):.1f} |"
        )
        if code != 0:
            print(output[-1500:], file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
