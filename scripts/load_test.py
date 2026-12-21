"""Load test: latency and throughput of ``POST /v1/query`` at 1, 2 and 4 concurrent clients.

    # keys come from the environment, never the command line (process lists are readable)
    LOADTEST_API_KEY=... LOADTEST_ADMIN_KEY=... uv run python scripts/load_test.py \
        --api-url http://127.0.0.1:8001 --collections tr=mevzuat-tr,en=nist-en \
        --ollama-log "%LOCALAPPDATA%/Ollama/server.log" --out evals/reports/load-test

**Questions.** The answerable questions of qa_v1 and qa_holdout_v1 (32). Every cell sends each
question once: no question repeats inside a cell.

**Cells.** Concurrency 1, 2 and 4, each with L1 off and L1 on, 60 s apart:

* *L1 off*: ``bypass_cache=true`` with the admin key (ADR-0015), so every request runs embed,
  retrieval, rerank, the LLM and the guards.
* *L1 on*: an unmeasured fill round first sends the 32 questions without bypass (admin key),
  then the cell sends them again with the client key. Refused answers are never cached, so
  they stay misses; the status counts show it.

**The LLM runner's prompt cache.** Ollama's ``llama-server`` keeps every distinct prompt in a
host-RAM cache (~225 MiB per RAG query measured, limit 8 GiB, not configurable through
Ollama). So requests go in batches of 8; before a batch that follows LLM work the model is
unloaded (``ollama stop``, which empties the cache) and reloaded by one warm-up request. The
unload, load and warm-up are *not* in the latency numbers; they are reported per cell. The
batches also cut the queue at every 8 requests, a small optimistic bias for c=4.

**Validity.** A cell with any 429 is invalid: the rate limit is never loosened for the test.
Below ``--min-free-gb`` available RAM the run stops after the requests in flight.

**Reading it.** ``OLLAMA_NUM_PARALLEL=1`` runs one generation at a time, so more clients
should leave requests/s flat and grow the waiting time; the table shows both. Percentiles are
linear interpolation (Postgres ``percentile_cont``); with n=32 the p95 sits between the 2nd
and the 3rd slowest request. Needs no paid API.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import subprocess
import sys
import threading
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import httpx
from _memory import sample

DATASETS = (Path("evals/datasets/qa_v1.jsonl"), Path("evals/datasets/qa_holdout_v1.jsonl"))
CONCURRENCY = (1, 2, 4)
CACHE_STATE = re.compile(r"cache state: (\d+) prompts, ([\d.]+) MiB")


@dataclass
class Result:
    qid: str
    batch: int
    http_status: int
    client_ms: float
    cache_status: str = ""
    verdict: str = ""
    server_ms: float | None = None
    llm_ms: float | None = None


@dataclass
class Cell:
    name: str
    concurrency: int
    l1: bool
    results: list[Result] = field(default_factory=list)
    busy_s: float = 0.0  # wall time of the measured batches only
    reloads: list[dict[str, float]] = field(default_factory=list)
    min_available_gb: float = float("inf")
    max_commit_gb: float = 0.0
    commit_limit_gb: float = 0.0
    max_runner_rss_gb: float = 0.0
    max_prompt_cache_mib: float = 0.0
    invalid: str = ""


def percentile(values: Sequence[float], q: float) -> float:
    ordered = sorted(values)
    rank = (len(ordered) - 1) * q
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


def pct(values: Sequence[float], q: float) -> int | None:
    return round(percentile(values, q)) if values else None


class Monitor:
    """Samples memory in a thread; the current cell holds the extremes while it runs."""

    def __init__(self, floor_gb: float) -> None:
        self.floor_gb = floor_gb
        self.breached = threading.Event()
        self.cell: Cell | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def record(self, cell: Cell | None) -> None:
        now = sample()
        if cell is not None:
            cell.min_available_gb = min(cell.min_available_gb, now.available_gb)
            cell.max_commit_gb = max(cell.max_commit_gb, now.commit_used_gb)
            cell.commit_limit_gb = now.commit_limit_gb
            cell.max_runner_rss_gb = max(cell.max_runner_rss_gb, now.runner_rss_gb)
        if now.available_gb < self.floor_gb:
            self.breached.set()

    def _run(self) -> None:
        while not self._stop.is_set():
            self.record(self.cell)
            time.sleep(0.25)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()


class Runner:
    """Unloads and reloads the generator so its prompt cache starts empty."""

    def __init__(self, url: str, model: str, num_ctx: int, log: Path | None) -> None:
        self.url, self.model, self.num_ctx, self.log = url, model, num_ctx, log

    async def reload(self, client: httpx.AsyncClient) -> dict[str, float]:
        started = time.perf_counter()
        await asyncio.to_thread(
            subprocess.run, ["ollama", "stop", self.model], check=False, capture_output=True
        )
        for _ in range(120):  # the runner exits asynchronously
            loaded = (await client.get(f"{self.url}/api/ps")).json().get("models", [])
            if not any(m.get("name") == self.model for m in loaded):
                break
            await asyncio.sleep(0.25)
        unloaded = time.perf_counter()
        body = {
            "model": self.model,
            "messages": [{"role": "user", "content": "hi"}],
            "stream": False,
            "think": False,
            "options": {"num_ctx": self.num_ctx},
        }
        reply = (await client.post(f"{self.url}/api/chat", json=body, timeout=300)).json()
        return {
            "unload_s": round(unloaded - started, 2),
            "load_s": round(reply.get("load_duration", 0) / 1e9, 2),
            "warmup_s": round(time.perf_counter() - unloaded, 2),
        }

    def prompt_cache_mib(self) -> float:
        if self.log is None or not self.log.exists():
            return 0.0
        with self.log.open("rb") as handle:
            handle.seek(max(0, self.log.stat().st_size - 200_000))
            tail = handle.read().decode("utf-8", errors="replace")
        matches = CACHE_STATE.findall(tail)
        return float(matches[-1][1]) if matches else 0.0


def load_questions() -> list[tuple[str, str, str]]:
    rows = [
        json.loads(line)
        for path in DATASETS
        for line in path.read_text(encoding="utf-8").splitlines()
    ]
    return [(r["id"], r["collection"], r["question"]) for r in rows if r["answerable"]]


def resolve_collections(client: httpx.Client, mapping: str) -> dict[str, str]:
    names = dict(part.split("=", 1) for part in mapping.split(","))
    page = client.get("/v1/collections", params={"limit": 100}).raise_for_status().json()
    found = {key: i["id"] for i in page["items"] for key, n in names.items() if i["name"] == n}
    if set(found) != set(names):
        raise SystemExit(f"collections not found: {sorted(set(names) - set(found))}")
    return found


async def send(
    client: httpx.AsyncClient, key: str, question: tuple[str, str, str], batch: int, bypass: bool
) -> Result:
    qid, text, collection = question
    body = {"question": text, "collection_id": collection, "bypass_cache": bypass}
    started = time.perf_counter()
    response = await client.post("/v1/query", json=body, headers={"X-API-Key": key})
    result = Result(qid, batch, response.status_code, (time.perf_counter() - started) * 1000)
    if response.status_code == 200:
        data = response.json()
        timings = data.get("timings") or {}
        result.cache_status = data["cache_status"]
        result.verdict = data["guardrail_verdict"]
        result.server_ms = timings.get("total")
        result.llm_ms = timings.get("llm")
    return result


async def run_cell(
    cell: Cell,
    questions: list[tuple[str, str, str]],
    *,
    client: httpx.AsyncClient,
    ollama: httpx.AsyncClient,
    runner: Runner,
    key: str,
    bypass: bool,
    batch_size: int,
    monitor: Monitor,
) -> None:
    monitor.cell = cell
    llm_used = True  # unknown history: start every cell from an empty prompt cache
    for batch_no, start in enumerate(range(0, len(questions), batch_size)):
        if monitor.breached.is_set():
            break
        if llm_used:
            cell.reloads.append(await runner.reload(ollama))
        batch = questions[start : start + batch_size]
        pending: asyncio.Queue[tuple[str, str, str]] = asyncio.Queue()
        for question in batch:
            pending.put_nowait(question)

        async def worker(no: int = batch_no, queue: asyncio.Queue[Any] = pending) -> None:
            while not queue.empty() and not monitor.breached.is_set():
                cell.results.append(await send(client, key, queue.get_nowait(), no, bypass))

        started = time.perf_counter()
        await asyncio.gather(*(worker() for _ in range(cell.concurrency)))
        cell.busy_s += time.perf_counter() - started
        monitor.record(cell)  # at least one sample per batch, however short
        llm_used = any(r.llm_ms is not None for r in cell.results if r.batch == batch_no)
        cell.max_prompt_cache_mib = max(cell.max_prompt_cache_mib, runner.prompt_cache_mib())
    monitor.cell = None
    if any(r.http_status == 429 for r in cell.results):
        cell.invalid = "429 received"
    elif monitor.breached.is_set():
        cell.invalid = f"available RAM below {monitor.floor_gb} GB, run stopped"
    elif len(cell.results) < len(questions):
        cell.invalid = "incomplete"


def summarise(cell: Cell) -> dict[str, Any]:
    ok = [r for r in cell.results if r.http_status == 200]
    client_ms = [r.client_ms for r in ok]
    server_ms = [r.server_ms for r in ok if r.server_ms is not None]
    llm_ms = [r.llm_ms for r in ok if r.llm_ms is not None]
    reload = {k: round(sum(r[k] for r in cell.reloads), 1) for k in ("unload_s", "load_s")}
    return {
        "cell": cell.name,
        "concurrency": cell.concurrency,
        "l1": cell.l1,
        "n": len(cell.results),
        "ok": len(ok),
        "http_errors": dict(Counter(r.http_status for r in cell.results if r.http_status != 200)),
        "p50_ms": pct(client_ms, 0.5),
        "p95_ms": pct(client_ms, 0.95),
        "max_ms": round(max(client_ms)) if client_ms else None,
        "server_p50_ms": pct(server_ms, 0.5),
        "llm_p50_ms": pct(llm_ms, 0.5),
        "requests_per_s": round(len(ok) / cell.busy_s, 3) if cell.busy_s else None,
        "cache_status": dict(Counter(r.cache_status for r in ok)),
        "verdicts": dict(Counter(r.verdict for r in ok)),
        "reloads": len(cell.reloads),
        "reload_total_s": reload,
        "min_available_gb": round(cell.min_available_gb, 2),
        "max_commit_gb": f"{cell.max_commit_gb:.2f}/{cell.commit_limit_gb:.2f}",
        "max_runner_rss_gb": round(cell.max_runner_rss_gb, 2),
        "max_prompt_cache_mib": round(cell.max_prompt_cache_mib),
        "valid": not cell.invalid,
        "invalid_reason": cell.invalid,
    }


def render(rows: Sequence[dict[str, Any]]) -> str:
    lines = [
        "| cell | n | p50 ms | p95 ms | max ms | server p50 | LLM p50 | req/s | cache | errors "
        "| reloads (unload/load s) | min avail RAM | max commit GB | max runner RSS "
        "| max prompt cache | valid |",
        "|" + "---|" * 16,
    ]
    for r in rows:
        cache = ", ".join(f"{k} {v}" for k, v in sorted(r["cache_status"].items()))
        totals = r["reload_total_s"]
        reload = f"{r['reloads']} ({totals['unload_s']}/{totals['load_s']})"
        valid = "yes" if r["valid"] else "NO: " + r["invalid_reason"]
        lines.append(
            f"| {r['cell']} | {r['n']} | {r['p50_ms']} | {r['p95_ms']} | {r['max_ms']} "
            f"| {r['server_p50_ms']} | {r['llm_p50_ms']} | {r['requests_per_s']} | {cache} "
            f"| {r['http_errors'] or '-'} | {reload} | {r['min_available_gb']} GB "
            f"| {r['max_commit_gb']} | {r['max_runner_rss_gb']} GB "
            f"| {r['max_prompt_cache_mib']} MiB | {valid} |"
        )
    lines += ["", "p95 with n=32 lies between the 2nd and 3rd slowest request."]
    return "\n".join(lines)


async def main_async(args: argparse.Namespace) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    client_key = os.environ.get("LOADTEST_API_KEY", "")
    admin_key = os.environ.get("LOADTEST_ADMIN_KEY", "")
    with httpx.Client(base_url=args.api_url, headers={"X-API-Key": client_key}) as sync:
        collections = resolve_collections(sync, args.collections)
    questions = [(qid, text, collections[c]) for qid, c, text in load_questions()]
    log = Path(os.path.expandvars(args.ollama_log)) if args.ollama_log else None
    runner = Runner(args.ollama_url, args.ollama_model, args.num_ctx, log)
    monitor = Monitor(args.min_free_gb)
    monitor.start()
    cells: list[Cell] = []
    timeout = httpx.Timeout(args.timeout, connect=5)
    async with (
        httpx.AsyncClient(base_url=args.api_url, timeout=timeout) as client,
        httpx.AsyncClient(timeout=timeout) as ollama,
    ):

        async def run(cell: Cell, key: str, *, bypass: bool) -> None:
            await run_cell(
                cell,
                questions,
                client=client,
                ollama=ollama,
                runner=runner,
                key=key,
                bypass=bypass,
                batch_size=args.batch,
                monitor=monitor,
            )
            cells.append(cell)
            print(json.dumps(summarise(cell), ensure_ascii=False), flush=True)

        plan = [(c, False) for c in CONCURRENCY] + [(c, True) for c in CONCURRENCY]
        for index, (concurrency, l1) in enumerate(plan):
            if index:
                await asyncio.sleep(args.pause)
            name = f"L1 {'on' if l1 else 'off'}, c={concurrency}"
            if l1:
                fill = Cell(f"fill for {name}", 1, l1=True)
                await run(fill, admin_key, bypass=False)
                if fill.invalid:
                    break
                await asyncio.sleep(args.pause)
            cell = Cell(name, concurrency, l1=l1)
            await run(cell, client_key if l1 else admin_key, bypass=not l1)
            if monitor.breached.is_set():
                break
    monitor.stop()
    return [summarise(c) for c in cells], {c.name: [asdict(r) for r in c.results] for c in cells}


def write_report(out: Path, rows: list[dict[str, Any]], results: dict[str, Any]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    raw = {"cells": rows, "results": results}
    (out / "load_test.json").write_text(json.dumps(raw, ensure_ascii=False, indent=2), "utf-8")
    (out / "load_test.md").write_text(render(rows) + "\n", "utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--api-url", default="http://127.0.0.1:8001")
    parser.add_argument("--collections", default="tr=mevzuat-tr,en=nist-en")
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--ollama-model", default="qwen3.5:4b")
    parser.add_argument("--num-ctx", type=int, default=8192, help="must match the API's request")
    parser.add_argument("--ollama-log", default="", help="llama-server log, for the cache size")
    parser.add_argument("--batch", type=int, default=8, help="requests between model reloads")
    parser.add_argument("--pause", type=float, default=60.0, help="seconds between cells")
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--min-free-gb", type=float, default=0.8)
    parser.add_argument("--out", default="evals/reports/load-test")
    args = parser.parse_args(argv)
    rows, results = asyncio.run(main_async(args))
    write_report(Path(args.out), rows, results)
    print(render(rows))
    return 0 if all(r["valid"] for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
