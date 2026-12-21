"""RAM watchdog for demos and measurements on a small machine: stops listed processes in time.

    uv run python scripts/ram_watchdog.py PIDFILE LOG [--floor-gb 0.5] [--commit-floor-gb 1.0]

PIDFILE holds one PID per line, the processes *you* started (API, worker, load test). It is
re-read on every sample, so PIDs can be appended while the watchdog runs. When available RAM
falls below ``--floor-gb``, or the Windows commit headroom (limit - used) below
``--commit-floor-gb``, every listed process and its children are killed (a venv launcher
starts the real Python as a child) and the watchdog exits with code 2. The commit guard exists
because commit can run out while RAM is still available: loading qwen3.5:4b next to the API
took commit to 24.24 / 24.21 GB with 1.04 GB of RAM still available
(docs/results/hardware-limit-4d21daf/). It never touches a
process that is not listed, Ollama included: unloading a model is a decision, not a reflex.

Every 5 s it logs the window's lowest available RAM, the highest commit charge (used / limit)
and the highest resident size of the LLM runner (``llama-server``, whose prompt cache grows per
query), see ``_memory.py``. The procedure around it is in docs/demo-runbook.md.
"""

from __future__ import annotations

import argparse
import contextlib
import sys
import time
from collections.abc import Callable
from pathlib import Path

import psutil
from _memory import MemorySample, sample


def listed_pids(pidfile: Path) -> list[int]:
    if not pidfile.exists():
        return []
    return [int(p) for p in pidfile.read_text().split() if p.strip().isdigit()]


def breach(now: MemorySample, floor_gb: float, commit_floor_gb: float) -> str | None:
    """Why the listed processes must be stopped now, or None if both guards hold."""
    if now.available_gb < floor_gb:
        return f"available {now.available_gb:.2f} GB < {floor_gb}"
    headroom = now.commit_limit_gb - now.commit_used_gb
    if headroom < commit_floor_gb:
        return f"commit headroom {headroom:.2f} GB < {commit_floor_gb}"
    return None


def kill_tree(pid: int) -> str:
    try:
        root = psutil.Process(pid)
    except psutil.NoSuchProcess:
        return f"{pid}: gone"
    victims = [*root.children(recursive=True), root]
    for proc in victims:
        with contextlib.suppress(psutil.NoSuchProcess):
            proc.kill()
    return f"{pid}: killed {len(victims)}"


def run(
    pidfile: Path,
    log: Path,
    floor_gb: float,
    commit_floor_gb: float = 1.0,
    interval: float = 0.25,
    probe: Callable[[], MemorySample] = sample,
) -> int:
    window = {"avail": float("inf"), "commit": 0.0, "limit": 0.0, "runner": 0.0}
    last = time.monotonic()
    with log.open("a", encoding="utf-8") as out:

        def write(line: str) -> None:
            out.write(f"{time.strftime('%H:%M:%S')} {line}\n")
            out.flush()

        write(f"watchdog start floor={floor_gb} GB commit_floor={commit_floor_gb} GB")
        while True:
            now = probe()
            window["avail"] = min(window["avail"], now.available_gb)
            window["commit"] = max(window["commit"], now.commit_used_gb)
            window["limit"] = now.commit_limit_gb
            window["runner"] = max(window["runner"], now.runner_rss_gb)
            reason = breach(now, floor_gb, commit_floor_gb)
            if reason is not None:
                pids = listed_pids(pidfile)
                write(f"BREACH {reason}; stopping {pids}")
                for pid in pids:
                    write(kill_tree(pid))
                return 2
            if time.monotonic() - last >= 5:
                write(
                    f"min_avail={window['avail']:.2f} GB "
                    f"max_commit={window['commit']:.2f}/{window['limit']:.2f} GB "
                    f"max_runner_rss={window['runner']:.2f} GB"
                )
                window = {"avail": float("inf"), "commit": 0.0, "limit": 0.0, "runner": 0.0}
                last = time.monotonic()
            time.sleep(interval)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("pidfile", type=Path)
    parser.add_argument("log", type=Path)
    parser.add_argument("--floor-gb", type=float, default=0.5, help="available RAM floor")
    parser.add_argument(
        "--commit-floor-gb", type=float, default=1.0, help="commit headroom floor (limit - used)"
    )
    args = parser.parse_args()
    return run(args.pidfile, args.log, args.floor_gb, args.commit_floor_gb)


if __name__ == "__main__":
    sys.exit(main())
