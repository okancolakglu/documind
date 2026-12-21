"""The RAM watchdog stops listed processes on low RAM *or* low commit headroom."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from _memory import MemorySample  # noqa: E402
from ram_watchdog import breach, run  # noqa: E402


def mem(available: float = 3.0, used: float = 15.0, limit: float = 24.0) -> MemorySample:
    return MemorySample(available, used, limit, runner_rss_gb=0.0)


def test_both_guards_hold() -> None:
    assert breach(mem(), floor_gb=0.5, commit_floor_gb=1.0) is None


def test_low_available_ram_breaches() -> None:
    assert breach(mem(available=0.4), 0.5, 1.0) == "available 0.40 GB < 0.5"


def test_low_commit_headroom_breaches_while_ram_is_available() -> None:
    # The measured case: commit at the limit with ~1 GB of RAM still available.
    reason = breach(mem(available=1.04, used=23.6, limit=24.21), 0.5, 1.0)
    assert reason == "commit headroom 0.61 GB < 1.0"


def test_headroom_exactly_at_the_floor_holds() -> None:
    assert breach(mem(used=23.0, limit=24.0), 0.5, 1.0) is None


def test_run_kills_listed_processes_on_commit_breach(tmp_path: Path) -> None:
    victim = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        pidfile = tmp_path / "pids.txt"
        pidfile.write_text(f"{victim.pid}\n")
        log = tmp_path / "watchdog.log"
        code = run(
            pidfile,
            log,
            floor_gb=0.5,
            commit_floor_gb=1.0,
            interval=0.01,
            probe=lambda: mem(used=23.5, limit=24.0),
        )
        assert code == 2
        assert victim.wait(timeout=10) != 0
        text = log.read_text(encoding="utf-8")
        assert "BREACH commit headroom 0.50 GB < 1.0" in text
        assert f"{victim.pid}: killed" in text
    finally:
        if victim.poll() is None:
            victim.kill()
