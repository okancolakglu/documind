"""Host memory probes shared by ``ram_watchdog.py`` and ``load_test.py``.

* **available RAM**: what a new allocation can get without paging (the watchdog floor);
* **commit charge** used / limit: memory the OS has promised, RAM + page file. A process can
  commit far more than it keeps resident (after a load-test cell the API held 6.4 GB of commit
  with a 0.2 GB working set), and at the limit allocations fail even with RAM free;
* **LLM runner RSS**: the resident set of ``llama-server`` / ``ollama`` processes. Ollama runs
  the model in a separate ``llama-server`` process whose host-RAM prompt cache grows with every
  distinct prompt (~225 MiB per RAG query measured, limit 8 GiB); a probe that only looks at
  processes named ``ollama*`` misses it.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import psutil

GIB = 1024**3
RUNNER_NAMES = ("llama-server", "ollama")


@dataclass(frozen=True, slots=True)
class MemorySample:
    available_gb: float
    commit_used_gb: float
    commit_limit_gb: float
    runner_rss_gb: float


if sys.platform == "win32":
    # Defined only on Windows, so mypy with ``--platform linux`` never sees ``windll``.
    import ctypes

    def _commit_windows() -> tuple[float, float]:
        class Status(ctypes.Structure):
            _fields_ = (
                ("length", ctypes.c_ulong),
                ("load", ctypes.c_ulong),
                ("total_phys", ctypes.c_ulonglong),
                ("avail_phys", ctypes.c_ulonglong),
                ("total_page", ctypes.c_ulonglong),
                ("avail_page", ctypes.c_ulonglong),
                ("total_virtual", ctypes.c_ulonglong),
                ("avail_virtual", ctypes.c_ulonglong),
                ("avail_extended", ctypes.c_ulonglong),
            )

        status = Status()
        status.length = ctypes.sizeof(Status)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
        # On Windows the "page file" totals are the commit limit and the uncommitted remainder.
        return (status.total_page - status.avail_page) / GIB, status.total_page / GIB


def _commit_linux() -> tuple[float, float]:
    info = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, value = line.split(":", 1)
        info[key] = int(value.split()[0]) * 1024
    return info["Committed_AS"] / GIB, info["CommitLimit"] / GIB


def runner_rss_gb() -> float:
    total = 0
    for proc in psutil.process_iter(["name", "memory_info"]):
        name = (proc.info.get("name") or "").lower()
        memory = proc.info.get("memory_info")
        if memory is not None and name.startswith(RUNNER_NAMES):
            total += memory.rss
    return total / GIB


def sample() -> MemorySample:
    if sys.platform == "win32":
        used, limit = _commit_windows()
    else:  # if/else, not a conditional expression: mypy then skips the other platform's branch
        used, limit = _commit_linux()
    return MemorySample(
        available_gb=psutil.virtual_memory().available / GIB,
        commit_used_gb=used,
        commit_limit_gb=limit,
        runner_rss_gb=runner_rss_gb(),
    )
