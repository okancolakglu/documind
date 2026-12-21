"""Available-RAM guard for the long eval stages (Phase 6): stop cleanly, resume later."""

from __future__ import annotations

import sys
import threading
from datetime import UTC, datetime
from pathlib import Path


class LowMemoryError(RuntimeError):
    """Raised before the next item when available RAM is below the floor."""


MEMINFO = Path("/proc/meminfo")

if sys.platform == "win32":
    # Defined only on Windows, so mypy with ``--platform linux`` (CI) never sees ``windll``.
    import ctypes

    class _MemoryStatus(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    def _available_windows() -> float:
        status = _MemoryStatus()
        status.dwLength = ctypes.sizeof(_MemoryStatus)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
        return float(status.ullAvailPhys) / 1024**3


def available_from_meminfo(path: Path) -> float:
    """``MemAvailable`` from a Linux ``/proc/meminfo`` file, in GiB.

    Raises ``NotImplementedError`` when the file or the field is missing (not Linux, or a
    kernel older than 3.14): an unknown value must not silently disable the RAM guard.
    """
    try:
        lines = path.read_text().splitlines()
    except FileNotFoundError:
        lines = []
    for line in lines:
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 1024**2
    msg = f"available RAM is read from GlobalMemoryStatusEx (Windows) or {path} (Linux)"
    raise NotImplementedError(msg)


def available_gb() -> float:
    """Available physical memory (free + reclaimable standby), as Task Manager reports it."""
    if sys.platform == "win32":
        return _available_windows()
    else:  # if/else, not an early return: mypy then skips the other platform's branch
        return available_from_meminfo(MEMINFO)


def check(floor_gb: float, log_path: Path, label: str) -> float:
    """Log available RAM to ``log_path`` and raise ``LowMemoryError`` below ``floor_gb``."""
    free = available_gb()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(f"{datetime.now(UTC).isoformat()} {label} {free:.2f}\n")
    if free < floor_gb:
        msg = f"available RAM {free:.2f} GB < {floor_gb} GB before {label}; rerun to continue"
        raise LowMemoryError(msg)
    return free


class MinSampler:
    """Samples available RAM on a background thread while a call runs (model load included),
    so the guard sees the lowest point, not only the value between calls."""

    def __init__(self, interval_seconds: float = 0.2) -> None:
        self._interval = interval_seconds
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self.minimum = available_gb()

    def _run(self) -> None:
        while not self._stop.wait(self._interval):
            self.minimum = min(self.minimum, available_gb())

    def __enter__(self) -> MinSampler:
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._thread.join()
        self.minimum = min(self.minimum, available_gb())


def check_minimum(floor_gb: float, log_path: Path, label: str, minimum: float) -> None:
    """Log the lowest available RAM seen during a call; raise below the floor (the call's
    result is already stored, so the run resumes after it)."""
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(f"{datetime.now(UTC).isoformat()} {label} min_during_call {minimum:.2f}\n")
    if minimum < floor_gb:
        msg = f"available RAM fell to {minimum:.2f} GB < {floor_gb} GB during {label}; rerun"
        raise LowMemoryError(msg)
