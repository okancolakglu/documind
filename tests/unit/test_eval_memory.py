"""The eval RAM guard reads available memory per platform and never guesses."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from evals import memory

MEMINFO = """MemTotal:       16303340 kB
MemFree:          812344 kB
MemAvailable:    3145728 kB
Buffers:          102400 kB
"""


def test_meminfo_available_in_gib(tmp_path: Path) -> None:
    path = tmp_path / "meminfo"
    path.write_text(MEMINFO)
    assert memory.available_from_meminfo(path) == pytest.approx(3.0)


def test_meminfo_without_mem_available_is_not_guessed(tmp_path: Path) -> None:
    path = tmp_path / "meminfo"
    path.write_text("MemTotal:       16303340 kB\nMemFree:          812344 kB\n")
    with pytest.raises(NotImplementedError, match="Linux"):
        memory.available_from_meminfo(path)


def test_missing_meminfo_is_not_guessed(tmp_path: Path) -> None:
    with pytest.raises(NotImplementedError):
        memory.available_from_meminfo(tmp_path / "absent")


def test_linux_path_reads_meminfo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "meminfo"
    path.write_text(MEMINFO)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(memory, "MEMINFO", path)
    assert memory.available_gb() == pytest.approx(3.0)


def test_other_platform_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(memory, "MEMINFO", tmp_path / "absent")
    with pytest.raises(NotImplementedError):
        memory.available_gb()


@pytest.mark.skipif(sys.platform != "win32", reason="GlobalMemoryStatusEx is Windows only")
def test_windows_path_reports_positive_ram() -> None:
    assert memory.available_gb() > 0


def test_check_raises_below_floor(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(memory, "available_gb", lambda: 0.4)
    log = tmp_path / "ram.log"
    with pytest.raises(memory.LowMemoryError, match=r"0\.40 GB < 0\.5 GB"):
        memory.check(0.5, log, "judge q01")
    assert "judge q01 0.40" in log.read_text(encoding="utf-8")
