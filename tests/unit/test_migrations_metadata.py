from __future__ import annotations

from pathlib import Path

import pytest

from documind.core.errors import DependencyUnavailableError
from documind.db.migrations import read_head_revision

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_head_revision_is_read_from_shipped_migrations() -> None:
    assert read_head_revision(REPO_ROOT / "alembic.ini") == "0004"


def test_missing_alembic_config_fails_fast(tmp_path: Path) -> None:
    with pytest.raises(DependencyUnavailableError, match="Alembic config not found"):
        read_head_revision(tmp_path / "alembic.ini")
