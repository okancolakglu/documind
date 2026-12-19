"""Alembic metadata that the running application needs (ADR-0009)."""

from __future__ import annotations

from pathlib import Path

from alembic.config import Config
from alembic.script import ScriptDirectory

from documind.core.errors import DependencyUnavailableError


def read_head_revision(alembic_ini: Path) -> str:
    """Return the single head revision of the migration scripts shipped with this code.

    Raises when the scripts are missing or have several heads (an unmerged branch). The app
    then fails at startup instead of reporting a meaningless readiness result later.
    """
    if not alembic_ini.is_file():
        msg = f"Alembic config not found at {alembic_ini}; cannot determine the schema head"
        raise DependencyUnavailableError(msg)
    script = ScriptDirectory.from_config(Config(str(alembic_ini)))
    heads = script.get_heads()
    if len(heads) != 1:
        msg = f"expected exactly one Alembic head, found {sorted(heads)}"
        raise DependencyUnavailableError(msg)
    return heads[0]
