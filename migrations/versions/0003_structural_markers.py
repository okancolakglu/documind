"""Per-collection structural markers for chunking ("Madde 7" as a section level).

Existing collections get an empty list, so their chunking does not change. New collections
store the application defaults at creation time (ADR-0003).

Revision ID: 0003
Revises: 0002
Create Date: 2026-12-19
"""

from collections.abc import Sequence

from alembic import op

revision: str = "0003"
down_revision: str | None = "0002"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute(
        "ALTER TABLE collections ADD COLUMN structural_markers text[] NOT NULL DEFAULT '{}'::text[]"
    )


def downgrade() -> None:
    op.execute("ALTER TABLE collections DROP COLUMN structural_markers")
