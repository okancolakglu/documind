"""Ingestion: unique file name per collection, keyset index, app-folded search text.

* ``uq_documents_collection_filename``: a file name identifies a document inside a collection.
  Re-uploading it with new content creates a new version of the same row (ADR-0010).
* ``ix_documents_collection_created``: keyset pagination over (created_at, id).
* ``chunks.search_section`` / ``chunks.search_text``: the section path and the content,
  case-folded by the application (``documind.domain.text.fold_case``), with Turkish rules for
  ``turkish`` collections. ``tsv`` is regenerated from these columns. Postgres' own lower-casing
  maps "IŞIK" to "işik", so the query "ışık" would never match (measured; ADR-0011).

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-19
"""

from collections.abc import Sequence

from alembic import op

revision: str = "0002"
down_revision: str | None = "0001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_TSV_FROM_SEARCH_COLUMNS = """
    setweight(to_tsvector(ts_config, coalesce(search_section, '')), 'A')
    || setweight(to_tsvector(ts_config, search_text), 'B')
"""

_TSV_FROM_RAW_COLUMNS = """
    setweight(to_tsvector(ts_config, coalesce(section_path, '')), 'A')
    || setweight(to_tsvector(ts_config, content), 'B')
"""

_UPGRADE = [
    """
    ALTER TABLE documents
        ADD CONSTRAINT uq_documents_collection_filename UNIQUE (collection_id, filename)
    """,
    "CREATE INDEX ix_documents_collection_created ON documents (collection_id, created_at, id)",
    # Existing rows get the raw text as a placeholder. Phase 1 ingested nothing; a real
    # deployment would re-index so that the application applies fold_case.
    "ALTER TABLE chunks ADD COLUMN search_section text",
    "ALTER TABLE chunks ADD COLUMN search_text text",
    "UPDATE chunks SET search_section = lower(section_path), search_text = lower(content)",
    "ALTER TABLE chunks ALTER COLUMN search_text SET NOT NULL",
    "DROP INDEX ix_chunks_tsv_gin",
    "ALTER TABLE chunks DROP COLUMN tsv",
    f"ALTER TABLE chunks ADD COLUMN tsv tsvector "
    f"GENERATED ALWAYS AS ({_TSV_FROM_SEARCH_COLUMNS}) STORED",
    "CREATE INDEX ix_chunks_tsv_gin ON chunks USING gin (tsv)",
]

_DOWNGRADE = [
    "DROP INDEX ix_chunks_tsv_gin",
    "ALTER TABLE chunks DROP COLUMN tsv",
    f"ALTER TABLE chunks ADD COLUMN tsv tsvector "
    f"GENERATED ALWAYS AS ({_TSV_FROM_RAW_COLUMNS}) STORED",
    "CREATE INDEX ix_chunks_tsv_gin ON chunks USING gin (tsv)",
    "ALTER TABLE chunks DROP COLUMN search_text",
    "ALTER TABLE chunks DROP COLUMN search_section",
    "DROP INDEX ix_documents_collection_created",
    "ALTER TABLE documents DROP CONSTRAINT uq_documents_collection_filename",
]


def upgrade() -> None:
    for statement in _UPGRADE:
        op.execute(statement)


def downgrade() -> None:
    for statement in _DOWNGRADE:
        op.execute(statement)
