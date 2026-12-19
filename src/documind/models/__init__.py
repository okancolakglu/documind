"""SQLAlchemy ORM models. Importing this package registers every table on ``Base.metadata``."""

from documind.models.base import Base
from documind.models.tables import (
    Chunk,
    Collection,
    Document,
    EvalRun,
    IngestionJob,
    QueryLog,
)

__all__ = ["Base", "Chunk", "Collection", "Document", "EvalRun", "IngestionJob", "QueryLog"]
