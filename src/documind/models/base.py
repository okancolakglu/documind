"""Declarative base with a deterministic constraint naming convention.

The hand-written migration (migrations/versions/0001_initial_schema.py) uses exactly these names.
The drift test (tests/integration/test_schema_drift.py) checks that the two agree.
"""

from __future__ import annotations

from enum import Enum

from sqlalchemy import MetaData
from sqlalchemy.dialects.postgresql import ENUM
from sqlalchemy.orm import DeclarativeBase

from documind.domain.entities import CacheStatus, DocumentStatus, JobStatus

NAMING_CONVENTION = {
    "ix": "ix_%(table_name)s_%(column_0_N_name)s",
    "uq": "uq_%(table_name)s_%(column_0_N_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}


class Base(DeclarativeBase):
    metadata = MetaData(naming_convention=NAMING_CONVENTION)


def _values(enum_cls: type[Enum]) -> list[str]:
    return [str(member.value) for member in enum_cls]


# The migration creates the enum types, so create_type=False.
document_status_enum = ENUM(
    DocumentStatus, name="document_status", create_type=False, values_callable=_values
)
job_status_enum = ENUM(JobStatus, name="job_status", create_type=False, values_callable=_values)
cache_status_enum = ENUM(
    CacheStatus, name="cache_status", create_type=False, values_callable=_values
)
