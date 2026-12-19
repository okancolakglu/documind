"""DTOs for documents."""

from __future__ import annotations

import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict

from documind.domain.entities import DocumentStatus, JobStatus


class JobOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    status: JobStatus
    attempts: int
    max_attempts: int
    run_after: datetime
    last_error: str | None
    created_at: datetime


class DocumentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    collection_id: uuid.UUID
    filename: str
    mime_type: str
    content_sha256: str
    status: DocumentStatus
    version: int
    page_count: int | None
    chunk_count: int | None
    error_message: str | None
    created_at: datetime
    updated_at: datetime
    processed_at: datetime | None


class DocumentDetail(DocumentOut):
    latest_job: JobOut | None


class UploadAccepted(BaseModel):
    document_id: uuid.UUID
    status: DocumentStatus
    new_version: bool = False


class DocumentPage(BaseModel):
    items: list[DocumentOut]
    next_cursor: str | None
