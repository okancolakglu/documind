"""Single-document endpoints."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Response, status

from documind.api.deps import DocumentServiceDep
from documind.schemas.documents import DocumentDetail, DocumentOut, JobOut

router = APIRouter(prefix="/v1/documents", tags=["documents"])


@router.get("/{document_id}")
async def get_document(document_id: uuid.UUID, service: DocumentServiceDep) -> DocumentDetail:
    document, job = await service.get(document_id)
    return DocumentDetail(
        **DocumentOut.model_validate(document).model_dump(),
        latest_job=JobOut.model_validate(job) if job else None,
    )


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_document(document_id: uuid.UUID, service: DocumentServiceDep) -> Response:
    await service.delete(document_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
