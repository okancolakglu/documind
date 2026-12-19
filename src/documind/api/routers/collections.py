"""Collections and their documents."""

from __future__ import annotations

import uuid
from typing import Annotated, Any

from fastapi import APIRouter, Query, Request, Response, status

from documind.api.deps import (
    CollectionServiceDep,
    DocumentServiceDep,
    SettingsDep,
    UploadServiceDep,
)
from documind.api.uploads import FILE_FIELD, receive_upload
from documind.schemas.collections import CollectionCreate, CollectionOut, CollectionPage
from documind.schemas.documents import DocumentOut, DocumentPage, UploadAccepted

router = APIRouter(prefix="/v1/collections", tags=["collections"])

Limit = Annotated[int, Query(ge=1, le=200)]

# The body is read as a stream, so FastAPI cannot infer the schema: describe it explicitly.
_UPLOAD_OPENAPI: dict[str, Any] = {
    "requestBody": {
        "required": True,
        "content": {
            "multipart/form-data": {
                "schema": {
                    "type": "object",
                    "required": [FILE_FIELD],
                    "properties": {FILE_FIELD: {"type": "string", "format": "binary"}},
                }
            }
        },
    }
}


@router.post("", status_code=status.HTTP_201_CREATED)
async def create_collection(body: CollectionCreate, service: CollectionServiceDep) -> CollectionOut:
    collection = await service.create(
        name=body.name, ts_config=body.ts_config, structural_markers=body.structural_markers
    )
    return CollectionOut.model_validate(collection)


@router.get("")
async def list_collections(
    service: CollectionServiceDep, limit: Limit = 50, cursor: str | None = None
) -> CollectionPage:
    page = await service.list(limit=limit, cursor=cursor)
    return CollectionPage(
        items=[CollectionOut.model_validate(c) for c in page.items], next_cursor=page.next_cursor
    )


@router.post(
    "/{collection_id}/documents",
    status_code=status.HTTP_202_ACCEPTED,
    openapi_extra=_UPLOAD_OPENAPI,
    responses={
        200: {"model": UploadAccepted, "description": "Identical content already exists"},
        413: {"description": "File larger than MAX_UPLOAD_MB"},
        415: {"description": "Not a PDF or UTF-8 Markdown file"},
    },
)
async def upload_document(
    collection_id: uuid.UUID,
    request: Request,
    response: Response,
    settings: SettingsDep,
    service: UploadServiceDep,
) -> UploadAccepted:
    staged = await receive_upload(
        request,
        max_bytes=settings.max_upload_bytes,
        staging_dir=settings.storage_root / ".incoming",
    )
    outcome = await service.upload(collection_id, staged)
    if not outcome.created:
        response.status_code = status.HTTP_200_OK
    return UploadAccepted(
        document_id=outcome.document.id,
        status=outcome.document.status,
        new_version=outcome.new_version,
    )


@router.get("/{collection_id}/documents")
async def list_documents(
    collection_id: uuid.UUID,
    service: DocumentServiceDep,
    limit: Limit = 50,
    cursor: str | None = None,
) -> DocumentPage:
    page = await service.list(collection_id, limit=limit, cursor=cursor)
    return DocumentPage(
        items=[DocumentOut.model_validate(d) for d in page.items], next_cursor=page.next_cursor
    )
