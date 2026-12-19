"""Upload validation and registration (ADR-0010).

The HTTP layer streams the request body to a temporary file and produces a ``StagedUpload``.
It hashes the bytes, counts them, checks UTF-8 incrementally and keeps the first bytes for
magic-number detection. Everything here works on that summary, so it is testable without HTTP.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from documind.core.errors import InvalidInputError, NotFoundError, UnsupportedMediaTypeError
from documind.core.logging import get_logger
from documind.domain.entities import DocumentStatus, DocumentType
from documind.domain.ports import FileStorage
from documind.domain.text import normalize_filename
from documind.models import Document
from documind.repositories import collection_repo, document_repo, job_repo

logger = get_logger(__name__)

PDF_MAGIC = b"%PDF-"
_PDF_EXTENSIONS = {".pdf"}
_MARKDOWN_EXTENSIONS = {".md", ".markdown"}
# MIME types a client may legitimately send for each type. Browsers often send
# application/octet-stream, or nothing at all for .md files.
_GENERIC_MIME = {"", "application/octet-stream"}
_PDF_MIME = {"application/pdf", "application/x-pdf"} | _GENERIC_MIME
_MARKDOWN_MIME = {"text/markdown", "text/x-markdown", "text/plain"} | _GENERIC_MIME


@dataclass(frozen=True, slots=True)
class StagedUpload:
    """A fully received upload sitting in a temporary file."""

    path: Path
    filename: str
    content_type: str
    size: int
    sha256: str
    head: bytes  # first bytes, for magic-number detection
    is_utf8: bool
    has_nul: bool


@dataclass(frozen=True, slots=True)
class UploadOutcome:
    document: Document
    created: bool  # False: identical content already existed (idempotent, HTTP 200)
    new_version: bool  # True: same file name with new content, re-indexed as a new version


def detect_type(
    *, head: bytes, filename: str, content_type: str, is_utf8: bool, has_nul: bool
) -> DocumentType:
    """Decide the document type from content, extension and declared MIME type. All three must
    agree, so a file cannot pass as something else by renaming it."""
    extension = PurePosixPath(filename.lower()).suffix
    mime = content_type.split(";", 1)[0].strip().lower()
    if extension in _PDF_EXTENSIONS:
        if not head.startswith(PDF_MAGIC):
            msg = "file has a .pdf extension but its content is not a PDF"
            raise UnsupportedMediaTypeError(msg)
        if mime not in _PDF_MIME:
            msg = f"content type {mime!r} does not match a PDF file"
            raise UnsupportedMediaTypeError(msg)
        return DocumentType.PDF
    if extension in _MARKDOWN_EXTENSIONS:
        if head.startswith(PDF_MAGIC) or has_nul or not is_utf8:
            msg = "file has a Markdown extension but is not UTF-8 text"
            raise UnsupportedMediaTypeError(msg)
        if mime not in _MARKDOWN_MIME:
            msg = f"content type {mime!r} does not match a Markdown file"
            raise UnsupportedMediaTypeError(msg)
        return DocumentType.MARKDOWN
    msg = f"unsupported file type {extension or '(no extension)'!r}; accepted: .pdf, .md"
    raise UnsupportedMediaTypeError(msg)


def storage_key(collection_id: uuid.UUID, sha256: str, document_type: DocumentType) -> str:
    """Content-addressed key: the same bytes always land at the same place."""
    return f"{collection_id}/{sha256[:2]}/{sha256}{document_type.extension}"


class UploadService:
    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        storage: FileStorage,
        *,
        max_attempts: int,
    ) -> None:
        self._sessions = session_factory
        self._storage = storage
        self._max_attempts = max_attempts

    async def upload(self, collection_id: uuid.UUID, staged: StagedUpload) -> UploadOutcome:
        try:
            return await self._upload(collection_id, staged)
        finally:
            staged.path.unlink(missing_ok=True)  # no-op once moved into storage

    async def _upload(self, collection_id: uuid.UUID, staged: StagedUpload) -> UploadOutcome:
        if staged.size == 0:
            msg = "uploaded file is empty"
            raise InvalidInputError(msg)
        filename = normalize_filename(staged.filename)
        if not filename:
            msg = "uploaded file has no usable file name"
            raise InvalidInputError(msg)
        document_type = detect_type(
            head=staged.head,
            filename=filename,
            content_type=staged.content_type,
            is_utf8=staged.is_utf8,
            has_nul=staged.has_nul,
        )

        async with self._sessions() as session:
            if await collection_repo.get(session, collection_id) is None:
                msg = f"collection {collection_id} not found"
                raise NotFoundError(msg)
            existing = await document_repo.get_by_sha(session, collection_id, staged.sha256)
            if existing is not None:
                # Same bytes, whatever the file name: the content-hash constraint makes this
                # idempotent, and the existing document is returned.
                return UploadOutcome(existing, created=False, new_version=False)

        # Outside any transaction: storing the file can be slow. If the transaction below fails,
        # the content-addressed blob is simply reused by the next attempt.
        uri = await self._storage.put_file(
            storage_key(collection_id, staged.sha256, document_type), staged.path
        )
        try:
            outcome, replaced_uri = await self._register(
                collection_id, filename, document_type, staged, uri
            )
        except IntegrityError:
            # A concurrent upload of the same bytes won the race.
            async with self._sessions() as session:
                existing = await document_repo.get_by_sha(session, collection_id, staged.sha256)
            if existing is None:
                raise
            return UploadOutcome(existing, created=False, new_version=False)
        if replaced_uri and replaced_uri != uri:
            await self._delete_quietly(replaced_uri)
        return outcome

    async def _register(
        self,
        collection_id: uuid.UUID,
        filename: str,
        document_type: DocumentType,
        staged: StagedUpload,
        uri: str,
    ) -> tuple[UploadOutcome, str | None]:
        """Document row and job row in ONE transaction (ADR-0001): there is no state in which
        a document exists without its job, or the reverse."""
        async with self._sessions() as session, session.begin():
            current = await document_repo.get_by_filename_for_update(
                session, collection_id, filename
            )
            if current is None:
                document = await document_repo.add(
                    session,
                    Document(
                        collection_id=collection_id,
                        filename=filename,
                        mime_type=document_type.mime_type,
                        storage_uri=uri,
                        content_sha256=staged.sha256,
                        status=DocumentStatus.PENDING,
                    ),
                )
                await job_repo.enqueue(session, document.id, max_attempts=self._max_attempts)
                return UploadOutcome(document, created=True, new_version=False), None

            # Same name, new content: a new version of the same document. A READY document
            # stays READY and keeps serving its old chunks until the swap (ADR-0002).
            replaced_uri = current.storage_uri
            current.mime_type = document_type.mime_type
            current.storage_uri = uri
            current.content_sha256 = staged.sha256
            if current.status is not DocumentStatus.READY:
                current.status = DocumentStatus.PENDING
                current.error_message = None
            await session.flush()
            await job_repo.enqueue(session, current.id, max_attempts=self._max_attempts)
            await session.refresh(current)
            return UploadOutcome(current, created=True, new_version=True), replaced_uri

    async def _delete_quietly(self, uri: str) -> None:
        try:
            await self._storage.delete(uri)
        except Exception as exc:  # best effort; an orphan blob is harmless
            logger.warning("blob_delete_failed", uri=uri, exc_info=exc)
