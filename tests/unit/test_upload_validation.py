from __future__ import annotations

import hashlib
import uuid
from collections.abc import AsyncIterator
from pathlib import Path

import anyio
import httpx
import pytest
from fastapi import FastAPI, Request

from documind.api.errors import register_exception_handlers
from documind.api.uploads import receive_upload
from documind.core.errors import UnsupportedMediaTypeError
from documind.domain.entities import DocumentType
from documind.services.ingestion.upload import detect_type, storage_key

PDF = b"%PDF-1.7\n..."
MD = "# Başlık\n\nİçerik ılık ışık.".encode()


def detect(head: bytes, filename: str, content_type: str = "", **flags: bool) -> DocumentType:
    return detect_type(
        head=head,
        filename=filename,
        content_type=content_type,
        is_utf8=flags.get("is_utf8", True),
        has_nul=flags.get("has_nul", False),
    )


@pytest.mark.parametrize(
    ("head", "filename", "content_type", "expected"),
    [
        (PDF, "rapor.pdf", "application/pdf", DocumentType.PDF),
        (PDF, "RAPOR.PDF", "application/octet-stream", DocumentType.PDF),
        (MD, "not.md", "text/markdown; charset=utf-8", DocumentType.MARKDOWN),
        (MD, "not.markdown", "", DocumentType.MARKDOWN),
        (MD, "not.md", "text/plain", DocumentType.MARKDOWN),
    ],
)
def test_accepted_types(
    head: bytes, filename: str, content_type: str, expected: DocumentType
) -> None:
    assert detect(head, filename, content_type) is expected


@pytest.mark.parametrize(
    ("head", "filename", "content_type", "flags"),
    [
        (b"MZ\x90\x00", "virus.pdf", "application/pdf", {}),  # fake extension
        (PDF, "rapor.md", "text/markdown", {}),  # a PDF renamed to .md
        (PDF, "rapor.pdf", "text/html", {}),  # extension and MIME disagree
        (b"\xff\xfe#", "not.md", "text/markdown", {"is_utf8": False}),  # UTF-16
        (b"# a\x00b", "not.md", "text/markdown", {"has_nul": True}),  # binary
        (MD, "not.md", "application/pdf", {}),
        (MD, "not.txt", "text/plain", {}),
        (PDF, "rapor", "application/pdf", {}),  # no extension
    ],
)
def test_rejected_types(
    head: bytes, filename: str, content_type: str, flags: dict[str, bool]
) -> None:
    with pytest.raises(UnsupportedMediaTypeError):
        detect(head, filename, content_type, **flags)


def test_storage_key_is_content_addressed() -> None:
    collection = uuid.UUID(int=1)
    sha = "ab" + "0" * 62
    assert storage_key(collection, sha, DocumentType.PDF) == f"{collection}/ab/{sha}.pdf"


# --------------------------------------------------------------------------- streaming receiver


def make_app(tmp_path: Path, max_bytes: int) -> FastAPI:
    app = FastAPI()
    register_exception_handlers(app)

    @app.post("/upload")
    async def upload(request: Request) -> dict[str, object]:
        staged = await receive_upload(request, max_bytes=max_bytes, staging_dir=tmp_path)
        return {
            "filename": staged.filename,
            "content_type": staged.content_type,
            "size": staged.size,
            "sha256": staged.sha256,
            "head": staged.head.decode("latin-1"),
            "is_utf8": staged.is_utf8,
            "has_nul": staged.has_nul,
            "on_disk": (await anyio.Path(staged.path).stat()).st_size,
        }

    return app


async def post(app: FastAPI, files: dict[str, tuple[str, bytes, str]]) -> httpx.Response:
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://t"
    ) as client:
        return await client.post("/upload", files=files)


async def test_streams_file_to_disk_with_hash_and_utf8_check(tmp_path: Path) -> None:
    body = MD * 50_000  # ~1.7 MB, several flushes
    response = await post(
        make_app(tmp_path, 10 * 1024 * 1024), {"file": ("not.md", body, "text/markdown")}
    )
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["size"] == len(body) == data["on_disk"]
    assert data["sha256"] == hashlib.sha256(body).hexdigest()
    assert data["is_utf8"] is True
    assert data["has_nul"] is False
    assert data["content_type"] == "text/markdown"


async def test_multibyte_character_split_across_network_chunks_is_still_utf8(
    tmp_path: Path,
) -> None:
    body = ("ğ" * 700_000).encode()  # 2-byte chars across 64 KiB stream pieces
    response = await post(
        make_app(tmp_path, 10 * 1024 * 1024), {"file": ("a.md", body, "text/markdown")}
    )
    assert response.json()["is_utf8"] is True


async def test_invalid_utf8_and_nul_are_detected(tmp_path: Path) -> None:
    response = await post(
        make_app(tmp_path, 1024), {"file": ("a.md", b"ok\x00\xff", "text/markdown")}
    )
    assert response.json()["is_utf8"] is False
    assert response.json()["has_nul"] is True


async def test_size_overrun_while_streaming_is_413_and_leaves_no_temp_file(
    tmp_path: Path,
) -> None:
    # 150 kB is inside the Content-Length allowance (limit + 64 KiB envelope), so the
    # precheck passes and the streaming byte counter must catch it.
    app = make_app(tmp_path, max_bytes=100_000)
    response = await post(app, {"file": ("big.pdf", b"%PDF-" + b"x" * 150_000, "application/pdf")})
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "payload_too_large"
    assert [p async for p in anyio.Path(tmp_path).iterdir()] == []


async def test_size_overrun_without_content_length_is_413(tmp_path: Path) -> None:
    boundary = "b0undary"

    async def body() -> AsyncIterator[bytes]:
        yield (
            f'--{boundary}\r\nContent-Disposition: form-data; name="file"; '
            'filename="big.pdf"\r\nContent-Type: application/pdf\r\n\r\n%PDF-'
        ).encode()
        for _ in range(50):
            yield b"x" * 65_536  # ~3.2 MB, chunked transfer: no Content-Length header

    app = make_app(tmp_path, max_bytes=1_000_000)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://t"
    ) as client:
        response = await client.post(
            "/upload",
            content=body(),
            headers={"content-type": f"multipart/form-data; boundary={boundary}"},
        )
    assert response.status_code == 413


async def test_content_length_over_limit_is_rejected_before_reading(tmp_path: Path) -> None:
    app = make_app(tmp_path, max_bytes=1000)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://t"
    ) as client:
        response = await client.post(
            "/upload",
            content=b"x" * 200_000,
            headers={"content-type": "multipart/form-data; boundary=abc"},
        )
    assert response.status_code == 413


async def test_utf8_and_nfd_filenames_are_received_intact(tmp_path: Path) -> None:
    nfd = "I\u0307s\u0327 Kanunu.pdf"  # macOS sends decomposed names
    for name in (nfd, "İş Kanunu – özet.pdf"):
        response = await post(make_app(tmp_path, 1024), {"file": (name, PDF, "application/pdf")})
        assert response.json()["filename"] == name  # normalised to NFC later, by the service


async def test_missing_file_part_is_422(tmp_path: Path) -> None:
    response = await post(make_app(tmp_path, 1024), {"other": ("x.md", b"x", "text/markdown")})
    assert response.status_code == 422


async def test_non_multipart_body_is_422(tmp_path: Path) -> None:
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=make_app(tmp_path, 1024)), base_url="http://t"
    ) as client:
        response = await client.post("/upload", json={"file": "x"})
    assert response.status_code == 422
