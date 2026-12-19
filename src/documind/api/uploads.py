"""Streaming multipart reception for document uploads (ADR-0010).

FastAPI's ``UploadFile`` spools the whole body before the handler runs, so a size limit
checked in the handler comes too late. Here the raw ``request.stream()`` feeds
python-multipart's push parser directly. While it streams, this module:

* rejects early on ``Content-Length`` and stops reading as soon as the limit is passed (413);
* writes the file part in ~1 MiB pieces to a temporary file (no full copy in memory);
* computes SHA-256, checks UTF-8 with an incremental decoder and detects NUL bytes.

This is the **second** line of defence. In production the reverse proxy's body size limit
(for example nginx ``client_max_body_size``) is the first.
"""

from __future__ import annotations

import codecs
import hashlib
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO

import anyio.to_thread
from fastapi import Request
from python_multipart import MultipartParser
from python_multipart.multipart import parse_options_header

from documind.core.errors import InvalidInputError, PayloadTooLargeError
from documind.services.ingestion.upload import StagedUpload

FILE_FIELD = "file"
_FLUSH_BYTES = 1024 * 1024
_HEAD_BYTES = 16
# Multipart framing (boundaries and part headers) on top of the file itself.
_ENVELOPE_ALLOWANCE = 64 * 1024
_MAX_OTHER_FIELD_BYTES = 64 * 1024


@dataclass
class _Part:
    headers: dict[str, bytes] = field(default_factory=dict)
    field_name: str | None = None
    filename: str | None = None
    content_type: str = ""


@dataclass
class _Receiver:
    """Callback state for the push parser. Callbacks only buffer; the async loop does I/O."""

    max_bytes: int
    pending: list[bytes] = field(default_factory=list)
    pending_size: int = 0
    size: int = 0
    other_bytes: int = 0
    sha: hashlib._Hash = field(default_factory=hashlib.sha256)
    head: bytes = b""
    is_utf8: bool = True
    has_nul: bool = False
    decoder: codecs.IncrementalDecoder = field(
        default_factory=lambda: codecs.getincrementaldecoder("utf-8")()
    )
    current: _Part | None = None
    header_field: bytearray = field(default_factory=bytearray)
    header_value: bytearray = field(default_factory=bytearray)
    file_part: _Part | None = None
    in_file: bool = False
    file_done: bool = False
    too_large: bool = False

    def on_part_begin(self) -> None:
        self.current = _Part()

    def on_header_field(self, data: bytes, start: int, end: int) -> None:
        self.header_field += data[start:end]

    def on_header_value(self, data: bytes, start: int, end: int) -> None:
        self.header_value += data[start:end]

    def on_header_end(self) -> None:
        if self.current is not None:
            name = self.header_field.decode("latin-1").strip().lower()
            self.current.headers[name] = bytes(self.header_value)
        self.header_field.clear()
        self.header_value.clear()

    def on_headers_finished(self) -> None:
        part = self.current
        if part is None:
            return
        # Raw bytes in: browsers and httpx send UTF-8 file names unescaped. RFC 7578 forbids
        # the RFC 5987 ``filename*`` form in multipart, and python-multipart ignores it.
        _, options = parse_options_header(part.headers.get("content-disposition", b""))
        part.field_name = _option(options, b"name")
        part.filename = _option(options, b"filename")
        part.content_type = part.headers.get("content-type", b"").decode("latin-1")
        if part.field_name == FILE_FIELD and part.filename is not None and not self.file_done:
            self.file_part = part
            self.in_file = True

    def on_part_data(self, data: bytes, start: int, end: int) -> None:
        piece = data[start:end]
        if not self.in_file:
            self.other_bytes += len(piece)
            if self.other_bytes > _MAX_OTHER_FIELD_BYTES:
                self.too_large = True
            return
        self.size += len(piece)
        if self.size > self.max_bytes:
            self.too_large = True
            return
        if len(self.head) < _HEAD_BYTES:
            self.head += piece[: _HEAD_BYTES - len(self.head)]
        self.sha.update(piece)
        if b"\x00" in piece:
            self.has_nul = True
        if self.is_utf8:
            try:
                self.decoder.decode(piece)
            except UnicodeDecodeError:
                self.is_utf8 = False
        self.pending.append(piece)
        self.pending_size += len(piece)

    def on_part_end(self) -> None:
        if self.in_file:
            self.in_file = False
            self.file_done = True
            if self.is_utf8:
                try:
                    self.decoder.decode(b"", final=True)  # a truncated multi-byte sequence
                except UnicodeDecodeError:
                    self.is_utf8 = False
        self.current = None

    def take_pending(self) -> bytes:
        data = b"".join(self.pending)
        self.pending.clear()
        self.pending_size = 0
        return data


def _option(options: dict[bytes, bytes], key: bytes) -> str | None:
    value = options.get(key)
    return None if value is None else value.decode("utf-8", errors="replace")


def _too_large(max_bytes: int) -> PayloadTooLargeError:
    return PayloadTooLargeError(f"upload exceeds the limit of {max_bytes // (1024 * 1024)} MiB")


async def receive_upload(request: Request, *, max_bytes: int, staging_dir: Path) -> StagedUpload:
    content_type, params = parse_options_header(request.headers.get("content-type", ""))
    boundary = params.get(b"boundary")
    if content_type != b"multipart/form-data" or not boundary:
        msg = "request must be multipart/form-data with a 'file' field"
        raise InvalidInputError(msg)
    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > max_bytes + _ENVELOPE_ALLOWANCE:
        raise _too_large(max_bytes)  # before reading a single byte of the body

    receiver = _Receiver(max_bytes=max_bytes)
    parser = MultipartParser(
        boundary,
        {
            "on_part_begin": receiver.on_part_begin,
            "on_header_field": receiver.on_header_field,
            "on_header_value": receiver.on_header_value,
            "on_header_end": receiver.on_header_end,
            "on_headers_finished": receiver.on_headers_finished,
            "on_part_data": receiver.on_part_data,
            "on_part_end": receiver.on_part_end,
        },
    )
    await anyio.Path(staging_dir).mkdir(parents=True, exist_ok=True)
    path = staging_dir / f"{uuid.uuid4().hex}.part"
    handle: IO[bytes] = await anyio.to_thread.run_sync(path.open, "wb")
    try:
        async for chunk in request.stream():
            parser.write(chunk)
            if receiver.too_large:
                raise _too_large(max_bytes)
            if receiver.pending_size >= _FLUSH_BYTES:
                await anyio.to_thread.run_sync(handle.write, receiver.take_pending())
        parser.finalize()
        if receiver.pending:
            await anyio.to_thread.run_sync(handle.write, receiver.take_pending())
    except Exception:
        handle.close()
        path.unlink(missing_ok=True)
        raise
    handle.close()

    part = receiver.file_part
    if part is None or part.filename is None or not receiver.file_done:
        path.unlink(missing_ok=True)
        msg = "multipart body has no complete 'file' part with a filename"
        raise InvalidInputError(msg)
    return StagedUpload(
        path=path,
        filename=part.filename,
        content_type=part.content_type,
        size=receiver.size,
        sha256=receiver.sha.hexdigest(),
        head=receiver.head,
        is_utf8=receiver.is_utf8,
        has_nul=receiver.has_nul,
    )
