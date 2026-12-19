"""Parsers turn raw bytes into a format-independent ParsedDocument."""

from __future__ import annotations

from documind.core.errors import PermanentIngestionError
from documind.domain.entities import DocumentType, ParsedDocument
from documind.services.ingestion.parsers.markdown import parse_markdown
from documind.services.ingestion.parsers.pdf import parse_pdf


def parse(data: bytes, document_type: DocumentType) -> ParsedDocument:
    match document_type:
        case DocumentType.PDF:
            return parse_pdf(data)
        case DocumentType.MARKDOWN:
            try:
                text = data.decode("utf-8-sig")
            except UnicodeDecodeError as exc:
                msg = "markdown file is not valid UTF-8"
                raise PermanentIngestionError(msg) from exc
            return parse_markdown(text)


__all__ = ["parse", "parse_markdown", "parse_pdf"]
