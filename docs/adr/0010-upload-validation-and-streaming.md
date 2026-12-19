# ADR-0010: Upload validation, streaming reception and document identity

- **Status:** Accepted
- **Date:** 2026-12-19
- **Related:** [ADR-0001](0001-postgres-ingestion-queue.md), [ADR-0002](0002-atomic-chunk-swap.md), [ADR-0007](0007-provider-agnostic-ports.md)

## Context

`POST /v1/collections/{id}/documents` accepts files from users. The endpoint must:

- refuse oversized uploads without first buffering them;
- refuse files that only pretend to be a PDF or Markdown;
- decide what a "document" is when the same bytes or the same file name arrive again;
- stay consistent under concurrent uploads.

FastAPI's `UploadFile` spools the whole body to a temporary file before the handler runs. A
size check in the handler therefore comes after the bytes were already received and written.

## Decision

**Layers of defence for size.**

1. **First line, in production: the reverse proxy** (for example nginx `client_max_body_size`,
   or the ingress or load balancer limit). It rejects oversized bodies before they reach a
   Python process. This is not part of this repository and must be set at deployment.
2. **Second line, in the application (this ADR):** the endpoint reads `request.stream()`
   itself and feeds python-multipart's push parser (`MultipartParser`):
   - a declared `Content-Length` above `MAX_UPLOAD_MB` plus 64 KiB of multipart framing is
     rejected with **413** before one body byte is read;
   - the file part's bytes are counted while they stream; at `MAX_UPLOAD_MB` (default 50) the
     request is aborted with **413**, and the partial temporary file is deleted. This covers
     chunked bodies without `Content-Length` and clients that lie about it;
   - data is written in ~1 MiB pieces through a worker thread to
     `STORAGE_ROOT/.incoming/<uuid>.part`. It sits on the same filesystem as the storage, so the
     final move is an atomic rename. Memory use stays bounded whatever the file size;
   - SHA-256 is computed incrementally, UTF-8 validity is checked with an incremental decoder
     (a multi-byte character split across network chunks is handled), and NUL bytes are
     detected. The first 16 bytes are kept for type detection.

**Type validation (415).** Content, extension and declared MIME type must agree
(`detect_type`, a pure function):

- `.pdf` requires the magic bytes `%PDF-` and a PDF-compatible or generic MIME type;
- `.md` / `.markdown` require valid UTF-8, no NUL bytes, not PDF magic, and a text or generic
  MIME type;
- any other extension is rejected. A renamed executable, a PDF renamed to `.md` or UTF-16
  text all fail here, before anything is stored.

**File names.** They are normalised with `normalize_filename`: Unicode **NFC** (macOS sends NFD,
so "İş.md" would otherwise be a different string from the same name typed on Windows), any
directory part removed, control characters dropped, at most 255 characters. RFC 7578 forbids
the RFC 5987 `filename*` form in multipart, so plain UTF-8 `filename` values are used.

**Document identity.**

- Storage is **content-addressed**: `{collection_id}/{sha[:2]}/{sha256}{ext}`. Identical bytes
  are stored once, and a retried upload overwrites nothing.
- **Same bytes in the same collection → the existing document, HTTP 200.** This holds even
  under a different file name, because of `UNIQUE (collection_id, content_sha256)`. The
  alternative, a second document with identical chunks, would return every passage twice in
  retrieval. The response carries the existing `document_id`; no job is queued.
- **Same file name, different bytes → a new version** of the same document row
  (`UNIQUE (collection_id, filename)`, migration 0002). The row gets the new hash and blob, a
  new job is queued in the same transaction, and `version` increases at the swap (ADR-0002).
  A `READY` document keeps serving its old chunks until then. The superseded blob is deleted
  best-effort after the commit.
- **Concurrent identical uploads.** Both pass the "does this hash exist" check, and one
  `INSERT` fails on the unique constraint. The `IntegrityError` is caught, and the winner's
  document is returned with 200.
- New documents and new versions return **202** `{document_id, status, new_version}`.

## Alternatives considered

| Alternative | Why not |
|---|---|
| `UploadFile` plus a size check in the handler | The body is fully received and spooled first; the check limits nothing. |
| Only the reverse-proxy limit | Not visible in tests; a misconfigured or missing proxy (local, compose) leaves the app open. Defence in depth is cheap here. |
| Trust the extension or the client's `Content-Type` | Both are client-controlled. |
| `python-magic` / libmagic | A native dependency for two formats whose signatures are trivial to check. |
| A new document per upload, no identity rules | Duplicate chunks in retrieval, and no way to update a document while keeping its id. |
| Same name with new content rejected with 409 | Makes the common "upload the corrected file" flow a delete-and-reupload, which loses the document id and its query history. |

## Consequences

**Positive**

- Memory is bounded and size is enforced while streaming; behaviour is identical with and
  without a proxy in front.
- Type spoofing is rejected before storage or the queue are touched.
- Upload is idempotent: retries and double clicks are harmless.

**Negative / costs**

- About 150 lines of streaming multipart code instead of `UploadFile`, and the OpenAPI schema
  for the body is declared by hand (`openapi_extra`).
- Two different names for the same content resolve to the first name. This is documented
  behaviour, but can surprise users.
- Orphan blobs are possible if the process dies between storing the file and committing, or
  after a failed best-effort delete. They are harmless; a periodic sweep can be added later.

## Verification

- Unit (`tests/unit/test_upload_validation.py`): accepted and rejected type matrix (fake
  extension, renamed PDF, MIME mismatch, UTF-16, NUL, no extension); streaming to disk with
  the correct size and SHA-256 over several flushes; a 2-byte UTF-8 character split across
  network chunks; 413 while streaming with no temporary file left behind; 413 for a chunked
  body without `Content-Length`; 413 from the `Content-Length` precheck; NFD and UTF-8 names.
- Integration (`tests/integration/test_ingestion_pipeline.py`): same bytes → 200 with the same
  id and one job; same bytes under another name → 200 with the original document; an NFD name
  is stored as NFC; fake extension → 415; over the limit → 413; unknown collection → 404.

## Revisit when

Uploads move to pre-signed object-storage URLs (S3), where the API no longer receives the
bytes. Validation then moves to the worker.
