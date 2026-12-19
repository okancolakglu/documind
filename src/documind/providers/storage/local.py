"""Local filesystem storage with path-traversal protection.

Keys are relative POSIX-style paths such as ``ab/cdef.pdf``, and URIs look like
``local://ab/cdef.pdf``. A key is rejected if it is absolute, contains ``..``, a drive letter or
colon (Windows drives and NTFS alternate data streams), a NUL byte, or resolves outside the
root after following symlinks.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path, PurePosixPath

import anyio.to_thread

from documind.core.errors import InvalidStorageKeyError, NotFoundError

SCHEME = "local://"


class LocalFileStorage:
    def __init__(self, root: Path) -> None:
        self._root = root.resolve()

    @property
    def root(self) -> Path:
        return self._root

    async def put(self, key: str, data: bytes) -> str:
        normalized = _normalize_key(key)
        path = self._resolve(normalized)
        await anyio.to_thread.run_sync(_atomic_write, path, data)
        return f"{SCHEME}{normalized}"

    async def put_file(self, key: str, source: Path) -> str:
        normalized = _normalize_key(key)
        path = self._resolve(normalized)
        await anyio.to_thread.run_sync(_move_into_place, source, path)
        return f"{SCHEME}{normalized}"

    async def get(self, uri: str) -> bytes:
        path = self._resolve(_key_from_uri(uri))
        try:
            return await anyio.to_thread.run_sync(path.read_bytes)
        except FileNotFoundError as exc:
            msg = f"no stored object at {uri}"
            raise NotFoundError(msg) from exc

    async def delete(self, uri: str) -> None:
        path = self._resolve(_key_from_uri(uri))
        await anyio.to_thread.run_sync(lambda: path.unlink(missing_ok=True))

    def _resolve(self, normalized_key: str) -> Path:
        candidate = (self._root / Path(*PurePosixPath(normalized_key).parts)).resolve()
        # resolve() follows symlinks, so a link that points outside the root is caught here.
        if not candidate.is_relative_to(self._root) or candidate == self._root:
            msg = f"storage key escapes the storage root: {normalized_key!r}"
            raise InvalidStorageKeyError(msg)
        return candidate


def _normalize_key(key: str) -> str:
    if not key or "\x00" in key or ":" in key:
        msg = f"invalid storage key: {key!r}"
        raise InvalidStorageKeyError(msg)
    pure = PurePosixPath(key.replace("\\", "/"))
    if pure.is_absolute() or ".." in pure.parts or not pure.parts:
        msg = f"invalid storage key: {key!r}"
        raise InvalidStorageKeyError(msg)
    return pure.as_posix()


def _key_from_uri(uri: str) -> str:
    if not uri.startswith(SCHEME):
        msg = f"not a local storage URI: {uri!r}"
        raise InvalidStorageKeyError(msg)
    return _normalize_key(uri.removeprefix(SCHEME))


def _atomic_write(path: Path, data: bytes) -> None:
    """Write to a temporary file in the target directory and atomically rename it into place,
    so readers never see a partially written file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def _move_into_place(source: Path, path: Path) -> None:
    """Rename when on the same filesystem (atomic). Otherwise copy to a temporary file next to
    the target and rename that."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.replace(source, path)
    except OSError:
        fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
        try:
            with os.fdopen(fd, "wb") as out, source.open("rb") as src:
                shutil.copyfileobj(src, out, length=1024 * 1024)
            os.replace(tmp_name, path)
        except BaseException:
            Path(tmp_name).unlink(missing_ok=True)
            raise
        source.unlink(missing_ok=True)
