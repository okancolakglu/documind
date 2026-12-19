from __future__ import annotations

import os
from pathlib import Path

import pytest

from documind.core.errors import InvalidStorageKeyError, NotFoundError
from documind.domain.ports import FileStorage
from documind.providers.storage.local import LocalFileStorage


@pytest.fixture
def storage(tmp_path: Path) -> LocalFileStorage:
    return LocalFileStorage(tmp_path / "store")


def test_satisfies_port(storage: LocalFileStorage) -> None:
    assert isinstance(storage, FileStorage)


async def test_roundtrip(storage: LocalFileStorage) -> None:
    uri = await storage.put("ab/cdef.pdf", b"%PDF-1.7 data")
    assert uri == "local://ab/cdef.pdf"
    assert await storage.get(uri) == b"%PDF-1.7 data"
    assert (storage.root / "ab" / "cdef.pdf").is_file()


async def test_overwrite_replaces_content_and_leaves_no_temp_files(
    storage: LocalFileStorage,
) -> None:
    uri = await storage.put("doc.txt", b"v1")
    await storage.put("doc.txt", b"v2")
    assert await storage.get(uri) == b"v2"
    assert [p.name for p in storage.root.iterdir()] == ["doc.txt"]


async def test_backslash_keys_are_normalised(storage: LocalFileStorage) -> None:
    assert await storage.put("ab\\file.bin", b"x") == "local://ab/file.bin"


async def test_delete_is_idempotent(storage: LocalFileStorage) -> None:
    uri = await storage.put("x/y.bin", b"1")
    await storage.delete(uri)
    await storage.delete(uri)
    with pytest.raises(NotFoundError):
        await storage.get(uri)


@pytest.mark.parametrize(
    "key",
    [
        "",
        "../escape.txt",
        "a/../../escape.txt",
        "a\\..\\..\\escape.txt",
        "/etc/passwd",
        "\\\\server\\share\\x",
        "C:\\Windows\\win.ini",
        "C:relative.txt",
        "file.txt:stream",
        "nul\x00byte",
        ".",
    ],
)
async def test_traversal_and_malformed_keys_are_rejected(
    storage: LocalFileStorage, key: str
) -> None:
    with pytest.raises(InvalidStorageKeyError):
        await storage.put(key, b"x")


@pytest.mark.parametrize(
    "uri", ["file:///etc/passwd", "local://../x", "s3://bucket/key", "local:///abs"]
)
async def test_foreign_or_escaping_uris_are_rejected(storage: LocalFileStorage, uri: str) -> None:
    with pytest.raises(InvalidStorageKeyError):
        await storage.get(uri)


async def test_symlink_escaping_root_is_rejected(storage: LocalFileStorage, tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    storage.root.mkdir(parents=True, exist_ok=True)
    link = storage.root / "link"
    try:
        os.symlink(outside, link, target_is_directory=True)
    except OSError:
        pytest.skip("creating symlinks is not permitted on this system")
    with pytest.raises(InvalidStorageKeyError):
        await storage.put("link/secret.txt", b"x")
