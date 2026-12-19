"""Refresh the frozen eval corpus in evals/datasets/corpus/ (ADR-0013).

The four PDFs are committed, so evaluation never depends on a government website being up or
re-rendering a file. This script is only the *refresh* tool: it re-downloads the sources and
reports whether each file still matches the pinned SHA-256.

    uv run python scripts/download_corpus.py                 # verify / fill missing files
    uv run python scripts/download_corpus.py --dest DIR      # download somewhere else
    uv run python scripts/download_corpus.py --force         # re-download and compare

A changed hash means the eval answers (page numbers, evidence) must be re-checked before the
new file replaces the frozen one and the hash in SOURCES and the corpus README is updated.

Sources and licences (details in evals/datasets/corpus/README.md):

* 4857 sayılı İş Kanunu and 6698 sayılı KVKK, mevzuat.gov.tr. Laws and official texts are not
  protected by copyright (FSEK Art. 31). The site regenerates its PDFs from time to time.
* NIST CSF 2.0 (CSWP 29) and NIST AI RMF 1.0 (AI 100-1). Works of the US federal government,
  not subject to copyright in the United States (17 U.S.C. § 105).
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
USER_AGENT = "documind-corpus-downloader/1.0"


@dataclass(frozen=True)
class Source:
    filename: str
    url: str
    sha256: str
    regenerated_upstream: bool  # the publisher re-renders the file; hashes may drift


SOURCES = (
    Source(
        "is_kanunu_4857.pdf",
        "https://www.mevzuat.gov.tr/MevzuatMetin/1.5.4857.pdf",
        "cd75c7fe92bd438443549c3e973e7ea6d03137e9a6bb2652aded52a8ca95e84e",
        regenerated_upstream=True,
    ),
    Source(
        "kvkk_6698.pdf",
        "https://www.mevzuat.gov.tr/MevzuatMetin/1.5.6698.pdf",
        "1ad27253b0068d4c3d991b92b68c6bc1104439430160f4350a3f04fbb211f2b5",
        regenerated_upstream=True,
    ),
    Source(
        "nist_csf_2_0.pdf",
        "https://nvlpubs.nist.gov/nistpubs/CSWP/NIST.CSWP.29.pdf",
        "3c31f46fee98cac0c4323453e5109291a213b4de7fef8c058af9bf67f717433c",
        regenerated_upstream=False,
    ),
    Source(
        "nist_ai_rmf_1_0.pdf",
        "https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.100-1.pdf",
        "7576edb531d9848825814ee88e28b1795d3a84b435b4b797d3670eafdc4a89f1",
        regenerated_upstream=False,
    ),
)


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download(source: Source, dest: Path, *, force: bool = False) -> Path:
    target = dest / source.filename
    if not force and target.exists() and sha256_of(target) == source.sha256:
        print(f"ok        {target.name} (already present)")
        return target
    request = urllib.request.Request(source.url, headers={"User-Agent": USER_AGENT})  # noqa: S310 - fixed https URLs
    partial = target.with_suffix(".part")
    with urllib.request.urlopen(request, timeout=60) as response, partial.open("wb") as out:  # noqa: S310
        while block := response.read(1024 * 1024):
            out.write(block)
    if not partial.read_bytes().startswith(b"%PDF-"):
        partial.unlink()
        msg = f"{source.url} did not return a PDF"
        raise RuntimeError(msg)
    partial.replace(target)
    return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dest", type=Path, default=REPO_ROOT / "evals" / "datasets" / "corpus")
    parser.add_argument("--force", action="store_true", help="download even if the hash matches")
    args = parser.parse_args(argv)
    args.dest.mkdir(parents=True, exist_ok=True)

    status = 0
    for source in SOURCES:
        path = download(source, args.dest, force=args.force)
        actual = sha256_of(path)
        if actual == source.sha256:
            print(f"verified  {path.name} sha256={actual[:16]}...")
        elif source.regenerated_upstream:
            print(
                f"WARNING   {path.name}: sha256 {actual} differs from the pinned "
                f"{source.sha256}. The publisher regenerates this file; the text is normally "
                "unchanged, but page numbers in eval answers may need re-checking.",
                file=sys.stderr,
            )
        else:
            print(f"ERROR     {path.name}: sha256 mismatch ({actual})", file=sys.stderr)
            status = 1
    return status


if __name__ == "__main__":
    sys.exit(main())
