"""Download the public PDFs used for the Phase 2 acceptance run and the eval corpus.

The files are NOT committed (see .gitignore: data/). Run:

    uv run python scripts/download_corpus.py            # into data/corpus/
    uv run python scripts/download_corpus.py --dest DIR

Sources and licences:

* 4857 sayılı İş Kanunu (Turkish Labour Law), mevzuat.gov.tr. Laws and official texts are
  not protected by copyright (FSEK Art. 31). The site regenerates its PDFs from time to time,
  so a hash mismatch there is reported as a warning, not an error.
* NIST Cybersecurity Framework 2.0 (NIST CSWP 29). A work of the US federal government, not
  subject to copyright in the United States (17 U.S.C. § 105).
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
        "nist_csf_2_0.pdf",
        "https://nvlpubs.nist.gov/nistpubs/CSWP/NIST.CSWP.29.pdf",
        "3c31f46fee98cac0c4323453e5109291a213b4de7fef8c058af9bf67f717433c",
        regenerated_upstream=False,
    ),
)


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download(source: Source, dest: Path) -> Path:
    target = dest / source.filename
    if target.exists() and sha256_of(target) == source.sha256:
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
    parser.add_argument("--dest", type=Path, default=REPO_ROOT / "data" / "corpus")
    args = parser.parse_args(argv)
    args.dest.mkdir(parents=True, exist_ok=True)

    status = 0
    for source in SOURCES:
        path = download(source, args.dest)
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
