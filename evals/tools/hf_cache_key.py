"""CI cache key for the Hugging Face model cache, derived from the pinned revisions.

    uv run python -m evals.tools.hf_cache_key --embedding bge-m3 --reranker default   # nightly
    uv run python -m evals.tools.hf_cache_key --embedding minilm --reranker none      # PR gate

The workflows used to spell the key by hand, so a re-pin (bge-m3 5617a9f -> 9a0624b) could
leave the key behind and restore an old snapshot. The key is built from ``EMBEDDINGS`` and
``RERANKERS`` in ``evals/runner.py``, the specs the runner downloads; the production
embedding revision equals ``Settings.embedding_revision`` (tests/unit/test_model_pinning.py).
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from evals.runner import DEFAULT_RERANKER, EMBEDDINGS, RERANKERS

NONE = "none"
DEFAULT = "default"


def cache_key(embedding: str, reranker: str) -> str:
    """``hf-<embedding>-<revision>[-<reranker>-<revision>]`` with full commit SHAs."""
    spec = EMBEDDINGS[embedding]
    parts = ["hf", embedding, spec.revision]
    if reranker != NONE:
        name = DEFAULT_RERANKER if reranker == DEFAULT else reranker
        parts += [name, RERANKERS[name].revision]
    return "-".join(parts)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--embedding", choices=sorted(EMBEDDINGS), required=True)
    parser.add_argument(
        "--reranker",
        choices=[DEFAULT, NONE, *sorted(RERANKERS)],
        default=DEFAULT,
        help="'default' = the production reranker (ADR-0012), 'none' = configs without rerank",
    )
    args = parser.parse_args(argv)
    print(cache_key(args.embedding, args.reranker))
    return 0


if __name__ == "__main__":
    sys.exit(main())
