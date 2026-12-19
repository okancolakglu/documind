"""Find candidate evidence passages for new eval questions.

    uv run python -m evals.tools.candidates "fazla çalışma" "yüzde elli" --doc is_kanunu_4857.pdf

Prints every chunk (as the production chunker cuts it) that contains all given patterns
(regular expressions, case-folded), with its document, pages and section path. The author
then writes a *paraphrased* question and copies a short evidence span from the chunk. The
tool only proposes; every question and its page are checked by a person against the PDF.
"""

from __future__ import annotations

import argparse
import re
import sys

from evals.corpus import DOCUMENTS, chunk
from evals.relevance import canonical


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("patterns", nargs="+", help="regexes that must all occur in a chunk")
    parser.add_argument("--doc", action="append", help="limit to these corpus filenames")
    parser.add_argument("--width", type=int, default=400, help="characters of context")
    args = parser.parse_args(argv)
    patterns = [re.compile(canonical(p)) for p in args.patterns]

    found = 0
    for document in DOCUMENTS:
        if args.doc and document.filename not in args.doc:
            continue
        for draft in chunk(document):
            text = canonical(draft.content)
            hits = [p.search(text) for p in patterns]
            if not all(hits):
                continue
            found += 1
            start = max(0, min(h.start() for h in hits if h) - 80)
            print(
                f"{document.filename}  pages {draft.page_start}-{draft.page_end}  "
                f"chunk {draft.index}  [{draft.section_path}]"
            )
            print("   ", " ".join(draft.content.split())[start : start + args.width])
            print()
    print(f"{found} candidate chunk(s)", file=sys.stderr)
    return 0 if found else 1


if __name__ == "__main__":
    sys.exit(main())
