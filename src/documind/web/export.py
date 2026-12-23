"""Static export of the demo mode: ``python -m documind.web.export OUT_DIR`` (ADR-0017).

The result needs no server, so any static host can serve it, under any path. It holds the page,
its modules and two JSON files; it has no API to call and no key.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from documind.web import evaluation
from documind.web.app import SECURITY_HEADERS, STATIC_DIR
from documind.web.settings import WebSettings


def _replace(page: str, old: str, new: str) -> str:
    if old not in page:
        raise ValueError(f"index.html no longer contains {old!r}")
    return page.replace(old, new)


def render_index(page: str) -> str:
    # A static host cannot send our headers. Browsers ignore frame-ancestors in a meta tag.
    directives = SECURITY_HEADERS["Content-Security-Policy"].split("; ")
    policy = "; ".join(d for d in directives if not d.startswith("frame-ancestors"))
    page = _replace(page, '<html lang="tr">', '<html lang="tr" data-demo-only>')
    page = _replace(
        page,
        '<meta charset="utf-8">',
        f'<meta charset="utf-8">\n<meta http-equiv="Content-Security-Policy" content="{policy}">',
    )
    page = _replace(page, '="/static/', '="static/')
    return _replace(page, 'class="brand" href="/"', 'class="brand" href="./"')


def export(out: Path, settings: WebSettings) -> None:
    summary = evaluation.load(settings.results_dir)
    if summary is None:
        raise FileNotFoundError(f"no evaluation report in {settings.results_dir}")
    config = {
        "evidence_threshold": settings.evidence_threshold,
        "max_upload_mb": settings.max_upload_mb,
        "poll_seconds": settings.poll_seconds,
    }
    out.mkdir(parents=True)  # refuses an existing directory: nothing is overwritten
    shutil.copytree(
        STATIC_DIR, out / "static", ignore=shutil.ignore_patterns("index.html", "__pycache__")
    )
    index = render_index((STATIC_DIR / "index.html").read_text(encoding="utf-8"))
    (out / "index.html").write_text(index, encoding="utf-8", newline="\n")
    (out / "data").mkdir()
    for name, data in (("config", config), ("evaluation", summary)):
        text = json.dumps(data, ensure_ascii=False)
        (out / "data" / f"{name}.json").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export the demo mode as a static site.")
    parser.add_argument("out", type=Path, help="directory to create")
    export(parser.parse_args().out, WebSettings())
