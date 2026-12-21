"""Streamlit entry point: ``streamlit run src/documind/ui/app.py``.

The UI talks to the DocuMind API over HTTP only (``documind.ui.client``); import-linter forbids
it every other DocuMind layer.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

import streamlit as st

from documind.ui import pages


class PageSpec(NamedTuple):
    render: Callable[[], None]
    title: str
    # None for the default page: Streamlit serves it at "/" and ignores a url_path on it, so a
    # link to that path would open "Page not found".
    url_path: str | None
    default: bool = False


PAGES: tuple[PageSpec, ...] = (
    PageSpec(pages.documents_page, "Documents", None, default=True),
    PageSpec(pages.ask_page, "Ask", "ask"),
    PageSpec(pages.search_page, "Search (debug)", "search"),
    PageSpec(pages.metrics_page, "Metrics and evaluation", "metrics"),
)


def build_pages() -> list[st.Page]:
    return [
        st.Page(spec.render, title=spec.title, default=True)
        if spec.default
        else st.Page(spec.render, title=spec.title, url_path=spec.url_path)
        for spec in PAGES
    ]


def main() -> None:
    st.set_page_config(page_title="DocuMind", layout="wide")
    st.navigation(build_pages()).run()


if __name__ == "__main__":  # streamlit run executes this file as __main__
    main()
