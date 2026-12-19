"""Regression on the committed eval corpus (parse + chunk only, no database or model)."""

from __future__ import annotations

import re
from functools import cache

import pytest
from evals.corpus import BY_FILENAME, chunk

from documind.domain.entities import ChunkDraft

PAGE_LABEL = re.compile(r"\bPage\s+(?:\d+|[ivxlc]+)\b")


@cache
def drafts(filename: str) -> tuple[ChunkDraft, ...]:
    return tuple(chunk(BY_FILENAME[filename]))


@pytest.mark.parametrize("filename", sorted(BY_FILENAME))
def test_no_page_labels_or_running_headers_in_chunk_text(filename: str) -> None:
    for d in drafts(filename):
        assert not PAGE_LABEL.search(d.content), (d.page_start, d.content[:80])
        assert "NIST AI 100-1 AI RMF 1.0" not in d.content
        assert "NIST CSWP 29 The NIST Cybersecurity Framework" not in d.content


def test_ai_rmf_headings_come_from_its_bookmarks() -> None:
    paths = {d.section_path for d in drafts("nist_ai_rmf_1_0.pdf")}
    assert "5. AI RMF Core > 5.2 Map" in paths
    assert "3. AI Risks and Trustworthiness > 3.1 Valid and Reliable" in paths
    assert any(p and p.startswith("Executive Summary") for p in paths)  # bookmark points at p1
    assert any(p and p.startswith("Appendix B:") for p in paths)  # bookmark points at p38


@pytest.mark.parametrize(
    ("filename", "first_heading_page"), [("nist_ai_rmf_1_0.pdf", 6), ("nist_csf_2_0.pdf", 6)]
)
def test_only_front_matter_lacks_a_section_path(filename: str, first_heading_page: int) -> None:
    for d in drafts(filename):
        if d.page_start >= first_heading_page:
            assert d.section_path, (d.page_start, d.content[:80])


def test_csf_bookmarks_with_enumeration_are_used() -> None:
    paths = {d.section_path for d in drafts("nist_csf_2_0.pdf")}
    assert "3. Introduction to CSF Profiles and Tiers > 3.2. CSF Tiers" in paths
    assert not any(p and p.startswith("The NIST Cybersecurity >") for p in paths)
