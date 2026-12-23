"""Static export of the demo mode: self-contained, relative paths, no key."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from pydantic import SecretStr

from documind.web.export import export, render_index
from documind.web.settings import WebSettings

RESULTS = Path(__file__).parents[2] / "docs" / "results" / "phase6" / "full"
KEY = "client-key-never-shown"


@pytest.fixture
def site(tmp_path: Path) -> Path:
    out = tmp_path / "site"
    export(out, WebSettings(api_key=SecretStr(KEY), results_dir=RESULTS))
    return out


def test_the_page_is_demo_only_and_works_under_a_sub_path(site: Path) -> None:
    page = (site / "index.html").read_text(encoding="utf-8")
    assert "data-demo-only" in page
    local = re.findall(r'(?:src|href)="(?!https:|data:|#|\?)([^"]+)"', page)
    assert local
    for link in local:
        assert not link.startswith("/")
        assert (site / link).exists(), link


def test_the_policy_comes_before_anything_it_must_cover(site: Path) -> None:
    page = (site / "index.html").read_text(encoding="utf-8")
    assert "script-src 'self'" in page
    assert "frame-ancestors" not in page
    assert page.index("Content-Security-Policy") < page.index("<link")


def test_the_data_is_the_frozen_report_and_no_key_is_written(site: Path) -> None:
    summary = json.loads((site / "data" / "evaluation.json").read_text(encoding="utf-8"))
    assert summary["datasets"]["holdout"]["hit5"]["hybrid_rerank"]["mean"] == 0.75
    files = [p for p in site.rglob("*") if p.is_file()]
    assert all(KEY not in p.read_text(encoding="utf-8") for p in files)
    assert {p.suffix for p in files} == {".html", ".js", ".css", ".json"}


def test_it_refuses_to_overwrite_or_to_publish_without_a_report(tmp_path: Path) -> None:
    with pytest.raises(FileExistsError):
        export(tmp_path, WebSettings(results_dir=RESULTS))
    with pytest.raises(FileNotFoundError):
        export(tmp_path / "new", WebSettings(results_dir=tmp_path))
    with pytest.raises(ValueError, match="no longer contains"):
        render_index("<html></html>")
