"""The CI model-cache key follows the pinned revisions instead of a hand-written string."""

from __future__ import annotations

from pathlib import Path

import pytest
from evals.runner import DEFAULT_RERANKER, EMBEDDINGS, RERANKERS
from evals.tools.hf_cache_key import cache_key, main

WORKFLOWS = Path(__file__).resolve().parents[2] / ".github" / "workflows"


def test_nightly_key_has_both_pinned_revisions() -> None:
    key = cache_key("bge-m3", "default")
    assert key == (
        f"hf-bge-m3-{EMBEDDINGS['bge-m3'].revision}"
        f"-{DEFAULT_RERANKER}-{RERANKERS[DEFAULT_RERANKER].revision}"
    )
    assert "9a0624b896d81da7492a910ffa53731274b6cf3d" in key


def test_pr_key_has_no_reranker() -> None:
    assert cache_key("minilm", "none") == f"hf-minilm-{EMBEDDINGS['minilm'].revision}"


def test_a_repin_changes_the_key(monkeypatch: pytest.MonkeyPatch) -> None:
    before = cache_key("bge-m3", "default")
    old = EMBEDDINGS["bge-m3"]
    monkeypatch.setitem(EMBEDDINGS, "bge-m3", type(old)(old.model, "0" * 40, 1024, 1024, 16))
    assert cache_key("bge-m3", "default") != before


def test_cli_prints_the_key(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--embedding", "minilm", "--reranker", "none"]) == 0
    assert capsys.readouterr().out.strip() == cache_key("minilm", "none")


@pytest.mark.parametrize("workflow", ["ci.yml", "nightly-eval.yml"])
def test_workflows_do_not_hand_write_model_revisions(workflow: str) -> None:
    text = (WORKFLOWS / workflow).read_text(encoding="utf-8")
    assert "evals.tools.hf_cache_key" in text
    pinned = [s.revision for s in (*EMBEDDINGS.values(), *RERANKERS.values())]
    for revision in pinned:
        assert revision[:7] not in text, f"{workflow} spells revision {revision[:7]} by hand"
