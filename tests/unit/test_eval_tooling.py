"""Eval relevance rule and dataset checks (no corpus or model needed)."""

from __future__ import annotations

from pathlib import Path

import pytest
from evals.dataset import Question, content_sha256
from evals.relevance import GoldEvidence, canonical, matched_gold, matches
from evals.tools.validate_dataset import longest_shared_run
from pydantic import ValidationError

GOLD = GoldEvidence(
    "a.pdf", (24,), "Fazla çalışma süresinin toplamı bir yılda ikiyüzyetmiş saatten fazla olamaz"
)
CHUNK = (
    "Madde 41 - ... işçinin onayının alınması gerekir. FAZLA ÇALIŞMA süresinin toplamı bir yılda "
    "ikiyüzyetmiş saatten\nfazla olamaz.15 (Ek fıkra: 10/9/2014-6552/4 md.)"
)


def test_relevant_when_document_page_and_evidence_all_match() -> None:
    assert matches(GOLD, document="a.pdf", page_start=23, page_end=24, text=CHUNK)


@pytest.mark.parametrize(
    ("document", "pages", "text"),
    [
        ("b.pdf", (24, 24), CHUNK),  # other document
        ("a.pdf", (25, 26), CHUNK),  # pages do not overlap
        (
            "a.pdf",
            (24, 24),
            "Madde 41 - fazla çalışma yapılabilir.",
        ),  # evidence elsewhere on the page
    ],
)
def test_not_relevant_when_any_condition_fails(
    document: str, pages: tuple[int, int], text: str
) -> None:
    assert not matches(GOLD, document=document, page_start=pages[0], page_end=pages[1], text=text)


def test_matched_gold_reports_which_entries_a_chunk_covers() -> None:
    other = GoldEvidence("a.pdf", (24,), "haftalık kırkbeş saati aşan çalışmalardır")
    assert matched_gold(
        [other, GOLD], document="a.pdf", page_start=24, page_end=24, text=CHUNK
    ) == [1]


def test_canonical_folds_turkish_case_and_whitespace() -> None:
    assert canonical("İŞÇİ\n  ILIK") == "işçi ılık"


def test_shared_run_ignores_declared_exact_terms() -> None:
    source = "Madde 68 - Yedibuçuk saatten fazla süreli işlerde bir saat ara dinlenmesi verilir"
    assert longest_shared_run("Madde 68 nedir?", source, ["Madde 68"])[0] == 0
    run, phrase = longest_shared_run("saatten fazla süreli işlerde ne olur", source, [])
    assert (run, phrase) == (4, "saatten fazla süreli işlerde")


def _question(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "id": "q1",
        "question": "Soru nedir?",
        "reference_answer": "x",
        "category": "semantic",
        "collection": "tr",
        "answerable": True,
        "gold": [{"document": "a.pdf", "pages": [1], "evidence": "kanıt metni burada"}],
    }
    return base | overrides


def test_question_schema_enforces_answerable_consistency() -> None:
    Question.model_validate(_question())
    with pytest.raises(ValidationError, match="answerable must be False"):
        Question.model_validate(_question(category="unanswerable"))
    with pytest.raises(ValidationError, match="needs gold"):
        Question.model_validate(_question(gold=[]))
    with pytest.raises(ValidationError, match="has no gold"):
        Question.model_validate(_question(category="unanswerable", answerable=False))
    with pytest.raises(ValidationError):
        Question.model_validate(_question(unknown_field=1))


def test_gold_match_and_behaviour_defaults_follow_the_category() -> None:
    semantic = Question.model_validate(_question())
    assert (semantic.gold_match, semantic.expected_behavior) == ("any", "answer")
    two = [
        {"document": "a.pdf", "pages": [1], "evidence": "birinci kanıt metni"},
        {"document": "a.pdf", "pages": [2], "evidence": "ikinci kanıt metni"},
    ]
    multi = Question.model_validate(_question(category="multi_section", gold=two))
    assert multi.gold_match == "all"
    unanswerable = Question.model_validate(
        _question(category="unanswerable", answerable=False, gold=[])
    )
    assert (unanswerable.gold_match, unanswerable.expected_behavior) == (None, "abstain")


def test_gold_match_rules() -> None:
    two = [
        {"document": "a.pdf", "pages": [1], "evidence": "birinci kanıt metni"},
        {"document": "a.pdf", "pages": [2], "evidence": "ikinci kanıt metni"},
    ]
    with pytest.raises(ValidationError, match="multi_section questions need gold_match 'all'"):
        Question.model_validate(_question(category="multi_section", gold=two, gold_match="any"))
    with pytest.raises(ValidationError, match="at least two"):
        Question.model_validate(_question(gold_match="all", notes="x"))
    with pytest.raises(ValidationError, match="needs a reason"):
        Question.model_validate(_question(gold=two, gold_match="all"))
    Question.model_validate(_question(gold=two, gold_match="all", notes="each half is needed"))


def test_expected_behaviour_rules() -> None:
    topic = [{"document": "a.pdf", "pages": [7], "evidence": "en kısa sürede bildirir"}]
    base = {"category": "unanswerable", "answerable": False, "gold": []}
    qualified = Question.model_validate(
        _question(**base, topic_gold=topic, expected_behavior="abstain_or_qualified")
    )
    assert qualified.expected_behavior == "abstain_or_qualified"
    with pytest.raises(ValidationError, match="needs topic_gold"):
        Question.model_validate(_question(**base, expected_behavior="abstain_or_qualified"))
    with pytest.raises(ValidationError, match="cannot expect 'answer'"):
        Question.model_validate(_question(**base, expected_behavior="answer"))
    with pytest.raises(ValidationError, match="expect 'answer'"):
        Question.model_validate(_question(expected_behavior="abstain"))


def test_dataset_hash_ignores_line_endings(tmp_path: Path) -> None:
    lf, crlf = tmp_path / "lf.jsonl", tmp_path / "crlf.jsonl"
    lf.write_bytes(b'{"id": "q01"}\n{"id": "q02"}\n')
    crlf.write_bytes(b'{"id": "q01"}\r\n{"id": "q02"}\r\n')
    assert content_sha256(lf) == content_sha256(crlf)
    crlf.write_bytes(b'{"id": "q01"}\r\n{"id": "q03"}\r\n')
    assert content_sha256(lf) != content_sha256(crlf)
