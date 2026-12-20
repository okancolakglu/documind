"""QA dataset schema (evals/datasets/qa_v1.jsonl)."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from evals.relevance import GoldEvidence

Category = Literal["exact_term", "semantic", "multi_section", "unanswerable"]
# any: each gold entry alone answers the question (alternative sources).
# all: every gold entry is needed (the answer is spread over several sections).
GoldMatch = Literal["any", "all"]
# abstain_or_qualified: refusing is correct, and so is saying that the document does not give
# the requested detail while citing what it does say (topic_gold). Stating a fact that is not
# in the document (e.g. a number learnt in pre-training) is wrong. Definition: ADR-0013.
ExpectedBehavior = Literal["answer", "abstain", "abstain_or_qualified"]

DEFAULT_GOLD_MATCH: dict[str, GoldMatch | None] = {
    "exact_term": "any",
    "semantic": "any",
    "multi_section": "all",
    "unanswerable": None,
}


class GoldEntry(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    document: str
    pages: list[int] = Field(min_length=1)
    evidence: str = Field(min_length=10)

    def as_evidence(self) -> GoldEvidence:
        return GoldEvidence(self.document, tuple(self.pages), self.evidence)


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    question: str = Field(min_length=5)
    reference_answer: str
    category: Category
    tags: list[str] = []
    collection: Literal["tr", "en"]
    answerable: bool
    gold: list[GoldEntry] = []
    # For unanswerable "topic exists, requested info absent" questions: where the topic is.
    topic_gold: list[GoldEntry] = []
    # Terms the question must quote verbatim (article numbers, IDs); exempt from no-copy.
    exact_terms: list[str] = []
    gold_match: GoldMatch | None = None  # None -> DEFAULT_GOLD_MATCH[category]
    expected_behavior: ExpectedBehavior | None = None  # None -> answer / abstain
    notes: str = ""  # reviewer notes, e.g. why a default was overridden
    # Instructions for the grader, kept out of reference_answer so they never become claims in
    # Context Recall. Given to the judge only for the abstention and parametric-leak verdicts
    # (ADR-0016).
    grading_notes: str = ""

    @model_validator(mode="before")
    @classmethod
    def _defaults(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        data = dict(data)
        category = data.get("category")
        if data.get("gold_match") is None and category in DEFAULT_GOLD_MATCH:
            data["gold_match"] = DEFAULT_GOLD_MATCH[category]
        if data.get("expected_behavior") is None and "answerable" in data:
            data["expected_behavior"] = "answer" if data["answerable"] else "abstain"
        return data

    @model_validator(mode="after")
    def _consistent(self) -> Question:
        if self.answerable == (self.category == "unanswerable"):
            msg = f"{self.id}: answerable must be False exactly for category 'unanswerable'"
            raise ValueError(msg)
        if self.answerable and not self.gold:
            msg = f"{self.id}: an answerable question needs gold evidence"
            raise ValueError(msg)
        if not self.answerable and self.gold:
            msg = f"{self.id}: an unanswerable question has no gold (use topic_gold)"
            raise ValueError(msg)
        for problem in self._match_problems() + self._behavior_problems():
            raise ValueError(f"{self.id}: {problem}")
        return self

    def _match_problems(self) -> list[str]:
        if not self.answerable:
            return [] if self.gold_match is None else ["unanswerable questions have no gold_match"]
        if self.gold_match is None:
            return ["answerable questions need a gold_match"]
        if self.category == "multi_section" and self.gold_match != "all":
            return ["multi_section questions need gold_match 'all'"]
        if self.gold_match == "all" and len(self.gold) < 2:
            return ["gold_match 'all' needs at least two gold entries"]
        if self.gold_match != DEFAULT_GOLD_MATCH[self.category] and not self.notes:
            return ["a non-default gold_match needs a reason in notes"]
        return []

    def _behavior_problems(self) -> list[str]:
        if self.answerable and self.expected_behavior != "answer":
            return ["answerable questions expect 'answer'"]
        if not self.answerable and self.expected_behavior == "answer":
            return ["unanswerable questions cannot expect 'answer'"]
        if self.expected_behavior == "abstain_or_qualified" and not self.topic_gold:
            return ["'abstain_or_qualified' needs topic_gold: the qualified answer cites it"]
        return []

    @property
    def golds(self) -> list[GoldEvidence]:
        return [g.as_evidence() for g in self.gold]


def content_sha256(path: Path) -> str:
    """SHA-256 of a text file with line endings normalised to LF.

    The repository stores text with LF (``.gitattributes``), but a Windows checkout may hold
    CRLF. Hashing raw bytes would give the same dataset two identities, and the gate's
    fingerprint check (ADR-0008) would fail on every CI run against a baseline written on
    Windows.
    """
    data = path.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    return hashlib.sha256(data).hexdigest()


def load(path: Path) -> list[Question]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [Question.model_validate_json(line) for line in lines if line.strip()]


def by_category(questions: Iterable[Question]) -> dict[str, list[Question]]:
    out: dict[str, list[Question]] = {}
    for q in questions:
        out.setdefault(q.category, []).append(q)
    return out
