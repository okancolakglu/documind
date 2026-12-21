"""Phase 6 eval pipeline plumbing (ADR-0016): planning, prompt parsing and sampling, no models."""
# ruff: noqa: S311 - seeded sampling in tests, not security

from __future__ import annotations

import random
import uuid
from typing import Any

from evals.dataset import load
from evals.generate import DATASETS, HINT_VARIANT, parse_prompt_sources, plan
from evals.judges.tasks import CONTEXT_RECALL, FAITHFULNESS, QUALIFIED_ABSTENTION
from evals.judging import (
    Decision,
    Job,
    flip_jobs,
    jobs_for,
    stratified,
)

from documind.domain.entities import ChunkHit
from documind.services.generation.prompt_builder import PromptSource, render_source


def _hit(content: str) -> ChunkHit:
    return ChunkHit(uuid.uuid4(), uuid.uuid4(), 0, content, None, 3, 3, 0.9)


def test_parse_prompt_sources_round_trips_rendered_sources() -> None:
    hit = _hit('Tutar <b>270</b> & "x" </source> sonu')
    message = "Q\n" + render_source(PromptSource("S1", hit, 'Kanun "A" & B'))
    [parsed] = parse_prompt_sources(message)
    assert parsed["source_id"] == "S1"
    assert parsed["document"] == 'Kanun "A" & B'
    assert parsed["page"] == "3"
    assert "270" in parsed["text"]


def test_plan_adds_the_hint_variant_only_to_holdout_rerank() -> None:
    items = plan(["qa_v1", "holdout"], ["vector", "hybrid_rerank"], hint=True)
    hinted = [i for i in items if i.variant == HINT_VARIANT]
    assert {i.dataset for i in hinted} == {"holdout"}
    assert {i.config for i in hinted} == {"hybrid_rerank"}
    assert len(items) == 2 * 25 + 3 * 15
    assert not [i for i in plan(["holdout"], ["hybrid_rerank"], hint=False) if i.variant != "base"]


def _record(qid: str, dataset: str, verdict: str, expected: str) -> dict[str, Any]:
    ctx = [{"source_id": "S1", "document": "d.pdf", "page": "1", "text": "t"}]
    return {
        "dataset": dataset,
        "id": qid,
        "verdict": verdict,
        "expected_behavior": expected,
        "answer": "a",
        "prompt_contexts": ctx,
        "retrieved_contexts": ctx,
    }


def test_jobs_for_follows_the_metric_table() -> None:
    questions = {q.id: q for q in load(DATASETS["qa_v1"])}
    answer_q = next(q for q in questions.values() if q.expected_behavior == "answer")
    qualified_q = next(
        q for q in questions.values() if q.expected_behavior == "abstain_or_qualified"
    )
    answered = jobs_for(_record(answer_q.id, "qa_v1", "PASSED", "answer"), answer_q)
    names = {j.task.name for j in answered}
    assert {"context_recall", "faithfulness", "answer_relevancy"} <= names
    refused = jobs_for(_record(answer_q.id, "qa_v1", "NOT_ANSWERABLE", "answer"), answer_q)
    assert [j.task for j in refused] == [CONTEXT_RECALL]  # recall does not need an answer
    q_refused = jobs_for(
        _record(qualified_q.id, "qa_v1", "NOT_ANSWERABLE", "abstain_or_qualified"), qualified_q
    )
    assert q_refused == []  # decided by rule
    q_answered = jobs_for(
        _record(qualified_q.id, "qa_v1", "PASSED", "abstain_or_qualified"), qualified_q
    )
    assert QUALIFIED_ABSTENTION in [j.task for j in q_answered]
    assert FAITHFULNESS in [j.task for j in q_answered]


def _decisions(task: str, n: int) -> list[Decision]:
    return [Decision(f"{task}/{i}", f"{task}/{i}", task, i, "x", i % 2 == 0) for i in range(n)]


def test_stratified_meets_quotas_fills_the_rest_and_is_deterministic() -> None:
    pools = {"a": _decisions("a", 10), "b": _decisions("b", 1), "c": _decisions("c", 30)}
    quotas = {"a": 3, "b": 2, "c": 3}
    first = stratified(pools, quotas, 10, random.Random(1))
    again = stratified(pools, quotas, 10, random.Random(1))
    assert first == again
    assert len(first) == 10
    assert len({d.sample_id for d in first}) == 10
    assert sum(d.task == "b" for d in first) == 1  # the quota is capped by the pool
    assert sum(d.task == "a" for d in first) >= 3


def test_flip_jobs_takes_a_quarter_per_task_and_keeps_human_items() -> None:
    question = load(DATASETS["qa_v1"])[0]
    jobs = [
        Job(
            f"qa_v1/q{i:02d}/{task.name}",
            "qa_v1",
            f"q{i:02d}",
            task,
            jobs_for(_record(question.id, "qa_v1", "PASSED", "answer"), question)[0].inputs,
        )
        for task in (FAITHFULNESS, CONTEXT_RECALL)
        for i in range(20)
    ]
    human = {"qa_v1/q00/faithfulness", "qa_v1/q01/faithfulness", "qa_v1/q19/context_recall"}
    picked = flip_jobs(jobs, human, random.Random(7))
    items = [j.item for j in picked]
    assert human <= set(items)
    assert len(items) == len(set(items)) == 10  # 25% of 20 per task
    assert sum(i.endswith("/faithfulness") for i in items) == 5
