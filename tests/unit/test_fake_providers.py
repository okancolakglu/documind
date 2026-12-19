from __future__ import annotations

import math
from collections.abc import Sequence

import pytest
from pydantic import BaseModel

from documind.core.errors import LLMSchemaError, ProviderError
from documind.domain.entities import ChatMessage
from documind.domain.ports import EmbeddingProvider, LLMProvider, Reranker, SchemaModel
from documind.providers.embeddings.fake import FakeEmbeddingProvider
from documind.providers.llm.fake import FakeLLMProvider
from documind.providers.reranker.fake import FakeReranker


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))  # inputs are unit vectors


class Answer(BaseModel):
    answerable: bool
    answer: str


# ------------------------------------------------------------------ port conformance


def test_fakes_satisfy_ports() -> None:
    assert isinstance(FakeEmbeddingProvider(), EmbeddingProvider)
    assert isinstance(FakeReranker(), Reranker)
    assert isinstance(FakeLLMProvider(), LLMProvider)


# ------------------------------------------------------------------ embeddings


async def test_embeddings_are_unit_vectors_of_configured_dim() -> None:
    embedder = FakeEmbeddingProvider(dim=64)
    vectors = await embedder.embed_documents(["annual leave policy", "", "!!!"])
    for vector in vectors:
        assert len(vector) == 64
        assert math.isclose(math.sqrt(sum(x * x for x in vector)), 1.0, rel_tol=1e-9)


async def test_embeddings_are_deterministic_across_instances() -> None:
    text = "Çalışanlar yılda 14 gün izin kullanır."
    first = await FakeEmbeddingProvider().embed_query(text)
    second = await FakeEmbeddingProvider().embed_query(text)
    assert first == second


async def test_similar_texts_are_closer_than_unrelated_texts() -> None:
    embedder = FakeEmbeddingProvider()
    query = await embedder.embed_query("How many days of annual leave do employees get?")
    related, unrelated = await embedder.embed_documents(
        [
            "Employees get 14 days of annual leave per year.",
            "The data center cooling system uses chilled water loops.",
        ]
    )
    assert cosine(query, related) > cosine(query, unrelated)


async def test_query_and_document_embeddings_agree() -> None:
    embedder = FakeEmbeddingProvider()
    text = "remote work policy"
    assert await embedder.embed_query(text) == (await embedder.embed_documents([text]))[0]


def test_embedding_dim_must_be_positive() -> None:
    with pytest.raises(ValueError, match="dim"):
        FakeEmbeddingProvider(dim=0)


# ------------------------------------------------------------------ reranker


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


async def test_reranker_orders_by_word_overlap_and_returns_logits() -> None:
    reranker = FakeReranker()
    scores = await reranker.rerank(
        "annual leave days",
        [
            "Office parking rules.",
            "Annual leave is 14 days.",
            "Leave requests go to HR.",
        ],
    )
    assert scores[1] > scores[2] > scores[0]
    # Logit scale: sigmoid recovers the overlap probability.
    assert math.isclose(sigmoid(scores[1]), 0.999, rel_tol=1e-6)
    assert math.isclose(sigmoid(scores[2]), 1 / 3, rel_tol=1e-6)


async def test_reranker_is_deterministic_and_order_preserving() -> None:
    reranker = FakeReranker()
    passages = ["b c", "a b", "a"]
    assert await reranker.rerank("a b", passages) == await reranker.rerank("a b", passages)
    assert len(await reranker.rerank("a b", passages)) == len(passages)


# ------------------------------------------------------------------ LLM

MESSAGES = [ChatMessage(role="system", content="Be terse."), ChatMessage("user", "Leave days?")]


async def test_llm_returns_queued_outputs_in_order_and_validates() -> None:
    llm = FakeLLMProvider(
        [{"answerable": True, "answer": "14 days"}, '{"answerable": false, "answer": ""}']
    )
    first = await llm.generate_structured(MESSAGES, Answer)
    second = await llm.generate_structured(MESSAGES, Answer)
    assert first.value == Answer(answerable=True, answer="14 days")
    assert second.value.answerable is False
    assert first.model == "fake-llm"
    assert first.usage.prompt_tokens == 4
    assert first.usage.completion_tokens > 0
    assert [call.schema_name for call in llm.calls] == ["Answer", "Answer"]
    assert llm.calls[0].messages == tuple(MESSAGES)


async def test_llm_falls_back_to_responder() -> None:
    def responder(messages: Sequence[ChatMessage], schema: type[SchemaModel]) -> dict[str, object]:
        return {"answerable": True, "answer": messages[-1].content.upper()}

    llm = FakeLLMProvider(responder=responder)
    result = await llm.generate_structured(MESSAGES, Answer)
    assert result.value.answer == "LEAVE DAYS?"


async def test_llm_rejects_output_that_violates_schema() -> None:
    llm = FakeLLMProvider([{"answer": "missing answerable"}, "not json"])
    with pytest.raises(LLMSchemaError):
        await llm.generate_structured(MESSAGES, Answer)
    with pytest.raises(LLMSchemaError):
        await llm.generate_structured(MESSAGES, Answer)


async def test_llm_without_scripted_output_raises() -> None:
    with pytest.raises(ProviderError, match="no scripted response"):
        await FakeLLMProvider().generate_structured(MESSAGES, Answer)
