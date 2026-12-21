"""Every Hugging Face model the providers or the eval load is pinned to a full commit SHA.

A branch or a ``refs/pr/N`` name moves; a 40-character commit SHA does not (ADR-0012,
"Model source pinning"). Ollama tags (LLM, judge) are not Hugging Face revisions and are
recorded by digest in the eval manifests instead (ADR-0016).
"""

from __future__ import annotations

import re

import pytest
from evals.runner import EMBEDDINGS, RERANKERS

from tests.conftest import make_settings

FULL_SHA = re.compile(r"^[0-9a-f]{40}$")


# LLM and judge model names are provider model ids or Ollama tags, not Hugging Face repos.
NOT_HUGGING_FACE = {
    "llm_model",
    "openai_llm_model",
    "anthropic_llm_model",
    "gemini_llm_model",
    "ollama_llm_model",
    "judge_model",
}


def hugging_face_model_fields() -> list[str]:
    fields = type(make_settings()).model_fields
    return sorted(n for n in fields if n.endswith("_model") and n not in NOT_HUGGING_FACE)


def model_revision_pairs() -> dict[str, tuple[str, object]]:
    settings = make_settings()
    return {
        name: (
            getattr(settings, name),
            getattr(settings, name.removesuffix("_model") + "_revision", None),
        )
        for name in hugging_face_model_fields()
    }


def test_the_hugging_face_model_settings_are_known() -> None:
    # A new *_model setting must be classified: Hugging Face (needs a *_revision) or not.
    assert hugging_face_model_fields() == [
        "embedding_model",
        "injection_classifier_model",
        "reranker_model",
    ]


@pytest.mark.parametrize(("field", "pair"), sorted(model_revision_pairs().items()))
def test_provider_defaults_are_pinned_to_a_full_commit_sha(
    field: str, pair: tuple[str, object]
) -> None:
    model, revision = pair
    assert isinstance(revision, str), f"{field}={model} has no pinned revision"
    assert FULL_SHA.match(revision), f"{field}={model}: {revision!r} is not a full commit SHA"


@pytest.mark.parametrize(
    ("name", "revision"),
    [(f"embedding:{k}", v.revision) for k, v in EMBEDDINGS.items()]
    + [(f"reranker:{k}", v.revision) for k, v in RERANKERS.items()],
)
def test_eval_models_are_pinned_to_a_full_commit_sha(name: str, revision: str) -> None:
    assert FULL_SHA.match(revision), f"{name}: {revision!r} is not a full commit SHA"


def test_eval_and_provider_defaults_use_the_same_bge_m3_commit() -> None:
    settings = make_settings()
    assert EMBEDDINGS["bge-m3"].model == settings.embedding_model
    assert EMBEDDINGS["bge-m3"].revision == settings.embedding_revision


def test_reranker_remote_code_is_off_by_default() -> None:
    # Remote code lives in another repo (Alibaba-NLP/new-impl) that the model revision does
    # not pin; the production gte revision loads with native transformers code instead.
    assert make_settings().reranker_trust_remote_code is False
