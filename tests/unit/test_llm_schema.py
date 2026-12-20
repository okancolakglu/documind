from __future__ import annotations

import pytest

from documind.providers.llm._schema import (
    anthropic_schema,
    gemini_schema,
    inline_refs,
    ollama_schema,
    openai_schema,
)
from documind.schemas.query import LLMAnswer

SCHEMA = LLMAnswer.model_json_schema()


def test_pydantic_schema_uses_refs_that_vendors_get_inlined() -> None:
    assert "$defs" in SCHEMA
    inlined = inline_refs(SCHEMA)
    assert "$defs" not in inlined
    assert "$ref" not in str(inlined)
    assert inlined["properties"]["citations"]["items"]["properties"]["quote"]["type"] == "string"


def test_recursive_refs_are_rejected() -> None:
    recursive = {
        "$defs": {"Node": {"type": "object", "properties": {"next": {"$ref": "#/$defs/Node"}}}},
        "$ref": "#/$defs/Node",
    }
    with pytest.raises(ValueError, match="recursive"):
        inline_refs(recursive)


def test_field_names_are_never_dropped_even_if_they_look_like_keywords() -> None:
    schema = {
        "type": "object",
        "title": "X",
        "properties": {"title": {"type": "string", "title": "Title", "maxLength": 5}},
    }
    out = openai_schema(schema)
    assert "title" in out["properties"]
    assert out["properties"]["title"] == {"type": "string"}
    assert "title" not in out


@pytest.mark.parametrize("prepare", [openai_schema, anthropic_schema])
def test_strict_vendors_get_closed_objects(prepare: object) -> None:
    assert callable(prepare)
    out = prepare(SCHEMA)
    assert out["additionalProperties"] is False
    assert out["properties"]["citations"]["items"]["additionalProperties"] is False


def test_gemini_schema_has_no_unsupported_keywords() -> None:
    out = gemini_schema({"type": "object", "properties": {"k": {"const": "S1"}}})
    assert out == {"type": "object", "properties": {"k": {"enum": ["S1"]}}}


def test_ollama_schema_keeps_structure() -> None:
    out = ollama_schema(SCHEMA)
    assert out["required"] == ["answerable", "answer", "citations"]
    assert "description" in out["properties"]["answer"]
