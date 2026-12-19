# ADR-0007: Provider-agnostic ports with vendor-native structured output

- **Status:** Accepted
- **Date:** 2026-12-19
- **Related:** [ADR-0005](0005-hallucination-defense-and-guardrails.md), [ADR-0008](0008-observability-and-evaluation.md)

## Context

DocuMind must run with Ollama in development, OpenAI or Anthropic for eval/demo, optionally Gemini,
and a **fake** provider in tests and CI (paid APIs are forbidden there). The hallucination defense
depends on **reliable structured output**, and observability depends on **exact token counts**
per call. Business logic must not depend on any vendor SDK.

## Decision

Define Protocols in `domain/ports.py` (pure Python, no framework imports):

```python
class LLMResult(Generic[T]):        # frozen dataclass
    value: T
    model: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float

class LLMProvider(Protocol):
    async def generate_structured(
        self, messages: Sequence[Message], schema: type[T]
    ) -> LLMResult[T]: ...

class EmbeddingProvider(Protocol):
    model_name: str
    dim: int
    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...
    async def embed_query(self, text: str) -> list[float]: ...

class Reranker(Protocol):
    async def rerank(self, query: str, passages: Sequence[str]) -> list[float]: ...

class FileStorage(Protocol):
    async def put(self, key: str, data: bytes) -> str: ...   # returns storage_uri
    async def get(self, uri: str) -> bytes: ...
    async def delete(self, uri: str) -> None: ...
```

- Each LLM adapter uses its **vendor-native structured output** (OpenAI JSON-schema structured
  outputs, Anthropic tool use / structured outputs, Gemini `response_schema`, Ollama `format`
  with a JSON schema). Its result is always validated again with the Pydantic `schema`.
- Adapters live in `providers/llm/{openai,anthropic,gemini,ollama,fake}.py`,
  `providers/embeddings/`, `providers/reranker/`, `providers/storage/`.
- **Only `providers/factory.py` selects concrete adapters**, based on settings. Services receive
  ports via dependency injection. This rule is enforced by import-linter.
- The fake providers are deterministic (scripted LLM outputs, hash-based embeddings) and make every
  branch testable without network access.
- The judge model used in evals is configured separately and must differ from the generator.

## Alternatives considered

| Alternative | Why not |
|---|---|
| LiteLLM | Wide dependency surface; a lowest-common-denominator abstraction over structured output; less control over token accounting and error mapping. |
| LangChain / LlamaIndex | Large, fast-moving dependency tree; hides the retrieval and prompt logic this project exists to demonstrate and defend; harder to type strictly. |
| Direct vendor SDK calls in services | Couples business logic to one vendor; no fake for tests. |
| Prompt-based "please return JSON" | Unreliable parsing; vendor-native schemas are far more robust. |

## Consequences

**Positive**

- Switching provider is a configuration change; tests run offline with fakes.
- Exact per-call token counts feed cost accounting (ADR-0008).
- Strict typing end to end (`LLMResult[GeneratedAnswer]`).

**Negative / costs**

- We write and maintain one adapter per vendor (small, but it must track SDK changes).
- Vendor differences in schema support (e.g. unsupported JSON-schema keywords) must be handled per
  adapter; schemas are kept simple on purpose.

## Verification

- Contract tests run the same test suite against every adapter that can run offline (fake, and
  Ollama in an optional local job); vendor adapters get unit tests with recorded/mocked HTTP.
- import-linter contract: only `providers.factory` imports concrete adapters.

## Revisit when

The number of supported vendors grows so much that adapter maintenance becomes a burden.
