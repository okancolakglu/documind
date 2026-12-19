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
@dataclass(frozen=True, slots=True)
class TokenUsage:
    prompt_tokens: int
    completion_tokens: int


@dataclass(frozen=True, slots=True)
class LLMResult[T]:
    value: T
    model: str
    usage: TokenUsage
    latency_ms: float


class SchemaModel(Protocol):  # satisfied structurally by Pydantic models
    @classmethod
    def model_validate_json(cls, json_data: str, /) -> Self: ...
    @classmethod
    def model_json_schema(cls) -> dict[str, Any]: ...


@runtime_checkable
class LLMProvider(Protocol):
    @property
    def model_name(self) -> str: ...
    async def generate_structured[T: SchemaModel](
        self, messages: Sequence[ChatMessage], schema: type[T]
    ) -> LLMResult[T]: ...


@runtime_checkable
class EmbeddingProvider(Protocol):
    @property
    def model_name(self) -> str: ...
    @property
    def dim(self) -> int: ...
    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...
    async def embed_query(self, text: str) -> list[float]: ...


@runtime_checkable
class Reranker(Protocol):
    @property
    def model_name(self) -> str: ...
    async def rerank(self, query: str, passages: Sequence[str]) -> list[float]: ...  # logits


@runtime_checkable
class FileStorage(Protocol):
    async def put(self, key: str, data: bytes) -> str: ...  # returns storage_uri
    async def put_file(self, key: str, source: Path) -> str: ...  # moves the file (Phase 2)
    async def get(self, uri: str) -> bytes: ...
    async def delete(self, uri: str) -> None: ...


@runtime_checkable
class TokenCounter(Protocol):  # Phase 2: chunk sizing (ADR-0003)
    @property
    def name(self) -> str: ...
    def count(self, text: str) -> int: ...
```

`put_file` exists so that an upload streamed to a temporary file (ADR-0010) can be moved into
storage without being read into memory again. The local adapter uses `os.replace`, which is
atomic on the same filesystem, and falls back to copy-then-replace across filesystems.
`TokenCounter` is a port because the right tokenizer depends on the embedding model; the
default adapter is tiktoken `cl100k_base` (an approximation, see ADR-0003).

`SchemaModel` keeps the domain free of a Pydantic import: any class with these two classmethods
fits, and Pydantic models fit structurally. `runtime_checkable` lets tests assert conformance with
`isinstance`. That check only looks at member names; mypy verifies the signatures.

- Each LLM adapter uses its **vendor-native structured output** (OpenAI JSON-schema structured
  outputs, Anthropic tool use / structured outputs, Gemini `response_schema`, Ollama `format`
  with a JSON schema). Its result is always validated again with the Pydantic `schema`.
- Adapters live in `providers/llm/{openai,anthropic,gemini,ollama,fake}.py`,
  `providers/embeddings/`, `providers/reranker/`, `providers/storage/`, `providers/tokenizers/`.
- **Embedding adapters (Phase 2):** `fake`, `sentence_transformers` (model loaded once at
  process start, `normalize_embeddings=True`, inference in a worker thread behind an
  `anyio.CapacityLimiter(1)` so one process never runs two batches on the CPU at once),
  `openai` (raw httpx, sends `dimensions=EMBEDDING_DIM`) and `ollama` (`/api/embed`, vectors
  L2-normalised by the adapter). All of them check that every returned vector has
  `EMBEDDING_DIM` components and raise `EmbeddingDimensionError` otherwise. A wrong
  dimension must fail loudly at ingestion, not as a pgvector error deep inside the swap. HTTP
  adapters retry 408/409/429/5xx with exponential backoff and honour `Retry-After`.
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
