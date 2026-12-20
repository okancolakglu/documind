# ADR-0007: Provider-agnostic ports with vendor-native structured output

- **Status:** Accepted (amended in Phase 4: LLM adapters over raw HTTP, retry and repair contract, injection-classifier port)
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

## Phase 4 amendments

1. **LLM adapters use raw httpx, no vendor SDK**, like the embedding adapters of Phase 2.
   One small module per vendor builds the request and maps the response; the shared base
   (`providers/llm/_base.py`) holds everything else. Reasons: no SDK has to agree with our
   retry policy (SDKs retry on their own), token usage and error mapping are explicit, and
   respx mocks the exact HTTP exchange in tests. Cost: we track API changes ourselves.
2. **Native structured output per vendor**:

   | vendor | endpoint | mechanism | schema preparation |
   |---|---|---|---|
   | OpenAI | `POST /chat/completions` | `response_format: {type: json_schema, strict: true}` | refs inlined; every object closed, every property required |
   | Anthropic | `POST /v1/messages`, `anthropic-version: 2026-10-21` | `output_config.format: {type: json_schema}` | refs inlined; objects closed; string/number bounds removed |
   | Gemini | `POST /models/{m}:generateContent` | `responseMimeType: application/json` + `responseSchema` | OpenAPI subset: no `additionalProperties`, `const` → `enum` |
   | Ollama | `POST /api/chat` | `format: <JSON schema>` | refs inlined |

   - Anthropic was checked against the current documentation. `output_config.format` is the
     canonical parameter; the old top-level `output_format` is deprecated. Forced tool use is
     rejected by the current models, so tool use is not the mechanism. API version 2026-10-21
     rejects `temperature`, `top_p` and `top_k`, so none is sent; depth is set with
     `output_config.effort` (`ANTHROPIC_EFFORT`, default `medium`). For models that support it,
     the server-side refusal fallback (`fallbacks: "default"`, beta header
     `server-side-fallback-2026-07-01`) is enabled. A remaining `stop_reason: "refusal"` is a
     `ProviderError`.
   - OpenAI's reasoning models reject a non-default `temperature`, so none is sent.
   - Ollama gets `num_ctx` (`OLLAMA_NUM_CTX`, default 8192) explicitly. Its default context
     silently truncates the prompt from the front, which would cut the system prompt.
3. **Common contract** (all adapters):
   - timeout `LLM_TIMEOUT_SECONDS`;
   - retries (tenacity) for network errors, timeouts and HTTP 408/409/429/5xx/529:
     exponential backoff with jitter, `Retry-After` honoured up to 60 s, at most
     `LLM_MAX_RETRIES` retries; other 4xx fail at once;
   - the output is always validated again with the Pydantic schema;
   - **one repair turn**: the model gets its invalid output and the validation error back once.
     A second failure raises `LLMSchemaError`. More turns multiply cost for a model that is
     unlikely to recover, and the orchestrator turns the error into a refusal;
   - usage is summed over the repair turn, and latency covers retries and repair.
4. **Model defaults** are settings: `OPENAI_LLM_MODEL`, `ANTHROPIC_LLM_MODEL`,
   `GEMINI_LLM_MODEL`, `OLLAMA_LLM_MODEL`; `LLM_MODEL` overrides them.
5. **`InjectionClassifier` port** for the optional input-guard classifier (ADR-0005), with a
   transformers adapter (lazy import, `ml` extra) and a fake. It is selected in the factory and
   is `None` unless `INJECTION_CLASSIFIER_ENABLED`.
6. **Live tests** (`-m live`) call a real provider only with `DOCUMIND_LIVE=1` and are excluded
   in CI by marker.
7. **Local model choice** (`OLLAMA_LLM_MODEL=qwen3.5:4b`, `OLLAMA_THINK=false`), measured
   with `scripts/ollama_bench.py` on Ollama 0.40.25. The machine has an RTX 5060 Laptop GPU
   (8 GB VRAM), and Ollama ran all three models 100% on the GPU. The task bench was two fixed
   prompts (Turkish source, and English source with a Turkish answer), 2 runs each.

   | model | TR / EN prompt tokens, same paragraph | tokens per TR word | prefill t/s | decode t/s | task: valid, verified quote, Turkish | s/answer | host RAM used |
   |---|---|---|---|---|---|---|---|
   | **qwen3.5:4b** (think off) | 102 / 79 (1.29) | 1.96 | 1798 | 41 (echo), 93 (task) | 4/4, 4/4, 4/4 | 1.8 | ~0.7 GB |
   | gemma4:e4b (default thinking) | 97 / 82 (1.18) | 1.87 | 2482 | 179 (task) | 4/4, 4/4, 4/4 | 4.5 (~800 tokens) | ~2.5 GB |
   | gemma4:e4b (think off) | | | | 148 (task) | 4/4, 4/4, 4/4 | 1.3 | ~3.4 GB |
   | qwen2.5:7b-instruct | 118 / 79 (1.49) | 2.27 | 2341 | 70 | 4/4, 4/4, 4/4 | 2.4 | ~0.7 GB |

   - All three passed the small task bench.
   - gemma4:e4b is the fastest with thinking off and has the most efficient Turkish tokenizer.
     But it took the most host RAM, which is the binding constraint here (15.6 GB, about 3 GB
     free next to Docker). Its llama-server also crashed once (`0xc0000409`, stack buffer
     overrun) on the warm-up call with `think=false`.
   - qwen2.5:7b uses 15% more tokens than qwen3.5 for the same Turkish text, and is slower.
   - qwen3.5:4b's thinking is turned off: it is not needed for grounded answers over five short
     sources. Models without a thinking mode accept `think=false` too (measured), so the
     default is safe for any model.
   - The unused models were removed (`ollama rm`; models directory 14 GB → 3.1 GB).

## Revisit when

The number of supported vendors grows so much that adapter maintenance becomes a burden.
