# GPU measurement: CUDA venv, commands and results (2026-12-20)

How the CPU-vs-CUDA numbers in [ADR-0012](adr/0012-reranker-model-and-budget.md#gpu-measurement-phase-5)
and the real-model cache benchmark in [ADR-0006](adr/0006-generational-semantic-cache.md) were
produced, so that they can be repeated. The project's own `.venv` stays CPU-only (`uv sync
--extra ml` pins the CPU torch index); the CUDA build lives in a scratch venv, `.venv-cuda`
(gitignored), and there is deliberately **no** `ml-cuda` extra.

## Machine

- RTX 5060 Laptop GPU (Blackwell, 8 GB VRAM), driver 591.91; 16 GB host RAM.
- Docker Desktop VM 4.8 GiB, running only `postgres` and `redis` for these measurements.
- Ollama 0.40.25 native on the host, `qwen3.5:4b` (Q4_K_M), thinking off.

## The CUDA venv

torch 2.16.0 (the version in `uv.lock`) has no `cu128` wheel on Windows; the lowest CUDA build
of 2.16.0 is `cu132`, which the 591 driver supports. Blackwell needs CUDA 12.8 or newer.

```bash
uv venv .venv-cuda --python 3.12
uv pip install --python .venv-cuda torch==2.16.0 --index-url https://download.pytorch.org/whl/cu132
# every other dependency at the locked version (torch lines removed):
uv export --no-hashes --extra ml --no-emit-project --no-dev --format requirements-txt \
  | grep -v '^torch' > req-cuda.txt
uv pip install --python .venv-cuda -r req-cuda.txt
uv pip install --python .venv-cuda --no-deps -e .
.venv-cuda/Scripts/python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
# 2.16.0+cu132 True
```

## Commands

```bash
# 1. model latency per device, one process per device (PowerShell: $env:PYTHONPATH="src")
PYTHONPATH=src .venv-cuda/Scripts/python scripts/bench_model_device.py --devices cpu --rounds 2 \
  --out evals/reports/gpu/device_cpu.json
PYTHONPATH=src .venv-cuda/Scripts/python scripts/bench_model_device.py --devices cuda --rounds 4 \
  --out evals/reports/gpu/device_cuda_fp16.json
PYTHONPATH=src .venv-cuda/Scripts/python scripts/bench_model_device.py --devices cuda --rounds 4 \
  --no-cuda-fp16 --out evals/reports/gpu/device_cuda_native.json

# 2. fp16 must not change retrieval quality: eval A/B/C on CUDA, gate against the CPU baseline
docker compose up -d postgres redis
PYTHONPATH=src .venv-cuda/Scripts/python -m evals.runner --stage retrieval \
  --configs vector,hybrid,hybrid_rerank --device cuda \
  --database-url postgresql+asyncpg://documind:documind@localhost:5432/postgres
uv run python -m evals.gate check --report evals/reports/<ts>/report.json \
  --baseline evals/baselines/retrieval_baseline.json

# 3. real-model API on the host (bge-m3 + gte on CUDA, Ollama qwen3.5:4b)
#    scratch database documind_bench (dropped afterwards), migrated with `alembic upgrade head`, corpus ingested with
#    scripts/ingest_local.py (collections eval-tr / turkish and eval-en / english)
DATABASE_URL=postgresql+asyncpg://documind:documind@localhost:5432/documind_bench \
REDIS_URL=redis://localhost:6379/0 EMBEDDING_PROVIDER=sentence_transformers \
RERANKER_PROVIDER=cross_encoder LLM_PROVIDER=ollama DEVICE=cuda RATE_LIMIT_REQUESTS=100000 \
PYTHONPATH=src .venv-cuda/Scripts/python -m uvicorn documind.main:create_app --factory --port 8001
uv run python scripts/bench_cache.py --api-url http://127.0.0.1:8001 \
  --collections tr=eval-tr,en=eval-en --redis-url redis://localhost:6379/0 --flush --repeats 2
```

`REDIS_URL` must use database 0: the Redis Query Engine refuses `FT.CREATE` elsewhere, and L2 is
then disabled (ADR-0006).

## Results

**Model latency** (`scripts/bench_model_device.py`, production adapters; rerank = 20 passages of
~1 800 characters at `max_length` 512, so slightly above a real query's 450-token chunks):

| | CPU float32 | CUDA float16 | CUDA float16, qwen3.5:4b resident |
|---|---:|---:|---:|
| embed_query p50 / p95 ms | 58.4 / 66.8 | 11.2 / 20.5 | 12.7 / 22.0 |
| rerank 20×512 p50 / p95 ms | 4 313 / 4 774 | 109.3 / 116.3 | 109.7 / 116.9 |
| model load s | 21.1 | 9.7 | |

**VRAM** (nvidia-smi, whole GPU):

| resident | MiB |
|---|---:|
| bge-m3 + gte, float16 | 2 298 (torch peak allocated 1 875) |
| bge-m3 + gte, checkpoint dtype (bge-m3 float32, gte float16) | 3 376 |
| qwen3.5:4b alone (Ollama, 4 096 context) | 3 758 |
| **qwen3.5:4b + bge-m3 + gte float16** | **6 055 of 8 151** |

float16 saves ~1.1 GB, which is what leaves 2 GB of headroom next to the LLM.

**Quality**: the CUDA float16 run matched the CPU float32 baseline exactly on every metric of A, B
and C (gate PASS, all deltas 0.000). The top rerank score per question moved by at most 0.00057
(mean 0.00018); no question crossed the 0.40 evidence threshold (closest: q21, 0.3933 → 0.3934).

**Real-model API** (`scripts/bench_cache.py`, 18 answerable qa_v1 questions; first ask, two
repeats, the cache_pairs_v1 paraphrase; `CACHE_SEMANTIC_MODE=shadow`):

| cache_status | n | client p50 / p95 ms | server p50 / p95 ms |
|---|---:|---:|---:|
| MISS | 40 | 2 410 / 5 510 | 2 407 / 5 507 |
| EXACT_HIT | 32 | 5.9 / 7.2 | 3.5 / 4.4 |

Stages of a miss, server p50 / p95 ms: embed 13.7 / 25.3, cache_semantic 1.6 / 2.3, retrieval
131 / 191 (rerank 77 / 121 of it), **LLM 2 173 / 5 356**, output guard 3.1 / 6.8, cache write
2.1 / 2.7, corpus_version read 2.8 / 3.5. On the GPU the LLM is ~90% of a miss. The first query
includes the cold start (qwen load: LLM 9.3 s, embed 445 ms, rerank 367 ms) and sits in the p95.

**CPU comparison** (not re-run end to end, see "Memory" below): the Phase 3 nightly report on CPU
gives config C retrieval p50 2 847 / p95 4 735 ms (rerank 2 795 / 4 682), query embedding
55 / 61 ms. A CPU miss is therefore about retrieval 2.8 s + LLM 2.2 s ≈ 5 s p50, against 2.4 s on
the GPU; the L1 hit is the same on both (no model runs).

## Memory: what limits this machine

Host RAM, not VRAM. A process that loads bge-m3 and gte peaks at ~4 GB RSS even with
`DEVICE=cuda` (weights pass through host memory before the move), and the host API's commit
charge was 8 GB. With the API, Ollama and the 4.8 GiB Docker VM running, free RAM fell to
569 MiB at the end of the benchmark; the API was stopped right after. A full CPU run of the API
(models resident in RAM, ~4 GB) next to Ollama did not fit in the free memory (2.8 GB) and was
not attempted.

## Not done: a compose `gpu` profile

The gain is large (rerank ~40×), but a CUDA image (torch cu132 layers of several GB) was not
built: building and running it inside the 4.8 GiB Docker VM next to Postgres and Redis could not
be verified to fit, and the VM memory is not raised (user decision). The host path above is the
measured and documented one; a `gpu` profile is added only once an image build has been
verified.
