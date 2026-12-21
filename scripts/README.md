# Scripts

Development and measurement tools. None of them runs in the API or the worker; each documented
number they produced is cited where it is used. Run them from the repository root with
`uv run python scripts/<name>.py --help`.

| Script | What it does | Referenced in |
|---|---|---|
| `download_corpus.py` | Verifies or refreshes the frozen eval corpus (SHA-256 checked) | [evals/datasets/corpus/README.md](../evals/datasets/corpus/README.md), ADR-0003, ADR-0013, `tests/integration/test_corpus.py` |
| `ingest_local.py` | Ingests local files through the real upload → queue → worker path and reports stage timings | [docs/gpu-measurement.md](../docs/gpu-measurement.md) |
| `bench_cache.py` | Latency of a full RAG miss vs an L1 exact hit vs an L2 semantic hit, plus Redis entry sizes | [README](../README.md) (Latency), ADR-0006 |
| `bench_model_device.py` | CPU vs CUDA latency of the embedding model and the reranker on the query path | [docs/gpu-measurement.md](../docs/gpu-measurement.md), ADR-0012 |
| `ollama_bench.py` | Compares local Ollama models on the grounded-answer task (the local model choice) | ADR-0007, `.env.example` |
| `measure_api_memory.py` | Peak memory of the API container with the production models loaded | `mem_limit` of `api-ml` in `docker-compose.yml` |
| `measure_worker_memory.py` | Peak memory of the ingestion worker container per embedding batch size | `mem_limit` of `worker` in `docker-compose.yml` |
| `measure_retrieval_join.py` | Cost of the `documents` JOIN in the retrieval queries at 100k chunks | ADR-0014 |
| `load_test.py` | Latency and throughput of `POST /v1/query` at 1, 2 and 4 clients, L1 cache off and on | [README](../README.md) (Operations and limitations), [docs/results/hardware-limit-4d21daf/](../docs/results/hardware-limit-4d21daf/) |
| `ram_watchdog.py` | Stops the listed processes when available RAM or Windows commit headroom falls below a floor | [docs/demo-runbook.md](../docs/demo-runbook.md), [CONTRIBUTING.md](../CONTRIBUTING.md), `tests/unit/test_ram_watchdog.py` |
| `_memory.py` | Shared memory probes (available RAM, commit used / limit, `llama-server` RSS) for the two above | `load_test.py`, `ram_watchdog.py` |
