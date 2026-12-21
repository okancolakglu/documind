# ADR-0012: Reranker model, candidate budget and max_length

- **Status:** Accepted (2026-12-20). Supersedes the "top-30 rerank" and reranker-model items of [ADR-0004](0004-hybrid-retrieval-rrf-rerank.md); amended 2026-12-21: loading onto the GPU with `device_map`, every Hugging Face model pinned to a full commit SHA, bge-m3 fallback revision
- **Date:** 2026-12-20
- **Related:** [ADR-0004](0004-hybrid-retrieval-rrf-rerank.md), [ADR-0005](0005-hallucination-defense-and-guardrails.md), [ADR-0008](0008-observability-and-evaluation.md), [ADR-0013](0013-evaluation-dataset-and-relevance.md)

## Context

ADR-0004 fixed the shape of the pipeline (fused top-30 → cross-encoder → top-5) and named
`BAAI/bge-reranker-v2-m3` as the reranker. On the target hardware (CPU only, 16 threads) the
first real evaluation showed the reranker to be **more than 99% of query latency**:
about 11 s p50 and 19 s p95 per query at 30 candidates and `max_length` 512. Retrieval
itself (embed, vector, lexical, fusion) takes about 110 ms.

That is too slow for an interactive product. It also makes the evidence gate (ADR-0005) depend
on whichever model is chosen, because each model has its own score scale.

Two principles constrain the choice:

1. **Supply chain.** At equal quality, prefer a model that loads with
   `trust_remote_code=False`. A model that needs remote code runs arbitrary Python from the
   Hub at load time. That code must then be pinned to a commit and reviewed.
2. **Measure, don't assume.** Every candidate is pinned to a revision and measured on the
   same candidates, which are the hybrid fused lists for the 25 questions of `qa_v1`.

## Measurement

Run on 2026-12-19 by `python -m evals.runner --stage retrieval --rerank-matrix`
(reports `20261219T215401Z`, and `20261219T220236Z` for the float32 re-run of gte). Metrics
are over the 20 answerable questions. Latency is per query, after a warm-up.

| reranker (revision) | params | N | max_len | p50 ms | p95 ms | hit@5 | MRR@10 | cov nDCG@5 | recall@5 |
|---|---|---|---|---|---|---|---|---|---|
| bge-reranker-v2-m3 (953dc6f) | 568M | 20 | 256 | 5 540 | 5 910 | 0.850 | 0.787 | 0.795 | 0.850 |
| | | 30 | 256 | 8 376 | 8 451 | 0.850 | 0.787 | 0.795 | 0.850 |
| | | 20 | 512 | 7 915 | 12 424 | 0.950 | 0.831 | 0.856 | 0.950 |
| | | 30 | 512 | 10 867 | 18 896 | 0.950 | 0.822 | 0.849 | 0.950 |
| mmarco-mMiniLMv2-L12-H384-v1 (1427fd6) | 118M | 20 | 256 | 456 | 493 | 0.900 | 0.707 | 0.751 | 0.900 |
| | | 30 | 256 | 713 | 736 | 0.900 | 0.707 | 0.751 | 0.900 |
| | | 20 | 512 | 653 | 1 212 | 0.900 | 0.771 | 0.804 | 0.900 |
| | | 30 | 512 | 1 039 | 2 046 | 0.900 | 0.771 | 0.804 | 0.900 |
| gte-multilingual-reranker-base (9ba3cad) | 306M | 20 | 256 | 2 430 | 2 544 | 0.950 | 0.799 | 0.829 | 0.950 |
| | | 30 | 256 | 3 487 | 3 884 | 0.950 | 0.798 | 0.829 | 0.950 |
| | | 20 | 512 | **3 174** | **5 151** | **1.000** | **0.879** | **0.893** | **0.975** |
| | | 30 | 512 | 4 875 | 7 438 | 1.000 | 0.875 | 0.890 | 0.975 |

Findings:

- **The candidate budget N barely changes quality.** Candidate recall of the fused list is
  already 1.0 at N=20. The extra 10 candidates only add latency (about +40%).
- **`max_length` 256 truncates the evidence.** Chunks are about 450 tokens (ADR-0003) plus
  the section header, so at 256 the cross-encoder never sees the second half of a chunk.
  Every model loses quality at 256.
- **gte loaded in float16 on CPU is about 5× slower.** The checkpoint declares
  `dtype: float16`, and sentence-transformers honours that on CPU, where float16 kernels are
  slow (first run: 16.6 s p50 at 20/512). The metrics are identical in float32. The adapter
  now always loads float32 on CPU (`model_kwargs`, unit-tested).
- **gte loads natively.** At the pinned revision, gte uses the `gte` architecture built into
  transformers 5.x (`GteConfig`), and it loads with `trust_remote_code=False`. The earlier
  remote code (`Alibaba-NLP/new-impl@40ced75`) was reviewed anyway. It imports only torch,
  transformers and optional xformers. It makes no network, file, subprocess, `eval` or `exec`
  calls.
- **Score scales differ.** These are top-1 sigmoid scores, the input to the evidence gate:

  | reranker (N=20, 512) | answerable min / median | unanswerable (no topic) max | unanswerable (topic exists) | cross-lingual answerable q14 / q15 |
  |---|---|---|---|---|
  | bge-reranker-v2-m3 | 0.017 / 0.970 | 0.006 | 0.561, 0.979 | 0.017 / 0.020 |
  | mmarco-mMiniLMv2 | 0.456 / 0.991 | 0.037 | 0.968, 0.999 | — / 0.728 |
  | gte-multilingual | 0.507 / 0.738 | 0.393 | 0.596, 0.719 | 0.546 / 0.507 |

  - With any single threshold, the best in-sample accuracy is 23/25 for every model. In each
    case the two misses are the "topic exists, information absent" questions (q22, q23). A
    relevance score cannot detect those by construction, so they belong to the `answerable`
    flag and citation verification (ADR-0005).
  - bge-reranker-v2-m3 gives Turkish questions over English passages near-zero scores. A gate
    on it would abstain on cross-lingual questions that can be answered. gte does not do this,
    but its range is compressed: the margin between the lowest answerable score and the
    highest no-topic unanswerable score is only 0.11.

## Decision

- **Reranker:** `Alibaba-NLP/gte-multilingual-reranker-base` at revision
  `9ba3cad4568fc0c9299265c963d1eb11df23840d`, with `trust_remote_code=False`.
- **Candidates (`FUSION_TOP_K`):** 20, down from 30.
- **`RERANKER_MAX_LENGTH`:** 512.
- **CPU weights are always float32.** This is already implemented and applies to any model.
- `bge-reranker-v2-m3` remains a supported configuration, e.g. on a GPU, where its latency
  is not a concern. The 568M → 306M parameter drop also lowers the api container's memory.

Compared with the current default (bge-v2-m3, 30/512) on this dataset:

- p50 latency drops by 3.4× (10.9 s → 3.2 s) and p95 by 3.7× (18.9 s → 5.2 s).
- hit@5 rises from 0.95 to 1.00 and MRR@10 from 0.822 to 0.879.

Measured with the new defaults (the nightly baseline, report `20261219T231235Z`):
hybrid_rerank p50 2.8 s / p95 4.7 s, Hit@5 1.000, MRR@10 0.879, coverage nDCG@5 0.893,
Recall@5 0.975 (`evals/baselines/retrieval_baseline.json`).

**Evidence-gate thresholds are model-specific.** They are calibrated in Phase 4 against the
chosen model and stored with its revision. The numbers above are one input, not the threshold
itself.

### Caveats recorded at acceptance

- **Selection bias.** The model, N and `max_length` were chosen on the same 20 answerable
  questions they are scored on, and the margin over bge-reranker-v2-m3 is one or two
  questions. The reported quality of the chosen configuration is therefore optimistic. It is
  re-validated in Phase 6 with bootstrap confidence intervals and with new questions that
  played no part in this choice. If the interval overlaps bge-reranker-v2-m3, the decision
  rests on latency alone.
- **p50 ≈ 3 s is a CPU demo latency, not a production target.** Production needs a GPU
  (`RERANKER_DEVICE`) or a smaller or quantised model. The port and the configuration
  already allow either without code changes. The stage timings in `query_logs` (ADR-0008)
  show the rerank share.

## Holdout re-validation (Phase 6)

Measured on 2026-12-20 on `qa_holdout_v1` (12 answerable questions, committed before it was
measured; ADR-0013), CUDA float16, report `docs/results/phase6/holdout-retrieval`. Intervals
are paired bootstrap, 1000 resamples, 95%.

| reranker | candidates / max_length | Hit@5 | MRR@10 | rerank p95 (GPU) |
|---|---|---|---|---|
| gte-multilingual-reranker-base (production) | 20 / 512 | 0.750 | 0.656 | 118 ms |
| bge-reranker-v2-m3 | 20 / 512 | 0.917 | 0.806 | 284 ms |
| bge-reranker-v2-m3 | 30 / 512 | 1.000 | 0.889 | 382 ms |
| mmarco-mMiniLMv2-L12 | 20 / 512 | 0.750 | 0.572 | 41 ms |

- **The re-validation did not confirm the choice.** At the same budget (20 / 512),
  bge − gte is Hit@5 +0.167 [0.00, +0.42] and MRR +0.149 [−0.01, +0.34]. The whole difference
  is two questions, h06 and h14, which gte pushes out of the top 5. On the holdout, config C
  is also not better than plain vector search: C − A is Hit@5 −0.167 [−0.50, +0.17].
- **Decision: gte stays** (decided 2026-12-20). The interval touches zero at the production
  budget, so by the rule recorded at acceptance the decision rests on latency. gte is 2.4×
  faster and half the size. Choosing a reranker *by looking at the holdout* would also spend
  the holdout: its numbers would carry the same selection bias that qa_v1's do.
- **What this means:** the qa_v1 margin of gte was selection bias, as the caveat above
  warned. bge-reranker-v2-m3 is the stronger candidate. Switching requires a new ADR and a
  fresh held-out set (`qa_holdout_v2`) that neither model was chosen on. That is future work.

## GPU measurement (Phase 5)

Measured on 2026-12-20 on the development machine (RTX 5060 Laptop, 8 GB; full commands and tables
in [docs/gpu-measurement.md](../gpu-measurement.md)).

- **float16 on CUDA, float32 on CPU.** `CUDA_FP16=true` (default) loads bge-m3 and gte in float16
  when the device is CUDA; the CPU float32 rule above stays CPU-only (`model_kwargs` in
  `providers/reranker/cross_encoder.py`, `cuda_fp16` in the embedding adapter).
- **Latency:** rerank 20×512 p50 4 313 → **109 ms** (p95 4 774 → 116), query embedding
  58 → 11 ms. With the GPU the reranker stops being the dominant stage; the LLM is (~90% of a
  miss, ADR-0006 bench).
- **Quality unchanged:** the retrieval eval A/B/C on CUDA float16 equals the CPU float32 baseline
  on every metric (gate PASS, all deltas 0.000); the per-question top rerank score moves by at
  most 0.00057, no question crosses the 0.40 evidence threshold. The gate calibration therefore
  holds for both devices; `EVIDENCE_THRESHOLD_CALIBRATED_FOR` names the model and revision, not
  the device, and that remains correct.
- **VRAM:** bge-m3 + gte float16 2.3 GB; with qwen3.5:4b resident 6.1 of 8.2 GB. In the
  checkpoint dtype (bge-m3 float32) it would be ~7.1 GB.
- The caveat "p50 ≈ 3 s is a CPU demo latency" is answered on hardware with a GPU; the deployment
  target without a GPU is unchanged. The "GPU" row of the alternatives below now reads as
  "measured, available where the hardware has one".

## Loading straight onto the GPU (2026-12-21)

On CUDA with float16 the weights now load with `device_map=<device>` (needs `accelerate`, in
the `ml` extra) instead of being built in host RAM and then copied to the GPU
(`providers/model_loading.py`). Measured on the host API with bge-m3 + gte, three start-ups
each:

| | lowest free RAM drop during start-up | resident host RAM after start-up | ready |
|---|---|---|---|
| copy to the GPU (before) | 3.88 / 3.14 / 3.13 GB | 2.38 / 2.55 / 2.53 GB | 15–17 s |
| `device_map` | 1.41 / 2.83 / 1.43 GB | 1.03 / 1.52 / 1.44 GB | 12–15 s |

Embeddings and rerank scores are bit-identical (max abs difference 0.0 on a fixed TR/EN set),
device and dtype unchanged. `low_cpu_mem_usage` was tried first: transformers 5 drops it
silently (meta-device init is already the default), so it is not passed.
`use_kernels=False` is passed with `device_map`: otherwise transformers fetches unpinned
kernels from the Hub (`kernels-community/activation`, `rotary`) on every load, 288 Hub
requests and a 59 s start-up measured; on Windows no build matched and the original forward
ran, on Linux different, unpinned code would. CPU and non-float16 CUDA keep the old path.

## Model source pinning (2026-12-21)

**Finding.** The pinned bge-m3 revision `5617a9f` (main) contains only `pytorch_model.bin`.
transformers 5 does not load it directly: it looks up the safetensors conversion PR and loads
`model.safetensors` from `refs/pr/130`, commit `9a0624b` (SFconvertbot, 2025-08-13). So the
weights actually used came from a commit the pin did not name. **Every eval result in this
repository was produced with that safetensors file**, the Phase 3 baselines and the Phase 6
reports included.

**Decision.** Pin the commit whose files are loaded, by full SHA, not by a ref name:

| model | revision | what was checked |
|---|---|---|
| `BAAI/bge-m3` | `9a0624b896d81da7492a910ffa53731274b6cf3d` | Same file list and blob hashes as `5617a9f` plus `model.safetensors` (sha256 `993b2248…`). That sha256 equals the `model.safetensors` the authors published on main and deleted on 2024-04-02 (`7b44cab` → `c400e3d`). Tensor-by-tensor against `5617a9f`'s `pytorch_model.bin`: 391 tensors, 567 754 752 float32 values, 0 mismatches. |
| `Alibaba-NLP/gte-multilingual-reranker-base` | `9ba3cad4568fc0c9299265c963d1eb11df23840d` (unchanged) | `model_type: gte`, native transformers code; `RERANKER_TRUST_REMOTE_CODE=false`. Load logs show requests only to this revision and none to `Alibaba-NLP/new-impl`, the repo that holds the remote code. Remote code is not pinned by the model revision, so enabling it needs its own ADR and a pinned code revision. |
| `protectai/deberta-v3-base-prompt-injection-v2` (optional classifier, off by default) | `90c9989b1a342275dd0d1a95aad283c04e075671` | The model's main commit of 2026-07-09, ships safetensors. Pinned so an upgrade is a deliberate change. Measured at this revision on injection_v1 + qa_v1 ([ADR-0005](0005-hallucination-defense-and-guardrails.md), "Classifier measurement"): +1 direct injection, 3/25 legitimate Turkish questions blocked, so it stays off. |

The eval specs in `evals/runner.py` (bge-m3, MiniLM, the three rerankers) were already full
SHAs; bge-m3 there now uses `9a0624b`, the same as `EMBEDDING_REVISION`'s new default.

**Fallback.** `9a0624b` is a pull-request commit (the Hub's safetensors conversion bot), not a
commit on main. If it becomes unreachable (the PR is closed and the ref removed, or the repo is
rewritten), set `EMBEDDING_REVISION=5617a9f61b028005a4858fdac845db406aefb181`, whose only
weights file is `pytorch_model.bin`. Its tensors are verified identical to the pinned
safetensors (391 tensors, 567 754 752 float32 values, 0 mismatches), so retrieval results do
not change. Not yet exercised: with `5617a9f` transformers first looks for the conversion PR
again and loads the `.bin` only when that lookup finds nothing; run the nightly eval once on
the fallback before relying on it. Two costs: the eval baseline fingerprint names the
revision, so the nightly baseline has to be rewritten (deliberately, with `evals.gate write`, after a run that shows equal metrics), and
`.bin` is a pickle, so it must be loaded with `weights_only=True` (torch's default since 2.6).
Keeping a copy of the safetensors file in an artifact store is the stronger fix; future work.

**Re-validation.** The nightly tier (A/B/C, CUDA float16) with `9a0624b`: all 21 metrics equal
the previous baseline exactly; only the fingerprint's `embedding.revision` changed, so the
baseline was rewritten with `evals.gate write` (report `evals/reports/nightly-pin-9a0624b`).
Cache keys include the embedding revision (ADR-0006), so existing L1/L2 entries become a new
generation and expire; nothing is deleted.

**Test.** `tests/unit/test_model_pinning.py`: every Hugging Face model setting has a
`*_revision` that is a 40-character SHA, every eval spec too, the eval and provider bge-m3
commits agree, and reranker remote code is off by default. A new `*_model` setting fails the
test until it is classified as Hugging Face (needs a revision) or not.

## Alternatives considered

| Alternative | Why not |
|---|---|
| Keep bge-reranker-v2-m3 at 30/512 | 11 s p50 on CPU, no better quality on this set, and it suppresses scores for cross-lingual questions. |
| bge-reranker-v2-m3 at 20/256 | Still 5.5 s, and it is the worst on quality (hit@5 0.85). |
| mmarco-mMiniLMv2-L12 | 5× faster than gte, but MRR@10 is 0.771 vs 0.879. It also gives 0.97–1.0 to two unanswerable questions, which is a poor signal for the gate. A good **PR-gate** model because it is fast (ADR-0008 two-tier CI). |
| No reranker (vector or hybrid only) | Vector alone: hit@5 0.90, MRR 0.815. Unreranked RRF hybrid is worse (MRR 0.672, see ADR-0004). Without rerank scores the evidence gate has no calibrated signal. |
| ONNX / int8 quantisation of the reranker | Probably 2–3× faster again, but it adds a second inference stack and needs its own quality check. Deferred: revisit if 3 s is still too slow. |
| GPU | Not available on the target deployment. The configuration keeps `RERANKER_DEVICE` open for it. Measured in Phase 5 (section above): ~40× faster rerank, identical metrics in float16. |

## Consequences

- Interactive queries take about 3 s on CPU instead of about 11 s. Rerank is still the
  dominant stage, and the stage timings in `query_logs` (ADR-0008) make that visible.
- **n is small:** 20 answerable questions, so one question is worth 0.05 on hit@5. The
  quality gap between gte and bge is one or two questions. The decision rests mainly on
  latency and score behaviour, with quality "at least equal". It must be rechecked when the
  dataset grows.
- The evidence-gate calibration (Phase 4) is tied to this model and revision. Changing the
  reranker means recalibrating the gate.
- ADR-0004's "30 candidates" becomes 20, and its top-30 item is marked superseded by this ADR.
- Defaults changed in `core/config.py` (`RERANKER_MODEL`, `RERANKER_REVISION` pinned,
  `FUSION_TOP_K=20`), `.env.example`, `evals/runner.py` and the contributor guide.

## Verification

- `evals/runner.py --rerank-matrix` reproduces the table. Revisions are pinned in
  `evals/runner.py` (`RERANKERS`).
- `tests/unit/test_cross_encoder_adapter.py` checks that float32 is forced on CPU.
- The nightly real-model eval (ADR-0008) runs with the chosen reranker, so a regression after
  a model or revision change shows up there.
