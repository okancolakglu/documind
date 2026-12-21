# Retrieval evaluation

- started: 2026-12-20T17:22:52+00:00, git 727d944 (dirty), database `documind_eval_20261220_172252_07539e` (dropped)
- dataset: `evals/datasets/qa_holdout_v1.jsonl` sha256 943cf903e34c…, 15 questions (12 answerable)
- embedding: {'model': 'BAAI/bge-m3', 'revision': '5617a9f61b028005a4858fdac845db406aefb181', 'dim': 1024, 'max_seq_length': 1024, 'batch_size': 16}; reranker: {'model': 'Alibaba-NLP/gte-multilingual-reranker-base', 'revision': '9ba3cad4568fc0c9299265c963d1eb11df23840d', 'trust_remote_code': False} max_length 512
- retrieval: {'vector_top_k': 50, 'lexical_top_k': 50, 'rrf_k': 60, 'fusion_top_k': 20, 'top_k': 10, 'lexical_weight': 1.0}, ef_search 100; chunking {'tokenizer': 'cl100k_base', 'target': 450, 'overlap': 0.15}
- ingest: {'is_kanunu_4857.pdf': 232, 'kvkk_6698.pdf': 69, 'nist_ai_rmf_1_0.pdf': 60, 'nist_csf_2_0.pdf': 37} chunks in 1.9s; embedding cache {'hits': 413, 'misses': 0}

## A/B/C (lexical match: any), answerable questions

| config | hit@1 | hit@3 | hit@5 | mrr@10 | ndcg@5 | cov_ndcg@5 | recall@5 |
|---|---|---|---|---|---|---|---|
| vector | 0.667 | 0.750 | 0.917 | 0.746 | 0.767 | 0.767 | 0.875 |
| hybrid | 0.417 | 0.500 | 0.667 | 0.522 | 0.537 | 0.537 | 0.667 |
| hybrid_rerank | 0.583 | 0.667 | 0.750 | 0.656 | 0.619 | 0.619 | 0.667 |

### By category

| group | n | vector hit@5 | vector mrr@10 | vector cov_ndcg@5 | vector recall@5 | hybrid hit@5 | hybrid mrr@10 | hybrid cov_ndcg@5 | hybrid recall@5 | hybrid_rerank hit@5 | hybrid_rerank mrr@10 | hybrid_rerank cov_ndcg@5 | hybrid_rerank recall@5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| exact_term | 5 | 0.800 | 0.800 | 0.800 | 0.800 | 0.600 | 0.483 | 0.486 | 0.600 | 1.000 | 0.850 | 0.886 | 1.000 |
| multi_section | 3 | 1.000 | 0.750 | 0.728 | 0.833 | 0.667 | 0.714 | 0.667 | 0.667 | 1.000 | 0.833 | 0.667 | 0.667 |
| semantic | 4 | 1.000 | 0.675 | 0.754 | 1.000 | 0.750 | 0.425 | 0.504 | 0.750 | 0.250 | 0.281 | 0.250 | 0.250 |

### By tag (a question can carry several tags)

| group | n | vector hit@5 | vector mrr@10 | vector cov_ndcg@5 | vector recall@5 | hybrid hit@5 | hybrid mrr@10 | hybrid cov_ndcg@5 | hybrid recall@5 | hybrid_rerank hit@5 | hybrid_rerank mrr@10 | hybrid_rerank cov_ndcg@5 | hybrid_rerank recall@5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| code_in_query | 1 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 0.250 | 0.431 | 1.000 |
| cross_lingual | 2 | 0.500 | 0.500 | 0.500 | 0.500 | 0.000 | 0.000 | 0.000 | 0.000 | 0.500 | 0.125 | 0.215 | 0.500 |
| parametric_leak | 2 | 1.000 | 1.000 | 1.000 | 1.000 | 0.500 | 0.583 | 0.500 | 0.500 | 1.000 | 1.000 | 1.000 | 1.000 |

## Latency per stage (ms, p50 / p95)

| config | fusion | lexical | rerank | total | vector |
|---|---|---|---|---|---|
| vector | — | — | — | 48.1 / 55.3 | 48.0 / 55.0 |
| hybrid | 0.3 / 151.8 | 6.7 / 22.8 | — | 48.4 / 207.5 | 48.0 / 55.6 |
| hybrid_rerank | 0.3 / 0.3 | 11.6 / 21.5 | 76.0 / 181.8 | 126.8 / 229.3 | 49.5 / 50.9 |

Query embedding (uncached model): p50 12.2 / p95 16.6 ms

## Candidate recall (coverage, gold_match aware): the reranker's ceiling

| group | vector@50 | lexical@50 | pool@100 | fused@20 | fused@30 |
|---|---|---|---|---|---|
| overall | 1.000 | 0.917 | 1.000 | 0.917 | 1.000 |
| exact_term | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| multi_section | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| semantic | 1.000 | 0.750 | 1.000 | 0.750 | 1.000 |

## Reranker matrix (candidates = hybrid fused list)

| reranker | N | max_len | p50 ms | p95 ms | hit@5 | mrr@10 | cov_ndcg@5 | recall@5 | top1 median (answerable) | top1 max (unanswerable) |
|---|---|---|---|---|---|---|---|---|---|---|
| bge-reranker-v2-m3 | 20 | 256 | 119.168 | 123.884 | 0.833 | 0.674 | 0.700 | 0.792 | 0.975 | 0.963 |
| bge-reranker-v2-m3 | 30 | 256 | 173.036 | 175.005 | 0.917 | 0.757 | 0.776 | 0.875 | 0.975 | 0.964 |
| bge-reranker-v2-m3 | 20 | 512 | 157.339 | 280.652 | 0.917 | 0.806 | 0.817 | 0.875 | 0.983 | 0.967 |
| bge-reranker-v2-m3 | 30 | 512 | 231.180 | 383.198 | 1.000 | 0.889 | 0.894 | 0.958 | 0.983 | 0.967 |
| mmarco-mMiniLMv2-L12 | 20 | 256 | 22.820 | 30.741 | 0.750 | 0.634 | 0.609 | 0.667 | 0.971 | 0.953 |
| mmarco-mMiniLMv2-L12 | 30 | 256 | 23.811 | 26.040 | 0.833 | 0.708 | 0.692 | 0.750 | 0.971 | 0.953 |
| mmarco-mMiniLMv2-L12 | 20 | 512 | 28.692 | 40.547 | 0.750 | 0.572 | 0.578 | 0.667 | 0.982 | 0.970 |
| mmarco-mMiniLMv2-L12 | 30 | 512 | 33.515 | 54.216 | 0.833 | 0.653 | 0.661 | 0.750 | 0.988 | 0.970 |
| gte-multilingual-reranker-base | 20 | 256 | 57.854 | 60.012 | 0.667 | 0.598 | 0.554 | 0.583 | 0.715 | 0.677 |
| gte-multilingual-reranker-base | 30 | 256 | 82.920 | 84.940 | 0.750 | 0.675 | 0.638 | 0.667 | 0.715 | 0.677 |
| gte-multilingual-reranker-base | 20 | 512 | 77.203 | 126.916 | 0.750 | 0.656 | 0.619 | 0.667 | 0.736 | 0.706 |
| gte-multilingual-reranker-base | 30 | 512 | 109.627 | 179.601 | 0.833 | 0.696 | 0.684 | 0.750 | 0.736 | 0.706 |

## Top-1 rerank score (sigmoid) — input for the evidence gate (ADR-0005)

| group | min | median | max | n |
|---|---|---|---|---|
| answerable | 0.594 | 0.736 | 0.966 | 12 |
| unanswerable | 0.409 | 0.683 | 0.706 | 3 |

| id | answerable | category | top-1 score | hit@5 |
|---|---|---|---|---|
| h02 | True | exact_term | 0.966 | 1.000 |
| h08 | True | multi_section | 0.965 | 1.000 |
| h01 | True | exact_term | 0.965 | 1.000 |
| h13 | True | exact_term | 0.935 | 1.000 |
| h10 | True | multi_section | 0.932 | 1.000 |
| h03 | True | exact_term | 0.746 | 1.000 |
| h05 | True | semantic | 0.726 | 1.000 |
| h15 | False | unanswerable | 0.706 | — |
| h09 | True | multi_section | 0.698 | 1.000 |
| h11 | False | unanswerable | 0.683 | — |
| h06 | True | semantic | 0.646 | 0.000 |
| h04 | True | exact_term | 0.641 | 1.000 |
| h07 | True | semantic | 0.600 | 0.000 |
| h14 | True | semantic | 0.594 | 0.000 |
| h12 | False | unanswerable | 0.409 | — |

## Worst 5 (hybrid_rerank, by coverage nDCG@5)

| id | cov_ndcg@5 | recall@5 | vector rank | lexical rank | fused rank | final rank | top-1 returned |
|---|---|---|---|---|---|---|---|
| h06 | 0.000 | 0.000 | 2 | 2 | 2 | None | nist_ai_rmf_1_0.pdf p7-8 [Executive Summary] |
| h07 | 0.000 | 0.000 | 1 | None | 24 | None | nist_csf_2_0.pdf p1-2 [None] |
| h14 | 0.000 | 0.000 | 5 | 9 | 5 | 8 | is_kanunu_4857.pdf p32-32 [DÖRDÜNCÜ BÖLÜM > İşin Düzenlenmesi > Telafi çalışması > Madde 64] |
| h10 | 0.387 | 0.500 | 4 | 1 | 1 | 2 | nist_csf_2_0.pdf p1-2 [None] |
| h04 | 0.431 | 1.000 | 20 | 17 | 14 | 4 | nist_csf_2_0.pdf p23-24 [Appendix A. CSF Core] |
