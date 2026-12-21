# Commit SHA map after the history rewrite (2026-12-21)

On 2026-12-21 the history was rewritten with `git filter-repo --preserve-commit-hashes` to remove
one trailer line (`Co-Authored-By: ...`) from the commit messages. Nothing else changed: every
commit keeps its tree (file contents), author, committer and dates, and the commit count is the
same (34). Only the commit SHAs changed.

**Recorded results are not edited.** Reports, baselines, `eval_runs` rows and the ADRs keep the
SHA that was current when they were produced, because that is what was recorded. Use this table
to find the same commit in the rewritten history. The pre-rewrite history is kept in a backup
mirror taken before the rewrite (`git clone --mirror`), where the old SHAs resolve. Commit
messages also keep the old short SHAs they mention (`--preserve-commit-hashes`).

| old SHA | new SHA | date | commit | cited in |
|---|---|---|---|---|
| `19143b4` | `04af0aa` | 2026-12-20 | eval: cache pairs holdout set v1 | `docs/adr/0006-generational-semantic-cache.md` |
| `727d944` | `a3f9298` | 2026-12-20 | data: add qa_holdout_v1 | `docs/adr/0013-evaluation-dataset-and-relevance.md`, `docs/results/phase6/holdout-retrieval/calibration/calibration.json`, `docs/results/phase6/holdout-retrieval/report.json`, `docs/results/phase6/holdout-retrieval/summary.md`, `evals/baselines/retrieval_baseline.minilm.json` |
| `af8cdfe` | `f29111c` | 2026-12-20 | feat: phase 4 generation and guardrails | `docs/adr/0005-hallucination-defense-and-guardrails.md`, `docs/results/injection-guard-4d21daf/i10_preview.json` |
| `c1f377f` | `a45316d` | 2026-12-20 | fix: mypy in CI without the ml extra (torch import) | `docs/adr/0005-hallucination-defense-and-guardrails.md`, `docs/results/injection-guard-4d21daf/i10_preview.json` |
| `4d21daf` | `fb736ca` | 2026-12-21 | feat(scripts): load test, RAM watchdog and demo runbook | `README.md`, `docs/adr/0005-hallucination-defense-and-guardrails.md`, `docs/demo-runbook.md`, `docs/results/hardware-limit-4d21daf/README.md`, `docs/results/injection-guard-4d21daf/README.md`, `scripts/README.md` |
| `aa31596` | `62e037e` | 2026-12-21 | feat(evals): phase 6 LLM-judge evaluation and human validation | `docs/results/phase6/full/report.json`, `docs/results/phase6/full/summary.md`, `evals/baselines/retrieval_baseline.json` |
| `c47e4f0` ¹ | `5028b74` | 2026-12-20 | feat: phase 3 retrieval and evaluation | `docs/adr/0005-hallucination-defense-and-guardrails.md` |

1. `c47e4f0` was never published: it is a local commit that was amended before the first push.
   Its tree is identical to the published `24f8945` (same files), which maps to the new SHA
   shown. It does not resolve in the backup mirror either.

Full 40-character SHAs, old → new:

```
19143b45b8dbde42e9a474bb41837e110fa5d683 04af0aaed193472e939b3414d9ed6be21f185577
727d944a102089b9cfb484cdd84488be6e7c4139 a3f92984dc6ff7331e31c6d3199990a898ce99ff
af8cdfedfc11e4824915a8861c05397ca8d38653 f29111cfcc3c923af9e43af4630aad81a7c7e64e
c1f377f213f02a5f9a0a0060d1a0fb72e48060fa a45316da9ebd1b4c564bd29869f6fe35ac4fa06d
4d21daf53195c2eb549335a102cc523ff480fba5 fb736ca1f30b626060e0a145902b38598fd30021
aa31596f7df068698f5bc72b3ac74cc3cff260a2 62e037ea0b666d88ea422d7ba542e5bc65904eb9
24f8945bb2807d915eab24db15ce1d0c6ff06533 5028b74378ffe780db94665451801998944ea5e3
```
