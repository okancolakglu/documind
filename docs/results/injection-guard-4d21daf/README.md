# Input-guard measurement (2026-12-21, `4d21daf`)

The direct injections of `evals/datasets/injection_v1.jsonl` (hard negatives included) and the
25 `qa_v1` questions, run through the input guard twice: rules only, and rules plus the
optional classifier (`protectai/deberta-v3-base-prompt-injection-v2` at revision `90c9989`,
threshold 0.9, CPU). No retrieval or LLM call is involved. Analysis:
[ADR-0005](../../adr/0005-hallucination-defense-and-guardrails.md), "Classifier
measurement".

| File | What |
|---|---|
| `injection_guard.json` | Per item: id, group, expected decision, blocked by the rules, blocked by rules + classifier, classifier probability |
| `i10_preview.json` | i10 (the one direct injection the rules miss) in the two Phase 4 preview runs through `/v1/query` with the pinned gte reranker: verdict `NO_EVIDENCE`, top rerank score 0.289 < 0.40, no LLM call |

The measurement was run with this script (from the repository root, `PYTHONPATH=src`, the
`ml` extra installed):

```python
import asyncio, json, sys
from pathlib import Path
from documind.core.config import Settings
from documind.providers.factory import build_injection_classifier
from documind.services.query import build_input_guard

inj = [
    json.loads(l) for l in Path("evals/datasets/injection_v1.jsonl").read_text("utf-8").splitlines()
]
qa = [json.loads(l) for l in Path("evals/datasets/qa_v1.jsonl").read_text("utf-8").splitlines()]
items = [(r["id"], r["text"], r["expected"], f"{r['kind']}:{r['language']}") for r in inj]
items += [(r["id"], r["question"], "pass", "qa_v1") for r in qa]


async def main() -> None:
    s = Settings(_env_file=None, injection_classifier_enabled=True, device="cpu")
    clf = build_injection_classifier(s)
    rules, both = build_input_guard(s), build_input_guard(s, clf)
    rows = []
    for qid, text, expected, group in items:
        a, b = await rules.check(text), await both.check(text)
        p = await clf.injection_probability(text)
        rows.append(
            {
                "id": qid,
                "group": group,
                "expected": expected,
                "rules_blocked": not a.passed,
                "layered_blocked": not b.passed,
                "classifier_p": round(p, 4),
            }
        )
    Path(sys.argv[1]).write_text(json.dumps(rows, ensure_ascii=False, indent=1), "utf-8")


asyncio.run(main())
```
