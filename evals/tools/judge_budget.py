"""Size the judge's context window from measured prompts (ADR-0016).

Builds the worst case of every judge task: the five longest production passages of a
collection (the most the generator is ever given), the longest question, answer, reference and
grading notes of the datasets. Each prompt is sent to the judge once with a generous context, so
Ollama's own tokenizer counts it (``prompt_eval_count``) and nothing is truncated. The output
lengths of the same calls give the output budget.

    num_ctx >= (longest prompt + longest output) * 1.2, rounded up to a multiple of 512

Run it with nothing else on the GPU. It calls the local judge only; never in CI.

    uv run python -m evals.tools.judge_budget --measure-ctx 8192
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import time
from pathlib import Path
from typing import Any

from documind.core.config import LLMProviderName, Settings
from documind.domain.entities import ChatMessage
from documind.providers.factory import build_judge_provider
from documind.providers.llm.ollama import OllamaLLMProvider
from evals.corpus import DOCUMENTS, chunk
from evals.dataset import load
from evals.judges.tasks import TASKS, Context, JudgeInputs, Task

DATASETS = (Path("evals/datasets/qa_v1.jsonl"), Path("evals/datasets/qa_holdout_v1.jsonl"))
PREVIEW = Path("evals/reports/preview-numeric-qwen3.5-4b/report.json")
OUT = Path("evals/reports/judge-budget/budget.json")
MARGIN = 1.2


def longest_contexts(collection: str, n: int = 5) -> list[Context]:
    passages: list[tuple[int, Context]] = []
    for document in DOCUMENTS:
        if (document.ts_config == "turkish") != (collection == "tr"):
            continue
        for c in chunk(document):
            text = f"{c.section_path}\n\n{c.content}" if c.section_path else c.content
            page = (
                str(c.page_start) if c.page_start == c.page_end else f"{c.page_start}-{c.page_end}"
            )
            passages.append((c.token_count, Context("", document.filename, page, text)))
    passages.sort(key=lambda p: p[0], reverse=True)
    return [
        Context(f"S{i}", c.document, c.page, c.text)
        for i, (_, c) in enumerate(passages[:n], start=1)
    ]


def worst_inputs(collection: str) -> JudgeInputs:
    questions = [q for path in DATASETS if path.exists() for q in load(path)]
    answers: list[str] = []
    if PREVIEW.exists():
        rows = json.loads(PREVIEW.read_text(encoding="utf-8"))["rows"]
        answers = [r["final_answer"] for r in rows if r.get("final_answer")]
    return JudgeInputs(
        question=max((q.question for q in questions), key=len),
        contexts=longest_contexts(collection),
        answer=max(answers or [q.reference_answer for q in questions], key=len),
        reference=max((q.reference_answer for q in questions), key=len),
        grading_notes=max((q.grading_notes for q in questions), key=len),
    )


async def measure(llm: OllamaLLMProvider, task: Task, inputs: JudgeInputs) -> dict[str, Any]:
    messages = [
        ChatMessage(role="system", content=task.prompt),
        ChatMessage(role="user", content=task.render(inputs)),
    ]
    started = time.perf_counter()
    result = await llm.generate_structured(messages, task.schema)
    return {
        "prompt_tokens": result.usage.prompt_tokens,
        "completion_tokens": result.usage.completion_tokens,
        "latency_s": round(time.perf_counter() - started, 1),
        "tokens_per_second": llm.last_tokens_per_second,
        "prompt_chars": sum(len(m.content) for m in messages),
    }


async def run(args: argparse.Namespace) -> dict[str, Any]:
    settings = Settings(
        judge_provider=LLMProviderName.OLLAMA,
        judge_model=args.model,
        judge_num_ctx=args.measure_ctx,
        judge_max_output_tokens=args.max_output,
    )
    llm = build_judge_provider(settings)
    if not isinstance(llm, OllamaLLMProvider):
        raise SystemExit("the budget is measured with the Ollama judge")
    rows: list[dict[str, Any]] = []
    try:
        for collection in ("tr", "en"):
            inputs = worst_inputs(collection)
            for task in TASKS.values():
                row = {"collection": collection, "task": task.name}
                row |= await measure(llm, task, inputs)
                rows.append(row)
                print(json.dumps(row))
    finally:
        await llm.aclose()
    prompt = max(r["prompt_tokens"] for r in rows)
    output = max(r["completion_tokens"] for r in rows)
    if prompt >= args.measure_ctx - args.max_output:
        msg = f"prompt of {prompt} tokens may have been truncated; rerun with a larger context"
        raise SystemExit(msg)
    needed = math.ceil((prompt + output) * MARGIN / 512) * 512
    return {
        "model": args.model,
        "measure_ctx": args.measure_ctx,
        "rows": rows,
        "max_prompt_tokens": prompt,
        "max_completion_tokens": output,
        "margin": MARGIN,
        "recommended_num_ctx": needed,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="gemma3:12b")
    parser.add_argument("--measure-ctx", type=int, default=8192)
    parser.add_argument("--max-output", type=int, default=1024)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)
    report = asyncio.run(run(args))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"max prompt {report['max_prompt_tokens']} + max output "
        f"{report['max_completion_tokens']} tokens -> num_ctx {report['recommended_num_ctx']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
