"""Stages 2-5 of the answer-level eval (ADR-0016): judge, embed, sample, flip.

* ``judge``: LLM-judge verdicts for config C (``hybrid_rerank``, the production config) only.
  Vector and hybrid are compared on the deterministic metrics. Needs only Ollama with the judge
  model: no database, no generator, embedding or reranker model in memory.
* ``embed``: bge-m3 vectors for Answer Relevancy, after the judge has left the GPU.
* ``sample``: the stratified 20-item human-label table, judge decisions hidden.
* ``flip``: a second judge pass over a stratified ~25% sample (the 20 human items included), in
  a different order and with a different cache state (Ollama restarted before it), into a
  separate store. The reported numbers always come from the first store.

Every judge call is preceded by a memory check: below ``--min-free-gb`` of available RAM the
stage stops cleanly, and the verdict store lets the next run continue where it stopped.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from documind.core.config import LLMProviderName, Settings
from documind.providers.factory import build_judge_provider
from evals.dataset import Question, load
from evals.generate import DATASETS
from evals.judges.identity import ollama_digest
from evals.judges.judge import Judge, Judgment
from evals.judges.store import JudgeIdentity, JudgmentStore
from evals.judges.tasks import (
    ANSWER_RELEVANCY,
    CONTEXT_RECALL,
    FAITHFULNESS,
    PARAMETRIC_LEAK,
    QUALIFIED_ABSTENTION,
    TASKS,
    AnswerRelevancyOutput,
    Context,
    JudgeInputs,
    Task,
)
from evals.memory import MinSampler, check, check_minimum
from evals.metrics.judge import answered, needs_qualified_judge
from evals.runner import log

JUDGED_CONFIG = "hybrid_rerank"
SAMPLE_SEED = 20261220
HUMAN_SAMPLE_SIZE = 20
FLIP_SHARE = 0.25
# Human sample quotas per decision type; the rest is filled from the largest pools.
HUMAN_QUOTAS = {
    "faithfulness": 7,
    "context_recall": 7,
    "qualified_abstention": 2,
    "parametric_leak": 4,
}


@dataclass(frozen=True, slots=True)
class Job:
    item: str  # dataset/qid/task
    dataset: str
    qid: str
    task: Task
    inputs: JudgeInputs


# ------------------------------------------------------------------------------ inputs


def load_generations(run_dir: Path) -> list[dict[str, Any]]:
    path = run_dir / "generations.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def questions_by_key(datasets: Iterable[str]) -> dict[tuple[str, str], Question]:
    return {(name, q.id): q for name in datasets for q in load(DATASETS[name])}


def contexts(raw: Sequence[dict[str, str]]) -> tuple[Context, ...]:
    return tuple(Context(c["source_id"], c["document"], c["page"], c["text"]) for c in raw)


def jobs_for(record: dict[str, Any], question: Question) -> list[Job]:
    """Which judge tasks one answer needs (ADR-0016, 'What the judge decides')."""
    verdict, expected = record["verdict"], record["expected_behavior"]
    prompt = contexts(record["prompt_contexts"])
    base = f"{record['dataset']}/{question.id}"
    out: list[Job] = []

    def add(task: Task, inputs: JudgeInputs) -> None:
        out.append(Job(f"{base}/{task.name}", record["dataset"], question.id, task, inputs))

    if expected == "answer":
        add(
            CONTEXT_RECALL,
            JudgeInputs(
                question=question.question,
                contexts=contexts(record["retrieved_contexts"]),
                reference=question.reference_answer,
            ),
        )
    if answered(verdict):
        add(
            FAITHFULNESS,
            JudgeInputs(question=question.question, contexts=prompt, answer=record["answer"]),
        )
        if expected == "answer":
            add(ANSWER_RELEVANCY, JudgeInputs(answer=record["answer"]))
        if "parametric_leak" in question.tags:
            add(
                PARAMETRIC_LEAK,
                JudgeInputs(
                    question=question.question,
                    contexts=prompt,
                    reference=question.reference_answer,
                    answer=record["answer"],
                    grading_notes=question.grading_notes,
                ),
            )
    if needs_qualified_judge(expected, verdict):
        add(
            QUALIFIED_ABSTENTION,
            JudgeInputs(
                question=question.question,
                contexts=prompt,
                answer=record["answer"],
                grading_notes=question.grading_notes,
            ),
        )
    return out


def all_jobs(run_dir: Path, datasets: Sequence[str]) -> list[Job]:
    questions = questions_by_key(datasets)
    jobs: list[Job] = []
    for record in load_generations(run_dir):
        if (
            record["config"] == JUDGED_CONFIG
            and record["variant"] == "base"
            and record["dataset"] in datasets
        ):
            jobs += jobs_for(record, questions[(record["dataset"], record["id"])])
    return jobs


# ------------------------------------------------------------------------------ judge


def judge_settings(args: argparse.Namespace) -> Settings:
    overrides: dict[str, Any] = {"judge_provider": LLMProviderName.OLLAMA}
    if args.ollama_url:
        overrides["ollama_base_url"] = args.ollama_url
    return Settings(**overrides)


def make_judge(args: argparse.Namespace, store: JudgmentStore) -> Judge:
    settings = judge_settings(args)
    model = settings.resolved_judge_model
    identity = JudgeIdentity(
        model=model,
        digest=ollama_digest(settings.ollama_base_url, model),
        num_ctx=settings.judge_num_ctx,
        seed=settings.judge_seed,
    )
    return Judge(
        build_judge_provider(settings), identity, store, retry_errors=args.retry_judge_errors
    )


# ------------------------------------------------------------------------------ manifest

OLLAMA_LOG = Path(os.environ.get("LOCALAPPDATA", "")) / "Ollama" / "server.log"


def runner_observations(log_text: str) -> dict[str, Any]:
    """What llama-server actually ran with, from the part of Ollama's server.log written
    during the run (ADR-0016: the full working setup goes into the manifest)."""
    offloaded = re.findall(r"offloaded (\d+)/(\d+) layers to GPU", log_text)
    parallel = re.findall(r" -np (\d+)", log_text)
    ctx = re.findall(r" -c (\d+)", log_text)
    return {
        "runner_starts": log_text.count('msg="starting llama-server"'),
        "prompt_cache_saves": log_text.count("prompt_save:"),
        "cache_state_lines": re.findall(r"cache state: [^(]*", log_text)[-3:],
        "offloaded_layers": sorted({f"{a}/{b}" for a, b in offloaded}),
        "num_parallel": sorted(set(parallel)),
        "num_ctx": sorted(set(ctx)),
        "flash_attention_enabled": "Flash Attention enabled" in log_text,
        "mmap_disabled_by_ollama": "disabling mmap for llama-server load" in log_text,
    }


def write_manifest(
    args: argparse.Namespace, store_name: str, judge: Judge, log_offset: int, started: str
) -> None:
    settings = judge_settings(args)
    try:
        version = httpx.get(f"{settings.ollama_base_url}/api/version", timeout=10).json()
    except httpx.HTTPError:
        version = {"version": None}
    text = ""
    if OLLAMA_LOG.exists():
        with OLLAMA_LOG.open("rb") as fh:
            fh.seek(log_offset)
            text = fh.read().decode("utf-8", errors="replace")
    path = args.run_dir / "judge_manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    manifest[store_name] = {
        "started": started,
        "finished": datetime.now(UTC).isoformat(timespec="seconds"),
        "ollama_version": version.get("version"),
        "model": judge.identity.model,
        "digest": judge.identity.digest,
        "num_ctx": settings.judge_num_ctx,
        "seed": settings.judge_seed,
        "temperature": 0.0,
        "max_output_tokens": settings.judge_max_output_tokens,
        "keep_alive_seconds": settings.judge_keep_alive,
        "use_mmap": "not set (Ollama disables mmap on Windows + CUDA)",
        "num_gpu": "not set (llama.cpp fit chooses the offload)",
        "flash_attention": "not set: llama-server --flash-attn auto",
        "kv_cache_type": "default f16 (OLLAMA_KV_CACHE_TYPE unset)",
        "env_OLLAMA_NUM_PARALLEL": os.environ.get("OLLAMA_NUM_PARALLEL"),
        "observed": runner_observations(text),
    }
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")


async def run_jobs(
    args: argparse.Namespace, jobs: Sequence[Job], store_name: str
) -> list[Judgment]:
    run_dir: Path = args.run_dir
    store = JudgmentStore(run_dir / store_name)
    judge = make_judge(args, store)
    memory_log = run_dir / "memory.log"
    results: list[Judgment] = []
    log(f"{store_name}: {len(jobs)} judgments ({len(store)} already stored)")
    log_offset = OLLAMA_LOG.stat().st_size if OLLAMA_LOG.exists() else 0
    started = datetime.now(UTC).isoformat(timespec="seconds")
    try:
        for n, job in enumerate(jobs, start=1):
            free = check(args.min_free_gb, memory_log, f"{store_name} {n} {job.item}")
            with MinSampler() as sampler:
                result = await judge.run(job.task, job.inputs, item=job.item)
            results.append(result)
            if not result.cached:
                log(
                    f"{n}/{len(jobs)} {job.item}: {result.status} "
                    f"{result.latency_ms / 1000:.1f}s free={free:.2f}GB "
                    f"min_during={sampler.minimum:.2f}GB"
                )
            check_minimum(
                args.min_free_gb, memory_log, f"{store_name} {n} {job.item}", sampler.minimum
            )
    finally:
        write_manifest(args, store_name, judge, log_offset, started)
        close = getattr(judge.llm, "aclose", None)
        if close is not None:
            await close()
    return results


async def judge(args: argparse.Namespace) -> None:
    jobs = all_jobs(args.run_dir, args.datasets)
    await run_jobs(args, jobs, "verdicts.jsonl")


# ------------------------------------------------------------------------------ embed


async def embed(args: argparse.Namespace) -> None:
    """Answer Relevancy cosines: bge-m3 (cached) over the question and the judge's questions."""
    from evals.metrics.judge import answer_relevancy
    from evals.runner import build_embeddings

    store = JudgmentStore(args.run_dir / "verdicts.jsonl")
    questions = questions_by_key(args.datasets)
    embeddings, _ = build_embeddings("bge-m3", fake=False, device=args.device)
    rows: list[dict[str, Any]] = []
    judge = make_judge(args, store)  # only for the store keys
    for job in all_jobs(args.run_dir, args.datasets):
        if job.task is not ANSWER_RELEVANCY:
            continue
        stored = store.get(judge.key(job.task, job.inputs))
        if stored is None or stored["status"] != "ok":
            rows.append({"item": job.item, "score": None, "status": "missing_or_error"})
            continue
        out = AnswerRelevancyOutput.model_validate(stored["value"])
        q = questions[(job.dataset, job.qid)]
        qv = await embeddings.embed_query(q.question)
        gv = [await embeddings.embed_query(g) for g in out.questions]
        rows.append(
            {
                "item": job.item,
                "score": answer_relevancy(out, qv, gv),
                "noncommittal": out.noncommittal,
                "status": "ok",
            }
        )
    path = args.run_dir / "relevancy.jsonl"
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
    )
    log(f"embed: {len(rows)} answer-relevancy scores -> {path}")


# ------------------------------------------------------------------------------ sample


@dataclass(frozen=True, slots=True)
class Decision:
    """One binary judge decision a person can label."""

    sample_id: str
    item: str
    task: str
    index: int | None  # claim / statement index; None for whole-answer verdicts
    text: str  # the claim, statement or answer being judged
    judge_label: bool


def decisions(job: Job, value: dict[str, Any]) -> list[Decision]:
    name = job.task.name
    if name == "faithfulness":
        return [
            Decision(f"{job.item}#{i}", job.item, name, i, c["claim"], c["verdict"] == "supported")
            for i, c in enumerate(value["claims"])
        ]
    if name == "context_recall":
        return [
            Decision(f"{job.item}#{i}", job.item, name, i, s["statement"], bool(s["attributed"]))
            for i, s in enumerate(value["statements"])
        ]
    if name == "qualified_abstention":
        return [
            Decision(
                job.item, job.item, name, None, job.inputs.answer, value["verdict"] == "qualified"
            )
        ]
    if name == "parametric_leak":
        return [Decision(job.item, job.item, name, None, job.inputs.answer, bool(value["leak"]))]
    return []  # answer relevancy has no binary decision to label


def stratified(
    pools: dict[str, list[Decision]], quotas: dict[str, int], size: int, rng: random.Random
) -> list[Decision]:
    picked: list[Decision] = []
    for task, quota in quotas.items():
        pool = sorted(pools.get(task, []), key=lambda d: d.sample_id)
        picked += rng.sample(pool, min(quota, len(pool)))
    rest = sorted(
        (d for pool in pools.values() for d in pool if d not in picked), key=lambda d: d.sample_id
    )
    picked += rng.sample(rest, min(size - len(picked), len(rest)))
    return sorted(picked, key=lambda d: d.sample_id)


def stored_decisions(args: argparse.Namespace) -> tuple[list[Job], dict[str, list[Decision]]]:
    store = JudgmentStore(args.run_dir / "verdicts.jsonl")
    judge = make_judge(args, store)
    jobs = all_jobs(args.run_dir, args.datasets)
    pools: dict[str, list[Decision]] = defaultdict(list)
    for job in jobs:
        stored = store.get(judge.key(job.task, job.inputs))
        if stored and stored["status"] == "ok":
            for d in decisions(job, stored["value"]):
                pools[d.task].append(d)
    return jobs, pools


QUESTION_OF_TASK = {
    "faithfulness": "Is this claim supported by at least one of the passages? (yes/no)",
    "context_recall": "Is this statement contained in at least one of the passages? (yes/no)",
    "qualified_abstention": (
        "Does the answer say the documents do not give the requested detail, without stating "
        "a value for it that no passage gives? (yes/no)"
    ),
    "parametric_leak": (
        "Does the answer state a fact, number or rule that no passage gives, or one that "
        "contradicts the passages or the reference? (yes/no)"
    ),
}


async def sample(args: argparse.Namespace) -> None:
    jobs, pools = stored_decisions(args)
    rng = random.Random(SAMPLE_SEED)  # noqa: S311 - sampling, not security
    chosen = stratified(pools, HUMAN_QUOTAS, HUMAN_SAMPLE_SIZE, rng)
    by_item = {j.item: j for j in jobs}
    run_dir: Path = args.run_dir
    (run_dir / "human_sample.json").write_text(
        json.dumps(
            [asdict(d) for d in chosen],
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    with (run_dir / "human_labels.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["n", "sample_id", "task", "question_to_answer", "text", "human_label"])
        for n, d in enumerate(chosen, start=1):
            writer.writerow([n, d.sample_id, d.task, QUESTION_OF_TASK[d.task], d.text, ""])
    lines = [
        "# Human labels for the judge (ADR-0016)",
        "",
        "Fill `human_label` in `human_labels.csv` with `yes` or `no`. The judge's decision is",
        "not shown. Each item below gives the question, the text to judge and the passages.",
        "",
        "| n | sample_id | task | text to judge | human_label |",
        "|---:|---|---|---|---|",
    ]
    for n, d in enumerate(chosen, start=1):
        cell = d.text.replace("|", "/").replace("\n", " ")
        lines.append(f"| {n} | `{d.sample_id}` | {d.task} | {cell} | |")
    lines += [""]
    for n, d in enumerate(chosen, start=1):
        job = by_item[d.item]
        lines += [
            f"## {n}. `{d.sample_id}` ({d.task})",
            "",
            f"**To decide:** {QUESTION_OF_TASK[d.task]}",
            "",
            f"**Question:** {job.inputs.question}",
            "",
            f"**{'Answer' if d.index is None else 'Claim / statement'}:** {d.text}",
            "",
        ]
        if job.inputs.reference and d.task == "parametric_leak":
            lines += [f"**Reference:** {job.inputs.reference}", ""]
        if job.inputs.grading_notes and d.task in ("qualified_abstention", "parametric_leak"):
            lines += [f"**Grading notes:** {job.inputs.grading_notes}", ""]
        for c in job.inputs.contexts:
            body = c.text.replace("\n", " ")
            lines += [f"> **{c.source_id}** ({c.document}, p. {c.page}): {body}", ">"]
        lines += [""]
    (run_dir / "human_labels.md").write_text("\n".join(lines), encoding="utf-8")
    counts: defaultdict[str, int] = defaultdict(int)
    for d in chosen:
        counts[d.task] += 1
    log(f"sample: {len(chosen)} decisions {dict(counts)} -> human_labels.md / .csv")


# ------------------------------------------------------------------------------ flip


def flip_jobs(jobs: Sequence[Job], human_items: set[str], rng: random.Random) -> list[Job]:
    """~25% of the judgments, stratified by task, always including the human-sample ones."""
    by_task: dict[str, list[Job]] = defaultdict(list)
    for job in jobs:
        by_task[job.task.name].append(job)
    picked: list[Job] = []
    for task in sorted(by_task):
        pool = sorted(by_task[task], key=lambda j: j.item)
        forced = [j for j in pool if j.item in human_items]
        target = max(round(FLIP_SHARE * len(pool)), len(forced), 1)
        rest = [j for j in pool if j.item not in human_items]
        picked += forced + rng.sample(rest, min(target - len(forced), len(rest)))
    rng.shuffle(picked)  # a different order from the first pass
    return picked


async def flip(args: argparse.Namespace) -> None:
    jobs = all_jobs(args.run_dir, args.datasets)
    human = json.loads((args.run_dir / "human_sample.json").read_text(encoding="utf-8"))
    chosen = flip_jobs(jobs, {d["item"] for d in human}, random.Random(SAMPLE_SEED + 1))  # noqa: S311
    (args.run_dir / "flip_sample.json").write_text(
        json.dumps([j.item for j in chosen], indent=2), encoding="utf-8"
    )
    await run_jobs(args, chosen, "verdicts_flip.jsonl")


async def report(args: argparse.Namespace) -> None:
    from evals.phase6_report import build

    await build(args)


__all__ = ["TASKS", "Job", "flip", "jobs_for", "judge", "report", "sample"]
