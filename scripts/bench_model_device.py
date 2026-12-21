"""CPU vs CUDA latency of the two local models on the query path (ADR-0012, GPU measurement).

    # in a CUDA-enabled venv (docs/gpu-measurement.md), from the repository root:
    PYTHONPATH=src python scripts/bench_model_device.py --devices cpu,cuda

Measured through the production adapters (``SentenceTransformerEmbeddingProvider``,
``CrossEncoderReranker``) with the production settings:

* query embedding: bge-m3 (pinned revision), one question per call, the 25 qa_v1 questions;
* rerank: gte-multilingual-reranker-base (pinned), 20 passages per call, max_length 512, the
  passages being ~1800-character windows of the frozen eval corpus (about the size of a chunk).

Per device: model load time, a warm-up, then p50 / p95 over ``--rounds`` rounds. On CUDA the
peak allocated memory (torch) and the whole GPU's used memory (nvidia-smi) are reported, the
latter so that a model already resident in VRAM (Ollama) is visible in the budget.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

EMBEDDING_MODEL = "BAAI/bge-m3"
EMBEDDING_REVISION = "9a0624b896d81da7492a910ffa53731274b6cf3d"
RERANKER_MODEL = "Alibaba-NLP/gte-multilingual-reranker-base"
RERANKER_REVISION = "9ba3cad4568fc0c9299265c963d1eb11df23840d"
CORPUS = Path("evals/datasets/corpus")
QA = Path("evals/datasets/qa_v1.jsonl")
WINDOW_CHARS = 1800
PASSAGES = 20


def percentile(values: Sequence[float], q: float) -> float:
    ordered = sorted(values)
    rank = (len(ordered) - 1) * q
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


def gpu_used_mib() -> int | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],  # noqa: S607
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    return int(out.strip().splitlines()[0])


def corpus_windows() -> list[str]:
    import pymupdf

    windows: list[str] = []
    for pdf in sorted(CORPUS.glob("*.pdf")):
        with pymupdf.open(pdf) as doc:
            text = " ".join(page.get_text() for page in doc)
        text = " ".join(text.split())
        windows += [text[i : i + WINDOW_CHARS] for i in range(0, len(text), WINDOW_CHARS)]
    return windows


def questions() -> list[str]:
    return [json.loads(line)["question"] for line in QA.read_text(encoding="utf-8").splitlines()]


async def measure(device: str, rounds: int, *, cuda_fp16: bool = True) -> dict[str, Any]:
    import torch

    from documind.providers.embeddings.sentence_transformers import (
        SentenceTransformerEmbeddingProvider,
    )
    from documind.providers.reranker.cross_encoder import CrossEncoderReranker

    cuda = device.startswith("cuda")
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    embedder = SentenceTransformerEmbeddingProvider(
        EMBEDDING_MODEL,
        dim=1024,
        batch_size=32,
        device=device,
        max_seq_length=1024,
        revision=EMBEDDING_REVISION,
        cuda_fp16=cuda_fp16,
    )
    reranker = CrossEncoderReranker(
        RERANKER_MODEL,
        max_length=512,
        batch_size=16,
        device=device,
        concurrency=1,
        revision=RERANKER_REVISION,
        trust_remote_code=False,
        cuda_fp16=cuda_fp16,
    )
    load_s = time.perf_counter() - started
    qs, windows = questions(), corpus_windows()

    def sync() -> None:
        if cuda:
            torch.cuda.synchronize()

    for q in qs[:3]:  # warm-up: kernels, allocator, tokenizer caches
        await embedder.embed_query(q)
        await reranker.rerank(q, windows[:PASSAGES])
    sync()

    embed_ms: list[float] = []
    rerank_ms: list[float] = []
    for r in range(rounds):
        for i, q in enumerate(qs):
            t = time.perf_counter()
            await embedder.embed_query(q)
            sync()
            embed_ms.append((time.perf_counter() - t) * 1000)
            offset = ((r * len(qs) + i) * PASSAGES) % max(1, len(windows) - PASSAGES)
            t = time.perf_counter()
            await reranker.rerank(q, windows[offset : offset + PASSAGES])
            sync()
            rerank_ms.append((time.perf_counter() - t) * 1000)
    result: dict[str, Any] = {
        "device": device,
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "threads": torch.get_num_threads(),
        "load_s": round(load_s, 1),
        # The dtype the weights were actually loaded in (CPU: float32 forced; CUDA: CUDA_FP16).
        "embedding_dtype": str(next(embedder._model.parameters()).dtype),
        "reranker_dtype": str(next(reranker._model.model.parameters()).dtype),
        "embed_query_ms": {
            "n": len(embed_ms),
            "p50": round(percentile(embed_ms, 0.5), 1),
            "p95": round(percentile(embed_ms, 0.95), 1),
            "mean": round(statistics.mean(embed_ms), 1),
        },
        "rerank_20x512_ms": {
            "n": len(rerank_ms),
            "p50": round(percentile(rerank_ms, 0.5), 1),
            "p95": round(percentile(rerank_ms, 0.95), 1),
            "mean": round(statistics.mean(rerank_ms), 1),
        },
    }
    if cuda:
        result["gpu"] = torch.cuda.get_device_name(0)
        result["torch_peak_allocated_mib"] = round(torch.cuda.max_memory_allocated() / 2**20)
        result["torch_reserved_mib"] = round(torch.cuda.memory_reserved() / 2**20)
        result["nvidia_smi_used_mib_with_models"] = gpu_used_mib()
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--devices", default="cpu,cuda")
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument(
        "--no-cuda-fp16", action="store_true", help="keep the checkpoint dtype on CUDA"
    )
    args = parser.parse_args(argv)
    before = gpu_used_mib()
    results = []
    for device in args.devices.split(","):
        results.append(
            asyncio.run(measure(device.strip(), args.rounds, cuda_fp16=not args.no_cuda_fp16))
        )
        sys.stderr.write(json.dumps(results[-1]) + "\n")
    report = {"nvidia_smi_used_mib_before": before, "results": results}
    print(json.dumps(report, indent=2))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
