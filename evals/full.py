"""Answer-level evaluation, run in stages so no two large models share the GPU (ADR-0016).

    uv run python -m evals.runner --stage full ...        # = python -m evals.full all ...
    python -m evals.full generate --device cuda           # qwen + bge-m3 + gte, Docker up
    python -m evals.full judge                            # gemma3:12b only, Docker down
    python -m evals.full embed --device cuda              # bge-m3 for Answer Relevancy
    python -m evals.full sample                           # 20-item human-label table
    python -m evals.full flip                             # second judge pass (sample)
    python -m evals.full report                           # metrics, CIs, summary, eval_runs

Every stage reads and writes files in ``--run-dir`` and resumes where it stopped. Local models
only; never in CI (tests use the fake judge).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import anyio

from documind.core.logging import configure_logging
from evals.generate import DATASETS
from evals.harness import REPO_ROOT

RUN_DIR = REPO_ROOT / "evals" / "reports" / "phase6"
STEPS = ("generate", "judge", "embed", "sample", "flip", "report")


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=[*STEPS, "all"])
    parser.add_argument("--run-dir", type=Path, default=RUN_DIR)
    parser.add_argument("--datasets", default=",".join(DATASETS))
    parser.add_argument("--configs", default="vector,hybrid,hybrid_rerank")
    parser.add_argument("--no-hint", action="store_true", help="skip the number-words variant")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument(
        "--database-url",
        default="postgresql+asyncpg://documind:documind@localhost:5432/postgres",
        help="Postgres server for the throwaway eval database",
    )
    parser.add_argument("--ollama-url", default=None)
    parser.add_argument("--keep-db", action="store_true")
    parser.add_argument("--retry-judge-errors", action="store_true")
    parser.add_argument(
        "--min-free-gb",
        type=float,
        default=0.5,
        help="generate and judge stages stop cleanly when available RAM falls below this",
    )
    parser.add_argument(
        "--eval-runs-url",
        default=None,
        help="report: database that receives the eval_runs row (the main documind DB)",
    )
    args = parser.parse_args(argv)
    args.datasets = [d for d in args.datasets.split(",") if d]
    args.configs = [c for c in args.configs.split(",") if c]
    return args


async def _generate(args: argparse.Namespace) -> None:
    from evals.generate import run

    await run(
        database_url=args.database_url,
        out=args.run_dir,
        datasets=args.datasets,
        configs=args.configs,
        hint=not args.no_hint,
        device=args.device,
        ollama_url=args.ollama_url,
        keep_db=args.keep_db,
        min_free_gb=args.min_free_gb,
    )


async def _step(name: str, args: argparse.Namespace) -> None:
    if name == "generate":
        await _generate(args)
        return
    from evals import judging

    await getattr(judging, name)(args)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    configure_logging("WARNING", json_logs=False)
    steps = STEPS if args.step == "all" else (args.step,)
    for name in steps:
        anyio.run(_step, name, args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
