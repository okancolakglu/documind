"""Compare local Ollama models for DocuMind's grounded-answer task (Phase 4 model choice).

    uv run python scripts/ollama_bench.py --models qwen3.5:4b,gemma4:e4b --runs 2

Part 1, tokenizer efficiency: the same paragraph in Turkish and in English is sent raw with
``num_predict=1``; Ollama's ``prompt_eval_count`` is the model's own token count. Then the model
echoes the Turkish paragraph, which gives the generated token count for identical Turkish output
plus prefill and decode speed.

Part 2, the task: a warm-up call, then ``--runs`` calls on two fixed prompts built by the
production prompt builder:

* ``tr``: a Turkish question over a Turkish statute chunk (İş Kanunu Madde 74);
* ``xl``: a Turkish question over an English chunk (NIST AI RMF), where the answer must be
  Turkish and the quote must stay English and verbatim.

Measured per call: schema validity (after the adapter's single repair turn), ``answerable``,
verified citations (the production verifier), whether the answer is in Turkish, decode speed
(Ollama's ``eval_count / eval_duration``) and wall time. Needs a running Ollama; no paid API.
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
import uuid

import anyio
import httpx

from documind.core.errors import ProviderError
from documind.domain.entities import ChunkHit
from documind.providers.llm.ollama import OllamaLLMProvider
from documind.schemas.query import LLMAnswer
from documind.services.generation.prompt_builder import PromptBuilder
from documind.services.guardrails.citation_verifier import CitationVerifier

_NS = uuid.UUID("22222222-2222-2222-2222-222222222222")
TR_DOC, EN_DOC = uuid.uuid5(_NS, "tr"), uuid.uuid5(_NS, "en")
NAMES = {TR_DOC: "is_kanunu_4857.pdf", EN_DOC: "nist_ai_rmf_1_0.pdf"}

CASES = {
    "tr": (
        "Doğum izni toplam kaç haftadır ve çoğul gebelikte ne değişir?",
        ChunkHit(
            uuid.uuid5(_NS, "c-tr"), TR_DOC, 0,
            "Kadın işçilerin doğumdan önce sekiz ve doğumdan sonra onaltı hafta olmak üzere "
            "toplam yirmidört haftalık süre için çalıştırılmamaları esastır. Çoğul gebelik "
            "halinde doğumdan önce çalıştırılmayacak sekiz haftalık süreye iki hafta süre "
            "eklenir.",
            "İŞ KANUNU > Madde 74", 27, 27, 0.0,
        ),
    ),
    "xl": (
        "AI RMF'ye göre güvenilir yapay zekâ sistemlerinin özellikleri nelerdir?",
        ChunkHit(
            uuid.uuid5(_NS, "c-en"), EN_DOC, 0,
            "Characteristics of trustworthy AI systems include: valid and reliable, safe, "
            "secure and resilient, accountable and transparent, explainable and "
            "interpretable, privacy-enhanced, and fair with harmful bias managed.",
            "3 AI Risks and Trustworthiness", 17, 17, 0.0,
        ),
    ),
}  # fmt: skip
TURKISH_LETTERS = set("çğıöşüÇĞİÖŞÜ")

# The same paragraph in Turkish and English, for tokenizer efficiency (tokens per word).
TOKEN_TEXT = {
    "tr": (
        "Kadın işçilerin doğumdan önce sekiz ve doğumdan sonra on altı hafta olmak üzere toplam "
        "yirmi dört haftalık süre için çalıştırılmamaları esastır. Çoğul gebelik halinde doğumdan "
        "önce çalıştırılmayacak sekiz haftalık süreye iki hafta eklenir. Ancak sağlık durumu "
        "uygun olduğu takdirde, doktorun onayı ile kadın işçi isterse doğumdan önceki üç haftaya "
        "kadar işyerinde çalışabilir."
    ),
    "en": (
        "Female workers shall not be employed for a total of twenty-four weeks, eight weeks "
        "before and sixteen weeks after childbirth. In the case of a multiple pregnancy, two "
        "weeks are added to the eight-week period before birth during which they may not work. "
        "However, if her health permits and a doctor approves, a female worker may, if she "
        "wishes, work at the workplace until three weeks before birth."
    ),
}


async def token_efficiency(model: str, base_url: str) -> dict[str, float]:
    """Prompt tokens for the same paragraph in TR and EN, and prefill / decode speed."""
    out: dict[str, float] = {}
    async with httpx.AsyncClient(base_url=base_url, timeout=600) as client:
        for lang, body in TOKEN_TEXT.items():
            response = await client.post(
                "/api/generate",
                json={
                    "model": model,
                    "prompt": body,
                    "raw": True,
                    "stream": False,
                    "options": {"num_predict": 1, "temperature": 0},
                },
            )
            response.raise_for_status()
            data = response.json()
            out[f"{lang}_tokens"] = float(data["prompt_eval_count"])
            out[f"{lang}_tokens_per_word"] = data["prompt_eval_count"] / len(body.split())
        # Decode: the Turkish paragraph echoed back, to compare generated tokens per model.
        response = await client.post(
            "/api/generate",
            json={
                "model": model,
                "prompt": "Aşağıdaki metni hiç değiştirmeden aynen yaz:\n\n" + TOKEN_TEXT["tr"],
                "stream": False,
                "think": False,
                "options": {"num_predict": 256, "temperature": 0},
            },
        )
        response.raise_for_status()
        data = response.json()
        out["tr_generated_tokens"] = float(data.get("eval_count", 0))
        out["prefill_tps"] = data["prompt_eval_count"] / (data["prompt_eval_duration"] / 1e9)
        out["decode_tps"] = data["eval_count"] / (data["eval_duration"] / 1e9)
    return out


async def bench(
    model: str, runs: int, base_url: str, num_ctx: int, think: bool | None
) -> list[dict[str, object]]:
    llm = OllamaLLMProvider(
        model,
        base_url=base_url,
        timeout_seconds=600,
        max_retries=0,
        max_output_tokens=1024,
        temperature=0.0,
        num_ctx=num_ctx,
        think=think,
    )
    verifier = CitationVerifier(min_ratio=90, min_quote_chars=12)
    builder = PromptBuilder("v1")
    rows: list[dict[str, object]] = []
    try:
        warm = builder.build(*_case("tr"))
        try:
            await llm.generate_structured(warm.messages, LLMAnswer)
        except ProviderError as exc:
            print(f"    warm-up failed: {exc}"[:200], file=sys.stderr)
        for _ in range(runs):
            for name in CASES:
                prompt = builder.build(*_case(name))
                started = time.perf_counter()
                try:
                    result = await llm.generate_structured(prompt.messages, LLMAnswer)
                except ProviderError as exc:
                    rows.append({"case": name, "valid": False, "error": str(exc)[:160]})
                    continue
                verified = verifier.verify(result.value.citations, prompt.sources)
                rows.append(
                    {
                        "case": name,
                        "valid": True,
                        "answerable": result.value.answerable,
                        "verified": len(verified.valid),
                        "dropped": len(verified.dropped),
                        "turkish": bool(TURKISH_LETTERS & set(result.value.answer)),
                        "tps": llm.last_tokens_per_second,
                        "completion_tokens": result.usage.completion_tokens,
                        "seconds": time.perf_counter() - started,
                        "answer": result.value.answer[:200],
                        "quotes": [c.quote[:100] for c in result.value.citations],
                    }
                )
    finally:
        await llm.aclose()
    return rows


def _case(name: str) -> tuple[str, list[ChunkHit], dict[uuid.UUID, str]]:
    question, chunk = CASES[name]
    return question, [chunk], NAMES


def _num(row: dict[str, object], key: str) -> float:
    value = row.get(key)
    return float(value) if isinstance(value, int | float) else 0.0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", required=True)
    parser.add_argument("--runs", type=int, default=2)
    parser.add_argument("--base-url", default="http://localhost:11434")
    parser.add_argument("--num-ctx", type=int, default=8192)
    parser.add_argument("--think", choices=["on", "off"], default=None)
    parser.add_argument("--skip-tokens", action="store_true")
    args = parser.parse_args(argv)
    models = args.models.split(",")
    think = None if args.think is None else args.think == "on"

    if not args.skip_tokens:
        print(
            "| model | TR tokens | EN tokens | TR/EN | TR tok/word | TR echo tokens "
            "| prefill t/s | decode t/s |"
        )
        print("|---|---|---|---|---|---|---|---|")
        for model in models:
            t = anyio.run(token_efficiency, model, args.base_url)
            print(
                f"| {model} | {t['tr_tokens']:.0f} | {t['en_tokens']:.0f} | "
                f"{t['tr_tokens'] / t['en_tokens']:.2f} | {t['tr_tokens_per_word']:.2f} | "
                f"{t['tr_generated_tokens']:.0f} | {t['prefill_tps']:.1f} | "
                f"{t['decode_tps']:.1f} |",
                flush=True,
            )
        print()

    print(
        "| model | valid | answerable | verified quotes | Turkish answer | tokens/s "
        "| completion tokens | s/answer |"
    )
    print("|---|---|---|---|---|---|---|---|")
    for model in models:
        rows = anyio.run(bench, model, args.runs, args.base_url, args.num_ctx, think)
        ok = [r for r in rows if r.get("valid")]
        tps = [_num(r, "tps") for r in ok if r.get("tps")]
        secs = [_num(r, "seconds") for r in ok]
        tokens = [_num(r, "completion_tokens") for r in ok]
        print(
            f"| {model} | {len(ok)}/{len(rows)} | {sum(bool(r['answerable']) for r in ok)} | "
            f"{sum(_num(r, 'verified') > 0 for r in ok)}/{len(ok)} | "
            f"{sum(bool(r['turkish']) for r in ok)}/{len(ok)} | "
            f"{statistics.median(tps) if tps else 0:.1f} | "
            f"{statistics.median(tokens) if tokens else 0:.0f} | "
            f"{statistics.median(secs) if secs else 0:.1f} |",
            flush=True,
        )
        for r in rows:
            print(f"    {model} {r}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
