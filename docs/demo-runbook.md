# Demo runbook: real models on a 16 GB laptop

The real stack (bge-m3 + gte on the GPU in the host API, qwen3.5:4b in Ollama, and a UI container)
fits on the development machine (16 GB RAM, 8 GB VRAM), but only with little room. This page
is the go / no-go check, the start-up order and the checks that made the Phase 6 demo run
without running out of memory. Every number was measured on that machine on 2026-12-21.

## Go / no-go: check before a live demo

On the idle machine (Docker with postgres + redis, no model in `ollama ps`):

| condition | required | why |
|---|---|---|
| available RAM | **≥ 3 GB** | the API's model loading dips available RAM by ~2.7 GB at its peak |
| commit headroom (limit − used) | **≥ 10 GB** | API + qwen took commit 8.6 GB above the idle machine; plus a 1.5 GB margin |

Read both with `scripts/_memory.py` (`sample()`), or from the first lines of the watchdog
log. **If either condition fails, do not start the live demo: present it from the screenshots
in [docs/images/ui/](images/ui/)** (documents, an answered question, an L1 hit, a refusal, a
blocked injection). They were taken from the real stack on 2026-12-21, with the Streamlit UI
that the web frontend has since replaced (ADR-0017).

Evidence for the 10 GB (2026-12-21, `4d21daf`,
[docs/results/hardware-limit-4d21daf/](results/hardware-limit-4d21daf/)): idle commit
15.62 / 23.61 GB, so 8.0 GB of headroom (available 3.32 GB). API ready: 20.70 GB. While qwen
loaded, commit reached **24.24 / 24.21 GB** (Windows had grown the limit by 0.6 GB) with 1.04
GB of RAM still available. The watchdog's commit guard stopped the run before the first query.
The earlier, successful demo did not log commit, so it says nothing either way.

## What uses the memory

| part | host RAM | VRAM |
|---|---|---|
| host API, bge-m3 + gte float16 on CUDA, loaded with `device_map` (ADR-0012) | ~1.0–1.5 GB resident after start-up; the start-up itself dips free RAM by ~1.4 GB | ~1.8 GB |
| qwen3.5:4b in Ollama (`num_ctx` 8192, `-np 1`) | ~1 GB at load | ~3.9 GB |
| **llama-server prompt cache** | **~225 MiB per distinct RAG prompt**, kept until the model unloads; llama.cpp limit 8 GiB | – |
| UI container (Streamlit, since replaced) | 56–66 MiB | – |

The prompt cache is the part that grows. Ollama runs the model in a separate `llama-server`
process that saves every finished prompt (~2.3k tokens for a RAG query) in a host-RAM cache.
Measured: `cache state: 1 prompts, 101 MiB` after the warm-up, then 325, 549, 776, 995, 1218,
1461 MiB after the next six queries. Ollama passes no `--cache-ram` to llama-server and has no
setting for it; `LLAMA_ARG_CACHE_RAM` in the environment did not reach the runner (ADR-0016).
Unloading the model (`ollama stop <model>`) ends the runner and empties the cache.

## Start-up order

1. Close the browser and other large programs. Check: `docker ps` shows postgres and redis
   only, `ollama ps` shows no model, and the go / no-go conditions above hold.
2. Start the watchdog first
   (`scripts/ram_watchdog.py PIDFILE LOG --floor-gb 0.5 --commit-floor-gb 1.0`) and append
   the PID of every process you start to PIDFILE. It stops them when available RAM falls
   below 0.5 GB or commit headroom below 1 GB, and never stops anything not listed.
3. **API** on the host (uvicorn on 127.0.0.1:8001, `DEVICE=cuda`). Wait for `/ready`.
4. **Wait 30 s** and check that available RAM stays flat (measured 3.45–3.73 GB). The model
   loading has finished only when it does.
5. **Warm qwen** with the same options the API sends (`num_ctx` 8192, `think` false);
   otherwise the first real query reloads the model. `ollama ps` must show it 100% on the GPU.
   Measured: load 5.5–6.6 s, available RAM ~2.6 GB afterwards.
6. **UI**: `UI_API_URL=http://host.docker.internal:8001 docker compose up -d --no-deps web`,
   then open <http://localhost:8080>.
   The container reaches the API bound to 127.0.0.1; do not bind the API to 0.0.0.0.

The order matters more than the total: both models fit together (lowest available RAM
1.48 GB during the Phase 6 generate stage), but loading the API's ~3 GB start-up peak onto a
machine where qwen and other programs already sit is what crossed the floor in an earlier
attempt.

## During the demo: unload the generator every N queries

With ~2.6 GB available after step 5, a floor of 0.5 GB and a safety margin to 0.8 GB, the cache
may grow by about 1.8 GB: **N = floor((available after warm-up − 0.8 GB) / 0.225 GB) = 8** on
this machine. After N LLM-answered queries (L1 hits and blocked questions do not count):

```
ollama stop qwen3.5:4b      # empties the prompt cache
# warm again (step 5), then check available RAM before the next query
```

Recompute N if the available RAM after warm-up differs. Without the unload, the first load
test cell fell from 3.13 to 0.53 GB available in 7 queries (20 s) and the script guard stopped
it.

## What to watch

The watchdog logs every 5 s:

- `min_avail`: the floor applies to this;
- `max_commit=used/limit`: Windows commit charge; the commit guard applies to limit − used.
  After the first load-test cell the API held 6.4 GB of private commit with a 0.2 GB working
  set (paged out under pressure), and on 2026-12-21 commit hit its limit with 1 GB of RAM
  still available: commit, not RAM, can be the first limit to hit;
- `max_runner_rss`: `llama-server` + `ollama` resident size, where the prompt cache shows up.
  A probe that only looks at processes named `ollama*` misses `llama-server`.

## Shutting down

Stop the processes you started by PID (the watchdog kills the whole tree of a listed PID: a
venv launcher starts the real Python as a child), `docker compose stop web`, and leave
postgres and redis running.

## For production

Not a demo workaround but the fix: run llama-server directly with `--cache-ram` (or 0), or
serve the model with vLLM, whose KV cache is a fixed GPU budget. Future work.
