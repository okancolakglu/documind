# Hardware limit run (2026-12-21, `4d21daf`)

A short run on the 16 GB laptop, checking whether the concurrent load test
(`scripts/load_test.py`) could start. Order: API (bge-m3 + gte on CUDA) → 30 s → warm
`qwen3.5:4b` → 8 queries. Running before it: Docker (postgres + redis), the IDE and an idle
Ollama. A guard stopped the run if Windows commit headroom (limit − used) fell below 1 GB. It
fired while qwen was loading, before the first query.

| File | What |
|---|---|
| `watchdog.log` | `scripts/ram_watchdog.py`, sampled every 0.25 s, one line per 5 s window: lowest available RAM, highest commit used / limit, highest `llama-server` + `ollama` RSS |
| `samples.csv` | One instantaneous sample every 5 s with the phase, commit, and the private commit of `llama-server` and of the API process tree |
| `summary.json` | Aggregates of `samples.csv` (process ids are from that run) |

**Use the watchdog for peaks.** `summary.json` aggregates the 5 s samples only. They miss
the short peaks the 0.25 s watchdog saw: available 0.66 GB while the API loaded its models
(15:01:53), and commit **24.24 / 24.21 GB** while qwen loaded (15:02:36). So the peak
increase over the idle machine is 24.24 − 15.62 = **8.6 GB** (the watchdog value), not the
5.42 GB in `summary.json`. The commit limit grew from 23.61 to 24.21 GB during the qwen load
(the page file was extended) and fell back to 23.61 GB after teardown.

The decision this run fed (no load test: 8.1 GB headroom < 8.6 + 1.5 GB) is in the README,
section "Operations and limitations".
