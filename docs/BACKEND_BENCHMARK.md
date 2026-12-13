# Milestone 2 · 100-Read Cached Detail Benchmark

Recorded separately from proposed targets per `docs/MODEL_TASK_PROMPTS.md` Task 05 and `docs/IMPLEMENTATION_PLAN.md`.

## Proposed Target vs Observed Timings

| Metric / Tier | Target (Proposed) | Observed (100 reads) | Status |
| --- | --- | --- | --- |
| Service cached detail (`cli.service`, excluding process startup) | `p95 < 500 ms` | `p50 = 6.53 ms`, `p95 = 12.18 ms`, `max = 18.02 ms` (`n = 100`) | Meets target |
| End-to-end CLI (`ipo show TONBO --json`, including cold startup) | Measured separately | `p50 = 1893.65 ms`, `p95 = 2176.19 ms`, `max = 2533.00 ms` (`n = 100`) | Measured |
| End-to-end GUI bridge (`GET /api/ipos/TONBO` -> Node -> CLI) | Measured separately | `p50 = 1888.14 ms`, `p95 = 2356.20 ms`, `max = 2979.05 ms` (`n = 100`) | Measured |

## Documented Environment

- **Timestamp:** `2026-12-12T20:13:40.712332+05:30`
- **OS:** `Linux 7.3.8-300.fc45.x86_64 (x86_64)`
- **CPU:** `AMD Ryzen 7 7445HS w/ Radeon 740M Graphics` (`12` logical CPUs, single-threaded BLAS/OMP guard during CLI/GUI runs)
- **Python:** `3.12.16` (`.venv/bin/python`)
- **Node.js:** `v22.23.4`

## Methodology & Reproduction

Executed completely offline using an isolated temporary config/cache directory (`IPO_RADAR_CONFIG`), proxy blackhole (`HTTP_PROXY=http://127.0.0.1:9`, `HTTPS_PROXY=http://127.0.0.1:9`), synthetic 2-IPO fixture in `live-cache/merged.json` and SQLite snapshot store (`state.sqlite`), with cache mtime refreshed before each tier so all reads hit the cached path cleanly:

```bash
.venv/bin/python scripts/benchmark_backend.py --reads 100 --out /tmp/ipo_bench_100.json
```

### Detailed Tier Breakdown (`n = 100` each)

- **`service_detail_cached`**: `min = 3.40 ms`, `p50 = 6.53 ms`, `mean = 7.13 ms`, `p95 = 12.18 ms`, `max = 18.02 ms`.
  In-process reads reuse mtime/size-keyed Parquet history (`_HISTORY_CACHE`) and bundle validation status (`_MODEL_FAIL_CACHE`) inside `src/ipo_radar/cli/backend.py`, keeping steady-state service reads at ~`7 ms` mean.
- **`cli_show_end_to_end`**: `min = 1690.11 ms`, `p50 = 1893.65 ms`, `mean = 1945.28 ms`, `p95 = 2176.19 ms`, `max = 2533.00 ms`.
  Cold CLI invocations pay Python interpreter startup, library imports (`pandas`, `pyarrow`, `rich`, `typer`, `joblib`), and initial incompatible-bundle check against `models/bundle.joblib`.
- **`gui_detail_end_to_end`**: `min = 1667.82 ms`, `p50 = 1888.14 ms`, `mean = 1949.15 ms`, `p95 = 2356.20 ms`, `max = 2979.05 ms`.
  `GET /api/ipos/:id` invokes the single CLI path (`ipo show TONBO --json`) per request (`~1.95 s` mean, `~4 ms` Express HTTP framing overhead over CLI). (`GET /api/dashboard` and `/api/ipos` additionally serve persisted v2 GUI snapshots cleanly without spawning Python when fresh.)
