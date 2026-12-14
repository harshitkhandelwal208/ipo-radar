# Task 08G.3 Handoff — Observation Collection

Task 08G.3 implements independent provider-specific observation collection and private storage in `MODE_C_OBSERVATION_ONLY`. It does not feed primary snapshots or forecasts, merge NSE and Chittorgarh readings, activate an experiment, or change promotion state.

## Delivered

- Private observation and provider-cycle ledgers with checksums, validation, coverage, read-only inspection, integrity verification, and Parquet export.
- Acquisition-mode isolation (`live_http` vs `injected_provider`) for deduplication/history.
- Revision handling that deduplicates exact consecutive repeats while preserving changed-value corrections, including A→B→A at one source timestamp; late arrivals append separately.
- Explicit `collect --live`, continuous foreground `run --live` by default, optional bounded `--max-cycles`, scheduler status, and graceful observation-only stop.
- Operator guide, schema, data-quality constraints, updates to primary operations and provider resilience ADR. See [Task 08G.3 summary](../TASK_08G_3.md).

## Evidence and boundaries

- GUI build: **passed**; GUI tests: **4 passed**.
- Focused observation tests: **55 passed** independently.
- Final isolated warm 100,000-row storage write: **7.463 s**. See [OBSERVATION_BENCHMARK.md](../OBSERVATION_BENCHMARK.md) for methodology and limits; this is not live provider throughput.
- Four required hashes: **all match Task 08G.2**.
- `env -u TERM .venv/bin/python -m pytest -q --tb=short` passed 955 tests in 790.79s and failed `test_independent_failure_and_bse_only_coverage`. The process loaded the old fixture before its import-order fix. The corrected fixture patches the actual store function. All 55 observation tests passed together, and `env -u TERM .venv/bin/python -m pytest -q --lf --lfnf=none --tb=short` passed the failed case. The subsequent baseline rerun passed all 956 tests in 757.98 seconds.
- No live collection was run. No claims about current provider health, live coverage, forecasts, or model performance are made.
- No primary experiment activation or promotion occurred.

Important limits: missing categories are unknown rather than zero; quantities are not exposed; provider scopes differ and are not reconciled; cross-provider issue identity is not guaranteed. Future trajectory work needs leakage-safe availability-time cutoffs, freshness/cadence and missingness rules, identity mapping, and explicit correction/late-arrival handling. New feature semantics require a separately versioned and calibrated experiment.
