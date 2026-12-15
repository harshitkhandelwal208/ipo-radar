# Task 08G.3 — Independent Provider Observation Collection

## Scope and outcome

Task 08G.3 adds an independent, private observation path for provider-specific subscription readings. It includes explicit timestamp and semantic-scope validation, immutable observation and coverage ledgers, provider health/history/verification/export commands, and a foreground scheduler with graceful stop. The data path is `MODE_C_OBSERVATION_ONLY`: it does not merge provider values, feed primary snapshots, generate forecasts, alert, activate experiments, or make promotion decisions. The frozen primary contract remains unchanged.

Key documentation:

- [Independent collection operations](INDEPENDENT_OBSERVATION_COLLECTION.md)
- [Observation schema](OBSERVATION_SCHEMA.md)
- [Data quality and trajectory constraints](OBSERVATION_DATA_QUALITY.md)
- [Observation storage benchmark](OBSERVATION_BENCHMARK.md)
- [Primary live operations](LIVE_OPERATIONS.md)
- [Provider resilience ADR](ADR_PROVIDER_RESILIENCE.md)

## Storage and revision semantics

Observation records are append-only, with explicit `provider`, `acquisition_mode`, provider semantic scope, source timestamp, local availability timestamp, parser/schema provenance, event kind, and checksums. Coverage cycles record attempts even when no usable observations are accepted. `live_http` and `injected_provider` histories are isolated from one another.

Deduplication is per provider, issue, category, semantic scope, acquisition mode, and source timestamp, against the most recent same-timestamp revision. Exact consecutive repeats deduplicate; changes append corrections. A same-timestamp A→B→A sequence preserves the final A as a new correction. Late arrivals append and retain their actual availability time. This behavior preserves what the collector knew at each point and prevents synthetic/injected records from being confused with live reads.

## CLI and scheduler

Use `.venv/bin/ipo research observations ...`. Read-only status, health, coverage, history, verify, scheduler-status, and export do not make provider calls. `collect --live` performs one explicitly authorized provider fetch cycle. `run --live` runs in the foreground continuously by default; `--max-cycles` (1–10000) optionally bounds iterations. Poll interval must be at least 300 seconds. Collection is restricted to trading days between 09:00 and 17:00 IST. `stop` requests a graceful observation-worker stop and does not stop the primary runtime. Details and example commands are in the operations guide.

The observation store is separate from primary SQLite databases. Operators must include it in private backup/recovery procedures as needed. Export writes Parquet plus a checksum manifest from a read snapshot and supports provider, IST date range, and availability-time `--as-of` filters.

## Validation evidence and current status

- Focused observation tests: **55 passed** independently.
- GUI build: **passed**; GUI tests: **4 passed**.
- Final isolated warm 100,000-row storage write: **7.463 seconds**. See [OBSERVATION_BENCHMARK.md](OBSERVATION_BENCHMARK.md) for method, environment, and limits; this is not live provider throughput.
- Four required hashes: **all match Task 08G.2**.
- The full Python run passed 955 tests and failed one collector fixture that patched a cached module incorrectly. After correcting the fixture, all 55 observation tests passed together and the failed case passed on rerun. The subsequent baseline rerun passed all 956 tests in 757.98 seconds.
- Live provider collection: **not run**. No live collection results are claimed.
- Experiment activation, primary forecast generation, and promotion: **not performed**.

## Limitations and future trajectory work

Adapter coverage reflects what each parser exposes, not the full exchange order book. Category absence is unknown rather than zero; bid/offered quantities are unavailable. NSE single-exchange and Chittorgarh consolidated scopes are not interchangeable. Provider IDs do not guarantee cross-provider identity, and no anchor/denominator reconciliation is performed. Stale or missing timestamps remain rejected and represented in coverage.

Trajectory features require prospective repeated observations, stable identity mapping, a declared availability-time cutoff, source freshness and cadence policy, missing-data rules, provider-specific semantics, and a correction/late-arrival policy. Historical replay must use only rows available by each cutoff. Any changed feature semantics require a separately versioned, trained, and calibrated research experiment. This task does not establish predictive performance or readiness to activate the primary experiment.
