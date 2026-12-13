# Task 08A Handoff — Prospective Experiment Registration & Immutable Shadow Prediction Ledger

**Date:** 2026-12-13  
**Protocol Version:** `08a-prospective-protocol-v1`  
**Task Scope:** Offline engineering of experiment registry, pre-registered protocol + statistical power analysis, additive SQLite `v1 -> v2` immutable shadow ledger, concurrent-writer parity, temporal integrity enforcement, denominator-preserving eligibility tracking, private baseline provenance logging, backup/restore, and private `ipo research` CLI.  
**Live Collection Status:** **Not started (`live_collection_started: false`, `research_ledger.exists: false`)**. Zero network calls executed; zero real experiments activated.

---

## 1. Architecture & Implementation Summary

- **Pure Protocol & Temporal Engine ([`src/ipo_radar/model/prospective.py`](../../src/ipo_radar/model/prospective.py)):**
  - Keeps `ipo_radar.model` strictly free of `sqlite3`, `ipo_radar.live`, alerts, or network dependencies (`test_model_package_never_imports_live_or_alert_state` verified).
  - Defines `ProspectiveExperiment`, 21-field immutable protocol spec + SHA-256 `protocol_checksum`, 7-state `EXPERIMENT_STATUSES` (`DRAFT`, `FROZEN`, `ACTIVE`, `PAUSED`, `COMPLETED`, `INVALIDATED`, `ARCHIVED`), strict `ALLOWED_STATUS_TRANSITIONS`, `ExperimentFrozenError` protection, and `compute_prospective_power_analysis()` grounded in Task 07D 5-seed OOF development statistics.
  - Defines `TemporalValidationResult` & `validate_forecast_temporal_integrity()` enforcing UTC persistence (`Asia/Kolkata` market sessions), separating `scheduled_cutoff_utc`, `observation_available_utc`, `forecast_created_at_utc`, `forecast_committed_at_utc`, and `outcome_available_utc`, classifying post-outcome backfills (`created >= outcome_available_utc`), post-cutoff observations (`obs > cutoff`), impossible ordering, unknown timestamp provenance, missing mandatory schedules, and late missed windows without backdating.
  - Defines `ELIGIBILITY_STATES` (12 explicit states) and `classify_forecast_eligibility()` separating direct-ML coverage, fallback-inclusive coverage, abstentions, and reused `pre_listing` echoes (`counts_toward_universe = 0`).
- **Atomic SQLite Ledger & Registry ([`src/ipo_radar/live/forecast_ledger.py`](../../src/ipo_radar/live/forecast_ledger.py)):**
  - Extends `SQLiteClosingForecastStore` with `ProspectiveLedgerStore` (`SCHEMA_VERSION = 2`) backed by `config.RESEARCH_DB` (`~/.config/ipo-radar/research_ledger.sqlite`), isolated from production `config.STATE_DB`.
  - Additive `v1 -> v2` transactional migration (`migrate_ledger`) preserving existing Task 07D.1 `closing_forecast_ledger` rows, with atomic `ROLLBACK` on mid-migration failure.
  - Concurrent writer safety across threads and spawned multiprocesses via `BEGIN IMMEDIATE` + bounded lock-retry backoff (`_run_write_tx`), enforcing `UNIQUE (experiment_id, canonical_ipo_id, market_segment, requested_stage)` and returning the authoritative committed row.
  - Stores linked `forecast_eligibility_ledger`, private `baseline_provenance_log` (`contributing_ipo_ids_json`, `ordered_history_hash`, `latest_eligible_outcome_utc`, `baseline_cutoff_utc`), and append-only redacted `ledger_audit_events`.
  - `verify_integrity()` verifies `PRAGMA integrity_check`, SHA-256 checksums, and scalar SQL column parity against canonical JSON payloads across all 6 tables; `backup_database()` and atomic `restore_database()` handle verified `0o600` recovery.
- **Close-Race Parity & Provenance Fix ([`src/ipo_radar/model/research_bundle_07d.py`](../../src/ipo_radar/model/research_bundle_07d.py)):**
  - Concurrent losing close writers reconstructing via `_prediction_from_closing_record` match `closing_record` field-for-field and record `latest_eligible_outcome_utc` + `baseline_cutoff_utc` inside `private_baseline_provenance`.
- **Private Research CLI ([`src/ipo_radar/cli/commands/research.py`](../../src/ipo_radar/cli/commands/research.py), [`src/ipo_radar/cli/app.py`](../../src/ipo_radar/cli/app.py), [`src/ipo_radar/config.py`](../../src/ipo_radar/config.py)):**
  - Preserves bare `ipo research` legacy behavior while adding read-only offline subcommands: `experiments list/show/validate`, `ledger status/verify/export --aggregate-only`, `readiness`, and `demo` (isolated `TemporaryDirectory`).

---

## 2. Files Added & Modified

| Path | Change | Purpose |
|---|---|---|
| `src/ipo_radar/config.py` | Modified | Added isolated `RESEARCH_DB` path constant |
| `src/ipo_radar/model/prospective.py` | Added | Pure experiment registry protocol, power analysis, temporal & eligibility rules |
| `src/ipo_radar/model/research_bundle_07d.py` | Modified | Concurrent close-race `ResearchPrediction` parity + baseline cutoff metadata |
| `src/ipo_radar/live/forecast_ledger.py` | Modified | `v1 -> v2` migration, `ProspectiveLedgerStore`, checksum verification, backup/restore |
| `src/ipo_radar/cli/commands/research.py` | Added | Private offline `ipo research` subcommands + synthetic demo |
| `src/ipo_radar/cli/app.py` | Modified | Registered `research_app` Typer command group |
| `tests/test_task08a.py` | Added | Task 08A regression suite (6 comprehensive test functions, including spawn multiprocess + 07D.1 bundle parity) |
| `docs/PROSPECTIVE_VALIDATION_PROTOCOL.md` | Added | Pre-registered hypotheses, power/sample analysis, fixed review boundaries |
| `docs/EXPERIMENT_REGISTRY.md` | Added | Schema fields, 7-state lifecycle, frozen immutability rules, CLI reference |
| `docs/FORECAST_LEDGER.md` | Added | `v2` architecture, concurrency guarantees, eligibility denominators, trust limits |
| `docs/PROSPECTIVE_DATA_DICTIONARY.md` | Added | Column-by-column SQLite data dictionary for all tables |
| `docs/handoffs/TASK_08A.md` | Added | Task 08A verification evidence & Task 08B readiness decision |

---

## 3. Reproducible Offline Verification Commands

```bash
# 1. Task 08A targeted regression tests (lifecycle, spawn/thread races, migration rollback, backup/restore, temporal, CLI)
env -u TERM .venv/bin/python -m pytest -v tests/test_task08a.py

# 2. Isolated offline synthetic walkthrough (temporary DB, zero live ledger writes, zero network calls)
env -u TERM .venv/bin/ipo research demo --json

# 3. Offline bundle + ledger readiness inspection
env -u TERM .venv/bin/ipo research readiness --json

# 4. Integrity & aggregate-only coverage export on any existing ledger DB
env -u TERM .venv/bin/ipo research ledger verify --json
env -u TERM .venv/bin/ipo research ledger export --aggregate-only --out /tmp/agg_coverage.json
```

---

## 4. Verification Results

All tests and builds below were executed on the final implementation code (zero code changes occurred after the full `pytest` and GUI runs):

| Suite / Check | Result | Notes |
|---|---|---|
| Task 08A Suite (`tests/test_task08a.py`) | **6 passed** (`5.82s`) | Lifecycle/frozen checks, 6-thread + 4-process `spawn` races + `predict_with_research_bundle` close-race parity, `v1 -> v2` rollback & tamper/restore, temporal exact equality + denominators, redacted aggregate export, zero-network CLI & prod isolation |
| Full Python Suite (`pytest -q`) | **792 passed** (`630.55s`) | Zero failures, zero skips across all unit, leakage, dataset audit, baseline, comparison, optimization, 07D/07D.1, snapshot, CLI, and 08A suites |
| GUI Server Tests (`node --test gui/server/index.test.mjs`) | **4/4 passed** | Verified stale/GMP invalidation and CLI JSON contract alignment |
| GUI Production Build (`npm --prefix gui run build`) | **Passed** (`153ms`) | `tsc --noEmit && vite build` clean |
| Offline CLI (`ipo research demo --json`) | **Passed** | `integrity_verified: true`, `closing_committed: true`, `pre_listing_reused_from_prediction_id: true`, `backup_bytes: 86016` |
| Offline Readiness (`ipo research readiness --json`) | **Passed** | `ready_for_shadow_logging: true`, `live_collection_started: false`, `contract_version: "07d.1-research-v1"`, `research_ledger.exists: false` |
| Public Doc Leak Check (user-home path scan across `docs/`) | **Passed** | Zero private user-directory paths in Task 08A docs |
| Whitespace Check (`git diff --check`) | Verified cleanly post-docs | Checked after final doc write |

### Protected & Rebuilt Checksum Verification (Verified Untouched)

| Artifact | Expected / Measured SHA-256 | Status |
|---|---|---|
| Production bundle (`models/bundle.joblib`) | `eae5ac9a311c458200041c50577425530035f9b0ec5d58dd2f40d549d9dff190` | **Unchanged** |
| Audited training dataset (`data/processed/ipos.audited-v2.parquet`) | `9b319ffcd14c80ccc93b6903f5765f432bc0f545e13f0f0c4a2c02b8b64eeacb` | **Unchanged** |
| Rebuilt 07D.1 bundle (`~/.config/ipo-radar/experiments/task07d/research_bundle/research_bundle.joblib`) | `c1af636ea4de11838c3716c5e072e8de9d23d883262f541786dec2b98ffaa740` | **Unchanged** |
| Rebuilt 07D.1 manifest (`~/.config/ipo-radar/experiments/task07d/research_bundle/bundle_manifest.json`) | `ad27870af031c8b09ee288fbdab60256aa65491bb2820df726c87ca9d9f0cfec` | **Unchanged** |

---

## 5. Remaining Limitations

1. **Local SQLite trust model:** SHA-256 checksums catch partial writes, disk corruption, and non-matching SQL column edits, but cannot independently prove a privileged local administrator did not rewrite rows and regenerate matching hashes without an external append-only witness.
2. **Sample size & power horizon:** Historical development variance shows `n = 50` yields ~59% power on `IN_MAIN` `close` and ~32% on `IN_SME` `close`. Reaching 80% clustered power requires ~70 listing weeks (~166 `IN_MAIN` IPOs) and ~78 listing weeks (~230 `IN_SME` IPOs).
3. **Operational collection still pending:** Live `v2` snapshot soak and shadow collection have not started; scheduler-driven Stage-cutoff triggers and live outcome matching belong cleanly to **Task 08B**.

---

## 6. Task 08B Readiness Decision

**Status: READY FOR TASK 08B (Shadow Pipeline Integration & Authorized Prospective Collection).**  
Offline experiment registration, pre-registered statistical protocol, concurrency-safe immutable SQLite `v2` ledger, temporal integrity enforcement, denominator accounting, backup/restore, and read-only CLI inspection are complete and verified. Prospective evidence remains **0 real IPOs** until Task 08B connects authorized collection safely and an explicit human operator freezes and activates an experiment.
