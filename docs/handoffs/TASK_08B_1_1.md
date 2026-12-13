# Task 08B.1.1 Handoff — Shadow Scheduler Correctness, Market Context Parity & Live Activation Preparation

**Date:** 2026-12-13  
**Scope:** Remediation of critical runtime, timing, storage-readiness, and documentation defects identified during independent review of Task 08B.1 prior to genuine prospective collection in Task 08B.2.  
**Live Collection & Genuine Storage Status:** **Not started (`live_collection_started: false`, `ready_for_live_collection: false`, `operational_soak_complete: false`)**. Genuine `$IPO_RADAR_CONFIG/state.sqlite` permissions (`0o644`), absent `research_ledger.sqlite`, protected model/data checksums, and network sockets were intentionally left **untouched**.

---

## 1. Root Cause Analysis (Independent Review Issues 1–4)

| Issue | Severity | Root Cause in Task 08B.1 | Remediation Applied in Task 08B.1.1 |
|---|---|---|---|
| **1. Market context silently failed** | Critical | `ShadowScheduler._compute_context` called non-existent `features.market_context(indices_df, cutoff_utc)`, raising `AttributeError` caught silently by `except Exception: return {}, True`. Furthermore, `features.compute_extended_market_features` filtered without `cutoff_utc`, `simulation.py` used `^NSEI`/`^INDIAVIX` instead of canonical `NIFTY50`/`INDIAVIX`, and `live_to_row` could receive stale index rows. | Removed the broken call and silent swallow; implemented single shared PIT pathway [`point_in_time_context`](../../src/ipo_radar/data/context.py) + [`filter_indices_as_of`](../../src/ipo_radar/data/context.py), added `cutoff_utc` to [`compute_extended_market_features`](../../src/ipo_radar/model/features.py), standardized canonical `NIFTY50`/`INDIAVIX` in simulation, guarded `stale_context` in `research_bundle_07d.py`, and surfaced categorized redacted diagnostics + `SchedulerInternalError` / `SCHEDULER_INTERNAL_ERROR` events gated in `readiness.py`. |
| **2. Cycle-start timestamp reused as forecast & commit timestamps** | High | `ShadowScheduler.run_cycle()` captured `now_dt` once at cycle start and reused it across `prediction_time_utc` and `committed_at_utc`, causing logged commit/creation times to precede actual slow provider retries, inference, or lock contention. | Sampled independent UTC timestamps + `monotonic()` / `perf_counter()` durations for every phase (`cycle_started_at_utc` -> `provider_request_started_at_utc` -> `provider_response_completed_at_utc` -> `observation_available_utc` -> `feature_generation_completed_at_utc` -> `forecast_generated_at_utc` -> `ledger_persistence_write_attempted_at_utc` inside `BEGIN IMMEDIATE` -> `operation_completed_at_utc` post-`COMMIT`). Added `enforce_commit_deadline=True` dual-point deadline/outcome re-evaluation in `forecast_ledger.py` + `prospective.py`. |
| **3. Unprepared private storage & circular readiness path** | Medium | `$IPO_RADAR_CONFIG/state.sqlite` held `0o644`, `research_ledger.sqlite` was uninitialized without a dedicated additive initialization + non-recursive permission-repair CLI workflow. | Created [`src/ipo_radar/live/storage.py`](../../src/ipo_radar/live/storage.py) + `ipo research storage inspect|init|repair-permissions [--dry-run] [--config-dir] [--json]`, tightened newly created `state.sqlite` DBs to `0o600`, delegated `private_storage_permissions` in `readiness.py`, and caught corrupt DB `sqlite3.Error` cleanly in `inspect_readonly`. |
| **4. Documentation scan reporting discrepancy** | Minor | Prior Task 08B.1 handoff included a literal POSIX home-directory prefix inside the scan description row. | Added explicit sanitization check distinguishing literal user-home path disclosures from generic variable placeholders (`$IPO_RADAR_CONFIG`, `~/.config/ipo-radar/`) and avoided literal POSIX home prefixes in Task 08B.1.1 docs. |

---

## 2. Architecture & Semantical Guarantees

### Shared Point-in-Time Market Context (`data/context.py` + `model/features.py`)
- Single offline calculation path across `add_context`, `compute_extended_market_features(..., cutoff_utc=...)`, `predict_with_research_bundle`, and `ShadowScheduler._compute_context_detailed` (`data/context.py`).
- **Session & Timezone Rules:** Converts `Asia/Kolkata` / UTC timestamps, excludes naive non-midnight timestamps (`ambiguous_unknown_market_timestamp`), excludes post-cutoff dates and incomplete same-day index sessions before `15:30 IST`, enforces training-time `< open_date` boundary (`as_of = min(open_date - 1d, last_completed_ist)`), and checks 5-weekday staleness against `min(open_date, cutoff_ist_date)`. Zero hidden network calls.
- **Error Separation:** Expected `missing_market_data` / `empty_market_history` / `stale_market_data` set `fallback_used` cleanly; schema violations (`invalid_input_schema`), contract mismatches (`incompatible_feature_contract`), or programming bugs (`AttributeError`, `TypeError`) emit redacted diagnostics (`inference_skipped = True`, `fallback_used = False`), increment `telemetry.internal_errors_count`, and mark `scheduler_configured` & `ready_for_offline_simulation = False`.

### Execution Timestamp & Persistence Timing Semantics
- `predicted_at_utc` (`forecast_generated_at_utc`) is recorded when candidate/baseline prediction outputs finish after feature matrix preparation (`feature_generation_completed_at_utc`).
- `committed_at_utc` (`ledger_persistence_write_attempted_at_utc`) is captured **inside** SQLite `BEGIN IMMEDIATE` immediately before `INSERT` (after acquiring the write lock, prior to WAL fsync/commit) and is explicitly documented as pre-commit write-attempt time rather than post-`COMMIT` completion (`operation_completed_at_utc`).
- Both generation and write-transaction times are verified against `scheduled_cutoff_utc + 3600s` (`late_missed_window`), `outcome_available_utc` (`post_outcome_backfill`), and backwards clock skew > `60s` (`impossible_timestamp_ordering`), preserving `universe_denominator` cleanly without backfilling.

### Private Storage Preparation Workflow (`live/storage.py`)
- Managed POSIX targets: `$IPO_RADAR_CONFIG`, `backups/`, `exports/`, `live_cache/` (`0700`); `research_ledger.sqlite`, `state.sqlite`, `shadow_scheduler.sqlite` plus `-wal`/`-shm` sidecars, top-level backups/exports, and `alerts.toml` (`0600`).
- Rejects symlinks (`unsafe symlink`), UID ownership conflicts (`ownership conflict`), and corrupt SQLite headers (`Refusing to initialize over existing non-intact database`). Never recurses into unrelated directories.
- Additive schema migration preserves pre-existing snapshots and registered experiments, verified with `PRAGMA integrity_check` and isolated SQLite `Connection.backup()` + restore verification (`backup_restore_verified: true`).
- Non-POSIX platforms emit documented advisory results (`platform: "non_posix_advisory"`, `advisory: "non_posix_acl_verification_required"`, zero `chmod`).

---

## 3. Observed Verification Results

All checks below ran cleanly with zero live network calls, zero genuine prospective rows committed, and zero genuine config mutations:

| Check / Command | Observed Result | Notes |
|---|---|---|
| Full Python Suite (`env -u TERM .venv/bin/python -m pytest -q`) | **805 passed** (`640.22s`) | Zero failures, zero skips across the complete codebase after final Python/test edit |
| Targeted Task 07D/08A/08B.1/08B.1.1 & CLI/Snapshot Subset | **212 passed** (`244.68s`) | `test_task08b_1_1.py` (6 tests), `test_task08b_1.py`, `test_task08a.py`, `test_task07d.py`, `test_context.py`, `test_model_features.py`, `test_model_pit_features.py`, `test_live_snapshots.py`, `test_research.py`, `test_cli_commands.py` |
| Task 08B.1.1 Suite Alone (`env -u TERM .venv/bin/python -m pytest -q tests/test_task08b_1_1.py`) | **6 passed** (`5.25s`) | Context parity, same-day/future exclusion, schema-error visibility, phase timestamps, deadline/outcome/clock-jump/concurrent-loss, and storage/CLI readiness transitions |
| Accelerated 10-Day Simulation (`ipo research scheduler verify --days 10 --json` & `simulate --days 10 --json`) | **36/36 passed (`all_passed: true`)** | `bundle_mode: "real_07d_1"`, `virtual_days_simulated: 11`, `cycles_executed: 31`, `58` forecasts, `73` eligibility entries, `internal_errors_count: 0`, `network_calls: 0`, `live_soak_complete: false` |
| GUI Server Tests (`node --test gui/server/index.test.mjs`) | **4/4 passed** (`316.41ms`) | Production GUI API contracts & GMP stripping verified |
| GUI Production Build (`npm --prefix gui run build`) | **Passed** (`140ms`) | `tsc --noEmit && vite build` clean |
| Offline Readiness (`ipo research readiness --json`) | **Passed** (`network_calls: 0`) | `ready_for_offline_simulation: true`, `ready_for_experiment_registration: false`, `ready_for_shadow_logging: false`, `ready_for_live_collection: false`, `operational_soak_complete: false`, `provider_readiness: "pending_live_verification"` |
| Storage Inspection (`ipo research storage inspect --json`) | **Passed** (`read_only: true`) | `storage_initialized: false`, `symlinks_safe: true`, `ownership_ok: true`, `permissions_ok: false` (`state.sqlite` untouched at `0o644` with `968` snapshots; `research_ledger.sqlite` and `shadow_scheduler.sqlite` absent) |
| Offline Collection & Shadow Checks (`collection health --offline --json`, `shadow status --json`, `shadow verify --json`) | **All Passed** (`verified: true`) | `network_calls: 0`, `public_cli_gui_exposure: false`, `storage_isolation_ok: true` |
| Protected SHA-256 Checksums | **All 4 Unchanged** | `models/bundle.joblib`: `eae5ac9a...d9dff190`; `data/processed/ipos.audited-v2.parquet`: `9b319ffc...b64eeacb`; `research_bundle.joblib`: `c1af636e...8ffaa740`; `bundle_manifest.json`: `ad27870a...9f0cfec` |
| Hygiene Checks (`git diff --check` & Task 08B.1.1 doc scan) | **Passed** | Zero whitespace errors; zero private home-directory paths across Task 08B.1.1 documentation |

---

## 4. Remaining Task 08B.2 Live Activation Procedure & Rollback

### Pre-Activation Operational Steps (Operator Executed in Task 08B.2)
```bash
# 1. Inspect & dry-run private storage initialization and permissions
env -u TERM .venv/bin/ipo research storage inspect --json
env -u TERM .venv/bin/ipo research storage init --dry-run --json
env -u TERM .venv/bin/ipo research storage repair-permissions --dry-run --json

# 2. Initialize research storage additively & enforce 0700/0600 permissions
env -u TERM .venv/bin/ipo research storage init --json
env -u TERM .venv/bin/ipo research storage repair-permissions --json
env -u TERM .venv/bin/ipo research readiness --json
# -> Expect ready_for_experiment_registration: true

# 3. Explicitly register DRAFT experiment from validated 07d.1-research-v1 bundle, validate, freeze & activate
# 4. Run Task 08B.2 live provider verification & begin 7-day operational soak (docs/SOAK_CHECKLIST.md)
```

### Rollback Procedure
1. **Before `ACTIVE` forecast commits:** Stop any scheduler invocations, move empty initialized `$IPO_RADAR_CONFIG/research_ledger.sqlite` / `shadow_scheduler.sqlite` aside to `$IPO_RADAR_CONFIG/backups/`, and restore `state.sqlite` permissions only if required (never delete populated snapshot history).
2. **After `ACTIVE` experiment freeze/activation:** Transition the experiment to `PAUSED` or `INVALIDATED` via `ipo research experiments pause <ID>` / `invalidate <ID>` rather than deleting immutable ledger rows; revert code changes cleanly via git while preserving private SQLite backups.

---

## 5. Task 08B.2 Readiness Decision

**Decision: READY FOR TASK 08B.2 (Authorized Activation, Live Collection & 7-Day Operational Soak).**  
All four review findings from Task 08B.1 (shared PIT market context parity, visible categorized internal diagnostics, independent generation/persistence timing + dual-point deadline enforcement, and non-destructive private storage initialization + permission repair) are verified with 805 passing tests, 36/36 passing offline simulation checks on the rebuilt `07d.1-research-v1` bundle, zero genuine ledger/storage mutations, and intact artifact checksums.
