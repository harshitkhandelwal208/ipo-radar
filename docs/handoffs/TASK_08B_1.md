# Task 08B.1 Handoff — Scheduled Shadow Inference Infrastructure & Offline Operational Simulation

**Date:** 2026-12-13  
**Scope:** Independent review fixes (Issue 1 `ACTIVE` persistence enforcement, Issue 2 structured 19-check operational readiness) plus deterministic IST/UTC market session scheduler, offline collection orchestration, stage-cutoff trigger engine, crash-safe lease recovery, shadow inference integration, redacted telemetry, 11-day accelerated synthetic simulation, and private `ipo research` operational CLI.  
**Live Collection Status:** **Not started (`live_collection_started: false`, `ready_for_live_collection: false`, `operational_soak_complete: false`)**. Zero genuine network calls executed; zero genuine prospective predictions logged; zero automatic experiment activations; zero persistent services installed.

---

## 1. Review Corrections & Architecture Summary

### Issue 1 — Persistence-Layer Experiment Activation Enforcement ([`src/ipo_radar/model/prospective.py`](../../src/ipo_radar/model/prospective.py), [`src/ipo_radar/live/forecast_ledger.py`](../../src/ipo_radar/live/forecast_ledger.py))
- Added `ExperimentNotActiveError`, `ProtocolMismatchError`, `validate_experiment_protocol_config()`, and `validate_experiment_for_forecast()`.
- `ProspectiveLedgerStore.record_shadow_prediction()` and `record_eligibility_event()` now enforce inside `BEGIN IMMEDIATE` transactions:
  - Experiment exists and SHA-256 `protocol_checksum` is valid.
  - Experiment `status == "ACTIVE"` (rejects `DRAFT`, `FROZEN`, `PAUSED`, `COMPLETED`, `INVALIDATED`, `ARCHIVED`).
  - `activated_at_utc` exists (preserved with sub-second precision) and `predicted_at_utc >= activated_at_utc`.
  - Protocol versions and schema/preprocessing hashes match frozen rules; candidate `bundle_version`, `bundle_sha256`, `ordered_feature_schema_hash`, `calibration_config_hash`, `baseline_policy_version`, `fallback_policy_version`, and `source_fingerprint` match the registered experiment.
- Read-only retrieval (`get_forecast`, `list_forecasts`, `list_eligibility_events`, `verify_integrity`, `export_aggregate_only`) works regardless of experiment status.
- Synthetic demonstrations (`ipo research demo`, `ipo research scheduler simulate`) stay strictly isolated inside `tempfile.TemporaryDirectory()`.

### Issue 2 — Structured 19-Check Operational Readiness ([`src/ipo_radar/live/readiness.py`](../../src/ipo_radar/live/readiness.py))
- Replaced single-flag `bool(bundle_ok)` readiness with 19 machine-readable checks (`id`, `name`, `status`, `ok`, `detail`, `failure_reason`, `action`) and 5 distinct readiness flags:
  - `ready_for_offline_simulation`
  - `ready_for_experiment_registration`
  - `ready_for_shadow_logging`
  - `ready_for_live_collection` (`false` in offline mode; `provider_readiness = "pending_live_verification"`)
  - `operational_soak_complete` (`false` until >= 7 consecutive days of live v2 soak complete)
- Uses read-only SQLite URI inspection (`ProspectiveLedgerStore.inspect_readonly`, `SchedulerStateStore.inspect_readonly`, `_inspect_snapshot_db_readonly`) — never creates or mutates databases and performs zero network calls.

### Task 08B.1 Core Subsystems
- **Market Session Scheduler ([`src/ipo_radar/model/scheduler.py`](../../src/ipo_radar/model/scheduler.py)):** Pure `Asia/Kolkata` calendar (`ist-exchange-calendar-2026-v1`), UTC cutoff resolution, injectable clock, handling upcoming, opening, intermediate, final, extended (>3 day), shortened (1–2 day), holiday/weekend, rescheduled, withdrawn, cancelled, missing, and conflicting schedules, plus idle/holiday poll avoidance (`should_poll_providers`).
- **Collection Orchestration ([`src/ipo_radar/live/collection.py`](../../src/ipo_radar/live/collection.py)):** `CollectionOrchestrator` (`08b.1-collection-v1`) with `SyntheticDataProvider`, `ReplayDataProvider`, and guarded `HttpLiveProvider` (`allow_live_network=False`), per-provider minimum interval & HTTP 429 `Retry-After` cooldown, bounded exponential retries, timeout tracking, singleflight duplicate request coalescing, atomic cache replacement (`os.replace`), partial/complete outage coverage recording, and append-only `snapshots.record(...)`.
- **Stage-Cutoff Trigger Engine & Telemetry ([`src/ipo_radar/live/shadow_scheduler.py`](../../src/ipo_radar/live/shadow_scheduler.py), [`src/ipo_radar/config.py`](../../src/ipo_radar/config.py)):** Isolated `$IPO_RADAR_CONFIG/shadow_scheduler.sqlite` (`0o600`, WAL) providing crash-recoverable TTL window leases, `recover()`, `ExperimentClosingStoreAdapter` (experiment-scoped `pre_listing` reuse), `07d.1-research-v1` inference + causal `B1`/`B2` resolution, stale/outage/missed-window abstention without backfill, and redacted operational telemetry.
- **Accelerated Offline Simulator ([`src/ipo_radar/live/simulation.py`](../../src/ipo_radar/live/simulation.py)):** Controllable `VirtualClock` simulating 11 virtual market days (`2026-12-07` to `2026-12-23`, 31 cycles) in an isolated temp directory covering all 20 required scenarios with 24 automated verification assertions.
- **Private Operational CLI ([`src/ipo_radar/cli/commands/research.py`](../../src/ipo_radar/cli/commands/research.py)):** Added `ipo research scheduler status|plan|simulate|verify`, `ipo research collection health --offline`, and `ipo research shadow status|verify`; updated `ipo research readiness` and `ipo research demo`.

---

## 2. Files Added & Modified

| Path | Change | Purpose |
|---|---|---|
| `src/ipo_radar/config.py` | Modified | Added isolated `SCHEDULER_DB` constant |
| `src/ipo_radar/model/prospective.py` | Modified | Added `ExperimentNotActiveError`, `ProtocolMismatchError`, `validate_experiment_protocol_config`, `validate_experiment_for_forecast` |
| `src/ipo_radar/model/scheduler.py` | Added | Pure IST/UTC `MarketCalendar`, `resolve_ipo_schedule`, `should_poll_providers` |
| `src/ipo_radar/live/forecast_ledger.py` | Modified | Persistence-layer `ACTIVE`/activation/protocol/bundle enforcement, read-only listing & `inspect_readonly` |
| `src/ipo_radar/live/collection.py` | Added | `CollectionOrchestrator`, rate limiter, retries/429/timeout, singleflight coalescing, atomic cache & outages |
| `src/ipo_radar/live/shadow_scheduler.py` | Added | `SchedulerStateStore` (leases/recovery/telemetry), `ExperimentClosingStoreAdapter`, `ShadowScheduler` |
| `src/ipo_radar/live/readiness.py` | Added | 19-check structured offline operational readiness engine |
| `src/ipo_radar/live/simulation.py` | Added | Accelerated >=10-day synthetic market simulator & 24-check verifier |
| `src/ipo_radar/cli/commands/research.py` | Modified | Updated `readiness`/`demo`; added `scheduler`, `collection`, and `shadow` CLI groups |
| `tests/test_task08a.py` | Modified | Updated Task 08A fixture experiments to activate before insertion & assert bundle mismatch rejection |
| `tests/test_task08b_1.py` | Added | Comprehensive Task 08B.1 regression suite (7 multi-scenario test functions, including concurrent pause race) |
| `docs/SHADOW_SCHEDULER.md` | Added | Scheduler architecture, calendar config, trigger semantics, recovery & CLI docs |
| `docs/COLLECTION_ORCHESTRATION.md` | Added | Provider abstraction, rate limits, retries, coalescing & outage docs |
| `docs/SHADOW_INFERENCE_PIPELINE.md` | Added | `07d.1-research-v1` integration, activation enforcement, isolation & telemetry docs |
| `docs/OFFLINE_MARKET_SIMULATION.md` | Added | 20-scenario simulation framework & expected outcomes docs |
| `docs/OPERATIONAL_READINESS.md` | Added | 19-check readiness matrix & Task 08B.2 activation prerequisites |
| `docs/EXPERIMENT_REGISTRY.md` | Modified | Documented persistence-layer `ACTIVE` enforcement & new CLI commands |
| `docs/SOAK_CHECKLIST.md` | Modified | Added Task 08B.1 readiness & simulation pre-soak check |
| `docs/handoffs/TASK_08B_1.md` | Added | Task 08B.1 verification evidence, simulation results & readiness limitations |

---

## 3. Observed Verification Results

All checks below ran after the final code edit:

| Check / Command | Observed Result | Notes |
|---|---|---|
| Full Python Suite (`env -u TERM .venv/bin/python -m pytest -q`) | **799 passed** (`591.47s`) | Zero failures, zero skips (includes `test_task08b_1.py`, `test_task08a.py`, `test_task07d.py`, `test_model_pit_features.py`, `test_model_baselines.py`, `test_live_*.py`, `test_backend_hardening.py`, `test_research.py`, `test_cli_commands.py`) |
| GUI Server Tests (`node --test gui/server/index.test.mjs`) | **4/4 passed** (`268.2ms`) | Unchanged production CLI/GUI contracts verified |
| GUI Production Build (`npm --prefix gui run build`) | **Passed** (`119ms`) | `tsc --noEmit && vite build` clean |
| `ipo research readiness --json` | **Passed** (`network_calls: 0`) | `ready_for_offline_simulation: true`, `ready_for_experiment_registration: false`, `ready_for_shadow_logging: false`, `ready_for_live_collection: false`, `operational_soak_complete: false` |
| `ipo research scheduler simulate --days 10 --json` | **24/24 verified (`all_passed: true`)** | Real `07d.1-research-v1` bundle (`bundle_mode: "real_07d_1"`), `11` virtual days (`2026-12-07`..`2026-12-23`), `31` cycles, `58` forecasts, `73` eligibility records, `572` accepted obs, `28` duplicate triggers deduped, `3` SQLite lock retries (`0` lock failures), `0` network calls, `live_soak_complete: false` |
| `ipo research collection health --offline --json` | **Passed** (`network_calls: 0`) | `offline_only: true`, `provider_readiness: "pending_live_verification"`, `nse`/`chittorgarh` `min_interval_s: 1.0` |
| `ipo research shadow status --json` & `verify --json` | **Passed** (`verified: true`) | `public_cli_gui_exposure: false`, `storage_isolation_ok: true`, `bundle_contract_ok: true`, `ledger_integrity_ok: true` |
| `ipo research demo --json` | **Passed** | `integrity_verified: true`, `closing_committed: true`, `pre_listing_reused_from_prediction_id: true`, `backup_bytes: 86016` |
| Protected Checksums (`models/bundle.joblib`, `ipos.audited-v2.parquet`, `research_bundle.joblib`, `bundle_manifest.json`) | **All 4 Unchanged** | Exact SHA-256 parity confirmed |
| Doc Leak Scan (`/home/` across Task 08B.1 docs) & `git diff --check` | **Passed** | Zero private home paths in Task 08B.1 docs; clean whitespace diff |

### Simulated Coverage Breakdown (`SIM_EXP_08B1`, `real_07d_1` Bundle, Virtual Only)
- **`IN_MAIN` `close`:** `universe_denominator=11`, `direct_ml_count=7` (`63.64%`), `abstention_or_ineligible_count=4` (`1 incompatible_bundle`, `2 missed_prediction_window`, `1 source_outage`), `pre_listing` `reused_pre_listing_count=8` (`universe_denominator=0`).
- **`IN_SME` `close`:** `universe_denominator=4`, `direct_ml_count=3` (`75.0%`), `fallback_inclusive_count=4` (`100.0%`, including `1` `B2` fallback on `SYNTH_SME_NOSUB` and `ml_candidate` on genuine `0.0x` `SYNTH_SME_ZERO`).

---

## 4. Current Local Readiness Limitations (Observed on Machine)

Running `ipo research readiness --json` on the local workspace reports the following pending/failing operational items before Task 08B.2 live activation:
1. **`private_storage_permissions` (`fail`):** `$IPO_RADAR_CONFIG/state.sqlite` currently has permissions `0o644` (action: `chmod 600 ~/.config/ipo-radar/state.sqlite`).
2. **`research_db_available` / `research_db_integrity` (`pending`):** `$IPO_RADAR_CONFIG/research_ledger.sqlite` is intentionally not initialized yet.
3. **`experiment_registered` / `experiment_frozen` / `experiment_activated` / `candidate_fingerprint_match` (`pending`):** Zero prospective experiments registered or activated yet.
4. **`provider_readiness` (`pending_live_verification`) & `operational_soak_complete` (`false`):** Live feeds have not been verified against live exchange endpoints and the 7-day operational soak has not begun.

---

## 5. Task 08B.2 Readiness Decision

**Status: READY FOR TASK 08B.2 (Authorized Activation, Live Collection & 7-Day Operational Soak) upon operator completion of pre-soak prerequisites.**  
All Task 08B.1 offline scheduling, activation enforcement, 19-check readiness reporting, collection orchestration, crash recovery, shadow inference, telemetry, CLI tooling, and 11-day simulation verification gates pass cleanly with zero live network calls or genuine ledger mutations.
