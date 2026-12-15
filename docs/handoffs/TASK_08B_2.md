# Task 08B.2 Handoff — Live Provider Verification, Experiment Lifecycle Management, Runtime Coordination & Seven-Day Operational Soak Infrastructure

> **Operational Status (`2026-12-13`):**
> - **ENGINEERING COMPLETE**
> - **LIVE ACTIVATION PENDING**
> - **OPERATIONAL SOAK PENDING**
> - **LIVE COLLECTION ACTIVE:** `false` (explicitly withheld in Mode A — Preparation Only)
> - **OPERATIONAL SOAK VERIFIED:** `false` (no genuine soak run started)

---

## 1. Executive Summary

Task 08B.2 preparation (**Mode A**) is complete and verified against the complete repository test suite, isolated fault-injection suite, 10-day accelerated offline market simulation (`07d.1-research-v1` research bundle), GUI test/build pipeline, and protected artifact checksum checks.

**No genuine live activation actions were executed:**
- Genuine private storage (`~/.config/ipo-radar/`) remains unmodified (`state.sqlite` at `0o644` with `968` snapshots preserved; `research_ledger.sqlite` and `shadow_scheduler.sqlite` uninitialized).
- Zero live provider HTTP calls were executed (`network_calls = 0`).
- Zero genuine prospective experiments were created or activated.
- Zero systemd user services were installed, enabled, or started.
- Production serving (`models/bundle.joblib`, `ipo live`, `ipo show`, and `gui/`) remains completely isolated from private research state and predictions.

---

## 2. Implemented Functionality

### 2.1 Experiment Lifecycle CLI & Registry Guards (`src/ipo_radar/live/forecast_ledger.py`, `src/ipo_radar/cli/commands/research.py`)
- Exposed complete experiment lifecycle CLI under `ipo research experiments`:
  - `create`, `freeze <ID>`, `activate <ID>`, `pause <ID>`, `resume <ID>`, `invalidate <ID>`, `complete <ID>`, `archive <ID>`
  - `list`, `show`, `validate` (existing read-only commands retained)
- Added strict guards inside `ProspectiveLedgerStore` & CLI:
  - `--dry-run` and `--json` support across mutating lifecycle commands (`preview_create_experiment_readonly`, `preview_lifecycle_transition_readonly` perform zero SQLite writes or file creation).
  - Precondition enforcement via `_check_lifecycle_preconditions`: blocks duplicate `ACTIVE` experiments, bundle hash/contract mismatches, missing candidate/source/dataset fingerprints (`require_fingerprints=True`), invalid state transitions, modification of frozen protocol criteria, and `INVALIDATED` transitions without a documented `--reason`.
  - Pause/resume accountability (`pause_accountability_summary`): tracks missed eligible cutoffs occurring while paused (`paused_during_prediction_window` flag in `ShadowScheduler`) so pausing cannot silently remove unfavorable IPO observations from eligible denominators.
  - Full append-only audit trail (`experiment_audit_events`, including `EXPERIMENT_RESUMED`).

### 2.2 WAL-Consistent Multi-DB Backup & Restore (`src/ipo_radar/live/backup.py`, `src/ipo_radar/cli/commands/research.py`)
- Added `ipo research storage backup [--dry-run] [--json]` and `ipo research storage verify-restore [--backup-id ...] [--json]`:
  - Uses online `sqlite3.Connection.backup()` inside read-only/WAL-safe transactions across `state.sqlite`, `research_ledger.sqlite`, and `shadow_scheduler.sqlite` rather than unsafe raw file copies.
  - Creates private timestamped backup bundles with POSIX `0o700` directory and `0o600` file permissions plus SHA-256 manifest verification.
  - `verify_backup_restore` restores into an isolated `tempfile.TemporaryDirectory`, validates `PRAGMA integrity_check`, research checksum integrity, snapshot counts, and experiment identities without touching genuine user storage.

### 2.3 Authorized Live Provider Verification (`src/ipo_radar/live/provider_verify.py`, `src/ipo_radar/cli/commands/research.py`)
- Added `ipo research collection verify-live [--dry-run] [--json]` with strict 9-state classification:
  - `healthy`, `healthy_no_active_ipos`, `incomplete_response`, `stale_data`, `unsupported_schema`, `rate_limited`, `temporarily_unavailable`, `not_authorized`, `verification_pending`.
- Preserves authorized access policies only (`_http.MIN_INTERVAL_S`, cookie warm-up on public endpoints, zero bypass logic).
- Correctly treats an empty active IPO calendar (`healthy_no_active_ipos`) as healthy rather than a parser failure, and flags missing close dates on active issues as `incomplete_response`.
- Writes expiring (`ttl_hours = 24.0` default), atomic POSIX `0o600` private evidence (`provider_verification.json`) inside `$IPO_RADAR_CONFIG/live-cache/`.
- Added strictly read-only `read_provider_verification_readonly` consumed by `readiness.py` (`network_calls = 0`).

### 2.4 Market Index Freshness & Exchange Calendar Extensions (`src/ipo_radar/data/context.py`, `src/ipo_radar/model/cutoffs.py`, `src/ipo_radar/model/scheduler.py`)
- Added private live index caching (`live_index_cache.json`, `load_live_index_cache`, `save_live_index_cache`, `fetch_nse_live_index_points`, `load_indices_with_private_cache`) and `inspect_market_index_readiness`:
  - Refuses to misrepresent outdated historical `indices.parquet` as current live market context (`status = "stale_market_data"`, missing-context policy `"enforce_nan_with_market_context_stale_or_missing_indicator"`).
  - Separately detects insufficient consecutive 20d/60d trading history (`status = "insufficient_market_history"`).
- Extended `cutoffs.py` & `scheduler.py` (`CALENDAR_CONFIG_VERSION`, `evaluate_market_day_context`) with `special_trading_days` support while preserving IST session rules and point-in-time boundaries.

### 2.5 Persistent Seven-Day Operational Soak Tracker (`src/ipo_radar/live/soak.py`, `src/ipo_radar/live/shadow_scheduler.py`, `src/ipo_radar/cli/commands/research.py`)
- Upgraded `shadow_scheduler.sqlite` schema to v2 (`SCHEDULER_SCHEMA_VERSION = 2`) with additive `scheduler_soak_runs`, `scheduler_soak_heartbeats`, and `scheduler_soak_downtime_gaps` tables.
- Implemented `SoakTracker` & read-only `evaluate_soak_readonly` exposed via `ipo research soak {start|status|verify|report|stop}`:
  - Strictly enforces `clock_provenance == "wall_clock"` and rejects `simulated`, `accelerated`, `virtual`, `synthetic`, `offline_simulation`, and `fault_injection`.
  - Records machine sleep / disconnect gaps (`> 90 minutes` without heartbeat) and backwards clock jumps as explicit downtime events (`downtime_gap_ratio` checked against threshold `0.25`).
  - Requires BOTH `>= 7.0` real elapsed wall-clock days AND `>= 1` genuine live IPO bidding session (`qualifying_live_bidding_sessions >= 1`), verified snapshot persistence (`COALESCE(observed_at_utc, taken_at)` query in `_inspect_snapshots_since`), clean ledger checksums, zero lock failures, and zero internal errors before `verify` promotes `soak_status` to `"verified"`.

### 2.6 Live Scheduler Runtime Coordination, Observability & Fault Injection (`src/ipo_radar/live/runtime.py`, `src/ipo_radar/live/readiness.py`, `src/ipo_radar/cli/commands/research.py`)
- Implemented live runtime CLI commands:
  - `ipo research scheduler run-once [--live] [--experiment-id ...]`
  - `ipo research scheduler run [--live] [--experiment-id ...] [--poll-interval ...]`
  - `ipo research scheduler stop [--json]`
  - `ipo research scheduler fault-inject [--json]`
  - `ipo research scheduler service-template [--output ...]`
- Features:
  - Non-blocking `fcntl.flock` single-instance lock (`shadow_scheduler.pid.lock`) + `SIGINT`/`SIGTERM`/stop-file graceful shutdown (`_GracefulStopController`, `request_runtime_stop`).
  - Redacted 20-field operational observability dashboard (`build_operational_status`, backing `scheduler status --json`) with experiment, scheduler, provider, index freshness, forecast breakdown, lock/duplicate counters, ledger integrity, and soak metrics.
  - Non-root systemd user-service unit generator with configurable `$REPO_DIR`, `$VENV_BIN`, `$IPO_RADAR_CONFIG` placeholders (`render_scheduler_systemd_service`, never auto-installed).
  - Isolated 13-scenario fault-injection harness (`run_fault_injection_suite`) operating exclusively in temporary directories with zero live network access.
- Extended `readiness.py` with checks #20–#22 (`live_provider_verified`, `market_index_freshness`, `operational_soak_verified`), keeping offline readiness network-free (`network_calls = 0`).

### 2.7 Documentation Updates
- Created:
  - [`docs/LIVE_ACTIVATION.md`](../LIVE_ACTIVATION.md)
  - [`docs/LIVE_PROVIDER_VERIFICATION.md`](../LIVE_PROVIDER_VERIFICATION.md)
  - [`docs/SCHEDULER_OPERATIONS.md`](../SCHEDULER_OPERATIONS.md)
  - [`docs/OPERATIONAL_SOAK.md`](../OPERATIONAL_SOAK.md)
  - [`docs/DISASTER_RECOVERY.md`](../DISASTER_RECOVERY.md)
  - [`docs/handoffs/TASK_08B_2.md`](TASK_08B_2.md)
- Updated:
  - [`docs/OPERATIONAL_READINESS.md`](../OPERATIONAL_READINESS.md)
  - [`docs/PRIVATE_STORAGE.md`](../PRIVATE_STORAGE.md)
  - [`docs/SOAK_CHECKLIST.md`](../SOAK_CHECKLIST.md)
  - [`docs/COVERAGE_LEDGER.md`](../COVERAGE_LEDGER.md)

---

## 3. Files Changed (`git status --short` Observed)

**Modified (`11` tracked files):**
- `docs/COVERAGE_LEDGER.md`
- `docs/OPERATIONAL_READINESS.md`
- `docs/PRIVATE_STORAGE.md`
- `docs/SOAK_CHECKLIST.md`
- `src/ipo_radar/cli/commands/research.py`
- `src/ipo_radar/data/context.py`
- `src/ipo_radar/live/forecast_ledger.py`
- `src/ipo_radar/live/readiness.py`
- `src/ipo_radar/live/shadow_scheduler.py`
- `src/ipo_radar/model/cutoffs.py`
- `src/ipo_radar/model/scheduler.py`

**Created (`11` untracked files):**
- `src/ipo_radar/live/backup.py`
- `src/ipo_radar/live/provider_verify.py`
- `src/ipo_radar/live/runtime.py`
- `src/ipo_radar/live/soak.py`
- `tests/test_task08b_2.py`
- `docs/DISASTER_RECOVERY.md`
- `docs/LIVE_ACTIVATION.md`
- `docs/LIVE_PROVIDER_VERIFICATION.md`
- `docs/OPERATIONAL_SOAK.md`
- `docs/SCHEDULER_OPERATIONS.md`
- `docs/handoffs/TASK_08B_2.md`

---

## 4. Verification Results (Executed After Final Python Edit)

| Check / Command | Outcome | Key Observed Evidence |
|---|---|---|
| Full Python test suite (`env -u TERM .venv/bin/python -m pytest -q --tb=short`) | **PASSED** (`813/813`) | `813 passed in 753.72s (0:12:33)` across all unit, Task 07D/07D.1, Task 08A, Task 08B.1, Task 08B.1.1, Task 08B.2 (`8/8` tests), provider, snapshot, temporal PIT, and CLI tests (`0` failures, `0` skipped) |
| Fault-injection suite (`.venv/bin/ipo research scheduler fault-inject --json`) | **PASSED** (`13/13`) | `isolated_synthetic_only: true`, `network_calls: 0`, `all_passed: true` (`13/13` scenarios: provider outages, 429, malformed schema, stale market data, missing sub, DB lock contention, interrupted txn, restart, corrupt cache, bundle mismatch, clock adjustment, concurrent startup) |
| Accelerated 10-day simulation (`.venv/bin/ipo research scheduler verify --days 10 --json`) | **PASSED** (`36/36`) | `synthetic_simulation_only: true`, `network_calls: 0`, `live_soak_complete: false`, `virtual_days_simulated: 11`, `bundle_mode: "real_07d_1"`, `integrity.verified: true` (`prospective_forecasts: 58`, `eligibility_records: 73`, `baseline_provenance_records: 58`, `audit_events: 79`) |
| GUI server tests (`node --test gui/server/index.test.mjs`) | **PASSED** (`4/4`) | All 4 isolation & CLI bridge tests passed (`fail: 0`, `skipped: 0`, `494.64ms`) |
| GUI production build (`npm --prefix gui run build`) | **PASSED** | `tsc --noEmit && vite build` transformed 31 modules cleanly in `152ms` |
| Whitespace / patch hygiene (`git diff --check`) | **PASSED** (`GIT_DIFF_CHECK_OK`) | Clean exit code `0`, zero trailing whitespace or EOF blank-line issues |
| Private storage read-only check (`.venv/bin/ipo research storage inspect --json`) | **VERIFIED UNTOUCHED** | `network_calls: 0`, `storage_initialized: false`, `state.sqlite` at `0o644` preserving `968` snapshots, `research_ledger.sqlite` & `shadow_scheduler.sqlite` not yet initialized |
| Offline readiness check (`.venv/bin/ipo research readiness --json`) | **VERIFIED** | `network_calls: 0`, `ready_for_offline_simulation: true`, `ready_for_experiment_registration: false`, `ready_for_shadow_logging: false`, `ready_for_live_collection: false`, `operational_soak_complete: false`, `provider_readiness: "pending_live_verification"` |
| Documentation path leak scan | **PASSED** (`DOC_SCAN_CLEAN`) | Zero private filesystem `/home/` paths in Task 08B.2 documentation |

---

## 5. Protected Checksum Verification (`sha256sum`)

| Artifact | Verified SHA-256 | Match Expected |
|---|---|---|
| Production bundle (`models/bundle.joblib`) | `eae5ac9a311c458200041c50577425530035f9b0ec5d58dd2f40d549d9dff190` | **EXACT MATCH** |
| Audited historical dataset (`data/processed/ipos.audited-v2.parquet`) | `9b319ffcd14c80ccc93b6903f5765f432bc0f545e13f0f0c4a2c02b8b64eeacb` | **EXACT MATCH** |
| Research bundle (`research_bundle.joblib`) | `c1af636ea4de11838c3716c5e072e8de9d23d883262f541786dec2b98ffaa740` | **EXACT MATCH** |
| Research manifest (`bundle_manifest.json`) | `ad27870af031c8b09ee288fbdab60256aa65491bb2820df726c87ca9d9f0cfec` | **EXACT MATCH** |

---

## 6. Sub-System Readiness Summary

| Dimension | Current State | Evidence / Remaining Pre-Condition |
|---|---|---|
| **Storage Initialization Readiness** | Ready (`LIVE ACTIVATION PENDING`) | Additive `storage init` + `repair-permissions` + WAL-safe `backup` / `verify-restore` implemented & tested on isolated DBs; genuine `~/.config/ipo-radar/` untouched (`state.sqlite` `0o644`, `968` snapshots intact, research/scheduler DBs uninitialized). |
| **Provider Verification Readiness** | Ready (`verification_pending`) | 9-state `collection verify-live` & expiring `0o600` evidence writer implemented and tested via `MockTransport`; `network_calls = 0` so far, awaiting live authorized verification. |
| **Experiment Activation Readiness** | Ready (`no experiment registered`) | Full lifecycle CLI (`create`, `freeze`, `activate`, `pause`, `resume`, `invalidate`, `complete`, `archive`) implemented with bundle/fingerprint/transition guards. |
| **Scheduler Readiness** | Ready (`offline ready`) | Single-instance `flock`, crash recovery, 20-field status dashboard, graceful stop, 13/13 fault-injection scenarios & 36/36 simulation checks verified; foreground/systemd execution awaiting operator activation. |
| **Genuine Soak Status** | `not_started` (`OPERATIONAL SOAK PENDING`) | Persistent `SoakTracker` implemented (`>= 7.0` real days + `>= 1` genuine live IPO bidding session + continuity/downtime ratio gates); zero genuine soak hours elapsed. |

---

## 7. Remaining Operator Actions (Explicit Live Activation Commands)

When ready to authorize Mode B (genuine private storage initialization, live network provider verification, experiment activation, and 7-day operational soak), review [`docs/LIVE_ACTIVATION.md`](../LIVE_ACTIVATION.md) and run:

```bash
export PATH="$PWD/.venv/bin:$PATH"

# 1. Pre-flight read-only & dry-run check
ipo research storage inspect --json
ipo research storage init --dry-run --json
ipo research storage repair-permissions --dry-run --json

# 2. Initialize private storage, enforce 0700/0600 POSIX permissions, and verify SQLite backup
ipo research storage init --json
ipo research storage repair-permissions --json
ipo research storage backup --json
ipo research storage verify-restore --json

# 3. Execute authorized live provider verification (NSE, Chittorgarh, NSE Indices)
ipo research collection verify-live --json

# 4. Create, freeze, and activate the prospective research experiment (bundle 07d.1-research-v1)
ipo research experiments create --experiment-id EXP_08B2_PRIMARY --json
ipo research experiments freeze EXP_08B2_PRIMARY --json
ipo research experiments activate EXP_08B2_PRIMARY --reason "Authorized Task 08B.2 live shadow start" --json

# 5. Re-check readiness gate (ready_for_live_collection=true, operational_soak_complete=false)
ipo research readiness --json

# 6. Start persistent 7-day operational soak and execute first live scheduler cycle
ipo research soak start --experiment-id EXP_08B2_PRIMARY --notes "Initial 7-day operational soak" --json
ipo research scheduler run-once --live --force-poll --experiment-id EXP_08B2_PRIMARY --json

# 7. Monitor soak progress & operational telemetry continuously
ipo research scheduler status --experiment-id EXP_08B2_PRIMARY --json
ipo research soak status --json
```

Task 08C (actual listing outcome reconciliation) must NOT begin until the genuine 7-day operational soak (`ipo research soak verify --json`) completes cleanly with `soak_status == "verified"`.
