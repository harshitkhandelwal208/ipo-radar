# Live Activation & Operator Runbook (`LIVE_ACTIVATION.md`)

> **Status (`2026-12-14`):** **ENGINEERING & OFFLINE PREFLIGHT COMPLETE — LIVE ACTIVATION PENDING.**  
> All Task 08A–08F offline preparation, monitoring, governance, and preflight checks are implemented. Nothing in this runbook activates automatically; every mutating or live-network step requires explicit operator execution and result inspection before advancing.

---

## 1. Operational Boundaries & Pre-Conditions

1. **Production Model Isolation:** Public serving (`models/bundle.joblib`, `ipo live`, `ipo show`, `gui/` server/UI) remains strictly isolated from private research storage, monitoring, and governance dispositions.
2. **Research Bundle Contract:** Anchored to validated frozen bundle Contract `07d.1-research-v1` under `$IPO_RADAR_CONFIG/experiments/task07d/research_bundle` (primary: `IN_MAIN` closing LightGBM vs causal `B1`; secondary: `IN_SME` CatBoost with causal `B2` fallback).
3. **Private Storage Location:** Operational state resides under `$IPO_RADAR_CONFIG` (default `~/.config/ipo-radar`, overridable via `IPO_RADAR_CONFIG` or `--config-dir`). Never commit `.sqlite`, `.sqlite-wal`, `.sqlite-shm`, `.parquet`, `.joblib`, exports, or tokens into Git.
4. **Preserve Legacy Snapshots:** Existing `state.sqlite` preserves `968` v1 snapshots across additive migration (`timestamp_provenance = 'legacy_unknown'`).
5. **Operational Readiness vs Model Performance:** Passing preflight (`ready_for_operator_activation: true`) and completing the 7-day soak (`operational_soak_complete: true`) verify operational continuity only. Neither establishes predictive accuracy, sufficiency for performance claims (`evidence_sufficient_for_performance_claims: false`), or model promotion (`promotion_decision: "none"`).

---

## 2. Mode A — Offline Preflight & Zero-Mutation Previews

Run Mode A first. Every command below declares `network_calls: 0` (where applicable) and performs **zero writes** to `$IPO_RADAR_CONFIG`:

```bash
export PATH="$PWD/.venv/bin:$PATH"

# 1. Authoritative offline activation preflight (inspect blockers, permissions, backup metadata, governance)
ipo research readiness --json

# 2. Read-only private storage & baseline monitoring verification
ipo research storage inspect --json
ipo research monitor status --json
ipo research monitor review --json   # Expect exit 2 (unavailable) when research_ledger.sqlite is absent

# 3. Zero-mutation dry-run previews for planned Mode B actions
ipo research storage init --dry-run --json
ipo research storage repair-permissions --dry-run --json
ipo research storage backup --dry-run --json
ipo research collection verify-live --dry-run --json
ipo research experiments create --experiment-id EXP_08B2_PRIMARY --dry-run --json
ipo research soak start --experiment-id EXP_08B2_PRIMARY --dry-run --json

# 4. Isolated offline scheduler invariants & 13-scenario fault injection (temporary directories only)
ipo research scheduler verify --days 10 --json
ipo research scheduler fault-inject --json
```

Inspect `ipo research readiness --json` before proceeding to Mode B:
- Expected initial blockers before Mode B: `missing_research_ledger`, `missing_scheduler_db`, `private_storage_permissions_noncompliant` (for example `state.sqlite` at `0o644` and `live-cache` at `0o755`), `missing_provider_verification`, `no_registered_experiment`.
- `preflight.next_operator_action.command` identifies the exact next safe step.

---

## 3. Mode B — Numbered Operator Activation Sequence

Execute steps **in strict numerical order**. Do **not** continue past a step until you have inspected its JSON output and confirmed all expected fields match. Stop immediately if any stop condition is triggered.

### Step 1: Initialize Private Storage, Harden Permissions (`0700`/`0600`), Back Up & Verify Restore

| Action | Mutates Private Storage? | Network Calls | Command |
|---|---|---|---|
| 1a. Initialize additive v2 DBs & `0700`/`0600` new targets | **Yes** | `0` | `ipo research storage init --json` |
| 1b. Harden permissions on pre-existing dirs/DBs/sidecars/cache | **Yes** (POSIX `chmod` only) | `0` | `ipo research storage repair-permissions --json` |
| 1c. Create WAL-consistent multi-DB SQLite backup bundle | **Yes** (writes `backups/bundle-*`) | `0` | `ipo research storage backup --json` |
| 1d. Verify latest backup in an isolated `TemporaryDirectory` | **No** (`mutated_live_storage: false`) | `0` | `ipo research storage verify-restore --json` |

**Inspect before continuing:**
- Step 1a: `after.storage_initialized == true`, `after.scheduler_db_initialized == true`, `backup_restore_verified == true`, and `state_db.counts.snapshots >= 968`.
- Step 1b: `after.permissions_ok == true`, `after.symlinks_safe == true`, `after.ownership_ok == true`, `after.issues == []`.
- Step 1c: `databases` contains `state_db`, `research_db`, and `scheduler_db` with SHA-256 digests and preserved row counts.
- Step 1d: `verified == true`, `isolated_temp_restore == true`, `mutated_live_storage == false`, `errors == []`.

**Stop conditions:**
- Any symlink refusal (`unsafe_symlink`), foreign UID ownership mismatch (`ownership conflict`), `StorageSafetyError`, or decreased snapshot/experiment counts -> **STOP**. Do not delete databases; follow Section 5 recovery.
- Step 1d returns `verified: false` or non-empty `errors` -> **STOP**. Do not proceed to live network verification without a verified restore bundle.

---

### Step 2: Authorized Live Provider Verification

- **Purpose:** Verify live connectivity, parser compatibility, canonical IDs, segments, schedules, fresh timestamps across NSE, Chittorgarh, and NSE `/api/allIndices`, and write `$IPO_RADAR_CONFIG/live-cache/provider_verification.json` (`0600`, TTL `24.0h`) + `live_indices.json`.
- **Mutates storage:** **Yes** (writes private `live-cache/` JSON files).
- **Network calls:** **Yes** (live HTTP probes to authorized endpoints).

```bash
ipo research collection verify-live --json
```

**Inspect before continuing:**
- Expect exit `0`, `verified == true`, and `status` in `{"healthy", "healthy_no_active_ipos"}`.
- Check `providers.nse.status` and `providers.chittorgarh.status`, `index_live_sync.ok`, and `warnings` (`market_index_history_stale_or_insufficient_for_full_rolling_context` is expected until 20–60 trading days of live closes accumulate).
- Follow up offline with `ipo research storage repair-permissions --json` only if needed (writer already enforces `0700`/`0600`) and check `ipo research readiness --json`: `missing_provider_verification` should now be cleared.

**Stop conditions:**
- Exit `1` or `status` in `{"not_authorized", "rate_limited", "unsupported_schema", "incomplete_response", "stale_data", "temporarily_unavailable", "verification_pending"}` -> **STOP**. Inspect per-provider error fields and consult [`LIVE_PROVIDER_VERIFICATION.md`](LIVE_PROVIDER_VERIFICATION.md) and Section 5.

---

### Step 3: Create, Validate, Freeze, and Explicitly Activate the Experiment

- **Purpose:** Preregister the immutable prospective validation protocol (`08a-prospective-v1`) anchored to the `07d.1-research-v1` bundle and `data/processed/ipos.audited-v2.parquet`, freeze protocol fields, and transition to `ACTIVE`.
- **Mutates storage:** **Yes** (`3a`, `3c`, `3d` mutate `research_ledger.sqlite`; `3b` is read-only).
- **Network calls:** `0`.

```bash
# 3a. Register DRAFT experiment (record the returned experiment_id)
ipo research experiments create --experiment-id EXP_08B2_PRIMARY --json

# 3b. Read-only protocol checksum and bundle compatibility check
ipo research experiments validate EXP_08B2_PRIMARY --json

# 3c. Freeze protocol criteria (DRAFT -> FROZEN)
ipo research experiments freeze EXP_08B2_PRIMARY --reason "Freeze Task 08B.2 protocol criteria" --json

# 3d. Preview activation preconditions, then activate explicitly (FROZEN -> ACTIVE)
ipo research experiments activate EXP_08B2_PRIMARY --dry-run --json
ipo research experiments activate EXP_08B2_PRIMARY --reason "Authorized operator start of prospective shadow collection" --json
```

Note: `ipo research experiments show EXP_08B2_PRIMARY --json` and `list --json` are read-only and accept `--db PATH` (rather than `--config-dir`).

**Inspect before continuing:**
- Step 3a: `created == true`, `experiment.status == "DRAFT"`.
- Step 3b: exit `0`, `valid == true`, `errors == []`.
- Step 3c: `experiment.status == "FROZEN"`.
- Step 3d: dry-run `would_succeed == true`; live activation `experiment.status == "ACTIVE"` with non-null `activated_at_utc` matching `bundle_sha256` and `dataset_sha256`.

**Stop conditions:**
- `valid == false`, fingerprint mismatch, unexpected `MULTIPLE_ACTIVE` conflict, or `would_succeed == false` -> **STOP**. Do not pass `--allow-concurrent-active` unless explicitly running an authorized parallel protocol.

---

### Step 4: Final Offline Preflight Gate (Mandatory Before Live Cycle)

- **Purpose:** Verify all 23 offline readiness checks pass for activation without making network calls or mutating storage.
- **Mutates storage:** `0` (`read_only`).
- **Network calls:** `0`.

```bash
ipo research readiness --experiment-id EXP_08B2_PRIMARY --strict --json
```

**Inspect before continuing:**
- Exit code MUST be `0`.
- `ready_for_offline_simulation == true`
- `ready_for_experiment_registration == true`
- `ready_for_shadow_logging == true`
- `ready_for_live_collection == true`
- `preflight.ready_for_operator_activation == true` and `preflight.blocker_reason_codes == []`
- `operational_soak_complete == false` and `monitoring_governance.promotion_decision == "none"`
- Confirm `experiment.experiment_id == "EXP_08B2_PRIMARY"` and `research_bundle.bundle_version` matches `07d.1-research-v1`.

**Stop conditions:**
- Exit `2` or any non-empty `preflight.blocker_reason_codes` -> **STOP** and resolve the reported `preflight.next_operator_action` before starting the soak or scheduler.

---

### Step 5: Start 7-Day Operational Soak & Execute First Live Scheduler Cycle

- **Purpose:** Register a `wall_clock` soak run in `shadow_scheduler.sqlite` (`soak start`), execute one coordinated live recovery + collection + cutoff cycle (`run-once --live`), and inspect operational/soak telemetry.
- **Mutates storage:** **Yes** (`soak start` writes `scheduler_soak_runs`; `scheduler run-once --live` updates `state.sqlite`, `shadow_scheduler.sqlite`, `research_ledger.sqlite`, `live-cache/`).
- **Network calls:** `run-once --live` executes live NSE/Chittorgarh/index requests; `status` commands make `0` network calls.

```bash
# 5a. Start persistent wall-clock operational soak
ipo research soak start --experiment-id EXP_08B2_PRIMARY --notes "Initial 7-day operational soak" --json

# 5b. Execute one coordinated live cycle (--force-poll captures initial snapshot/schedule state)
ipo research scheduler run-once --live --force-poll --experiment-id EXP_08B2_PRIMARY --json

# 5c. Inspect offline telemetry & soak status immediately after Cycle 1
ipo research scheduler status --experiment-id EXP_08B2_PRIMARY --json
ipo research soak status --json
```

For sustained 7-day collection, start a single foreground worker (or follow [`SCHEDULER_OPERATIONS.md`](SCHEDULER_OPERATIONS.md) for optional user-space `systemd` service setup):

```bash
ipo research scheduler run --live --experiment-id EXP_08B2_PRIMARY --poll-interval 300 --json
```

**Inspect before continuing:**
- `soak start`: `clock_provenance == "wall_clock"`, `status == "active"`.
- `run-once --live`: `cycle` completes with zero `internal_errors_count`, `soak_heartbeat` recorded (`provider_ok` / `cycle_ok`), and `index_readiness` updated cleanly (or running cleanly under `missing_context_policy`).
- `scheduler status`: `operational_dashboard.ledger_integrity_status == "verified"`, `runtime_lock.lock_held == false` after `run-once` returns, `database_lock_failure_count == 0`.

**Stop conditions:**
- `scheduler status` reports `internal_errors_count > 0`, `database_lock_failure_count > 0`, or `ledger_integrity_status != "verified"` -> **STOP** any scheduler loop (`ipo research scheduler stop --json`) and run `ipo research monitor verify --json`.
- `soak status` reports `soak_status == "failed"` -> **STOP** and inspect `failure_reasons`.

---

### Step 6: Confirm Genuine Prospective Records & Complete Operational Soak Verification

**A. Confirming a live cycle produced genuine prospective records (after active IPO windows close/fire):**

Run strictly read-only inspection commands (`network_calls: 0`):

```bash
ipo research readiness --experiment-id EXP_08B2_PRIMARY --json
ipo research ledger status --json
ipo research monitor status --experiment-id EXP_08B2_PRIMARY --json
ipo research monitor verify --json
ipo research monitor review --experiment-id EXP_08B2_PRIMARY --json
```

Confirm genuine prospective record capture by checking:
1. `readiness`: `snapshot_db.v2_live_rows > 0` (`live_collection_started: true`), AND `monitoring_governance.genuine_prospective_records_present == true`, AND `monitoring_governance.eligible_windows >= 1`.
2. `monitor status`: `integrity_verified == true`, `genuine_prospective_records_present == true`, `cohort_empty == false`, with non-zero counts in `overall_denominator_summary` (`eligible_windows`, `direct_model_forecasts`, `baseline_fallbacks`, `abstentions`, or `missed_windows` — note `pre_listing` reused echoes live separately in `overall_reused_pre_listing_summary`).
3. `monitor verify`: exit `0`, `verified == true`, `ledger_verified == true`, `monitoring_cross_checks_ok == true`.
4. `ledger status`: `verified == true` and `counts.prospective_forecasts >= 1` / `counts.eligibility_records >= 1`.

**B. Completing the 7-day operational soak gate:**

Only after `>= 7.0` real elapsed wall-clock days AND `>= 1` genuine live IPO bidding session (`qualifying_live_bidding_sessions >= 1`), verify and export a private soak report + backup:

```bash
ipo research soak verify --json
ipo research soak report --out <CONFIG_DIR>/exports/soak_report_day7.json --json
ipo research storage backup --json
ipo research storage verify-restore --json
```

Remember: `soak verify` passing (`operational_soak_complete: true`) unlocks progression toward prospective outcome reconciliation and monitoring review, **not** model promotion. Performance claims remain invalid (`evidence_sufficient_for_performance_claims: false`, `promotion_decision: "none"`) until pre-registered outcome sample floors (`>= 15` descriptive, `>= 50` operational gate, `>= 166` `IN_MAIN` `close` confirmatory target) are reached and reviewed.

---

## 4. What Must Be Preserved for Task 08F/08G Evaluation & Governance Review

Once genuine shadow collection starts, treat `$IPO_RADAR_CONFIG` as an **immutable scientific audit store**:
1. **`research_ledger.sqlite`:** All `prospective_experiments`, `prospective_forecast_ledger` rows (including baseline fallbacks and `reused_from_prediction_id` links), `forecast_eligibility_ledger` rows (`missed_prediction_window` and abstentions preserve the denominator!), `baseline_provenance_log`, `experiment_audit_events`, and (once populated) Task 08C outcome/revision/quarantine/link tables and Task 08E `governance_dispositions` / `governance_audit_events`.
2. **`state.sqlite`:** Historical `968` legacy rows plus all timestamped v2 live snapshots and coverage rows.
3. **`shadow_scheduler.sqlite`:** `scheduler_soak_runs`, `scheduler_soak_heartbeats`, `scheduler_soak_downtime_gaps`, schedule resolutions, and telemetry events.
4. **`live-cache/live_indices.json` & verified `backups/bundle-*`:** Daily live index closes accumulated during shadow collection and WAL-consistent backup bundles + manifests.
5. **Prohibited operator actions:** Never delete rows, drop immutability triggers, run `reconcile --fixture` against real `RESEARCH_DB` (already refused by CLI), re-activate a modified bundle under an existing frozen ID, or reset/wipe `research_ledger.sqlite` to hide missed windows or poor checkpoints.

---

## 5. Failure Modes & Safe Recovery Procedures

Follow the repository's non-destructive recovery and idempotency model. Never invent or execute destructive resets against populated private storage.

| Failure Mode | Detection Signal | Safe Recovery Procedure |
|---|---|---|
| **Interrupted `storage init`** | Partial DBs on disk, `permissions_ok: false`, or `StorageSafetyError` on pre-existing corrupt DB | Run `ipo research storage inspect --json`. If existing DBs report `integrity_ok: true`, re-running `ipo research storage init --json` and `storage repair-permissions --json` is idempotent and preserves all rows. If a newly created empty/unpopulated DB is corrupt, verify no records exist, quarantine the corrupt file out of `$IPO_RADAR_CONFIG`, restore from backup if prior data existed, then re-run `storage init`. |
| **Failed `backup` or `verify-restore`** | `backup` raises `BackupError`, or `verify-restore --json` exits `1` (`verified: false`) | **Stop activation.** If a scheduler loop is running, stop it cleanly first (`ipo research scheduler stop --json`) to avoid external lock interference. Inspect `errors` (`backup_sha256_mismatch`, `restored_count_mismatch`, `research_db_checksum_verify_failed`), verify disk space and `0700`/`0600` permissions, test an earlier bundle (`--backup-bundle`), and run `ipo research monitor verify --json` + `storage backup --json` + `storage verify-restore --json` cleanly before proceeding. |
| **Provider / parser verification failure** | `verify-live --json` exits `1` with `not_authorized`, `rate_limited`, `unsupported_schema`, `incomplete_response`, `stale_data`, or `temporarily_unavailable` | **Stop before activation or live polling.** Respect `MIN_INTERVAL_S >= 1.0s`; wait before retrying `429`/`temporarily_unavailable`. For `not_authorized` or `unsupported_schema`, do **not** bypass auth/CAPTCHAs or fabricate values—update and test the parser offline first, then re-run `ipo research collection verify-live --json`. |
| **Duplicate run attempts** | `RuntimeLockError` (`another scheduler runtime instance holds the single-instance lock`) or `UNIQUE` constraint protection | Expected protective behavior—do **not** run multiple scheduler processes or delete `shadow_scheduler.pid.lock` while a worker PID is alive. Check `ipo research scheduler status --json` (`runtime_lock` + `lock_metadata.pid`). Ledger deduplication and `monitor disposition record --idempotency-key` safely suppress duplicates. |
| **Scheduler lock or stop sentinel left behind** | `readiness` reports `scheduler_runtime_lock_held` or `scheduler_stop_sentinel_present`; DB busy errors | Inspect `ipo research scheduler status --json`. `flock` auto-releases if the owning process died; if `shadow_scheduler.stop` remains after confirming the worker exited cleanly (`lock_held: false`), remove only the `.stop` sentinel file. For unexpected mid-cycle exits, run `ipo research scheduler run-once --dry-run --json` then `--live` so `ShadowScheduler.recover()` reclaims expired leases cleanly without backfilling missed windows. |
| **Soak interruption / host sleep / extended gap** | `soak status --json` shows `downtime_gaps_count > 0`, `downtime_gap_ratio` rising toward `0.25`, or `soak_status: "pending"` / `"failed"` | Do **not** fake clocks or overwrite `shadow_scheduler.sqlite`. If the host must pause intentionally, pause the experiment explicitly (`ipo research experiments pause <ID> --reason "..." --json`, later `resume <ID>`), preserving `paused_during_prediction_window` accountability. Restart the single-instance worker to resume wall-clock heartbeats; if `max_downtime_gap_ratio` (`0.25`) is exceeded (`soak_status: "failed"`), stop cleanly with `ipo research soak stop --reason "..." --json`, back up storage, and start a fresh authorized soak window. |

See [`DISASTER_RECOVERY.md`](DISASTER_RECOVERY.md) for SQLite quarantine and full backup restoration steps, and [`PROSPECTIVE_MONITORING.md`](PROSPECTIVE_MONITORING.md) / [`TASK_08E.md`](TASK_08E.md) for post-soak monitoring and checkpoint governance review (`monitor disposition record`).
