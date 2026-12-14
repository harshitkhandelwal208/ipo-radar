# Live Prospective Operations Runbook (`LIVE_OPERATIONS.md`)

> **Scope:** Operator runbook for IPO Radar's private prospective research environment (storage, backups, provider verification, experiment lifecycle, continuous scheduler supervision, daily monitoring, recovery, and 7-day operational soak verification).  
> **Related Docs:** [`LIVE_ACTIVATION.md`](LIVE_ACTIVATION.md) | [`OPERATIONAL_READINESS.md`](OPERATIONAL_READINESS.md) | [`SCHEDULER_OPERATIONS.md`](SCHEDULER_OPERATIONS.md) | [`OPERATIONAL_SOAK.md`](OPERATIONAL_SOAK.md) | [`SOAK_CHECKLIST.md`](SOAK_CHECKLIST.md) | [`DISASTER_RECOVERY.md`](DISASTER_RECOVERY.md) | [`PRIVATE_STORAGE.md`](PRIVATE_STORAGE.md) | [`PROSPECTIVE_MONITORING.md`](PROSPECTIVE_MONITORING.md) | [`INDEPENDENT_OBSERVATION_COLLECTION.md`](INDEPENDENT_OBSERVATION_COLLECTION.md) | [`OBSERVATION_SCHEMA.md`](OBSERVATION_SCHEMA.md) | [`OBSERVATION_DATA_QUALITY.md`](OBSERVATION_DATA_QUALITY.md)

---

## 1. Current Operational State (2026-12-14 UTC)

- **State:** `DATA RECOVERY COMPLETE — ACTIVATION PENDING`
- **Private storage:** Initialized (`state.sqlite` v2 with `968` preserved historical snapshots; `research_ledger.sqlite` v2; `shadow_scheduler.sqlite` v2; `config.toml` with official 2026 NSE CM holidays + `2026-11-08` Muhurat Trading) with compliant permissions (`0700` private directories, `0600` SQLite DBs/sidecars/caches/backups/config).
- **Verified WAL-consistent backups:**
  - Pre-init backup: `bundle-20261214T050133Z-d39218` (`state.sqlite.bak`, `968` snapshots, isolated restore `verified: true`).
  - Post-init backup: `bundle-20261214T050158Z-dbe85d` (`state_db`, `research_db`, `scheduler_db`, isolated restore `verified: true`).
  - Pre-recovery market index backup: `indices.parquet.20261214T054024Z.bak` (`46,138` rows, SHA-256 `198c77b997c136382187144a75f31d985b6cdc017e3c7934e30535d7778f3840`).
- **Blocking prerequisite (`verify-live` -> `EXIT=1`, `status: "stale_data"`):**
  - `nse`: `healthy` (`12` rows, `4` active, `0` parser failures, active timestamps `2026-12-14T05:36:37+00:00`–`05:38:20+00:00` / `11:06:37`–`11:08:20 IST`).
  - `chittorgarh`: `stale_data` (`34` rows, `5` active, `13` upcoming, `16` closed, `0` parser failures, `0` skipped pages; all `5` active IPOs served Friday `2026-12-11T11:37:00+00:00` / `17:07:00 IST`, `66.06h` old on Monday `2026-12-14`; closed `2026-12-11` IPOs at `2026-12-11T12:24:00+00:00` / `17:54:00 IST`).
  - `index_readiness`: `fresh` (`recent_history_complete: true`; `NIFTY50` `5,439` rows & `INDIAVIX` `4,204` rows recovered through `2026-12-11` via NSE `historicalOR`, `0` missing sessions).
- **Active experiments / soak / scheduler:** None registered (`0` experiments), `0` prospective forecasts, `soak_status: "not_started"`, no running scheduler process.

---

## 2. Activation Sequence (Resume from Blocked Gate)

Because private storage initialization, permission hardening, and multi-DB backup/restore are already complete, do **not** re-run destructive resets or bypass strict readiness checks. Resume from live provider verification once Chittorgarh serves current-day session timestamps:

### Step 2.1 — Confirm Clean Offline Storage & No Stale Locks
```bash
.venv/bin/ipo research storage inspect --json
.venv/bin/ipo research scheduler status --json
```
Expected: `storage_initialized: true`, `permissions_ok: true`, `issues: []`, `runtime_lock.lock_held: false`.

### Step 2.2 — Run Live Provider Verification
```bash
.venv/bin/ipo research collection verify-live --json
```
- **Proceed only if:** exit code `0`, `verified: true`, `status: "healthy"`, `nse.status == "healthy"`, `chittorgarh.status == "healthy"`, and `index_live_sync.ok == true`.
- **Stop condition:** exit code `1` (`stale_data`, `degraded`, `parser_failure`, `blocked`). Inspect `provider_verification.json` / redacted output; never mark a stale or broken provider as healthy.

### Step 2.3 — Register, Validate, Freeze, and Activate `EXP_08B2_PRIMARY`
Check existing registrations first (`ipo research experiments list --json`), then execute in order:
```bash
.venv/bin/ipo research experiments create --experiment-id EXP_08B2_PRIMARY --json
.venv/bin/ipo research experiments validate EXP_08B2_PRIMARY --json
.venv/bin/ipo research experiments freeze EXP_08B2_PRIMARY --reason "Freeze Task 08B.2 protocol criteria" --json
.venv/bin/ipo research experiments activate EXP_08B2_PRIMARY --reason "Authorized operator start of prospective shadow collection" --json
```
Expected before freezing: `research_bundle_version == "07d.1-research-v1"`, expected bundle/dataset SHA-256 checksums, valid `validate` exit `0`, single `ACTIVE` experiment after activation.

### Step 2.4 — Strict Readiness Gate (Mandatory Before Live Execution)
```bash
.venv/bin/ipo research readiness --experiment-id EXP_08B2_PRIMARY --strict --json
```
Require: exit code `0`, `ready_for_operator_activation: true`, `blocker_reason_codes: []`.

### Step 2.5 — Start 7-Day Soak and Initial Live Collection Cycle
```bash
.venv/bin/ipo research soak start --experiment-id EXP_08B2_PRIMARY --notes "Initial 7-day operational soak" --json
.venv/bin/ipo research scheduler run-once --live --force-poll --experiment-id EXP_08B2_PRIMARY --json
```
Inspect immediately afterward (read-only, zero network/writes):
```bash
.venv/bin/ipo research scheduler status --experiment-id EXP_08B2_PRIMARY --json
.venv/bin/ipo research soak status --json
.venv/bin/ipo research monitor status --json
.venv/bin/ipo research monitor verify --json
```
Note: Zero committed forecasts on a single cycle can be valid if no eligible prediction window is open (`abstention` / no eligible IPO).

---

## 3. Continuous Scheduler Supervision & Process Control

Once Step 2.5 succeeds, start the single-instance polling loop (`--poll-interval 300`):

```bash
.venv/bin/ipo research scheduler run --live --experiment-id EXP_08B2_PRIMARY --poll-interval 300 --json
```

### Supported Local Supervision Options (Non-System-Wide)
- **Single-instance guarantee:** `runtime.py` acquires POSIX `flock` (`LOCK_EX | LOCK_NB`) on `$CONFIG_DIR/shadow_scheduler.pid.lock` (`0600`). Attempting a second `scheduler run` fails immediately with `RuntimeLockError`.
- **Option A — Detached local session (`tmux` / `nohup` with bounded private log):**
  Redirect output strictly into `$CONFIG_DIR/` (`umask 077` / `chmod 0600`) with bounded size or log rotation; do not log raw provider HTML or credentials outside `$CONFIG_DIR/`.
- **Option B — Optional non-root `systemd --user` unit (operator-installed only):**
  Inspect template safely without installing:
  ```bash
  .venv/bin/ipo research scheduler service-template --repo-dir <REPO_DIR> --venv-dir <VENV_DIR> --config-dir <CONFIG_DIR> --json
  ```
  See [`SCHEDULER_OPERATIONS.md`](SCHEDULER_OPERATIONS.md) for manual `systemctl --user` install/uninstall commands. Remember that `systemd --user` stops on desktop logout unless `loginctl enable-linger <user>` is explicitly enabled by the operator.

### Check, Stop, and Resume Commands
- **Check live lock & heartbeat (read-only):**
  ```bash
  .venv/bin/ipo research scheduler status --experiment-id EXP_08B2_PRIMARY --json
  .venv/bin/ipo research scheduler plan --experiment-id EXP_08B2_PRIMARY --json
  ```
- **Graceful stop (preferred; waits for current atomic SQLite transaction to finish):**
  ```bash
  .venv/bin/ipo research scheduler stop --json
  ```
  (`SIGINT` or `SIGTERM` also trigger clean stop between cycles.)
- **Resume after planned stop / reboot:**
  ```bash
  .venv/bin/ipo research collection verify-live --json
  .venv/bin/ipo research readiness --experiment-id EXP_08B2_PRIMARY --strict --json
  .venv/bin/ipo research scheduler run --live --experiment-id EXP_08B2_PRIMARY --poll-interval 300 --json
  ```

### Effects of Laptop Shutdown, Suspension, Internet Loss, and Reboot
- **Laptop shutdown or suspend:** Halts local polling immediately; kernel `flock` closes automatically on power-off/exit. When resumed, `ShadowScheduler.recover()` reclaims expired leases, marks expired windows as missed (`missed_windows` denominator preserved — never backfilled), and logs heartbeat gaps `> 5400s` (90 min) into `scheduler_soak_downtime_gaps` (`sleep_or_disconnect`). If cumulative gap ratio exceeds `0.25`, 7-day soak verification fails.
- **Internet loss:** `collection/verify` and `run-once`/`run` fail closed without fabricating observations or forecasts, logging provider outage telemetry until connectivity returns. Never loosen timeouts or synthesize offline values.
- **Reboot:** Kernel clears the previous `flock`. Check `scheduler status --json` and `storage inspect --json`, re-verify providers if verification cache expired, and restart `scheduler run`.

---

## 4. Daily Monitoring Procedure

Run daily using read-only commands (zero network calls, zero DB writes except `storage backup` when creating a snapshot):

```bash
.venv/bin/ipo research scheduler status --experiment-id EXP_08B2_PRIMARY --json
.venv/bin/ipo research soak status --json
.venv/bin/ipo research collection health --json
.venv/bin/ipo research monitor status --json
.venv/bin/ipo research monitor verify --json
.venv/bin/ipo research outcomes status --json
```

Confirm each day:
1. `scheduler_state` is `running`, `runtime_lock.lock_held == true`, and `last_heartbeat_utc` is recent (`< 90m` gap).
2. `database_lock_failure_count == 0` and `duplicate_suppression_count` / `internal_errors_count` show no unexplained errors.
3. `monitor verify --json` exits `0` (`verified: true`) — ledger SHA-256 integrity, cutoff compliance, and reuse rules hold.
4. `soak status --json` shows growing `elapsed_days` and `downtime_gap_ratio <= 0.25`.
5. Market context advisory check: inspect `latest_index_observation` and `index_context_fresh_for_live`; note whether missing historical index sessions remain guarded by `insufficient_market_history` (`src/ipo_radar/data/context.py`).

---

## 5. Backup, Verification, and Recovery Procedure

### Routine WAL-Consistent Backup & Isolated Verify
```bash
.venv/bin/ipo research storage backup --json
.venv/bin/ipo research storage verify-restore --json
```
- **Guarantee:** Uses SQLite `Connection.backup()` atomically across `state.sqlite`, `research_ledger.sqlite`, and `shadow_scheduler.sqlite`, creating unique `bundle-<UTC>-<id>` folders (`0700`) with `0600` `.bak` files and `backup_manifest.json`.
- **Important nuance:** `storage verify-restore --json` validates inside an isolated temporary directory without mutating live storage or persistent metadata, so offline `readiness` keeps `restore_verification_status: "not_recorded_in_metadata"`. Preserve verify-restore JSON logs in operator notes.

### Failure Recovery Rules
- **Interrupted collection or lock contention:** Stop scheduler gracefully (`ipo research scheduler stop --json`), inspect `scheduler status --json`, never delete SQLite `-wal`/`-shm` files manually while any process holds a lock, and run `ipo research scheduler run-once --dry-run --json`.
- **Corrupted database:** Quarantine damaged files instead of deleting, validate target backup via `ipo research storage verify-restore --backup-bundle <CONFIG_DIR>/backups/<BUNDLE_DIR> --json`, restore via SQLite `Connection.backup()`, run `ipo research storage repair-permissions --json`, then verify `ledger verify`, `outcomes verify`, and `monitor verify`.
- **Never run destructive resets** and **never backfill** missed prospective prediction windows.

---

## 6. Day-Seven Soak Verification Procedure

Do not run until **at least 7.0 real wall-clock days** have elapsed since `soak start` **and** at least **1 qualifying live bidding session** (`snapshots_since_start > 0`, valid observations) has occurred:

```bash
# Dry-run quantitative check (zero mutations)
.venv/bin/ipo research soak verify --dry-run --json

# Finalize verified soak record when all SOAK_CHECKLIST thresholds pass
.venv/bin/ipo research soak verify --json

# Export redacted operational soak report into private exports directory
.venv/bin/ipo research soak report --out <CONFIG_DIR>/exports/soak_report.json --json
```

Passing operational soak (`SOAK VERIFIED`) confirms **infrastructure reliability only** — not model accuracy or production promotion readiness.

---

## 7. Known Limitations & Evaluation Prerequisites

1. **Provider Cadence:** Chittorgarh HTML timestamps (`bid_date`) can lag early in trading sessions or across weekends (`66.06h` on active IPOs observed Monday `2026-12-14 11:10 IST`, stuck at `2026-12-11 17:07 IST`), legitimately causing `verify-live` to return `stale_data` until refreshed. See [`PROVIDER_FRESHNESS.md`](PROVIDER_FRESHNESS.md).
2. **Market Index Synchronization:** Missing `NIFTY50` and `INDIAVIX` sessions through `2026-12-11` were recovered via `indices.sync_missing_market_indices()` (`0` missing sessions remaining); see [`MARKET_DATA_RECOVERY.md`](MARKET_DATA_RECOVERY.md).
3. **Host Continuity:** Single-host collection requires host uptime during Indian IPO bidding hours (`IST`); extended sleep/disconnect gaps (`> 25%`) invalidate the 7-day soak.
4. **Prospective Performance Evaluation:** Model performance claims and Task 08D/08E governance sign-off require completing genuine collection, post-listing outcome reconciliation (Task 08C), and non-empty paired sample minimums.

## 8. Independent Observation Collection

Task 08G.3 provides a separate private observation ledger and bounded polling CLI. It records provider-specific timestamped readings and coverage without merging providers, feeding primary snapshots, generating forecasts, or changing the frozen experiment. The observation scheduler has its own stop command and lock, while collection coordinates through the shared primary runtime lock. It is not part of the primary activation or soak sequence.

Use [`INDEPENDENT_OBSERVATION_COLLECTION.md`](INDEPENDENT_OBSERVATION_COLLECTION.md) for commands, scheduling, stop, recovery, and export; [`OBSERVATION_SCHEMA.md`](OBSERVATION_SCHEMA.md) for record fields; and [`OBSERVATION_DATA_QUALITY.md`](OBSERVATION_DATA_QUALITY.md) for missingness, point-in-time constraints, and future trajectory requirements. The separate `observation_store.sqlite` is not included implicitly in the primary multi-database backup bundle.
