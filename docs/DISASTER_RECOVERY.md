# Backup, Restore & Disaster Recovery (`DISASTER_RECOVERY.md`)

> **Implementation:** [`src/ipo_radar/live/backup.py`](../src/ipo_radar/live/backup.py) + [`src/ipo_radar/live/storage.py`](../src/ipo_radar/live/storage.py) | **CLI:** `ipo research storage`

---

## 1. WAL-Consistent Backup Guarantees

Naive `cp` of SQLite files under WAL mode omits uncommitted frames in `-wal` and `-shm` sidecars and risks torn backups. `live/backup.py` uses Python's `sqlite3.Connection.backup()` API across all initialized private databases simultaneously into a `0700` bundle directory under `$IPO_RADAR_CONFIG/backups/bundle-<UTC>-<id>/`:

- `state.sqlite.bak` (`0600`) — all historical v1/v2 snapshots (`968+` rows) and coverage tables
- `research_ledger.sqlite.bak` (`0600`) — pre-registered experiments, immutable prospective forecasts, eligibility records, forecast audit log, and (when initialized) Task 08C outcome registry, observations, event/revision history, prediction links, quarantine, resolutions, and outcome audit log
- `shadow_scheduler.sqlite.bak` (`0600`) — window leases, tracked IPO schedules, telemetry, and operational soak runs/heartbeats/gaps
- `backup_manifest.json` (`0600`) — exact SHA-256 digests, byte sizes, schema versions, and per-table row counts

---

## 2. Backup & Isolated Restore Verification Commands

```bash
# Preview backup plan without creating files
ipo research storage backup --dry-run --json

# Create WAL-consistent multi-DB backup bundle with post-backup PRAGMA integrity_check
ipo research storage backup --json

# Verify latest backup bundle by restoring into an isolated TemporaryDirectory
# (live storage untouched; validates SHA-256, PRAGMA integrity_check, row counts, forecast-ledger checksums, and outcome checksums when present)
ipo research storage verify-restore --json
```

Retention policy helper (`backup.apply_backup_retention(..., keep_last=14)`) keeps at least `keep_last >= 1` verified backup bundles (`dry_run=True` by default) and **never** deletes primary operational databases or populated historical records.

---

## 3. Manual Disaster Recovery Procedure

In the event of host storage corruption or accidental deletion:

1. **Halt any active scheduler runtime:**
   ```bash
   ipo research scheduler stop --json
   ```
2. **Quarantine damaged files safely (never overwrite before copying evidence):**
   Move corrupt `.sqlite`, `-wal`, and `-shm` files out of `$IPO_RADAR_CONFIG` to a quarantine folder.
3. **Verify backup bundle integrity in isolation before touching live paths:**
   ```bash
   ipo research storage verify-restore --backup-bundle <CONFIG_DIR>/backups/<BUNDLE_DIR> --json
   ```
4. **Restore atomically using SQLite `Connection.backup()` into target `$IPO_RADAR_CONFIG/*.sqlite`**, strip old `-wal`/`-shm` sidecars, and repair permissions (`0600`):
   ```bash
   ipo research storage repair-permissions --json
   ipo research ledger verify --json
   ipo research outcomes verify --json
   ipo research soak status --json
   ```
5. **Reconcile post-outage scheduler windows:**
   Run `ipo research scheduler run-once --dry-run --json` (then `--live` if authorized) so `ShadowScheduler.recover()` reclaims interrupted worker leases and preserves missed-window denominator accounting without backfilling expired windows.

Outcome recovery uses the same verified `research_ledger.sqlite` backup. After restore, verify both the forecast ledger and outcome ledger before using linked labels. The outcome event chain, source observations, quarantine decisions, and prediction links are restored together; a backup predating outcome schema initialization has no outcome rows to restore. See [`OUTCOME_REVISION_POLICY.md`](OUTCOME_REVISION_POLICY.md) for selecting the revision to evaluate.

---

## 4. Fault Recovery Matrix

All 13 fault modes are verified offline in temporary storage (`ipo research scheduler fault-inject --json`):
- **Complete/Partial Provider Outage & HTTP 429:** Bounded retries/backoff, `source_outage` eligibility logging, zero fabricated forecasts.
- **Malformed Provider / Corrupt Cache:** Rejects payload safely (`unsupported_schema`); corrupt `provider_verification.json` / `live_indices.json` fail closed (`verified: false`).
- **Stale Market Index Data:** Refuses stale closes as current; falls back cleanly to frozen bundle `missing_context_policy`.
- **SQLite Lock Contention / Interrupted Transaction:** Bounded backoff retries (`_run_write_tx`) and lease expiry recovery cleanly commit or release without duplicate authoritative forecasts.
- **Clock Jump / Concurrent Startup:** Logged explicitly in `scheduler_soak_downtime_gaps` (`clock_jump`) and prevented across processes via `flock` (`RuntimeLockError`).
