# Private Storage Initialization, Permissions & Backups (`PRIVATE_STORAGE.md`)

> **Status:** Storage preparation (`storage.py`) and WAL-safe multi-DB backups (`backup.py`) are implemented and exposed under `ipo research storage`. Genuine user storage under `$IPO_RADAR_CONFIG` was intentionally left untouched during offline Task 08B.2 preparation.

---

## 1. Managed Paths & POSIX Permission Policy

All private operational state resides under `$IPO_RADAR_CONFIG` (default `~/.config/ipo-radar`, overridable via `IPO_RADAR_CONFIG` env var or `--config-dir`):

| Resource | Managed Target | Expected POSIX Mode | Notes |
|---|---|---|---|
| Config directory | `$IPO_RADAR_CONFIG` | `0700` | Private root; non-recursive (`chmod` never walks arbitrary subdirectories) |
| Backups directory | `$IPO_RADAR_CONFIG/backups/` | `0700` | Private timestamped multi-DB backup bundles (`bundle-*`) |
| Exports directory | `$IPO_RADAR_CONFIG/exports/` | `0700` | Private aggregate operational & soak reports |
| Live cache directory | `$IPO_RADAR_CONFIG/live-cache/` | `0700` | `provider_verification.json`, `live_indices.json`, `shadow_merged.json` |
| Snapshot DB | `$IPO_RADAR_CONFIG/state.sqlite` (+ `-wal`, `-shm`) | `0600` | Versioned v2 snapshot observations (`968` legacy rows preserved) |
| Research Ledger DB | `$IPO_RADAR_CONFIG/research_ledger.sqlite` (+ `-wal`, `-shm`) | `0600` | Immutable prospective forecasts, experiments, eligibility & audit tables |
| Scheduler DB | `$IPO_RADAR_CONFIG/shadow_scheduler.sqlite` (+ `-wal`, `-shm`) | `0600` | `SCHEMA_VERSION = 2`: leases, schedules, telemetry, `soak_runs`, `soak_heartbeats`, `soak_downtime_gaps` |
| Lock / Stop sentinels | `$IPO_RADAR_CONFIG/shadow_scheduler.pid.lock`, `.stop` | `0600` | Single-instance runtime `flock` + PID metadata & graceful stop signal |
| Config / Backup / Export files | `$IPO_RADAR_CONFIG/config.toml`, `live-cache/*`, `backups/bundle-*/*` | `0600` | Top-level private files only |

SQLite sidecar files (`-wal`, `-shm`) created dynamically in WAL mode are explicitly inspected and repaired alongside their parent DB file.

### Platform Behavior Without POSIX Permission Semantics

On non-POSIX platforms (`os.name != "posix"`), `storage.py` skips POSIX `chmod`, never fabricates compliance over unsafe ACLs, and emits `platform: "non_posix_advisory"`, `posix_permissions_supported: false`, and `advisory: "non_posix_acl_verification_required"` while keeping SQLite integrity checks identical.

---

## 2. Safety & Integrity Guarantees

1. **Strict Read-Only Inspection (`inspect`):** Never creates directories/databases, applies migrations, or calls `chmod`.
2. **Zero-Mutation `--dry-run`:** `init --dry-run`, `repair-permissions --dry-run`, and `backup --dry-run` return exact planned actions without creating or altering files.
3. **Symlink Protection:** Checks target paths and managed ancestor directories with `lstat()` and raises `StorageSafetyError` rather than following symlinks.
4. **UID Ownership Verification:** Verifies `st_uid == os.getuid()` before applying `chmod` on POSIX hosts (`StorageSafetyError` on mismatch).
5. **Non-Overwriting Additive Initialization (`init`):**
   - Refuses initialization over corrupt existing SQLite databases.
   - Preserves all pre-existing snapshot rows (`state.sqlite`) and registered experiments/forecasts (`research_ledger.sqlite`).
   - Upgrades `shadow_scheduler.sqlite` additively to `SCHEMA_VERSION = 2` (adding soak tables).
6. **WAL-Consistent Multi-DB Backups (`backup` & `verify-restore`):**
   - Uses `sqlite3.Connection.backup()` rather than raw file copy so pending WAL frames are captured consistently across `state.sqlite`, `research_ledger.sqlite`, and `shadow_scheduler.sqlite`.
   - `verify-restore` extracts into an isolated `TemporaryDirectory`, strips stale `-wal`/`-shm` sidecars, checks `PRAGMA integrity_check`, SHA-256 digests, row counts, and research ledger checksums without touching live storage.

---

## 3. CLI Usage & Pre-Activation / Activation Workflow

```bash
# 1. Read-only inspection and dry-run previews (safe before activation)
ipo research storage inspect --json
ipo research storage init --dry-run --json
ipo research storage repair-permissions --dry-run --json
ipo research storage backup --dry-run --json

# 2. Authorized initialization, permission repair, and verified multi-DB backup
ipo research storage init --json
ipo research storage repair-permissions --json
ipo research storage backup --json
ipo research storage verify-restore --json

# Isolated staging directory example:
ipo research storage inspect --config-dir /tmp/isolated_cfg --json
```

See [`docs/DISASTER_RECOVERY.md`](DISASTER_RECOVERY.md) for backup retention and restore procedures.
