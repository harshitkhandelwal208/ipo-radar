# Private Storage Initialization & Permissions (`PRIVATE_STORAGE.md`)

> **Status:** Task 08B.1.1 implemented in [`src/ipo_radar/live/storage.py`](../src/ipo_radar/live/storage.py) and exposed under `ipo research storage`. Genuine user configuration outside tests was intentionally **not** mutated during offline development.

---

## 1. Managed Paths & POSIX Permission Policy

All private operational state resides under `$IPO_RADAR_CONFIG` (default `~/.config/ipo-radar`, configurable via `IPO_RADAR_CONFIG_DIR` or `--config-dir`):

| Resource | Managed Target | Expected POSIX Mode | Notes |
|---|---|---|---|
| Config directory | `$IPO_RADAR_CONFIG` | `0700` | Private root; non-recursive (`chmod` never walks arbitrary subdirectories) |
| Backups directory | `$IPO_RADAR_CONFIG/backups/` | `0700` | Private SQLite/Parquet backups |
| Exports directory | `$IPO_RADAR_CONFIG/exports/` | `0700` | Private aggregate operational reports |
| Live cache directory | `$IPO_RADAR_CONFIG/live_cache/` | `0700` | Normalized cached payloads |
| Snapshot DB | `$IPO_RADAR_CONFIG/state.sqlite` (+ `-wal`, `-shm`) | `0600` | Versioned v2 snapshot observations |
| Research Ledger DB | `$IPO_RADAR_CONFIG/research_ledger.sqlite` (+ `-wal`, `-shm`) | `0600` | Immutable prospective forecasts & experiments |
| Scheduler DB | `$IPO_RADAR_CONFIG/shadow_scheduler.sqlite` (+ `-wal`, `-shm`) | `0600` | Window leases, schedules, redacted telemetry |
| Alerts / Backup / Export files | `$IPO_RADAR_CONFIG/alerts.toml`, files inside `backups/` / `exports/` | `0600` | Top-level managed files only |

SQLite sidecar files (`-wal`, `-shm`) created dynamically in WAL mode inherit checks alongside their parent database file so read-only snapshot state does not remain group/world-readable (`0o644`).

### Platform Behavior Without POSIX Permission Semantics

On non-POSIX platforms (`os.name != "posix"`, such as Windows), `storage.py` never issues no-op `chmod` errors or masks unsafe NTFS ACLs as compliant; instead it emits `platform: "non_posix_advisory"`, `posix_permissions_supported: false`, `advisory: "non_posix_acl_verification_required"`, and preserves database integrity checks identically.

---

## 2. Safety & Integrity Guarantees

1. **Strict Read-Only Inspection (`inspect`):** Never creates directories/databases, applies migrations, or calls `chmod`. Handles corrupt SQLite files cleanly (`integrity_ok: false`, `errors` populated).
2. **Zero-Mutation `--dry-run`:** Both `init --dry-run` and `repair-permissions --dry-run` return exact `planned_actions` / `planned_changes` while leaving filesystems untouched.
3. **Symlink Protection:** Checks target paths and managed ancestor directories with `lstat()` and raises `StorageSafetyError("unsafe symlink...")` rather than following symlinks or changing permissions on link targets.
4. **UID Ownership Verification:** Verifies `st_uid == os.getuid()` before applying `chmod` on POSIX hosts (`StorageSafetyError` on ownership conflict).
5. **Non-Overwriting Additive Initialization (`init`):**
   - Refuses initialization over corrupt existing SQLite databases (`StorageSafetyError("Refusing to initialize over existing non-intact database...")`).
   - Preserves all pre-existing snapshot rows (`state.sqlite`) and registered experiments/forecasts (`research_ledger.sqlite`).
   - Runs `PRAGMA integrity_check` on all initialized databases and verifies SQLite `Connection.backup()` + restore readability inside an isolated scratch directory (`backup_restore_verified: true`).

---

## 3. CLI Usage & Pre-08B.2 Workflow

```bash
# 1. Inspect existing storage safely (read-only)
env -u TERM .venv/bin/ipo research storage inspect --json

# 2. Preview private storage initialization without writing to disk
env -u TERM .venv/bin/ipo research storage init --dry-run --json

# 3. Preview permission repair without changing modes
env -u TERM .venv/bin/ipo research storage repair-permissions --dry-run --json

# 4. Initialize missing private DBs/directories additively (Task 08B.2 preparation)
env -u TERM .venv/bin/ipo research storage init --json

# 5. Tighten POSIX permissions on managed dirs (0700) and DB/sidecar/backup files (0600)
env -u TERM .venv/bin/ipo research storage repair-permissions --json

# Isolated directory support for CI / staging environments:
env -u TERM .venv/bin/ipo research storage inspect --config-dir /tmp/isolated_cfg --json
```

---

## 4. Rollback Procedure

If an operator needs to revert storage permissions or newly created empty DBs after running `init` / `repair-permissions` prior to activating live experiments:

1. Never delete `state.sqlite` or populated `research_ledger.sqlite` without backing up `$IPO_RADAR_CONFIG/backups/` first.
2. Empty newly initialized `research_ledger.sqlite` / `shadow_scheduler.sqlite` (`counts.experiments == 0`, `counts.prospective_forecasts == 0`) can be moved aside after stopping any scheduler process (`mv research_ledger.sqlite research_ledger.sqlite.bak`).
3. Prior snapshot permissions can be inspected from the `before` payload emitted in JSON output by `ipo research storage repair-permissions --json`.
