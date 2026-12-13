# Local Subscription Snapshot Collection, Backup, and Restore Procedure

This document describes the reproducible SQLite snapshot pipeline in `src/ipo_radar/live/snapshots.py`, `src/ipo_radar/live/merge.py`, `src/ipo_radar/live/nse.py`, and `src/ipo_radar/live/chittorgarh.py`.

## 1. Permitted Feeds and Cadence

- **Permitted live sources:**
  - `nse` (`src/ipo_radar/live/nse.py`): public NSE IPO JSON endpoints (`/api/ipo-current-issue`, `/api/all-upcoming-issues?category=ipo`, `/api/public-past-issues`, `/api/ipo-bid-details`), warmed via `/market-data/all-upcoming-issues-ipo`.
  - `chittorgarh` (`src/ipo_radar/live/chittorgarh.py`): public IPO detail pages linked from the home and list pages (personal local use only; no redistribution).
- **Rate limit:** Enforced in `src/ipo_radar/live/_http.py` (`MIN_INTERVAL_S = 1.0` second per host, `TIMEOUT_S = 20.0`). Never lower this throttle in live runs.
- **Collection commands:**
  - `.venv/bin/ipo fetch --no-alerts` (refreshes feeds, records snapshots and coverage into `$IPO_RADAR_CONFIG/state.sqlite`, does not send notifications).
  - `.venv/bin/ipo alerts run-once` (or systemd 15-minute user timer via `ipo alerts install-timer` when phone alerts are enabled).

## 2. Snapshot Store and Additive Migration (`v1 -> v2`)

`live/snapshots.py` stores append-only subscription readings in `live_subscription_snapshots` inside `config.STATE_DB` (`$IPO_RADAR_CONFIG/state.sqlite`, defaulting to `~/.config/ipo-radar/state.sqlite`), coexisting with `alerts/state.py` (`sent_alerts`, `snapshots`) in WAL mode.

### v2 additive schema (`SCHEMA_VERSION = 2`)

Legacy v1 databases only carried `(ipo_id, day, taken_at, category, value, source)`. Migration v2 runs inside an explicit `BEGIN IMMEDIATE` ... `COMMIT` transaction (rolling back cleanly on any failure without partial DDL/DML) and adds:

| Column / Table | Meaning |
|---|---|
| `exchange`, `exchange_id` | Normalized exchange (`NSE`, `BSE`, `BSE,NSE`, or `""`) and exchange symbol/ID |
| `unit` | Measurement unit (`"x"` for subscription multiples) |
| `provider`, `source` | Feed provider (`"nse"`, `"chittorgarh"`) |
| `source_time` | Source-reported timestamp in canonical UTC ISO 8601 when known (`NSE updateTime` / `Chittorgarh bid_date`), else `NULL` |
| `observed_at_utc` | Canonical UTC observation timestamp (`YYYY-MM-DDTHH:MM:SS.ffffff+00:00`) |
| `session_ist`, `session_date_ist`, `session_day` | IST session label (e.g. `day1_intraday`, `day1_close`, `day2_extended_hours`, `day4_extended_close`, `day3_late_arrival`), IST date, and 1-based trading day (skipping weekends and configured holidays) |
| `fetch_id`, `revision_id` | Fetch batch and revision identifiers; unique index `(ipo_id, session_date_ist, category, provider, fetch_id, revision_id)` deduplicates retries without deleting unchanged readings from distinct fetches |
| `timestamp_provenance` | `source_and_observed`, `observed_only`, or `legacy_unknown` (for migrated v1 rows whose source-time provenance was unknown) |
| `event_kind` | `observation`, `correction`, `late_arrival`, or `legacy` |
| `live_snapshot_migrations` | Applied migration versions and timestamps |
| `live_snapshot_coverage` | Daily session coverage ledger (`captured`, `missed`, `holiday`, `extended`, `partial`, `failed`) |

### Deterministic as-of reads

- `snapshots.read_events(as_of=...)`, `snapshots.latest_as_of(as_of=...)`, and `snapshots.day_figures(..., as_of=...)` filter strictly by `COALESCE(observed_at_utc, taken_at) <= as_of_utc` and sort deterministically by `(observed_at_utc, event_kind priority, revision_id, rowid)`.
- An earlier `as_of` query cannot observe later corrections or late arrivals even if they arrive out-of-order with earlier `source_time` or target an earlier `session_date_ist`.

## 3. Immutable Dated Parquet Export and Manifest

`snapshots.export_parquet(out_dir, ...)` writes:
- `snapshots-<YYYY-MM-DD>[<-tag>].parquet` — sorted rows using `EXPORT_COLS`
- `manifest-<YYYY-MM-DD>[<-tag>].json` — `parquet_sha256`, `rows_sha256`, `row_count`, `distinct_ipos`, `provenance_counts`, `event_kind_counts`, `coverage_summary`, and `coverage_gaps`

Both files are linked atomically with overwrite refusal (`FileExistsError` if already present), keeping dated exports immutable.

## 4. Local Backup and Restore Procedure

Always back up `$IPO_RADAR_CONFIG/state.sqlite` using SQLite's online backup API (so WAL frames are safely included) rather than plain `cp` while processes may be active.

### Create a private backup

```bash
.venv/bin/python - <<'PY'
import hashlib, os, sqlite3
from datetime import datetime, timezone
from pathlib import Path
from ipo_radar import config

src_db = config.STATE_DB
backup_dir = config.CONFIG_DIR / "backups"
backup_dir.mkdir(parents=True, exist_ok=True)
stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
dst_db = backup_dir / f"state.sqlite.{stamp}.bak"

with sqlite3.connect(f"file:{src_db}?mode=ro", uri=True) as src, sqlite3.connect(dst_db) as dst:
    src.backup(dst)
os.chmod(dst_db, 0o600)

with sqlite3.connect(f"file:{dst_db}?mode=ro", uri=True) as chk:
    assert chk.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
print("backup:", dst_db.name, "sha256:", hashlib.sha256(dst_db.read_bytes()).hexdigest())
PY
```

### Verify or restore from a pre-migration or dated backup

1. Stop any running `ipo` command or `ipo-radar-alerts.timer` (`systemctl --user stop ipo-radar-alerts.timer` if installed).
2. Remove stale WAL/SHM sidecar files before replacing the target DB, restore via SQLite online backup, and verify integrity:

```bash
.venv/bin/python - <<'PY'
import sqlite3
from pathlib import Path
from ipo_radar import config
from ipo_radar.live import snapshots

backup_file = sorted((config.CONFIG_DIR / "backups").glob("state.sqlite.*.bak"))[-1]
target = config.STATE_DB
for suffix in ("-wal", "-shm"):
    sidecar = Path(str(target) + suffix)
    if sidecar.exists():
        sidecar.unlink()

with sqlite3.connect(f"file:{backup_file}?mode=ro", uri=True) as src, sqlite3.connect(target) as dst:
    src.backup(dst)

with sqlite3.connect(f"file:{target}?mode=ro", uri=True) as chk:
    assert chk.execute("PRAGMA integrity_check").fetchone()[0] == "ok"

# If restoring a pre-migration v1 backup, running migrate() upgrades it idempotently to v2
# while preserving all v1 rows with timestamp_provenance='legacy_unknown'.
print("schema version after restore:", snapshots.schema_version(target))
print("schema version after migrate:", snapshots.migrate(target))
PY
```

## 5. Dry-Run Readiness Check and Starting Authorized Collection

Before starting live polling, run the offline dry-run readiness check (makes zero network requests and writes no live observations):

```bash
.venv/bin/python -m ipo_radar.live.snapshots --check-readiness
```

This verifies:
1. `$IPO_RADAR_CONFIG/state.sqlite` passes `PRAGMA integrity_check`, is at `schema_version = 2`, and contains `live_snapshot_migrations` and `live_snapshot_coverage`.
2. The latest backup (`$IPO_RADAR_CONFIG/backups/state.sqlite.*.bak`) passes `PRAGMA integrity_check` and restores + migrates idempotently inside a temporary database.
3. Permitted live feeds (`nse`, `chittorgarh`) retain `MIN_INTERVAL_S >= 1.0` and bounded timeouts.
4. The configured training Parquet (`config.IPOS_PARQUET`) passes audited v2 schema, GMP-retirement, and manifest/hash validation.

When authorized prospective collection starts:
1. Run `.venv/bin/ipo fetch --no-alerts` to record the initial live `v2` snapshot rows and `live_snapshot_coverage` entries (including `failed` coverage rows if one or both providers fail, without overwriting valid cached data).
2. Optionally inspect `.venv/bin/ipo alerts status` and run `.venv/bin/ipo alerts run-once` (or `.venv/bin/ipo alerts install-timer`) only if phone notifications are configured and desired.
3. At session close, export an immutable dated Parquet + SHA-256 manifest via `snapshots.export_parquet(...)` and append the daily summary row to `docs/COVERAGE_LEDGER.md`. Never fabricate live observations or commit private tokens/raw provider payloads.
