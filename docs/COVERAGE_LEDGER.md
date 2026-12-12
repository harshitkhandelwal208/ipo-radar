# Live Snapshot Collection Coverage Ledger

Tracks daily authorized live snapshot collection windows, legacy captures, missed windows, market holidays, and extended bidding sessions.

## Historical and Offline Engineering Windows

| Window (IST dates) | Status | Schema | Rows / Issues | Notes |
|---|---|---|---|---|
| `2026-11-02` to `2026-11-03` | `legacy_captured` | `v1` | 968 rows across 21 distinct `ipo_id`s | Pre-Task-01 local `$IPO_RADAR_CONFIG/state.sqlite` captures (`2026-11-02T07:00:12+00:00` to `2026-11-03T16:44:57+00:00`). Preserved on v2 migration with `timestamp_provenance = 'legacy_unknown'`; source timestamps and session boundaries unknown. |
| `2026-11-04` to `2026-12-12` | `missed` | n/a | 0 rows | Missing collection window (no live feed polling during offline engineering). |

## Prospective Collection (`v2`, Authorized Live Captures)

- **Status:** **Pending** — prospective v2 collection has not started yet in this offline engineering phase.
- Once authorized live collection begins (`ipo fetch --no-alerts` / `ipo alerts run-once` on permitted `nse` and `chittorgarh` feeds at `>= 1.0s` per-host interval):
  1. `live/merge.fetch_all` automatically records snapshot rows and daily `live_snapshot_coverage` entries (`captured`, `extended`, `holiday`, `partial`, `failed`).
  2. Export immutable dated Parquet + manifest artifacts (`snapshots.export_parquet`) and record daily summary rows below (never commit raw payloads, tokens, or private user paths).

| Date (IST) | Status | Active Issues | Rows Added | Gaps / Holidays / Extensions | Export Manifest SHA-256 |
|---|---|---|---|---|---|
| _Pending_ | _pending_ | — | — | — | Awaiting first authorized v2 collection run |
