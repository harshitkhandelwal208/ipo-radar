# Task 02 Handoff — Capture Reproducible Snapshots

Reconstructed retrospectively from Git history and repository evidence during Task 04.1 remediation (`2026-12-12`).

## 1. Objective

Extend `live/snapshots.py` with an additive, transaction-safe v2 schema migration preserving legacy v1 readings with explicit provenance (`legacy_unknown`), recording normalized exchange/provider/unit/source-time/UTC-observation/IST-session/fetch/revision identities, deduplicating retries while retaining unchanged readings from distinct fetches, providing deterministic `as_of` reads, immutable dated Parquet + SHA-256 manifest exports with coverage-gap detection, and documenting local collection, backup, and restore procedures.

## 2. Implementation Summary

- Extended `src/ipo_radar/live/snapshots.py` (`SCHEMA_VERSION = 2`) with:
  - Atomic `BEGIN IMMEDIATE` ... `COMMIT` migration (`migrate_connection`, `migrate`, `schema_version`) adding v2 columns (`exchange`, `exchange_id`, `unit`, `provider`, `source_time`, `observed_at_utc`, `session_ist`, `session_date_ist`, `session_day`, `fetch_id`, `revision_id`, `timestamp_provenance`, `event_kind`), `live_snapshot_migrations`, `live_snapshot_coverage`, and unique deduplication index `(ipo_id, session_date_ist, category, provider, fetch_id, revision_id)`.
  - Backfill of legacy v1 rows with `timestamp_provenance = 'legacy_unknown'` and `event_kind = 'legacy'`.
  - IST session classification (`classify_ist_session`) supporting pre-market, intraday, close, extended hours, extended >3-day sessions, holidays (`live/_util.py`), and late arrivals.
  - Deterministic `as_of` reads (`read_events`, `latest_as_of`, `day_figures`) filtering strictly by `COALESCE(observed_at_utc, taken_at) <= as_of_utc`.
  - Daily coverage ledger (`record_coverage`, `record_fetch_coverage`, `read_coverage`, `detect_coverage_gaps`) and immutable dated Parquet + JSON manifest exports (`export_parquet`, hard-link no-overwrite).
- Updated `src/ipo_radar/live/nse.py`, `src/ipo_radar/live/chittorgarh.py`, `src/ipo_radar/schema.py` (`Sourced.source_timestamp`, `Sourced.unit`, `LiveIPO.exchange`, `LiveIPO.exchange_id`), and `src/ipo_radar/live/merge.py` to populate provenance and call `snapshots.record` / `snapshots.record_fetch_coverage`.
- Added `docs/SNAPSHOT_COLLECTION.md` and `docs/COVERAGE_LEDGER.md`.
- Added Task 02 tests in `tests/test_live_snapshots.py`.

## 3. Relevant Commit References

- **Implementation commit (combined with Tasks 01 and 03):** `58c4c4d813b4594fc002716b2be29e455d3233eb` (`58c4c4d`, Complete Tasks 01-03: baseline, snapshot v2 pipeline, and GMP retirement)

## 4. Files Changed

Attributed to Task 02 within `58c4c4d`:
- `src/ipo_radar/live/snapshots.py`
- `src/ipo_radar/live/_util.py`
- `src/ipo_radar/live/nse.py`
- `src/ipo_radar/live/chittorgarh.py`
- `src/ipo_radar/live/merge.py`
- `src/ipo_radar/schema.py`
- `docs/SNAPSHOT_COLLECTION.md`
- `docs/COVERAGE_LEDGER.md`
- `tests/test_live_snapshots.py`

## 5. Tests and Actual Results

### Independently verified on current checkout (`2026-12-12`):
- `tests/test_live_snapshots.py` exercises idempotent double migration, injected migration rollback to clean v1 + recovery, pre-migration backup restore, retry dedupe vs distinct unchanged fetches, out-of-order corrections with earlier `as_of` isolation, extended sessions/holidays/late arrivals, double lifecycle replay determinism, immutable Parquet export (`FileExistsError` on overwrite), and missed trading-session gap detection.
- Independent review before Task 04.1 identified two gaps:
  1. `live/merge.py:fetch_all` raised `SourceError` on total two-provider outage before calling `snapshots.record_fetch_coverage` (remediated in Task 04.1).
  2. Local `$IPO_RADAR_CONFIG/state.sqlite` was still at `schema_version = 1` (968 rows) and had not yet been migrated/verified end-to-end with a dry-run readiness check (remediated in Task 04.1).

### Cannot be independently verified:
- Standalone pre-Task-03 test results for Task 02 alone (squashed in `58c4c4d`).
- Live prospective observations from NSE/Chittorgarh feeds (prospective collection has not started yet; `docs/COVERAGE_LEDGER.md` marks it **Pending**).

## 6. Acceptance Criteria

- [x] Additive v2 SQLite migration with idempotent re-runs and atomic rollback on failure.
- [x] Legacy v1 rows preserved and tagged `timestamp_provenance = 'legacy_unknown'`.
- [x] Deduplication of retries without deleting unchanged readings from distinct fetches.
- [x] Deterministic `as_of` isolation preventing earlier queries from seeing later corrections.
- [x] Immutable dated Parquet export with SHA-256 manifest and explicit coverage gaps.
- [x] Backup/restore and collection procedure documented (`docs/SNAPSHOT_COLLECTION.md`).
- [ ] Total-outage coverage recording in `live/merge.py`: **Defect found** -> fixed in Task 04.1.
- [ ] Live prospective collection window: **Pending** authorized live collection start.

## 7. Outstanding Limitations

- Prospective v2 live capture has not started yet (`2026-11-04` to `2026-12-12` recorded as `missed` in `docs/COVERAGE_LEDGER.md`).
- Live NSE/Chittorgarh parser behavior against current upstream HTML/JSON cannot be verified offline (only tested against saved fixtures in `tests/fixtures/live/`).

## 8. Rollback Procedure

- Restore pre-migration v1 database from private backup `~/.config/ipo-radar/backups/state.sqlite.pre-task01.20261212T060412Z.bak` using SQLite online `backup()` API (removing `-wal`/`-shm` sidecars first).
- Revert `snapshots.py` / `merge.py` changes if needed (note `58c4c4d` bundles Tasks 01–03).

## 9. Dependencies for the Next Task

- Task 03 (`Retire GMP end to end`) builds on the v2 snapshot schema and `Sourced` / `LiveIPO` structures in `schema.py` and `live/merge.py`.

## 10. Final Decision

**PASS (with Task 04.1 remediation for total-outage coverage recording and pending live collection)** — Core snapshot v2 store, migration, rollback, `as_of` isolation, and immutable exports are verified by offline tests; live prospective coverage awaits authorized collection.
