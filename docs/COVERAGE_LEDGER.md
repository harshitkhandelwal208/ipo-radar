# Live Snapshot Collection Coverage Ledger

Tracks daily authorized live snapshot collection windows, legacy captures, missed windows, market holidays, special trading sessions, and extended bidding sessions.

## Historical and Offline Engineering Windows

| Window (IST dates) | Status | Schema | Rows / Issues | Notes |
|---|---|---|---|---|
| `2026-11-02` to `2026-11-03` | `legacy_captured` | `v1` | 968 rows across 21 distinct `ipo_id`s | Pre-Task-01 local `$IPO_RADAR_CONFIG/state.sqlite` captures (`2026-11-02T07:00:12+00:00` to `2026-11-03T16:44:57+00:00`). Preserved on v2 migration with `timestamp_provenance = 'legacy_unknown'`; source timestamps and session boundaries unknown. |
| `2026-11-04` to `2026-12-13` | `missed` | n/a | 0 rows | Offline engineering period (Tasks 01–08B.2 Mode A preparation). Live collection has NOT started; zero synthetic or fabricated observations inserted into genuine storage. |

## Prospective Collection (`v2`, Authorized Live Captures)

- **Status:** **PENDING LIVE ACTIVATION** — preparation code is complete (`provider_verify.py`, `runtime.py`, `soak.py`, `backup.py`); authorized live collection starts only upon explicit operator execution of `docs/LIVE_ACTIVATION.md`.
- **Snapshot Storage State (`2026-12-13`):** `$IPO_RADAR_CONFIG/state.sqlite` remains at `SCHEMA_VERSION = 2` with `968` legacy snapshots (`0o644`, permission hardening to `0o600` scheduled as step 2 of authorized activation without touching existing records).
- **Operational Coverage Sequence (Mode B):**
  1. Prepare storage & verify backup restore (`ipo research storage init && ipo research storage repair-permissions && ipo research storage backup && ipo research storage verify-restore`).
  2. Run `ipo research collection verify-live --json` to persist expiring `provider_verification.json` and check live `nse`, `chittorgarh`, and NSE index close observations.
  3. Create, freeze, and activate the pre-registered prospective experiment (`EXP_08B2_*`), start soak tracking (`ipo research soak start`), and run scheduler (`ipo research scheduler run --live`).
  4. Monitor coverage & export dated Parquet snapshots + soak report cleanly (`ipo research soak report --json`) while preserving missed/paused window denominators in `forecast_eligibility_ledger`.

| Date (IST) | Status | Active Issues | Rows Added | Gaps / Holidays / Special Sessions | Export / Backup Manifest SHA-256 |
|---|---|---|---|---|---|
| _Pending_ | _pending_live_activation_ | — | — | — | Awaiting first authorized Task 08B.2 live collection run |
