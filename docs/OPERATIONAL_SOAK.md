# Seven-Day Operational Soak Guide (`OPERATIONAL_SOAK.md`)

> **Implementation:** [`src/ipo_radar/live/soak.py`](../src/ipo_radar/live/soak.py) + `shadow_scheduler.sqlite` (`SCHEMA_VERSION = 2`) | **CLI:** `ipo research soak`

---

## 1. Strict Genuine-Evidence Rules

1. **Wall-Clock Provenance Only:** `SoakTracker` accepts `clock_provenance = "wall_clock"` exclusively. Any simulated, accelerated, virtual, or synthetic clock provenance raises `SoakValidationError`.
2. **Simulations Never Satisfy Soak:** `ipo research scheduler verify --days 10 --json` tests 10+ accelerated virtual days in isolation and always keeps `operational_soak_complete: false`.
3. **Elapsed Time Alone Is Insufficient:** A run remains `"pending"` after `>= 7.0` real calendar days if `qualifying_live_bidding_sessions < 1` (e.g., quiet market week with zero open IPOs) until at least one genuine active bidding session occurs with verified provider observations and persisted snapshots.
4. **Explicit Downtime & Sleep Accounting:** Gaps exceeding `heartbeat_gap_threshold_seconds` (`5400s` / 90 minutes) and trailing offline gaps are persisted in `scheduler_soak_downtime_gaps` (`sleep_or_disconnect`), while backwards clock jumps log as `clock_jump`. Exceeding `max_downtime_gap_ratio` (`0.25`) blocks sign-off (`"failed"`).

---

## 2. Persistent Soak Tables (`shadow_scheduler.sqlite` v2)

Additive v1 -> v2 schema migration adds:
- `scheduler_soak_runs`: `soak_id`, `experiment_id`, `status` (`active` / `stopped` / `verified`), `clock_provenance`, `started_at_utc`, `stopped_at_utc`, `last_heartbeat_utc`, `thresholds_json`.
- `scheduler_soak_heartbeats`: per-cycle real-clock heartbeats recording `cycle_ok`, `active_bidding_ipos`, `provider_ok`, `lock_failures`, `internal_errors`, and `qualifying_live_session`.
- `scheduler_soak_downtime_gaps`: immutable record of `gap_start_utc`, `gap_end_utc`, `duration_seconds`, and `classification`.

---

## 3. Quantitative Acceptance Thresholds

```json
{
  "min_elapsed_days": 7.0,
  "min_qualifying_live_bidding_sessions": 1,
  "min_verified_provider_cycles": 1,
  "max_unresolved_integrity_failures": 0,
  "max_duplicate_authoritative_forecasts": 0,
  "max_database_lock_failures": 0,
  "max_internal_errors": 0,
  "heartbeat_gap_threshold_seconds": 5400.0,
  "max_downtime_gap_ratio": 0.25
}
```

Verification also checks read-only integrity of `research_ledger.sqlite`, `shadow_scheduler.sqlite`, and `state.sqlite` (`snapshots_since_start > 0`).

---

## 4. CLI Usage

```bash
# Preview start thresholds safely without creating/mutating shadow_scheduler.sqlite
ipo research soak start --experiment-id EXP_08B2_PRIMARY --dry-run --json

# Read-only quantitative progress check (0 mutations)
ipo research soak status --json
ipo research soak verify --dry-run --json

# Authorized Mode B start, verification after >= 7 days & >= 1 live IPO session, export, and stop
ipo research soak start --experiment-id EXP_08B2_PRIMARY --json
ipo research soak verify --json
ipo research soak report --out <CONFIG_DIR>/exports/soak_report.json --json
ipo research soak stop --json
```
