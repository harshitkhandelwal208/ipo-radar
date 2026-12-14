# Seven-Day Local & Operational Soak Checklist (`SOAK_CHECKLIST.md`)

Status: **ENGINEERING COMPLETE / LIVE SOAK PENDING** (`soak.py` tracker and `ipo research soak` CLI implemented in Task 08B.2; genuine 7-day observation window starts only upon explicit live activation and cannot be satisfied by offline tests or simulation).

---

## Quantitative Health Thresholds (Enforced by `live/soak.py`)

| Gate / Metric | Required Threshold | Enforcement Rule |
|---|---|---|
| Clock Provenance | Strictly `"wall_clock"` | Simulated/accelerated/virtual clocks are rejected (`SoakValidationError`) |
| Elapsed Real Duration | `>= 7.0` real elapsed days (`>= 168.0` hours) | Measured `evaluated_at_utc - started_at_utc`; never accelerated |
| Qualifying Live Sessions | `>= 1` genuine live IPO bidding session | Requires verified provider observation (`provider_ok=True`) during active bidding (`active_bidding_ipos >= 1`); stays `pending` after 7+ days until observed |
| Verified Provider Cycles | `>= 1` completed healthy cycle | `provider_ok=True` and `cycle_ok=True` |
| Continuity / Downtime Gap Ratio | `<= 0.25` (`<= 25%`) | Gaps `> 5400s` between heartbeats/cycles logged into `scheduler_soak_downtime_gaps` (`sleep_or_disconnect` or trailing gap) |
| Database Integrity Failures | `0` unresolved | Verified read-only across `research_ledger.sqlite`, `shadow_scheduler.sqlite`, `state.sqlite` |
| Duplicate Authoritative Forecasts | `0` | Enforced by SQLite `UNIQUE` constraint and verified against telemetry |
| Database Lock Failures | `0` unresolved | Tracked across runtime & ledger retries |
| Internal Programming Errors | `0` | Any scheduler internal API/context error blocks verification |
| Persisted Live Snapshots | `>= 1` snapshot row since `started_at_utc` | Read-only check against `state.sqlite` |

---

## Pre-Soak Verification Checklist (Mode A Complete; Activation Pending)

- [ ] Execute storage init & permission hardening (`0700` dirs, `0600` DBs/sidecars) and verify backup + restore (`ipo research storage backup --json && ipo research storage verify-restore --json`).
- [ ] Run `ipo research collection verify-live --json` and confirm NSE, Chittorgarh, and market index check succeed cleanly.
- [ ] Run `ipo research experiments create`, `freeze`, and `activate`; confirm `ipo research readiness --json` reports `ready_for_shadow_logging: true` and `ready_for_live_collection: true`.
- [ ] Verify dry-run soak preview (`ipo research soak start --dry-run --json`) and run isolated fault injection (`ipo research scheduler fault-inject --json` -> `13/13` pass).
- [ ] Start genuine soak (`ipo research soak start --experiment-id <ID> --json`) and launch single-instance scheduler (`ipo research scheduler run --live`).

## Automated Soak Verification Drills (Offline Simulation + Isolated Fault Injection)

All fault drills are verified offline in temporary storage via `ipo research scheduler fault-inject --json` and `ipo research scheduler verify --days 10 --json`:

- [x] **Complete & Partial Provider Outage Drills** — Offline verified (`source_outage` recorded, `0` fabricated forecasts, surviving provider preserved).
- [x] **HTTP 429 & Malformed Markup/JSON Drills** — Offline verified (`rate_limited`, `unsupported_schema`).
- [x] **Stale Market Data & Missing Subscription Drills** — Offline verified (`stale_market_data`, causal B2 fallback on SME close).
- [x] **Lock Contention, Interrupted TX & Process Restart Drills** — Offline verified (`reclaimed_expired_leases`, zero duplicate forecasts).
- [x] **Corrupt Cache, Bundle Mismatch, Clock Jump & Concurrent Lock Drills** — Offline verified (`corrupt_temporary_cache` fails closed, `clock_jump` logged, concurrent startup rejected).
- [x] **Public Serving Isolation Drill** — Offline verified (GUI & `ipo live`/`ipo show` never expose shadow forecasts).

## Daily Genuine Soak Log (Days 1–7, Populated Only During Live Execution)

| Day | Date (IST) | Qualifying Bidding IPO? | Soak Status (`ipo research soak status --json`) | Downtime Gaps | Snapshot Rows Since Start | Duplicate / Lock Errors | Notes |
|---|---|---|---|---|---|---|---|
| 1 | PENDING | PENDING | `not_started` | — | — | — | Awaiting authorized Mode B start |
| 2 | PENDING | PENDING | — | — | — | — | |
| 3 | PENDING | PENDING | — | — | — | — | |
| 4 | PENDING | PENDING | — | — | — | — | |
| 5 | PENDING | PENDING | — | — | — | — | |
| 6 | PENDING | PENDING | — | — | — | — | |
| 7 | PENDING | PENDING | — | — | — | — | |

## Sign-off Gate

Run at or after Day 7 only with real wall-clock operational evidence:

```bash
ipo research soak status --json
ipo research soak verify --json
ipo research soak report --out <CONFIG_DIR>/exports/soak_report_day7.json --json
ipo research storage backup --json
ipo research storage verify-restore --json
```
