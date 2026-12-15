# Shadow Market Session Scheduler (`SHADOW_SCHEDULER.md`)

> **Status:** Task 08B.1 & Task 08B.1.1 offline scheduling, market-context parity, timestamp integrity, and shadow inference integration complete. **Live collection and automatic background services remain disabled** until explicit Task 08B.2 operator activation.

---

## 1. Architecture Overview

The Market Session Scheduler coordinates deterministic, timezone-aware prospective shadow inference across [`src/ipo_radar/model/scheduler.py`](../src/ipo_radar/model/scheduler.py) (pure calendar and trigger rules) and [`src/ipo_radar/live/shadow_scheduler.py`](../src/ipo_radar/live/shadow_scheduler.py) (SQLite lease coordination, snapshot replay, model invocation, and redacted operational telemetry).

```text
  Asia/Kolkata MarketCalendar (ist-exchange-calendar-2026-v1)
                       │
                       ▼
      IPOScheduleResolution (cutoffs.compute_issue_cutoffs)
                       │
                       ▼
     CollectionOrchestrator (synthetic/replay offline)
                       │
                       ▼
     SQLite Versioned Snapshots (as_of <= scheduled_cutoff_utc)
                       │
                       ▼
      Crash-Safe Lease Acquisition (shadow_scheduler.sqlite)
                       │
                       ▼
     Shared PIT Context (data.context.point_in_time_context)
       + ResearchCandidateBundle (07d.1-research-v1) + B1/B2
                       │
                       ▼
   ProspectiveLedgerStore (ACTIVE-enforced research_ledger.sqlite)
```

---

## 2. Calendar & Session Configuration

| Property | Value |
|---|---|
| **Calendar Version** | `ist-exchange-calendar-2026-v1` |
| **Calendar Source** | `ipo_radar.model.cutoffs` IST session boundary constants + configurable exchange holiday table |
| **Market Timezone** | `Asia/Kolkata` (`IST`, `UTC+05:30`) |
| **Internal Persistence** | `UTC` ISO-8601 (`+00:00`, timezone-aware `datetime` enforced) |
| **Index Close Boundary** | `15:30 IST` for `NIFTY50` and `INDIAVIX` in [`src/ipo_radar/data/context.py`](../src/ipo_radar/data/context.py) |
| **Configurable Holidays** | Loaded from `MarketCalendar(holidays=...)` or `[scheduler] holidays = [...]` in `$IPO_RADAR_CONFIG/config.toml` |

Official exchange holidays are **never** fabricated or guessed automatically; weekends are excluded natively and exchange holidays are explicitly configured via `MarketCalendar`.

---

## 3. Trigger Semantics & Edge-Case Handling

Five cutoff stages from `cutoffs.CUTOFF_STAGES` are scheduled per tracked IPO:

| Stage | IST Boundary | Window Behavior |
|---|---|---|
| `pre_open` | `09:45 IST` on first trading day | Baseline-anchored `B1`/`B2` (plus independent CQR for `IN_SME`) |
| `day1` | `17:30 IST` on session 1 | Session 1 close snapshot (`as_of <= cutoff`) |
| `day2` | `17:30 IST` on session 2 | Skipped cleanly (`shortened_issue_closed_on_day1`) on 1-day issues |
| `close` | `18:00 IST` on final session (`close_date`) | Primary ML/fallback cutoff; dynamically handles 1-day, 2-day, 3-day, and >3-day extended bidding |
| `pre_listing` | `09:00 IST` on `listing_date` | Strictly retrieves committed immutable `close` record (`reused_from_prediction_id`); returns `unavailable` (`missed_prediction_window`) if `close` was missed |

### Schedule State Machine

- **Upcoming / Opening / Intermediate / Final / Extended:** Computed dynamically via `cutoffs.trading_days_between(open_date, close_date, holidays=...)` — never assumes a fixed 3-day template.
- **Rescheduled IPOs:** Changes to `open_date`, `close_date`, or `listing_date` update pending triggers before commit (`rescheduled = True`); already-committed forecasts remain immutable.
- **Withdrawn / Cancelled IPOs:** Marked `withdrawn` or `cancelled`; all pending triggers stop immediately and no predictions are emitted.
- **Missing / Conflicting Schedules:** Missing dates yield `schedule_status = "unavailable"` (`missing_schedule` eligibility denominator); source disagreements or `close_date < open_date` yield `schedule_status = "uncertain"` (`invalid_data`).
- **Late Tolerance & Missed Windows:** Windows are `due` inside `[scheduled_cutoff_utc, scheduled_cutoff_utc + 3600s]` (strictly `< outcome_available_utc`). Past tolerance, `ShadowScheduler` records `missed_prediction_window` into `forecast_eligibility_ledger` and **never backfills**.

---

## 4. Execution Timestamp Semantics & Temporal Re-Evaluation

Cycle-start timestamps are **never** reused as prediction generation or commit timestamps after provider collection, retry backoffs, feature engineering, inference, or SQLite lock waits. Every execution records independent injectable UTC timestamps and `time.monotonic()` / `time.perf_counter()` elapsed durations in `telemetry.last_execution_timestamps`:

| Phase Field | When Captured | Semantics |
|---|---|---|
| `cycle_started_at_utc` | Entry of `ShadowScheduler.run_cycle()` | Scheduler cycle start |
| `provider_request_started_at_utc` | Immediately prior to provider fetch in `CollectionOrchestrator` | Network/synthetic call start |
| `provider_response_completed_at_utc` | Immediately after provider response returns (before snapshot write) | Provider response arrival |
| `observation_available_utc` | Post-fetch UTC clock attached to accepted observations / snapshot rows | Observation availability (`source_and_observed` / `observed_only`) |
| `feature_generation_completed_at_utc` | Immediately after `RB7._prepare_model_matrix()` finishes | Point-in-time feature assembly completion |
| `forecast_generated_at_utc` | Immediately after model/baseline prediction outputs are computed | Authored `predicted_at_utc` on `ProspectiveForecastRecord` |
| `ledger_persistence_write_attempted_at_utc` | Inside SQLite `BEGIN IMMEDIATE` transaction right before `INSERT` | Persisted `committed_at_utc` (post lock acquisition, pre-fsync commit; **not** claimed as exact post-commit completion) |
| `operation_completed_at_utc` | Strictly after `COMMIT` returns to `ShadowScheduler` | End-of-stage persistence completion in telemetry & lease close |

### Dual-Point Deadline Enforcement

1. **At forecast generation (`predicted_at_utc`):** Checked against `scheduled_cutoff_utc + 3600s` and `listing_outcome_available_utc`.
2. **At ledger persistence (`committed_at_utc`):** Re-evaluated inside `ProspectiveLedgerStore.record_shadow_prediction(..., enforce_commit_deadline=True)` via [`validate_forecast_temporal_integrity`](../src/ipo_radar/model/prospective.py). If slow retries or lock contention cause `committed_at_utc` to cross the 3600s deadline (`late_missed_window`), cross `outcome_available_utc` (`post_outcome_backfill`), or jump backwards > `60s` (`impossible_timestamp_ordering`), the record is persisted with `primary_eval_eligible = False` (`missed_prediction_window`), never promoted to primary evidence, and `universe_denominator` remains preserved.

---

## 5. Structured Error Classification & Failure Visibility

Broad `except Exception` blocks that previously masked programming errors as missing data were eliminated in Task 08B.1.1:

- **Expected Data-Quality Fallbacks (explicit `fallback_used = True` / logged reasons):**
  - `missing_market_data`, `empty_market_history`, `stale_market_data` (`market_context_stale_or_missing`), `missing_provider_observations`.
- **Unexpected Internal / Contract / Schema Errors (`inference_skipped = True`, `fallback_used = False`):**
  - `invalid_input_schema` (missing required columns like `close` or `symbol`), `incompatible_feature_contract` / `SchemaMismatchError`, `SchedulerInternalError`, and unexpected `AttributeError` / `TypeError` / `KeyError` / `ValueError`.
  - Logged as redacted structured diagnostics (`failure_category`, `component`, `experiment_id`, `canonical_ipo_id`, `stage`, `error`, `inference_skipped`, `fallback_used`), incremented in `telemetry.internal_errors_count`, recorded in ledger audit event `SCHEDULER_INTERNAL_ERROR`, and flagged in `evaluate_readiness()` so broken code cannot report `scheduler_configured: ok`.

---

## 6. Exactly-Once Coordination, Recovery & Storage

Operational scheduler state lives in a private SQLite database isolated from both `state.sqlite` and `research_ledger.sqlite`:

- **Scheduler DB:** `$IPO_RADAR_CONFIG/shadow_scheduler.sqlite` (`0o600`, WAL mode, `BEGIN IMMEDIATE` bounded lock-retry backoff).
- **Tables:**
  - `scheduler_window_leases`: `(experiment_id, canonical_ipo_id, market_segment, requested_stage)` lease lock with `lease_expires_utc` TTL so crashed workers never permanently block a due window.
  - `scheduler_ipo_schedules`: Last resolved schedule per `canonical_ipo_id` for outage continuity and reschedule detection.
  - `scheduler_telemetry_state` & `scheduler_telemetry_events`: Private redacted operational heartbeats, latencies, phase timestamps, diagnostics, and recovery events.
- **Restart Recovery (`ShadowScheduler.recover`):**
  1. Reconciles any lease whose forecast already committed in `research_ledger.sqlite` (`status = 'committed'`).
  2. Marks any expired window (`now_utc > late_deadline_utc` or `>= outcome_available_utc`) as `missed` and logs `missed_prediction_window` (preserving universe denominators without backfilling).
  3. Releases expired `claimed` leases from crashed workers so eligible work resumes immediately.
  4. Authoritative uniqueness still rests on `research_ledger.sqlite` (`UNIQUE (experiment_id, canonical_ipo_id, market_segment, requested_stage)`), ensuring all losing concurrent writers receive the identical committed record.

---

## 7. Private Scheduler CLI Reference (Offline)

```bash
# Inspect read-only scheduler state, leases, calendar config, and telemetry
ipo research scheduler status --json

# Inspect read-only IST/UTC schedule plan and provider polling decision
ipo research scheduler plan --json

# Run accelerated >=10-day synthetic market simulation in an isolated temp directory
ipo research scheduler simulate --days 10 --json

# Run and verify all 36 simulation invariants (exits non-zero on failure)
ipo research scheduler verify --days 10 --json
```

> **Note:** No systemd services, cron jobs, or background daemons are installed automatically in Task 08B.1 / 08B.1.1.
