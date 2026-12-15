# Provider Timestamp Semantics & Freshness Policy (`PROVIDER_FRESHNESS.md`)

> **Implementations:** [`src/ipo_radar/live/nse.py`](../src/ipo_radar/live/nse.py) | [`src/ipo_radar/live/chittorgarh.py`](../src/ipo_radar/live/chittorgarh.py) | [`src/ipo_radar/live/provider_verify.py`](../src/ipo_radar/live/provider_verify.py) | [`src/ipo_radar/model/scheduler.py`](../src/ipo_radar/model/scheduler.py)

---

## 1. Provider Timestamp Semantics

All Indian IPO market timestamps are anchored in **`Asia/Kolkata` (IST, UTC+05:30)** and normalized to **UTC (`+00:00`)** via `cutoffs.normalize_utc(...)`:

| Provider | Raw Field | Example Raw Value | Parsed IST (`Asia/Kolkata`) | Normalized UTC | Missing / Invalid Handling |
|---|---|---|---|---|---|
| **NSE** (`/api/ipo-bid-details`) | `updateTime` | `Updated as on 14-Dec-2026 11:08:20 hrs` | `2026-12-14T11:08:20+05:30` | `2026-12-14T05:38:20+00:00` | Absent/`""`/`"-"` leaves `source_timestamp = None`; non-empty unparseable string raises `SourceError` (`unsupported_schema`) |
| **NSE** (`/api/ipo-current-issue`) | *(none)* | — | — | `source_timestamp = None` | Fetch time (`fetched_at`) is recorded separately and **never** substitutes for missing `source_timestamp` |
| **Chittorgarh** (`ipoBiddingDetails`) | `bid_date` | `Dec 11, 2026 17:07` | `2026-12-11T17:07:00+05:30` | `2026-12-11T11:37:00+00:00` | Missing or unparseable `bid_date` raises `SourceError` (`unsupported_schema`) |

### Strict Separation of Fetch Time vs. Observation Time

- `Sourced.source_timestamp` carries the **provider-reported observation timestamp** (`None` when the provider omitted a timestamp).
- `Sourced.fetched_at` carries when our HTTP client sampled/fetched the reading.
- `provider_verify._inspect_ipo_rows()` evaluates observation age **strictly** from `Sourced.source_timestamp` — never falling back to `Sourced.fetched_at`. If an active bidding IPO reports subscription figures with zero valid `source_timestamp`s (`missing_timestamp_on_open_count > 0`), verification fails as `incomplete_response`.

---

## 2. Task 08G Timestamp Discrepancy Root Cause

Task 08G reported Chittorgarh's timestamp simultaneously as `2026-12-11T12:24:00+00:00` and `2026-12-11 17:07 IST`. These are not equivalent (`12:24 UTC = 17:54 IST`; `17:07 IST = 11:37 UTC`).

**Root cause (code aggregation + documentation conflation):**
1. **`_inspect_ipo_rows()` pooled closed and active rows:** `provider_verify.py` previously collected `obs_timestamps` from **all** IPO rows (including closed IPOs) and took `max(obs_timestamps)`. On `2026-12-14`, Chittorgarh's recently closed `2026-12-11` IPOs (`Aditya Creative Ornaments`, `bid_date = "Dec 11, 2026 17:54"` -> `2026-12-11T12:24:00+00:00`) were 47 minutes newer than its 5 **active** IPOs (`Atomberg`, `OYO`, `Lalbaba`, `Social Worth`, `Govindah`, all `bid_date = "Dec 11, 2026 17:07"` -> `2026-12-11T11:37:00+00:00`).
2. **Documentation conflation:** Task 08G inspected an active IPO's HTML (`Dec 11, 2026 17:07`) and juxtaposed it with the aggregate `latest_observation_utc` (`2026-12-11T12:24:00+00:00`) from `provider_verification.json`, which had been selected from the closed IPO row.

**Fix:** `_inspect_ipo_rows()` now separates active, upcoming, and closed/listed IPO observations, computes `latest_observation_utc` / `latest_observation_ist` strictly from **active** IPO rows (while preserving `latest_closed_observation_utc` separately), and checks each active IPO individually (`stale_active_ipo_count`, `oldest_active_observation_utc`) so neither closed rows nor a single fresh active row can mask stale active IPOs.

---

## 3. Verification Dimensions (A–F) & Session Cases

| Dimension | Field / Mechanism | Behavior |
|---|---|---|
| **A. Network connectivity** | `connectivity_ok`, `_classify_exception` | `401`/`403` -> `not_authorized`; `429` -> `rate_limited`; `5xx`/timeout -> `temporarily_unavailable` |
| **B. Parser compatibility** | `parser_compatible`, `stats.parser_failures`, `canonical_ids_valid` | Schema changes, invalid numbers, unreadable timestamps -> `unsupported_schema` |
| **C. Provider observation freshness** | `latest_observation_utc` / `_ist`, `latest_closed_observation_utc` | Active vs closed timestamps tracked separately |
| **D. Active IPO freshness** | `active_ipo_freshness`, `stale_active_ipo_count`, `oldest_active_observation_utc` | Every active IPO must satisfy `age_seconds <= 64800.0` (`18.0h`) |
| **E. Market session availability** | `market_session` (`session_phase`, `is_trading_day`, `is_holiday`, `is_weekend`) | Derived from `MarketCalendar` (`Asia/Kolkata`); distinguishes `pre_market`, `active_bidding`, `after_market`, `weekend`, `exchange_holiday` |
| **F. Prediction eligibility** | `scheduler.resolve_ipo_schedule`, `ShadowScheduler`, `readiness --strict` | Governs cutoff window state (`due`, `pending`, `expired_missed`) and activation gate |

### Edge-Case Policy Preserved (No Silent Policy Weakening)

- **Strict 18-hour threshold preserved:** `DEFAULT_STALE_OBSERVATION_SECONDS = 64800.0` (`18.0h`) remains unchanged.
- **Friday observations on Monday:** Rejected as `stale_data` (`> 18.0h`). During active Monday bidding (`10:00`–`17:00 IST`), Friday observations are stale under both wall-clock age and trading-session semantics.
- **Weekends & Exchange Holidays:** Reported in `market_session.session_phase` without silently relaxing the 18h activation gate. (If an operator later wants a weekend/holiday pre-market policy adjustment allowing Friday close observations prior to `10:00 IST` on the next trading day, that requires an explicit policy review — never a silent threshold relaxation.)
- **Closed IPOs & Zero Active IPOs:** When `active_bidding_count == 0`, historical closed IPO timestamps no longer falsely trigger `stale_data`; status cleanly resolves to `healthy_no_active_ipos`.
- **Upcoming IPOs without subscriptions:** Legitimately have empty `sub` and never count toward `missing_sub_on_open_count` or `stale_data`.
- **Mixed active freshness:** If 1 active IPO is fresh and 1 active IPO is stale, `stale_active_ipo_count == 1` and `status == "stale_data"`.
