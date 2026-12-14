# Task 08G.1 — Market Data Recovery, Provider Freshness, and Activation Resumption (`TASK_08G_1.md`)

> **Status:** `DATA RECOVERY COMPLETE — ACTIVATION PENDING`  
> **Handoff:** [`handoffs/TASK_08G_1.md`](handoffs/TASK_08G_1.md) | **Details:** [`PROVIDER_FRESHNESS.md`](PROVIDER_FRESHNESS.md) | [`MARKET_DATA_RECOVERY.md`](MARKET_DATA_RECOVERY.md)

---

## 1. Summary of Investigation & Code Changes

1. **Timestamp Discrepancy Resolved ([`src/ipo_radar/live/provider_verify.py`](../src/ipo_radar/live/provider_verify.py)):**
   - Confirmed `17:07 IST = 11:37 UTC` (Chittorgarh's 5 **active** IPOs) and `12:24 UTC = 17:54 IST` (Chittorgarh's **closed** `2026-12-11` IPO `Aditya Creative Ornaments`).
   - Fixed `_inspect_ipo_rows()` so active, upcoming, and closed/listed IPO timestamps are tracked separately (`latest_observation_utc` reflects active rows only, with `latest_closed_observation_utc` separate) and every active IPO is checked individually (`stale_active_ipo_count`, `oldest_active_observation_utc`) so closed or fresh active rows never mask stale active rows.
2. **Strict Observation Timestamp & Timezone Semantics ([`src/ipo_radar/live/nse.py`](../src/ipo_radar/live/nse.py), [`src/ipo_radar/live/chittorgarh.py`](../src/ipo_radar/live/chittorgarh.py), [`src/ipo_radar/live/snapshots.py`](../src/ipo_radar/live/snapshots.py), [`src/ipo_radar/live/provider_verify.py`](../src/ipo_radar/live/provider_verify.py)):**
   - Switched provider/snapshot `IST` definitions to `ZoneInfo("Asia/Kolkata")`.
   - Enforced `Sourced.source_timestamp` in `_inspect_ipo_rows()` so local `fetched_at` never silently substitutes for missing provider timestamps (`missing_timestamp_on_open_count` -> `incomplete_response`).
   - Rejected non-empty unparseable NSE `updateTime` values as `SourceError` (`unsupported_schema`), and added `market_session` phase metadata without relaxing the strict `18.0h` freshness gate.
3. **Authoritative Exchange Calendar & Market History Recovery ([`src/ipo_radar/model/scheduler.py`](../src/ipo_radar/model/scheduler.py), [`src/ipo_radar/data/indices.py`](../src/ipo_radar/data/indices.py), [`src/ipo_radar/data/context.py`](../src/ipo_radar/data/context.py), [`src/ipo_radar/live/readiness.py`](../src/ipo_radar/live/readiness.py), [`src/ipo_radar/live/runtime.py`](../src/ipo_radar/live/runtime.py)):**
   - Added verified 2026 NSE Capital Market holidays (`NSE_2026_HOLIDAYS`, `NSE_2026_SPECIAL_TRADING_DAYS` including `2026-11-08` Muhurat Trading) and `config_dir` isolation in `load_market_calendar()`.
   - Implemented `sync_missing_market_indices()` with private backup (`0o600`), overlap conflict verification (`<= 0.5%`), date/value validation, atomic Parquet/JSON replacement, and idempotency; recovered all `41` `NIFTY50` and `40` `INDIAVIX` sessions through `2026-12-11` (`0` missing sessions remaining; `index_readiness.status = "fresh"`).
   - Tightened `_trailing_window_has_gap()` so missing trading sessions inside trailing windows are never silently permitted when exchange calendar holidays are supplied.
4. **Regression Coverage ([`tests/test_task08g_1.py`](../tests/test_task08g_1.py)):**
   - Added 26-scenario offline regression suite covering IST/UTC conversions, date boundaries, closed/active/mixed freshness, missing/invalid/future timestamps, fetch-time non-substitution, holiday vs missing-session detection, incremental recovery, conflict/failure safety, atomic writes, feature math parity, and strict readiness rejection.

---

## 2. Live Verification & Strict Readiness Outcome

- **Live Provider Verification (`2026-12-14T05:40:45+00:00` / `11:10:45 IST`, `EXIT=1`):**
  - `nse`: **`healthy`** (`12` rows: `4` active, `2` upcoming, `6` closed; active timestamps `2026-12-14T05:36:37+00:00` to `2026-12-14T05:38:20+00:00` / `11:06:37`–`11:08:20 IST`, `145.62s`–`248.62s` old).
  - `chittorgarh`: **`stale_data`** (`34` rows: `5` active, `13` upcoming, `16` closed; all `5` active IPOs serving Friday `Dec 11, 2026 17:07` -> `2026-12-11T11:37:00+00:00`, `237,825.62s` / `66.06h` old; closed IPOs at `2026-12-11T12:24:00+00:00` / `17:54 IST`).
  - `index_readiness`: **`fresh`** (`recent_history_complete: true`, `NIFTY50` `5,439` rows and `INDIAVIX` `4,204` rows through `2026-12-11`, `0` missing sessions).
- **Strict Readiness (`EXIT=2`, `network_calls: 0`):**
  - `ready_for_offline_simulation: true`, `ready_for_experiment_registration: true`, `ready_for_operator_activation: false`.
  - Blockers: `insufficient_provider_verification_evidence` (Chittorgarh stale), `no_registered_experiment`.
  - Advisories: `restore_verification_not_recorded_in_metadata`, `operational_soak_not_started`, `no_genuine_prospective_records`, `insufficient_evaluation_evidence` (`market_index_history_stale` cleared).
- **Activation Gate Respected:** `EXP_08B2_PRIMARY` was not created/activated, operational soak was not started, and live scheduler polling was not launched.
