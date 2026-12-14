# Task 08G.1 Handoff — Market Data Recovery, Provider Freshness, and Activation Resumption (`TASK_08G_1.md`)

- **Task:** 08G.1 — Market Data Recovery, Provider Freshness Audit & Live Activation Resumption
- **Date (UTC):** `2026-12-14` (`10:58`–`11:25 IST`)
- **Final State:** **`DATA RECOVERY COMPLETE — ACTIVATION PENDING`**

---

## 1. Observed Evidence Across All 21 Handoff Items

1. **Timestamp discrepancy root cause:**
   - `_inspect_ipo_rows()` in [`src/ipo_radar/live/provider_verify.py`](../../src/ipo_radar/live/provider_verify.py) previously pooled timestamps across **all** IPO rows (active + closed) and took `max()`. On `2026-12-14`, Chittorgarh's closed `2026-12-11` IPO (`Aditya Creative Ornaments`, raw `bid_date = "Dec 11, 2026 17:54"`) normalized to `2026-12-11T12:24:00+00:00`, masking the 5 active IPOs (`Atomberg`, `OYO`, `Lalbaba`, `Social Worth`, `Govindah`, raw `bid_date = "Dec 11, 2026 17:07"` -> `2026-12-11T11:37:00+00:00`). Task 08G docs conflated the active HTML time (`17:07 IST`) with the aggregate `latest_observation_utc` (`12:24 UTC`).
2. **Corrected UTC and IST timestamps:**
   - Chittorgarh active IPOs: `2026-12-11T11:37:00+00:00` (`2026-12-11T17:07:00+05:30`).
   - Chittorgarh closed IPO (`Aditya Creative Ornaments`): `2026-12-11T12:24:00+00:00` (`2026-12-11T17:54:00+05:30`).
   - NSE active IPOs (`2026-12-14` verification): `2026-12-14T05:36:37+00:00` (`11:06:37+05:30`) to `2026-12-14T05:38:20+00:00` (`11:08:20+05:30`).
3. **Provider freshness audit findings:**
   - Fixed `_inspect_ipo_rows()` to read `Sourced.source_timestamp` strictly (never substituting local `fetched_at`; missing timestamps on open IPOs fail as `incomplete_response`), separate active vs. closed/upcoming observations, evaluate every active IPO individually (`stale_active_ipo_count`, `oldest_active_observation_utc`), use `ZoneInfo("Asia/Kolkata")` across `nse.py`/`chittorgarh.py`/`snapshots.py`, reject unparseable non-empty NSE `updateTime` as `unsupported_schema`, and expose `market_session` phase metadata while preserving the strict `18.0h` threshold.
4. **Market history missing sessions before recovery:**
   - Using verified NSE `/api/holiday-master?type=trading` (`CM` holidays `2026-10-20`, `2026-11-10`, `2026-11-24`, plus `2026-11-08` Diwali Muhurat Trading special Sunday session), true missing sessions to `2026-12-11` were **`41`** for `NIFTY50` (`2026-10-14`..`2026-12-11`, `40` prior to `live_indices.json` `2026-12-11`) and **`40`** for `INDIAVIX` (`2026-10-15`..`2026-12-11`, `39` prior to `2026-12-11`).
5. **Market history recovered sessions:**
   - Backed up original `data/processed/indices.parquet` (`46,138` rows, SHA-256 `198c77b997c136382187144a75f31d985b6cdc017e3c7934e30535d7778f3840`) to `$IPO_RADAR_CONFIG/backups/indices.parquet.20261214T054024Z.bak`.
   - Recovered **`41`** `NIFTY50` sessions (`5,398 -> 5,439` rows) and **`40`** `INDIAVIX` sessions (`4,164 -> 4,204` rows) = **`81`** total rows via NSE `/api/historicalOR/indicesHistory` and `/api/historicalOR/vixhistory` with `<= 0.5%` overlap verification (`0.0000%` `NIFTY50`, `0.0342%` `INDIAVIX` max diff) and atomic replacement (new SHA-256 `3cecdd8d7b7db8cb14fad5116b6ead824436e701646937b83eebf5e9488dfd00`).
6. **Remaining missing sessions:**
   - **`0`** missing trading sessions for both `NIFTY50` and `INDIAVIX`; `inspect_market_index_readiness()` reports `status: "fresh"`, `recent_history_complete: true`, `recent_20d_ok: true`, `recent_60d_ok: true`, `missing_sessions_in_last_95d: 0`.
7. **Index feature mathematical validation:**
   - Verified `idx_ret_5d`, `idx_ret_10d`, `idx_ret_20d` (percent change over `k` trailing closes), `idx_vol_20d` (`ddof=1` stdev of 20 log returns * `sqrt(252)` * `100`), `idx_drawdown_60d` (`<= 0` percent off 60-session peak), and `vix_level`. Fixed `_trailing_window_has_gap()` in [`src/ipo_radar/data/context.py`](../../src/ipo_radar/data/context.py) so calendar-aware mode rejects any missing trading session inside trailing windows rather than silently permitting up to 4 missing days under `max_gap_weekdays=5`. Live `point_in_time_context("IN_MAIN")` (`as_of = 2026-12-11`): `status="ok"`, `stale=False`, `idx_ret_5d=0.8674`, `idx_ret_10d=1.2286`, `idx_ret_20d=2.4603`, `idx_vol_20d=16.1344`, `idx_drawdown_60d=-0.8747`, `vix_level=14.85`.
8. **Point-in-time leakage verification:**
   - `filter_indices_as_of()` enforces `15:30 IST` (`10:00 UTC`) same-day close availability and `point_in_time_context(..., open_date=...)` strictly filters `date < open_date`, matching `add_context()` and `compute_extended_market_features()` in deterministic parity tests.
9. **NSE live verification (`2026-12-14T05:40:45.621517+00:00` / `11:10:45 IST`):**
   - `status: "healthy"`, `connectivity_ok: true`, `parser_compatible: true`, `12` rows (`4` active, `2` upcoming, `6` closed), `0` parser failures, active observations `2026-12-14T05:36:37+00:00`–`05:38:20+00:00` (`11:06:37`–`11:08:20 IST`, `145.62s`–`248.62s` old).
10. **Chittorgarh live verification (`2026-12-14T05:40:45.621517+00:00` / `11:10:45 IST`):**
    - `status: "stale_data"` (`verify-live` exited `1`, `verified: false`), `connectivity_ok: true`, `parser_compatible: true`, `34` rows (`5` active, `13` upcoming, `16` closed), `0` parser failures, `0` skipped pages; all `5` active IPOs still served `Dec 11, 2026 17:07` (`2026-12-11T11:37:00+00:00` / `17:07:00 IST`, `237,825.62s` / `66.06h` old); closed `Dec 11` IPOs at `2026-12-11T12:24:00+00:00` (`17:54:00 IST`).
11. **Experiment registration status:**
    - `0` experiments registered (`EXP_08B2_PRIMARY` not created/frozen/activated because live provider gate did not pass).
12. **Strict readiness result (`ipo research readiness --experiment-id EXP_08B2_PRIMARY --strict --json`):**
    - Exit `2` (`network_calls: 0`), `ready_for_offline_simulation: true`, `ready_for_experiment_registration: true`, `ready_for_shadow_logging: false`, `ready_for_live_collection: false`, `ready_for_operator_activation: false`.
    - Blockers: `["insufficient_provider_verification_evidence", "no_registered_experiment"]`.
13. **Initial live collection result:**
    - Not executed (halted cleanly at `verify-live` / strict readiness gate).
14. **Genuine observation count:**
    - `0` prospective observations (`968` legacy historical snapshots preserved in `state.sqlite`).
15. **Genuine prospective forecast count:**
    - `0` (`prospective_forecasts: 0`, `eligibility_records: 0`).
16. **Scheduler running status:**
    - Idle / not running (`runtime_lock.lock_held: false`, `scheduler_state: "idle"`).
17. **Soak start timestamp:**
    - Not started (`soak_status: "not_started"`).
18. **Earliest possible soak verification timestamp:**
    - `soak_start_utc + 7.0 days` once activated and started (requiring `>= 1` qualifying live bidding session, `<= 0.25` downtime gap ratio, `0` integrity/lock/duplicate failures).
19. **Complete test results:**
    - See Section 2 below (focused suite, full Python suite, GUI tests + build, `git diff --check`).
20. **Protected artifact checksums (all 4 verified unchanged):**
    - `models/bundle.joblib`: `eae5ac9a311c458200041c50577425530035f9b0ec5d58dd2f40d549d9dff190`
    - `data/processed/ipos.audited-v2.parquet`: `9b319ffcd14c80ccc93b6903f5765f432bc0f545e13f0f0c4a2c02b8b64eeacb`
    - `research_bundle.joblib`: `c1af636ea4de11838c3716c5e072e8de9d23d883262f541786dec2b98ffaa740`
    - `bundle_manifest.json`: `ad27870af031c8b09ee288fbdab60256aa65491bb2820df726c87ca9d9f0cfec`
21. **Remaining blockers and recommendations:**
    - Only external provider blocker remains: Chittorgarh serving stale `2026-12-11 17:07 IST` subscription snapshots for active IPOs.
    - Next verification opportunity: re-run `.venv/bin/ipo research collection verify-live --json` once during later today's active/post-close window (`2026-12-14` `15:00`–`18:00 IST`) or tomorrow (`2026-12-15` after `10:30 IST`), then execute Mode B Steps 3–5 of [`docs/LIVE_OPERATIONS.md`](../LIVE_OPERATIONS.md) once `verify-live` exits `0`.

---

## 2. Final Verification Results

| Check | Command | Observed Result |
|---|---|---|
| Focused Task 08G.1 & Context/Provider Tests | `env -u TERM .venv/bin/python -m pytest -v tests/test_task08g_1.py tests/test_context.py tests/test_task08b_2.py tests/test_task08f.py tests/test_live_nse.py tests/test_live_chittorgarh.py tests/test_indices.py --tb=short` | **`139 passed in 79.59s`** |
| Calendar Isolation Verification | `env -u TERM .venv/bin/python -m pytest -q tests/test_task08b_1_1.py tests/test_task08g_1.py --tb=short` | **`17 passed in 10.54s`** |
| Full Python Test Suite | `env -u TERM .venv/bin/python -m pytest -q --tb=short` | **`876 passed in 788.81s (0:13:08)`** |
| GUI Server Tests & Vite Build | `node --test gui/server/index.test.mjs && npm --prefix gui run build` | **`4/4 passed (340.29ms)`; Vite build ok (`132ms`, `31` modules)** |
| Diff Formatting & Public Doc Scan | `git diff --check` + user-home prefix scan | **Passed (`0` errors, `0` private paths)** |
