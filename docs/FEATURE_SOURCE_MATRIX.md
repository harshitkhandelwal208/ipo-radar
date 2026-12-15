# Feature-to-Source Dependency Matrix (`07d.1-research-v1`)

Audited feature contract for frozen bundle `07d.1-research-v1` (`bundle_version: research-07d-20261213`, schema `2026.06-v2`).

- **Total frozen features (`close` / `pre_listing`):** `83` (`28` `pre_open`, `37` `day1`, `56` `day2`, `83` `close`; `pre_listing` reuses immutable `close` forecast).
- **Excluded registry features (`3`):** `log_issue_size_usd_m`, `sector`, and `idx_ret_issue_window` (and deferred features such as GMP / replay-only cache indicators).

## Summary by Provider Dependency

| Dependency Class | Count (of 83) | Examples | Current Live Status |
|---|---:|---|---|
| **Chittorgarh-required (semantic match or exclusive metadata)** | `59` | `lot_size`, `log_issue_size_m`, `fresh_issue_pct`, `ofs_pct`, `days_close_to_listing`, `listing_month`, `listing_weekday`, all `54` subscription/dynamics/sub-quality features (`log_sub_*`, `ratio_*`, `delta_*`, `momentum_*`, `obs_count_*`, `missing_sub_*`) | Blocked when Chittorgarh stale/missing (`STALE`: `66.67h`) |
| **NSE-available on `IN_MAIN` (absent on `IN_SME`)** | `7` | `log_price_ref`, `price_band_width_pct`, `missing_price_band_flag`, `missing_schedule_flag`, `timestamp_reliability`, `market`, `exchange` (note: NSE omits SME price bands and `listing_date`; NSE omits `lot_size` & `issue_size_m` for all open issues) | Available (`HEALTHY`, `IN_MAIN` only) |
| **NSE Official Market Indices (`indices.parquet` + live EOD)** | `6` | `idx_ret_5d`, `idx_ret_10d`, `idx_ret_20d`, `idx_vol_20d`, `idx_drawdown_60d`, `vix_level` | Available (`HEALTHY`, `0` missing sessions through `2026-12-11`) |
| **Causal Audited Historical Ledger (`ipos.audited-v2.parquet`)** | `7` | `hist_ipo_ret_mean_{5,10,20}`, `hist_ipo_ret_median_20`, `hist_ipo_discount_freq_20`, `hist_ipo_ret_std_20`, `hist_ipo_sub_median_20` | Available locally |
| **Derived metadata / presence flags** | `4` (beyond `d1`/`d2`/`close` counts above) | `missing_price_band_flag`, `missing_schedule_flag`, `timestamp_reliability` (`pre_open`), `coverage_gap_*` | Derived at cutoff |

>Note: On `IN_MAIN` open issues, NSE `/api/ipo-current-issue` populates `open_date`, `close_date`, and price band (`log_price_ref`, `price_band_width_pct`, `market`), while setting `lot_size`, `issue_size_m`, `fresh_issue_pct`, `ofs_pct`, and `listing_date` to `None`. Furthermore, NSE `/api/ipo-bid-details` provides single-exchange NSE subscription demand with anchor-inclusive denominators, which is **not semantically equivalent** to Chittorgarh consolidated `NSE + BSE` multiples.

## Complete 83-Feature Dependency Matrix

Missing-value representation during training: every `float64` feature marked `keep_nan_never_zero` retained native `NaN` in `ipos.audited-v2.parquet` (`LightGBM` / `CatBoost` / `HistGradientBoosting` handle missing natively without zero substitution). `category` features use `"<OTHER>"` / `None`.

### A. Pre-Open Structural, Calendar, and Identity Features (`pre_open+`, 12 features)

| # | Feature | Segment | Windows | Dtype | Unit | Training Source | Live Primary | Alt Source / Equiv? | Req/Opt | Timestamp & Max Age | Missing Policy (Trained NaN?) | Leakage Risk | Eligibility Impact |
|---:|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `log_issue_size_m` | Both | All 5 | `float64` | `log1p(INR m)` | `ipos.audited-v2` | Chittorgarh | NSE (`None` on open) / BSE HTML (`No`) | Req (`IN_MAIN`/`IN_SME`) | Static pre-open (`N/A` EOD) | `keep_nan` (Yes: 9.1% MAIN, 0.3% SME) | Low if upper-band prospectus | Missing degrades structure |
| 2 | `log_price_ref` | Both | All 5 | `float64` | `log1p(INR)` | `ipos.audited-v2` | CG + NSE (`IN_MAIN`) | NSE (`Yes` `IN_MAIN`; `None` `IN_SME`) | Opt | Static band (`N/A`) | `keep_nan` (Yes: 59.8% MAIN, 91.6% SME) | Zero (band-only) | Optional (`missing_price_band_flag`) |
| 3 | `price_band_width_pct` | Both | All 5 | `float64` | `%` | `ipos.audited-v2` | CG + NSE (`IN_MAIN`) | NSE (`Yes` `IN_MAIN`; `None` `IN_SME`) | Opt | Static band (`N/A`) | `keep_nan` (Yes: 59.8% MAIN, 91.6% SME) | Zero (band-only) | Optional |
| 4 | `lot_size` | Both | All 5 | `float64` | shares | `ipos.audited-v2` | Chittorgarh | NSE (`None`) / BSE SME HTML (`Unverified`) | Opt | Static pre-open | `keep_nan` (Yes: 28.3% MAIN, 6.3% SME) | Zero | Degrades ticket features |
| 5 | `log_min_retail_ticket` | Both | All 5 | `float64` | `log1p(INR)` | `ipos.audited-v2` | CG (`price_high * lot_size`) | NSE (`None` — lacks `lot_size`) | Opt | Static pre-open | `keep_nan` (Yes: ~59.8% MAIN) | Zero | Requires `lot_size` & `price_high` |
| 6 | `fresh_issue_pct` | Both | All 5 | `float64` | `%` | `ipos.audited-v2` | Chittorgarh | NSE (`None`) / SEBI RHP (`PDF`) | Opt | Static pre-open | `keep_nan` (Yes: 42.1% MAIN, 81.0% SME) | Low (RHP terms) | Optional |
| 7 | `ofs_pct` | Both | All 5 | `float64` | `%` | `ipos.audited-v2` | Chittorgarh (`100-fresh`) | NSE (`None`) / SEBI RHP (`PDF`) | Opt | Static pre-open | `keep_nan` (Yes: 87.1% MAIN, 96.0% SME) | Low (RHP terms) | Optional |
| 8 | `listing_month` | Both | All 5 | `float64` | `1..12` | `ipos.audited-v2` | Chittorgarh | NSE (`None` until listed) | Req for schedule | Static schedule | `keep_nan` (Yes: 0% train) | Zero once announced | Needed for `pre_listing` parity |
| 9 | `listing_weekday` | Both | All 5 | `float64` | `0..6` | `ipos.audited-v2` | Chittorgarh | NSE (`None` until listed) | Req for schedule | Static schedule | `keep_nan` (Yes: 0% train) | Zero once announced | Needed for `pre_listing` parity |
| 10 | `days_close_to_listing` | Both | All 5 | `float64` | days | `ipos.audited-v2` | Chittorgarh | NSE (`None` — lacks `listing_date`) | Opt | Static schedule | `keep_nan` (Yes: 28.3% MAIN, 53.3% SME) | Low (settlement schedule) | Requires `close_date` & `listing_date` |
| 11 | `market` | Both | All 5 | `category` | enum | `ipos.audited-v2` | NSE / Chittorgarh | NSE `EQ`/`SM` (`Yes`) | **Req** | Exchange classification | `keep_nan_categorical` (No) | Zero | Blocks routing if unknown |
| 12 | `exchange` | Both | All 5 | `category` | enum | `ipos.audited-v2` | CG + NSE | NSE (`NSE` single only) | Opt | Exchange listing | `keep_nan_categorical` (Yes) | Zero | Dual vs BSE-only vocab check |

### B. Market Context, Historical Regime, and Pre-Open Quality (`pre_open+`, 16 features)

| # | Feature | Segment | Windows | Dtype | Unit | Training Source | Live Primary | Alt Source / Equiv? | Req/Opt | Timestamp & Max Age | Missing Policy (Trained NaN?) | Leakage Risk | Eligibility Impact |
|---:|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 13 | `idx_ret_5d` | Both | All 5 | `float64` | `%` | `indices.parquet` (NIFTY50) | NSE Indices | None verified | **Req** (gap gate) | EOD strictly `< cutoff` (T-1 close) | `keep_nan` (Yes: missing dates) | Guarded (gap check) | Index gap blocks readiness |
| 14 | `idx_ret_10d` | Both | All 5 | `float64` | `%` | `indices.parquet` (NIFTY50) | NSE Indices | None verified | **Req** | EOD `< cutoff` | `keep_nan` (Yes) | Guarded | Index gap blocks readiness |
| 15 | `idx_ret_20d` | Both | All 5 | `float64` | `%` | `indices.parquet` (NIFTY50) | NSE Indices | None verified | **Req** | EOD `< cutoff` | `keep_nan` (Yes) | Guarded | Index gap blocks readiness |
| 16 | `idx_vol_20d` | Both | All 5 | `float64` | ann. `%` | `indices.parquet` (NIFTY50) | NSE Indices | None verified | **Req** | EOD `< cutoff`, 20 trading sessions | `keep_nan` (Yes) | Guarded | Index gap blocks readiness |
| 17 | `idx_drawdown_60d` | Both | All 5 | `float64` | `%` | `indices.parquet` (NIFTY50) | NSE Indices | None verified | Opt (`NaN` if <60d) | EOD `< cutoff` | `keep_nan` (Yes) | Guarded | Graceful NaN if <60 obs |
| 18 | `vix_level` | Both | All 5 | `float64` | points | `indices.parquet` (INDIAVIX) | NSE Indices | None verified | **Req** | EOD `< cutoff` | `keep_nan` (Yes) | Guarded | Index gap blocks readiness |
| 19–25 | `hist_ipo_{ret_mean_{5,10,20}, ret_median_20, discount_freq_20, ret_std_20, sub_median_20}` | Both (isolated) | All 5 | `float64` | `%`/prop/`log1p` | `ipos.audited-v2` | Audited Ledger | Self-contained (`No ext`) | Opt (n>=5/10/20) | Strictly `listing_open_utc < cutoff_utc` | `keep_nan` (Yes when insufficient) | Zero (strict `< cutoff_utc`) | Computed causally locally |
| 26 | `missing_price_band_flag` | Both | All 5 | `float64` | `{0,1}` | Derived | Derived | Derived | Req flag | Cutoff | Never `NaN` | Zero | Tracks absent price band |
| 27 | `missing_schedule_flag` | Both | All 5 | `float64` | `{0,1}` | Derived | Derived (`open_date`, `close_date`) | NSE (`Yes`), CG (`Yes`) | **Req** | Cutoff | Never `NaN` | Zero | Missing schedule blocks forecast |
| 28 | `timestamp_reliability` | Both | All 5 | `float64` | `[0,1]` | Derived | Snapshot provenance | Derived (`0.0..1.0`) | **Req** | Source timestamp provenance | `0.0` default (`Never NaN`) | Zero | Tracks `source_and_observed` |

### C. Day-1 Subscription and Quality Features (`day1+`, 9 features)

| # | Feature | Segment | Windows | Dtype | Unit | Training Source | Live Primary | Alt Source / Equiv? | Req/Opt | Timestamp & Max Age | Missing Policy | Leakage Risk | Eligibility Impact |
|---:|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 29 | `log_sub_qib_d1` | `IN_MAIN`, `IN_SME` | `day1+` | `float64` | `log1p(x)` | `ipos.audited-v2` | Chittorgarh | NSE (**Incompatible**: anchor+1-exch) | Opt (B1/CatBoost `NaN`-safe) | IST bid timestamp `<= cutoff` (`18h` live max age) | `keep_nan` (Yes: 71.6% MAIN, 96.6% SME) | Excluded `< day1` | NSE substitution invalidates calibration |
| 30 | `log_sub_nii_d1` | `IN_MAIN`, `IN_SME` | `day1+` | `float64` | `log1p(x)` | `ipos.audited-v2` | Chittorgarh | NSE (**Incompatible**) | Opt | IST `<= cutoff`, max `18h` | `keep_nan` (Yes) | Excluded `< day1` | As above |
| 31 | `log_sub_retail_d1` | `IN_MAIN`, `IN_SME` | `day1+` | `float64` | `log1p(x)` | `ipos.audited-v2` | Chittorgarh | NSE (**Incompatible**) | Opt | IST `<= cutoff`, max `18h` | `keep_nan` (Yes) | Excluded `< day1` | As above |
| 32 | `log_sub_total_d1` | `IN_MAIN`, `IN_SME` | `day1+` | `float64` | `log1p(x)` | `ipos.audited-v2` | Chittorgarh | NSE (**Incompatible**) | Opt (`day1` stage) | IST `<= cutoff`, max `18h` | `keep_nan` (Yes: 60.7% MAIN, 68.4% SME) | Excluded `< day1` | Primary `day1` signal |
| 33–35 | `ratio_retail_qib_d1`, `ratio_nii_qib_d1`, `qib_vs_total_d1` | `IN_MAIN`, `IN_SME` | `day1+` | `float64` | ratio / log-diff | Derived | Chittorgarh | NSE (**Incompatible**) | Opt | Derived from D1 `sub_*` | `keep_nan` (Yes) | Excluded `< day1` | Depends on #29–#32 |
| 36–37 | `missing_sub_qib_d1_flag`, `obs_count_day1` | Both | `day1+` | `float64` | `{0,1}` / `0..4` | Derived | Derived | Derived | Derived | Derived from D1 presence | Never `NaN` | Safe `day1+` | Shifts if CG absent |

### D. Day-2 Subscription, Dynamics, and Quality Features (`day2+`, 19 features)

| # | Features | Segment | Windows | Dtype | Unit | Training Source | Live Primary | Alt Source / Equiv? | Req/Opt | Timestamp & Max Age | Missing Policy | Leakage Risk | Eligibility Impact |
|---:|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 38–41 | `log_sub_{qib,nii,retail,total}_d2` | `IN_MAIN`, `IN_SME` | `day2+` | `float64` | `log1p(x)` | `ipos.audited-v2` | Chittorgarh | NSE (**Incompatible**) | Opt (`day2`) | IST `<= cutoff`, max `18h` | `keep_nan` (Yes: 60.1% MAIN, 68.1% SME missing `total_d2`) | Excluded `< day2` | Cannot mix NSE D2 w/ CG D1 |
| 42–43 | `ratio_retail_qib_d2`, `ratio_nii_qib_d2` | `IN_MAIN`, `IN_SME` | `day2+` | `float64` | ratio | Derived | Chittorgarh | NSE (**Incompatible**) | Opt | Derived from D2 | `keep_nan` (Yes) | Excluded `< day2` | Depends on #38–#41 |
| 44–53 | `delta_sub_{total,qib,retail}_d1_d2`, `log_growth_sub_{total,qib,retail}_d1_d2`, `divergence_retail_qib_d1_d2`, `momentum_sub_total_d1_d2`, `qib_vs_total_d2`, `delta_qib_vs_total_d1_d2` | `IN_MAIN`, `IN_SME` | `day2+` | `float64` | `x` / log-growth / ratio / session | Derived | Chittorgarh snapshots (D1 & D2) | NSE (**Incompatible**: diff denominator shifts growth artificially) | Opt | D1 + D2 IST `<= cutoff` | `keep_nan` (Yes: `momentum` requires schedule) | Strict D1+D2 only | Mixing providers across days creates false deltas |
| 54–56 | `missing_sub_qib_d2_flag`, `obs_count_day2`, `coverage_gap_d1_d2_flag` | Both | `day2+` | `float64` | `{0,1}` / `0..8` | Derived | Derived | Derived | Derived | Presence + schedule | `coverage_gap` NaN if no schedule | Safe `day2+` | Tracks missing CG days |

### E. Closing Subscription, Dynamics, and Quality Features (`close`, `pre_listing`, 27 features)

| # | Features | Segment | Windows | Dtype | Unit | Training Source | Live Primary | Alt Source / Equiv? | Req/Opt | Timestamp & Max Age | Missing Policy | Leakage Risk | Eligibility Impact |
|---:|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 57–64 | `log_sub_{qib,nii,snii,bnii,retail,employee,shareholder,total}` | `IN_MAIN`, `IN_SME` | `close`, `pre_listing` | `float64` | `log1p(x)` | `ipos.audited-v2` | Chittorgarh | NSE (**Incompatible**: anchor-inclusive denominator & single-exchange scope; zero SME splits) | **`log_sub_total` Req for `IN_MAIN` LightGBM (`b2_when_no_sub` fallback triggers if absent)** | IST close snapshot, max `18h` (`<= close cutoff`) | `keep_nan` (Yes: MAIN 82% `sub_total`, SME 32.5% `sub_total` / 5.5% `sub_qib`) | Excluded `< close` | Core signal of frozen `07d.1-research-v1` `IN_MAIN` model |
| 65–66 | `ratio_retail_qib`, `ratio_nii_qib` | `IN_MAIN`, `IN_SME` | `close`, `pre_listing` | `float64` | ratio | Derived | Chittorgarh | NSE (**Incompatible**) | Opt | Close IST | `keep_nan` (Yes) | Excluded `< close` | Depends on #57–#61 |
| 67–77 | `delta_sub_{total,qib,retail}_d2_close`, `log_growth_sub_{total,qib,retail}_d2_close`, `divergence_retail_qib_d2_close`, `final_session_velocity_total`, `demand_accel_total`, `qib_vs_total_close`, `delta_qib_vs_total_d2_close` | `IN_MAIN`, `IN_SME` | `close`, `pre_listing` | `float64` | `x` / log-growth / accel | Derived | Chittorgarh (`D1+D2+Close`) | NSE (**Incompatible**) | Opt | D1/D2/Close `<= cutoff` | `keep_nan` (Yes: `velocity`/`accel` require known schedule) | Excluded `< close` | Same-provider continuity required for valid growth |
| 78–83 | `has_category_sub`, `missing_sub_{qib,nii,retail}_flag`, `obs_count_close`, `coverage_gap_count` | Both | `close`, `pre_listing` | `float64` | `{0,1}` / count | Derived | Derived | Derived | Derived | Derived | `coverage_gap_count` NaN if no schedule | Excluded `< close` | Tracks completeness before scoring |
