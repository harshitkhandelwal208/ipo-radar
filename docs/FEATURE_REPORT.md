# Feature Quality Report (Task 06)

Generated `2026-12-12T15:19:16Z` from audited training table `data_hash=cf5d68dc`, audit policy `task04.1-v2`, feature schema `2026.06-v2`.

> [!NOTE]
> This report documents point-in-time feature definitions, coverage, missingness, correlations, and availability constraints only. No predictive performance or model improvement claims are made here; controlled walk-forward evaluation belongs to Task 07.

## 1. Candidate Summary

- **Dataset records:** 4933 rows, 61 raw columns, 3569 usable opening labels.
- **Total candidate features:** 102
- **Implemented features:** 86 (stage counts: `pre_open=30`, `day1=39`, `day2=58`, `close=86`; `pre_listing` cutoff reuses `close` schema).
- **Deferred features:** 16 (explicitly blocked by stage eligibility validation).
- **Feature-generation runtime (all 4933 rows x 4 stages):** `asof_expand=0.894s`, `design=0.470s`, total report build `2.426s`.

## 2. Coverage by Stage and Market

Mean non-null feature availability (%) across all features permitted at each stage:

| Stage | Features | IN_MAIN | IN_SME | US | HK | OTHER | ALL |
|---|---|---|---|---|---|---|---|
| pre_open | 30 | 68.6% | 51.8% | 31.1% | 30.0% | 26.7% | 46.1% |
| day1 | 39 | 63.6% | 46.9% | 29.1% | 28.2% | 25.6% | 42.5% |
| day2 | 58 | 57.0% | 40.2% | 23.0% | 22.4% | 20.7% | 36.1% |
| close | 86 | 57.1% | 37.4% | 21.3% | 22.1% | 19.8% | 34.5% |
| pre_listing | 86 | 60.0% | 42.8% | 30.6% | 31.4% | 26.7% | 41.1% |

### Prediction Cutoff Availability (Schedule Provenance)

| Cutoff stage | Available cutoffs | Skipped (missing/shortened) | Coincident | Available % |
|---|---|---|---|---|
| pre_open | 1564 | 3369 | 0 | 31.7% |
| day1 | 1557 | 3376 | 0 | 31.6% |
| day2 | 1557 | 3376 | 8 | 31.6% |
| close | 1559 | 3374 | 8 | 31.6% |
| pre_listing | 4933 | 0 | 0 | 100.0% |

## 3. Implemented Features and Missing-Value Percentages

| Feature | Family | Earliest stage | Dtype | Missing ALL % | Missing IN_MAIN % | Missing IN_SME % |
|---|---|---|---|---|---|---|
| `log_issue_size_usd_m` | structure | pre_open | float64 | 68.4% | 100.0% | 100.0% |
| `log_issue_size_m` | structure | pre_open | float64 | 7.4% | 9.1% | 0.3% |
| `log_price_ref` | structure | pre_open | float64 | 88.6% | 59.8% | 91.6% |
| `price_band_width_pct` | structure | pre_open | float64 | 88.6% | 59.8% | 91.6% |
| `lot_size` | structure | pre_open | float64 | 45.1% | 28.3% | 6.3% |
| `log_min_retail_ticket` | structure | pre_open | float64 | 88.9% | 59.8% | 92.3% |
| `fresh_issue_pct` | structure | pre_open | float64 | 81.1% | 42.1% | 81.0% |
| `ofs_pct` | structure | pre_open | float64 | 95.9% | 87.1% | 96.0% |
| `listing_month` | calendar | pre_open | float64 | 0.0% | 0.0% | 0.0% |
| `listing_weekday` | calendar | pre_open | float64 | 0.0% | 0.0% | 0.0% |
| `days_close_to_listing` | calendar | pre_open | float64 | 68.4% | 28.3% | 53.3% |
| `market` | identity | pre_open | category | 0.0% | 0.0% | 0.0% |
| `exchange` | identity | pre_open | category | 45.4% | 28.3% | 74.1% |
| `sector` | identity | pre_open | category | 45.5% | 59.7% | 64.2% |
| `idx_ret_5d` | market_conditions | pre_open | float64 | 68.3% | 28.2% | 53.1% |
| `idx_ret_10d` | market_conditions | pre_open | float64 | 68.3% | 28.2% | 53.1% |
| `idx_ret_20d` | market_conditions | pre_open | float64 | 68.3% | 28.2% | 53.1% |
| `idx_vol_20d` | market_conditions | pre_open | float64 | 68.3% | 28.2% | 53.1% |
| `idx_drawdown_60d` | market_conditions | pre_open | float64 | 68.3% | 28.2% | 53.1% |
| `vix_level` | market_conditions | pre_open | float64 | 68.7% | 30.3% | 53.1% |
| `idx_ret_issue_window` | market_conditions | close | float64 | 68.4% | 28.3% | 53.4% |
| `hist_ipo_ret_mean_5` | historical_regime | pre_open | float64 | 68.6% | 29.4% | 53.3% |
| `hist_ipo_ret_mean_10` | historical_regime | pre_open | float64 | 68.7% | 29.7% | 53.4% |
| `hist_ipo_ret_mean_20` | historical_regime | pre_open | float64 | 69.1% | 31.4% | 53.4% |
| `hist_ipo_ret_median_20` | historical_regime | pre_open | float64 | 68.6% | 29.4% | 53.3% |
| `hist_ipo_discount_freq_20` | historical_regime | pre_open | float64 | 68.6% | 29.4% | 53.3% |
| `hist_ipo_ret_std_20` | historical_regime | pre_open | float64 | 68.6% | 29.4% | 53.3% |
| `hist_ipo_sub_median_20` | historical_regime | pre_open | float64 | 70.4% | 29.0% | 58.5% |
| `missing_price_band_flag` | data_quality | pre_open | float64 | 0.0% | 0.0% | 0.0% |
| `missing_schedule_flag` | data_quality | pre_open | float64 | 0.0% | 0.0% | 0.0% |
| `timestamp_reliability` | data_quality | pre_open | float64 | 0.0% | 0.0% | 0.0% |
| `log_sub_qib_d1` | subscription | day1 | float64 | 92.9% | 71.6% | 96.6% |
| `log_sub_nii_d1` | subscription | day1 | float64 | 90.9% | 63.8% | 95.7% |
| `log_sub_retail_d1` | subscription | day1 | float64 | 81.4% | 63.9% | 68.8% |
| `log_sub_total_d1` | subscription | day1 | float64 | 80.6% | 60.7% | 68.4% |
| `ratio_retail_qib_d1` | subscription | day1 | float64 | 93.4% | 74.1% | 96.6% |
| `ratio_nii_qib_d1` | subscription | day1 | float64 | 94.2% | 73.7% | 99.1% |
| `qib_vs_total_d1` | demand_dynamics | day1 | float64 | 92.9% | 71.6% | 96.6% |
| `missing_sub_qib_d1_flag` | data_quality | day1 | float64 | 0.0% | 0.0% | 0.0% |
| `obs_count_day1` | data_quality | day1 | float64 | 0.0% | 0.0% | 0.0% |
| `log_sub_qib_d2` | subscription | day2 | float64 | 90.9% | 64.4% | 95.2% |
| `log_sub_nii_d2` | subscription | day2 | float64 | 90.4% | 61.5% | 95.6% |
| `log_sub_retail_d2` | subscription | day2 | float64 | 80.6% | 61.1% | 68.2% |
| `log_sub_total_d2` | subscription | day2 | float64 | 80.3% | 60.1% | 68.1% |
| `ratio_retail_qib_d2` | subscription | day2 | float64 | 91.1% | 65.4% | 95.2% |
| `ratio_nii_qib_d2` | subscription | day2 | float64 | 92.1% | 65.2% | 98.2% |
| `delta_sub_total_d1_d2` | demand_dynamics | day2 | float64 | 80.7% | 60.9% | 68.8% |
| `log_growth_sub_total_d1_d2` | demand_dynamics | day2 | float64 | 80.7% | 60.9% | 68.8% |
| `delta_sub_qib_d1_d2` | demand_dynamics | day2 | float64 | 92.9% | 71.7% | 96.6% |
| `log_growth_sub_qib_d1_d2` | demand_dynamics | day2 | float64 | 92.9% | 71.7% | 96.6% |
| `delta_sub_retail_d1_d2` | demand_dynamics | day2 | float64 | 81.6% | 64.2% | 69.2% |
| `log_growth_sub_retail_d1_d2` | demand_dynamics | day2 | float64 | 81.6% | 64.2% | 69.2% |
| `divergence_retail_qib_d1_d2` | demand_dynamics | day2 | float64 | 93.4% | 74.2% | 96.6% |
| `momentum_sub_total_d1_d2` | demand_dynamics | day2 | float64 | 80.9% | 61.0% | 69.1% |
| `qib_vs_total_d2` | demand_dynamics | day2 | float64 | 90.9% | 64.4% | 95.2% |
| `delta_qib_vs_total_d1_d2` | demand_dynamics | day2 | float64 | 92.9% | 71.7% | 96.6% |
| `missing_sub_qib_d2_flag` | data_quality | day2 | float64 | 0.0% | 0.0% | 0.0% |
| `obs_count_day2` | data_quality | day2 | float64 | 0.0% | 0.0% | 0.0% |
| `coverage_gap_d1_d2_flag` | data_quality | day2 | float64 | 68.4% | 28.3% | 53.4% |
| `log_sub_qib` | subscription | close | float64 | 80.8% | 17.6% | 94.5% |
| `log_sub_nii` | subscription | close | float64 | 81.5% | 18.1% | 96.0% |
| `log_sub_snii` | subscription | close | float64 | 92.8% | 65.3% | 100.0% |
| `log_sub_bnii` | subscription | close | float64 | 92.8% | 65.3% | 100.0% |
| `log_sub_retail` | subscription | close | float64 | 65.8% | 22.7% | 67.6% |
| `log_sub_employee` | subscription | close | float64 | 94.5% | 74.1% | 99.7% |
| `log_sub_shareholder` | subscription | close | float64 | 99.8% | 99.2% | 100.0% |
| `log_sub_total` | subscription | close | float64 | 71.3% | 18.0% | 67.5% |
| `ratio_retail_qib` | subscription | close | float64 | 82.3% | 24.7% | 94.5% |
| `ratio_nii_qib` | subscription | close | float64 | 82.5% | 20.0% | 97.7% |
| `delta_sub_total_d2_close` | demand_dynamics | close | float64 | 81.9% | 67.5% | 68.1% |
| `log_growth_sub_total_d2_close` | demand_dynamics | close | float64 | 81.9% | 67.5% | 68.1% |
| `delta_sub_qib_d2_close` | demand_dynamics | close | float64 | 92.0% | 69.9% | 95.2% |
| `log_growth_sub_qib_d2_close` | demand_dynamics | close | float64 | 92.0% | 69.9% | 95.2% |
| `delta_sub_retail_d2_close` | demand_dynamics | close | float64 | 82.5% | 70.7% | 68.2% |
| `log_growth_sub_retail_d2_close` | demand_dynamics | close | float64 | 82.5% | 70.7% | 68.2% |
| `divergence_retail_qib_d2_close` | demand_dynamics | close | float64 | 92.9% | 74.1% | 95.2% |
| `final_session_velocity_total` | demand_dynamics | close | float64 | 82.1% | 67.6% | 68.6% |
| `demand_accel_total` | demand_dynamics | close | float64 | 82.4% | 68.4% | 69.2% |
| `qib_vs_total_close` | demand_dynamics | close | float64 | 81.6% | 21.0% | 94.5% |
| `delta_qib_vs_total_d2_close` | demand_dynamics | close | float64 | 92.3% | 71.4% | 95.2% |
| `has_category_sub` | data_quality | close | float64 | 0.0% | 0.0% | 0.0% |
| `missing_sub_qib_flag` | data_quality | close | float64 | 0.0% | 0.0% | 0.0% |
| `missing_sub_nii_flag` | data_quality | close | float64 | 0.0% | 0.0% | 0.0% |
| `missing_sub_retail_flag` | data_quality | close | float64 | 0.0% | 0.0% | 0.0% |
| `obs_count_close` | data_quality | close | float64 | 0.0% | 0.0% | 0.0% |
| `coverage_gap_count` | data_quality | close | float64 | 68.4% | 28.3% | 53.4% |

## 4. Deferred Candidate Features

| Feature | Family | Earliest stage | Historical coverage | Deferral reason |
|---|---|---|---|---|
| `log_mcap_issue_usd_m` | structure | pre_open | 0.0% (0/4933) | Zero historical and zero live coverage in audited dataset. |
| `pe_issue` | financials | pre_open | 0.0% (0/4933) | Zero historical and zero live coverage; deferred until dated RHP inputs exist. |
| `roe` | financials | pre_open | 0.0% (0/4933) | Zero historical and zero live coverage. |
| `roce` | financials | pre_open | 0.0% (0/4933) | Zero historical and zero live coverage. |
| `debt_equity` | financials | pre_open | 0.0% (0/4933) | Zero historical and zero live coverage. |
| `revenue_growth_pct` | financials | pre_open | 0.0% (0/4933) | Zero historical and zero live coverage. |
| `pat_margin_pct` | financials | pre_open | 0.0% (0/4933) | Zero historical and zero live coverage. |
| `is_loss_making` | financials | pre_open | 0.0% (0/4933) | Zero historical and zero live coverage. |
| `anchor_pct` | structure | pre_open | 0.0% (0/4933) | Zero historical and zero live coverage. |
| `n_underwriters` | structure | pre_open | 0.0% (0/4933) | Zero historical and zero live coverage. |
| `final_price_vs_band_pct` | structure | pre_listing | Historical issue_price 99.8%, but live Day-3 close issue_price is None | Deferred until pre_listing is separated from bidding close in prospective tracking. |
| `intraday_velocity_total` | demand_dynamics | day1 | 0.0% historical (0 prospective v2 snapshots yet) | Deferred until prospective v2 snapshot soak provides sufficient timestamped intraday coverage. |
| `intraday_velocity_qib` | demand_dynamics | day1 | 0.0% historical (0 prospective v2 snapshots yet) | Deferred until prospective v2 snapshot soak provides sufficient timestamped intraday coverage. |
| `sector_ret_20d` | market_conditions | pre_open | 0.0% (no sectoral index series; 0% sector in 2025-2026 & live) | Deferred: no dated sectoral index series and live feeds do not carry sector. |
| `source_age_hours` | data_quality | day1 | 0.0% historical (100% NaN in historical table; computed in ReplayQuality metadata) | Computed in ReplayQuality/diagnostics; deferred from model matrix until v2 soak history accumulates. |
| `is_stale_data_flag` | data_quality | day1 | 0.0% historical (computed in ReplayQuality/CacheStatus metadata) | Computed in ReplayQuality/CacheStatus; deferred from model matrix until v2 soak history accumulates. |

## 5. Constant and All-Missing Features Check

- **All markets (`n=4933`):** 0 constant or all-missing features.
- **India combined (`IN_MAIN` + `IN_SME`, `n=2787`):** 1 constant/all-missing features (`log_issue_size_usd_m` (all_missing)).

## 6. Highly Correlated Feature Pairs (`|r| >= 0.85`)

Found **58** pairs across all markets and **56** pairs in India (`IN_MAIN` + `IN_SME`). Tree models (LightGBM) tolerate collinearity, while linear baselines (Task 07) should apply regularization or feature subsets.

| Feature A | Feature B | Pearson r (ALL) | Shared n (ALL) |
|---|---|---|---|
| `log_growth_sub_total_d1_d2` | `momentum_sub_total_d1_d2` | +1.000 | 944 |
| `log_issue_size_usd_m` | `log_issue_size_m` | +1.000 | 1559 |
| `missing_schedule_flag` | `timestamp_reliability` | -1.000 | 4933 |
| `fresh_issue_pct` | `ofs_pct` | -1.000 | 153 |
| `log_sub_nii` | `log_sub_bnii` | +0.999 | 224 |
| `obs_count_day1` | `obs_count_day2` | +0.994 | 4933 |
| `log_sub_nii` | `log_sub_snii` | +0.993 | 224 |
| `coverage_gap_d1_d2_flag` | `coverage_gap_count` | +0.989 | 1557 |
| `log_sub_snii` | `log_sub_bnii` | +0.984 | 357 |
| `ratio_retail_qib` | `ratio_nii_qib` | +0.983 | 813 |
| `has_category_sub` | `missing_sub_retail_flag` | -0.967 | 4933 |
| `log_sub_retail_d1` | `log_sub_retail_d2` | +0.961 | 910 |
| `log_sub_bnii` | `log_sub_total` | +0.960 | 229 |
| `log_sub_nii` | `log_sub_total` | +0.953 | 897 |
| `log_sub_snii` | `log_sub_total` | +0.952 | 229 |
| `delta_sub_total_d1_d2` | `delta_sub_retail_d1_d2` | +0.942 | 904 |
| `log_sub_snii` | `log_sub_retail` | +0.941 | 216 |
| `log_sub_retail_d2` | `log_sub_total_d2` | +0.926 | 957 |
| `log_sub_total_d1` | `log_sub_total_d2` | +0.924 | 950 |
| `qib_vs_total_d1` | `qib_vs_total_d2` | +0.920 | 351 |
| `log_sub_nii_d1` | `log_sub_nii_d2` | +0.915 | 444 |
| `delta_sub_total_d2_close` | `delta_sub_retail_d2_close` | +0.915 | 854 |
| `missing_sub_qib_flag` | `missing_sub_nii_flag` | +0.914 | 4933 |
| `log_sub_retail_d2` | `log_sub_retail` | +0.913 | 861 |
| `hist_ipo_ret_mean_20` | `hist_ipo_ret_median_20` | +0.906 | 1525 |
| `hist_ipo_ret_mean_10` | `hist_ipo_ret_mean_20` | +0.905 | 1525 |
| `obs_count_day2` | `obs_count_close` | +0.905 | 4933 |
| `log_sub_retail_d2` | `log_sub_employee` | +0.903 | 137 |
| `log_sub_bnii` | `log_sub_retail` | +0.901 | 216 |
| `hist_ipo_ret_mean_5` | `hist_ipo_ret_mean_10` | +0.897 | 1543 |
| `obs_count_day1` | `obs_count_close` | +0.897 | 4933 |
| `log_sub_qib` | `log_sub_total` | +0.897 | 910 |
| `hist_ipo_ret_mean_20` | `hist_ipo_ret_std_20` | +0.896 | 1525 |
| `obs_count_day2` | `coverage_gap_count` | -0.896 | 1557 |
| `log_sub_retail_d1` | `log_sub_total_d2` | +0.895 | 911 |
| `obs_count_day1` | `coverage_gap_d1_d2_flag` | -0.895 | 1557 |
| `log_sub_retail` | `log_sub_total` | +0.893 | 1355 |
| `divergence_retail_qib_d1_d2` | `delta_qib_vs_total_d1_d2` | -0.893 | 325 |
| `log_growth_sub_total_d1_d2` | `log_sub_snii` | +0.892 | 72 |
| `momentum_sub_total_d1_d2` | `log_sub_snii` | +0.892 | 72 |

## 7. Availability Constraints

- **Stage monotonicity:** `pre_open` never observes `issue_price`, subscription readings, or `idx_ret_issue_window`; `day1` excludes `day2`/`close`; `day2` excludes `close`.
- **Schedule requirement for velocity/acceleration:** `momentum_sub_total_d1_d2`, `final_session_velocity_total`, `demand_accel_total`, `coverage_gap_d1_d2_flag`, and `coverage_gap_count` require known `open_date` and `close_date` and remain `NaN` when schedule dates are absent or shortened (`bidding_days <= 2` for `final_session_velocity_total`).
- **Strict causal IPO regime:** `hist_ipo_*` features isolate `IN_MAIN`, `IN_SME`, and `GLOBAL` and include only completed IPOs with `listing_open_utc < row_cutoff_utc`, excluding duplicate `#2`/`#3` records.
- **Strict pre-open market closes:** Index returns (`idx_ret_5d`, `idx_ret_10d`, `idx_ret_20d`), `idx_vol_20d`, `idx_drawdown_60d`, and `vix_level` use only trading sessions strictly before `open_date` (or `listing_date` at `pre_listing`).

## 8. Historical vs Live Feature Differences

| Dimension | Historical Table (`ipos.audited-v2.parquet`) | Live Inference / Snapshot Replay |
|---|---|---|
| `sector` | Present in 37.5% of India rows (0% in 2025-2026) | Absent (`NaN`) in NSE & Chittorgarh feeds |
| `price_low` / `price_high` | Present in 40.2% `IN_MAIN`, 8.4% `IN_SME` | ~100% present in active feeds |
| `idx_ret_issue_window` | Present in 71.7% `IN_MAIN`, 46.6% `IN_SME` | `NaN` during live closing afternoon before market EOD |
| `timestamp_reliability` | `0.4` (schedule known) or `0.0` (unknown schedule) | `1.0` (`source_and_observed`), `0.7` (`observed_only`), `0.0` (`legacy_unknown`) |
| Intraday timestamps / `source_age_hours` | Absent (EOD columns only) | Tracked in `ReplayQuality` diagnostics; deferred from ML matrix |

## 9. Known Limitations

- Historical rows lack intraday `observed_at_utc` timestamps; `day1` and `day2` readings come from historical end-of-day summaries and ~44% of India rows (mostly pre-2017 and older SME) lack `open_date`/`close_date`.
- Prospective v2 live snapshot collection has not started yet (`0` v2 live coverage rows), so intraday velocity and staleness model features remain deferred.
- All 10 RHP valuation/financial/anchor columns have 0.0% historical and live coverage and remain deferred.
- `log_issue_size_usd_m` is populated for US rows (~90.6%) and absent for India rows (`log_issue_size_m` carries INR millions).
- No predictive evaluation is reported here; incremental family ablations and baseline comparisons belong to Task 07.
