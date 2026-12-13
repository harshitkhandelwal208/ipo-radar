# Dataset Eligibility & Feature Coverage Report (Task 07A.1)

Generated `2026-12-12T16:06:33Z` from audited training table `data_hash=cf5d68dc`, audit policy `task04.1-v2`, feature schema `2026.06-v2`.

## 1. Dataset Eligibility Summary

- **Total observations:** 4933
- **Valid opening labels (`list_open_gain_pct` non-null):** 3569
- **Eligible opening observations (valid label + `listing_date`):** 3569
- **Excluded observations (missing/placeholder/unresolved/invalid label):** 1364
- **Primary India benchmark (`IN_MAIN` + `IN_SME`):** 2787 total, 2193 eligible
- **International challenger scope (`US`, `HK`, `OTHER`):** 2146 total, 1376 eligible (kept outside primary India benchmarks)

### Segment Breakdown

| Market | Scope | Total | Valid open | Eligible | Excl (no open) | Miss sched (elig) | Miss mkt ctx (elig) | Miss sub_total (elig) | Has D1 (elig) | Has D2 (elig) |
|---|---|---|---|---|---|---|---|---|---|---|
| IN_MAIN | primary_india | 1029 | 608 | 608 | 421 | 13 | 12 | 148 | 301 | 305 |
| IN_SME | primary_india | 1758 | 1585 | 1585 | 173 | 854 | 850 | 1083 | 489 | 491 |
| US | challenger_international | 1721 | 1093 | 1093 | 628 | 1093 | 1093 | 1093 | 0 | 0 |
| HK | challenger_international | 323 | 283 | 283 | 40 | 283 | 283 | 283 | 0 | 0 |
| OTHER | challenger_international | 102 | 0 | 0 | 102 | 0 | 0 | 0 | 0 | 0 |

### India Evaluation Period Eligibility (`2022–2026`, `2026` Partial Year)

| Year | Partial? | IN_MAIN total | IN_MAIN elig | IN_MAIN sched | IN_MAIN sub_total | IN_SME total | IN_SME elig | IN_SME sched | IN_SME sub_total |
|---|---|---|---|---|---|---|---|---|---|
| 2018 | no | 38 | 19 | 19 | 15 | 209 | 185 | 124 | 119 |
| 2019 | no | 24 | 16 | 16 | 14 | 73 | 60 | 41 | 40 |
| 2020 | no | 24 | 12 | 11 | 11 | 45 | 31 | 22 | 22 |
| 2021 | no | 91 | 43 | 42 | 33 | 77 | 73 | 51 | 50 |
| 2022 | no | 46 | 24 | 24 | 17 | 154 | 139 | 97 | 97 |
| 2023 | no | 85 | 53 | 53 | 30 | 249 | 219 | 160 | 160 |
| 2024 | no | 134 | 86 | 86 | 46 | 250 | 240 | 117 | 5 |
| 2025 | no | 154 | 92 | 92 | 47 | 270 | 248 | 12 | 0 |
| 2026 | yes (partial) | 108 | 86 | 86 | 78 | 52 | 44 | 0 | 0 |

### Eligibility by Prediction Stage (India `2022–2026` vs All Years)

| Market | Period | Stage | Reused from | Eligible labels | Cutoff available | Coincident | Stage signal present | Signal definition |
|---|---|---|---|---|---|---|---|---|
| IN_MAIN | all_years | pre_open | — | 608 | 596 | 0 | 307 | price band + pre-open market context |
| IN_MAIN | all_years | day1 | — | 608 | 595 | 0 | 301 | day-1 total subscription present |
| IN_MAIN | all_years | day2 | — | 608 | 595 | 0 | 305 | day-2 total subscription present |
| IN_MAIN | all_years | close | — | 608 | 595 | 0 | 460 | final total subscription present |
| IN_MAIN | all_years | pre_listing | close | 608 | 608 | 0 | 460 | reuses close stage (closing subscription present) |
| IN_MAIN | eval_2022_2026 | pre_open | — | 341 | 341 | 0 | 76 | price band + pre-open market context |
| IN_MAIN | eval_2022_2026 | day1 | — | 341 | 341 | 0 | 76 | day-1 total subscription present |
| IN_MAIN | eval_2022_2026 | day2 | — | 341 | 341 | 0 | 76 | day-2 total subscription present |
| IN_MAIN | eval_2022_2026 | close | — | 341 | 341 | 0 | 218 | final total subscription present |
| IN_MAIN | eval_2022_2026 | pre_listing | close | 341 | 341 | 0 | 218 | reuses close stage (closing subscription present) |
| IN_SME | all_years | pre_open | — | 1585 | 735 | 0 | 137 | price band + pre-open market context |
| IN_SME | all_years | day1 | — | 1585 | 731 | 0 | 489 | day-1 total subscription present |
| IN_SME | all_years | day2 | — | 1585 | 731 | 7 | 491 | day-2 total subscription present |
| IN_SME | all_years | close | — | 1585 | 732 | 7 | 502 | final total subscription present |
| IN_SME | all_years | pre_listing | close | 1585 | 1585 | 0 | 502 | reuses close stage (closing subscription present) |
| IN_SME | eval_2022_2026 | pre_open | — | 890 | 386 | 0 | 83 | price band + pre-open market context |
| IN_SME | eval_2022_2026 | day1 | — | 890 | 386 | 0 | 261 | day-1 total subscription present |
| IN_SME | eval_2022_2026 | day2 | — | 890 | 386 | 0 | 262 | day-2 total subscription present |
| IN_SME | eval_2022_2026 | close | — | 890 | 386 | 0 | 262 | final total subscription present |
| IN_SME | eval_2022_2026 | pre_listing | close | 890 | 890 | 0 | 262 | reuses close stage (closing subscription present) |

> **Strict Point-in-Time Eligibility Note (Task 07A.1):** In `2022–2026`, `IN_MAIN` has `341/341` rows with known bidding/closing cutoffs; `IN_SME` has `386/890` rows with known bidding/closing cutoffs and `504/890` unknown-cutoff rows (which are excluded from strict PIT metrics and reported separately in `BASELINE_MODEL_REPORT.md` §6, including for `pre_listing` reused-close evaluation).

## 2. Feature Coverage Across All 86 Implemented Features

| Feature | Family | Stage | Miss ALL % | Miss IN_MAIN % | Miss IN_SME % | Miss IN 2022-26 % | Uniq IN_MAIN | Uniq IN_SME | Live feed |
|---|---|---|---|---|---|---|---|---|---|
| `log_issue_size_usd_m` | structure | pre_open | 68.4% | 100.0% | 100.0% | 100.0% | 0 | 0 | absent in live feed (NaN) |
| `log_issue_size_m` | structure | pre_open | 7.4% | 9.1% | 0.3% | 0.4% | 632 | 1190 | available |
| `log_price_ref` | structure | pre_open | 88.6% | 59.8% | 91.6% | 87.8% | 345 | 102 | available |
| `price_band_width_pct` | structure | pre_open | 88.6% | 59.8% | 91.6% | 87.8% | 304 | 95 | available |
| `lot_size` | structure | pre_open | 45.1% | 28.3% | 6.3% | 9.6% | 171 | 22 | available |
| `log_min_retail_ticket` | structure | pre_open | 88.9% | 59.8% | 92.3% | 87.8% | 205 | 50 | available |
| `fresh_issue_pct` | structure | pre_open | 81.1% | 42.1% | 81.0% | 59.4% | 367 | 65 | available |
| `ofs_pct` | structure | pre_open | 95.9% | 87.1% | 96.0% | 93.0% | 85 | 64 | available |
| `listing_month` | calendar | pre_open | 0.0% | 0.0% | 0.0% | 0.0% | 12 | 12 | available |
| `listing_weekday` | calendar | pre_open | 0.0% | 0.0% | 0.0% | 0.0% | 5 | 6 | available |
| `days_close_to_listing` | calendar | pre_open | 68.4% | 28.3% | 53.3% | 46.2% | 29 | 15 | available |
| `market` | identity | pre_open | 0.0% | 0.0% | 0.0% | 0.0% | 1 | 1 | available |
| `exchange` | identity | pre_open | 45.4% | 28.3% | 74.1% | 53.6% | 4 | 2 | available |
| `sector` | identity | pre_open | 45.5% | 59.7% | 64.2% | 74.6% | 15 | 15 | absent in live feed (NaN) |
| `idx_ret_5d` | market_conditions | pre_open | 68.3% | 28.2% | 53.1% | 46.1% | 591 | 576 | available |
| `idx_ret_10d` | market_conditions | pre_open | 68.3% | 28.2% | 53.1% | 46.1% | 591 | 576 | available |
| `idx_ret_20d` | market_conditions | pre_open | 68.3% | 28.2% | 53.1% | 46.1% | 591 | 576 | available |
| `idx_vol_20d` | market_conditions | pre_open | 68.3% | 28.2% | 53.1% | 46.1% | 591 | 576 | available |
| `idx_drawdown_60d` | market_conditions | pre_open | 68.3% | 28.2% | 53.1% | 46.1% | 510 | 474 | available |
| `vix_level` | market_conditions | pre_open | 68.7% | 30.3% | 53.1% | 46.1% | 487 | 443 | available |
| `idx_ret_issue_window` | market_conditions | close | 68.4% | 28.3% | 53.4% | 46.2% | 602 | 661 | unavailable live pre-EOD |
| `hist_ipo_ret_mean_5` | historical_regime | pre_open | 68.6% | 29.4% | 53.3% | 46.2% | 334 | 364 | available (causal audited history) |
| `hist_ipo_ret_mean_10` | historical_regime | pre_open | 68.7% | 29.7% | 53.4% | 46.2% | 332 | 362 | available (causal audited history) |
| `hist_ipo_ret_mean_20` | historical_regime | pre_open | 69.1% | 31.4% | 53.4% | 46.2% | 326 | 361 | available (causal audited history) |
| `hist_ipo_ret_median_20` | historical_regime | pre_open | 68.6% | 29.4% | 53.3% | 46.2% | 190 | 255 | available (causal audited history) |
| `hist_ipo_discount_freq_20` | historical_regime | pre_open | 68.6% | 29.4% | 53.3% | 46.2% | 14 | 12 | available (causal audited history) |
| `hist_ipo_ret_std_20` | historical_regime | pre_open | 68.6% | 29.4% | 53.3% | 46.2% | 335 | 362 | available (causal audited history) |
| `hist_ipo_sub_median_20` | historical_regime | pre_open | 70.4% | 29.0% | 58.5% | 46.2% | 222 | 155 | available (causal audited history) |
| `missing_price_band_flag` | data_quality | pre_open | 0.0% | 0.0% | 0.0% | 0.0% | 2 | 2 | available |
| `missing_schedule_flag` | data_quality | pre_open | 0.0% | 0.0% | 0.0% | 0.0% | 2 | 2 | available |
| `timestamp_reliability` | data_quality | pre_open | 0.0% | 0.0% | 0.0% | 0.0% | 2 | 2 | available |
| `log_sub_qib_d1` | subscription | day1 | 92.9% | 71.6% | 96.6% | 91.7% | 125 | 52 | available |
| `log_sub_nii_d1` | subscription | day1 | 90.9% | 63.8% | 95.7% | 91.8% | 175 | 56 | available |
| `log_sub_retail_d1` | subscription | day1 | 81.4% | 63.9% | 68.8% | 74.4% | 183 | 248 | available |
| `log_sub_total_d1` | subscription | day1 | 80.6% | 60.7% | 68.4% | 74.5% | 175 | 250 | available |
| `ratio_retail_qib_d1` | subscription | day1 | 93.4% | 74.1% | 96.6% | 91.7% | 240 | 60 | available |
| `ratio_nii_qib_d1` | subscription | day1 | 94.2% | 73.7% | 99.1% | 94.7% | 247 | 16 | available |
| `qib_vs_total_d1` | demand_dynamics | day1 | 92.9% | 71.6% | 96.6% | 91.7% | 282 | 60 | available |
| `missing_sub_qib_d1_flag` | data_quality | day1 | 0.0% | 0.0% | 0.0% | 0.0% | 2 | 2 | available |
| `obs_count_day1` | data_quality | day1 | 0.0% | 0.0% | 0.0% | 0.0% | 5 | 5 | available |
| `log_sub_qib_d2` | subscription | day2 | 90.9% | 64.4% | 95.2% | 89.3% | 203 | 76 | available |
| `log_sub_nii_d2` | subscription | day2 | 90.4% | 61.5% | 95.6% | 91.7% | 234 | 76 | available |
| `log_sub_retail_d2` | subscription | day2 | 80.6% | 61.1% | 68.2% | 74.4% | 232 | 349 | available |
| `log_sub_total_d2` | subscription | day2 | 80.3% | 60.1% | 68.1% | 74.4% | 260 | 341 | available |
| `ratio_retail_qib_d2` | subscription | day2 | 91.1% | 65.4% | 95.2% | 89.3% | 345 | 84 | available |
| `ratio_nii_qib_d2` | subscription | day2 | 92.1% | 65.2% | 98.2% | 92.9% | 347 | 31 | available |
| `delta_sub_total_d1_d2` | demand_dynamics | day2 | 80.7% | 60.9% | 68.8% | 74.5% | 284 | 395 | available |
| `log_growth_sub_total_d1_d2` | demand_dynamics | day2 | 80.7% | 60.9% | 68.8% | 74.5% | 392 | 529 | available |
| `delta_sub_qib_d1_d2` | demand_dynamics | day2 | 92.9% | 71.7% | 96.6% | 91.7% | 199 | 53 | available |
| `log_growth_sub_qib_d1_d2` | demand_dynamics | day2 | 92.9% | 71.7% | 96.6% | 91.7% | 249 | 55 | available |
| `delta_sub_retail_d1_d2` | demand_dynamics | day2 | 81.6% | 64.2% | 69.2% | 74.4% | 260 | 384 | available |
| `log_growth_sub_retail_d1_d2` | demand_dynamics | day2 | 81.6% | 64.2% | 69.2% | 74.4% | 341 | 501 | available |
| `divergence_retail_qib_d1_d2` | demand_dynamics | day2 | 93.4% | 74.2% | 96.6% | 91.7% | 265 | 60 | available |
| `momentum_sub_total_d1_d2` | demand_dynamics | day2 | 80.9% | 61.0% | 69.1% | 74.6% | 391 | 525 | available |
| `qib_vs_total_d2` | demand_dynamics | day2 | 90.9% | 64.4% | 95.2% | 89.3% | 364 | 84 | available |
| `delta_qib_vs_total_d1_d2` | demand_dynamics | day2 | 92.9% | 71.7% | 96.6% | 91.7% | 291 | 60 | available |
| `missing_sub_qib_d2_flag` | data_quality | day2 | 0.0% | 0.0% | 0.0% | 0.0% | 2 | 2 | available |
| `obs_count_day2` | data_quality | day2 | 0.0% | 0.0% | 0.0% | 0.0% | 9 | 9 | available |
| `coverage_gap_d1_d2_flag` | data_quality | day2 | 68.4% | 28.3% | 53.4% | 46.2% | 2 | 2 | available |
| `log_sub_qib` | subscription | close | 80.8% | 17.6% | 94.5% | 67.9% | 603 | 95 | available |
| `log_sub_nii` | subscription | close | 81.5% | 18.1% | 96.0% | 72.2% | 598 | 70 | available |
| `log_sub_snii` | subscription | close | 92.8% | 65.3% | 100.0% | 76.2% | 341 | 0 | available |
| `log_sub_bnii` | subscription | close | 92.8% | 65.3% | 100.0% | 76.2% | 347 | 0 | available |
| `log_sub_retail` | subscription | close | 65.8% | 22.7% | 67.6% | 56.2% | 541 | 474 | available |
| `log_sub_employee` | subscription | close | 94.5% | 74.1% | 99.7% | 90.5% | 224 | 6 | optional (if category exists) |
| `log_sub_shareholder` | subscription | close | 99.8% | 99.2% | 100.0% | 99.5% | 8 | 0 | optional (if category exists) |
| `log_sub_total` | subscription | close | 71.3% | 18.0% | 67.5% | 55.0% | 603 | 428 | available |
| `ratio_retail_qib` | subscription | close | 82.3% | 24.7% | 94.5% | 70.3% | 635 | 97 | available |
| `ratio_nii_qib` | subscription | close | 82.5% | 20.0% | 97.7% | 72.8% | 656 | 41 | available |
| `delta_sub_total_d2_close` | demand_dynamics | close | 81.9% | 67.5% | 68.1% | 77.2% | 314 | 476 | available |
| `log_growth_sub_total_d2_close` | demand_dynamics | close | 81.9% | 67.5% | 68.1% | 77.2% | 334 | 551 | available |
| `delta_sub_qib_d2_close` | demand_dynamics | close | 92.0% | 69.9% | 95.2% | 91.1% | 297 | 83 | available |
| `log_growth_sub_qib_d2_close` | demand_dynamics | close | 92.0% | 69.9% | 95.2% | 91.1% | 306 | 83 | available |
| `delta_sub_retail_d2_close` | demand_dynamics | close | 82.5% | 70.7% | 68.2% | 77.0% | 272 | 485 | available |
| `log_growth_sub_retail_d2_close` | demand_dynamics | close | 82.5% | 70.7% | 68.2% | 77.0% | 301 | 552 | available |
| `divergence_retail_qib_d2_close` | demand_dynamics | close | 92.9% | 74.1% | 95.2% | 91.5% | 266 | 84 | available |
| `final_session_velocity_total` | demand_dynamics | close | 82.1% | 67.6% | 68.6% | 77.2% | 333 | 552 | available |
| `demand_accel_total` | demand_dynamics | close | 82.4% | 68.4% | 69.2% | 77.3% | 325 | 541 | available |
| `qib_vs_total_close` | demand_dynamics | close | 81.6% | 21.0% | 94.5% | 69.6% | 668 | 97 | available |
| `delta_qib_vs_total_d2_close` | demand_dynamics | close | 92.3% | 71.4% | 95.2% | 91.7% | 294 | 84 | available |
| `has_category_sub` | data_quality | close | 0.0% | 0.0% | 0.0% | 0.0% | 2 | 2 | available |
| `missing_sub_qib_flag` | data_quality | close | 0.0% | 0.0% | 0.0% | 0.0% | 2 | 2 | available |
| `missing_sub_nii_flag` | data_quality | close | 0.0% | 0.0% | 0.0% | 0.0% | 2 | 2 | available |
| `missing_sub_retail_flag` | data_quality | close | 0.0% | 0.0% | 0.0% | 0.0% | 2 | 2 | available |
| `obs_count_close` | data_quality | close | 0.0% | 0.0% | 0.0% | 0.0% | 16 | 14 | available |
| `coverage_gap_count` | data_quality | close | 68.4% | 28.3% | 53.4% | 46.2% | 3 | 3 | available |

## 3. Constant and Near-Constant Features (`dominant_share >= 95%` or `unique <= 1`)

| Feature | Scope | Kind | Unique non-null | Dominant share |
|---|---|---|---|---|
| `log_issue_size_usd_m` | IN_MAIN | all_missing | 0 | 0.000 |
| `log_issue_size_usd_m` | IN_SME | all_missing | 0 | 0.000 |
| `market` | IN_MAIN | constant | 1 | 1.000 |
| `market` | IN_SME | constant | 1 | 1.000 |
| `exchange` | IN_MAIN | near_constant | 4 | 0.973 |
| `missing_sub_qib_d1_flag` | IN_SME | near_constant | 2 | 0.966 |
| `missing_sub_qib_d2_flag` | IN_SME | near_constant | 2 | 0.952 |
| `log_sub_snii` | IN_SME | all_missing | 0 | 0.000 |
| `log_sub_bnii` | IN_SME | all_missing | 0 | 0.000 |
| `log_sub_shareholder` | IN_SME | all_missing | 0 | 0.000 |
| `missing_sub_nii_flag` | IN_SME | near_constant | 2 | 0.960 |

## 4. Historical Availability by Year & Source (Missingness Regime Analysis)

Missingness strongly reflects upstream historical sources rather than random item omission:
- `aman` (historical India mainboard/SME baseline) lacks `open_date`/`close_date`, `price_low`/`price_high`, `sector`, and day-wise `_d1`/`_d2` readings.
- `hf` / `hf+px_join` provides schedule dates (`open_date`/`close_date`), category subscriptions, and day-wise `_d1`/`_d2` coverage starting mainly in 2017+ (`IN_MAIN`) and 2020+ (`IN_SME`).
- `sector` drops to near-0% in `2024–2026` India rows and is absent (`NaN`) in live NSE/Chittorgarh feeds.

### Source-Level Coverage (India Combined)

| Source | Rows | Price band % | Schedule % | Sector % | sub_total % | sub_qib % | sub_d1 % |
|---|---|---|---|---|---|---|---|
| aman | 212 | 0.0% | 0.0% | 0.0% | 100.0% | 97.2% | 0.0% |
| aman+balabaskar+hf+karan+nikhil+rimarusama+rohan+rohan_main+thabresh+warcoder | 12 | 100.0% | 100.0% | 100.0% | 41.7% | 41.7% | 100.0% |
| aman+balabaskar+hf+karan+nikhil+rohan+rohan_main+thabresh+warcoder | 1 | 100.0% | 100.0% | 100.0% | 0.0% | 0.0% | 100.0% |
| aman+balabaskar+hf+karan+rimarusama+rohan+rohan_main+thabresh | 9 | 88.9% | 100.0% | 100.0% | 66.7% | 66.7% | 100.0% |
| aman+balabaskar+hf+karan+rimarusama+rohan+rohan_main+thabresh+warcoder | 34 | 100.0% | 100.0% | 100.0% | 88.2% | 85.3% | 100.0% |
| aman+balabaskar+hf+karan+rohan+rohan_main+thabresh | 49 | 100.0% | 100.0% | 100.0% | 89.8% | 93.9% | 91.8% |
| aman+balabaskar+hf+karan+rohan+rohan_main+thabresh+warcoder | 1 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| aman+balabaskar+hf+karan+thabresh | 1 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 0.0% |
| aman+balabaskar+karan+rimarusama+rohan+rohan_main+thabresh+warcoder | 1 | 0.0% | 100.0% | 0.0% | 100.0% | 100.0% | 0.0% |
| aman+balabaskar+karan+rimarusama+thabresh+warcoder | 1 | 0.0% | 100.0% | 0.0% | 100.0% | 100.0% | 0.0% |
| aman+balabaskar+karan+rohan+rohan_main+thabresh | 4 | 0.0% | 100.0% | 0.0% | 100.0% | 50.0% | 0.0% |
| aman+balabaskar+karan+thabresh | 9 | 0.0% | 0.0% | 0.0% | 77.8% | 100.0% | 0.0% |
| aman+hf+karan+nikhil+rimarusama+rohan+rohan_main+thabresh+warcoder | 24 | 100.0% | 100.0% | 100.0% | 54.2% | 54.2% | 100.0% |
| aman+hf+karan+nikhil+rimarusama+rohan+rohan_main+warcoder | 59 | 100.0% | 100.0% | 100.0% | 66.1% | 76.3% | 100.0% |
| aman+hf+karan+rimarusama | 1 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| aman+hf+karan+rimarusama+rohan+rohan_main | 5 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| aman+hf+karan+rimarusama+rohan+rohan_main+thabresh+warcoder | 1 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| aman+hf+karan+rimarusama+rohan+rohan_main+warcoder | 30 | 100.0% | 100.0% | 100.0% | 80.0% | 90.0% | 100.0% |
| aman+hf+karan+rohan+rohan_main | 28 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| aman+hf+karan+rohan+rohan_main+thabresh+warcoder | 1 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| aman+hf+nikhil+rimarusama+rohan+rohan_main+thabresh+warcoder | 1 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| aman+hf+nikhil+rimarusama+rohan+rohan_main+warcoder | 1 | 100.0% | 100.0% | 100.0% | 0.0% | 0.0% | 100.0% |
| aman+hf+rohan+rohan_main | 13 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 84.6% |
| aman+karan | 63 | 0.0% | 0.0% | 0.0% | 100.0% | 100.0% | 0.0% |
| aman+karan+nikhil+rimarusama+rohan+rohan_main+warcoder | 1 | 0.0% | 100.0% | 0.0% | 100.0% | 100.0% | 0.0% |
| aman+karan+nikhil+rohan+rohan_main+warcoder | 1 | 0.0% | 100.0% | 0.0% | 100.0% | 100.0% | 0.0% |
| aman+karan+rimarusama | 1 | 0.0% | 100.0% | 0.0% | 100.0% | 100.0% | 0.0% |
| aman+karan+rimarusama+rohan+rohan_main | 36 | 0.0% | 100.0% | 0.0% | 47.2% | 50.0% | 0.0% |
| aman+karan+rimarusama+rohan+rohan_main+warcoder | 10 | 0.0% | 100.0% | 0.0% | 30.0% | 40.0% | 0.0% |
| aman+karan+rimarusama+warcoder | 1 | 0.0% | 100.0% | 0.0% | 100.0% | 0.0% | 0.0% |
| aman+karan+rohan+rohan_main | 69 | 0.0% | 100.0% | 0.0% | 34.8% | 31.9% | 0.0% |
| aman+karan+thabresh | 1 | 0.0% | 0.0% | 0.0% | 100.0% | 100.0% | 0.0% |
| aman+karan+warcoder | 1 | 0.0% | 100.0% | 0.0% | 100.0% | 100.0% | 0.0% |
| aman+rimarusama+rohan+rohan_main | 4 | 0.0% | 100.0% | 0.0% | 50.0% | 50.0% | 0.0% |
| aman+rohan+rohan_main | 2 | 0.0% | 100.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| aman_sme | 931 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| aman_sme+hf | 116 | 13.8% | 100.0% | 92.2% | 62.1% | 0.9% | 56.9% |
| aman_sme+hf+rimarusama | 30 | 10.0% | 96.7% | 90.0% | 46.7% | 3.3% | 43.3% |
| aman_sme+hf+rimarusama+warcoder | 114 | 36.0% | 100.0% | 97.4% | 100.0% | 33.3% | 100.0% |
| aman_sme+hf+warcoder | 129 | 27.1% | 99.2% | 93.8% | 100.0% | 15.5% | 100.0% |
| aman_sme+rimarusama | 117 | 0.0% | 100.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| aman_sme+rimarusama+warcoder | 21 | 0.0% | 100.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| aman_sme+warcoder | 9 | 0.0% | 100.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| balabaskar+hf+karan+nikhil+rimarusama+rohan+rohan_main+thabresh+warcoder | 2 | 100.0% | 100.0% | 100.0% | 50.0% | 50.0% | 100.0% |
| balabaskar+hf+nikhil+rimarusama+rohan+rohan_main+warcoder | 1 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| balabaskar+hf+nikhil+rohan+rohan_main+thabresh | 1 | 100.0% | 100.0% | 100.0% | 0.0% | 0.0% | 100.0% |
| balabaskar+hf+rimarusama+rohan+rohan_main+thabresh | 1 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| balabaskar+hf+rohan+rohan_main+thabresh | 3 | 100.0% | 100.0% | 100.0% | 100.0% | 66.7% | 100.0% |
| balabaskar+hf+thabresh | 1 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| balabaskar+nikhil+rimarusama+rohan+rohan_main+thabresh+warcoder | 1 | 0.0% | 100.0% | 0.0% | 100.0% | 100.0% | 0.0% |
| balabaskar+nikhil+thabresh | 2 | 0.0% | 0.0% | 0.0% | 50.0% | 100.0% | 0.0% |
| balabaskar+rohan+rohan_main+thabresh | 1 | 0.0% | 100.0% | 0.0% | 100.0% | 100.0% | 0.0% |
| balabaskar+thabresh+warcoder | 1 | 0.0% | 100.0% | 0.0% | 100.0% | 100.0% | 0.0% |
| hf | 80 | 11.2% | 100.0% | 90.0% | 51.2% | 2.5% | 46.2% |
| hf+karan+nikhil+rimarusama+rohan+rohan_main+thabresh+warcoder | 1 | 100.0% | 100.0% | 100.0% | 0.0% | 0.0% | 100.0% |
| hf+karan+nikhil+rimarusama+rohan+rohan_main+warcoder | 29 | 100.0% | 100.0% | 100.0% | 72.4% | 82.8% | 96.6% |
| hf+karan+rimarusama+rohan+rohan_main | 8 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| hf+karan+rimarusama+rohan+rohan_main+warcoder | 30 | 100.0% | 100.0% | 100.0% | 80.0% | 90.0% | 100.0% |
| hf+karan+rohan+rohan_main | 25 | 100.0% | 100.0% | 100.0% | 96.0% | 88.0% | 92.0% |
| hf+karan+rohan+rohan_main+warcoder | 2 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| hf+nikhil+rimarusama+rohan+rohan_main+thabresh+warcoder | 3 | 100.0% | 100.0% | 100.0% | 66.7% | 66.7% | 100.0% |
| hf+nikhil+rimarusama+rohan+rohan_main+warcoder | 6 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| hf+rimarusama | 29 | 13.8% | 93.1% | 89.7% | 69.0% | 0.0% | 65.5% |
| hf+rimarusama+rohan+rohan_main | 2 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| hf+rimarusama+rohan+rohan_main+warcoder | 3 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| hf+rimarusama+warcoder | 82 | 36.6% | 100.0% | 93.9% | 100.0% | 31.7% | 100.0% |
| hf+rohan+rohan_main | 25 | 100.0% | 96.0% | 100.0% | 100.0% | 100.0% | 96.0% |
| hf+warcoder | 101 | 10.9% | 96.0% | 88.1% | 99.0% | 8.9% | 95.0% |
| karan+nikhil+rohan+rohan_main+warcoder | 1 | 0.0% | 100.0% | 0.0% | 100.0% | 100.0% | 0.0% |
| karan+rimarusama+rohan+rohan_main | 34 | 0.0% | 100.0% | 0.0% | 55.9% | 61.8% | 0.0% |
| karan+rimarusama+rohan+rohan_main+warcoder | 5 | 0.0% | 100.0% | 0.0% | 60.0% | 60.0% | 0.0% |
| karan+rimarusama+warcoder | 2 | 0.0% | 100.0% | 0.0% | 100.0% | 100.0% | 0.0% |
| karan+rohan+rohan_main | 19 | 0.0% | 100.0% | 0.0% | 42.1% | 36.8% | 0.0% |
| karan+rohan+rohan_main+warcoder | 1 | 0.0% | 100.0% | 0.0% | 100.0% | 100.0% | 0.0% |
| karan+warcoder | 1 | 0.0% | 100.0% | 0.0% | 100.0% | 100.0% | 0.0% |
| nikhil | 3 | 0.0% | 0.0% | 0.0% | 100.0% | 0.0% | 0.0% |
| rimarusama+rohan+rohan_main | 11 | 0.0% | 100.0% | 0.0% | 90.9% | 90.9% | 0.0% |
| rohan+rohan_main | 115 | 0.0% | 100.0% | 0.0% | 99.1% | 99.1% | 0.0% |

### Year-by-Year India Availability (%)

| Year | India n | price_ref | lot_size | fresh % | sector | idx_ret_20d | hist_ret_20 | sub_d1 | sub_d2 | sub_total | sub_qib | mom_d1_d2 | vel_close |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2009 | 21 | 76 | 76 | 76 | 76 | 76 | 0 | 67 | 71 | 100 | 100 | 67 | 71 |
| 2010 | 105 | 57 | 64 | 60 | 57 | 64 | 50 | 54 | 56 | 97 | 96 | 54 | 54 |
| 2011 | 58 | 53 | 69 | 67 | 53 | 69 | 69 | 47 | 53 | 93 | 76 | 47 | 50 |
| 2012 | 29 | 31 | 83 | 28 | 31 | 45 | 38 | 31 | 31 | 52 | 52 | 31 | 31 |
| 2013 | 40 | 8 | 92 | 5 | 8 | 10 | 10 | 5 | 8 | 15 | 15 | 5 | 8 |
| 2014 | 50 | 10 | 92 | 6 | 10 | 14 | 14 | 10 | 10 | 18 | 18 | 10 | 10 |
| 2015 | 69 | 29 | 90 | 23 | 29 | 32 | 30 | 29 | 29 | 36 | 38 | 28 | 25 |
| 2016 | 102 | 26 | 89 | 18 | 26 | 29 | 29 | 26 | 26 | 33 | 33 | 26 | 24 |
| 2017 | 230 | 24 | 75 | 12 | 59 | 66 | 65 | 19 | 18 | 24 | 20 | 18 | 17 |
| 2018 | 247 | 20 | 76 | 6 | 65 | 68 | 67 | 62 | 64 | 69 | 18 | 59 | 60 |
| 2019 | 97 | 24 | 91 | 21 | 53 | 72 | 70 | 65 | 65 | 72 | 22 | 65 | 62 |
| 2020 | 69 | 20 | 84 | 30 | 52 | 67 | 67 | 61 | 64 | 78 | 32 | 61 | 61 |
| 2021 | 168 | 40 | 83 | 42 | 66 | 72 | 73 | 68 | 67 | 74 | 44 | 67 | 56 |
| 2022 | 200 | 24 | 94 | 64 | 69 | 72 | 72 | 70 | 70 | 70 | 25 | 70 | 63 |
| 2023 | 334 | 40 | 92 | 68 | 71 | 72 | 72 | 71 | 71 | 71 | 40 | 71 | 63 |
| 2024 | 384 | 0 | 88 | 21 | 2 | 55 | 55 | 2 | 2 | 26 | 26 | 2 | 2 |
| 2025 | 424 | 0 | 88 | 20 | 0 | 28 | 28 | 0 | 0 | 24 | 24 | 0 | 0 |
| 2026 | 160 | 0 | 92 | 54 | 0 | 60 | 60 | 0 | 0 | 62 | 62 | 0 | 0 |

## 5. High-Correlation Pairs (`|r| >= 0.85`, Observational Only)

Observed **60** pairs in `IN_MAIN`, **77** pairs in `IN_SME`, and **58** pairs overall. Features are NOT eliminated based on full-dataset correlation; any learned feature selection or regularization in Task 07B must happen strictly inside each training fold.

| Feature A | Feature B | r (IN_MAIN) | Shared n |
|---|---|---|---|
| `fresh_issue_pct` | `ofs_pct` | -1.000 | 85 |
| `log_growth_sub_total_d1_d2` | `momentum_sub_total_d1_d2` | +1.000 | 401 |
| `missing_schedule_flag` | `timestamp_reliability` | -1.000 | 1029 |
| `log_sub_nii` | `log_sub_bnii` | +0.999 | 224 |
| `coverage_gap_d1_d2_flag` | `coverage_gap_count` | +0.993 | 738 |
| `log_sub_nii` | `log_sub_snii` | +0.993 | 224 |
| `obs_count_day1` | `obs_count_day2` | +0.992 | 1029 |
| `log_sub_snii` | `log_sub_bnii` | +0.984 | 357 |
| `missing_price_band_flag` | `coverage_gap_count` | +0.984 | 738 |
| `ratio_retail_qib` | `ratio_nii_qib` | +0.984 | 772 |
| `obs_count_day2` | `coverage_gap_count` | -0.983 | 738 |
| `obs_count_day2` | `coverage_gap_d1_d2_flag` | -0.977 | 738 |
| `missing_price_band_flag` | `obs_count_day2` | -0.976 | 1029 |
| `log_sub_retail_d1` | `log_sub_retail_d2` | +0.971 | 368 |
| `obs_count_day1` | `coverage_gap_d1_d2_flag` | -0.968 | 738 |
| `missing_price_band_flag` | `coverage_gap_d1_d2_flag` | +0.967 | 738 |
| `obs_count_day1` | `coverage_gap_count` | -0.963 | 738 |
| `log_sub_bnii` | `log_sub_total` | +0.960 | 229 |
| `missing_price_band_flag` | `obs_count_day1` | -0.956 | 1029 |
| `lot_size` | `delta_sub_qib_d2_close` | -0.953 | 310 |
| `log_sub_snii` | `log_sub_total` | +0.952 | 229 |
| `log_sub_nii` | `log_sub_total` | +0.951 | 827 |
| `missing_sub_qib_d2_flag` | `obs_count_day2` | -0.945 | 1029 |
| `log_sub_snii` | `log_sub_retail` | +0.941 | 216 |
| `final_session_velocity_total` | `demand_accel_total` | +0.939 | 325 |

## 6. Stage-Level Mean Coverage & Task 07B Readiness

| Stage | Implemented features | Mean cov IN_MAIN % | Mean cov IN_SME % | Mean cov ALL % |
|---|---|---|---|---|
| pre_open | 30 | 68.6% | 51.8% | 46.1% |
| day1 | 39 | 63.6% | 46.9% | 42.5% |
| day2 | 58 | 57.0% | 40.2% | 36.1% |
| close | 86 | 57.1% | 37.4% | 34.5% |
| pre_listing | 86 | 60.0% | 42.8% | 41.1% |

### Feature Readiness Summary for Task 07B
- **Core ready (high historical & live coverage):** `log_issue_size_m`, `lot_size`, `listing_month`, `listing_weekday`, `market`, `timestamp_reliability`, `missing_*` indicators, and stage subscription multiples (`log_sub_total*`, `log_sub_retail*`, `log_sub_qib*` in `IN_MAIN`).
- **Schedule-gated features (~46–72% India historical, ~100% live):** `idx_ret_5d/10d/20d`, `idx_vol_20d`, `idx_drawdown_60d`, `vix_level`, `hist_ipo_*`, `days_close_to_listing`, `momentum_sub_total_d1_d2`, `final_session_velocity_total`, `demand_accel_total`, `coverage_gap_*`.
- **Low/sparse historical or live-absent features (keep missingness explicit, verify per-segment):** `log_issue_size_usd_m` (`0%` India), `log_sub_shareholder` (`0.8%` `IN_MAIN`), `log_sub_snii`/`bnii`/`employee` (`0%` `IN_SME`), `sector` (`0%` in `2025–2026` & live feeds), `price_band` (`8.4%` `IN_SME` historical vs `~100%` live).
