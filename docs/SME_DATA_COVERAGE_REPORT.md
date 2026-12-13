# SME Data Coverage, Exclusion & Fallback Investigation (Task 07C)

Generated `2026-12-12T18:52:18Z` | Dataset `cf5d68dc` (`task04.1-v2`) | Schema `2026.06-v2`.

## 1. Strict PIT Coverage & Permitted Historical Recovery Check

- **IN_SME `2022–2026` valid opening-label IPOs:** `890`
- **Strict PIT eligible (known `open_date` & `close_date`):** `386`
- **Excluded from strict PIT (missing schedule dates):** `504` (`56.6%`)
- **Raw historical source recovery audit:** dataset_manifest.json records raw_inputs_available=false and historical CSV builders confirm aman_sme (the sole source of all 504 excluded rows) carries no open_date/close_date or subscription columns; rimarusama ends May 2025 (NSE only, no subscriptions) and hf stops early 2024.
- **Verdict on recovery:** `0` excluded rows are recoverable offline from local permitted inputs; zero missing dates or subscriptions were fabricated.

## 2. Exclusion & Feature Availability Breakdown by Year (`IN_SME`, `2022–2026`)

| Year (*partial) | Valid Open | Strict PIT (Has Sched) | Excluded (No Sched) | Has sub_total | Has Any Sub | Has Price Band | Sole/Top Excluded Source |
|---|---|---|---|---|---|---|---|
| 2022 | 139 | 97 | 42 | 97 | 97 | 15 | aman_sme |
| 2023 | 219 | 160 | 59 | 160 | 160 | 66 | aman_sme |
| 2024 | 240 | 117 | 123 | 5 | 5 | 2 | aman_sme |
| 2025 | 248 | 12 | 236 | 0 | 0 | 0 | aman_sme |
| 2026* | 44 | 0 | 44 | 0 | 0 | 0 | aman_sme |

## 3. Population Comparison & Temporal Distribution Shift (`Eligible` vs `Excluded`, `2022–2023` vs `2024–2025`)

| Cohort | n | Size Med (M) | Offer Px Med | Lot Med | Has SubTot% | Has P-Band% | Open Mean% | Open Med% | Open Std% | p90% | Pos% |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Eligible strict PIT (2022–2026) | 386 | 229.8 | 77.0 | 1600 | 67.9% | 21.5% | +43.73 | +24.61 | 58.0 | +100.7 | 88.9% |
| Excluded missing schedule (2022–2026) | 504 | 310.7 | 91.0 | 2000 | 0.0% | 0.0% | +25.86 | +9.29 | 46.0 | +90.0 | 76.4% |
| Eligible 2022–2023 (pre-regime shift) | 257 | 167.0 | 68.0 | 2000 | 100.0% | 31.5% | +36.47 | +19.54 | 47.0 | +92.7 | 88.7% |
| Eligible 2024–2025 (recent sparse-sub) | 129 | 331.1 | 96.0 | 1200 | 3.9% | 1.6% | +58.19 | +37.50 | 73.5 | +140.3 | 89.1% |

## 4. Excluded Unknown-Cutoff `IN_SME` Segment (`n=504`, Conservative `< Jan 1` Baselines)

| Baseline | n | MAE | MedAE | RMSE | Bias | Cov 80% |
|---|---|---|---|---|---|---|
| B0 | 504 | 32.15 | 19.80 | 52.77 | -25.86 | n/a |
| B1 | 504 | 30.71 | 16.57 | 50.57 | -20.04 | 61.5% |
| B5 | 504 | 33.17 | 23.18 | 48.30 | -6.04 | 61.5% |

## 5. Missing-Subscription Fallback Policy Evaluation (`IN_SME` `close`, `n=386`)

| Policy | n (All) | MAE (All) | RMSE (All) | Bias | Diff vs B2 (95% CI) | Diff vs Pure ML (95% CI) | n (2024–25) | MAE (2024–25) | Direct ML in 24–25 |
|---|---|---|---|---|---|---|---|---|---|
| Untuned CatBoost: Pure ML (no sub fallback) | 386 | 33.27 | 55.16 | -13.16 | -5.09 [-7.83, -2.00] | +0.00 [+0.00, +0.00] | 129 | 52.25 | 5 |
| Untuned CatBoost: ML when sub present else B2 rolling-10 | 386 | 31.57 | 52.12 | -8.01 | -6.79 [-8.78, -4.81] | -1.70 [-3.73, +0.03] | 129 | 47.17 | 5 |
| Untuned CatBoost: ML when sub present else B1 expanding | 386 | 34.70 | 59.28 | -20.05 | -3.66 [-7.27, +0.21] | +1.43 [-0.15, +3.03] | 129 | 56.53 | 5 |
| Tuned CatBoost: Pure ML (no sub fallback) | 386 | 34.20 | 57.12 | -17.26 | -4.16 [-7.05, -0.98] | +0.00 [+0.00, +0.00] | 129 | 52.47 | 5 |
| Tuned CatBoost: ML when sub present else B2 rolling-10 | 386 | 32.52 | 53.25 | -10.23 | -5.83 [-7.66, -3.93] | -1.68 [-3.83, +0.30] | 129 | 47.46 | 5 |
| Tuned CatBoost: ML when sub present else B1 expanding | 386 | 35.65 | 60.28 | -22.28 | -2.70 [-6.27, +1.11] | +1.45 [+0.28, +2.67] | 129 | 56.82 | 5 |
| Baseline: Always B2 rolling-10 | 386 | 38.35 | 58.95 | -10.97 | +0.00 [+0.00, +0.00] | +4.16 [+0.98, +7.05] | 129 | 47.30 | 5 |

## 6. Present-Day SME Predictive Reliability Assessment

- **Coverage reality:** In `2025`, only `12/248` (`4.8%`) SME listings have bidding schedule cutoffs, `0/248` have historical subscription totals, and `0/44` in `2026*` qualify for strict PIT evaluation.
- **Missing-subscription degradation:** ML models gain edge on SME (`2022–2023`, `n=257`, `100%` subscription present) primarily from demand signals; when `124/129` (`96.1%`) `2024–2025` strict-PIT rows lack any subscription reading, unguarded ML underperforms rolling `B2`.
- **Policy recommendation:** Present-day live SME reliability CANNOT be claimed from historical data alone until prospective `v2` snapshot collection logs qualifying live SME cohorts with verified subscriptions and opening prices; meanwhile, missing-subscription SME forecasts must fall back conservatively (`B2` or abstention).
