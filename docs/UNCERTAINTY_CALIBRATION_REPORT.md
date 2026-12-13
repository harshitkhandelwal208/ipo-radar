# Uncertainty & Conformal Calibration Report (Task 07D)

Generated `2026-12-13T11:08:38Z` | Commit `5ee4fa1ab4e7` (`src_sha256=b055c37ab4a34968`, `git_dirty=True`) | Dataset `cf5d68dc` (`task04.1-v2`) | Schema `2026.06-v2` / Group `2026.07b-v1`.

> [!WARNING]
> Conformal prediction intervals target 80% empirical coverage (`[75%, 85%]` acceptance band) under stationary exchangeability assumptions. Market distribution shifts can break finite-sample coverage guarantees; intervals are never promoted as mathematical guarantees.

![Conformal Interval Coverage and Width](assets/uncertainty_calibration_07d.png)

## 1. Conformal & Quantile Method Comparison (`2022–2026*`, Nominal 80%)

| Scope | Stage | Method | Avail% | Cov% | Wilson 95% CI | In 75-85? | Mean W | Med W | Interval Score | Pinball Mean | Cross% (AnySeed%) | Status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| IN_MAIN | pre_open | 1. Historical empirical [q10, q90] | 100.0% | 79.5% | [74.9, 83.4] | yes | 63.2 | 63.1 | 101.6 | 7.21 | 0.0% (0.6%) | qualified_band |
| IN_MAIN | pre_open | 2. Uncalibrated quantile [p10, p90] | 100.0% | 68.9% | [63.8, 73.6] | no | 52.4 | 50.0 | 110.6 | 7.21 | 0.0% (0.6%) | outside_target_band |
| IN_MAIN | pre_open | 3. Expanding split conformal | 100.0% | 85.9% | [81.8, 89.2] | no | 73.4 | 73.8 | 113.5 | 7.21 | 0.0% (0.6%) | outside_target_band |
| IN_MAIN | pre_open | 4. Expanding CQR | 100.0% | 86.2% | [82.2, 89.5] | no | 73.3 | 70.7 | 109.4 | 7.21 | 0.0% (0.6%) | outside_target_band |
| IN_MAIN | pre_open | 5. Rolling-50 CQR | 100.0% | 81.2% | [76.8, 85.0] | yes | 67.8 | 66.1 | 109.5 | 7.21 | 0.0% (0.6%) | qualified_band |
| IN_MAIN | day1 | 1. Historical empirical [q10, q90] | 100.0% | 79.5% | [74.9, 83.4] | yes | 63.2 | 63.1 | 101.6 | 6.63 | 0.0% (0.0%) | qualified_band |
| IN_MAIN | day1 | 2. Uncalibrated quantile [p10, p90] | 100.0% | 70.7% | [65.6, 75.2] | no | 52.4 | 50.7 | 99.6 | 6.63 | 0.0% (0.0%) | outside_target_band |
| IN_MAIN | day1 | 3. Expanding split conformal | 100.0% | 87.1% | [83.1, 90.2] | no | 70.5 | 69.2 | 106.7 | 6.63 | 0.0% (0.0%) | outside_target_band |
| IN_MAIN | day1 | 4. Expanding CQR | 100.0% | 85.3% | [81.2, 88.7] | no | 67.5 | 64.9 | 99.7 | 6.63 | 0.0% (0.0%) | outside_target_band |
| IN_MAIN | day1 | 5. Rolling-50 CQR | 100.0% | 82.1% | [77.7, 85.8] | yes | 63.8 | 61.3 | 99.7 | 6.63 | 0.0% (0.0%) | qualified_band |
| IN_MAIN | day2 | 1. Historical empirical [q10, q90] | 100.0% | 79.5% | [74.9, 83.4] | yes | 63.2 | 63.4 | 101.6 | 6.48 | 0.3% (0.9%) | qualified_band |
| IN_MAIN | day2 | 2. Uncalibrated quantile [p10, p90] | 100.0% | 72.1% | [67.2, 76.6] | no | 53.5 | 54.3 | 97.8 | 6.48 | 0.3% (0.9%) | outside_target_band |
| IN_MAIN | day2 | 3. Expanding split conformal | 100.0% | 83.6% | [79.3, 87.1] | yes | 62.1 | 62.2 | 102.4 | 6.48 | 0.3% (0.9%) | qualified_band |
| IN_MAIN | day2 | 4. Expanding CQR | 100.0% | 86.2% | [82.2, 89.5] | no | 68.4 | 68.4 | 97.3 | 6.48 | 0.3% (0.9%) | outside_target_band |
| IN_MAIN | day2 | 5. Rolling-50 CQR | 100.0% | 82.7% | [78.3, 86.3] | yes | 65.0 | 65.3 | 97.4 | 6.48 | 0.3% (0.9%) | qualified_band |
| IN_MAIN | close | 1. Historical empirical [q10, q90] | 100.0% | 79.5% | [74.9, 83.4] | yes | 63.2 | 63.1 | 101.6 | 5.37 | 0.0% (0.6%) | qualified_band |
| IN_MAIN | close | 2. Uncalibrated quantile [p10, p90] | 100.0% | 68.0% | [62.9, 72.8] | no | 43.5 | 39.9 | 81.3 | 5.37 | 0.0% (0.6%) | outside_target_band |
| IN_MAIN | close | 3. Expanding split conformal | 100.0% | 83.9% | [79.6, 87.4] | yes | 51.6 | 50.7 | 85.9 | 5.37 | 0.0% (0.6%) | qualified_band |
| IN_MAIN | close | 4. Expanding CQR | 100.0% | 86.2% | [82.2, 89.5] | no | 59.4 | 55.9 | 81.1 | 5.37 | 0.0% (0.6%) | outside_target_band |
| IN_MAIN | close | 5. Rolling-50 CQR | 100.0% | 83.3% | [79.0, 86.9] | yes | 54.5 | 51.1 | 79.8 | 5.37 | 0.0% (0.6%) | qualified_band |
| IN_SME | pre_open | 1. Historical empirical [q10, q90] | 100.0% | 52.3% | [47.4, 57.3] | no | 49.4 | 44.9 | 269.0 | 13.81 | 0.3% (8.6%) | outside_target_band |
| IN_SME | pre_open | 2. Uncalibrated quantile [p10, p90] | 100.0% | 53.4% | [48.4, 58.3] | no | 61.6 | 56.4 | 225.8 | 13.81 | 0.3% (8.6%) | outside_target_band |
| IN_SME | pre_open | 3. Expanding split conformal | 100.0% | 68.9% | [64.1, 73.3] | no | 78.9 | 89.5 | 222.7 | 13.81 | 0.3% (8.6%) | outside_target_band |
| IN_SME | pre_open | 4. Expanding CQR | 100.0% | 74.1% | [69.5, 78.2] | no | 98.9 | 97.5 | 204.2 | 13.81 | 0.3% (8.6%) | outside_target_band |
| IN_SME | pre_open | 5. Rolling-50 CQR | 100.0% | 78.2% | [73.8, 82.1] | yes | 113.6 | 107.8 | 208.6 | 13.81 | 0.3% (8.6%) | qualified_band |
| IN_SME | day1 | 1. Historical empirical [q10, q90] | 100.0% | 52.3% | [47.4, 57.3] | no | 49.6 | 44.9 | 268.6 | 13.25 | 1.0% (12.4%) | outside_target_band |
| IN_SME | day1 | 2. Uncalibrated quantile [p10, p90] | 100.0% | 51.5% | [46.6, 56.5] | no | 58.1 | 50.5 | 220.8 | 13.25 | 1.0% (12.4%) | outside_target_band |
| IN_SME | day1 | 3. Expanding split conformal | 100.0% | 66.8% | [62.0, 71.3] | no | 70.8 | 81.6 | 212.5 | 13.25 | 1.0% (12.4%) | outside_target_band |
| IN_SME | day1 | 4. Expanding CQR | 100.0% | 74.1% | [69.5, 78.2] | no | 98.2 | 91.8 | 196.5 | 13.25 | 1.0% (12.4%) | outside_target_band |
| IN_SME | day1 | 5. Rolling-50 CQR | 100.0% | 79.5% | [75.2, 83.3] | yes | 113.2 | 98.9 | 199.4 | 13.25 | 1.0% (12.4%) | qualified_band |
| IN_SME | day2 | 1. Historical empirical [q10, q90] | 100.0% | 52.3% | [47.4, 57.3] | no | 49.5 | 44.9 | 269.4 | 12.71 | 1.6% (12.9%) | outside_target_band |
| IN_SME | day2 | 2. Uncalibrated quantile [p10, p90] | 100.0% | 56.0% | [51.0, 60.8] | no | 61.4 | 54.5 | 210.3 | 12.71 | 1.6% (12.9%) | outside_target_band |
| IN_SME | day2 | 3. Expanding split conformal | 100.0% | 64.8% | [59.9, 69.4] | no | 66.9 | 72.0 | 206.4 | 12.71 | 1.6% (12.9%) | outside_target_band |
| IN_SME | day2 | 4. Expanding CQR | 100.0% | 72.0% | [67.3, 76.3] | no | 91.2 | 83.7 | 190.3 | 12.71 | 1.6% (12.9%) | outside_target_band |
| IN_SME | day2 | 5. Rolling-50 CQR | 100.0% | 78.2% | [73.8, 82.1] | yes | 107.7 | 90.5 | 192.7 | 12.71 | 1.6% (12.9%) | qualified_band |
| IN_SME | close | 1. Historical empirical [q10, q90] | 100.0% | 52.6% | [47.6, 57.5] | no | 49.8 | 44.9 | 268.2 | 12.38 | 3.9% (15.5%) | outside_target_band |
| IN_SME | close | 2. Uncalibrated quantile [p10, p90] | 100.0% | 55.4% | [50.5, 60.3] | no | 59.5 | 46.9 | 204.5 | 12.38 | 3.9% (15.5%) | outside_target_band |
| IN_SME | close | 3. Expanding split conformal | 100.0% | 63.7% | [58.8, 68.4] | no | 64.0 | 70.8 | 200.0 | 12.38 | 3.9% (15.5%) | outside_target_band |
| IN_SME | close | 4. Expanding CQR | 100.0% | 73.3% | [68.7, 77.5] | no | 91.9 | 77.7 | 182.9 | 12.38 | 3.9% (15.5%) | outside_target_band |
| IN_SME | close | 5. Rolling-50 CQR | 100.0% | 78.5% | [74.1, 82.3] | yes | 108.0 | 89.0 | 185.4 | 12.38 | 3.9% (15.5%) | qualified_band |

## 2. Recent Evaluation Period Coverage (`close` Stage)

| Scope | Year (*partial) | Method | n | Coverage% | Mean Width | Interval Score |
|---|---|---|---|---|---|---|
| IN_MAIN | 2024 | 1. Historical empirical [q10, q90] | 86 | 77.9% | 64.3 | 138.7 |
| IN_MAIN | 2024 | 2. Uncalibrated quantile [p10, p90] | 86 | 65.1% | 51.5 | 120.6 |
| IN_MAIN | 2024 | 3. Expanding split conformal | 86 | 76.7% | 53.9 | 129.3 |
| IN_MAIN | 2024 | 4. Expanding CQR | 86 | 80.2% | 69.1 | 115.3 |
| IN_MAIN | 2024 | 5. Rolling-50 CQR | 86 | 80.2% | 71.4 | 115.9 |
| IN_MAIN | 2025 | 1. Historical empirical [q10, q90] | 92 | 85.9% | 64.1 | 75.6 |
| IN_MAIN | 2025 | 2. Uncalibrated quantile [p10, p90] | 92 | 68.5% | 46.0 | 66.3 |
| IN_MAIN | 2025 | 3. Expanding split conformal | 92 | 90.2% | 51.9 | 59.2 |
| IN_MAIN | 2025 | 4. Expanding CQR | 92 | 92.4% | 61.0 | 68.6 |
| IN_MAIN | 2025 | 5. Rolling-50 CQR | 92 | 84.8% | 53.2 | 65.6 |
| IN_MAIN | 2026* | 1. Historical empirical [q10, q90] | 86 | 75.6% | 62.2 | 91.9 |
| IN_MAIN | 2026* | 2. Uncalibrated quantile [p10, p90] | 86 | 70.9% | 38.9 | 63.5 |
| IN_MAIN | 2026* | 3. Expanding split conformal | 86 | 87.2% | 49.7 | 73.7 |
| IN_MAIN | 2026* | 4. Expanding CQR | 86 | 87.2% | 50.7 | 64.7 |
| IN_MAIN | 2026* | 5. Rolling-50 CQR | 86 | 86.0% | 45.3 | 63.2 |
| IN_SME | 2024 | 1. Historical empirical [q10, q90] | 117 | 56.4% | 73.8 | 328.5 |
| IN_SME | 2024 | 2. Uncalibrated quantile [p10, p90] | 117 | 65.8% | 106.2 | 318.7 |
| IN_SME | 2024 | 3. Expanding split conformal | 117 | 55.6% | 83.4 | 344.7 |
| IN_SME | 2024 | 4. Expanding CQR | 117 | 77.8% | 146.8 | 304.5 |
| IN_SME | 2024 | 5. Rolling-50 CQR | 117 | 72.6% | 169.3 | 316.4 |
| IN_SME | 2025 | 1. Historical empirical [q10, q90] | 12 | 75.0% | 92.9 | 115.2 |
| IN_SME | 2025 | 2. Uncalibrated quantile [p10, p90] | 12 | 75.0% | 105.3 | 130.3 |
| IN_SME | 2025 | 3. Expanding split conformal | 12 | 83.3% | 92.0 | 110.1 |
| IN_SME | 2025 | 4. Expanding CQR | 12 | 91.7% | 143.7 | 145.4 |
| IN_SME | 2025 | 5. Rolling-50 CQR | 12 | 83.3% | 111.8 | 130.3 |

## 3. Quantile Crossing Mitigation & Independent Interval Semantics

- Raw `[P10, P50, P90]` predictions can cross on small-sample folds; deterministic monotonic rearrangement (`np.sort(..., axis=1)`) enforces `P10 <= P50 <= P90` prior to CQR adjustment, and conformal adjustment anchors bounds around the quantile model `P50` (`[min(q10 - q_cqr, q50), max(q90 + q_cqr, q50)]`).
- Qualified CQR intervals are evaluated and emitted independently of point-forecast gating (e.g., `IN_MAIN` `day1`/`day2`, `IN_SME` `pre_open`, and `IN_SME` `close` when point estimation falls back to dynamic causal `B2`).
- **SME subgroup caveat (`close`):** `Rolling-50 CQR` achieves `80.9%` coverage (`width=79.7`, `n=262`) when cutoff subscription is present versus `73.4%` (`width=167.8`, `n=124`) when subscription is missing (still outperforming historical empirical `57.3%`).
