# Model Comparison Report (Task 07B — Strict Point-in-Time)

Generated `2026-12-12T17:53:41Z` | Commit `5ee4fa1ab4e7` (`src_sha256=e144b3e6fa214282`, `git_dirty=True`) | Dataset `cf5d68dc` (`task04.1-v2`) | Schema `2026.06-v2` / Group `2026.07b-v1`.

> [!NOTE]
> Listing years `2022–2026` (`2026` partial) are previously inspected retrospective development data, not unseen prospective validation. Every challenger model and simple baseline ran on identical strict point-in-time rows (`training_outcome_available_utc < prediction_cutoff_utc`), excluding `504` unknown-cutoff `IN_SME` rows into separate accounting. No Optuna optimization was performed and `models/bundle.joblib` was untouched.

## 1. Reproducibility & Evaluation Protocol

- **Exact rerun command:** `.venv/bin/python -m ipo_radar.model.benchmark_07b`
- **Shared strict PIT splits:** `walkforward.prepare_strict_pit_splits` (`IN_MAIN n=341`, `IN_SME n=386` strict PIT; `504` unknown-cutoff `IN_SME` excluded)
- **Relevant simple baseline anchor (`§7`):** `B1` (expanding median) for `IN_MAIN`; `B2` (rolling-10 median) for `IN_SME` (all metrics also report `B1` differences).
- **Predefined acceptance bar:** `>= 5.0%` relative MAE improvement vs segment reference baseline, 95% listing-week block bootstrap `CI < 0`, Holm-Bonferroni adjustment across models per `(segment, stage)`, `prediction_coverage >= 90%`, no catastrophic instability, cross-seed consistency, and live-feature compatibility.
- **Dependencies (`[research]` optional):** `{"python": "3.12.16", "numpy": "2.5.4", "pandas": "3.1.0", "scikit-learn": "1.9.1", "pyarrow": "26.0.1", "lightgbm": "4.7.0", "joblib": "1.6.0", "scipy": "1.18.1", "xgboost": "3.4.1", "catboost": "1.2.10"}`

## 2. Corrected Strict PIT Simple Baselines (`IN_MAIN` & `IN_SME`, `close` Stage)

| Scope | Base | n | MAE | MedAE | RMSE | Bias | Dir Acc | Worst 10% | MAE - B1 (95% week CI) |
|---|---|---|---|---|---|---|---|---|---|
| IN_MAIN | B0 | 341 | 23.02 | 12.84 | 35.42 | -19.55 | 0.0% | 86.9 | +2.61 [+1.75, +3.46] |
| IN_MAIN | B1 | 341 | 20.41 | 12.14 | 31.95 | -11.60 | 78.0% | 79.4 | +0.00 [+0.00, +0.00] |
| IN_MAIN | B2 | 341 | 20.36 | 14.66 | 29.92 | -5.35 | 77.1% | 70.2 | -0.05 [-1.25, +1.27] |
| IN_MAIN | B3 | 341 | 21.06 | 13.92 | 30.69 | -6.04 | 76.5% | 72.1 | +0.66 [-0.36, +1.74] |
| IN_MAIN | B4 | 341 | 20.26 | 14.18 | 30.25 | -7.09 | 78.0% | 73.4 | -0.15 [-1.02, +0.68] |
| IN_MAIN | B5 | 341 | 21.01 | 16.42 | 29.70 | -1.40 | 78.0% | 70.7 | +0.60 [-0.79, +1.80] |
| IN_MAIN | B6 | 341 | 19.77 | 12.76 | 37.12 | +3.43 | 79.8% | 74.7 | -0.64 [-3.75, +3.36] |
| IN_SME | B0 | 386 | 46.82 | 25.43 | 72.61 | -43.73 | 0.0% | 172.4 | +3.23 [+2.83, +3.64] |
| IN_SME | B1 | 386 | 43.60 | 24.60 | 69.71 | -38.89 | 88.9% | 167.4 | +0.00 [+0.00, +0.00] |
| IN_SME | B2 | 386 | 38.35 | 24.86 | 58.95 | -10.97 | 88.1% | 138.9 | -5.24 [-8.85, -1.57] |
| IN_SME | B3 | 386 | 40.48 | 27.51 | 59.79 | -11.69 | 88.9% | 137.9 | -3.12 [-6.47, +0.00] |
| IN_SME | B4 | 386 | 39.95 | 25.83 | 60.25 | -16.90 | 88.9% | 144.2 | -3.64 [-6.59, -0.87] |
| IN_SME | B5 | 386 | 40.18 | 21.63 | 64.05 | -28.36 | 88.9% | 156.4 | -3.42 [-4.70, -2.22] |
| IN_SME | B6 | 386 | 10858626419.55 | 25.25 | 213338158777.52 | +10858626372.35 | 83.4% | 107472558695.9 | +10858626375.96 [-7.05, +36985931329.76] |

## 3. Phase A Closing-Stage Model Leaderboard (`seed=11`, `F6` Features)

### IN_MAIN (`close`, `ref=B1`)

| Model | n | Cov% (Fail) | MAE | MedAE | RMSE | Bias | Dir / BalAcc | Worst 10% / Max|e| | p25/50/75/90/95 | MAE - B1 (95% CI) | Rel Imp% | p_holm | Time / MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lgbm | 341 | 100.0% (0) | 16.05 | 10.51 | 24.37 | -1.64 | 81.2% / 61.6% | 57.2 / 164.4 | 5/11/21/35/45 | -4.36 [-6.24, -2.58] | +21.4% | 0.0040 | 7.72s / 1239.0MB |
| catboost | 341 | 100.0% (0) | 16.10 | 10.44 | 24.68 | -2.00 | 78.9% / 57.3% | 58.2 / 173.3 | 5/10/21/36/49 | -4.31 [-6.10, -2.64] | +21.1% | 0.0040 | 45.15s / 1634.9MB |
| xgboost | 341 | 100.0% (0) | 16.24 | 11.58 | 24.53 | -1.26 | 80.9% / 62.9% | 57.2 / 169.5 | 5/12/21/36/45 | -4.17 [-6.08, -2.35] | +20.4% | 0.0040 | 27.61s / 1667.3MB |
| extra_trees | 341 | 100.0% (0) | 16.69 | 11.44 | 24.50 | +3.74 | 79.8% / 62.6% | 55.8 / 163.1 | 4/11/24/37/43 | -3.72 [-6.10, -1.37] | +18.2% | 0.0040 | 34.98s / 1635.4MB |
| elastic_net | 341 | 100.0% (0) | 16.95 | 12.58 | 24.65 | +2.68 | 79.5% / 58.6% | 56.0 / 167.2 | 6/13/22/32/45 | -3.46 [-5.72, -1.29] | +17.0% | 0.0075 | 4.59s / 1667.3MB |
| random_forest | 341 | 100.0% (0) | 17.10 | 11.90 | 25.11 | +3.32 | 80.1% / 62.8% | 57.7 / 170.5 | 5/12/24/38/49 | -3.31 [-5.61, -0.89] | +16.2% | 0.0075 | 58.12s / 1667.3MB |
| linear_quantile | 341 | 100.0% (0) | 17.20 | 10.28 | 27.54 | -7.10 | 78.3% / 52.6% | 67.0 / 173.2 | 5/10/22/40/50 | -3.21 [-4.59, -2.11] | +15.7% | 0.0040 | 8.58s / 1677.1MB |
| ridge_robust | 341 | 100.0% (0) | 18.05 | 13.70 | 25.38 | +4.70 | 80.6% / 63.7% | 56.6 / 165.5 | 6/14/24/38/48 | -2.36 [-4.98, +0.12] | +11.6% | 0.0335 | 4.58s / 1635.5MB |

### IN_SME (`close`, `ref=B2`)

| Model | n | Cov% (Fail) | MAE | MedAE | RMSE | Bias | Dir / BalAcc | Worst 10% / Max|e| | p25/50/75/90/95 | MAE - B2 (95% CI) | Rel Imp% | p_holm | Time / MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| catboost | 386 | 100.0% (0) | 33.00 | 19.69 | 55.27 | -13.88 | 86.0% / 48.4% | 133.7 / 362.1 | 8/20/42/71/104 | -5.35 [-8.05, -2.15] | +14.0% | 0.0040 | 45.15s / 1634.9MB |
| extra_trees | 386 | 100.0% (0) | 33.42 | 21.37 | 53.86 | -1.33 | 86.8% / 49.9% | 126.1 / 354.4 | 7/21/44/76/94 | -4.93 [-8.00, -1.64] | +12.9% | 0.0040 | 34.98s / 1635.4MB |
| random_forest | 386 | 100.0% (0) | 34.02 | 21.93 | 54.38 | -1.47 | 87.6% / 50.3% | 127.5 / 366.1 | 8/22/44/75/95 | -4.33 [-7.41, -1.03] | +11.3% | 0.0100 | 58.12s / 1667.3MB |
| xgboost | 386 | 100.0% (0) | 34.16 | 21.06 | 56.83 | -17.21 | 87.0% / 49.0% | 138.2 / 366.5 | 6/21/44/75/108 | -4.19 [-6.89, -1.36] | +10.9% | 0.0090 | 27.61s / 1667.3MB |
| lgbm | 386 | 100.0% (0) | 34.40 | 21.12 | 57.33 | -17.11 | 88.9% / 50.0% | 138.6 / 370.3 | 6/21/46/77/111 | -3.95 [-6.66, -0.92] | +10.3% | 0.0090 | 7.72s / 1239.0MB |
| elastic_net | 386 | 100.0% (0) | 34.44 | 24.19 | 54.59 | -7.50 | 88.1% / 51.6% | 129.0 / 352.4 | 11/24/43/68/92 | -3.91 [-6.55, -1.31] | +10.2% | 0.0100 | 4.59s / 1667.3MB |
| ridge_robust | 386 | 100.0% (0) | 35.04 | 25.47 | 55.05 | -6.63 | 79.8% / 52.0% | 129.6 / 351.8 | 10/25/44/67/91 | -3.32 [-6.23, -0.20] | +8.6% | 0.0230 | 4.58s / 1635.5MB |
| linear_quantile | 386 | 100.0% (0) | 38.47 | 19.60 | 62.97 | -27.96 | 88.9% / 50.0% | 153.9 / 372.6 | 7/20/54/87/129 | +0.12 [-2.76, +2.88] | -0.3% | 0.5237 | 8.58s / 1677.1MB |

## 4. Ridge Regression Instability Remediation (`close` Stage Controls)

### IN_MAIN Ridge Remediation Controlled Variants

| Variant | n | MAE | MedAE | RMSE | Max |e| | Max Pred% | Max OOD |z| | MAE - B1 (95% CI) |
|---|---|---|---|---|---|---|---|---|
| 6. Robust Ridge P0 (alpha=50, min_cov=25%, direct %, RobustScaler) | 341 | 18.05 | 13.70 | 25.38 | 165.5 | 126.9 | 71492.8 | -2.36 [-4.98, +0.12] |
| 1. Original Ridge (StandardScaler + z-target, alpha=10) | 341 | 20.63 | 12.82 | 42.64 | 465.7 | 506.5 | 2601.7 | +0.22 [-3.47, +5.15] |
| 2. + RobustScaler (with missingness indicators, z-target) | 341 | 19.04 | 13.14 | 32.80 | 349.7 | 390.5 | 71492.8 | -1.37 [-4.18, +2.04] |
| 3. + Fold sparse filter (min_cov=25%, StandardScaler, z-target) | 341 | 19.39 | 12.56 | 37.74 | 500.0 | 540.8 | 43.6 | -1.02 [-4.25, +3.13] |
| 4. + Stable log1p deltas & ratios + RobustScaler (z-target) | 341 | 17.71 | 12.50 | 25.36 | 169.1 | 137.9 | 71492.8 | -2.70 [-5.03, -0.40] |
| 5. + Direct percentage-point target (no exp back-transform) | 341 | 18.95 | 13.96 | 26.26 | 168.8 | 126.3 | 71492.8 | -1.46 [-4.08, +1.11] |

### IN_SME Ridge Remediation Controlled Variants

| Variant | n | MAE | MedAE | RMSE | Max |e| | Max Pred% | Max OOD |z| | MAE - B1 (95% CI) |
|---|---|---|---|---|---|---|---|---|
| 6. Robust Ridge P0 (alpha=50, min_cov=25%, direct %, RobustScaler) | 386 | 35.04 | 25.47 | 55.05 | 351.8 | 103.8 | 71492.8 | -8.56 [-12.19, -4.74] |
| 1. Original Ridge (StandardScaler + z-target, alpha=10) | 386 | 98194798139.31 | 25.25 | 1729029810751.81 | 33710472142881.4 | 4191429781944.4 | 2601.7 | +98194798095.71 [-2.46, +298327528931.55] |
| 2. + RobustScaler (with missingness indicators, z-target) | 386 | 1616231375.55 | 22.38 | 31749969469.54 | 623787921661.9 | 623787921674.3 | 71492.8 | +1616231331.95 [+81.82, +5257429251.57] |
| 3. + Fold sparse filter (min_cov=25%, StandardScaler, z-target) | 386 | 39.00 | 20.68 | 110.96 | 1881.9 | 1971.9 | 43.6 | -4.60 [-11.89, +7.39] |
| 4. + Stable log1p deltas & ratios + RobustScaler (z-target) | 386 | 33.91 | 23.13 | 55.26 | 361.3 | 103.4 | 71492.8 | -9.69 [-12.91, -6.29] |
| 5. + Direct percentage-point target (no exp back-transform) | 386 | 35.47 | 24.28 | 55.35 | 350.3 | 109.1 | 71492.8 | -8.13 [-11.90, -4.16] |

## 5. Phase C Multi-Stage Evaluation (`['catboost', 'lgbm', 'xgboost']`)

> `pre_listing (reused close)` explicitly reuses `close`-stage forecasts and is never represented as a newly trained pre-listing model.

### IN_MAIN Multi-Stage Leaderboard (`ref=B1`)

| Stage | Model | n | MAE | MedAE | RMSE | Bias | Dir Acc | MAE - B1 (95% CI) | Rel Imp% | p_holm |
|---|---|---|---|---|---|---|---|---|---|---|
| pre_open | catboost | 341 | 20.83 | 14.25 | 30.77 | -5.54 | 77.7% | +0.41 [-0.54, +1.31] | -2.0% | 1.0000 |
| pre_open | lgbm | 341 | 21.10 | 15.27 | 30.83 | -4.28 | 78.0% | +0.67 [-0.49, +1.78] | -3.3% | 1.0000 |
| pre_open | xgboost | 341 | 21.44 | 14.80 | 31.04 | -3.99 | 77.7% | +1.02 [-0.22, +2.17] | -5.0% | 1.0000 |
| day1 | catboost | 341 | 19.39 | 13.08 | 29.07 | -4.92 | 78.3% | -1.04 [-2.85, +0.39] | +5.1% | 0.3778 |
| day1 | xgboost | 341 | 19.64 | 13.84 | 29.12 | -3.29 | 78.0% | -0.78 [-2.52, +0.64] | +3.8% | 0.3778 |
| day1 | lgbm | 341 | 19.87 | 14.47 | 29.35 | -3.50 | 78.3% | -0.55 [-2.38, +0.94] | +2.7% | 0.3778 |
| day2 | catboost | 341 | 19.25 | 12.58 | 28.74 | -4.39 | 76.8% | -1.16 [-2.95, +0.27] | +5.7% | 0.2354 |
| day2 | lgbm | 341 | 19.30 | 13.10 | 28.78 | -3.77 | 77.7% | -1.12 [-2.84, +0.29] | +5.5% | 0.2354 |
| day2 | xgboost | 341 | 19.37 | 13.47 | 28.70 | -3.25 | 77.4% | -1.05 [-2.88, +0.48] | +5.1% | 0.2354 |
| close | lgbm | 341 | 16.05 | 10.51 | 24.37 | -1.64 | 81.2% | -4.36 [-6.24, -2.58] | +21.4% | 0.0015 |
| close | catboost | 341 | 16.10 | 10.44 | 24.68 | -2.00 | 78.9% | -4.31 [-6.10, -2.64] | +21.1% | 0.0015 |
| close | xgboost | 341 | 16.24 | 11.58 | 24.53 | -1.26 | 80.9% | -4.17 [-6.08, -2.35] | +20.4% | 0.0015 |
| pre_listing (reused close) | lgbm | 341 | 16.05 | 10.51 | 24.37 | -1.64 | 81.2% | -4.36 [-6.24, -2.58] | +21.4% | 0.0015 |
| pre_listing (reused close) | catboost | 341 | 16.10 | 10.44 | 24.68 | -2.00 | 78.9% | -4.31 [-6.10, -2.64] | +21.1% | 0.0015 |
| pre_listing (reused close) | xgboost | 341 | 16.24 | 11.58 | 24.53 | -1.26 | 80.9% | -4.17 [-6.08, -2.35] | +20.4% | 0.0015 |

### IN_SME Multi-Stage Leaderboard (`ref=B2`)

| Stage | Model | n | MAE | MedAE | RMSE | Bias | Dir Acc | MAE - B2 (95% CI) | Rel Imp% | p_holm |
|---|---|---|---|---|---|---|---|---|---|---|
| pre_open | xgboost | 386 | 37.67 | 22.70 | 59.82 | -20.86 | 88.3% | -1.99 [-4.37, +0.32] | +5.0% | 0.1664 |
| pre_open | lgbm | 386 | 37.98 | 22.82 | 60.44 | -22.55 | 88.6% | -1.68 [-4.28, +0.87] | +4.2% | 0.1664 |
| pre_open | catboost | 386 | 38.02 | 22.69 | 59.86 | -20.03 | 88.3% | -1.64 [-4.00, +0.82] | +4.1% | 0.1664 |
| day1 | catboost | 386 | 35.84 | 23.18 | 57.42 | -17.03 | 88.9% | -3.84 [-6.64, -0.89] | +9.7% | 0.0045 |
| day1 | lgbm | 386 | 36.32 | 24.59 | 58.49 | -18.82 | 88.9% | -3.36 [-6.22, -0.48] | +8.5% | 0.0130 |
| day1 | xgboost | 386 | 36.40 | 23.74 | 58.10 | -18.97 | 88.1% | -3.28 [-5.88, -0.71] | +8.3% | 0.0130 |
| day2 | catboost | 386 | 34.65 | 22.76 | 56.39 | -16.08 | 86.8% | -4.55 [-7.08, -1.81] | +11.6% | 0.0015 |
| day2 | lgbm | 386 | 35.78 | 21.60 | 57.93 | -18.04 | 88.9% | -3.42 [-6.02, -0.73] | +8.7% | 0.0120 |
| day2 | xgboost | 386 | 35.89 | 22.60 | 57.80 | -18.05 | 88.3% | -3.31 [-5.82, -0.76] | +8.4% | 0.0120 |
| close | catboost | 386 | 33.00 | 19.69 | 55.27 | -13.88 | 86.0% | -5.35 [-8.05, -2.15] | +14.0% | 0.0015 |
| close | xgboost | 386 | 34.16 | 21.06 | 56.83 | -17.21 | 87.0% | -4.19 [-6.89, -1.36] | +10.9% | 0.0030 |
| close | lgbm | 386 | 34.40 | 21.12 | 57.33 | -17.11 | 88.9% | -3.95 [-6.66, -0.92] | +10.3% | 0.0030 |
| pre_listing (reused close) | catboost | 386 | 33.00 | 19.69 | 55.27 | -13.88 | 86.0% | -5.35 [-8.05, -2.15] | +14.0% | 0.0015 |
| pre_listing (reused close) | xgboost | 386 | 34.16 | 21.06 | 56.83 | -17.21 | 87.0% | -4.19 [-6.89, -1.36] | +10.9% | 0.0030 |
| pre_listing (reused close) | lgbm | 386 | 34.40 | 21.12 | 57.33 | -17.11 | 88.9% | -3.95 [-6.66, -0.92] | +10.3% | 0.0030 |

## 6. Per-Year Stability (`close` Stage Finalists vs Reference Baseline)

| Scope | Model | Year (*partial) | n | MAE | Ref MAE | Rel Imp% | MedAE | RMSE | Max |e| |
|---|---|---|---|---|---|---|---|---|---|
| IN_MAIN | catboost | 2022 | 24 | 7.65 | 12.59 | +39.2% | 6.70 | 9.36 | 19.9 |
| IN_MAIN | catboost | 2023 | 53 | 18.62 | 27.57 | +32.5% | 12.23 | 25.49 | 84.9 |
| IN_MAIN | catboost | 2024 | 86 | 23.73 | 28.49 | +16.7% | 14.70 | 36.72 | 173.3 |
| IN_MAIN | catboost | 2025 | 92 | 12.82 | 12.90 | +0.6% | 10.80 | 16.16 | 43.0 |
| IN_MAIN | catboost | 2026* | 86 | 12.78 | 18.13 | +29.5% | 8.36 | 19.06 | 74.1 |
| IN_MAIN | lgbm | 2022 | 24 | 7.66 | 12.59 | +39.2% | 7.01 | 9.57 | 22.6 |
| IN_MAIN | lgbm | 2023 | 53 | 18.28 | 27.57 | +33.7% | 11.36 | 25.40 | 93.9 |
| IN_MAIN | lgbm | 2024 | 86 | 23.41 | 28.49 | +17.8% | 15.92 | 35.76 | 164.4 |
| IN_MAIN | lgbm | 2025 | 92 | 13.18 | 12.90 | -2.2% | 10.65 | 16.50 | 44.6 |
| IN_MAIN | lgbm | 2026* | 86 | 12.73 | 18.13 | +29.8% | 8.88 | 18.99 | 75.8 |
| IN_MAIN | xgboost | 2022 | 24 | 8.44 | 12.59 | +33.0% | 6.14 | 10.72 | 21.2 |
| IN_MAIN | xgboost | 2023 | 53 | 18.57 | 27.57 | +32.7% | 12.49 | 26.12 | 97.1 |
| IN_MAIN | xgboost | 2024 | 86 | 22.93 | 28.49 | +19.5% | 13.77 | 35.47 | 169.5 |
| IN_MAIN | xgboost | 2025 | 92 | 13.75 | 12.90 | -6.6% | 12.95 | 16.94 | 44.6 |
| IN_MAIN | xgboost | 2026* | 86 | 12.97 | 18.13 | +28.5% | 8.46 | 19.17 | 78.1 |
| IN_SME | catboost | 2022 | 97 | 21.64 | 31.54 | +31.4% | 15.27 | 32.23 | 121.9 |
| IN_SME | catboost | 2023 | 160 | 24.49 | 35.27 | +30.6% | 14.01 | 36.39 | 158.5 |
| IN_SME | catboost | 2024 | 117 | 55.14 | 50.01 | -10.2% | 32.92 | 85.56 | 362.1 |
| IN_SME | catboost | 2025 | 12 | 22.43 | 20.86 | -7.6% | 16.00 | 28.72 | 68.3 |
| IN_SME | lgbm | 2022 | 97 | 26.36 | 31.54 | +16.4% | 13.40 | 41.20 | 174.9 |
| IN_SME | lgbm | 2023 | 160 | 25.02 | 35.27 | +29.1% | 16.98 | 37.12 | 158.3 |
| IN_SME | lgbm | 2024 | 117 | 54.86 | 50.01 | -9.7% | 34.67 | 86.35 | 370.3 |
| IN_SME | lgbm | 2025 | 12 | 25.00 | 20.86 | -19.9% | 21.33 | 30.36 | 69.2 |
| IN_SME | xgboost | 2022 | 97 | 26.19 | 31.54 | +17.0% | 13.48 | 41.00 | 180.3 |
| IN_SME | xgboost | 2023 | 160 | 24.97 | 35.27 | +29.2% | 15.94 | 37.80 | 177.2 |
| IN_SME | xgboost | 2024 | 117 | 54.24 | 50.01 | -8.5% | 32.97 | 84.90 | 366.5 |
| IN_SME | xgboost | 2025 | 12 | 25.37 | 20.86 | -21.7% | 22.83 | 30.95 | 60.3 |

## 7. Phase D Multi-Seed Stability (`seeds=[7, 8, 9, 10, 11]`, `close` Stage)

| Scope | Model | Seeds | Mean MAE | Std MAE | Min..Max MAE | Mean RMSE | Mean Rel Imp% | Mean Runtime | Max Peak MB |
|---|---|---|---|---|---|---|---|---|---|
| IN_MAIN | catboost | 5 | 15.99 | 0.126 | 15.80..16.10 | 24.55 | +21.6% | 64.12s | 2014.9 |
| IN_SME | catboost | 5 | 33.38 | 0.262 | 33.00..33.69 | 55.58 | +13.0% | 64.12s | 2014.9 |
| IN_MAIN | lgbm | 5 | 15.97 | 0.052 | 15.91..16.05 | 24.30 | +21.8% | 10.19s | 2014.9 |
| IN_SME | lgbm | 5 | 34.41 | 0.131 | 34.19..34.54 | 57.22 | +10.3% | 10.19s | 2014.9 |

## 8. Research Acceptance Assessment & Task 07C Recommendations

- **IN_MAIN (`close`, `ref=B1`):** Best ML challenger is `lgbm` (`MAE=16.05` vs `B1=20.41`, `rel=+21.4%`, `CI=-4.36 [-6.24, -2.58]`, `p_holm=0.0040`) -> **PROMISING CANDIDATE (passes >=5% MAE, bootstrap CI < 0, and Holm p < 0.05 on dev evidence)**.
- **IN_SME (`close`, `ref=B2`):** Best ML challenger is `catboost` (`MAE=33.00` vs `B2=38.35`, `rel=+14.0%`, `CI=-5.35 [-8.05, -2.15]`, `p_holm=0.0040`) -> **PROMISING CANDIDATE (passes >=5% MAE, bootstrap CI < 0, and Holm p < 0.05 on dev evidence)**.
- **Task 07C guidance:** Test only bounded, conservative hyperparameter grids on candidates demonstrating positive stability above without discarding simple historical baselines (`B1`/`B2`) where ML improvement lacks statistical support.
