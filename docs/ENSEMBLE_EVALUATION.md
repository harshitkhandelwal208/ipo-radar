# Model Ensemble Evaluation Report (Task 07D)

Generated `2026-12-13T11:08:38Z` | Commit `5ee4fa1ab4e7` (`src_sha256=b055c37ab4a34968`, `git_dirty=True`) | Dataset `cf5d68dc` (`task04.1-v2`) | Schema `2026.06-v2` / Group `2026.07b-v1`.

All ensemble rules operate strictly on comparable 5-seed (`7, 8, 9, 10, 11`) strict-PIT `F6_live_compatible` OOF predictions (`2022–2026*`). Learned blend weights are estimated strictly on prior completed OOF outcomes (`outcome_available_utc < fold_cutoff_utc`).

## 1. Closing-Stage Ensemble Comparison (`IN_MAIN` & `IN_SME`)

| Scope | Ensemble | n | MAE | MedAE | RMSE | Worst 10% | Bias | MAE - Primary (95% CI) | p_holm vs Prim | Learned w | Est Runtime |
|---|---|---|---|---|---|---|---|---|---|---|---|
| IN_MAIN | Primary alone (lgbm, 5-seed mean) | 341 | 15.89 | 10.77 | 24.11 | 56.5 | -1.70 | +0.00 [+0.00, +0.00] | 0.0030 | n/a | 136.3s |
| IN_MAIN | Primary seed-median (lgbm, 5-seed median) | 341 | 15.92 | 10.79 | 24.11 | 56.6 | -1.69 | +0.03 [-0.02, +0.08] | 0.0030 | n/a | 136.3s |
| IN_MAIN | Secondary alone (catboost, 5-seed mean) | 341 | 15.86 | 10.61 | 24.25 | 57.2 | -1.77 | -0.03 [-0.39, +0.32] | 0.0030 | n/a | 685.2s |
| IN_MAIN | Equal 50/50 (lgbm+catboost) | 341 | 15.79 | 10.13 | 24.12 | 56.8 | -1.73 | -0.09 [-0.28, +0.09] | 0.0030 | n/a | 821.5s |
| IN_MAIN | Weighted 75/25 (lgbm/catboost) | 341 | 15.82 | 10.45 | 24.10 | 56.6 | -1.72 | -0.07 [-0.16, +0.03] | 0.0030 | n/a | 821.5s |
| IN_MAIN | Causal Inner-OOF Learned Blend (lgbm/catboost) | 341 | 15.84 | 10.45 | 24.12 | 56.7 | -1.70 | -0.05 [-0.15, +0.06] | 0.0030 | 0.71 | 821.5s |
| IN_SME | Primary alone (catboost, 5-seed mean) | 386 | 32.84 | 20.10 | 54.69 | 131.7 | -13.35 | +0.00 [+0.00, +0.00] | 0.0030 | n/a | 685.2s |
| IN_SME | Primary seed-median (catboost, 5-seed median) | 386 | 32.64 | 19.87 | 54.69 | 132.0 | -13.68 | -0.20 [-0.37, -0.03] | 0.0030 | n/a | 685.2s |
| IN_SME | Secondary alone (lgbm, 5-seed mean) | 386 | 34.31 | 20.50 | 57.03 | 137.9 | -16.78 | +1.48 [+0.32, +2.72] | 0.0030 | n/a | 136.3s |
| IN_SME | Equal 50/50 (catboost+lgbm) | 386 | 33.24 | 19.75 | 55.56 | 134.3 | -15.06 | +0.41 [-0.15, +0.96] | 0.0030 | n/a | 821.5s |
| IN_SME | Weighted 75/25 (catboost/lgbm) | 386 | 32.86 | 19.10 | 55.05 | 133.0 | -14.20 | +0.02 [-0.25, +0.28] | 0.0030 | n/a | 821.5s |
| IN_SME | Causal Inner-OOF Learned Blend (catboost/lgbm) | 386 | 32.86 | 19.68 | 54.86 | 132.2 | -13.71 | +0.03 [-0.10, +0.16] | 0.0030 | 0.87 | 821.5s |

## 2. Per-Year Stability (`close`, Primary Alone vs 50/50 & Seed Median)

| Scope | Year (*partial) | Ensemble | n | MAE | MedAE | RMSE | Worst 10% |
|---|---|---|---|---|---|---|---|
| IN_MAIN | 2022 | Equal 50/50 (lgbm+catboost) | 24 | 7.44 | 6.20 | 9.15 | 17.4 |
| IN_MAIN | 2022 | Primary alone (lgbm, 5-seed mean) | 24 | 7.81 | 6.96 | 9.76 | 17.5 |
| IN_MAIN | 2022 | Primary seed-median (lgbm, 5-seed median) | 24 | 7.91 | 6.47 | 9.82 | 17.3 |
| IN_MAIN | 2023 | Equal 50/50 (lgbm+catboost) | 53 | 18.22 | 9.75 | 25.36 | 55.1 |
| IN_MAIN | 2023 | Primary alone (lgbm, 5-seed mean) | 53 | 18.02 | 11.42 | 25.09 | 53.4 |
| IN_MAIN | 2023 | Primary seed-median (lgbm, 5-seed median) | 53 | 18.16 | 11.34 | 25.19 | 53.8 |
| IN_MAIN | 2024 | Equal 50/50 (lgbm+catboost) | 86 | 23.03 | 15.79 | 35.44 | 88.2 |
| IN_MAIN | 2024 | Primary alone (lgbm, 5-seed mean) | 86 | 23.16 | 16.26 | 35.41 | 88.6 |
| IN_MAIN | 2024 | Primary seed-median (lgbm, 5-seed median) | 86 | 23.19 | 15.98 | 35.43 | 88.6 |
| IN_MAIN | 2025 | Equal 50/50 (lgbm+catboost) | 92 | 12.87 | 11.52 | 16.15 | 32.3 |
| IN_MAIN | 2025 | Primary alone (lgbm, 5-seed mean) | 92 | 12.96 | 11.80 | 16.15 | 32.0 |
| IN_MAIN | 2025 | Primary seed-median (lgbm, 5-seed median) | 92 | 12.92 | 12.12 | 16.09 | 31.9 |
| IN_MAIN | 2026* | Equal 50/50 (lgbm+catboost) | 86 | 12.52 | 8.87 | 18.78 | 46.9 |
| IN_MAIN | 2026* | Primary alone (lgbm, 5-seed mean) | 86 | 12.68 | 8.61 | 18.90 | 47.2 |
| IN_MAIN | 2026* | Primary seed-median (lgbm, 5-seed median) | 86 | 12.70 | 8.60 | 18.86 | 47.1 |
| IN_SME | 2022 | Equal 50/50 (catboost+lgbm) | 97 | 23.34 | 13.31 | 36.11 | 88.0 |
| IN_SME | 2022 | Primary alone (catboost, 5-seed mean) | 97 | 21.75 | 14.71 | 32.58 | 79.1 |
| IN_SME | 2022 | Primary seed-median (catboost, 5-seed median) | 97 | 21.46 | 14.51 | 32.52 | 78.8 |
| IN_SME | 2023 | Equal 50/50 (catboost+lgbm) | 160 | 24.64 | 14.95 | 36.21 | 86.1 |
| IN_SME | 2023 | Primary alone (catboost, 5-seed mean) | 160 | 24.66 | 14.68 | 35.91 | 83.8 |
| IN_SME | 2023 | Primary seed-median (catboost, 5-seed median) | 160 | 24.38 | 14.98 | 35.64 | 83.5 |
| IN_SME | 2024 | Equal 50/50 (catboost+lgbm) | 117 | 54.19 | 31.85 | 84.99 | 219.2 |
| IN_SME | 2024 | Primary alone (catboost, 5-seed mean) | 117 | 54.24 | 33.96 | 84.50 | 217.0 |
| IN_SME | 2024 | Primary seed-median (catboost, 5-seed median) | 117 | 54.27 | 33.26 | 84.70 | 217.6 |
| IN_SME | 2025 | Equal 50/50 (catboost+lgbm) | 12 | 23.71 | 18.17 | 29.42 | 55.4 |
| IN_SME | 2025 | Primary alone (catboost, 5-seed mean) | 12 | 22.84 | 16.60 | 28.62 | 55.1 |
| IN_SME | 2025 | Primary seed-median (catboost, 5-seed median) | 12 | 22.26 | 16.59 | 27.61 | 52.6 |

## 3. Single-Model vs Multi-Family Ensemble Decision

- Retain a single primary 5-seed family (`LightGBM` for `IN_MAIN`, `CatBoost` + `B2` fallback for `IN_SME`) whenever cross-family blending (`50/50`, `75/25`, or learned blend) fails to beat the primary model with `95% CI < 0`, avoiding dual-framework runtime/maintenance cost without validated gain.
