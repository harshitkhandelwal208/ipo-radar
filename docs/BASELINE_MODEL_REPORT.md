# Baseline Model Benchmark Report (Task 07A.1 — Strict Point-in-Time)

Generated `2026-12-12T16:08:29Z` | Policy `task07a.1-strict-pit` | Commit `5ee4fa1ab4e7` (`src_sha256=0afe74f7286a37de`, `git_dirty=True`) | Dataset `cf5d68dc` (`task04.1-v2`) | Feature schema `2026.06-v2`.

> [!NOTE]
> Listing years `2022–2026` are retrospective development evidence (`2026` is a partial year) that were previously inspected; no unseen prospective holdout exists yet. Prior Task 07A metrics computed with `listing_year < test_year` and mixed unknown-cutoff SME rows are explicitly **superseded** below (`§5`) and retained only as historical audit evidence. No Optuna optimization was performed and no production model weights were modified.

## 1. Reproducibility & Environment

- **Exact rerun command:** `.venv/bin/python -m ipo_radar.model.baselines`
- **Git commit:** `5ee4fa1ab4e708009a694064cce50fa9d50b1679`
- **Working-tree source fingerprint:** `src_tree_sha256=0afe74f7286a37de` across `63` Python source files (`git_dirty=True`, `dirty_paths=60`)
- **Dataset hash / audit policy:** `cf5d68dc` / `task04.1-v2`
- **Feature schema version:** `2026.06-v2`
- **Seed / Evaluation years:** `11` / `[2022, 2023, 2024, 2025, 2026]` (`2026` partial)
- **Hardware:** `Linux-7.3.8-300.fc45.x86_64-x86_64-with-glibc2.44`, logical CPUs `12`
- **Dependencies:** `{"python": "3.12.16", "numpy": "2.5.4", "pandas": "3.1.0", "scikit-learn": "1.9.1", "pyarrow": "26.0.1", "lightgbm": "4.7.0", "joblib": "1.6.0"}`
- **Total runtime:** `116.237s` (mean single primary fold `5.761s`, max `9.276s`; superseded Task 07A `14.938s`)
- **Strict PIT primary India eval rows (`pre_open`):** `727` (excluded unknown-cutoff rows reported separately in `§6`: `504`)

## 2. Strict Point-in-Time Rules & Cross-Boundary Leakage Audit

- **Causal rule enforced globally:** Every training observation (`B1` expanding median, `B2–B4` rolling medians, `B5` expanding mean, `B6` Ridge + imputer + scaler + `OneHotEncoder`, `Vocab`, regime medians, and `walkforward.run_walk`) must strictly satisfy `training_outcome_available_utc < prediction_cutoff_utc` (`listing_date 10:00 IST < cutoff_utc`). Exact equality (`==`) and same-day post-cutoff listings are excluded, duplicate canonical IDs cannot straddle folds, and unknown-cutoff rows are excluded from strict PIT scoring (`§6`).
- **Parametric fold grouping:** `walkforward.iter_pit_cutoff_groups` partitions known-cutoff test rows chronologically by `(cutoff_year, cutoff_month)` and uses conservative group boundary `fold_cutoff_utc = min(cutoff_utc in group)` so `training_outcome_available_utc < fold_cutoff_utc <= row.cutoff_utc` for every test row.
- **B0 (`zero_return`):** Predicts `0.0` pp for every IPO (no prediction interval).
- **B1 (`expanding_median`):** Causal expanding same-segment median (`training_outcome_available_utc < row_cutoff_utc`); interval = `[q10_train, q90_train]`.
- **B2 / B3 / B4 (`rolling_median_10 / 20 / 50`):** Median of previous `10 / 20 / 50` completed same-segment IPOs with `training_outcome_available_utc < row_cutoff_utc` (falls back to row-level `B1` if `< K` prior completed IPOs).
- **B5 (`expanding_mean`):** Causal expanding same-segment mean (`training_outcome_available_utc < row_cutoff_utc`); interval = `[q10_train, q90_train]`.
- **B6 (`ridge`):** Regularized `Ridge(alpha=10.0)` with median imputation + missingness indicators + `StandardScaler` + fold-fitted `Vocab`/one-hot, trained on `to_model_scale(y)` strictly on `training_outcome_available_utc < fold_cutoff_utc`.
- **Pre-listing handling:** `pre_listing` explicitly reuses the `close`-stage prediction (`reused_from='close'`); never represented as a newly trained `pre_listing` model.
- **Directional accuracy tie rule:** Strict sign agreement (`(pred > 0 and y > 0) or (pred < 0 and y < 0) or (pred == 0 and y == 0)`). Exact-zero predictions (`B0`) count as wrong when `y != 0`.
- **Confidence intervals:** 95% listing-week block bootstrap CIs on paired absolute-error differences `|err(model)| - |err(B1)|` (2,000 resamples; requires `n >= 30` and `>= 10` listing weeks).

### Audited Cross-Boundary Leaks Fixed from Superseded Task 07A

| Market | Year | Stage | Legacy n | Strict PIT n | Unknown cutoff | Cross-yr leaked IPOs | Confirmed Examples |
|---|---|---|---|---|---|---|---|
| IN_MAIN | 2023 | pre_open | 53 | 53 | 0 | 1 | IN_MAIN:53 (cutoff 2022-12-30 <= train 2022-12-30, 1 rows) |
| IN_MAIN | 2025 | pre_open | 92 | 92 | 0 | 1 | IN_MAIN:20250107:Indo Farm Equipment Ltd. (cutoff 2024-12-31 <= train 2024-12-31, 1 rows) |
| IN_SME | 2022 | pre_open | 139 | 97 | 42 | 4 | IN_SME:971 (cutoff 2021-12-30 <= train 2021-12-31, 2 rows); IN_SME:657 (cutoff 2021-12-30 <= train 2021-12-31, 2 rows); IN_SME:719 (cutoff 2021-12-31 <= train 2021-12-31, 2 rows) |
| IN_SME | 2022 | day1 | 139 | 97 | 42 | 2 | IN_SME:971 (cutoff 2021-12-30 <= train 2021-12-31, 2 rows); IN_SME:657 (cutoff 2021-12-30 <= train 2021-12-31, 2 rows) |
| IN_SME | 2022 | day2 | 139 | 97 | 42 | 0 | — |
| IN_SME | 2022 | close | 139 | 97 | 42 | 0 | — |
| IN_SME | 2023 | pre_open | 219 | 160 | 59 | 5 | IN_SME:871 (cutoff 2022-12-21 <= train 2022-12-30, 8 rows); IN_SME:132 (cutoff 2022-12-23 <= train 2022-12-30, 7 rows); IN_SME:872 (cutoff 2022-12-29 <= train 2022-12-30, 4 rows) |
| IN_SME | 2023 | day1 | 219 | 160 | 59 | 3 | IN_SME:871 (cutoff 2022-12-21 <= train 2022-12-30, 7 rows); IN_SME:132 (cutoff 2022-12-23 <= train 2022-12-30, 5 rows); IN_SME:872 (cutoff 2022-12-29 <= train 2022-12-30, 2 rows) |
| IN_SME | 2023 | day2 | 219 | 160 | 59 | 2 | IN_SME:871 (cutoff 2022-12-22 <= train 2022-12-30, 7 rows); IN_SME:132 (cutoff 2022-12-26 <= train 2022-12-30, 5 rows) |
| IN_SME | 2023 | close | 219 | 160 | 59 | 2 | IN_SME:871 (cutoff 2022-12-23 <= train 2022-12-30, 5 rows); IN_SME:132 (cutoff 2022-12-27 <= train 2022-12-30, 5 rows) |
| IN_SME | 2024 | pre_open | 240 | 117 | 123 | 5 | IN_SME:451 (cutoff 2023-12-26 <= train 2023-12-29, 6 rows); IN_SME:351 (cutoff 2023-12-27 <= train 2023-12-29, 6 rows); IN_SME:659 (cutoff 2023-12-27 <= train 2023-12-29, 6 rows) |
| IN_SME | 2024 | day1 | 240 | 117 | 123 | 5 | IN_SME:451 (cutoff 2023-12-26 <= train 2023-12-29, 6 rows); IN_SME:351 (cutoff 2023-12-27 <= train 2023-12-29, 4 rows); IN_SME:659 (cutoff 2023-12-27 <= train 2023-12-29, 4 rows) |
| IN_SME | 2024 | day2 | 240 | 117 | 123 | 5 | IN_SME:451 (cutoff 2023-12-27 <= train 2023-12-29, 4 rows); IN_SME:351 (cutoff 2023-12-28 <= train 2023-12-29, 4 rows); IN_SME:659 (cutoff 2023-12-28 <= train 2023-12-29, 4 rows) |
| IN_SME | 2024 | close | 240 | 117 | 123 | 1 | IN_SME:451 (cutoff 2023-12-28 <= train 2023-12-29, 4 rows) |
| IN_SME | 2025 | pre_open | 248 | 12 | 236 | 0 | — |
| IN_SME | 2025 | day1 | 248 | 12 | 236 | 0 | — |
| IN_SME | 2025 | day2 | 248 | 12 | 236 | 0 | — |
| IN_SME | 2025 | close | 248 | 12 | 236 | 0 | — |
| IN_SME | 2026 | pre_open | 44 | 0 | 44 | 0 | — |
| IN_SME | 2026 | day1 | 44 | 0 | 44 | 0 | — |
| IN_SME | 2026 | day2 | 44 | 0 | 44 | 0 | — |
| IN_SME | 2026 | close | 44 | 0 | 44 | 0 | — |

## 3. Primary Strict PIT India Benchmark (`IN_MAIN` & `IN_SME`, 2022–2026 Pooled)

### IN_MAIN (Primary Benchmark — Strict PIT Known-Cutoff Rows)

| Stage | Base | n | MAE | MedAE | RMSE | Bias | Dir Acc | Cov 80% | p50/p90 |e| | Worst 10% | MAE - B1 (95% week CI) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| pre_open | B0 | 341 | 23.02 | 12.84 | 35.42 | -19.55 | 0.0% | n/a | 12.8 / 55.0 | 86.9 | +2.60 [+1.74, +3.45] |
| pre_open | B1 | 341 | 20.42 | 12.03 | 31.96 | -11.61 | 78.0% | 79.2% | 12.0 / 48.4 | 79.4 | +0.00 [+0.00, +0.00] |
| pre_open | B2 | 341 | 20.23 | 13.24 | 29.88 | -5.87 | 77.1% | 65.1% | 13.2 / 43.4 | 70.6 | -0.19 [-1.20, +0.80] |
| pre_open | B3 | 341 | 21.10 | 13.88 | 30.73 | -6.05 | 76.2% | 71.0% | 13.9 / 45.9 | 72.3 | +0.68 [-0.34, +1.79] |
| pre_open | B4 | 341 | 20.36 | 14.43 | 30.32 | -7.23 | 78.0% | 75.7% | 14.4 / 43.8 | 73.6 | -0.07 [-0.94, +0.78] |
| pre_open | B5 | 341 | 21.01 | 16.40 | 29.70 | -1.40 | 78.0% | 79.2% | 16.4 / 40.6 | 70.7 | +0.59 [-0.79, +1.80] |
| pre_open | B6 | 341 | 22.01 | 17.53 | 30.65 | -0.19 | 78.0% | 73.3% | 17.5 / 42.8 | 71.0 | +1.59 [-0.01, +3.16] |
| day1 | B0 | 341 | 23.02 | 12.84 | 35.42 | -19.55 | 0.0% | n/a | 12.8 / 55.0 | 86.9 | +2.60 [+1.74, +3.45] |
| day1 | B1 | 341 | 20.42 | 12.03 | 31.96 | -11.61 | 78.0% | 79.2% | 12.0 / 48.4 | 79.4 | +0.00 [+0.00, +0.00] |
| day1 | B2 | 341 | 20.38 | 14.27 | 29.90 | -5.48 | 77.1% | 64.2% | 14.3 / 43.5 | 70.6 | -0.04 [-1.07, +0.99] |
| day1 | B3 | 341 | 21.12 | 13.72 | 30.68 | -6.11 | 76.2% | 70.7% | 13.7 / 45.5 | 72.0 | +0.69 [-0.32, +1.78] |
| day1 | B4 | 341 | 20.34 | 14.43 | 30.29 | -7.18 | 78.0% | 75.7% | 14.4 / 43.5 | 73.5 | -0.08 [-0.95, +0.75] |
| day1 | B5 | 341 | 21.01 | 16.40 | 29.70 | -1.40 | 78.0% | 79.2% | 16.4 / 40.6 | 70.7 | +0.59 [-0.79, +1.80] |
| day1 | B6 | 341 | 20.38 | 16.42 | 28.64 | +0.86 | 76.8% | 69.5% | 16.4 / 37.8 | 65.2 | -0.05 [-2.39, +1.94] |
| day2 | B0 | 341 | 23.02 | 12.84 | 35.42 | -19.55 | 0.0% | n/a | 12.8 / 55.0 | 86.9 | +2.61 [+1.74, +3.45] |
| day2 | B1 | 341 | 20.42 | 12.10 | 31.95 | -11.60 | 78.0% | 79.5% | 12.1 / 48.4 | 79.4 | +0.00 [+0.00, +0.00] |
| day2 | B2 | 341 | 20.41 | 14.66 | 29.89 | -5.33 | 77.1% | 63.6% | 14.7 / 46.2 | 70.4 | -0.01 [-1.13, +1.16] |
| day2 | B3 | 341 | 21.09 | 14.36 | 30.75 | -6.03 | 76.2% | 70.4% | 14.4 / 45.9 | 72.2 | +0.67 [-0.34, +1.77] |
| day2 | B4 | 341 | 20.25 | 14.33 | 30.25 | -7.09 | 78.0% | 75.7% | 14.3 / 43.2 | 73.4 | -0.17 [-1.05, +0.67] |
| day2 | B5 | 341 | 21.01 | 16.47 | 29.70 | -1.39 | 78.0% | 79.5% | 16.5 / 40.5 | 70.7 | +0.59 [-0.79, +1.80] |
| day2 | B6 | 341 | 21.17 | 16.27 | 31.22 | +2.78 | 77.7% | 64.2% | 16.3 / 38.3 | 72.7 | +0.76 [-1.85, +3.30] |
| close | B0 | 341 | 23.02 | 12.84 | 35.42 | -19.55 | 0.0% | n/a | 12.8 / 55.0 | 86.9 | +2.61 [+1.75, +3.46] |
| close | B1 | 341 | 20.41 | 12.14 | 31.95 | -11.60 | 78.0% | 79.5% | 12.1 / 48.4 | 79.4 | +0.00 [+0.00, +0.00] |
| close | B2 | 341 | 20.36 | 14.66 | 29.92 | -5.35 | 77.1% | 64.5% | 14.7 / 46.6 | 70.2 | -0.05 [-1.25, +1.27] |
| close | B3 | 341 | 21.06 | 13.92 | 30.69 | -6.04 | 76.5% | 70.4% | 13.9 / 45.9 | 72.1 | +0.66 [-0.36, +1.74] |
| close | B4 | 341 | 20.26 | 14.18 | 30.25 | -7.09 | 78.0% | 75.7% | 14.2 / 43.5 | 73.4 | -0.15 [-1.02, +0.68] |
| close | B5 | 341 | 21.01 | 16.42 | 29.70 | -1.40 | 78.0% | 79.5% | 16.4 / 40.5 | 70.7 | +0.60 [-0.79, +1.80] |
| close | B6 | 341 | 19.77 | 12.76 | 37.12 | +3.43 | 79.8% | 62.2% | 12.8 / 36.6 | 74.7 | -0.64 [-3.75, +3.36] |
| pre_listing (reused close) | B0 | 341 | 23.02 | 12.84 | 35.42 | -19.55 | 0.0% | n/a | 12.8 / 55.0 | 86.9 | +2.61 [+1.75, +3.46] |
| pre_listing (reused close) | B1 | 341 | 20.41 | 12.14 | 31.95 | -11.60 | 78.0% | 79.5% | 12.1 / 48.4 | 79.4 | +0.00 [+0.00, +0.00] |
| pre_listing (reused close) | B2 | 341 | 20.36 | 14.66 | 29.92 | -5.35 | 77.1% | 64.5% | 14.7 / 46.6 | 70.2 | -0.05 [-1.25, +1.27] |
| pre_listing (reused close) | B3 | 341 | 21.06 | 13.92 | 30.69 | -6.04 | 76.5% | 70.4% | 13.9 / 45.9 | 72.1 | +0.66 [-0.36, +1.74] |
| pre_listing (reused close) | B4 | 341 | 20.26 | 14.18 | 30.25 | -7.09 | 78.0% | 75.7% | 14.2 / 43.5 | 73.4 | -0.15 [-1.02, +0.68] |
| pre_listing (reused close) | B5 | 341 | 21.01 | 16.42 | 29.70 | -1.40 | 78.0% | 79.5% | 16.4 / 40.5 | 70.7 | +0.60 [-0.79, +1.80] |
| pre_listing (reused close) | B6 | 341 | 19.77 | 12.76 | 37.12 | +3.43 | 79.8% | 62.2% | 12.8 / 36.6 | 74.7 | -0.64 [-3.75, +3.36] |

### IN_SME (Primary Benchmark — Strict PIT Known-Cutoff Rows)

| Stage | Base | n | MAE | MedAE | RMSE | Bias | Dir Acc | Cov 80% | p50/p90 |e| | Worst 10% | MAE - B1 (95% week CI) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| pre_open | B0 | 386 | 46.82 | 25.43 | 72.61 | -43.73 | 0.0% | n/a | 25.4 / 100.7 | 172.4 | +3.21 [+2.82, +3.63] |
| pre_open | B1 | 386 | 43.61 | 24.55 | 69.72 | -38.91 | 88.9% | 54.1% | 24.6 / 96.4 | 167.4 | +0.00 [+0.00, +0.00] |
| pre_open | B2 | 386 | 39.66 | 24.75 | 59.70 | -9.82 | 88.3% | 66.6% | 24.8 / 84.7 | 136.0 | -3.95 [-7.62, -0.39] |
| pre_open | B3 | 386 | 41.31 | 27.76 | 60.87 | -10.86 | 88.9% | 69.7% | 27.8 / 84.5 | 139.7 | -2.30 [-5.48, +0.80] |
| pre_open | B4 | 386 | 39.94 | 26.07 | 60.32 | -16.96 | 88.9% | 70.7% | 26.1 / 87.3 | 144.5 | -3.67 [-6.64, -0.96] |
| pre_open | B5 | 386 | 40.20 | 21.70 | 64.10 | -28.45 | 88.9% | 54.1% | 21.7 / 87.5 | 156.5 | -3.41 [-4.69, -2.22] |
| pre_open | B6 | 386 | 37.88 | 25.81 | 57.61 | -12.38 | 88.1% | 39.4% | 25.8 / 76.0 | 136.5 | -5.73 [-8.67, -2.74] |
| day1 | B0 | 386 | 46.82 | 25.43 | 72.61 | -43.73 | 0.0% | n/a | 25.4 / 100.7 | 172.4 | +3.22 [+2.83, +3.63] |
| day1 | B1 | 386 | 43.61 | 24.57 | 69.71 | -38.91 | 88.9% | 54.1% | 24.6 / 96.4 | 167.4 | +0.00 [+0.00, +0.00] |
| day1 | B2 | 386 | 39.68 | 25.98 | 59.89 | -10.01 | 88.1% | 66.8% | 26.0 / 84.7 | 138.3 | -3.93 [-7.51, -0.52] |
| day1 | B3 | 386 | 40.65 | 26.05 | 60.44 | -11.51 | 88.9% | 70.7% | 26.1 / 84.5 | 140.2 | -2.95 [-6.16, +0.02] |
| day1 | B4 | 386 | 39.91 | 26.40 | 60.35 | -17.05 | 88.9% | 72.8% | 26.4 / 86.9 | 144.5 | -3.70 [-6.72, -0.98] |
| day1 | B5 | 386 | 40.19 | 21.70 | 64.09 | -28.42 | 88.9% | 54.1% | 21.7 / 87.5 | 156.4 | -3.41 [-4.70, -2.22] |
| day1 | B6 | 386 | 37.80 | 25.33 | 59.36 | -11.97 | 85.5% | 38.1% | 25.3 / 77.1 | 142.4 | -5.81 [-9.13, -2.67] |
| day2 | B0 | 386 | 46.82 | 25.43 | 72.61 | -43.73 | 0.0% | n/a | 25.4 / 100.7 | 172.4 | +3.22 [+2.83, +3.64] |
| day2 | B1 | 386 | 43.60 | 24.57 | 69.71 | -38.90 | 88.9% | 54.1% | 24.6 / 96.4 | 167.4 | +0.00 [+0.00, +0.00] |
| day2 | B2 | 386 | 39.20 | 24.32 | 60.14 | -10.76 | 88.3% | 67.1% | 24.3 / 85.4 | 140.1 | -4.41 [-7.80, -1.05] |
| day2 | B3 | 386 | 40.80 | 26.74 | 60.76 | -11.70 | 88.9% | 71.8% | 26.7 / 84.8 | 140.6 | -2.80 [-5.89, +0.20] |
| day2 | B4 | 386 | 39.99 | 25.69 | 60.41 | -17.09 | 88.9% | 72.8% | 25.7 / 87.8 | 144.7 | -3.61 [-6.65, -0.96] |
| day2 | B5 | 386 | 40.19 | 21.70 | 64.07 | -28.40 | 88.9% | 54.1% | 21.7 / 87.5 | 156.4 | -3.42 [-4.70, -2.22] |
| day2 | B6 | 386 | 39.87 | 25.54 | 66.10 | -9.26 | 84.7% | 38.1% | 25.5 / 81.1 | 159.5 | -3.74 [-7.69, +0.36] |
| close | B0 | 386 | 46.82 | 25.43 | 72.61 | -43.73 | 0.0% | n/a | 25.4 / 100.7 | 172.4 | +3.23 [+2.83, +3.64] |
| close | B1 | 386 | 43.60 | 24.60 | 69.71 | -38.89 | 88.9% | 54.1% | 24.6 / 96.4 | 167.4 | +0.00 [+0.00, +0.00] |
| close | B2 | 386 | 38.35 | 24.86 | 58.95 | -10.97 | 88.1% | 66.3% | 24.9 / 84.5 | 138.9 | -5.24 [-8.85, -1.57] |
| close | B3 | 386 | 40.48 | 27.51 | 59.79 | -11.69 | 88.9% | 71.5% | 27.5 / 84.8 | 137.9 | -3.12 [-6.47, +0.00] |
| close | B4 | 386 | 39.95 | 25.83 | 60.25 | -16.90 | 88.9% | 73.3% | 25.8 / 86.2 | 144.2 | -3.64 [-6.59, -0.87] |
| close | B5 | 386 | 40.18 | 21.63 | 64.05 | -28.36 | 88.9% | 54.1% | 21.6 / 87.5 | 156.4 | -3.42 [-4.70, -2.22] |
| close | B6 | 386 | 10858626419.55 | 25.25 | 213338158777.52 | +10858626372.35 | 83.4% | 37.3% | 25.2 / 82.1 | 107472558695.9 | +10858626375.96 [-7.05, +36985931329.76] |
| pre_listing (reused close) | B0 | 386 | 46.82 | 25.43 | 72.61 | -43.73 | 0.0% | n/a | 25.4 / 100.7 | 172.4 | +3.23 [+2.83, +3.64] |
| pre_listing (reused close) | B1 | 386 | 43.60 | 24.60 | 69.71 | -38.89 | 88.9% | 54.1% | 24.6 / 96.4 | 167.4 | +0.00 [+0.00, +0.00] |
| pre_listing (reused close) | B2 | 386 | 38.35 | 24.86 | 58.95 | -10.97 | 88.1% | 66.3% | 24.9 / 84.5 | 138.9 | -5.24 [-8.85, -1.57] |
| pre_listing (reused close) | B3 | 386 | 40.48 | 27.51 | 59.79 | -11.69 | 88.9% | 71.5% | 27.5 / 84.8 | 137.9 | -3.12 [-6.47, +0.00] |
| pre_listing (reused close) | B4 | 386 | 39.95 | 25.83 | 60.25 | -16.90 | 88.9% | 73.3% | 25.8 / 86.2 | 144.2 | -3.64 [-6.59, -0.87] |
| pre_listing (reused close) | B5 | 386 | 40.18 | 21.63 | 64.05 | -28.36 | 88.9% | 54.1% | 21.6 / 87.5 | 156.4 | -3.42 [-4.70, -2.22] |
| pre_listing (reused close) | B6 | 386 | 10858626419.55 | 25.25 | 213338158777.52 | +10858626372.35 | 83.4% | 37.3% | 25.2 / 82.1 | 107472558695.9 | +10858626375.96 [-7.05, +36985931329.76] |

### POOLED_INDIA (Non-Primary Challenger — Pooled IN_MAIN + IN_SME Known-Cutoff)

| Stage | Base | n | MAE | MedAE | RMSE | Bias | Dir Acc | Cov 80% | p50/p90 |e| | Worst 10% | MAE - B1 (95% week CI) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| pre_open | B0 | 727 | 35.66 | 17.86 | 58.21 | -32.39 | 0.0% | n/a | 17.9 / 90.0 | 127.6 | +2.91 [+2.50, +3.32] |
| pre_open | B1 | 727 | 32.75 | 15.61 | 55.36 | -26.71 | 83.8% | 65.7% | 15.6 / 85.0 | 134.8 | +0.00 [+0.00, +0.00] |
| pre_open | B2 | 727 | 31.51 | 19.82 | 48.99 | -6.08 | 83.4% | 67.7% | 19.8 / 71.0 | 114.4 | -1.24 [-3.34, +1.09] |
| pre_open | B3 | 727 | 31.96 | 22.13 | 49.14 | -7.64 | 83.8% | 72.1% | 22.1 / 70.4 | 115.2 | -0.79 [-2.93, +1.54] |
| pre_open | B4 | 727 | 31.07 | 19.94 | 48.62 | -12.50 | 83.8% | 76.1% | 19.9 / 66.5 | 117.1 | -1.68 [-3.28, -0.08] |
| pre_open | B5 | 727 | 31.49 | 18.64 | 50.92 | -14.65 | 83.8% | 65.7% | 18.6 / 74.4 | 123.8 | -1.26 [-2.42, -0.11] |
| pre_open | B6 | 727 | 29.65 | 19.05 | 46.97 | -8.86 | 83.9% | 59.3% | 19.1 / 62.3 | 111.6 | -3.11 [-4.85, -1.39] |
| day1 | B0 | 727 | 35.66 | 17.86 | 58.21 | -32.39 | 0.0% | n/a | 17.9 / 90.0 | 127.6 | +2.91 [+2.50, +3.32] |
| day1 | B1 | 727 | 32.75 | 15.61 | 55.36 | -26.71 | 83.8% | 65.6% | 15.6 / 85.0 | 134.8 | +0.00 [+0.00, +0.00] |
| day1 | B2 | 727 | 31.49 | 19.56 | 49.16 | -6.25 | 83.2% | 68.9% | 19.6 / 73.4 | 116.0 | -1.26 [-3.35, +1.03] |
| day1 | B3 | 727 | 31.84 | 20.84 | 49.14 | -8.01 | 83.9% | 72.2% | 20.8 / 71.2 | 115.4 | -0.91 [-3.00, +1.36] |
| day1 | B4 | 727 | 31.17 | 20.60 | 48.66 | -12.35 | 83.8% | 76.8% | 20.6 / 66.3 | 117.2 | -1.58 [-3.20, -0.01] |
| day1 | B5 | 727 | 31.49 | 18.64 | 50.91 | -14.63 | 83.8% | 65.6% | 18.6 / 74.4 | 123.8 | -1.26 [-2.41, -0.10] |
| day1 | B6 | 727 | 28.71 | 18.98 | 46.68 | -6.37 | 81.3% | 57.2% | 19.0 / 63.1 | 112.7 | -4.04 [-6.05, -2.02] |
| day2 | B0 | 727 | 35.66 | 17.86 | 58.21 | -32.39 | 0.0% | n/a | 17.9 / 90.0 | 127.6 | +2.91 [+2.50, +3.33] |
| day2 | B1 | 727 | 32.75 | 15.61 | 55.35 | -26.70 | 83.8% | 65.9% | 15.6 / 85.0 | 134.8 | +0.00 [+0.00, +0.00] |
| day2 | B2 | 727 | 31.12 | 19.15 | 49.09 | -6.74 | 83.4% | 67.7% | 19.1 / 72.9 | 116.1 | -1.63 [-3.58, +0.55] |
| day2 | B3 | 727 | 31.83 | 20.57 | 49.41 | -8.39 | 83.9% | 72.4% | 20.6 / 71.4 | 116.3 | -0.92 [-3.02, +1.35] |
| day2 | B4 | 727 | 31.17 | 20.19 | 48.74 | -12.49 | 83.6% | 76.8% | 20.2 / 66.7 | 117.6 | -1.58 [-3.20, +0.06] |
| day2 | B5 | 727 | 31.49 | 18.52 | 50.91 | -14.62 | 83.8% | 65.9% | 18.5 / 74.3 | 123.8 | -1.26 [-2.41, -0.11] |
| day2 | B6 | 727 | 28.87 | 18.75 | 47.22 | -4.77 | 81.8% | 55.4% | 18.7 / 61.2 | 112.7 | -3.88 [-6.00, -1.85] |
| close | B0 | 727 | 35.66 | 17.86 | 58.21 | -32.39 | 0.0% | n/a | 17.9 / 90.0 | 127.6 | +2.92 [+2.51, +3.33] |
| close | B1 | 727 | 32.74 | 15.59 | 55.35 | -26.70 | 83.8% | 65.9% | 15.6 / 84.9 | 134.8 | +0.00 [+0.00, +0.00] |
| close | B2 | 727 | 31.19 | 19.89 | 48.83 | -7.35 | 83.5% | 67.7% | 19.9 / 69.1 | 114.4 | -1.55 [-3.40, +0.51] |
| close | B3 | 727 | 31.35 | 20.37 | 48.79 | -8.56 | 84.5% | 72.6% | 20.4 / 70.2 | 115.5 | -1.40 [-3.43, +0.75] |
| close | B4 | 727 | 31.15 | 20.29 | 48.70 | -12.38 | 83.4% | 77.3% | 20.3 / 65.4 | 117.6 | -1.60 [-3.14, -0.01] |
| close | B5 | 727 | 31.48 | 18.52 | 50.89 | -14.60 | 83.8% | 65.9% | 18.5 / 74.3 | 123.8 | -1.26 [-2.42, -0.11] |
| close | B6 | 727 | 29.56 | 16.21 | 72.26 | -1.89 | 82.0% | 56.4% | 16.2 / 57.8 | 132.8 | -3.18 [-6.93, +2.15] |
| pre_listing (reused close) | B0 | 727 | 35.66 | 17.86 | 58.21 | -32.39 | 0.0% | n/a | 17.9 / 90.0 | 127.6 | +2.92 [+2.51, +3.33] |
| pre_listing (reused close) | B1 | 727 | 32.74 | 15.59 | 55.35 | -26.70 | 83.8% | 65.9% | 15.6 / 84.9 | 134.8 | +0.00 [+0.00, +0.00] |
| pre_listing (reused close) | B2 | 727 | 31.19 | 19.89 | 48.83 | -7.35 | 83.5% | 67.7% | 19.9 / 69.1 | 114.4 | -1.55 [-3.40, +0.51] |
| pre_listing (reused close) | B3 | 727 | 31.35 | 20.37 | 48.79 | -8.56 | 84.5% | 72.6% | 20.4 / 70.2 | 115.5 | -1.40 [-3.43, +0.75] |
| pre_listing (reused close) | B4 | 727 | 31.15 | 20.29 | 48.70 | -12.38 | 83.4% | 77.3% | 20.3 / 65.4 | 117.6 | -1.60 [-3.14, -0.01] |
| pre_listing (reused close) | B5 | 727 | 31.48 | 18.52 | 50.89 | -14.60 | 83.8% | 65.9% | 18.5 / 74.3 | 123.8 | -1.26 [-2.42, -0.11] |
| pre_listing (reused close) | B6 | 727 | 29.56 | 16.21 | 72.26 | -1.89 | 82.0% | 56.4% | 16.2 / 57.8 | 132.8 | -3.18 [-6.93, +2.15] |

## 4. Strongest Simple Baseline per Segment and Stage (Strict PIT)

| Scope | Stage | n | Winner | Best MAE | B1 MAE | Winner - B1 (95% week CI) | Beats B1 (CI < 0) |
|---|---|---|---|---|---|---|---|
| IN_MAIN | pre_open | 341 | B2 | 20.23 | 20.42 | -0.19 [-1.20, +0.80] | no |
| IN_MAIN | day1 | 341 | B4 | 20.34 | 20.42 | -0.08 [-0.95, +0.75] | no |
| IN_MAIN | day2 | 341 | B4 | 20.25 | 20.42 | -0.17 [-1.05, +0.67] | no |
| IN_MAIN | close | 341 | B6 | 19.77 | 20.41 | -0.64 [-3.75, +3.36] | no |
| IN_MAIN | pre_listing (reused close) | 341 | B6 | 19.77 | 20.41 | -0.64 [-3.75, +3.36] | no |
| IN_SME | pre_open | 386 | B6 | 37.88 | 43.61 | -5.73 [-8.67, -2.74] | yes |
| IN_SME | day1 | 386 | B6 | 37.80 | 43.61 | -5.81 [-9.13, -2.67] | yes |
| IN_SME | day2 | 386 | B2 | 39.20 | 43.60 | -4.41 [-7.80, -1.05] | yes |
| IN_SME | close | 386 | B2 | 38.35 | 43.60 | -5.24 [-8.85, -1.57] | yes |
| IN_SME | pre_listing (reused close) | 386 | B2 | 38.35 | 43.60 | -5.24 [-8.85, -1.57] | yes |
| POOLED_INDIA | pre_open | 727 | B6 | 29.65 | 32.75 | -3.11 [-4.85, -1.39] | yes |
| POOLED_INDIA | day1 | 727 | B6 | 28.71 | 32.75 | -4.04 [-6.05, -2.02] | yes |
| POOLED_INDIA | day2 | 727 | B6 | 28.87 | 32.75 | -3.88 [-6.00, -1.85] | yes |
| POOLED_INDIA | close | 727 | B6 | 29.56 | 32.74 | -3.18 [-6.93, +2.15] | no |
| POOLED_INDIA | pre_listing (reused close) | 727 | B6 | 29.56 | 32.74 | -3.18 [-6.93, +2.15] | no |

## 5. Before-and-After Benchmark Reconciliation (Task 07A Superseded vs Task 07A.1 Strict PIT)

Task 07A metrics (`generated_at=2026-12-12T15:38:47Z`) are **superseded** due to (a) cross-year leakage (`listing_year < test_year` instead of `outcome_available_utc < cutoff_utc`) and (b) silent inclusion of `504` unknown-cutoff `IN_SME` rows.

| Scope | Stage | Old n | PIT n | Excl Unk | Old Win (MAE) | PIT Win (MAE) | Old B1 -> PIT B1 MAE | Old Cov80 -> PIT Cov80 | Old B6 MAE -> PIT B6 MAE | Old B6 RMSE -> PIT B6 RMSE |
|---|---|---|---|---|---|---|---|---|---|---|
| IN_MAIN | pre_open | 341 | 341 | 0 | B2 (20.23) | B2 (20.23) | 20.51 -> 20.42 | 78.9% -> 79.2% | 23.17 -> 22.01 | 31.34 -> 30.65 |
| IN_MAIN | day1 | 341 | 341 | 0 | B4 (20.34) | B4 (20.34) | 20.51 -> 20.42 | 78.9% -> 79.2% | 21.63 -> 20.38 | 29.88 -> 28.64 |
| IN_MAIN | day2 | 341 | 341 | 0 | B4 (20.25) | B4 (20.25) | 20.51 -> 20.42 | 78.9% -> 79.5% | 24.53 -> 21.17 | 42.93 -> 31.22 |
| IN_MAIN | close | 341 | 341 | 0 | B4 (20.26) | B6 (19.77) | 20.51 -> 20.41 | 78.9% -> 79.5% | 22.91 -> 19.77 | 61.62 -> 37.12 |
| IN_SME | pre_open | 890 | 386 | 504 | B2 (34.59) | B6 (37.88) | 36.47 -> 43.61 | 55.3% -> 54.1% | 35.76 -> 37.88 | 54.53 -> 57.61 |
| IN_SME | day1 | 890 | 386 | 504 | B2 (34.60) | B6 (37.80) | 36.47 -> 43.61 | 55.3% -> 54.1% | 46.48 -> 37.80 | 224.03 -> 59.36 |
| IN_SME | day2 | 890 | 386 | 504 | B2 (34.39) | B2 (39.20) | 36.47 -> 43.60 | 55.3% -> 54.1% | 49.29 -> 39.87 | 124.01 -> 66.10 |
| IN_SME | close | 890 | 386 | 504 | B2 (34.03) | B2 (38.35) | 36.47 -> 43.60 | 55.3% -> 54.1% | 56.34 -> 10858626419.55 | 179.43 -> 213338158777.52 |

## 6. Unknown-Cutoff Excluded Segment (Reported Separately — Fallback Diagnostics Only)

Rows lacking `open_date`/`close_date` schedules (`cutoff_utc is None`) are excluded from strict PIT metrics (`§3–§5`) and tracked separately using conservative prior-year (`< Jan 1`) `B0`, `B1`, and `B5` baselines:

| Scope | Stage | Base | n (unknown cutoff) | MAE | MedAE | RMSE | Bias | Cov 80% |
|---|---|---|---|---|---|---|---|---|
| IN_SME | pre_open | B0 | 504 | 32.15 | 19.80 | 52.77 | -25.86 | n/a |
| IN_SME | pre_open | B1 | 504 | 30.71 | 16.57 | 50.57 | -20.04 | 61.5% |
| IN_SME | pre_open | B5 | 504 | 33.17 | 23.18 | 48.30 | -6.04 | 61.5% |
| IN_SME | day1 | B0 | 504 | 32.15 | 19.80 | 52.77 | -25.86 | n/a |
| IN_SME | day1 | B1 | 504 | 30.71 | 16.57 | 50.57 | -20.04 | 61.5% |
| IN_SME | day1 | B5 | 504 | 33.17 | 23.18 | 48.30 | -6.04 | 61.5% |
| IN_SME | day2 | B0 | 504 | 32.15 | 19.80 | 52.77 | -25.86 | n/a |
| IN_SME | day2 | B1 | 504 | 30.71 | 16.57 | 50.57 | -20.04 | 61.5% |
| IN_SME | day2 | B5 | 504 | 33.17 | 23.18 | 48.30 | -6.04 | 61.5% |
| IN_SME | close | B0 | 504 | 32.15 | 19.80 | 52.77 | -25.86 | n/a |
| IN_SME | close | B1 | 504 | 30.71 | 16.57 | 50.57 | -20.04 | 61.5% |
| IN_SME | close | B5 | 504 | 33.17 | 23.18 | 48.30 | -6.04 | 61.5% |
| POOLED_INDIA | pre_open | B0 | 504 | 32.15 | 19.80 | 52.77 | -25.86 | n/a |
| POOLED_INDIA | pre_open | B1 | 504 | 30.65 | 16.59 | 50.39 | -19.64 | 61.5% |
| POOLED_INDIA | pre_open | B5 | 504 | 32.72 | 22.27 | 47.95 | -6.37 | 61.5% |
| POOLED_INDIA | day1 | B0 | 504 | 32.15 | 19.80 | 52.77 | -25.86 | n/a |
| POOLED_INDIA | day1 | B1 | 504 | 30.65 | 16.59 | 50.39 | -19.64 | 61.5% |
| POOLED_INDIA | day1 | B5 | 504 | 32.72 | 22.27 | 47.95 | -6.37 | 61.5% |
| POOLED_INDIA | day2 | B0 | 504 | 32.15 | 19.80 | 52.77 | -25.86 | n/a |
| POOLED_INDIA | day2 | B1 | 504 | 30.65 | 16.59 | 50.39 | -19.64 | 61.5% |
| POOLED_INDIA | day2 | B5 | 504 | 32.72 | 22.27 | 47.95 | -6.37 | 61.5% |
| POOLED_INDIA | close | B0 | 504 | 32.15 | 19.80 | 52.77 | -25.86 | n/a |
| POOLED_INDIA | close | B1 | 504 | 30.65 | 16.59 | 50.39 | -19.64 | 61.5% |
| POOLED_INDIA | close | B5 | 504 | 32.72 | 22.27 | 47.95 | -6.37 | 61.5% |

## 7. Year-by-Year Primary Results (`B0`, `B1`, `B3`, `B6` at `pre_open` and `close`, Strict PIT)

| Scope | Stage | Year (*partial) | Base | n | MAE | MedAE | Bias | Dir Acc | Worst 10% |
|---|---|---|---|---|---|---|---|---|---|
| IN_MAIN | close | 2022 | B0 | 24 | 12.88 | 7.26 | -10.02 | 0.0% | 48.3 |
| IN_MAIN | close | 2022 | B1 | 24 | 12.59 | 6.70 | -4.84 | 66.7% | 43.3 |
| IN_MAIN | close | 2022 | B3 | 24 | 13.53 | 8.63 | -1.38 | 66.7% | 41.6 |
| IN_MAIN | close | 2022 | B6 | 24 | 17.49 | 11.35 | -2.44 | 66.7% | 64.7 |
| IN_MAIN | close | 2023 | B0 | 53 | 30.97 | 20.17 | -29.18 | 0.0% | 95.8 |
| IN_MAIN | close | 2023 | B1 | 53 | 27.57 | 15.96 | -23.26 | 86.8% | 89.7 |
| IN_MAIN | close | 2023 | B3 | 53 | 27.53 | 18.52 | -13.64 | 86.8% | 83.8 |
| IN_MAIN | close | 2023 | B6 | 53 | 29.23 | 13.22 | +11.43 | 84.9% | 138.6 |
| IN_MAIN | close | 2024 | B0 | 86 | 32.32 | 18.11 | -30.06 | 0.0% | 121.9 |
| IN_MAIN | close | 2024 | B1 | 86 | 28.49 | 16.16 | -22.29 | 81.4% | 114.1 |
| IN_MAIN | close | 2024 | B3 | 86 | 29.41 | 21.64 | -11.78 | 81.4% | 102.8 |
| IN_MAIN | close | 2024 | B6 | 86 | 24.07 | 15.54 | -5.45 | 83.7% | 91.0 |
| IN_MAIN | close | 2025 | B0 | 92 | 14.75 | 10.08 | -10.48 | 0.0% | 47.0 |
| IN_MAIN | close | 2025 | B1 | 92 | 12.90 | 8.52 | -1.24 | 77.2% | 41.5 |
| IN_MAIN | close | 2025 | B3 | 92 | 13.82 | 8.99 | +0.61 | 77.2% | 42.3 |
| IN_MAIN | close | 2025 | B6 | 92 | 16.86 | 14.98 | +12.14 | 79.3% | 39.3 |
| IN_MAIN | close | 2026* | B0 | 86 | 20.51 | 11.37 | -15.46 | 0.0% | 71.2 |
| IN_MAIN | close | 2026* | B1 | 86 | 18.13 | 12.70 | -6.69 | 73.3% | 63.0 |
| IN_MAIN | close | 2026* | B3 | 86 | 18.59 | 13.52 | -4.04 | 67.4% | 59.2 |
| IN_MAIN | close | 2026* | B6 | 86 | 13.39 | 9.66 | -0.31 | 76.7% | 43.3 |
| IN_MAIN | pre_open | 2022 | B0 | 24 | 12.88 | 7.26 | -10.02 | 0.0% | 48.3 |
| IN_MAIN | pre_open | 2022 | B1 | 24 | 12.60 | 6.74 | -4.83 | 66.7% | 43.3 |
| IN_MAIN | pre_open | 2022 | B3 | 24 | 14.40 | 8.92 | -0.51 | 66.7% | 41.6 |
| IN_MAIN | pre_open | 2022 | B6 | 24 | 18.28 | 21.08 | +12.26 | 66.7% | 35.4 |
| IN_MAIN | pre_open | 2023 | B0 | 53 | 30.97 | 20.17 | -29.18 | 0.0% | 95.8 |
| IN_MAIN | pre_open | 2023 | B1 | 53 | 27.57 | 15.82 | -23.30 | 86.8% | 89.7 |
| IN_MAIN | pre_open | 2023 | B3 | 53 | 27.13 | 17.21 | -14.12 | 86.8% | 84.1 |
| IN_MAIN | pre_open | 2023 | B6 | 53 | 26.94 | 19.27 | -10.49 | 84.9% | 76.5 |
| IN_MAIN | pre_open | 2024 | B0 | 86 | 32.32 | 18.11 | -30.06 | 0.0% | 121.9 |
| IN_MAIN | pre_open | 2024 | B1 | 86 | 28.50 | 16.14 | -22.32 | 81.4% | 114.1 |
| IN_MAIN | pre_open | 2024 | B3 | 86 | 29.01 | 20.73 | -11.82 | 81.4% | 102.9 |
| IN_MAIN | pre_open | 2024 | B6 | 86 | 28.13 | 21.12 | -8.59 | 81.4% | 100.5 |
| IN_MAIN | pre_open | 2025 | B0 | 92 | 14.75 | 10.08 | -10.48 | 0.0% | 47.0 |
| IN_MAIN | pre_open | 2025 | B1 | 92 | 12.92 | 8.72 | -1.22 | 77.2% | 41.6 |
| IN_MAIN | pre_open | 2025 | B3 | 92 | 13.97 | 9.44 | +0.81 | 77.2% | 42.9 |
| IN_MAIN | pre_open | 2025 | B6 | 92 | 18.91 | 17.00 | +12.31 | 77.2% | 44.0 |
| IN_MAIN | pre_open | 2026* | B0 | 86 | 20.51 | 11.37 | -15.46 | 0.0% | 71.2 |
| IN_MAIN | pre_open | 2026* | B1 | 86 | 18.15 | 12.76 | -6.72 | 73.3% | 63.0 |
| IN_MAIN | pre_open | 2026* | B3 | 86 | 18.97 | 13.52 | -4.17 | 66.3% | 59.6 |
| IN_MAIN | pre_open | 2026* | B6 | 86 | 17.21 | 12.44 | -2.28 | 74.4% | 61.3 |
| IN_SME | close | 2022 | B0 | 97 | 37.27 | 21.90 | -32.76 | 0.0% | 123.3 |
| IN_SME | close | 2022 | B1 | 97 | 35.24 | 20.00 | -29.19 | 87.6% | 119.8 |
| IN_SME | close | 2022 | B3 | 97 | 32.93 | 23.24 | -14.06 | 87.6% | 107.4 |
| IN_SME | close | 2022 | B6 | 97 | 43210616353.67 | 18.84 | +43210616318.68 | 79.4% | 419142978439.8 |
| IN_SME | close | 2023 | B0 | 160 | 40.99 | 20.00 | -38.72 | 0.0% | 147.2 |
| IN_SME | close | 2023 | B1 | 160 | 37.93 | 18.88 | -34.12 | 89.4% | 142.5 |
| IN_SME | close | 2023 | B3 | 160 | 37.95 | 26.62 | -9.98 | 89.4% | 118.5 |
| IN_SME | close | 2023 | B6 | 160 | 30.66 | 18.66 | +1.44 | 81.2% | 119.2 |
| IN_SME | close | 2024 | B0 | 117 | 65.51 | 40.54 | -62.74 | 0.0% | 239.6 |
| IN_SME | close | 2024 | B1 | 117 | 60.92 | 35.13 | -56.76 | 90.6% | 234.0 |
| IN_SME | close | 2024 | B3 | 117 | 51.95 | 36.23 | -14.98 | 90.6% | 189.5 |
| IN_SME | close | 2024 | B6 | 117 | 54.40 | 35.60 | -31.43 | 90.6% | 218.1 |
| IN_SME | close | 2025 | B0 | 12 | 19.68 | 8.36 | -13.84 | 0.0% | 62.3 |
| IN_SME | close | 2025 | B1 | 12 | 17.87 | 15.00 | -6.77 | 75.0% | 55.2 |
| IN_SME | close | 2025 | B3 | 12 | 23.34 | 19.00 | +16.93 | 75.0% | 66.6 |
| IN_SME | close | 2025 | B6 | 12 | 31.00 | 33.87 | +21.72 | 75.0% | 55.3 |
| IN_SME | pre_open | 2022 | B0 | 97 | 37.27 | 21.90 | -32.76 | 0.0% | 123.3 |
| IN_SME | pre_open | 2022 | B1 | 97 | 35.25 | 20.00 | -29.21 | 87.6% | 119.8 |
| IN_SME | pre_open | 2022 | B3 | 97 | 33.55 | 23.41 | -15.29 | 87.6% | 108.1 |
| IN_SME | pre_open | 2022 | B6 | 97 | 33.36 | 22.42 | -8.83 | 86.6% | 105.1 |
| IN_SME | pre_open | 2023 | B0 | 160 | 40.99 | 20.00 | -38.72 | 0.0% | 147.2 |
| IN_SME | pre_open | 2023 | B1 | 160 | 37.93 | 18.91 | -34.13 | 89.4% | 142.5 |
| IN_SME | pre_open | 2023 | B3 | 160 | 37.42 | 26.20 | -7.31 | 89.4% | 115.9 |
| IN_SME | pre_open | 2023 | B6 | 160 | 32.14 | 22.42 | -6.62 | 88.1% | 104.1 |
| IN_SME | pre_open | 2024 | B0 | 117 | 65.51 | 40.54 | -62.74 | 0.0% | 239.6 |
| IN_SME | pre_open | 2024 | B1 | 117 | 60.94 | 35.26 | -56.79 | 90.6% | 234.0 |
| IN_SME | pre_open | 2024 | B3 | 117 | 54.38 | 40.77 | -15.43 | 90.6% | 197.1 |
| IN_SME | pre_open | 2024 | B6 | 117 | 50.92 | 35.94 | -25.83 | 90.6% | 204.3 |
| IN_SME | pre_open | 2025 | B0 | 12 | 19.68 | 8.36 | -13.84 | 0.0% | 62.3 |
| IN_SME | pre_open | 2025 | B1 | 12 | 17.87 | 14.99 | -6.76 | 75.0% | 55.2 |
| IN_SME | pre_open | 2025 | B3 | 12 | 28.56 | 23.99 | +22.32 | 75.0% | 79.5 |
| IN_SME | pre_open | 2025 | B6 | 12 | 23.78 | 21.28 | +13.21 | 75.0% | 52.8 |

## 8. Historical Regime Analysis (Primary `IN_MAIN` & `IN_SME` Strict PIT, 2022–2026)

| Scope | Stage | Dimension | Regime | Base | n | MAE | MedAE | Bias | MAE - B1 (95% week CI) |
|---|---|---|---|---|---|---|---|---|---|
| IN_MAIN | pre_open | market_direction | rising (idx_ret_20d > 0) | B0 | 218 | 23.97 | 13.77 | -20.13 | +2.73 [+1.64, +3.84] |
| IN_MAIN | pre_open | market_direction | rising (idx_ret_20d > 0) | B1 | 218 | 21.24 | 12.72 | -12.39 | +0.00 [+0.00, +0.00] |
| IN_MAIN | pre_open | market_direction | rising (idx_ret_20d > 0) | B3 | 218 | 21.98 | 14.94 | -7.56 | +0.74 [-0.46, +2.01] |
| IN_MAIN | pre_open | market_direction | rising (idx_ret_20d > 0) | B6 | 218 | 23.67 | 19.42 | +1.20 | +2.42 [+0.06, +4.62] |
| IN_MAIN | pre_open | market_direction | declining (idx_ret_20d <= 0) | B0 | 123 | 21.34 | 11.50 | -18.53 | +2.37 [+1.05, +3.66] |
| IN_MAIN | pre_open | market_direction | declining (idx_ret_20d <= 0) | B1 | 123 | 18.97 | 11.35 | -10.23 | +0.00 [+0.00, +0.00] |
| IN_MAIN | pre_open | market_direction | declining (idx_ret_20d <= 0) | B3 | 123 | 19.54 | 13.23 | -3.37 | +0.58 [-1.38, +2.50] |
| IN_MAIN | pre_open | market_direction | declining (idx_ret_20d <= 0) | B6 | 123 | 19.08 | 13.54 | -2.64 | +0.11 [-1.74, +1.95] |
| IN_MAIN | pre_open | volatility | high vol (> train median) | B0 | 95 | 25.91 | 13.88 | -22.19 | +2.89 [+0.84, +4.78] |
| IN_MAIN | pre_open | volatility | high vol (> train median) | B1 | 95 | 23.02 | 13.99 | -14.31 | +0.00 [+0.00, +0.00] |
| IN_MAIN | pre_open | volatility | high vol (> train median) | B3 | 95 | 24.05 | 15.69 | -9.29 | +1.03 [-1.69, +3.81] |
| IN_MAIN | pre_open | volatility | high vol (> train median) | B6 | 95 | 22.61 | 15.83 | -4.74 | -0.41 [-3.09, +2.16] |
| IN_MAIN | pre_open | volatility | low vol (<= train median) | B0 | 246 | 21.91 | 12.58 | -18.53 | +2.49 [+1.59, +3.41] |
| IN_MAIN | pre_open | volatility | low vol (<= train median) | B1 | 246 | 19.42 | 11.66 | -10.58 | +0.00 [+0.00, +0.00] |
| IN_MAIN | pre_open | volatility | low vol (<= train median) | B3 | 246 | 19.96 | 13.72 | -4.79 | +0.54 [-0.44, +1.62] |
| IN_MAIN | pre_open | volatility | low vol (<= train median) | B6 | 246 | 21.78 | 17.99 | +1.57 | +2.36 [+0.44, +4.38] |
| IN_MAIN | pre_open | issue_size | large (> train median) | B0 | 197 | 22.08 | 11.78 | -19.46 | +2.24 [+1.26, +3.27] |
| IN_MAIN | pre_open | issue_size | large (> train median) | B1 | 197 | 19.83 | 11.93 | -11.71 | +0.00 [+0.00, +0.00] |
| IN_MAIN | pre_open | issue_size | large (> train median) | B3 | 197 | 21.58 | 14.80 | -6.35 | +1.75 [+0.27, +3.21] |
| IN_MAIN | pre_open | issue_size | large (> train median) | B6 | 197 | 21.39 | 18.08 | -0.34 | +1.56 [-0.46, +3.53] |
| IN_MAIN | pre_open | issue_size | small (<= train median) | B0 | 142 | 23.75 | 14.12 | -19.08 | +3.15 [+1.78, +4.51] |
| IN_MAIN | pre_open | issue_size | small (<= train median) | B1 | 142 | 20.60 | 12.20 | -10.90 | +0.00 [+0.00, +0.00] |
| IN_MAIN | pre_open | issue_size | small (<= train median) | B3 | 142 | 19.86 | 12.72 | -5.06 | -0.74 [-2.14, +0.61] |
| IN_MAIN | pre_open | issue_size | small (<= train median) | B6 | 142 | 22.27 | 15.42 | +0.60 | +1.67 [-0.74, +4.18] |
| IN_MAIN | pre_open | period | earlier (2022-2024) | B0 | 163 | 29.02 | 15.94 | -26.83 | +3.16 [+2.13, +4.18] |
| IN_MAIN | pre_open | period | earlier (2022-2024) | B1 | 163 | 25.85 | 13.83 | -20.06 | +0.00 [+0.00, +0.00] |
| IN_MAIN | pre_open | period | earlier (2022-2024) | B3 | 163 | 26.25 | 17.21 | -10.91 | +0.40 [-1.46, +2.21] |
| IN_MAIN | pre_open | period | earlier (2022-2024) | B6 | 163 | 26.29 | 19.94 | -6.14 | +0.44 [-1.89, +2.61] |
| IN_MAIN | pre_open | period | recent (2025-2026 partial) | B0 | 178 | 17.54 | 11.04 | -12.89 | +2.09 [+0.74, +3.38] |
| IN_MAIN | pre_open | period | recent (2025-2026 partial) | B1 | 178 | 15.45 | 10.77 | -3.88 | +0.00 [+0.00, +0.00] |
| IN_MAIN | pre_open | period | recent (2025-2026 partial) | B3 | 178 | 16.38 | 11.97 | -1.60 | +0.94 [-0.22, +2.11] |
| IN_MAIN | pre_open | period | recent (2025-2026 partial) | B6 | 178 | 18.09 | 14.61 | +5.26 | +2.64 [+0.46, +4.77] |
| IN_MAIN | close | market_direction | rising (idx_ret_20d > 0) | B0 | 218 | 23.97 | 13.77 | -20.13 | +2.75 [+1.66, +3.85] |
| IN_MAIN | close | market_direction | rising (idx_ret_20d > 0) | B1 | 218 | 21.23 | 12.76 | -12.37 | +0.00 [+0.00, +0.00] |
| IN_MAIN | close | market_direction | rising (idx_ret_20d > 0) | B3 | 218 | 21.92 | 15.27 | -7.39 | +0.69 [-0.49, +2.04] |
| IN_MAIN | close | market_direction | rising (idx_ret_20d > 0) | B6 | 218 | 20.91 | 14.23 | +4.99 | -0.31 [-4.84, +5.28] |
| IN_MAIN | close | market_direction | declining (idx_ret_20d <= 0) | B0 | 123 | 21.34 | 11.50 | -18.53 | +2.38 [+1.06, +3.68] |
| IN_MAIN | close | market_direction | declining (idx_ret_20d <= 0) | B1 | 123 | 18.96 | 11.30 | -10.23 | +0.00 [+0.00, +0.00] |
| IN_MAIN | close | market_direction | declining (idx_ret_20d <= 0) | B3 | 123 | 19.56 | 13.19 | -3.66 | +0.60 [-1.32, +2.49] |
| IN_MAIN | close | market_direction | declining (idx_ret_20d <= 0) | B6 | 123 | 17.74 | 10.37 | +0.64 | -1.22 [-4.94, +2.68] |
| IN_MAIN | close | volatility | high vol (> train median) | B0 | 95 | 25.91 | 13.88 | -22.19 | +2.91 [+0.86, +4.81] |
| IN_MAIN | close | volatility | high vol (> train median) | B1 | 95 | 23.00 | 13.94 | -14.28 | +0.00 [+0.00, +0.00] |
| IN_MAIN | close | volatility | high vol (> train median) | B3 | 95 | 24.09 | 15.05 | -9.11 | +1.09 [-1.48, +3.83] |
| IN_MAIN | close | volatility | high vol (> train median) | B6 | 95 | 20.47 | 12.61 | -3.77 | -2.53 [-6.48, +1.96] |
| IN_MAIN | close | volatility | low vol (<= train median) | B0 | 246 | 21.91 | 12.58 | -18.53 | +2.50 [+1.59, +3.42] |
| IN_MAIN | close | volatility | low vol (<= train median) | B1 | 246 | 19.41 | 11.69 | -10.56 | +0.00 [+0.00, +0.00] |
| IN_MAIN | close | volatility | low vol (<= train median) | B3 | 246 | 19.90 | 13.33 | -4.86 | +0.49 [-0.50, +1.53] |
| IN_MAIN | close | volatility | low vol (<= train median) | B6 | 246 | 19.50 | 12.85 | +6.20 | +0.09 [-3.93, +5.34] |
| IN_MAIN | close | issue_size | large (> train median) | B0 | 197 | 22.08 | 11.78 | -19.46 | +2.24 [+1.26, +3.27] |
| IN_MAIN | close | issue_size | large (> train median) | B1 | 197 | 19.83 | 11.93 | -11.69 | +0.00 [+0.00, +0.00] |
| IN_MAIN | close | issue_size | large (> train median) | B3 | 197 | 21.37 | 15.67 | -6.34 | +1.54 [-0.02, +3.06] |
| IN_MAIN | close | issue_size | large (> train median) | B6 | 197 | 15.81 | 12.12 | +0.34 | -4.03 [-7.02, -1.01] |
| IN_MAIN | close | issue_size | small (<= train median) | B0 | 142 | 23.75 | 14.12 | -19.08 | +3.18 [+1.81, +4.54] |
| IN_MAIN | close | issue_size | small (<= train median) | B1 | 142 | 20.57 | 12.21 | -10.88 | +0.00 [+0.00, +0.00] |
| IN_MAIN | close | issue_size | small (<= train median) | B3 | 142 | 20.10 | 12.69 | -5.08 | -0.47 [-1.73, +0.81] |
| IN_MAIN | close | issue_size | small (<= train median) | B6 | 142 | 25.07 | 15.54 | +8.11 | +4.51 [-1.34, +12.54] |
| IN_MAIN | close | period | earlier (2022-2024) | B0 | 163 | 29.02 | 15.94 | -26.83 | +3.17 [+2.12, +4.20] |
| IN_MAIN | close | period | earlier (2022-2024) | B1 | 163 | 25.85 | 13.83 | -20.04 | +0.00 [+0.00, +0.00] |
| IN_MAIN | close | period | earlier (2022-2024) | B3 | 163 | 26.46 | 17.70 | -10.85 | +0.61 [-1.20, +2.31] |
| IN_MAIN | close | period | earlier (2022-2024) | B6 | 163 | 24.78 | 13.22 | +0.48 | -1.07 [-6.85, +6.15] |
| IN_MAIN | close | period | recent (2025-2026 partial) | B0 | 178 | 17.54 | 11.04 | -12.89 | +2.11 [+0.76, +3.40] |
| IN_MAIN | close | period | recent (2025-2026 partial) | B1 | 178 | 15.43 | 10.77 | -3.87 | +0.00 [+0.00, +0.00] |
| IN_MAIN | close | period | recent (2025-2026 partial) | B3 | 178 | 16.12 | 11.39 | -1.64 | +0.70 [-0.39, +1.83] |
| IN_MAIN | close | period | recent (2025-2026 partial) | B6 | 178 | 15.18 | 12.36 | +6.12 | -0.24 [-2.97, +2.35] |
| IN_MAIN | close | demand | high sub (> train median) | B0 | 149 | 31.36 | 20.37 | -30.06 | +5.62 [+4.66, +6.42] |
| IN_MAIN | close | demand | high sub (> train median) | B1 | 149 | 25.75 | 14.41 | -22.18 | +0.00 [+0.00, +0.00] |
| IN_MAIN | close | demand | high sub (> train median) | B3 | 149 | 24.07 | 13.92 | -15.99 | -1.68 [-2.97, -0.31] |
| IN_MAIN | close | demand | high sub (> train median) | B6 | 149 | 26.06 | 17.48 | +8.20 | +0.31 [-6.22, +9.04] |
| IN_MAIN | close | demand | low sub (<= train median) | B0 | 69 | 7.12 | 6.29 | +0.56 | -2.89 [-4.66, -1.13] |
| IN_MAIN | close | demand | low sub (<= train median) | B1 | 69 | 10.01 | 8.49 | +8.79 | +0.00 [+0.00, +0.00] |
| IN_MAIN | close | demand | low sub (<= train median) | B3 | 69 | 13.89 | 12.96 | +11.59 | +3.88 [+1.82, +6.11] |
| IN_MAIN | close | demand | low sub (<= train median) | B6 | 69 | 8.80 | 7.23 | -1.50 | -1.21 [-3.73, +1.05] |
| IN_MAIN | close | demand | missing sub_total | B0 | 123 | 21.84 | 11.76 | -18.10 | +2.06 [+0.62, +3.46] |
| IN_MAIN | close | demand | missing sub_total | B1 | 123 | 19.77 | 13.76 | -10.22 | +0.00 [+0.00, +0.00] |
| IN_MAIN | close | demand | missing sub_total | B3 | 123 | 21.45 | 15.05 | -3.88 | +1.67 [-0.34, +3.85] |
| IN_MAIN | close | demand | missing sub_total | B6 | 123 | 18.30 | 13.56 | +0.40 | -1.48 [-4.68, +1.75] |
| IN_SME | pre_open | market_direction | rising (idx_ret_20d > 0) | B0 | 234 | 52.07 | 33.24 | -49.17 | +3.48 [+2.92, +4.01] |
| IN_SME | pre_open | market_direction | rising (idx_ret_20d > 0) | B1 | 234 | 48.59 | 30.15 | -44.23 | +0.00 [+0.00, +0.00] |
| IN_SME | pre_open | market_direction | rising (idx_ret_20d > 0) | B3 | 234 | 46.68 | 35.06 | -11.49 | -1.91 [-6.75, +2.93] |
| IN_SME | pre_open | market_direction | rising (idx_ret_20d > 0) | B6 | 234 | 40.88 | 29.31 | -13.79 | -7.71 [-11.81, -3.37] |
| IN_SME | pre_open | market_direction | declining (idx_ret_20d <= 0) | B0 | 152 | 38.74 | 18.30 | -35.35 | +2.80 [+2.24, +3.38] |
| IN_SME | pre_open | market_direction | declining (idx_ret_20d <= 0) | B1 | 152 | 35.94 | 14.95 | -30.72 | +0.00 [+0.00, +0.00] |
| IN_SME | pre_open | market_direction | declining (idx_ret_20d <= 0) | B3 | 152 | 33.05 | 21.88 | -9.88 | -2.89 [-7.42, +1.09] |
| IN_SME | pre_open | market_direction | declining (idx_ret_20d <= 0) | B6 | 152 | 33.27 | 21.21 | -10.21 | -2.67 [-6.94, +1.20] |
| IN_SME | pre_open | volatility | high vol (> train median) | B0 | 211 | 45.10 | 24.55 | -42.01 | +3.03 [+2.45, +3.60] |
| IN_SME | pre_open | volatility | high vol (> train median) | B1 | 211 | 42.07 | 21.21 | -37.31 | +0.00 [+0.00, +0.00] |
| IN_SME | pre_open | volatility | high vol (> train median) | B3 | 211 | 39.87 | 25.85 | -13.09 | -2.20 [-5.45, +0.97] |
| IN_SME | pre_open | volatility | high vol (> train median) | B6 | 211 | 36.38 | 22.23 | -15.38 | -5.69 [-9.32, -2.23] |
| IN_SME | pre_open | volatility | low vol (<= train median) | B0 | 175 | 48.91 | 30.43 | -45.80 | +3.44 [+2.80, +4.02] |
| IN_SME | pre_open | volatility | low vol (<= train median) | B1 | 175 | 45.47 | 26.42 | -40.83 | +0.00 [+0.00, +0.00] |
| IN_SME | pre_open | volatility | low vol (<= train median) | B3 | 175 | 43.05 | 31.59 | -8.16 | -2.42 [-8.37, +3.56] |
| IN_SME | pre_open | volatility | low vol (<= train median) | B6 | 175 | 39.69 | 29.43 | -8.76 | -5.77 [-10.86, -0.77] |
| IN_SME | pre_open | issue_size | large (> train median) | B0 | 320 | 46.02 | 24.77 | -42.86 | +3.31 [+2.83, +3.76] |
| IN_SME | pre_open | issue_size | large (> train median) | B1 | 320 | 42.71 | 23.29 | -37.90 | +0.00 [+0.00, +0.00] |
| IN_SME | pre_open | issue_size | large (> train median) | B3 | 320 | 40.95 | 29.12 | -7.75 | -1.76 [-5.29, +1.78] |
| IN_SME | pre_open | issue_size | large (> train median) | B6 | 320 | 37.72 | 25.84 | -9.98 | -4.99 [-8.16, -1.56] |
| IN_SME | pre_open | issue_size | small (<= train median) | B0 | 66 | 50.71 | 30.39 | -47.95 | +2.75 [+1.99, +3.42] |
| IN_SME | pre_open | issue_size | small (<= train median) | B1 | 66 | 47.96 | 26.83 | -43.81 | +0.00 [+0.00, +0.00] |
| IN_SME | pre_open | issue_size | small (<= train median) | B3 | 66 | 43.07 | 24.36 | -25.91 | -4.89 [-10.46, +0.77] |
| IN_SME | pre_open | issue_size | small (<= train median) | B6 | 66 | 38.67 | 22.84 | -24.04 | -9.29 [-14.58, -3.90] |
| IN_SME | pre_open | period | earlier (2022-2024) | B0 | 374 | 47.69 | 27.09 | -44.69 | +3.26 [+2.87, +3.65] |
| IN_SME | pre_open | period | earlier (2022-2024) | B1 | 374 | 44.43 | 24.76 | -39.94 | +0.00 [+0.00, +0.00] |
| IN_SME | pre_open | period | earlier (2022-2024) | B3 | 374 | 41.72 | 28.25 | -11.92 | -2.71 [-5.98, +0.47] |
| IN_SME | pre_open | period | earlier (2022-2024) | B6 | 374 | 38.34 | 26.00 | -13.20 | -6.10 [-9.18, -3.03] |
| IN_SME | pre_open | period | recent (2025-2026 partial) | B0 | 12 | 19.68 | 8.36 | -13.84 | insufficient sample/weeks |
| IN_SME | pre_open | period | recent (2025-2026 partial) | B1 | 12 | 17.87 | 14.99 | -6.76 | insufficient sample/weeks |
| IN_SME | pre_open | period | recent (2025-2026 partial) | B3 | 12 | 28.56 | 23.99 | +22.32 | insufficient sample/weeks |
| IN_SME | pre_open | period | recent (2025-2026 partial) | B6 | 12 | 23.78 | 21.28 | +13.21 | insufficient sample/weeks |
| IN_SME | close | market_direction | rising (idx_ret_20d > 0) | B0 | 234 | 52.07 | 33.24 | -49.17 | +3.50 [+2.93, +4.03] |
| IN_SME | close | market_direction | rising (idx_ret_20d > 0) | B1 | 234 | 48.58 | 30.15 | -44.20 | +0.00 [+0.00, +0.00] |
| IN_SME | close | market_direction | rising (idx_ret_20d > 0) | B3 | 234 | 45.40 | 31.66 | -13.48 | -3.18 [-7.93, +1.36] |
| IN_SME | close | market_direction | rising (idx_ret_20d > 0) | B6 | 234 | 17912093131.34 | 28.20 | +17912093080.47 | +17912093082.76 [-10.14, +59877568322.02] |
| IN_SME | close | market_direction | declining (idx_ret_20d <= 0) | B0 | 152 | 38.74 | 18.30 | -35.35 | +2.81 [+2.25, +3.39] |
| IN_SME | close | market_direction | declining (idx_ret_20d <= 0) | B1 | 152 | 35.93 | 14.95 | -30.72 | +0.00 [+0.00, +0.00] |
| IN_SME | close | market_direction | declining (idx_ret_20d <= 0) | B3 | 152 | 32.90 | 23.33 | -8.92 | -3.03 [-8.15, +1.36] |
| IN_SME | close | market_direction | declining (idx_ret_20d <= 0) | B6 | 152 | 34.30 | 19.89 | -7.26 | -1.63 [-7.46, +4.25] |
| IN_SME | close | volatility | high vol (> train median) | B0 | 211 | 45.10 | 24.55 | -42.01 | +3.04 [+2.46, +3.61] |
| IN_SME | close | volatility | high vol (> train median) | B1 | 211 | 42.06 | 21.21 | -37.30 | +0.00 [+0.00, +0.00] |
| IN_SME | close | volatility | high vol (> train median) | B3 | 211 | 38.48 | 24.73 | -13.12 | -3.58 [-7.39, -0.16] |
| IN_SME | close | volatility | high vol (> train median) | B6 | 211 | 19864596158.96 | 21.87 | +19864596109.82 | +19864596116.91 [-8.78, +63828879918.38] |
| IN_SME | close | volatility | low vol (<= train median) | B0 | 175 | 48.91 | 30.43 | -45.80 | +3.45 [+2.81, +4.04] |
| IN_SME | close | volatility | low vol (<= train median) | B1 | 175 | 45.45 | 26.42 | -40.81 | +0.00 [+0.00, +0.00] |
| IN_SME | close | volatility | low vol (<= train median) | B3 | 175 | 42.89 | 30.69 | -9.95 | -2.57 [-8.27, +3.04] |
| IN_SME | close | volatility | low vol (<= train median) | B6 | 175 | 48.04 | 29.33 | +3.17 | +2.58 [-10.92, +24.30] |
| IN_SME | close | issue_size | large (> train median) | B0 | 319 | 46.13 | 25.00 | -42.96 | +3.32 [+2.84, +3.77] |
| IN_SME | close | issue_size | large (> train median) | B1 | 319 | 42.81 | 24.08 | -37.98 | +0.00 [+0.00, +0.00] |
| IN_SME | close | issue_size | large (> train median) | B3 | 319 | 40.39 | 28.62 | -8.82 | -2.42 [-6.04, +1.11] |
| IN_SME | close | issue_size | large (> train median) | B6 | 319 | 13139278351.01 | 25.71 | +13139278304.10 | +13139278308.19 [-7.47, +42769691645.80] |
| IN_SME | close | issue_size | small (<= train median) | B0 | 67 | 50.11 | 29.63 | -47.39 | +2.78 [+2.01, +3.46] |
| IN_SME | close | issue_size | small (<= train median) | B1 | 67 | 47.33 | 26.15 | -43.24 | +0.00 [+0.00, +0.00] |
| IN_SME | close | issue_size | small (<= train median) | B3 | 67 | 40.88 | 23.43 | -25.34 | -6.45 [-11.99, -0.63] |
| IN_SME | close | issue_size | small (<= train median) | B6 | 67 | 59.34 | 18.88 | +10.73 | +12.01 [-15.94, +67.15] |
| IN_SME | close | period | earlier (2022-2024) | B0 | 374 | 47.69 | 27.09 | -44.69 | +3.27 [+2.88, +3.66] |
| IN_SME | close | period | earlier (2022-2024) | B1 | 374 | 44.42 | 24.76 | -39.92 | +0.00 [+0.00, +0.00] |
| IN_SME | close | period | earlier (2022-2024) | B3 | 374 | 41.03 | 27.73 | -12.60 | -3.40 [-6.82, -0.14] |
| IN_SME | close | period | earlier (2022-2024) | B6 | 374 | 11207031544.32 | 24.10 | +11207031495.90 | +11207031499.90 [-7.96, +36032070687.38] |
| IN_SME | close | period | recent (2025-2026 partial) | B0 | 12 | 19.68 | 8.36 | -13.84 | insufficient sample/weeks |
| IN_SME | close | period | recent (2025-2026 partial) | B1 | 12 | 17.87 | 15.00 | -6.77 | insufficient sample/weeks |
| IN_SME | close | period | recent (2025-2026 partial) | B3 | 12 | 23.34 | 19.00 | +16.93 | insufficient sample/weeks |
| IN_SME | close | period | recent (2025-2026 partial) | B6 | 12 | 31.00 | 33.87 | +21.72 | insufficient sample/weeks |
| IN_SME | close | demand | high sub (> train median) | B0 | 227 | 44.18 | 29.63 | -42.38 | +3.12 [+2.72, +3.51] |
| IN_SME | close | demand | high sub (> train median) | B1 | 227 | 41.06 | 26.13 | -38.11 | +0.00 [+0.00, +0.00] |
| IN_SME | close | demand | high sub (> train median) | B3 | 227 | 38.03 | 26.45 | -16.04 | -3.03 [-6.47, +0.64] |
| IN_SME | close | demand | high sub (> train median) | B6 | 227 | 18464448417.98 | 21.87 | +18464448383.18 | +18464448376.92 [-9.63, +58758361421.93] |
| IN_SME | close | demand | low sub (<= train median) | B0 | 35 | 8.72 | 4.17 | +2.46 | +0.07 [-0.99, +1.02] |
| IN_SME | close | demand | low sub (<= train median) | B1 | 35 | 8.66 | 2.06 | +6.40 | +0.00 [+0.00, +0.00] |
| IN_SME | close | demand | low sub (<= train median) | B3 | 35 | 22.36 | 17.11 | +21.13 | +13.70 [+6.94, +20.45] |
| IN_SME | close | demand | low sub (<= train median) | B6 | 35 | 11.85 | 8.39 | +3.22 | +3.19 [+0.22, +6.14] |
| IN_SME | close | demand | missing sub_total | B0 | 124 | 62.42 | 38.37 | -59.24 | +4.30 [+3.40, +5.07] |
| IN_SME | close | demand | missing sub_total | B1 | 124 | 58.11 | 33.98 | -53.11 | +0.00 [+0.00, +0.00] |
| IN_SME | close | demand | missing sub_total | B3 | 124 | 50.07 | 34.66 | -12.98 | -8.04 [-15.21, -0.42] |
| IN_SME | close | demand | missing sub_total | B6 | 124 | 53.64 | 35.70 | -27.17 | -4.47 [-9.96, +1.41] |

## 9. Ridge Regression `IN_SME` `close` Instability Investigation

- **Observed strict PIT `IN_SME` `close` `B6` stats (`n=386`):** `MAE = 10858626419.55`, `RMSE = 213338158777.52`, `MedAE = 25.25`, `n(pred > 500%) = 2` (`max_pred = 4191429781943.50%`). Excluding those `2` tail extrapolations drops `MAE` to `37.76` and `RMSE` to `61.47` (reported diagnostically only — no arbitrary clipping or evaluation-year tuning applied).
- **Root Cause 1 — Post-imputation variance collapse on ultra-sparse `_d1`/`_d2`/`_close` deltas & ratios:** Features such as `ratio_retail_qib_d2` / `ratio_nii_qib_d2` (in `2022` `IN_SME:816`: `+1,165` and `+1,033` post-scaling standard deviations) and `delta_sub_qib_d1_d2` (`7/834` non-null before `2023`: `+144` to `+167` sigma) are median-imputed across `96–99%` of training rows before `StandardScaler`, collapsing training `std` and turning genuine OOD readings into thousand-sigma standardized inputs.
- **Root Cause 2 — Unbounded heavy-tailed raw deltas/ratios + exponential `from_model_scale` (`100*(exp(z)-1)`) inversion:** Raw difference/ratio features (`delta_sub_retail_d2_close=640.2` in `2022` `IN_SME:345` vs training max `261.4`; `IN_SME:816` `ratio_retail_qib_d2` / `ratio_nii_qib_d2`) push linear `z_hat` far above training bounds (`z_tr_max = 1.466`), which exponentiates via `100*(exp(z)-1)` (`z_hat=2.9` -> `+1,667%`, `z_hat=24.5` -> `+4.19e12%`). Rare one-hot categories were NOT the driver of the top extreme errors.
- **Implication for Task 07B:** Avoid unclipped linear L2 extrapolation across heavily imputed, skewed `delta_sub_*` features in `IN_SME`; test rank/quantile-invariant tree ensembles (`LightGBM`, `Random Forest`, `Extra Trees`, `CatBoost`, `XGBoost`) and robust/winsorized fold-internal preprocessing.

| Year | IPO ID | True y (%) | Ridge pred (%) | Abs error (pp) |
|---|---|---|---|---|
| 2022 | IN_SME:816 | 71.43 | 4191429781943.5 | 4191429781872.07 |
| 2022 | IN_SME:345 | 90.0 | 1667.41 | 1577.41 |
| 2024 | IN_SME:20240514:Winsol Engineers L... | 386.67 | 25.86 | 360.81 |
| 2023 | IN_SME:872 | 151.1 | 483.56 | 332.46 |
| 2024 | IN_SME:20240123:Maxposure Ltd | 339.39 | 8.03 | 331.37 |

## 10. Insufficient-History Fallback Accounting & Computational Cost

| Scope | Stage | Base | Active predictions | Fallback (missing cutoff) | Fallback (insufficient hist) |
|---|---|---|---|---|---|
| IN_MAIN | close | B2 | 341 | 0 | 0 |
| IN_MAIN | close | B3 | 341 | 0 | 0 |
| IN_MAIN | close | B4 | 341 | 0 | 0 |
| IN_MAIN | close | B6 | 341 | 0 | 0 |
| IN_MAIN | day1 | B2 | 341 | 0 | 0 |
| IN_MAIN | day1 | B3 | 341 | 0 | 0 |
| IN_MAIN | day1 | B4 | 341 | 0 | 0 |
| IN_MAIN | day1 | B6 | 341 | 0 | 0 |
| IN_MAIN | day2 | B2 | 341 | 0 | 0 |
| IN_MAIN | day2 | B3 | 341 | 0 | 0 |
| IN_MAIN | day2 | B4 | 341 | 0 | 0 |
| IN_MAIN | day2 | B6 | 341 | 0 | 0 |
| IN_MAIN | pre_open | B2 | 341 | 0 | 0 |
| IN_MAIN | pre_open | B3 | 341 | 0 | 0 |
| IN_MAIN | pre_open | B4 | 341 | 0 | 0 |
| IN_MAIN | pre_open | B6 | 341 | 0 | 0 |
| IN_SME | close | B2 | 386 | 0 | 0 |
| IN_SME | close | B3 | 386 | 0 | 0 |
| IN_SME | close | B4 | 386 | 0 | 0 |
| IN_SME | close | B6 | 386 | 0 | 0 |
| IN_SME | day1 | B2 | 386 | 0 | 0 |
| IN_SME | day1 | B3 | 386 | 0 | 0 |
| IN_SME | day1 | B4 | 386 | 0 | 0 |
| IN_SME | day1 | B6 | 386 | 0 | 0 |
| IN_SME | day2 | B2 | 386 | 0 | 0 |
| IN_SME | day2 | B3 | 386 | 0 | 0 |
| IN_SME | day2 | B4 | 386 | 0 | 0 |
| IN_SME | day2 | B6 | 386 | 0 | 0 |
| IN_SME | pre_open | B2 | 386 | 0 | 0 |
| IN_SME | pre_open | B3 | 386 | 0 | 0 |
| IN_SME | pre_open | B4 | 386 | 0 | 0 |
| IN_SME | pre_open | B6 | 386 | 0 | 0 |
| POOLED_INDIA | close | B2 | 727 | 0 | 0 |
| POOLED_INDIA | close | B3 | 727 | 0 | 0 |
| POOLED_INDIA | close | B4 | 727 | 0 | 0 |
| POOLED_INDIA | close | B6 | 727 | 0 | 0 |
| POOLED_INDIA | day1 | B2 | 727 | 0 | 0 |
| POOLED_INDIA | day1 | B3 | 727 | 0 | 0 |
| POOLED_INDIA | day1 | B4 | 727 | 0 | 0 |
| POOLED_INDIA | day1 | B6 | 727 | 0 | 0 |
| POOLED_INDIA | day2 | B2 | 727 | 0 | 0 |
| POOLED_INDIA | day2 | B3 | 727 | 0 | 0 |
| POOLED_INDIA | day2 | B4 | 727 | 0 | 0 |
| POOLED_INDIA | day2 | B6 | 727 | 0 | 0 |
| POOLED_INDIA | pre_open | B2 | 727 | 0 | 0 |
| POOLED_INDIA | pre_open | B3 | 727 | 0 | 0 |
| POOLED_INDIA | pre_open | B4 | 727 | 0 | 0 |
| POOLED_INDIA | pre_open | B6 | 727 | 0 | 0 |

- **Observed Task 07A.1 strict PIT runtime:** `116.24s` across `15` `(scope, year)` blocks (`mean fold 5.761s`, `max 9.276s` on `12`-CPU local machine; superseded Task 07A was `14.94s`).
- **Estimated Task 07B local CPU budget:** comparing 8–9 model families across 2 primary segments x chronological cutoff-month/year folds x 4 stages at bounded/default settings is estimated at ~`3–10 minutes` total on local CPU.
