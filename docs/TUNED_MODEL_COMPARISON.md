# Tuned Live-Compatible Model Comparison Report (Task 07C)

Generated `2026-12-12T18:52:18Z` | Commit `5ee4fa1ab4e7` (`src_sha256=9438b84ff06e949a`) | Dataset `cf5d68dc` | Features `F6_live_compatible` (`83` closing features, CPU-only).

> [!NOTE]
> Re-evaluated strictly on `F6_live_compatible` (removing `sector`, `idx_ret_issue_window`, `log_issue_size_usd_m`) across identical strict-PIT populations (`IN_MAIN n=341`, `IN_SME n=386`). `pre_listing (reused close)` explicitly reuses closing predictions and is never represented as a newly trained pre-listing model.

- **Rerun command:** `.venv/bin/python -m ipo_radar.model.tune_07c`

## 1. Live-Compatible Feature Parity Audit

- **Full `F6` close features:** `86` -> **Live-compatible `F6_live_compatible`:** `83`
- **Live `live_to_row` computable count (with snapshots):** `83 / 83` (missing when complete: `[]`)
- **Replay `replay_to_row` computable count (with snapshots):** `83 / 83`
- **Excluded from `F6` for live parity:** `{"sector": "Absent (NaN) in live NSE/Chittorgarh feeds and 0% in 2025-2026 historical India rows.", "idx_ret_issue_window": "Unavailable (NaN) during live closing afternoon prior to market EOD settlement.", "log_issue_size_usd_m": "US-only USD issue size (0.0% historical and live coverage in India)."}`
- **Important live caveat:** Prior to proactive `live/snapshots.py` Day 1/Day 2 collection, live feeds without embedded historical daily tables (`chittorgarh` intraday-only or `nse` active-only) leave `_d1`/`_d2` and day-wise velocity features `NaN` cleanly (never fabricated or backfilled).

## 2. Live-Compatible Close-Stage Leaderboard (`seed=11`, Tuned vs Untuned vs Reference Baselines)

### Baseline Anchors (`close` Stage)

| Scope | Baseline | n | MAE | MedAE | RMSE | Bias | Dir Acc | Worst 10% |
|---|---|---|---|---|---|---|---|---|
| IN_MAIN | B1 | 341 | 20.41 | 12.14 | 31.95 | -11.60 | 78.0% | 79.4 |
| IN_MAIN | B2 | 341 | 20.36 | 14.66 | 29.92 | -5.35 | 77.1% | 70.2 |
| IN_SME | B1 | 386 | 43.60 | 24.60 | 69.71 | -38.89 | 88.9% | 167.4 |
| IN_SME | B2 | 386 | 38.35 | 24.86 | 58.95 | -10.97 | 88.1% | 138.9 |

### IN_MAIN (`close`, `ref=B1`, `pre_listing` explicitly reuses `close`)

| Variant | Model | n | Cov% (Fail) | MAE | MedAE | RMSE | Bias | Dir / BalAcc | Worst 10% / Max|e| | MAE - B1 (95% CI) | Rel Imp% | p_holm | Time / MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| untuned | lgbm | 341 | 100.0% (0) | 15.82 | 10.70 | 24.01 | -1.73 | 80.6% / 61.3% | 56.1 / 165.6 | -4.59 [-6.42, -2.84] | +22.5% | 0.0020 | 5.55s / 712.6MB |
| untuned | catboost | 341 | 100.0% (0) | 15.87 | 10.20 | 24.37 | -1.79 | 79.2% / 58.9% | 57.2 / 167.3 | -4.54 [-6.43, -2.71] | +22.3% | 0.0020 | 31.93s / 986.1MB |
| tuned | lgbm | 341 | 100.0% (0) | 16.27 | 10.75 | 24.48 | -1.24 | 79.2% / 60.8% | 57.2 / 161.2 | -4.14 [-6.09, -2.25] | +20.3% | 0.0020 | 3.03s / 1236.6MB |
| untuned | extra_trees | 341 | 100.0% (0) | 16.68 | 11.58 | 24.60 | +3.68 | 78.9% / 61.6% | 56.6 / 163.2 | -3.73 [-6.14, -1.37] | +18.3% | 0.0020 | 18.75s / 986.4MB |

### IN_SME (`close`, `ref=B2`, `pre_listing` explicitly reuses `close`)

| Variant | Model | n | Cov% (Fail) | MAE | MedAE | RMSE | Bias | Dir / BalAcc | Worst 10% / Max|e| | MAE - B2 (95% CI) | Rel Imp% | p_holm | Time / MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| untuned | catboost | 386 | 100.0% (0) | 33.27 | 19.88 | 55.16 | -13.16 | 86.0% / 48.4% | 133.0 / 366.5 | -5.09 [-7.83, -2.00] | +13.3% | 0.0020 | 21.59s / 986.5MB |
| untuned | extra_trees | 386 | 100.0% (0) | 33.31 | 21.11 | 53.88 | -1.62 | 87.8% / 50.4% | 127.0 / 358.5 | -5.04 [-8.10, -1.79] | +13.1% | 0.0030 | 24.37s / 986.5MB |
| tuned | catboost | 386 | 100.0% (0) | 34.20 | 20.86 | 57.12 | -17.26 | 87.8% / 50.4% | 139.1 / 369.5 | -4.16 [-7.05, -0.98] | +10.8% | 0.0030 | 8.49s / 1245.0MB |
| untuned | lgbm | 386 | 100.0% (0) | 34.53 | 21.30 | 57.34 | -17.02 | 87.8% / 49.4% | 138.6 / 368.9 | -3.82 [-6.52, -0.78] | +10.0% | 0.0030 | 4.67s / 986.5MB |

## 3. Promotion Comparisons (`Tuned Primary` vs All 4 Required Comparators, `seed=11`)

| Scope | Tuned Model | Comparator | n | Tuned MAE | Anchor MAE | Diff (95% Week CI) | Rel Imp% | p_raw | p_holm |
|---|---|---|---|---|---|---|---|---|---|
| IN_MAIN | lgbm | B1 (expanding median) | 341 | 16.27 | 20.41 | -4.14 [-6.09, -2.25] | +20.31% | 0.0010 | 0.0060 |
| IN_MAIN | lgbm | B2 (rolling-10 median) | 341 | 16.27 | 20.36 | -4.09 [-5.87, -2.35] | +20.11% | 0.0005 | 0.0040 |
| IN_MAIN | lgbm | Untuned lgbm (live) | 341 | 16.27 | 15.82 | +0.45 [+0.06, +0.87] | -2.83% | 0.9815 | 1.0000 |
| IN_MAIN | lgbm | Strongest untuned challenger (catboost) | 341 | 16.27 | 15.87 | +0.40 [-0.14, +0.97] | -2.51% | 0.9125 | 1.0000 |
| IN_SME | catboost | B1 (expanding median) | 386 | 34.20 | 43.60 | -9.40 [-12.05, -6.64] | +21.56% | 0.0005 | 0.0040 |
| IN_SME | catboost | B2 (rolling-10 median) | 386 | 34.20 | 38.35 | -4.16 [-7.05, -0.98] | +10.84% | 0.0010 | 0.0060 |
| IN_SME | catboost | Untuned catboost (live) | 386 | 34.20 | 33.27 | +0.93 [-0.22, +2.03] | -2.80% | 0.9480 | 1.0000 |
| IN_SME | catboost | Strongest untuned challenger (extra_trees) | 386 | 34.20 | 33.31 | +0.88 [-1.64, +3.31] | -2.65% | 0.7626 | 1.0000 |

## 4. Five-Seed Stability (`seeds=[7, 8, 9, 10, 11]`, Live-Compatible `close` Stage)

| Scope | Variant | Model | Seeds | Mean MAE | Std MAE | Min..Max MAE | Mean RMSE | Mean Rel Imp% | Mean Runtime | Max RSS MB |
|---|---|---|---|---|---|---|---|---|---|---|
| IN_MAIN | untuned | lgbm | 5 | 15.928 | 0.095 | 15.82..16.06 | 24.15 | +22.0% | 5.17s | 712.6 |
| IN_MAIN | untuned | catboost | 5 | 15.987 | 0.184 | 15.87..16.30 | 24.41 | +21.7% | 35.94s | 986.1 |
| IN_MAIN | tuned | lgbm | 5 | 16.162 | 0.145 | 15.95..16.29 | 24.50 | +20.8% | 3.53s | 1236.6 |
| IN_MAIN | untuned | extra_trees | 5 | 16.724 | 0.054 | 16.68..16.81 | 24.53 | +18.1% | 19.12s | 986.4 |
| IN_SME | untuned | catboost | 5 | 33.109 | 0.205 | 32.78..33.27 | 54.91 | +13.7% | 22.37s | 986.5 |
| IN_SME | untuned | extra_trees | 5 | 33.379 | 0.124 | 33.30..33.60 | 53.85 | +13.0% | 23.28s | 986.5 |
| IN_SME | tuned | catboost | 5 | 33.872 | 0.227 | 33.59..34.20 | 56.63 | +11.7% | 8.54s | 1245.0 |
| IN_SME | untuned | lgbm | 5 | 34.361 | 0.127 | 34.25..34.53 | 57.06 | +10.4% | 3.80s | 986.5 |

## 5. Per-Year Comparison: Tuned Primary vs Untuned Live-Compatible Equivalent (`seed=11`)

| Scope | Model | Year (*partial) | n | Ref MAE | Untuned MAE | Tuned MAE | Tuned - Untuned | Tuned Rel vs Ref% |
|---|---|---|---|---|---|---|---|---|
| IN_MAIN | lgbm | 2022 | 24 | 12.59 | 7.73 | 8.16 | +0.42 | +35.2% |
| IN_MAIN | lgbm | 2023 | 53 | 27.57 | 17.83 | 18.79 | +0.96 | +31.9% |
| IN_MAIN | lgbm | 2024 | 86 | 28.49 | 22.80 | 22.96 | +0.16 | +19.4% |
| IN_MAIN | lgbm | 2025 | 92 | 12.90 | 13.17 | 13.67 | +0.50 | -6.0% |
| IN_MAIN | lgbm | 2026* | 86 | 18.13 | 12.69 | 13.06 | +0.37 | +28.0% |
| IN_SME | catboost | 2022 | 97 | 31.54 | 22.07 | 24.29 | +2.21 | +23.0% |
| IN_SME | catboost | 2023 | 160 | 35.27 | 24.75 | 25.47 | +0.72 | +27.8% |
| IN_SME | catboost | 2024 | 117 | 50.01 | 55.33 | 55.52 | +0.19 | -11.0% |
| IN_SME | catboost | 2025 | 12 | 20.86 | 22.21 | 22.79 | +0.58 | -9.3% |

## 6. Promotion Verdict & Task 07D Candidate Selection

- **IN_MAIN (`lgbm`, `ref=B1`):** RETAIN SIMPLER UNTUNED `lgbm` (or treat tuned as tied/marginal: tuned 5-seed mean `16.162` vs untuned `15.928`; `seed=11` paired diff CI `+0.45 [+0.06, +0.87]`, `p_holm=1.0000`).
- **IN_SME (`catboost`, `ref=B2`):** RETAIN SIMPLER UNTUNED `catboost` (or treat tuned as tied/marginal: tuned 5-seed mean `33.872` vs untuned `33.109`; `seed=11` paired diff CI `+0.93 [-0.22, +2.03]`, `p_holm=1.0000`).
- **Task 07D readiness note:** Keep any `IN_SME` ML promotion strictly paired with the missing-subscription fallback analysis documented in [`SME_DATA_COVERAGE_REPORT.md`](SME_DATA_COVERAGE_REPORT.md).
