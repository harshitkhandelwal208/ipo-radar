# Feature Ablation & Coverage Sensitivity Report (Task 07B)

Generated `2026-12-12T17:53:41Z` | Commit `5ee4fa1ab4e7` | Dataset `cf5d68dc` | Schema `2026.06-v2` / Group `2026.07b-v1`.

> [!NOTE]
> All feature-group selections, missingness thresholds (`10%/25%/50%/75%`), and constant-feature filters are computed strictly inside each training fold. No threshold is tuned against evaluation years or prospective data.

## 1. Versioned Feature-Group Partition (`86` Implemented Features)

| Group | Name | Count (All stages) | Close count | Contents / Families |
|---|---|---|---|---|
| F0 | Basic IPO structure | 14 | 14 | Offer size, price band, lot size, fresh/OFS %, calendar timetable, and identity. |
| F1 | Subscription demand | 22 | 22 | Category-wise log1p subscription multiples and QIB ratios at active stages. |
| F2 | Subscription dynamics | 22 | 22 | Absolute deltas, log growth, divergence, QIB share shifts, velocity, and acceleration. |
| F3 | Market context | 7 | 7 | Pre-open index returns (5/10/20d), volatility, 60d drawdown, VIX, and issue-window return. |
| F4 | Historical IPO regime | 7 | 7 | Strictly causal segment-isolated trailing completed IPO return/discount/demand stats. |
| F5 | Data completeness & missingness | 14 | 14 | Missingness indicators, schedule/band flags, timestamp reliability, obs counts, gaps. |
| F6 | Combined eligible features | 86 | 86 | Full union of implemented point-in-time features (F0..F5). |

## 2. Cumulative Feature-Group Inclusion (`close` Stage)

| Scope | Model | Feature Spec | Min Cov | n | MAE | MedAE | RMSE | MAE - Ref (95% CI) | Rel Imp% |
|---|---|---|---|---|---|---|---|---|---|
| IN_MAIN | catboost | F0 | 0% | 341 | 20.86 | 15.13 | 31.00 | +0.45 [-0.50, +1.41] | -2.2% |
| IN_MAIN | catboost | F0+F1 | 0% | 341 | 15.87 | 10.31 | 24.01 | -4.54 [-6.44, -2.73] | +22.3% |
| IN_MAIN | catboost | F0..F2 | 0% | 341 | 15.88 | 10.47 | 24.21 | -4.53 [-6.41, -2.65] | +22.2% |
| IN_MAIN | catboost | F0..F3 | 0% | 341 | 15.87 | 10.36 | 24.41 | -4.54 [-6.33, -2.75] | +22.2% |
| IN_MAIN | catboost | F0..F4 | 0% | 341 | 16.08 | 11.18 | 24.65 | -4.33 [-6.10, -2.66] | +21.2% |
| IN_MAIN | catboost | F6 (All F0..F5) | 0% | 341 | 16.10 | 10.44 | 24.68 | -4.31 [-6.10, -2.64] | +21.1% |
| IN_MAIN | extra_trees | F0 | 0% | 341 | 22.78 | 18.29 | 30.83 | +2.37 [+0.66, +4.03] | -11.6% |
| IN_MAIN | extra_trees | F0+F1 | 0% | 341 | 16.66 | 12.26 | 24.13 | -3.75 [-6.17, -1.43] | +18.4% |
| IN_MAIN | extra_trees | F0..F2 | 0% | 341 | 16.72 | 11.04 | 24.46 | -3.69 [-6.12, -1.26] | +18.1% |
| IN_MAIN | extra_trees | F0..F3 | 0% | 341 | 16.68 | 11.04 | 24.36 | -3.73 [-6.05, -1.38] | +18.3% |
| IN_MAIN | extra_trees | F0..F4 | 0% | 341 | 16.64 | 11.17 | 24.55 | -3.77 [-6.11, -1.44] | +18.5% |
| IN_MAIN | extra_trees | F6 (All F0..F5) | 0% | 341 | 16.69 | 11.44 | 24.50 | -3.72 [-6.10, -1.37] | +18.2% |
| IN_SME | catboost | F0 | 0% | 386 | 39.69 | 21.27 | 63.91 | +1.34 [-1.97, +4.68] | -3.5% |
| IN_SME | catboost | F0+F1 | 0% | 386 | 35.19 | 19.97 | 59.11 | -3.16 [-6.59, +0.57] | +8.2% |
| IN_SME | catboost | F0..F2 | 0% | 386 | 34.76 | 18.87 | 58.86 | -3.59 [-7.10, +0.27] | +9.4% |
| IN_SME | catboost | F0..F3 | 0% | 386 | 34.35 | 17.74 | 58.12 | -4.00 [-7.38, -0.30] | +10.4% |
| IN_SME | catboost | F0..F4 | 0% | 386 | 32.68 | 20.56 | 55.29 | -5.68 [-8.44, -2.49] | +14.8% |
| IN_SME | catboost | F6 (All F0..F5) | 0% | 386 | 33.00 | 19.69 | 55.27 | -5.35 [-8.05, -2.15] | +14.0% |
| IN_SME | extra_trees | F0 | 0% | 386 | 38.43 | 26.41 | 57.91 | +0.07 [-2.92, +3.34] | -0.2% |
| IN_SME | extra_trees | F0+F1 | 0% | 386 | 33.61 | 22.81 | 53.18 | -4.75 [-7.97, -1.23] | +12.4% |
| IN_SME | extra_trees | F0..F2 | 0% | 386 | 33.32 | 21.66 | 53.08 | -5.04 [-8.38, -1.45] | +13.1% |
| IN_SME | extra_trees | F0..F3 | 0% | 386 | 33.20 | 21.92 | 53.20 | -5.15 [-8.39, -1.73] | +13.4% |
| IN_SME | extra_trees | F0..F4 | 0% | 386 | 33.29 | 21.16 | 53.66 | -5.06 [-8.12, -1.81] | +13.2% |
| IN_SME | extra_trees | F6 (All F0..F5) | 0% | 386 | 33.42 | 21.37 | 53.86 | -4.93 [-8.00, -1.64] | +12.9% |

## 3. Leave-One-Group-Out Ablation (`close` Stage)

| Scope | Model | Feature Spec | Min Cov | n | MAE | MedAE | RMSE | MAE - Ref (95% CI) | Rel Imp% |
|---|---|---|---|---|---|---|---|---|---|
| IN_MAIN | catboost | F6 - F0 | 0% | 341 | 16.13 | 10.28 | 24.62 | -4.28 [-6.16, -2.40] | +20.9% |
| IN_MAIN | catboost | F6 - F1 | 0% | 341 | 18.96 | 12.35 | 28.77 | -1.45 [-2.97, -0.21] | +7.1% |
| IN_MAIN | catboost | F6 - F2 | 0% | 341 | 16.02 | 10.46 | 24.55 | -4.39 [-6.38, -2.59] | +21.5% |
| IN_MAIN | catboost | F6 - F3 | 0% | 341 | 15.86 | 10.03 | 24.17 | -4.55 [-6.45, -2.77] | +22.3% |
| IN_MAIN | catboost | F6 - F4 | 0% | 341 | 15.96 | 10.46 | 24.75 | -4.45 [-6.17, -2.77] | +21.8% |
| IN_MAIN | catboost | F6 - F5 | 0% | 341 | 16.08 | 11.18 | 24.65 | -4.33 [-6.10, -2.66] | +21.2% |
| IN_MAIN | extra_trees | F6 - F0 | 0% | 341 | 16.64 | 11.74 | 24.48 | -3.77 [-6.15, -1.38] | +18.5% |
| IN_MAIN | extra_trees | F6 - F1 | 0% | 341 | 20.98 | 16.01 | 28.69 | +0.57 [-1.71, +2.62] | -2.8% |
| IN_MAIN | extra_trees | F6 - F2 | 0% | 341 | 16.54 | 11.57 | 24.23 | -3.87 [-6.25, -1.54] | +19.0% |
| IN_MAIN | extra_trees | F6 - F3 | 0% | 341 | 16.71 | 11.25 | 24.55 | -3.70 [-6.11, -1.30] | +18.1% |
| IN_MAIN | extra_trees | F6 - F4 | 0% | 341 | 16.57 | 10.83 | 24.35 | -3.84 [-6.20, -1.50] | +18.8% |
| IN_MAIN | extra_trees | F6 - F5 | 0% | 341 | 16.64 | 11.17 | 24.55 | -3.77 [-6.11, -1.44] | +18.5% |
| IN_SME | catboost | F6 - F0 | 0% | 386 | 33.84 | 21.54 | 55.49 | -4.52 [-7.11, -1.51] | +11.8% |
| IN_SME | catboost | F6 - F1 | 0% | 386 | 32.79 | 19.80 | 54.99 | -5.56 [-8.30, -2.40] | +14.5% |
| IN_SME | catboost | F6 - F2 | 0% | 386 | 33.86 | 20.62 | 55.89 | -4.49 [-7.18, -1.54] | +11.7% |
| IN_SME | catboost | F6 - F3 | 0% | 386 | 33.41 | 20.64 | 55.35 | -4.94 [-7.70, -1.74] | +12.9% |
| IN_SME | catboost | F6 - F4 | 0% | 386 | 33.84 | 18.76 | 57.39 | -4.51 [-7.79, -0.86] | +11.8% |
| IN_SME | catboost | F6 - F5 | 0% | 386 | 32.68 | 20.56 | 55.29 | -5.68 [-8.44, -2.49] | +14.8% |
| IN_SME | extra_trees | F6 - F0 | 0% | 386 | 33.29 | 19.78 | 53.62 | -5.07 [-8.04, -1.92] | +13.2% |
| IN_SME | extra_trees | F6 - F1 | 0% | 386 | 33.00 | 20.22 | 53.41 | -5.36 [-8.47, -2.13] | +14.0% |
| IN_SME | extra_trees | F6 - F2 | 0% | 386 | 33.60 | 21.34 | 53.48 | -4.76 [-7.71, -1.59] | +12.4% |
| IN_SME | extra_trees | F6 - F3 | 0% | 386 | 33.83 | 21.44 | 54.11 | -4.52 [-7.74, -1.05] | +11.8% |
| IN_SME | extra_trees | F6 - F4 | 0% | 386 | 33.18 | 22.13 | 53.37 | -5.17 [-8.42, -1.69] | +13.5% |
| IN_SME | extra_trees | F6 - F5 | 0% | 386 | 33.29 | 21.16 | 53.66 | -5.06 [-8.12, -1.81] | +13.2% |

## 4. Minimum Training-Fold Coverage Threshold Comparison (`10% / 25% / 50% / 75%`)

| Scope | Model | Feature Spec | Min Cov | n | MAE | MedAE | RMSE | MAE - Ref (95% CI) | Rel Imp% |
|---|---|---|---|---|---|---|---|---|---|
| IN_MAIN | catboost | F6_cov>=10% | 10% | 341 | 16.01 | 10.44 | 24.53 | -4.40 [-6.21, -2.73] | +21.6% |
| IN_MAIN | catboost | F6_cov>=25% | 25% | 341 | 15.91 | 10.06 | 24.62 | -4.50 [-6.41, -2.66] | +22.1% |
| IN_MAIN | catboost | F6_cov>=50% | 50% | 341 | 16.86 | 10.94 | 25.64 | -3.55 [-5.43, -1.80] | +17.4% |
| IN_MAIN | catboost | F6_cov>=75% | 75% | 341 | 17.11 | 11.34 | 25.17 | -3.30 [-5.26, -1.36] | +16.2% |
| IN_MAIN | extra_trees | F6_cov>=10% | 10% | 341 | 16.54 | 11.36 | 24.35 | -3.87 [-6.27, -1.51] | +18.9% |
| IN_MAIN | extra_trees | F6_cov>=25% | 25% | 341 | 16.76 | 11.37 | 24.47 | -3.65 [-5.98, -1.32] | +17.9% |
| IN_MAIN | extra_trees | F6_cov>=50% | 50% | 341 | 17.76 | 12.31 | 25.60 | -2.65 [-4.96, -0.30] | +13.0% |
| IN_MAIN | extra_trees | F6_cov>=75% | 75% | 341 | 18.60 | 12.79 | 26.21 | -1.81 [-4.26, +0.67] | +8.9% |
| IN_SME | catboost | F6_cov>=10% | 10% | 386 | 33.23 | 20.35 | 55.00 | -5.13 [-7.99, -1.88] | +13.4% |
| IN_SME | catboost | F6_cov>=25% | 25% | 386 | 33.63 | 20.77 | 55.22 | -4.73 [-7.63, -1.64] | +12.3% |
| IN_SME | catboost | F6_cov>=50% | 50% | 386 | 37.39 | 23.18 | 58.56 | -0.96 [-3.19, +1.36] | +2.5% |
| IN_SME | catboost | F6_cov>=75% | 75% | 386 | 39.72 | 24.12 | 64.04 | +1.37 [-1.76, +4.64] | -3.6% |
| IN_SME | extra_trees | F6_cov>=10% | 10% | 386 | 33.62 | 21.71 | 53.74 | -4.73 [-7.83, -1.39] | +12.3% |
| IN_SME | extra_trees | F6_cov>=25% | 25% | 386 | 33.33 | 20.92 | 53.74 | -5.02 [-8.07, -1.83] | +13.1% |
| IN_SME | extra_trees | F6_cov>=50% | 50% | 386 | 37.98 | 25.03 | 56.47 | -0.37 [-2.70, +1.97] | +1.0% |
| IN_SME | extra_trees | F6_cov>=75% | 75% | 386 | 37.44 | 24.83 | 59.31 | -0.91 [-3.58, +1.91] | +2.4% |

## 5. Live-Inference Compatibility Impact (`F6` vs `F6_live_compatible`)

| Scope | Model | Feature Spec | Min Cov | n | MAE | MedAE | RMSE | MAE - Ref (95% CI) | Rel Imp% |
|---|---|---|---|---|---|---|---|---|---|
| IN_MAIN | catboost | F6 (All F0..F5) | 0% | 341 | 16.10 | 10.44 | 24.68 | -4.31 [-6.10, -2.64] | +21.1% |
| IN_MAIN | catboost | F6_live_compatible | 0% | 341 | 15.87 | 10.20 | 24.37 | -4.54 [-6.43, -2.71] | +22.3% |
| IN_MAIN | extra_trees | F6 (All F0..F5) | 0% | 341 | 16.69 | 11.44 | 24.50 | -3.72 [-6.10, -1.37] | +18.2% |
| IN_MAIN | extra_trees | F6_live_compatible | 0% | 341 | 16.68 | 11.58 | 24.60 | -3.73 [-6.14, -1.37] | +18.3% |
| IN_SME | catboost | F6 (All F0..F5) | 0% | 386 | 33.00 | 19.69 | 55.27 | -5.35 [-8.05, -2.15] | +14.0% |
| IN_SME | catboost | F6_live_compatible | 0% | 386 | 33.27 | 19.88 | 55.16 | -5.09 [-7.83, -2.00] | +13.3% |
| IN_SME | extra_trees | F6 (All F0..F5) | 0% | 386 | 33.42 | 21.37 | 53.86 | -4.93 [-8.00, -1.64] | +12.9% |
| IN_SME | extra_trees | F6_live_compatible | 0% | 386 | 33.31 | 21.11 | 53.88 | -5.04 [-8.10, -1.79] | +13.1% |

## 6. Features Unavailable During Live Inference

| Feature | Historical Role | Live Inference Status / Policy |
|---|---|---|
| sector | Included in full F6 retrospective training | Absent (NaN) in live NSE/Chittorgarh feeds and 0% in 2025-2026 historical India rows. |
| idx_ret_issue_window | Included in full F6 retrospective training | Unavailable (NaN) during live closing afternoon prior to market EOD settlement. |
| log_issue_size_usd_m | Included in full F6 retrospective training | US-only USD issue size (0.0% historical and live coverage in India). |
