# Compute Benchmark & Resource Justification (Task 07B)

Generated `2026-12-12T17:53:41Z` | Commit `5ee4fa1ab4e7` | Hardware `Linux-7.3.8-300.fc45.x86_64-x86_64-with-glibc2.44` (`12` CPUs, `gpu_detected=True`, `thread_cap=2`).

## 1. Environment & Optional Research Installation

- Production CLI dependencies in `pyproject.toml` remain lean (`lightgbm`, `scikit-learn`, `pandas`, `numpy`); experimental candidates (`xgboost`, `catboost`) live under `[project.optional-dependencies] research`:

```bash
.venv/bin/python -m pip install -e ".[research]"
```

- **Installed versions:** `{"python": "3.12.16", "numpy": "2.5.4", "pandas": "3.1.0", "scikit-learn": "1.9.1", "pyarrow": "26.0.1", "lightgbm": "4.7.0", "joblib": "1.6.0", "scipy": "1.18.1", "xgboost": "3.4.1", "catboost": "1.2.10"}`
- **Total end-to-end Task 07B runtime (Phases A–D + compute microbenchmark):** `2121.90s`

## 2. Single-Fold & 5-Fold CPU vs GPU Microbenchmark (`IN_SME`, `close` Stage)

| Model | Device | Folds | Single Fold (s) | 5 Folds Total (s) | Peak Traced Mem (MB) | Status |
|---|---|---|---|---|---|---|
| lgbm | cpu | 5 | 0.2395 | 0.8975 | 2.43 | ok |
| catboost | cpu | 5 | 0.6334 | 3.1618 | 1.83 | ok |
| extra_trees | cpu | 5 | 1.4355 | 7.6454 | 5.22 | ok |
| random_forest | cpu | 5 | 2.2077 | 11.3064 | 5.31 | ok |
| ridge_robust | cpu | 5 | 0.1605 | 1.5939 | 4.47 | ok |
| elastic_net | cpu | 5 | 0.1653 | 1.4301 | 4.35 | ok |
| linear_quantile | cpu | 5 | 0.7840 | 4.2127 | 8.99 | ok |
| xgboost | cpu | 5 | 0.4778 | 2.5092 | 1.83 | ok |
| xgboost | gpu_cuda | 5 | 0.6014 | 3.4735 | 1.86 | ok |
| catboost | gpu_cuda | 5 | 1.7911 | 7.0669 | 1.84 | ok |

## 3. Full Phase A Runtime & Peak Memory per Candidate (All 2022–2026 Folds)

| Model | Full Phase A Runtime (s) | Peak Process RSS (MB) |
|---|---|---|
| ridge_robust | 4.58 | 1635.48 |
| elastic_net | 4.59 | 1667.33 |
| lgbm | 7.72 | 1238.96 |
| linear_quantile | 8.58 | 1677.09 |
| xgboost | 27.61 | 1667.33 |
| extra_trees | 34.98 | 1635.36 |
| catboost | 45.15 | 1634.88 |
| random_forest | 58.12 | 1667.33 |

## 4. Task 07C Cost Estimate & Kaggle CPU vs GPU Justification

- **Observed data scale:** Strictly PIT India folds span `n_train = 240–1,060` rows x `<= 86` columns.
- **Local CPU vs GPU finding:** Single-fold `IN_SME` `close` timings: `LightGBM` CPU `0.24s`; `XGBoost` CPU `0.48s` vs GPU `0.60s`; `CatBoost` CPU `0.63s` vs GPU `1.79s`; `Ridge Robust` CPU `0.16s` (CUDA kernel/host-device setup overhead exceeds tree-fit savings on `n_train < 2,000` rows). Additionally, CatBoost's `MAE` loss falls back to CPU metric evaluation on GPU.
- **Task 07C hyperparameter tuning budget:** Running 30–50 bounded Optuna trials across 2 primary segments x ~50 strict-PIT monthly folds for the top 1–2 candidates would take ~`5–20 minutes` on local CPU (`~7.7–45.2s` per full-segment pass across all `2022–2026` folds in Phase A).
- **Kaggle CPU vs GPU verdict:** **Kaggle GPU is NOT justified** for Tabular IPO Radar (`< 2,000` rows); **local CPU (or Kaggle CPU notebook for unattended runs)** provides faster wall-clock iteration, deterministic `n_jobs` reproducibility, and lower overhead.
