# Hyperparameter Optimization Report (Task 07C — Nested Strict PIT, CPU-Only)

Generated `2026-12-12T18:52:18Z` | Task `task07c-v1` | Objective `nested-mae-direct-v1` | Commit `5ee4fa1ab4e7` (`src_sha256=9438b84ff06e949a`, `git_dirty=True`) | Dataset `cf5d68dc` (`task04.1-v2`).

> [!NOTE]
> Every Optuna trial ran on local CPU (`use_gpu=False`, `task_type='CPU'`, `thread_cap=2`) over strictly chronological inner validation folds built **strictly before** each outer year's earliest evaluation cutoff (`training_outcome_available_utc < outer_bound_utc`). Outer evaluation outcomes were never visible to TPE or pruning. All years `2022–2026` remain retrospective development evidence.

## 1. Exact Rerun Command & Experiment Manifest

- **Rerun command:** `.venv/bin/python -m ipo_radar.model.tune_07c`
- **Feature schema / group:** `2026.06-v2` / `2026.07b-v1` (`F6_live_compatible`, `83` closing features)
- **Split manifest fingerprint:** `0b712927198549de`
- **Sampler / Pruner:** `TPESampler(seed=11)` + `MedianPruner(n_startup_trials=10, n_warmup_steps=1)`
- **Verification seeds:** `[7, 8, 9, 10, 11]` | **Trials target per outer year study:** `40`
- **Optuna storage:** `/home/darshan-200710/.config/ipo-radar/experiments/task07c/optuna_task07c.db`
- **Hardware:** `Linux-7.3.8-300.fc45.x86_64-x86_64-with-glibc2.44` (`12` logical CPUs, `cpu_only=True`, `thread_cap=2`)
- **Dependencies:** `{"python": "3.12.16", "numpy": "2.5.4", "pandas": "3.1.0", "scikit-learn": "1.9.1", "pyarrow": "26.0.1", "lightgbm": "4.7.0", "joblib": "1.6.0", "scipy": "1.18.1", "xgboost": "3.4.1", "catboost": "1.2.10", "optuna": "5.0.0"}`
- **Total end-to-end runtime:** `984.65s`

## 2. Compute Timing Pilot & Trial Budget Justification

| Scope | Model | Pilot Yr | Outer Yrs | Outer Monthly Folds | Inner Folds | Sec/Trial | Trials/Yr | Total Trials | Est Wall (min) |
|---|---|---|---|---|---|---|---|---|---|
| IN_MAIN | lgbm | 2024 | 5 | 51 | 3 | 0.191 | 40 | 200 | 0.64 |
| IN_SME | catboost | 2024 | 4 | 42 | 3 | 2.911 | 40 | 160 | 7.76 |

## 3. Predefined Search Spaces & Fold Compatibility Constraints

### LightGBM (`IN_MAIN`, `objective='l1'`, `device='cpu'`)

- `num_leaves` (`4..31`) is constrained at fit time by `max(2, min(num_leaves, 2 ** max_depth))`.
- `min_child_samples` (`10..100`) is clamped inside each fold to `min(min_child_samples, max(5, n_train // 4))`.
- `colsample_bytree` (`0.5..1.0`, `feature_fraction`), `subsample` (`0.6..1.0`, `bagging_fraction`), `subsample_freq` (`1..5`, `bagging_freq`).
- `n_estimators` (`50..500`), `learning_rate` (`0.01..0.15` log), `max_depth` (`2..7`), `reg_alpha` (`1e-4..10.0` log), `reg_lambda` (`1e-4..20.0` log).
- Inner CV uses `eval_X`/`eval_y` early stopping (`40` rounds) and passes the median `best_iteration_` cleanly to outer refits.

### CatBoost (`IN_SME`, `loss_function='MAE'`, `task_type='CPU'`)

- `iterations` (`50..500`), `depth` (`3..7`), `learning_rate` (`0.01..0.15` log), `l2_leaf_reg` (`1.0..30.0` log), `random_strength` (`0.0..5.0`), `bagging_temperature` (`0.0..5.0`, `bootstrap_type='Bayesian'`).
- Inner CV uses `early_stopping_rounds=40` and passes the median effective iteration count cleanly to outer refits.

## 4. Nested Optuna Study Outcomes & Trial Accounting

| Scope | Model | Outer Yr | Outer Bound (UTC) | Inner Sizes (tr,va) | Target | Complete | Pruned | Failed | Best Inner MAE | Time (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| IN_MAIN | lgbm | 2022 | 2022-03-31T12:30:00 | [(133, 42), (177, 43), (224, 42)] | 40 | 40 | 0 | 0 | 17.40 | 12.21 |
| IN_MAIN | lgbm | 2023 | 2023-01-04T12:30:00 | [(147, 46), (193, 47), (244, 46)] | 40 | 40 | 0 | 0 | 16.20 | 12.93 |
| IN_MAIN | lgbm | 2024 | 2024-01-11T12:30:00 | [(174, 55), (233, 55), (286, 55)] | 40 | 34 | 6 | 0 | 17.63 | 14.87 |
| IN_MAIN | lgbm | 2025 | 2025-01-02T12:30:00 | [(220, 70), (291, 69), (359, 70)] | 40 | 40 | 0 | 0 | 19.86 | 21.07 |
| IN_MAIN | lgbm | 2026 | 2026-01-13T12:30:00 | [(267, 85), (349, 85), (436, 85)] | 40 | 40 | 0 | 0 | 16.52 | 11.44 |
| IN_SME | catboost | 2022 | 2022-01-03T12:30:00 | [(441, 58), (531, 57), (613, 58)] | 40 | 29 | 11 | 0 | 8.08 | 20.43 |
| IN_SME | catboost | 2023 | 2022-12-23T12:30:00 | [(509, 73), (620, 73), (720, 73)] | 40 | 40 | 0 | 0 | 15.59 | 57.07 |
| IN_SME | catboost | 2024 | 2023-12-28T12:30:00 | [(625, 100), (769, 100), (913, 100)] | 40 | 36 | 4 | 0 | 23.18 | 47.11 |
| IN_SME | catboost | 2025 | 2025-01-09T12:30:00 | [(716, 120), (883, 120), (1047, 120)] | 40 | 40 | 0 | 0 | 35.60 | 49.47 |

## 5. Selected Hyperparameters by Outer Evaluation Fold

| Scope | Model | Outer Yr | Study Name | Resolved Estimators / Params |
|---|---|---|---|---|
| IN_MAIN | lgbm | 2022 | task07c_IN_MAIN_lgbm_y2022_175e81ab | {"objective": "l1", "n_estimators": 124, "learning_rate": 0.107, "num_leaves": 20, "max_depth": 6, "min_child_samples": 11, "subsample": 0.6946, "subsample_freq": 1, "colsample_bytree": 0.6355, "reg_alpha": 0.0041, "reg_lambda": 3.1883} |
| IN_MAIN | lgbm | 2023 | task07c_IN_MAIN_lgbm_y2023_c0db24d7 | {"objective": "l1", "n_estimators": 43, "learning_rate": 0.1248, "num_leaves": 10, "max_depth": 5, "min_child_samples": 13, "subsample": 0.8169, "subsample_freq": 2, "colsample_bytree": 0.9272, "reg_alpha": 0.0014, "reg_lambda": 0.0019} |
| IN_MAIN | lgbm | 2024 | task07c_IN_MAIN_lgbm_y2024_9aaa4520 | {"objective": "l1", "n_estimators": 318, "learning_rate": 0.0657, "num_leaves": 8, "max_depth": 3, "min_child_samples": 10, "subsample": 0.6253, "subsample_freq": 3, "colsample_bytree": 0.819, "reg_alpha": 0.0002, "reg_lambda": 14.5001} |
| IN_MAIN | lgbm | 2025 | task07c_IN_MAIN_lgbm_y2025_46dda173 | {"objective": "l1", "n_estimators": 221, "learning_rate": 0.0656, "num_leaves": 5, "max_depth": 3, "min_child_samples": 10, "subsample": 0.717, "subsample_freq": 2, "colsample_bytree": 0.7071, "reg_alpha": 0.0011, "reg_lambda": 11.9534} |
| IN_MAIN | lgbm | 2026 | task07c_IN_MAIN_lgbm_y2026_a519362e | {"objective": "l1", "n_estimators": 25, "learning_rate": 0.0814, "num_leaves": 10, "max_depth": 4, "min_child_samples": 13, "subsample": 0.6013, "subsample_freq": 3, "colsample_bytree": 0.8258, "reg_alpha": 0.0005, "reg_lambda": 0.5925} |
| IN_SME | catboost | 2022 | task07c_IN_SME_catboost_y2022_3430cdba | {"loss_function": "MAE", "iterations": 44, "learning_rate": 0.1251, "depth": 5, "l2_leaf_reg": 8.1824, "random_strength": 2.8376, "bagging_temperature": 0.3669, "bootstrap_type": "Bayesian"} |
| IN_SME | catboost | 2023 | task07c_IN_SME_catboost_y2023_e2761e65 | {"loss_function": "MAE", "iterations": 120, "learning_rate": 0.0588, "depth": 6, "l2_leaf_reg": 1.2676, "random_strength": 1.1636, "bagging_temperature": 1.1424, "bootstrap_type": "Bayesian"} |
| IN_SME | catboost | 2024 | task07c_IN_SME_catboost_y2024_1962e9ce | {"loss_function": "MAE", "iterations": 108, "learning_rate": 0.0643, "depth": 3, "l2_leaf_reg": 3.2829, "random_strength": 0.3235, "bagging_temperature": 0.5823, "bootstrap_type": "Bayesian"} |
| IN_SME | catboost | 2025 | task07c_IN_SME_catboost_y2025_fde016ec | {"loss_function": "MAE", "iterations": 135, "learning_rate": 0.0741, "depth": 5, "l2_leaf_reg": 18.617, "random_strength": 2.6766, "bagging_temperature": 0.9967, "bootstrap_type": "Bayesian"} |

## 6. Controlled Target Transformation Comparison (`direct` % vs `z_log` L1 Reference, `seed=11`)

| Scope | Model | Variant / Target Mode | n | MAE | MedAE | RMSE | Bias | Max |e| | MAE - Ref (95% CI) |
|---|---|---|---|---|---|---|---|---|---|
| IN_MAIN | lgbm | untuned_direct_mae | 341 | 15.82 | 10.70 | 24.01 | -1.73 | 165.6 | -4.59 [-6.42, -2.84] |
| IN_MAIN | lgbm | untuned_zlog_l1_ref | 341 | 16.07 | 10.73 | 24.40 | -2.07 | 166.2 | -4.34 [-6.12, -2.58] |
| IN_MAIN | lgbm | tuned_direct_mae | 341 | 16.27 | 10.75 | 24.48 | -1.24 | 161.2 | -4.14 [-6.09, -2.25] |
| IN_MAIN | lgbm | tuned_zlog_l1_ref | 341 | 16.16 | 10.55 | 24.40 | -1.66 | 160.1 | -4.25 [-6.13, -2.46] |
| IN_SME | catboost | untuned_direct_mae | 386 | 33.27 | 19.88 | 55.16 | -13.16 | 366.5 | -5.09 [-7.83, -2.00] |
| IN_SME | catboost | untuned_zlog_l1_ref | 386 | 32.84 | 19.79 | 55.09 | -14.82 | 366.4 | -5.52 [-8.21, -2.52] |
| IN_SME | catboost | tuned_direct_mae | 386 | 34.20 | 20.86 | 57.12 | -17.26 | 369.5 | -4.16 [-7.05, -0.98] |
| IN_SME | catboost | tuned_zlog_l1_ref | 386 | 33.79 | 20.22 | 56.66 | -17.77 | 366.5 | -4.56 [-7.35, -1.49] |
