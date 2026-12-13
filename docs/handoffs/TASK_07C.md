# Task 07C Handoff — Controlled Hyperparameter Optimization & Live-Compatible Candidate Evaluation

Completed `2026-12-13` on commit `5ee4fa1ab4e7` (`src_sha256=9438b84ff06e949a`, `git_dirty=True`), audited dataset `cf5d68dc` (`task04.1-v2`), feature schema `2026.06-v2`, feature-group schema `2026.07b-v1`, task version `task07c-v1`, and objective `nested-mae-direct-v1`.
All Task 07C benchmarks and Optuna trials ran strictly on **local CPU** (`cpu_only=True`, `use_gpu=False`, `task_type="CPU"`, `thread_cap=2`) over strict point-in-time `2022–2026` (`2026` partial) retrospective development folds. No Kaggle jobs or uploads were run, no live promotion occurred, and `models/bundle.joblib` (`eae5ac9a311c458200041c50577425530035f9b0ec5d58dd2f40d549d9dff190`) and `data/processed/ipos.audited-v2.parquet` (`9b319ffcd14c80ccc93b6903f5765f432bc0f545e13f0f0c4a2c02b8b64eeacb`) remain untouched.

---

## 1. Infrastructure Corrections & Checkpoint Integrity

1. **Full Provenance Checkpoint Invalidation ([`benchmark_07b.py`](file:///home/darshan-200710/ipo-radar/src/ipo_radar/model/benchmark_07b.py)):**
   - Added [`estimator_params`](file:///home/darshan-200710/ipo-radar/src/ipo_radar/model/benchmark_07b.py) as the single source of truth for hyperparameters (including fold-size clamping for LightGBM `num_leaves <= 2 ** max_depth` and `min_child_samples <= max(5, n_train // 4)` plus CatBoost `task_type="CPU"` and `bootstrap_type="Bayesian"`).
   - Extended [`evaluate_experiment`](file:///home/darshan-200710/ipo-radar/src/ipo_radar/model/benchmark_07b.py) to hash and store: `task_version`, `objective_version`, `source_fingerprint` (`src_tree_sha256`), `data_hash`, `audit_policy_version`, `feature_schema_version`, `feature_group_version`, `splits_manifest_fingerprint`, `model_library_versions`, resolved `estimator_hyperparams` (global & per-year), `requested_features`, `actual_features_union`, `actual_features_digest`, `seed`, `use_gpu`, `device_mode`, and `thread_cap`, plus `actual_features_by_fold` inside `.meta.json`.
   - Isolated all Task 07C artifacts inside `/home/darshan-200710/.config/ipo-radar/experiments/task07c/` under `task_version="task07c-v1"`, guaranteeing zero silent reuse of Task 07B checkpoints.

2. **Deterministic Nested Optuna CPU Pipeline ([`tune_07c.py`](file:///home/darshan-200710/ipo-radar/src/ipo_radar/model/tune_07c.py), [`reports_07c.py`](file:///home/darshan-200710/ipo-radar/src/ipo_radar/model/reports_07c.py)):**
   - Added [`build_inner_pit_folds`](file:///home/darshan-200710/ipo-radar/src/ipo_radar/model/tune_07c.py) building `3` strictly causal chronological validation blocks strictly before `outer_bound_utc = min(f.fold_cutoff_utc for f in outer_folds)`, with fold-specific `Vocab` and fold-specific active feature selection inside every inner block.
   - Persisted all `9` deterministic `TPESampler(seed=11)` + `MedianPruner` studies (`5` for `IN_MAIN lgbm` `2022–2026`, `4` for `IN_SME catboost` `2022–2025`, `40` target trials per outer year = `360` total trials) into `/home/darshan-200710/.config/ipo-radar/experiments/task07c/optuna_task07c.db` keyed by configuration signature `sig[:8]`.

---

## 2. Timing Pilot & Hyperparameter Optimization Results

- **Total end-to-end Task 07C runtime:** `984.65s` on local CPU (`12` logical CPUs, `thread_cap=2`, `cpu_only=True`).
- **Pre-search CPU pilot (`2024` outer year, `3` inner folds):**
  - `IN_MAIN` `lgbm`: `0.191s/trial` -> `200` planned trials across `5` outer years (`51` monthly folds) = `0.64 min` est.
  - `IN_SME` `catboost`: `2.911s/trial` -> `160` planned trials across `4` outer years (`42` monthly folds) = `7.76 min` est.
- **Trial accounting ([`HYPERPARAMETER_OPTIMIZATION_REPORT.md`](file:///home/darshan-200710/ipo-radar/docs/HYPERPARAMETER_OPTIMIZATION_REPORT.md)):**
  - `360 / 360` targeted trials resolved across `9` outer studies (`339` complete, `21` pruned by `MedianPruner`, `0` failed trials).
  - Exact selected hyperparameters and study signatures per outer fold (`2022–2026`) are tabulated in `HYPERPARAMETER_OPTIMIZATION_REPORT.md` §§4–5.

---

## 3. Live-Compatible Finalists (`F6_live_compatible`, `83` Close Features) & Tuned vs Untuned Verdict

### Live Feature Parity
- Dropping `LIVE_EXCLUDED_FEATURES` (`sector`, `idx_ret_issue_window`, `log_issue_size_usd_m`) leaves `83` closing features, all `83/83` computable via `F.live_to_row` and `F.replay_to_row` when prospective snapshots exist (without live Day 1/Day 2 snapshots, `_d1`/`_d2` and daily velocity columns remain `NaN`, never fabricated).

### `5`-Seed Untuned vs Tuned Live-Compatible Comparison (`seeds=[7, 8, 9, 10, 11]`, [`TUNED_MODEL_COMPARISON.md`](file:///home/darshan-200710/ipo-radar/docs/TUNED_MODEL_COMPARISON.md))

| Scope | Variant | Model | Seeds | Mean MAE | Std MAE | Min..Max MAE | Mean RMSE | Mean Rel vs Ref% | Mean Time |
|---|---|---|---|---|---|---|---|---|---|
| `IN_MAIN` (`ref=B1=20.41`) | `untuned` | **`lgbm`** | 5 | **15.928** | 0.095 | 15.82..16.06 | 24.15 | **+22.0%** | 5.17s |
| `IN_MAIN` (`ref=B1=20.41`) | `untuned` | `catboost` | 5 | 15.987 | 0.184 | 15.87..16.30 | 24.41 | +21.7% | 35.94s |
| `IN_MAIN` (`ref=B1=20.41`) | `tuned` | `lgbm` | 5 | 16.162 | 0.145 | 15.95..16.29 | 24.50 | +20.8% | 3.53s |
| `IN_MAIN` (`ref=B1=20.41`) | `untuned` | `extra_trees` | 5 | 16.724 | 0.054 | 16.68..16.81 | 24.53 | +18.1% | 19.12s |
| `IN_SME` (`ref=B2=38.35`) | `untuned` | **`catboost`** | 5 | **33.109** | 0.205 | 32.78..33.27 | 54.91 | **+13.7%** | 22.37s |
| `IN_SME` (`ref=B2=38.35`) | `untuned` | `extra_trees` | 5 | 33.379 | 0.124 | 33.30..33.60 | 53.85 | +13.0% | 23.28s |
| `IN_SME` (`ref=B2=38.35`) | `tuned` | `catboost` | 5 | 33.872 | 0.227 | 33.59..34.20 | 56.63 | +11.7% | 8.54s |
| `IN_SME` (`ref=B2=38.35`) | `untuned` | `lgbm` | 5 | 34.361 | 0.127 | 34.25..34.53 | 57.06 | +10.4% | 3.80s |

### Paired Comparisons (`seed=11`, Listing-Week Block Bootstrap + Holm-Bonferroni)
- **`IN_MAIN` Tuned `lgbm` (`MAE=16.27`):** Beats `B1` (`-4.14 [-6.09, -2.25]`, `p_holm=0.0060`) and `B2` (`-4.09 [-5.87, -2.35]`, `p_holm=0.0040`), but **underperforms untuned `lgbm` (`15.82`) by `+0.45 [+0.06, +0.87]` (`p_holm=1.0000`)** and trails untuned `catboost` (`15.87`, `+0.40 [-0.14, +0.97]`).
- **`IN_SME` Tuned `catboost` (`MAE=34.20`):** Beats `B1` (`-9.40 [-12.05, -6.64]`, `p_holm=0.0040`) and `B2` (`-4.16 [-7.05, -0.98]`, `p_holm=0.0060`), but **underperforms untuned `catboost` (`33.27`) by `+0.93 [-0.22, +2.03]` (`p_holm=1.0000`)** and trails untuned `extra_trees` (`33.31`, `+0.88 [-1.64, +3.31]`).
- **Root diagnosis:** Inner chronological CV windows overfitted higher learning rates (`0.06–0.13`) and early-stopped fewer trees (`25–135`) on noisy inner blocks, whereas conservative low-LR shallow defaults generalized better out-of-sample.
- **Controlled Target-Transform Reference (`§6`):** For `IN_MAIN` `lgbm`, `untuned_direct_mae` (`15.82`) beats `untuned_zlog_l1_ref` (`16.07`). For `IN_SME` `catboost`, `untuned_zlog_l1_ref` (`32.84`, `RMSE 55.09`, `CI -5.52 [-8.21, -2.52]`) edges out `untuned_direct_mae` (`33.27`, `RMSE 55.16`) and should be carried into Task 07D calibration tests.

---

## 4. SME Data Coverage, Exclusion & Missing-Subscription Fallback ([`SME_DATA_COVERAGE_REPORT.md`](file:///home/darshan-200710/ipo-radar/docs/SME_DATA_COVERAGE_REPORT.md))

1. **Why `504 / 890` (`56.6%`) `IN_SME` `2022–2026` rows were excluded:** `100%` of the `504` excluded rows originate solely from `aman_sme`, which lacks `open_date`/`close_date`, subscription columns, and price bands. `dataset_manifest.json` records `raw_inputs_available=false`, and `india_sources.py` confirms `rimarusama` stops May 2025 (NSE-only, no subscriptions) and `hf` stops early 2024; `0` excluded rows are recoverable offline without fabricating inputs.
2. **Population & Temporal Distribution Shift:**
   - Excluded (`504`): larger median size (`310.7M` vs `229.8M`), `0%` subscription coverage, lower open return (`+25.86%` mean / `+9.29%` median vs `+43.73%` / `+24.61%` on strict PIT `386`).
   - Inside strict PIT `386`: `2022–2023` (`n=257`) has `100.0%` `sub_total` coverage and `+36.47%` mean return; `2024–2025` (`n=129`) has only `3.9%` (`5/129`) `sub_total` coverage (`2025`: `12/248` strict PIT, `0` with `sub_total`; `2026*`: `0/44`) and `+58.19%` mean (`73.5%` std) open return.
3. **Causal Missing-Subscription Fallback Policy (`IN_SME` `close`, `n=386`):**
   - `Untuned CatBoost` (no fallback): `MAE 33.27` overall (`-5.09 [-7.83, -2.00]` vs `B2`), `52.25` in `2024–2025` (worse than `B2 = 47.30`).
   - **`Untuned CatBoost: ML when sub present else B2 rolling-10`:** Drops overall `MAE` from **`33.27 -> 31.57`** (`RMSE 55.16 -> 52.12`, `Bias -13.16 -> -8.01`, `CI vs B2: -6.79 [-8.78, -4.81]`) and drops `2024–2025` MAE from **`52.25 -> 47.17`** (`-5.08 pp`), preventing unguarded degradation when demand readings are absent.

---

## 5. Verification, Files & Task 07D Recommendations

- **Exact rerun command:** `.venv/bin/python -m ipo_radar.model.tune_07c --n-trials 40 --seed 11`
- **Modified / Created Files:**
  - Modified: [`benchmark_07b.py`](file:///home/darshan-200710/ipo-radar/src/ipo_radar/model/benchmark_07b.py)
  - Created: [`tune_07c.py`](file:///home/darshan-200710/ipo-radar/src/ipo_radar/model/tune_07c.py), [`reports_07c.py`](file:///home/darshan-200710/ipo-radar/src/ipo_radar/model/reports_07c.py), [`test_tune_07c.py`](file:///home/darshan-200710/ipo-radar/tests/test_tune_07c.py), [`HYPERPARAMETER_OPTIMIZATION_REPORT.md`](file:///home/darshan-200710/ipo-radar/docs/HYPERPARAMETER_OPTIMIZATION_REPORT.md), [`TUNED_MODEL_COMPARISON.md`](file:///home/darshan-200710/ipo-radar/docs/TUNED_MODEL_COMPARISON.md), [`SME_DATA_COVERAGE_REPORT.md`](file:///home/darshan-200710/ipo-radar/docs/SME_DATA_COVERAGE_REPORT.md), and [`TASK_07C.md`](file:///home/darshan-200710/ipo-radar/docs/handoffs/TASK_07C.md).
  - Private experiment artifacts (outside git): `/home/darshan-200710/.config/ipo-radar/experiments/task07c/`.
- **Task 07D Candidate Recommendations:**
  1. **`IN_MAIN` (`close` / reused `pre_listing`, `F6_live_compatible`):** Advance **untuned conservative `LightGBM`** (`5`-seed mean `15.928 ± 0.095` MAE) as primary candidate and **untuned `CatBoost`** (`15.987 ± 0.184`) as secondary comparator; discard Optuna-tuned `lgbm` (`16.162`). Retain `B1` for `pre_open`.
  2. **`IN_SME` (`close` / `day1` / `day2`, `F6_live_compatible`):** Advance **untuned conservative `CatBoost`** (evaluating both `direct` MAE `33.27` and `z_log` reference `32.84`) **exclusively paired with the causal missing-subscription `B2` fallback policy** (`MAE 31.57`), noting clearly that recent `2025–2026` SME reliability cannot be claimed until prospective `v2` snapshot collection supplies verified live SME cohorts.
  3. **Production weights untouched:** `models/bundle.joblib` and `ipos.audited-v2.parquet` checksums verified unchanged; Task 07D has not been started.
