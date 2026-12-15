# Task 07B Handoff — Model Comparison and Feature Ablation

Completed `2026-12-12` on commit `5ee4fa1ab4e7` (`src_sha256=e144b3e6fa214282`, `git_dirty=True`), audited dataset `cf5d68dc` (`task04.1-v2`), feature schema `2026.06-v2`, and feature-group schema `2026.07b-v1`.
All Task 07B experiments ran strictly point-in-time on retrospective `2022–2026` (`2026` partial) data. No Optuna optimization was run, no Kaggle jobs or dataset uploads were launched, no original source data was modified, and `models/bundle.joblib` was left untouched.

---

## 1. Implementation Summary & Unified Strict Temporal Evaluation

1. **Unified Strict PIT Infrastructure ([`walkforward.py`](file:///home/darshan-200710/ipo-radar/src/ipo_radar/model/walkforward.py), [`baselines.py`](file:///home/darshan-200710/ipo-radar/src/ipo_radar/model/baselines.py)):**
   - Resolved the split discrepancy between Task 07A.1 baselines and `walkforward.py` by introducing shared strict-PIT containers (`PRIMARY_SCOPES`, `StrictPitFold`, `StrictPitUnknownSlice`, `StrictPitSplits`), `prepare_strict_pit_splits`, and `apply_fold_vocab`, plus a `strict_pit: bool = False` path in `run_walk`.
   - Refactored `run_baseline_benchmark` to consume the exact same `StrictPitSplits` object passed to all challenger models (`IN_MAIN n=341`, `IN_SME n=386`; `504` unknown-cutoff `IN_SME` rows segregated into `StrictPitUnknownSlice` and excluded from strict PIT metrics).
   - Every fold enforces `training_outcome_available_utc < min(test_cutoff_utc)` and filters duplicate canonical `ipo_id` entries across train/test boundaries; `apply_fold_vocab` computes `F.vocab` strictly per fold and matches `F.design(...)` bit-for-bit.

2. **Model Candidates & Optional Research Dependencies ([`pyproject.toml`](file:///home/darshan-200710/ipo-radar/pyproject.toml), [`benchmark_07b.py`](file:///home/darshan-200710/ipo-radar/src/ipo_radar/model/benchmark_07b.py)):**
   - Kept production CLI `dependencies` lean (`lightgbm`, `scikit-learn`, `pandas`, `numpy`); added `[project.optional-dependencies] research = ["catboost>=1.2", "xgboost>=2.1"]` and installed `xgboost 3.4.1` and `catboost 1.2.10` into `.venv`.
   - Implemented P0 (`lgbm`, `catboost`, `extra_trees`, `ridge_robust`) and P1 (`xgboost`, `random_forest`, `elastic_net`, `linear_quantile`) using conservative predefined defaults, thread caps (`thread_cap=2`, `n_jobs=1` inside small-N RF/ET folds), fallback-inclusive predictions (`100.0%` coverage, `0` failures), OS peak RSS tracking, listing-week block bootstrap CIs, balanced directional accuracy, and Holm-Bonferroni `p_holm` correction.
   - Checkpointed all runs in `/home/darshan-200710/.config/ipo-radar/experiments/task07b/` (`manifest.json`, `splits_manifest.json`, `task07b_metrics.json`, `13` `phase_a`, `34` `phase_b`, `3` `phase_c`, and `10` `phase_d` checkpoints) with deterministic resume support.

3. **Versioned Feature Groups & Linear Stabilization ([`feature_groups.py`](file:///home/darshan-200710/ipo-radar/src/ipo_radar/model/feature_groups.py)):**
   - Partitioned all `86` implemented features (`2026.06-v2`) under schema `2026.07b-v1` into six disjoint base groups (`F0=14`, `F1=22`, `F2=22`, `F3=7`, `F4=7`, `F5=14`; union `F6=86`).
   - Implemented fold-only `select_fold_features` (enforcing min non-null coverage and dropping training-constant columns using `X_tr` only), `live_compatible_features` excluding `LIVE_EXCLUDED_FEATURES` (`sector`, `idx_ret_issue_window`, `log_issue_size_usd_m`), and `apply_linear_stabilization`.

---

## 2. Reconciled Baselines & Phase A Closing-Stage Leaderboard (`seed=11`, `F6`)

All metrics below compare models on identical strict-PIT rows against each segment's strongest simple historical reference (`B1` expanding median for `IN_MAIN`; `B2` rolling-10 median for `IN_SME`):

- **Strict PIT Baselines (`close`):**
  - `IN_MAIN` (`n=341`): `B1 MAE=20.41` (RMSE `31.95`), `B2 20.36`, `B4 20.26`, `B6 19.77` (`CI -0.64 [-3.75, +3.36]`, `RMSE 37.12`).
  - `IN_SME` (`n=386`): `B1 MAE=43.60` (RMSE `69.71`), **`B2 38.35`** (RMSE `58.95`, `CI vs B1 -5.24 [-8.85, -1.57]`), `B6 10,858,626,419.55` (`RMSE 213,338,158,777.52`).

| Scope | Ref | Model | n | MAE | MedAE | RMSE | Bias | Dir / BalAcc | MAE - Ref (95% Week CI) | Rel Imp% | p_holm | Runtime |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `IN_MAIN` | `B1` (`20.41`) | `lgbm` | 341 | **16.05** | 10.51 | 24.37 | -1.64 | 81.2% / 61.6% | `-4.36 [-6.24, -2.58]` | **+21.4%** | `0.0040` | 7.72s |
| `IN_MAIN` | `B1` (`20.41`) | `catboost` | 341 | **16.10** | 10.44 | 24.68 | -2.00 | 78.9% / 57.3% | `-4.31 [-6.10, -2.64]` | **+21.1%** | `0.0040` | 45.15s |
| `IN_MAIN` | `B1` (`20.41`) | `xgboost` | 341 | **16.24** | 11.58 | 24.53 | -1.26 | 80.9% / 62.9% | `-4.17 [-6.08, -2.35]` | **+20.4%** | `0.0040` | 27.61s |
| `IN_MAIN` | `B1` (`20.41`) | `extra_trees` | 341 | 16.69 | 11.44 | 24.50 | +3.74 | 79.8% / 62.6% | `-3.72 [-6.10, -1.37]` | +18.2% | `0.0040` | 34.98s |
| `IN_MAIN` | `B1` (`20.41`) | `elastic_net` | 341 | 16.95 | 12.58 | 24.65 | +2.68 | 79.5% / 58.6% | `-3.46 [-5.72, -1.29]` | +17.0% | `0.0075` | 4.59s |
| `IN_MAIN` | `B1` (`20.41`) | `random_forest` | 341 | 17.10 | 11.90 | 25.11 | +3.32 | 80.1% / 62.8% | `-3.31 [-5.61, -0.89]` | +16.2% | `0.0075` | 58.12s |
| `IN_MAIN` | `B1` (`20.41`) | `linear_quantile` | 341 | 17.20 | 10.28 | 27.54 | -7.10 | 78.3% / 52.6% | `-3.21 [-4.59, -2.11]` | +15.7% | `0.0040` | 8.58s |
| `IN_MAIN` | `B1` (`20.41`) | `ridge_robust` | 341 | 18.05 | 13.70 | 25.38 | +4.70 | 80.6% / 63.7% | `-2.36 [-4.98, +0.12]` | +11.6% | `0.0335` | 4.58s |
| `IN_SME` | `B2` (`38.35`) | `catboost` | 386 | **33.00** | 19.69 | 55.27 | -13.88 | 86.0% / 48.4% | `-5.35 [-8.05, -2.15]` | **+14.0%** | `0.0040` | 45.15s |
| `IN_SME` | `B2` (`38.35`) | `extra_trees` | 386 | **33.42** | 21.37 | 53.86 | -1.33 | 86.8% / 49.9% | `-4.93 [-8.00, -1.64]` | **+12.9%** | `0.0040` | 34.98s |
| `IN_SME` | `B2` (`38.35`) | `random_forest` | 386 | 34.02 | 21.93 | 54.38 | -1.47 | 87.6% / 50.3% | `-4.33 [-7.41, -1.03]` | +11.3% | `0.0100` | 58.12s |
| `IN_SME` | `B2` (`38.35`) | `xgboost` | 386 | 34.16 | 21.06 | 56.83 | -17.21 | 87.0% / 49.0% | `-4.19 [-6.89, -1.36]` | +10.9% | `0.0090` | 27.61s |
| `IN_SME` | `B2` (`38.35`) | `lgbm` | 386 | 34.40 | 21.12 | 57.33 | -17.11 | 88.9% / 50.0% | `-3.95 [-6.66, -0.92]` | +10.3% | `0.0090` | 7.72s |
| `IN_SME` | `B2` (`38.35`) | `elastic_net` | 386 | 34.44 | 24.19 | 54.59 | -7.50 | 88.1% / 51.6% | `-3.91 [-6.55, -1.31]` | +10.2% | `0.0100` | 4.59s |
| `IN_SME` | `B2` (`38.35`) | `ridge_robust` | 386 | 35.04 | 25.47 | 55.05 | -6.63 | 79.8% / 52.0% | `-3.32 [-6.23, -0.20]` | +8.6% | `0.0230` | 4.58s |
| `IN_SME` | `B2` (`38.35`) | `linear_quantile` | 386 | 38.47 | 19.60 | 62.97 | -27.96 | 88.9% / 50.0% | `+0.12 [-2.76, +2.88]` | -0.3% | `0.5237` | 8.58s |

---

## 3. Ridge Instability Remediation (`IN_SME` `close` Controls)

Controlled diagnostics proved the `9.8e10`–`1.7e12` blowup resulted from unscaled raw subscription spikes interacting with median-imputed IQR=0 sparse columns and exponential target back-transformation:

1. **Original Ridge (`StandardScaler` + `z-target`, `alpha=10`):** `MAE 98,194,798,139.31`, `RMSE 1.73e12`, `Max |e| 33.71e12`, `Max OOD |z| 2601.7`.
2. **`+ RobustScaler` (`z-target`):** `MAE 1,616,231,375.55`, `RMSE 3.17e10`, `Max OOD |z| 71492.8` (IQR=0 on sparse columns defaults `RobustScaler` scale to `1.0`).
3. **`+ Fold sparse filter` (`min_cov=25%`, `StandardScaler`, `z-target`):** eliminates 9-digit blowup (`MAE 39.00`, `RMSE 110.96`, `Max OOD |z| 43.6`), leaving residual exp tail `Max Pred 1971.9%`.
4. **`+ Stable log1p deltas & ratios + RobustScaler + min_cov=25%` (`z-target`):** **`MAE 33.91` (`IN_MAIN 17.71`)**, `RMSE 55.26`, `Max |e| 361.3`, `Max Pred 103.4%`, `CI vs B1 -9.69 [-12.91, -6.29]` — completely resolves linear explosion without arbitrary clipping.
5. **`+ Direct percentage-point target` (`min_cov=25%`, `RobustScaler`):** `MAE 35.47`, `RMSE 55.35`, `Max Pred 109.1%`.
6. **Robust Ridge P0 (`alpha=50`, `min_cov=25%`, direct %):** `MAE 35.04`, `RMSE 55.05`, `Max |e| 351.8`, `CI vs B1 -8.56 [-12.19, -4.74]`.

---

## 4. Feature Ablations (`catboost`, `extra_trees`) & Multi-Stage / Multi-Seed Findings

- **Primary Signal Source ([`FEATURE_ABLATION_REPORT.md`](file:///home/darshan-200710/ipo-radar/docs/FEATURE_ABLATION_REPORT.md)):**
  - **`IN_MAIN`:** Gains come almost exclusively from **`F1` (subscription demand)**. Adding `F1` drops `catboost` MAE from `20.86` (`F0`) -> `15.87` (`F0+F1`, `+22.3%`); dropping `F1` (`F6 - F1`) degrades `catboost` to `18.96` (`+7.1%`) and `extra_trees` to `20.98` (`-2.8%`).
  - **`IN_SME`:** Both **`F1`** (`F0 39.69` -> `F0+F1 35.19`) and **`F4` historical regime** (`F0..F3 34.35` -> `F0..F4 32.68`; `F6 - F4` degrades RMSE `55.27 -> 57.39`) contribute materially.
  - **Coverage thresholds (`10% / 25% / 50% / 75%`):** `50%` and `75%` hurt `IN_SME` substantially (`catboost` `33.00` -> `37.39 / 39.72`) because key category demand features (`log_sub_retail` ~32% historical coverage, `log_sub_qib` ~5.5%) are pruned; `10%` and `25%` retain near-full performance (`IN_MAIN` `16.01 / 15.91`; `IN_SME` `33.23 / 33.63`).
  - **Live-inference compatibility (`F6_live_compatible`):** Excluding `sector`, `idx_ret_issue_window`, and `log_issue_size_usd_m` slightly **improves** `IN_MAIN` `catboost` (`16.10 -> 15.87`, `CI [-6.43, -2.71]`) and preserves `IN_SME` performance (`33.27`, `CI [-7.83, -2.00]`).
- **Multi-Stage (Phase C — `catboost`, `lgbm`, `xgboost`) & Honest Limitations:**
  - **`pre_open` fails acceptance criteria:** In `IN_MAIN`, all 3 challengers trail `B1` (`20.83–21.44` vs `20.42`, `p_holm=1.0`); in `IN_SME`, `xgboost` hits point `+5.0%` (`37.67`) but its bootstrap CI spans zero (`[-4.37, +0.32]`, `p_holm=0.1664`). Retain simple historical baselines at `pre_open`.
  - **`day1` & `day2`:** In `IN_SME`, `catboost` beats `B2` with adjusted significance (`day1`: `35.84`, `+9.7%`, `p_holm=0.0045`; `day2`: `34.65`, `+11.6%`, `p_holm=0.0015`). In `IN_MAIN`, `day1`/`day2` show `+5.1%`/`+5.7%` point gains (`catboost`) with CIs spanning zero (`p_holm=0.3778`/`0.2354`).
  - **`close` & `pre_listing (reused close)`:** All 3 GBDTs pass >= 10%–21.4% relative MAE improvement and `p_holm <= 0.004` overall; **`pre_listing` explicitly reuses `close`** and is never mislabeled as a separately trained stage.
  - **Regime Caveat (Per-Year `IN_SME` `2024–2025`):** In `IN_SME` `2024` (`n=117`) and `2025` (`n=12`), GBDTs trail `B2` (`catboost 2024: 55.14 vs 50.01 (-10.2%)`; `2025: 22.43 vs 20.86 (-7.6%)`) where `sub_total` is missing on historical rows (`112/117` in 2024, all 12 in 2025), and in `IN_MAIN` `2025` (`n=92`), `lgbm`/`xgboost` slightly trail `B1` (`13.18`/`13.75` vs `12.90`, `catboost 12.82`). Additionally, unbalanced directional accuracy remains low in `IN_SME` (`48.4%–52.0%` because `88.9%` of strict-PIT SME listings open positive).
- **Phase D Multi-Seed Stability (`seeds=[7, 8, 9, 10, 11]`, `close`):** Tight seed variance (`IN_MAIN`: `lgbm 15.97 ± 0.052`, `catboost 15.99 ± 0.126`; `IN_SME`: `catboost 33.38 ± 0.262`, `lgbm 34.41 ± 0.131`).

---

## 5. Compute Benchmark, Files Changed & Verification

- **Compute ([`COMPUTE_BENCHMARK.md`](file:///home/darshan-200710/ipo-radar/docs/COMPUTE_BENCHMARK.md)):** Total full Task 07B runtime = `2121.90s`. On `IN_SME` `close` single-fold / 5-fold microbenchmark: `lgbm` CPU (`0.2395s / 0.8975s`), `catboost` CPU (`0.6334s / 3.1618s`) vs GPU CUDA (`1.7911s / 7.0669s`), `xgboost` CPU (`0.4778s / 2.5092s`) vs GPU CUDA (`0.6014s / 3.4735s`), `ridge_robust` CPU (`0.1605s / 1.5939s`). **Local/Kaggle CPU strictly outperforms GPU** on `< 2,000`-row tabular folds; Kaggle GPU is **not justified**.
- **Exact rerun command:** `.venv/bin/python -m ipo_radar.model.benchmark_07b`
- **Files Created / Modified in Task 07B:**
  - Modified: [`pyproject.toml`](file:///home/darshan-200710/ipo-radar/pyproject.toml), [`walkforward.py`](file:///home/darshan-200710/ipo-radar/src/ipo_radar/model/walkforward.py), [`baselines.py`](file:///home/darshan-200710/ipo-radar/src/ipo_radar/model/baselines.py)
  - Created: [`feature_groups.py`](file:///home/darshan-200710/ipo-radar/src/ipo_radar/model/feature_groups.py), [`benchmark_07b.py`](file:///home/darshan-200710/ipo-radar/src/ipo_radar/model/benchmark_07b.py), [`reports_07b.py`](file:///home/darshan-200710/ipo-radar/src/ipo_radar/model/reports_07b.py), [`test_model_comparison_07b.py`](file:///home/darshan-200710/ipo-radar/tests/test_model_comparison_07b.py), [`MODEL_COMPARISON_REPORT.md`](file:///home/darshan-200710/ipo-radar/docs/MODEL_COMPARISON_REPORT.md), [`FEATURE_ABLATION_REPORT.md`](file:///home/darshan-200710/ipo-radar/docs/FEATURE_ABLATION_REPORT.md), [`COMPUTE_BENCHMARK.md`](file:///home/darshan-200710/ipo-radar/docs/COMPUTE_BENCHMARK.md), and [`TASK_07B.md`](file:///home/darshan-200710/ipo-radar/docs/handoffs/TASK_07B.md).
- **Private / Runtime Experiment Directory (untracked):** `/home/darshan-200710/.config/ipo-radar/experiments/task07b/` (no restricted parquet or row-level prediction artifacts committed).
- **Protected Checksums Verified Unchanged:**
  - `models/bundle.joblib`: `eae5ac9a311c458200041c50577425530035f9b0ec5d58dd2f40d549d9dff190`
  - `data/processed/ipos.audited-v2.parquet`: `9b319ffcd14c80ccc93b6903f5765f432bc0f545e13f0f0c4a2c02b8b64eeacb`

---

## 6. Remaining Limitations, Rollback & Task 07C Readiness

- **Remaining Limitations:** Prospective `v2` live soak telemetry is still pending (`Coverage records: 0` historically); `504` strict-PIT `IN_SME` rows lack schedule timestamps; missing `sub_total` degraded `2024–2025` SME performance below `B2`; `pre_open` shows no statistically supported ML edge over `B1`/`B2`; balanced directional accuracy in `IN_SME` remains near `~50%`.
- **Rollback Instructions:** Remove Task 07B standalone modules (`feature_groups.py`, `benchmark_07b.py`, `reports_07b.py`, `tests/test_model_comparison_07b.py`, generated `07B` docs/handoff), restore `git checkout -- pyproject.toml src/ipo_radar/model/walkforward.py src/ipo_radar/model/baselines.py`, and delete `/home/darshan-200710/.config/ipo-radar/experiments/task07b/`.
- **Task 07C Readiness Verdict: READY (Scoped & Bounded).**
  - Advance **`lgbm`** and **`catboost`** (with **`xgboost`** / **`extra_trees`** as secondary comparators, and `ridge_stable_log_ratios` as a linear sanity check) on **`F6_live_compatible`** features for **`close`** (`pre_listing` reused), plus `IN_SME` **`day1` / `day2`**, using **local CPU** (`30–50` bounded Optuna trials, estimated `~5–20 minutes`). Retain **`B1`/`B2`** at **`pre_open`** and handle missing-subscription SME regimes explicitly rather than forcing an ML forecast when core demand inputs are absent.
