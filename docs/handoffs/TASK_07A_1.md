# Task 07A.1 Handoff — Strict Temporal Validation and Benchmark Reconciliation

Completed `2026-12-12` on top of commit `5ee4fa1ab4e708009a694064cce50fa9d50b1679` (`HEAD`) with working-tree source fingerprint `src_tree_sha256=0afe74f7286a37de` (`63` Python files under `src/ipo_radar/`, `git_dirty=True`, `dirty_paths=60`). No Optuna searches were run, no Kaggle uploads were performed, no original source data was altered, and `models/bundle.joblib` (`sha256: eae5ac9a311c458200041c50577425530035f9b0ec5d58dd2f40d549d9dff190`) was not modified.

---

## 1. Temporal Leakage Audit Findings

Superseded Task 07A used `tr_all = rows[rows["_list_year"] < year]`, which permitted outcomes occurring **on or after** a test IPO's prediction cutoff when an IPO opened or closed in late December of `year - 1` and listed in January of `year` (or when a training IPO listed on the same calendar morning `10:00 IST` after a `09:45 IST` `pre_open` cutoff). Additionally, `504` `IN_SME` rows lacking schedule cutoffs (`cutoff_utc is None`) were silently mixed into `n=890` aggregate metrics.

| Segment | Year | Stage | Legacy n | Strict PIT n | Unknown cutoff | Cross-yr leaked IPOs | Confirmed Audited Examples |
|---|---|---|---|---|---|---|---|
| `IN_MAIN` | 2023 | `pre_open` | 53 | 53 | 0 | 1 | `IN_MAIN:53` (cutoff `2022-12-30` <= train `2022-12-30`, 1 row) |
| `IN_MAIN` | 2025 | `pre_open` | 92 | 92 | 0 | 1 | `IN_MAIN:20250107:Indo Farm Equipment Ltd.` (cutoff `2024-12-31` <= train `2024-12-31`, 1 row) |
| `IN_SME` | 2022 | `pre_open` / `day1` | 139 | 97 | 42 | 4 / 2 | `IN_SME:971`, `IN_SME:657`, `IN_SME:719` (`2021-12-30/31` vs `2021-12-31`, 2 rows) |
| `IN_SME` | 2023 | `pre_open` / `day1` / `day2` / `close` | 219 | 160 | 59 | 5 / 3 / 2 / 2 | **`IN_SME:871`** (`pre_open 2022-12-21`, **`close 2022-12-23`** vs train `2022-12-30`, 5–8 rows); `IN_SME:132`; `IN_SME:872` |
| `IN_SME` | 2024 | `pre_open` / `day1` / `day2` / `close` | 240 | 117 | 123 | 5 / 5 / 5 / 1 | **`IN_SME:451`** (`pre_open 2023-12-26`, **`close 2023-12-28`** vs train `2023-12-29`, 4–6 rows); `IN_SME:351`; `IN_SME:659` |
| `IN_SME` | 2025 | `pre_open..close` | 248 | 12 | 236 | 0 | — (`236` missing-schedule exclusions) |
| `IN_SME` | 2026* | `pre_open..close` | 44 | 0 | 44 | 0 | — (`44` missing-schedule exclusions) |

---

## 2. Strict Point-in-Time Validation Implementation

1. **Shared Strict PIT Infrastructure ([`walkforward.py`](file:///home/darshan-200710/ipo-radar/src/ipo_radar/model/walkforward.py)):**
   - Added [`outcome_timestamps_utc`](file:///home/darshan-200710/ipo-radar/src/ipo_radar/model/walkforward.py#L26), [`stage_cutoff_timestamps_utc`](file:///home/darshan-200710/ipo-radar/src/ipo_radar/model/walkforward.py#L33), [`strict_pit_train_mask`](file:///home/darshan-200710/ipo-radar/src/ipo_radar/model/walkforward.py#L51) (enforcing strict `<` so `None` and exact timestamp equality `==` are excluded), and [`iter_pit_cutoff_groups`](file:///home/darshan-200710/ipo-radar/src/ipo_radar/model/walkforward.py#L60) (splitting known-cutoff test rows into chronological `(cutoff_year, cutoff_month)` groups with conservative boundary `min(cutoff_utc in group)` and segregating unknown-cutoff rows separately).
   - Fixed [`run_walk`](file:///home/darshan-200710/ipo-radar/src/ipo_radar/model/walkforward.py#L172) to enforce conservative chronological fold boundaries (`outcome_utc < min(fold_cutoffs, Jan 1)`) on both `fit_vocab` and `tr_all`, eliminating cross-year leakage in downstream Task 07B / walk-forward comparisons while keeping 1 fit per `(year, stage, set)`.

2. **Strict PIT Baselines & Benchmark Reconciliation ([`baselines.py`](file:///home/darshan-200710/ipo-radar/src/ipo_radar/model/baselines.py)):**
   - Added [`_expanding_causal_predictions`](file:///home/darshan-200710/ipo-radar/src/ipo_radar/model/baselines.py#L283) (`B1` expanding median & `[q10, q90]`, `B5` expanding mean) and unified `_prepare_causal_history` so `B1`, `B2`, `B3`, `B4`, and `B5` all filter strictly `training_outcome_available_utc < prediction_cutoff_utc` and deduplicate by canonical `ipo_id`.
   - Parametric `B6` Ridge, `F.fit_vocab`, `SimpleImputer`, `StandardScaler`, `OneHotEncoder`, residual intervals, and fold regime thresholds (`vol_med`, `sub_med`, `size_med`) fit exclusively on `training_outcome_available_utc < min(group_cutoff_utc)` inside each `(cutoff_year, cutoff_month)` group, with canonical-duplicate filtering across train/test boundaries.
   - Excluded the `504` unknown-cutoff `IN_SME` rows from strict PIT tables and reported them separately in [`BASELINE_MODEL_REPORT.md`](file:///home/darshan-200710/ipo-radar/docs/BASELINE_MODEL_REPORT.md) §6.
   - Added working-tree source fingerprint (`_source_fingerprint()`) to reports and manifests, saved Task 07A.1 artifacts separately in `~/.config/ipo-radar/experiments/task07a_1/` (preserving prior `~/.config/ipo-radar/experiments/task07a/`), and recorded superseded Task 07A metrics as read-only audit reference.

3. **Coverage Report Alignment ([`eligibility.py`](file:///home/darshan-200710/ipo-radar/src/ipo_radar/model/eligibility.py) -> [`FEATURE_COVERAGE_REPORT.md`](file:///home/darshan-200710/ipo-radar/docs/FEATURE_COVERAGE_REPORT.md)):**
   - Updated title to Task 07A.1 and added an explicit note below the stage eligibility table documenting `341/341` `IN_MAIN` vs `386/890` strict-PIT and `504/890` unknown-cutoff `IN_SME` rows for `2022–2026`.

---

## 3. Before-and-After Benchmark Reconciliation (Task 07A Superseded vs Task 07A.1 Strict PIT)

| Scope | Stage | Old n | PIT n | Excl Unk | Old Winner (MAE) | PIT Winner (MAE) | Old B1 -> PIT B1 MAE | Old Cov80 -> PIT Cov80 | Old B6 MAE -> PIT B6 MAE | Old B6 RMSE -> PIT B6 RMSE |
|---|---|---|---|---|---|---|---|---|---|---|
| `IN_MAIN` | `pre_open` | 341 | 341 | 0 | `B2` (20.23) | `B2` (20.23) | 20.51 -> 20.42 | 78.9% -> 79.2% | 23.17 -> 22.01 | 31.34 -> 30.65 |
| `IN_MAIN` | `day1` | 341 | 341 | 0 | `B4` (20.34) | `B4` (20.34) | 20.51 -> 20.42 | 78.9% -> 79.2% | 21.63 -> 20.38 | 29.88 -> 28.64 |
| `IN_MAIN` | `day2` | 341 | 341 | 0 | `B4` (20.25) | `B4` (20.25) | 20.51 -> 20.42 | 78.9% -> 79.5% | 24.53 -> 21.17 | 42.93 -> 31.22 |
| `IN_MAIN` | `close` | 341 | 341 | 0 | `B4` (20.26) | `B6` (19.77) | 20.51 -> 20.41 | 78.9% -> 79.5% | 22.91 -> 19.77 | 61.62 -> 37.12 |
| `IN_SME` | `pre_open` | 890 | 386 | 504 | `B2` (34.59) | `B6` (37.88) | 36.47 -> 43.61 | 55.3% -> 54.1% | 35.76 -> 37.88 | 54.53 -> 57.61 |
| `IN_SME` | `day1` | 890 | 386 | 504 | `B2` (34.60) | `B6` (37.80) | 36.47 -> 43.61 | 55.3% -> 54.1% | 46.48 -> 37.80 | 224.03 -> 59.36 |
| `IN_SME` | `day2` | 890 | 386 | 504 | `B2` (34.39) | `B2` (39.20) | 36.47 -> 43.60 | 55.3% -> 54.1% | 49.29 -> 39.87 | 124.01 -> 66.10 |
| `IN_SME` | `close` | 890 | 386 | 504 | `B2` (34.03) | `B2` (38.35) | 36.47 -> 43.60 | 55.3% -> 54.1% | 56.34 -> 10858626419.55 | 179.43 -> 213338158777.52 |

*(Note: `pre_listing (reused close)` matches `close` identically at `n=341` `IN_MAIN` and `n=386` `IN_SME`. In `IN_MAIN`, **no baseline statistically beats `B1`** at 95% week CI `< 0` (`close` `B6` CI `[-3.75, +3.36]`). In `IN_SME`, removing the `504` lower-variance `2024–2026` unknown-cutoff rows shifts strict-PIT `IN_SME` `B1 MAE` from `36.47 -> 43.60` (`n=386`), while **`B2` (`-5.24` `[-8.85, -1.57]` at `close`)** and `B6` (`pre_open` `[-8.67, -2.74]`, `day1` `[-9.13, -2.67]`) beat `B1` with 95% week CI `< 0`. Runtime increased from `14.938s` to `116.237s` due to ~monthly strict-PIT `Vocab`/`F.design`/Ridge fits across all `(cutoff_year, cutoff_month)` folds.)*

---

## 4. Ridge Regression `IN_SME` `close` Investigation

- **Observed strict PIT `IN_SME` `close` (`n=386`):** `MAE = 10,858,626,419.55`, `RMSE = 213,338,158,777.52`, `MedAE = 25.25`, with `2` extreme predictions (`> 500%`): `IN_SME:816` (`2022`, `y=71.43%`, `pred=+4.19e12%`) and `IN_SME:345` (`2022`, `y=90.00%`, `pred=+1,667.41%`). Excluding those `2` rows diagnostically drops `MAE` to `37.76` and `RMSE` to `61.47` (no clipping or evaluation-year tuning was added).
- **Verified Root Causes:**
  1. **Post-imputation variance collapse on ultra-sparse `_d1`/`_d2`/`_close` ratios & deltas:** Features missing in `96–99%` of training rows are constant-median imputed before `StandardScaler()`, shrinking `std` by ~10x. In `IN_SME:816`, `ratio_retail_qib_d2` and `ratio_nii_qib_d2` hit `+1,165` and `+1,033` standard deviations; in 2023 `IN_SME:336` (under superseded split), `delta_sub_qib_d1_d2` (`7/834` non-null) hit `+167` standard deviations.
  2. **Heavy-tailed raw features + exponential `from_model_scale` (`100*(exp(z)-1)`) amplification:** Linear `z_hat` predictions (`z_hat = 2.9–24.5` vs `z_tr_max = 1.466`) explode exponentially upon back-transformation.
  3. **Rare categories ruled out:** Top error contributors in all inspected cases were continuous numeric delta/ratio features, not one-hot categorical indicators.

---

## 5. Tests & Verification

- `git diff --check`: passed (`0` errors)
- Targeted Task 07A.1 suite (`tests/test_model_baselines.py`, `tests/test_model_evaluate.py`, `tests/test_model_pit_features.py`, `tests/test_model_predict.py`, `tests/test_model_features.py`, `tests/test_label_audit.py`): **`106 passed in 210.02s`** (covers Dec open / Jan list, Dec close / Jan list, same-day morning listing vs `pre_open`, exact equality `==` vs `1s` prior, unknown schedules & missing cutoffs segregated from strict PIT, future label + `Vocab` mutation invariance, and canonical duplicate isolation).
- CLI regeneration: `.venv/bin/python -m ipo_radar.model.baselines` exited `0` (`runtime: 116.237s`), writing [`BASELINE_MODEL_REPORT.md`](file:///home/darshan-200710/ipo-radar/docs/BASELINE_MODEL_REPORT.md), [`FEATURE_COVERAGE_REPORT.md`](file:///home/darshan-200710/ipo-radar/docs/FEATURE_COVERAGE_REPORT.md), and `~/.config/ipo-radar/experiments/task07a_1/`.
- Full Python suite (`env -u TERM .venv/bin/python -m pytest -q`): see final task response for the post-final-edit full run outcome.

---

## 6. Rollback & Task 07B Readiness Decision

- **Rollback:** Revert changes in [`walkforward.py`](file:///home/darshan-200710/ipo-radar/src/ipo_radar/model/walkforward.py), [`baselines.py`](file:///home/darshan-200710/ipo-radar/src/ipo_radar/model/baselines.py), [`eligibility.py`](file:///home/darshan-200710/ipo-radar/src/ipo_radar/model/eligibility.py), and [`test_model_baselines.py`](file:///home/darshan-200710/ipo-radar/tests/test_model_baselines.py), and remove [`TASK_07A_1.md`](file:///home/darshan-200710/ipo-radar/docs/handoffs/TASK_07A_1.md).
- **Readiness Decision — READY FOR TASK 07B:** Cross-calendar-year leakage and unknown-cutoff mixing are eliminated across both baseline benchmarking and `walkforward` infrastructure (`training_outcome_available_utc < prediction_cutoff_utc`). Task 07B can proceed on local CPU using [`walkforward.iter_pit_cutoff_groups`](file:///home/darshan-200710/ipo-radar/src/ipo_radar/model/walkforward.py#L60), [`walkforward.strict_pit_train_mask`](file:///home/darshan-200710/ipo-radar/src/ipo_radar/model/walkforward.py#L51), and strict-PIT baselines (`B1` for `IN_MAIN`; `B2` / `B6-pre_open` for `IN_SME`).
