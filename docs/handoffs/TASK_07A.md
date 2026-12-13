# Task 07A Handoff — Baseline Evaluation and Dataset Eligibility Analysis

Completed `2026-12-12` on top of commit `5ee4fa1ab4e708009a694064cce50fa9d50b1679` (`HEAD`) with pre-existing uncommitted Tasks 04.1, 05, and 06 changes preserved untouched. No Optuna searches were run, no Kaggle uploads were performed, and `models/bundle.joblib` was not modified.

## 1. Implementation Summary

1. **Consistent `pre_listing` Integration Across Inference, Analysis, Rendering, Replay, and Evaluation:**
   - Added `requested_as_of: str | None = None`, `is_reused_estimate: bool = False`, and `source_stage: str | None = None` to [`Prediction`](file:///home/darshan-200710/ipo-radar/src/ipo_radar/schema.py) and [`ModelView`](file:///home/darshan-200710/ipo-radar/src/ipo_radar/cli/analysis.py).
   - Added [`cutoff_stage_features`](file:///home/darshan-200710/ipo-radar/src/ipo_radar/model/features.py) mapping `"pre_listing"` to `stage_features("close")` while keeping `stage_features("pre_listing")` invalid (`ValueError`) for trained-stage bundle validation.
   - Updated [`choose_stage`](file:///home/darshan-200710/ipo-radar/src/ipo_radar/model/predict.py) (`status == "listing_today"` -> `"pre_listing"`) and [`predict`](file:///home/darshan-200710/ipo-radar/src/ipo_radar/model/predict.py) (`as_of in CUTOFF_STAGES`) so explicit `pre_listing` requests evaluate the trained `"close"` model stage and explicitly populate `as_of="close"`, `requested_as_of="pre_listing"`, `is_reused_estimate=True`, `source_stage="close"`, and `REUSED_CLOSE_CAVEAT`.
   - Updated [`show_view` / `_model`](file:///home/darshan-200710/ipo-radar/src/ipo_radar/cli/render.py) to display `source stage: close (reused at pre_listing; not a newly trained pre_listing model)`.

2. **Dataset Eligibility & Feature Coverage Module ([`eligibility.py`](file:///home/darshan-200710/ipo-radar/src/ipo_radar/model/eligibility.py) -> [FEATURE_COVERAGE_REPORT.md](file:///home/darshan-200710/ipo-radar/docs/FEATURE_COVERAGE_REPORT.md)):**
   - Loads exclusively via `label_audit.load_training_parquet(config.IPOS_PARQUET)` (`task04.1-v2`).
   - Separates primary India segments (`IN_MAIN`, `IN_SME`) from international challenger rows (`US`, `HK`, `OTHER`).
   - Reports total/valid/excluded observations, eligibility by year (`2018–2026`) and by prediction stage (with coincident stage counts), all `86` implemented features (missingness overall, per India segment, 2022–2026 missingness, unique counts, live feed status), constant/near-constant features, source-regime & year-by-year availability shifts, and observational high-correlation pairs (`|r| >= 0.85`).

3. **Temporal Baseline Benchmark Engine ([`baselines.py`](file:///home/darshan-200710/ipo-radar/src/ipo_radar/model/baselines.py) -> [BASELINE_MODEL_REPORT.md](file:///home/darshan-200710/ipo-radar/docs/BASELINE_MODEL_REPORT.md)):**
   - Implements expanding chronological walk-forward evaluation (`2022–2026`, `2026` partial) over identical evaluation rows per `(scope, stage)` for `B0` (zero return), `B1` (expanding segment median), `B2/B3/B4` (causal rolling median of previous `10/20/50` completed same-segment IPOs with `listing_open_utc < cutoff_utc` and missing-cutoff fallback to `B1`), `B5` (expanding segment mean), and `B6` (regularized `Ridge(alpha=10.0)` with strictly fold-fitted vocabulary, imputation, scaling, and `to_model_scale` target transform).
   - Evaluates `pre_listing` explicitly as `reused_from="close"` without misrepresenting it as a newly trained pre-listing model.
   - Computes MAE, MedAE, RMSE, mean signed error (bias), directional accuracy (strict sign tie rule: `0.0` counts wrong unless `y == 0`), 80% interval coverage, `p50/p90` absolute error, worst-decile MAE, paired MAE difference vs `B1` with 95% listing-week block bootstrap CIs (`n >= 30`, `>= 10` weeks, 2,000 resamples), yearly breakdowns, historical regime slices (thresholds fit strictly on each training fold), and fallback accounting.
   - Persists machine-readable metrics and private paired predictions to scratch storage (`~/.config/ipo-radar/experiments/task07a/`) and refuses writes into `config.MODELS`.

## 2. Files Created and Modified

### Created
- [`src/ipo_radar/model/eligibility.py`](file:///home/darshan-200710/ipo-radar/src/ipo_radar/model/eligibility.py)
- [`src/ipo_radar/model/baselines.py`](file:///home/darshan-200710/ipo-radar/src/ipo_radar/model/baselines.py)
- [`docs/FEATURE_COVERAGE_REPORT.md`](file:///home/darshan-200710/ipo-radar/docs/FEATURE_COVERAGE_REPORT.md)
- [`docs/BASELINE_MODEL_REPORT.md`](file:///home/darshan-200710/ipo-radar/docs/BASELINE_MODEL_REPORT.md)
- [`docs/handoffs/TASK_07A.md`](file:///home/darshan-200710/ipo-radar/docs/handoffs/TASK_07A.md)
- [`tests/test_model_baselines.py`](file:///home/darshan-200710/ipo-radar/tests/test_model_baselines.py)

### Modified
- [`src/ipo_radar/schema.py`](file:///home/darshan-200710/ipo-radar/src/ipo_radar/schema.py)
- [`src/ipo_radar/model/features.py`](file:///home/darshan-200710/ipo-radar/src/ipo_radar/model/features.py)
- [`src/ipo_radar/model/predict.py`](file:///home/darshan-200710/ipo-radar/src/ipo_radar/model/predict.py)
- [`src/ipo_radar/cli/analysis.py`](file:///home/darshan-200710/ipo-radar/src/ipo_radar/cli/analysis.py)
- [`src/ipo_radar/cli/render.py`](file:///home/darshan-200710/ipo-radar/src/ipo_radar/cli/render.py)
- [`tests/test_model_predict.py`](file:///home/darshan-200710/ipo-radar/tests/test_model_predict.py)
- [`tests/test_model_pit_features.py`](file:///home/darshan-200710/ipo-radar/tests/test_model_pit_features.py)

### Scratch Artifacts Written Outside Git Tree
- `~/.config/ipo-radar/experiments/task07a/paired_predictions.parquet`
- `~/.config/ipo-radar/experiments/task07a/aggregate_metrics.json`
- `~/.config/ipo-radar/experiments/task07a/eligibility_summary.json`
- `~/.config/ipo-radar/experiments/task07a/run_manifest.json`

## 3. Dataset Eligibility & Feature Coverage Findings

Source: [FEATURE_COVERAGE_REPORT.md](file:///home/darshan-200710/ipo-radar/docs/FEATURE_COVERAGE_REPORT.md) (`data_hash=cf5d68dc`, `task04.1-v2`, `feature_schema_version=2026.06-v2`).

- **Overall dataset:** `4,933` total records -> `3,569` valid & eligible opening labels, `1,364` excluded (`list_open_gain_pct` missing/placeholder/unresolved).
- **Primary India benchmark (`IN_MAIN` + `IN_SME`):** `2,787` total, `2,193` eligible opening labels:
  - `IN_MAIN`: `1,029` total, `608` eligible (`421` excluded), `13` missing schedule, `12` missing market context, `148` missing `sub_total`, `301` have Day-1, `305` have Day-2. Eval window `2022–2026`: `341` eligible (`24 + 53 + 86 + 92 + 86` in 2026 partial), `341/341` have schedule cutoffs.
  - `IN_SME`: `1,758` total, `1,585` eligible (`173` excluded), `854` missing schedule, `850` missing market context, `1,083` missing `sub_total`, `489` have Day-1, `491` have Day-2 (`7` coincident `day2`/`close` overall, `0` in 2022–2026). Eval window `2022–2026`: `890` eligible (`139 + 219 + 240 + 248 + 44` in 2026 partial), of which **`386`** have schedule cutoffs and **`504`** fall back due to missing schedule (`2024–2026` SME sources omit bid dates and `sub_total`).
- **International challenger scope (outside primary India benchmark):** `US` (`1,721` total, `1,093` eligible), `HK` (`323` total, `283` eligible), `OTHER` (`102` total, `0` eligible).
- **Constant / near-constant & source shifts (`86` features):**
  - `log_issue_size_usd_m` is `100%` missing in India (`IN_MAIN` & `IN_SME`), while `log_sub_snii`, `log_sub_bnii`, and `log_sub_shareholder` are `100%` missing in `IN_SME`. `market` is constant (`1` unique value) within single-segment scopes; `exchange` is near-constant (`97.3%` dominant) in `IN_MAIN`.
  - Upstream source regimes strongly govern missingness: `aman` / `aman_sme` omit schedules, price bands, sectors, and `_d1`/`_d2`; `sector` drops to `0%` in `2025–2026` India history and is `NaN` in live feeds. No features were automatically dropped via full-dataset correlation (`60` pairs `|r| >= 0.85` in `IN_MAIN`, `77` in `IN_SME`).

## 4. Baseline Benchmark Results (`2022–2026`, `2026` Partial)

Source: [BASELINE_MODEL_REPORT.md](file:///home/darshan-200710/ipo-radar/docs/BASELINE_MODEL_REPORT.md). All years `2022–2026` are previously inspected retrospective development evidence.

### Primary Segment & Stage Winners

| Segment | Stage | n | Strongest Baseline | Best MAE (pp) | B1 MAE (pp) | Winner - B1 (95% week CI) | Beats B1 (`CI < 0`) |
|---|---|---|---|---|---|---|---|
| `IN_MAIN` | `pre_open` | 341 | `B2` (rolling 10) | 20.23 | 20.51 | -0.28 [-1.33, +0.76] | no |
| `IN_MAIN` | `day1` | 341 | `B4` (rolling 50) | 20.34 | 20.51 | -0.17 [-1.13, +0.75] | no |
| `IN_MAIN` | `day2` | 341 | `B4` (rolling 50) | 20.25 | 20.51 | -0.26 [-1.24, +0.66] | no |
| `IN_MAIN` | `close` | 341 | `B4` (rolling 50) | 20.26 | 20.51 | -0.25 [-1.21, +0.67] | no |
| `IN_MAIN` | `pre_listing (reused close)` | 341 | `B4` (rolling 50) | 20.26 | 20.51 | -0.25 [-1.21, +0.67] | no |
| `IN_SME` | `pre_open` | 890 | `B2` (rolling 10) | 34.59 | 36.47 | -1.88 [-3.41, -0.29] | yes |
| `IN_SME` | `day1` | 890 | `B2` (rolling 10) | 34.60 | 36.47 | -1.87 [-3.41, -0.29] | yes |
| `IN_SME` | `day2` | 890 | `B2` (rolling 10) | 34.39 | 36.47 | -2.08 [-3.61, -0.53] | yes |
| `IN_SME` | `close` | 890 | `B2` (rolling 10) | 34.03 | 36.47 | -2.45 [-4.06, -0.80] | yes |
| `IN_SME` | `pre_listing (reused close)` | 890 | `B2` (rolling 10) | 34.03 | 36.47 | -2.45 [-4.06, -0.80] | yes |

*(Non-primary challenger `POOLED_INDIA`, `n=1,231`: `B4` `30.90` `pre_open` and `30.94` `close` vs `B1` `32.02`.)*

### Key Diagnostic & Regime Observations
- **Mainboard (`IN_MAIN`):** Zero-return `B0` (`MAE 23.02`, `0.0%` directional accuracy under strict tie rule) underperforms `B1` (`MAE 20.51`, `78.0%` dir acc, `78.9%` 80% coverage). Rolling medians (`B2/B4`) trim MAE only by `0.17–0.28` pp with CIs spanning zero (`no` statistically significant gain over `B1`). Unregularized/L2-light `B6` Ridge hurts overall MAE (`23.17` `pre_open`, `22.91` `close`, `RMSE=61.62`), though it lowers error in `IN_MAIN` high-volatility (`19.93` vs `B1 23.31`), large-issue (`16.70` vs `B1 19.87`), and partial `2026*` (`13.85` vs `B1 18.09`) subsets at `close`.
- **SME (`IN_SME`):** `B2` (rolling 10) consistently outperforms `B1` (`-1.87` to `-2.45` pp MAE, 95% week CIs strictly `< 0`) because SME listing premia trended strongly across `2022–2024` (`B1` MAE `44.37`, bias `-40.67`) before cooling sharply in `2025–2026*` (`B1` MAE `20.31`, bias `-3.61`). `B6` Ridge destabilizes on `IN_SME` `day1+` sparse/heavy-tailed subscription features (`close` MAE `56.34`, RMSE `179.43`, worst-decile MAE `315.9`), confirming that Task 07B requires nonlinear / tree-based / Huber or quantile models rather than vanilla OLS/Ridge scaling.

## 5. Task 07B Feature Readiness & Resource Estimate

- **High historical + live readiness:** `log_issue_size_m`, `lot_size`, `listing_month`, `listing_weekday`, `timestamp_reliability`, missingness flags, and stage subscription multiples (`log_sub_total`, `log_sub_retail`, `log_sub_qib` in `IN_MAIN`).
- **Schedule-gated features (`100%` of 2022–2026 `IN_MAIN`, `43.4%` (`386/890`) of 2022–2026 `IN_SME`, `~100%` live):** trailing index returns/volatility/drawdown, VIX, `hist_ipo_*` regime stats, and schedule-normalized demand velocity/momentum.
- **Exclude or isolate inside Task 07B folds rather than using global filters:** `log_issue_size_usd_m` (non-India only), `sector` (absent `2025–2026` & live), `log_sub_snii`/`bnii`/`employee`/`shareholder` in `IN_SME` (`0%` coverage).
- **Observed cost & Task 07B estimate:** Full Task 07A benchmark runtime was **`14.938s`** across `15` `(scope, year)` folds (mean primary fold `0.670s`, max `0.859s` on `12` logical CPUs). Running 8–9 model families across `IN_MAIN` & `IN_SME` x 5 years x 4 stages without Optuna tuning is estimated at **`~2–8 minutes`** on local CPU.

## 6. Exact Reproducible Command

```bash
.venv/bin/python -m ipo_radar.model.baselines
```

## 7. Verification Summary & Production Guard

- Verified `models/bundle.joblib` (`2026-11-02 12:27:15`, `26,445,101` bytes, `sha256: eae5ac9a311c458200041c50577425530035f9b0ec5d58dd2f40d549d9dff190`) and `data/processed/ipos.audited-v2.parquet` (`sha256: 9b319ffcd14c80ccc93b6903f5765f432bc0f545e13f0f0c4a2c02b8b64eeacb`) are unmodified.
- Final post-edit test suite, GUI build, and diff checks are recorded in the final task response.

## 8. Rollback Instructions

1. Remove Task 07A new files:
   `rm -f src/ipo_radar/model/eligibility.py src/ipo_radar/model/baselines.py docs/FEATURE_COVERAGE_REPORT.md docs/BASELINE_MODEL_REPORT.md docs/handoffs/TASK_07A.md tests/test_model_baselines.py`
2. Revert `pre_listing` / test edits carefully (preserving Tasks 04.1/05/06 changes in `predict.py`, `features.py`, `schema.py`, `cli/`):
   inspect `git diff` on those 7 files before discarding Task 07A hunks.

## 9. Task 07B Readiness Assessment

**READY** — Dataset eligibility audit, all-86 feature coverage report, `pre_listing` reuse parity, causal expanding benchmarks `B0–B6`, private scratch artifacts, and regression tests are complete. Proceed to **Task 07B (Model Comparison and Feature Ablation on Local CPU)** using `B1` (`IN_MAIN`) and `B2` (`IN_SME`) as the statistical bar to beat (`95%` listing-week block bootstrap CI strictly `< 0`).
