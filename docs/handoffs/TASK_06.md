# Task 06 Handoff — Leakage-Safe Feature Engineering

Completed `2026-12-12` on top of commit `5ee4fa1ab4e708009a694064cce50fa9d50b1679` (`HEAD`) with pre-existing uncommitted Task 04.1 / Task 05 working-tree modifications preserved intact.

## 1. Implementation Summary

Built a deterministic, reproducible, point-in-time feature engineering pipeline for Indian mainboard (`IN_MAIN`) and SME (`IN_SME`) IPOs (while preserving global segment compatibility) using the audited v2 training loader (`task04.1-v2`, `ipos.audited-v2.parquet`, `data_hash=cf5d68dc`):

1. **Prediction Cutoff Engine (`src/ipo_radar/model/cutoffs.py`):**
   - Implemented explicit `Asia/Kolkata` (IST) and UTC cutoff resolution for all 5 prediction stages: `pre_open` (`09:45 IST`), `day1` (`17:30 IST`), `day2` (`17:30 IST`), `close` (`18:00 IST`), and `pre_listing` (`09:00 IST`), plus causal outcome availability `listing_outcome_available_utc` (`10:00 IST` on `listing_date`).
   - Explicitly handles weekends and exchange holidays (`trading_days_between`, `bidding_day_index`), extended bidding (`>3` sessions, computing actual post-day2 elapsed sessions), shortened 1-day/2-day bidding (`day2` skipped on 1-day issues; coincident `day2`/`close` flagged), coincident `close`/`pre_listing`, and missing/unknown schedules (`unknown_schedule` / `legacy_unknown`).
   - Implemented pure offline snapshot replay (`replay_snapshots_as_of`) filtering strictly on `observed_at_utc <= as_of_utc`, resolving event priority (`legacy < observation < late_arrival < correction`), preserving true `0.0` readings, keeping missing readings as `NaN`/`None`, and emitting `ReplayQuality` diagnostics without importing `ipo_radar.live` or `sqlite3`.

2. **Versioned Feature Registry & Eligibility Gate (`src/ipo_radar/model/registry.py`):**
   - Registered all `102` candidate features (`86` implemented, `16` explicitly deferred) under `FEATURE_SCHEMA_VERSION = "2026.06-v2"` with dtype, mathematical definition, source, unit, earliest availability, permitted stages, missing-value policy, historical coverage, and leakage risk.
   - Enforced `validate_stage_eligibility(stage, features)` across `features.stage_features`, `features.build_features`, and `predict.validate_bundle` so deferred, unknown, GMP-bearing, or future-stage features fail loudly.

3. **Leakage-Safe Feature Families & Training/Inference Parity (`src/ipo_radar/model/features.py`, `src/ipo_radar/data/context.py`):**
   - **A. Structure (`8` features):** `log_issue_size_usd_m`, `log_issue_size_m`, `log_price_ref` (band midpoint only; never `issue_price`), `price_band_width_pct`, `lot_size`, `log_min_retail_ticket`, `fresh_issue_pct`, `ofs_pct`.
   - **B. Subscription Demand (`22` features across `day1`, `day2`, `close`):** all category log-multiples (`qib`, `nii`, `snii`, `bnii`, `retail`, `employee`, `shareholder`, `total`) and QIB ratios (`ratio_retail_qib*`, `ratio_nii_qib*`).
   - **C. Demand Dynamics (`22` features across `day1`, `day2`, `close`):** category-wise absolute deltas (`delta_sub_*`), log subscription growth (`log_growth_sub_*`), schedule-normalized momentum (`momentum_sub_total_d1_d2`), retail vs institutional divergence (`divergence_retail_qib_*`), institutional participation ratios & shifts (`qib_vs_total_*`, `delta_qib_vs_total_*`), schedule-normalized final-session velocity (`final_session_velocity_total`), and demand acceleration (`demand_accel_total`), keeping time-normalized velocities `NaN` when schedule dates are absent or shortened (`bidding_days <= 2`).
   - **D. Market Conditions (`7` features):** added `idx_ret_10d` and 60-session trailing drawdown `idx_drawdown_60d` to `data/context.py` (`compute_extended_market_features` + `live_context`), joining strictly on completed sessions before `open_date` (or `listing_date` at `pre_listing`), alongside `idx_ret_5d`, `idx_ret_20d`, `idx_vol_20d`, `vix_level`, and `close`-only `idx_ret_issue_window`.
   - **E. Historical IPO Regime (`7` features):** `hist_ipo_ret_mean_5`, `hist_ipo_ret_mean_10`, `hist_ipo_ret_mean_20`, `hist_ipo_ret_median_20`, `hist_ipo_discount_freq_20`, `hist_ipo_ret_std_20`, and `hist_ipo_sub_median_20`, computed strictly per segment (`IN_MAIN`, `IN_SME`, `GLOBAL`), deduplicated on canonical issue ID (`canonical_ipo_id`, collapsing `#2`/`#3` aliases), and filtered strictly to `listing_open_utc < row_cutoff_utc`.
   - **F. Data Quality (`14` features) + Calendar (`3`) + Identity (`3`):** missing-category and missing-band/schedule flags, stage observation counts (`obs_count_day1`, `obs_count_day2`, `obs_count_close`), `timestamp_reliability`, and schedule-aware coverage-gap indicators (`coverage_gap_d1_d2_flag`, `coverage_gap_count`).
   - **Parity & Schema Enforcement:** Unified `design`, `build_features`, `live_to_row`, and `replay_to_row` through `_all_features`; added `feature_schema_version` to `Bundle` (`model/bundle.py`) and enforced version + stage eligibility validation in `model/predict.py`; updated `model/kaggle_job.py` kernel template to mount `indices.parquet` via `config.INDICES_PARQUET`; eliminated future `Vocab` leakage in `fitting.inner_oof` and `tune._fold_matrices` and added duplicate canonical ID fold filtering (`walkforward.filter_duplicate_fold_rows`, `search._cache`).

4. **Feature Quality Report (`src/ipo_radar/model/feature_report.py` -> `docs/FEATURE_REPORT.md`):**
   - Generated `docs/FEATURE_REPORT.md` directly from `ipos.audited-v2.parquet` and `indices.parquet` with no predictive improvement claims.

## 2. Files Modified and Created

### Created in Task 06
- `src/ipo_radar/model/cutoffs.py`
- `src/ipo_radar/model/registry.py`
- `src/ipo_radar/model/feature_report.py`
- `docs/FEATURE_REPORT.md`
- `docs/handoffs/TASK_06.md`
- `tests/test_model_pit_features.py`

### Modified in Task 06
- `src/ipo_radar/data/context.py`
- `src/ipo_radar/model/features.py`
- `src/ipo_radar/model/bundle.py`
- `src/ipo_radar/model/predict.py`
- `src/ipo_radar/model/fitting.py`
- `src/ipo_radar/model/walkforward.py`
- `src/ipo_radar/model/train.py`
- `src/ipo_radar/model/search.py`
- `src/ipo_radar/model/tune.py`
- `src/ipo_radar/model/kaggle_job.py`

*(Pre-existing uncommitted Task 04.1 / Task 05 changes in `cli/`, `live/`, `gui/`, `data/build.py`, `data/label_audit.py`, `model/evaluate.py`, `model/experiments.py`, `model/kaggle.py`, `model/release.py`, and `models/bundle.joblib` were left untouched.)*

## 3. Feature Definitions & Data Coverage

- **Dataset audited:** `4,933` records, `61` raw columns, `3,569` usable opening labels (`task04.1-v2`, `data_hash=cf5d68dc`).
- **Candidate totals:** `102` candidates (`86` implemented, `16` deferred).
  - Model stages (`F.STAGES`): `pre_open=30`, `day1=39`, `day2=58`, `close=86`.
  - Cutoff stages (`cutoffs.CUTOFF_STAGES`): includes `pre_listing` (reusing `close` feature schema with `pre_listing` cutoff & market context).
- **Mean non-null feature availability by stage and market (`docs/FEATURE_REPORT.md`):**
  - `pre_open`: `IN_MAIN 68.6%`, `IN_SME 51.8%`, `US 31.1%`, `HK 30.0%`, `OTHER 26.7%`, `ALL 46.1%`
  - `day1`: `IN_MAIN 63.6%`, `IN_SME 46.9%`, `ALL 42.5%`
  - `day2`: `IN_MAIN 57.0%`, `IN_SME 40.2%`, `ALL 36.1%`
  - `close`: `IN_MAIN 57.1%`, `IN_SME 37.4%`, `ALL 34.5%`
  - `pre_listing`: `IN_MAIN 60.0%`, `IN_SME 42.8%`, `ALL 41.1%`
- **Constant / all-missing check:** `0` constant or all-missing features across `ALL` (`n=4,933`); `1` all-missing feature in India-only (`log_issue_size_usd_m`, which carries USD amounts for US listings while India uses `log_issue_size_m`).
- **Highly correlated pairs (`|r| >= 0.85`):** `58` pairs across `ALL`, `56` pairs in India (`IN_MAIN` + `IN_SME`).

## 4. Leakage Prevention Evidence

1. **Future subscription & stage isolation:** `asof_expand` blanks all later `STAGE_RAW` columns (`day1` cannot see `_d2`, `_d3`, `SUB_COLS`, `issue_price`, or `idx_ret_issue_window`; `pre_open` cannot see `day1`+); `registry.validate_stage_eligibility` rejects any later-stage or deferred feature.
2. **Listing outcome isolation:** `design()` without `history` ignores target columns completely; `compute_historical_regime(..., history=...)` filters strictly `listing_open_utc < row_cutoff_utc` and excludes matching `canonical_ipo_id`, preventing an IPO's own or future listing returns from entering its features.
3. **Market data isolation:** `context.add_context`, `compute_extended_market_features`, and `live_context` look up index closes strictly `< open_date` (or `< listing_date` at `pre_listing`); `idx_ret_issue_window` is restricted to `close`/`pre_listing`.
4. **Late corrections & replay:** `cutoffs.replay_snapshots_as_of` filters strictly on `observed_at_utc <= as_of_utc`; late arrivals/corrections observed after a cutoff cannot contaminate earlier snapshots even when back-dated via `source_time` or `session_date_ist`.
5. **Vocabulary, calibration, and fold isolation:** `fit_vocab` runs exclusively on training folds (`walkforward.run_walk`, `search._cache`, `fitting.inner_oof`, `tune._fold_matrices`), and `walkforward.filter_duplicate_fold_rows` / `canonical_ipo_id` prevent `#2`/`#3` duplicate IPO records from straddling folds or double-counting in regime windows.
6. **Artifact versioning:** `Bundle.feature_schema_version` (`"2026.06-v2"`) is validated before inference in `predict.validate_bundle`, rejecting incompatible bundles.

## 5. Tests Executed and Results

| Check | Command | Outcome |
|---|---|---|
| Task 06 regression tests | `env -u TERM .venv/bin/python -m pytest -q tests/test_model_pit_features.py` | **13 passed in 3.12s** |
| Model, context & GMP-retirement suite | `env -u TERM .venv/bin/python -m pytest -q tests/test_model_features.py tests/test_model_design.py tests/test_model_predict.py tests/test_model_train.py tests/test_model_evaluate.py tests/test_model_search.py tests/test_model_tune.py tests/test_context.py tests/test_gmp_retired.py` | **163 passed in 160.70s** |
| Full Python test suite | `env -u TERM .venv/bin/python -m pytest -q` | **757 passed in 230.51s (0:03:50)** |
| GUI server tests & build | `(cd gui && node --test server/index.test.mjs && npm run build)` | **4/4 server tests passed (`9.50s`); `tsc --noEmit && vite build` passed (31 modules, `153ms`)** |
| CLI JSON contracts & help flags (offline) | `.venv/bin/ipo live --json`, `show TONBO --json`, `timeline TONBO --json`, `doctor --json` (validated via `schema.validate_contract`), `train --help`, `eval --help` | **All contracts (`list`, `detail`, `timeline`, `health`) valid; `train --help` & `eval --help` exited 0** |
| Feature report generation | `.venv/bin/python -m ipo_radar.model.feature_report` | **Passed; wrote `docs/FEATURE_REPORT.md` (`86` impl, `16` deferred)** |
| Snapshot readiness dry-run | `.venv/bin/python -m ipo_radar.live.snapshots --check-readiness` | **`READY` (`dry_run=True`, `network_calls=0`, `rows=968`, `coverage_rows=0`)** |
| Diff formatting check | `git diff --check` | **Passed (0 errors)** |

## 6. Performance Measurements

Measured on `4,933` audited records (`ipos.audited-v2.parquet` + `indices.parquet`):
- `F.asof_expand(base, history=base, indices=idx)` across all 4 stages (`19,732` expanded rows): **`0.894s`**
- `F.design(...)` across all 4 stages: **`0.470s`**
- End-to-end `feature_report.generate_feature_report()` (load + expand + 5 cutoff matrices + correlation/missingness stats + Markdown write): **`2.426s`**

## 7. Deferred Features (`16`)

Explicitly deferred and blocked by `registry.validate_stage_eligibility`:
- **RHP Valuation / Financials / Anchor (`10`):** `log_mcap_issue_usd_m`, `pe_issue`, `roe`, `roce`, `debt_equity`, `revenue_growth_pct`, `pat_margin_pct`, `is_loss_making`, `anchor_pct`, `n_underwriters` (`0.0%` historical & live coverage).
- **Intraday Demand Dynamics (`2`):** `intraday_velocity_total`, `intraday_velocity_qib` (`0.0%` historical intraday timestamps; prospective v2 soak pending).
- **Sector Market Return (`1`):** `sector_ret_20d` (no sectoral index series in `indices.parquet`; `0%` live & 2025-2026 India sector coverage).
- **Post-Close Offer Price vs Band (`1`):** `final_price_vs_band_pct` (`issue_price` is `None` during live closing-day bidding, causing train/live mismatch).
- **Live Snapshot Age / Staleness (`2`):** `source_age_hours`, `is_stale_data_flag` (computed in `cutoffs.ReplayQuality` diagnostics; deferred from ML matrix until prospective v2 soak history accumulates).

## 8. Remaining Limitations

- Prospective v2 live snapshot collection remains unstarted (`0` live v2 coverage rows); historical day-1/day-2 observations lack sub-day `observed_at_utc` timestamps.
- `~44%` of historical India IPOs (mostly pre-2017 and older SME issues) lack `open_date`/`close_date`, leaving schedule-dependent velocity, market-context, and pre-open regime features `NaN` for those rows rather than reconstructing assumed schedules.
- `sector` is absent (`NaN`) in live NSE/Chittorgarh feeds and `2025–2026` India historical rows.
- `models/bundle.joblib` remains the legacy `20261018-14663db9` artifact (intentionally refused before inference until Task 07).

## 9. Rollback Instructions

1. Remove Task 06 new files:
   `rm -f src/ipo_radar/model/cutoffs.py src/ipo_radar/model/registry.py src/ipo_radar/model/feature_report.py docs/FEATURE_REPORT.md docs/handoffs/TASK_06.md tests/test_model_pit_features.py`
2. Revert Task 06 modifications (note: inspect `git diff` first if Tasks 04.1/05 are still uncommitted in `bundle.py`, `predict.py`, `train.py`, `search.py`, `tune.py`, `kaggle_job.py`):
   `git checkout -- src/ipo_radar/data/context.py src/ipo_radar/model/`
3. Re-run `env -u TERM .venv/bin/python -m pytest -q` to confirm clean rollback.

## 10. Task 07 Readiness Assessment

**READY** — All Task 06 leakage-safe feature pipelines, cutoff resolution, feature registry & validation, parity guarantees, feature quality report, and regression tests are complete and verified (`757 passed`). No production models were trained, no Optuna searches or Kaggle uploads were launched, and `models/bundle.joblib` was not modified. Task 07 (`Benchmark and train on CPU`) can proceed cleanly on top of `task04.1-v2` and feature schema `2026.06-v2` using scratch output directories.
