# Task 03 Handoff — Retire GMP End to End

Reconstructed retrospectively from Git history and repository evidence during Task 04.1 remediation (`2026-12-12`).

## 1. Objective

Inventory and remove Grey-Market Premium (GMP) data collection, features, linear/blend modeling, `pre_listing` stage, alerts, CLI/GUI display fields, and training/Kaggle paths end to end; version live caches and model bundle contracts (`v2`) to invalidate legacy caches and refuse pre-v2 GMP bundles before inference while preserving historical audit reports/artifacts separately.

## 2. Implementation Summary

- Deleted `src/ipo_radar/live/gmp.py` and legacy GMP tests (`tests/test_gmp.py`, `tests/test_gmp_zero_policy.py`).
- Removed GMP fields/stages from `src/ipo_radar/schema.py` (`ALL_COLS` reduced to 61 columns without `gmp_*`, `LiveIPO` without `gmp`/`gmp_history`), `src/ipo_radar/model/design.py` (`STAGES` reduced to `pre_open`, `day1`, `day2`, `close`; `pre_listing` and `gmp_model` removed), `src/ipo_radar/model/features.py`, `src/ipo_radar/model/fitting.py`, `src/ipo_radar/model/metrics.py`, `src/ipo_radar/model/train.py`, `src/ipo_radar/model/evaluate.py`, `src/ipo_radar/model/experiments.py`, and `src/ipo_radar/model/walkforward.py`.
- Added `BUNDLE_CONTRACT_VERSION = 2` (`src/ipo_radar/model/bundle.py`) and `validate_bundle()` in `src/ipo_radar/model/predict.py` (and called via `model/kaggle_job.py:bundle_predictions`) to refuse legacy GMP bundles (`models/bundle.joblib` `20261018-14663db9`) before inference.
- Versioned live cache (`CACHE_SCHEMA_VERSION = 2` in `live/merge.py`) and GUI snapshot cache (`gui/server/index.mjs`) to ignore/invalidate legacy unversioned or v1 payloads and strip legacy `gmp`/`gmp_history` keys on import.
- Removed GMP ingestion and validation from `src/ipo_radar/data/india.py`, `src/ipo_radar/data/india_sources.py`, `src/ipo_radar/data/build.py`, `src/ipo_radar/research.py`, `src/ipo_radar/alerts/engine.py`, `src/ipo_radar/cli/` (`analysis.py`, `app.py`, `backend.py`, `render.py`, `service.py`, `commands/market.py`, `commands/ops.py`), and `gui/` (`server/index.mjs`, `src/App.tsx`, `DetailPanel.tsx`, `HistoryView.tsx`, `IpoTable.tsx`, `Masthead.tsx`, `api.ts`, `format.ts`, `styles.css`).
- Preserved historical reports (`docs/MODEL_REPORT.md`, `docs/RESEARCH.md`) and legacy `models/` artifacts unmodified with explicit archive banners; updated `README.md`, `CHANGELOG.md`, `docs/DATA_SOURCES.md`, `docs/data_sources/india.md`.
- Added `tests/test_gmp_retired.py` (mocked HTTP proving no GMP endpoints requested, legacy cache/bundle rejection, CLI/GUI/alert GMP-free payloads).

## 3. Relevant Commit References

- **Implementation commit (combined with Tasks 01 and 02):** `58c4c4d813b4594fc002716b2be29e455d3233eb` (`58c4c4d`, Complete Tasks 01-03: baseline, snapshot v2 pipeline, and GMP retirement)

## 4. Files Changed

Attributed to Task 03 within `58c4c4d`:
- Deleted: `src/ipo_radar/live/gmp.py`, `tests/test_gmp.py`, `tests/test_gmp_zero_policy.py`
- Added: `tests/test_gmp_retired.py`, `gui/server/index.test.mjs`
- Modified Python source: `src/ipo_radar/schema.py`, `config.py`, `research.py`, `alerts/engine.py`, `cli/{analysis,app,backend,render,service}.py`, `cli/commands/{market,ops}.py`, `data/{build,india,india_sources}.py`, `live/{chittorgarh,health,merge,nse}.py`, `model/{bundle,design,evaluate,experiments,features,fitting,kaggle_job,metrics,predict,train,walkforward}.py`
- Modified GUI: `gui/server/index.mjs`, `gui/src/{App.tsx,styles.css}`, `gui/src/components/{DetailPanel,HistoryView,IpoTable,Masthead}.tsx`, `gui/src/lib/{api,format}.ts`
- Modified Docs: `README.md`, `CHANGELOG.md`, `docs/{DATA_SOURCES,MODEL_REPORT,RESEARCH}.md`, `docs/data_sources/india.md`
- Modified Tests: `tests/{cli_helpers,model_helpers,model_synth,test_alerts_daemon,test_alerts_engine,test_alerts_notify,test_alerts_state,test_build,test_cli_commands,test_cli_pure,test_data_india,test_live_health,test_live_keys_alias,test_live_merge,test_model_design,test_model_evaluate,test_model_features,test_model_predict,test_research}.py`

## 5. Tests and Actual Results

### Independently verified on current checkout (`2026-12-12`):
- `tests/test_gmp_retired.py` verifies `validate_bundle()` refuses `models/bundle.joblib` (`20261018-14663db9`) and synthetic GMP/pre_listing bundles, mocked HTTP makes zero requests to retired GMP domains, CLI JSON outputs contain no `"gmp"`, and `build_frame` drops legacy `gmp_*` columns.
- Independent review before Task 04.1 identified remaining gaps in training/Kaggle paths:
  1. `data/processed/ipos.parquet` still contained 4 legacy `gmp_*` columns (`gmp_open`, `gmp_last`, `gmp_pct_open`, `gmp_pct_last`), and `model/kaggle_job.py` (`KERNEL_TEMPLATE`) silently dropped `"gmp"` columns instead of rejecting incompatible inputs (remediated in Task 04.1).
  2. `tests/model_helpers.py:make_ipos` still populated `gmp_pct_last` (remediated in Task 04.1).

### Cannot be independently verified:
- Standalone pre-Task-04 test results specifically at commit `58c4c4d` (note `519cf20` later fixed an ANSI color test in `tests/test_cli_commands.py` after `58c4c4d`).

## 6. Acceptance Criteria

- [x] Live GMP scrapers, features, `pre_listing` stage, blending, alerts, and display fields retired across Python and GUI.
- [x] Live cache v2 and model bundle contract v2 refuse/invalidate legacy GMP payloads and `models/bundle.joblib`.
- [x] Historical reports (`docs/MODEL_REPORT.md`, `docs/RESEARCH.md`) and `models/` preserved with explicit archive banners.
- [x] Mocked HTTP regression tests verify zero requests to retired GMP providers (`tests/test_gmp_retired.py`).
- [ ] Active training Parquet & Kaggle kernel rejection of legacy GMP inputs: **Gap remediated in Task 04.1**.

## 7. Outstanding Limitations

- `models/bundle.joblib` remains the archived pre-v2 (0.1.0) bundle in Git and is intentionally refused at runtime until a GMP-free model is trained in Task 07; live prediction currently falls back to unavailable/historical baseline behavior.
- Legacy references to GMP in `docs/data_sources/` and historical `models/` directories remain intentionally for audit/provenance.

## 8. Rollback Procedure

- Revert commit `58c4c4d` (coupled with Tasks 01–02) or restore `src/ipo_radar/live/gmp.py` and v1 `design.py` / `features.py` / `schema.py` / `gui/` from `d0bfa5f` if reverting GMP retirement.

## 9. Dependencies for the Next Task

- Task 04 (`Audit training labels`) depends on Task 03's GMP-free `schema.ALL_COLS` and `data/india.py` / `data/build.py` baseline.

## 10. Final Decision

**PASS (with training/Kaggle GMP-input rejection gap remediated in Task 04.1)** — End-to-end runtime GMP retirement, cache invalidation, bundle refusal, and archive preservation are verified.
