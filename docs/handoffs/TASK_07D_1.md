# Task 07D.1 Handoff — Research Bundle Integration Corrections & Prospective Validation Readiness

## 1. Root Causes Identified

An independent review of Task 07D identified three integration defects in `src/ipo_radar/model/research_bundle_07d.py`:

1. **Issue 1 — Mutable `pre_listing` recomputation (High):**
   `predict_with_research_bundle` mapped `requested_stage="pre_listing"` to `"close"`, rebuilt features via `F.live_to_row(live, "close", ...)`, and re-ran `_predict_models(...)` on the caller's live inputs while labeling the result `reused_close`. Post-close subscription revisions, context shifts, or late arrivals could therefore mutate the reused closing forecast, violating unbiased prospective evaluation.
2. **Issue 2 — Frozen `B2` rolling baseline (High):**
   `package_research_bundle` froze `b1_expanding_median`, `b2_rolling10_median`, and `hist_pos_rate` inside `StageCandidateArtifact` at packaging time (`training_cutoff_utc`), and `predict_with_research_bundle` returned those static scalars directly. Consequently, newly listed IPOs in `history` never updated `B2` (`rolling-10` fallback), and historical replay before bundle build time could read post-cutoff outcomes.
3. **Issue 3 — Independent qualification policy mismatch (Medium):**
   `MODEL_POLICY.md` independently qualifies point estimates, intervals, and probabilities, yet `research_bundle_07d.py` gated candidate intervals on `point_source in ("ml_candidate", "reused_close")` and anchored bounds on `pt_val`. This suppressed qualified `Rolling-50 CQR` intervals at baseline-point stages (`IN_MAIN day1/day2`, `IN_SME pre_open`) and on `IN_SME close` rows falling back to `B2`, and produced misleading reason tags (`interval_candidate_for_prospective_validation`) and `prob_source` labels (`calibrated_uncalibrated`).

## 2. Files Modified

- `src/ipo_radar/data/label_audit.py` — Added shared `DISALLOWED_OPEN_LABEL_STATUSES` and `valid_open_label_mask` helper excluding disputed, unresolved, placeholder-zero, duplicate, missing-price, and invalid-denominator records.
- `src/ipo_radar/model/features.py` — Wired `LA.valid_open_label_mask` into `compute_historical_regime` so regime features share disputed/unverified label exclusion.
- `src/ipo_radar/model/baselines.py` — Implemented shared `CausalBaselineResolution` and `resolve_causal_baseline(...)` for dynamic causal `B1` (expanding median), `B2` (rolling-10 median), empirical quantiles, and historical positive-listing rate using exact integer-microsecond strict inequality (`outcome_available_utc < prediction_cutoff_utc`), same-segment isolation, disputed/unverified exclusion, canonical duplicate collapsing, current-IPO exclusion, `B2 -> B1` insufficient-history fallback, private contributing-ID provenance, and SHA-256 `history_hash`. Updated `_prepare_causal_history`, `_expanding_causal_predictions`, and `_rolling_predictions` to share `_utc_us` and disputed-label filtering.
- `src/ipo_radar/live/forecast_ledger.py` — Implemented write-once `SQLiteClosingForecastStore` (`closing_forecast_ledger` table with column and payload SHA-256 verification) inside `ipo_radar.live` so `ipo_radar.model` remains strictly isolated from database/live imports (`test_model_package_never_imports_live_or_alert_state`).
- `src/ipo_radar/model/research_bundle_07d.py` — Bumped contract version to `07d.1-research-v1`; added frozen checksum-sealed `ClosingForecastRecord`, `verify_closing_record_integrity`, pure `ClosingForecastStore` Protocol, and write-once `InMemoryClosingForecastStore`; added canonical `compute_feature_input_hash`, subscription staleness/future-timestamp diagnostics, duplicate close ledger guard, independent `_predict_point_raw` / `_predict_quantiles_raw` / `_predict_prob_raw` execution, dynamic causal baseline resolution during inference, independent interval gating anchored strictly on quantile `q50` (`[min(q10 - q_cqr, q50), max(q90 + q_cqr, q50)]`), clean `ml_uncalibrated` vs `calibrated_*` vs `historical_prevalence_only` vs `unavailable` labels, and explicit `"none"` classifier display for rejected probability cells in `build_decision_policy`.
- `src/ipo_radar/model/benchmark_07d.py` — Expanded `run_inference_stress_suite` from 11 to 13 scenarios testing mutated `pre_listing` immutable close reuse, missing close unavailability, dynamic `B2` with independent CQR, and independent `IN_SME pre_open` CQR intervals.
- `src/ipo_radar/model/reports_07d.py` — Updated generated `FINAL_CANDIDATE_REPORT.md`, `MODEL_CARD.md`, `MODEL_POLICY.md`, and `UNCERTAINTY_CALIBRATION_REPORT.md` to document dynamic scenario totals, immutable close ledger semantics, dynamic causal baselines, independent CQR semantics, and the `IN_SME close` CQR subgroup coverage caveat (`80.9%` sub-present vs `73.4%` sub-missing).
- `tests/test_task07d.py` — Updated E2E stress count to `13/13` and added regression tests for `resolve_causal_baseline` (same-day 10:00 IST open vs 09:45 pre-open / exact equality / 18:00 close, disputed labels, duplicates, segment isolation, self-exclusion, `<10` B1 fallback, future outcome mutation invariance) and `predict_with_research_bundle` (SQLite write-once ledger via `live/forecast_ledger.py`, duplicate close guard, mutated `pre_listing` invariance, missing/corrupt close rejection, dynamic post-bundle `B2` evolution with frozen ML weights, independent interval emission, numerical model failure isolation, stale subscription detection, and blocked socket network isolation).
- `docs/FINAL_CANDIDATE_REPORT.md`, `docs/ENSEMBLE_EVALUATION.md`, `docs/UNCERTAINTY_CALIBRATION_REPORT.md`, `docs/PROBABILITY_CALIBRATION_REPORT.md`, `docs/MODEL_CARD.md`, `docs/MODEL_POLICY.md`, and private `~/.config/ipo-radar/experiments/task07d/research_bundle/` — Regenerated under commit `5ee4fa1ab4e7`, `src_sha256=b055c37ab4a34968` (`runtime=2936.11s`).

## 3. Corrected Behavior & Before/After Evidence

| Check / Scenario | Before (Task 07D) | After (Task 07D.1) |
|---|---|---|
| Research bundle contract version | `07d-research-v1` | `07d.1-research-v1` (old bundles cleanly rejected) |
| `pre_listing` with post-close mutated inputs (Scenario 10) | Recomputed via `_predict_models` on updated live inputs | Returns immutable `ClosingForecastRecord`: `point=11.383 (reused_close)`, `interval=[-0.571, 30.833]`, `p+=0.8579`, exact original `feature_input_hash`, `predicted_at_utc`, and close cutoff `2026-10-15T12:30:00+00:00` |
| `pre_listing` without stored closing record (Scenario 11) | Silently computed live prediction labeled `reused_close` | Returns `point=None (unavailable)`, `interval=[None, None]`, `p+=None`, `missing_closing_forecast_record` |
| Duplicate `close` request with persistent `ClosingForecastStore` | Recomputed cleanly without ledger write-once lock | Write-once SQLite/in-memory store preserves first committed closing record (`duplicate_close_forecast_request_preserved`) |
| `B1` / `B2` / historical prevalence at inference | Static build-time scalars frozen inside `StageCandidateArtifact` | Dynamic causal `resolve_causal_baseline`: strictly `outcome_available_utc < prediction_cutoff_utc` while ML weights stay frozen; verified post-bundle listings shift `B2` dynamically (`test_task07d1_*`) |
| `IN_SME` missing-sub fallback at `close` (Scenario 3) | `point=2.776 (historical_baseline_fallback)`, `interval=[None, None]` (suppressed!) | `point=2.776 (historical_baseline_fallback)`, **`interval=[-9.646, 46.533] (rolling_cqr)`**, `p+=0.8076 (historical_prevalence_only)` |
| Baseline-point stage `IN_SME pre_open` (Scenario 12) | Qualified `rolling_cqr` interval suppressed (`[None, None]`) | **`interval=[2.05, 61.871] (rolling_cqr)` emitted independently** alongside `point=2.776 (historical_baseline_policy)` |
| Corrupted closing record & missing/disputed history | Unchecked (no `ClosingForecastRecord` or integrity checksum) | SHA-256 `record_checksum` + SQLite verification returns `unavailable` (`corrupt_closing_forecast_record`) |
| Full stress suite on rebuilt real bundle | `11 / 11` passed (`115.81 ms` mean, `216.83 ms` p95) | **`13 / 13` passed (`78.29 ms` mean, `104.36 ms` p95)** |

## 4. Compatibility & Security Considerations

- Bumping `RESEARCH_BUNDLE_CONTRACT_VERSION` to `07d.1-research-v1` guarantees `load_and_validate_research_bundle` and `predict_with_research_bundle` fail fast with `ResearchBundleError` on pre-remediation Task 07D artifacts.
- `SQLiteClosingForecastStore` provides a drop-in write-once persistence ledger (`closing_forecast_ledger`) with column + payload SHA-256 verification compatible with Task 08 shadow logging.
- Public production serving (`models/bundle.joblib`, CLI predictions, and GUI views) remains completely untouched and isolated.
- Public documentation sanitized: zero absolute private user home-directory paths appear in any Task 07D / 07D.1 public documentation.

## 5. Verification Commands & Protected Checksums

```bash
# 1. Regenerate research bundle and all reports cleanly
env -u TERM OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m ipo_radar.model.benchmark_07d

# 2. Protected checksums (must remain identical)
sha256sum models/bundle.joblib data/processed/ipos.audited-v2.parquet

# 3. Targeted ML, PIT, baseline, bundle, and Task 07D/07D.1 regression suite
env -u TERM .venv/bin/python -m pytest -q tests/test_task07d.py tests/test_tune_07c.py tests/test_model_comparison_07b.py tests/test_model_baselines.py tests/test_model_evaluate.py tests/test_model_pit_features.py tests/test_model_predict.py tests/test_model_features.py tests/test_label_audit.py

# 4. Full Python suite, GUI safety checks, and whitespace diff check
env -u TERM .venv/bin/python -m pytest -q
node --test gui/server/index.test.mjs && npm --prefix gui run build
git diff --check
```

- **Protected production bundle SHA-256 (`models/bundle.joblib`):** `eae5ac9a311c458200041c50577425530035f9b0ec5d58dd2f40d549d9dff190`
- **Protected audited training parquet SHA-256 (`data/processed/ipos.audited-v2.parquet`):** `9b319ffcd14c80ccc93b6903f5765f432bc0f545e13f0f0c4a2c02b8b64eeacb`

## 6. Remaining Limitations

- All evaluation metrics remain retrospective development evidence (`2022–2026*`); prospective live v2 soak cohorts (`Coverage records: 0`) remain pending.
- For `IN_SME close`, `Rolling-50 CQR` covers `80.9%` (`n=262`, `width=79.7`) when cutoff subscription data is present versus `73.4%` (`n=124`, `width=167.8`) when subscription data is missing; Task 08 shadow logs should monitor both subgroups independently.
- `CQR` residual multipliers (`cqr_q_roll`, `cqr_q_exp`) are calibrated inside bundle construction while causal `B1`/`B2`/prevalence anchors evolve dynamically from `history`.
- `504` of `890` historical `IN_SME` listings lack issue schedules and remain excluded from strict PIT evaluation.

## 7. Task 08 Readiness Decision

**READY for Task 08 (Prospective Shadow Prediction Validation)** using the rebuilt `07d.1-research-v1` research bundle (`~/.config/ipo-radar/experiments/task07d/research_bundle/`) paired with `SQLiteClosingForecastStore` so closing forecasts are immutably committed at close and retrieved verbatim at pre-listing. Keep production bundle `models/bundle.joblib` untouched and do not promote forecasts to CLI/GUI outputs until Task 08 prospective validation evidence is complete.
