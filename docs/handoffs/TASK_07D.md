# Task 07D Handoff — Final Candidate Selection, Uncertainty Calibration & Research Bundle Packaging

## 1. Implementation Summary

Task 07D froze the conservative untuned candidate configurations from Task 07C (`F6_live_compatible`, seeds `7, 8, 9, 10, 11`, no Optuna hyperparameter searches), unified multi-stage strict point-in-time evaluation across `2020–2026*` causal OOF predictions (scored strictly over `2022–2026*`), evaluated cross-family ensembles, developed and calibrated P10/P50/P90 quantile prediction intervals and positive-listing probability classifiers, verified missing-data fallback behavior, executed an 11-scenario live inference stress suite, and packaged an isolated SHA-256-verified research bundle without modifying production weights (`models/bundle.joblib`) or the audited dataset (`data/processed/ipos.audited-v2.parquet`).

- **Git commit:** `5ee4fa1ab4e7`
- **Source tree fingerprint (`src_sha256`):** `5c4f6e45c1947f47`
- **Dataset hash (`data_hash`):** `cf5d68dc` (`audit_policy=task04.1-v2`)
- **Bundle version:** `research-07d-20261213` (`contract_version=07d-research-v1`, `training_cutoff_utc=2026-10-08T04:30:00+00:00`)
- **Measured Task 07D tracked pipeline runtime:** `1729.30s` (local CPU)
- **Strict scored sample counts (`2022–2026*`):** `IN_MAIN n=341`, `IN_SME n=386` (`504` unknown-cutoff `IN_SME` rows kept outside strict evaluation)

## 2. Files Created & Deliverables

### Code & Tests
- `src/ipo_radar/model/candidates_07d.py` — Frozen untuned multi-stage (`pre_open`, `day1`, `day2`, `close`, `pre_listing (reused close)`) OOF evaluator (`LightGBM` & `CatBoost`, 5 seeds), `IN_SME` `direct` vs `z_log` target comparison, causal inner-OOF ensemble blend fitter, and 5-seed `IN_SME` missing-subscription `B2` fallback verification.
- `src/ipo_radar/model/calibration_07d.py` — 5-seed causal quantile triplets (`LGBM quantile` + `CatBoost MultiQuantile:alpha=0.1,0.5,0.9`) with deterministic `np.sort` crossing correction, 5 interval calibration methods (`Historical empirical [q10, q90]`, `Uncalibrated`, `Expanding Split Conformal`, `Expanding CQR`, `Rolling-50 CQR`) with Wilson CI & Winkler interval score, and 24 stage x classifier probability evaluations (`LogisticRegression`, `LGBMClassifier`, `CatBoostClassifier` x `uncalibrated`, `platt_sigmoid`, `isotonic`).
- `src/ipo_radar/model/research_bundle_07d.py` — [`ResearchCandidateBundle`](src/ipo_radar/model/research_bundle_07d.py), [`StageCandidateArtifact`](src/ipo_radar/model/research_bundle_07d.py), [`build_decision_policy`](src/ipo_radar/model/research_bundle_07d.py), [`package_research_bundle`](src/ipo_radar/model/research_bundle_07d.py), checksum-first [`load_and_validate_research_bundle`](src/ipo_radar/model/research_bundle_07d.py), and [`predict_with_research_bundle`](src/ipo_radar/model/research_bundle_07d.py).
- `src/ipo_radar/model/benchmark_07d.py` — End-to-end Task 07D orchestration runner and 11-scenario live inference stress test harness.
- `src/ipo_radar/model/reports_07d.py` — Public report and calibration plot generator.
- `tests/test_task07d.py` — Regression, anti-leakage, bundle validator, and stress tests.

### Documentation & Plots
- `docs/FINAL_CANDIDATE_REPORT.md`
- `docs/ENSEMBLE_EVALUATION.md`
- `docs/UNCERTAINTY_CALIBRATION_REPORT.md`
- `docs/PROBABILITY_CALIBRATION_REPORT.md`
- `docs/MODEL_CARD.md`
- `docs/MODEL_POLICY.md`
- `docs/assets/uncertainty_calibration_07d.png`
- `docs/assets/probability_reliability_07d.png`
- `docs/handoffs/TASK_07D.md` (this handoff)

### Private Artifacts (Outside Git)
- Isolated research bundle and manifests: `~/.config/ipo-radar/experiments/task07d/research_bundle/`

## 3. Reproducible Command

```bash
.venv/bin/python -m ipo_radar.model.benchmark_07d
```

## 4. Key Experimental Findings

### Point Predictions & Fallback Policy (5-Seed OOF, `2022–2026*`)
- **`IN_MAIN` (`n=341`, Primary `LightGBM`, reference `B1`):**
  - `pre_open`: MAE `21.12` vs `20.42` (`-3.4%`, `p_holm=1.0`) — retained on historical baseline (`B1`).
  - `day1`: MAE `19.78` (`+3.1%`, `p_holm=0.6272`).
  - `day2`: MAE `19.35` (`+5.2%`, `p_holm=0.2729`).
  - `close` & `pre_listing (reused close)`: MAE `15.89` vs `20.41` (`+22.2%`, paired CI `[-6.39, -2.78]`, `p_holm=0.0030`, MedAE `10.77`, RMSE `24.11`, Worst10% `56.5`).
- **`IN_SME` (`n=386`, Primary `CatBoost`, reference `B2`):**
  - `pre_open`: MAE `37.79` vs `39.66` (`+4.7%`, `p_holm=0.3658`) — retained on historical baseline (`B2`).
  - `day1`: MAE `35.30` vs `39.68` (`+11.0%`, paired CI `[-7.14, -1.52]`, `p_holm=0.0030`).
  - `day2`: MAE `34.29` vs `39.20` (`+12.5%`, paired CI `[-7.48, -2.10]`, `p_holm=0.0030`).
  - `close` & `pre_listing (reused close)`: MAE `32.84` vs `38.35` (`+14.4%`, paired CI `[-8.21, -2.43]`, `p_holm=0.0030`, MedAE `20.10`, RMSE `54.69`, Worst10% `131.7`).
- **`IN_SME` Missing-Subscription Fallback (`close`, `n=386`, 5 seeds):**
  - Pure `Direct CatBoost`: `32.84` MAE (`23.52` on sub-present rows / `52.51` on sub-missing rows).
  - **`Direct CatBoost + B2 sub fallback`** (`67.9%` ML / `32.1%` B2): **`31.51` MAE** (RMSE `51.95`, Bias `-8.24`, paired CI vs `B2` `-6.85 [-8.85, -4.81]`, sub-missing `48.37`, 5-seed std `0.231`).
  - `z_log CatBoost`: `33.05` MAE (`31.60` with fallback). `Always B2`: `38.35` MAE.

### Ensemble Evaluation (`close`)
- **`IN_MAIN`:** Primary `lgbm` `15.89`, Seed-median `15.92`, Secondary `catboost` `15.86`, Equal 50/50 `15.79` (`-0.09 [-0.28, +0.09]`), 75/25 `15.82` (`-0.07 [-0.16, +0.03]`), Causal Learned Blend (`w=0.71`) `15.84` (`-0.05 [-0.15, +0.06]`). Cross-family blends yield `< 0.1` pp non-significant gain at `6.4x` runtime (`778.1s` vs `121.3s`), so single-family `lgbm` is retained.
- **`IN_SME`:** Primary `catboost` `32.84`, Seed-median `32.64` (`-0.20 [-0.37, -0.03]`), Secondary `lgbm` `34.31` (`+1.48` worse), Equal 50/50 `33.24`, 75/25 `32.86`, Learned Blend (`w=0.87`) `32.86`. Single `catboost` family (5-seed aggregation) is retained.

### Quantile Regression & Conformal Intervals (`80%` Nominal, Target `75%–85%`)
- **`IN_MAIN close`:** Historical empirical `[q10, q90]` `79.5%` (width `63.2`, interval score `101.6`), Uncalibrated `68.0%` (width `43.5`, IS `81.3`), Expanding Split Conformal `83.9%` (width `51.6`, IS `85.9`), Expanding CQR `86.2%` (width `59.4`, IS `81.1`), **`Rolling-50 CQR` `83.3%` (`[79.0%, 86.9%]`, width `54.5`, best IS `79.8`, `0.0%` post-mean / `0.6%` any-seed crossing)** (`2024: 80.2%`, `2025: 84.8%`, `2026*: 86.0%`).
- **`IN_SME close`:** Historical empirical collapses to `52.6%` (width `49.8`, IS `268.2`), Uncalibrated `55.4%`, Expanding Split `63.7%`, Expanding CQR `73.3%` (IS `182.9`), **`Rolling-50 CQR` `78.5%` (`[74.1%, 82.3%]`, width `108.0`, IS `185.4`, `3.9%` post-mean / `15.5%` any-seed crossing)** (`2024: 72.6%`, `2025: 83.3%`).
- `IN_MAIN` `day1`/`day2` and `IN_SME` `pre_open`/`day1`/`day2` `Rolling-50 CQR` cover `78.2%–82.7%`. Prediction intervals are empirical bands, not distribution-free guarantees under regime shifts.

### Positive-Listing Probability (`listing_open_return > 0`)
- **`IN_MAIN close`:** `lgbm_clf uncalibrated` qualifies (`Brier=0.1388` vs base `0.1727`, paired CI `-0.03 [-0.05, -0.02]`, `p_holm=0.0045`, `LogLoss=0.4454` vs `0.5300`, `ROC-AUC=0.776`, `Slope=0.77`, `ECE=0.0529`); `platt_sigmoid` (`Brier=0.1404`, `LL=0.4436`, `AUC=0.771`); `isotonic` (`Brier=0.1451`, `ECE=0.0253`).
- **`IN_MAIN` `pre_open` / `day1` / `day2`:** Fail prevalence gate (`p_holm=1.0`, `AUC=0.410–0.588`); remain on `historical_prevalence_only`.
- **`IN_SME` (all stages):** Positive base rate `88.9%` (`Base Brier=0.1039`); all classifiers exhibit weak discrimination (`AUC=0.505–0.620`; `logistic platt_sigmoid` `AUC=0.578` close, `0.544` day1, `0.551` pre_open). With the combined Holm + `ROC-AUC >= 0.60` gate, all `IN_SME` stages stay on `historical_prevalence_only`.

### Stage x Segment Policy Summary (`docs/MODEL_POLICY.md`)
- **`IN_MAIN close` & `pre_listing` (reused close):** Candidate for prospective validation — Point `lgbm`, Interval `rolling_cqr`, Probability `lgbm_clf`.
- **`IN_SME day1`, `day2`, `close`, `pre_listing` (reused close):** Candidate for prospective validation with mandatory fallback — Point `catboost` + `b2_when_no_sub`, Interval `rolling_cqr`, Probability `historical_prevalence_only`.
- **`IN_MAIN pre_open` / `IN_SME pre_open`:** `historical_baseline_only` (`B1` / `B2`) for point estimates.
- **`US`, `HK`, `OTHER`:** `unsupported`.

### Stress Testing & Latency
- **Live Inference Stress Suite:** `11 / 11` scenarios passed (no `NaN`/`inf` outputs, deterministic replay, explicit fallback reasons, tampered-artifact checksum rejection).
- **Measured latency & memory:** Mean latency `115.81 ms`, p95 `216.83 ms`, peak RSS `1732.4 MB`.

## 5. Remaining Limitations & Risks
- All evaluations are **retrospective development evidence (`2022–2026*`)**, not prospective validation.
- **`IN_SME` coverage & recent drift:** `504` SME IPOs lacked schedule/cutoff records and were excluded; `IN_SME` had `12` strict rows in `2025` and `0` in `2026*`; `Rolling-50 CQR` coverage dipped to `72.6%` in `2024`.
- **Probability weakness outside `IN_MAIN close`:** Neither earlier `IN_MAIN` stages nor `IN_SME` classifiers achieve sufficient out-of-sample AUC (`>= 0.60`) + Brier skill over prevalence.
- **No live prospective v2 collection soak completed yet**; intraday snapshot-based features cannot yet be prospectively validated on live feeds.

## 6. Verification & Checksums
- Protected checksums preserved:
  - `models/bundle.joblib`: `eae5ac9a311c458200041c50577425530035f9b0ec5d58dd2f40d549d9dff190`
  - `data/processed/ipos.audited-v2.parquet`: `9b319ffcd14c80ccc93b6903f5765f432bc0f545e13f0f0c4a2c02b8b64eeacb`
- Public documentation sanitized: zero absolute private home-directory paths in Task 07D reports and handoff.
- Verification suite (post-handoff run): targeted ML/leakage/bundle regression tests, full Python `pytest` suite, GUI server tests (`node --test`), GUI production build (`npm --prefix gui run build`), and `git diff --check`.

## 7. Rollback Instructions
1. `models/bundle.joblib` and existing production CLI/GUI prediction paths were not modified, so live serving remains completely isolated from Task 07D artifacts.
2. To remove Task 07D code/docs cleanly, revert or delete `src/ipo_radar/model/{candidates_07d,calibration_07d,research_bundle_07d,benchmark_07d,reports_07d}.py`, `tests/test_task07d.py`, `docs/{FINAL_CANDIDATE_REPORT,ENSEMBLE_EVALUATION,UNCERTAINTY_CALIBRATION_REPORT,PROBABILITY_CALIBRATION_REPORT,MODEL_CARD,MODEL_POLICY}.md`, `docs/assets/{uncertainty_calibration_07d,probability_reliability_07d}.png`, and `docs/handoffs/TASK_07D.md`, and remove `~/.config/ipo-radar/experiments/task07d/`.

## 8. Task 08 Readiness Decision
**READY for Task 08 (Prospective Shadow Prediction Validation)** using the packaged research bundle (`research-07d-20261213`) under strict shadow-only logging and explicit `MODEL_POLICY` fallback/abstention enforcement.

**Do NOT promote Task 07D candidates to live user-facing production forecasts** until prospective v2 soak collection and Task 08 shadow validation evidence are obtained.
