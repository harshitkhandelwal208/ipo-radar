# IPO Radar Candidate Research Model Card (Task 07D / 07D.1)

- **Bundle Version:** `research-07d-20261213` | **Contract:** `07d.1-research-v1`
- **Dataset / Audit Policy:** `cf5d68dc` / `task04.1-v2` | **Training Cutoff (UTC):** `2026-10-08T04:30:00+00:00`
- **Feature Schema / Group:** `2026.06-v2` / `2026.07b-v1` (`F6_live_compatible`: `83` closing features)
- **Production Status:** **RESEARCH CANDIDATE ONLY (Not active in CLI/GUI; production `models/bundle.joblib` unchanged).**

## Intended Use & Scope

- Designed strictly for offline research replay and prospective Task 08 shadow logging of Indian mainboard (`IN_MAIN`) and SME (`IN_SME`) IPO listing-open return forecasts (`100 * (open_px / issue_price - 1)`).
- Out-of-scope: `US`, `HK`, `OTHER` markets; `IN_MAIN` `pre_open` ML forecasts (deferred to `B1` historical median); regulatory GMP inputs (permanently retired).

## Candidate Architecture & Runtime Safeguards

- **IN_MAIN:** Conservative untuned `LightGBM` (`L1`, `5`-seed average `7..11`) + `LGBM` quantile triplet `(P10, P50, P90)` + `Rolling-50 CQR` + binary classifier gate.
- **IN_SME:** Conservative untuned `CatBoost` (`MAE`, `5`-seed average `7..11`, CPU-only) + `CatBoost MultiQuantile` + `Rolling-50 CQR` + mandatory dynamic causal **`B2` rolling-10 fallback** whenever cutoff subscription inputs are absent.
- **Immutable `pre_listing` reuse:** `pre_listing` retrieves an integrity-verified stored `ClosingForecastRecord` (preserving original timestamp, cutoff, feature hash, and predictions) and returns `unavailable` if absent rather than recomputing from post-close inputs.
- **Dynamic causal baselines:** `B1`, `B2`, and `historical_prevalence_only` resolve dynamically from same-segment verified outcomes strictly satisfying `outcome_available_utc < prediction_cutoff_utc` (while ML model weights remain frozen).
- **Independent output qualification:** Point estimates, `Rolling-50 CQR` intervals, and positive-listing probabilities qualify and fail over independently per `(segment, stage)`.

## Key Risks & Data Coverage Limitations

- All `2022–2026*` metrics are retrospective development evaluations; zero prospective `v2` live snapshot soak cohorts exist yet (`Coverage records: 0`).
- `56.6%` (`504/890`) of `2022–2026` historical `IN_SME` listings lack bidding schedules (`aman_sme`), and `96.1%` (`124/129`) of `2024–2025` strict-PIT SME rows lack subscription totals.
- Unbalanced SME base rate (`88.9%` positive openings) limits binary probability usefulness above causal historical prevalence.
- Interval coverage is empirical under stationary exchangeability assumptions and degrades under rapid SME volatility shifts.
