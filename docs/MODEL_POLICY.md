# Stage-by-Segment Model Policy & Fallback Contract (Task 07D / 07D.1)

Generated `2026-12-13T11:08:38Z` | Commit `5ee4fa1ab4e7` (`src_sha256=b055c37ab4a34968`, `git_dirty=True`) | Dataset `cf5d68dc` (`task04.1-v2`) | Schema `2026.06-v2` / Group `2026.07b-v1`.

Point predictions, prediction intervals, and positive-listing probabilities qualify **independently** per segment and stage. Qualified CQR intervals are never suppressed solely because a stage or missing-subscription issue uses a dynamic causal baseline (`B1`/`B2`) for its point estimate. `pre_listing` strictly retrieves an immutable stored `ClosingForecastRecord` (returning `unavailable` if absent). Production serving remains unchanged until Task 08 prospective validation confirms live cohort performance.

## 1. Machine-Readable Qualification Decision Table

| Segment | Stage | Point Decision | Point Source | Interval Decision | Interval Method | Prob Decision | Classifier | Fallback Rule |
|---|---|---|---|---|---|---|---|---|
| IN_MAIN | pre_open | historical_baseline_only | B1 | historical_baseline_only | historical_empirical | historical_baseline_only | none | baseline_on_failure |
| IN_MAIN | day1 | historical_baseline_only | B1 | candidate_for_prospective_validation | rolling_cqr | historical_baseline_only | none | baseline_on_failure |
| IN_MAIN | day2 | historical_baseline_only | B1 | candidate_for_prospective_validation | rolling_cqr | historical_baseline_only | none | baseline_on_failure |
| IN_MAIN | close | candidate_for_prospective_validation | lgbm | candidate_for_prospective_validation | rolling_cqr | candidate_for_prospective_validation | lgbm_clf | baseline_on_failure |
| IN_MAIN | pre_listing (reused close) | candidate_for_prospective_validation | lgbm | candidate_for_prospective_validation | rolling_cqr | candidate_for_prospective_validation | lgbm_clf | baseline_on_failure |
| IN_SME | pre_open | historical_baseline_only | B2 | candidate_for_prospective_validation | rolling_cqr | historical_baseline_only | none | b2_when_no_sub |
| IN_SME | day1 | candidate_for_prospective_validation | catboost | candidate_for_prospective_validation | rolling_cqr | historical_baseline_only | none | b2_when_no_sub |
| IN_SME | day2 | candidate_for_prospective_validation | catboost | candidate_for_prospective_validation | rolling_cqr | historical_baseline_only | none | b2_when_no_sub |
| IN_SME | close | candidate_for_prospective_validation | catboost | candidate_for_prospective_validation | rolling_cqr | historical_baseline_only | none | b2_when_no_sub |
| IN_SME | pre_listing (reused close) | candidate_for_prospective_validation | catboost | candidate_for_prospective_validation | rolling_cqr | historical_baseline_only | none | b2_when_no_sub |
| US | pre_open | unsupported | none | unsupported | unavailable | unsupported | none | abstain |
| US | day1 | unsupported | none | unsupported | unavailable | unsupported | none | abstain |
| US | day2 | unsupported | none | unsupported | unavailable | unsupported | none | abstain |
| US | close | unsupported | none | unsupported | unavailable | unsupported | none | abstain |
| US | pre_listing (reused close) | unsupported | none | unsupported | unavailable | unsupported | none | abstain |
| HK | pre_open | unsupported | none | unsupported | unavailable | unsupported | none | abstain |
| HK | day1 | unsupported | none | unsupported | unavailable | unsupported | none | abstain |
| HK | day2 | unsupported | none | unsupported | unavailable | unsupported | none | abstain |
| HK | close | unsupported | none | unsupported | unavailable | unsupported | none | abstain |
| HK | pre_listing (reused close) | unsupported | none | unsupported | unavailable | unsupported | none | abstain |
| OTHER | pre_open | unsupported | none | unsupported | unavailable | unsupported | none | abstain |
| OTHER | day1 | unsupported | none | unsupported | unavailable | unsupported | none | abstain |
| OTHER | day2 | unsupported | none | unsupported | unavailable | unsupported | none | abstain |
| OTHER | close | unsupported | none | unsupported | unavailable | unsupported | none | abstain |
| OTHER | pre_listing (reused close) | unsupported | none | unsupported | unavailable | unsupported | none | abstain |

## 2. Deterministic Missing-Data & Failure Fallback Matrix

| Stress Condition | Observed Bundle Behavior | Logged Reason / Guard |
|---|---|---|
| 1. Missing QIB subscription | point=15.034 (ml_candidate), interval=[1.222, 47.089] (rolling_cqr), p+=0.8992 (ml_uncalibrated) | sub_qib, sub_nii |
| 2. Missing retail subscription | point=14.067 (ml_candidate), interval=[-0.199, 40.182] (rolling_cqr), p+=0.8801 (ml_uncalibrated) | sub_nii, sub_retail |
| 3. IN_SME missing total/all subscription (dynamic B2 fallback + independent CQR) | point=2.776 (historical_baseline_fallback), interval=[-9.646, 46.533] (rolling_cqr), p+=0.8076 (historical_prevalence_only) | missing_core_subscription_b2_fallback, sub_total, sub_qib, sub_nii, sub_retail, sme_interval_without_subscription_lower_subgroup_coverage |
| 4. Partial provider outage (sparse band & exchange) | point=12.261 (ml_candidate), interval=[-0.712, 31.359] (rolling_cqr), p+=0.8521 (ml_uncalibrated) | clean |
| 5. Stale / missing market context | point=12.451 (ml_candidate), interval=[-0.297, 31.01] (rolling_cqr), p+=0.8949 (ml_uncalibrated) | market_context_stale_or_missing, stale_or_missing_market_context |
| 6. Extreme subscription spike (500x total) | point=51.778 (ml_candidate), interval=[14.029, 97.788] (rolling_cqr), p+=0.9816 (ml_uncalibrated) | clean |
| 7. Genuine 0.0x subscription | point=7.483 (ml_candidate), interval=[-8.103, 31.014] (rolling_cqr), p+=0.4691 (ml_uncalibrated) | sub_nii |
| 8. Missing issue schedule | point=10.802 (ml_candidate), interval=[-2.437, 34.658] (rolling_cqr), p+=0.8389 (ml_uncalibrated) | missing_issue_schedule, issue_schedule |
| 9. Extreme volatility & unknown exchange/history absent | point=12.816 (ml_candidate), interval=[-0.329, 37.848] (rolling_cqr), p+=0.9438 (ml_uncalibrated) | historical_regime |
| 10. Pre-listing immutable close retrieval (ignores post-close input mutations) | point=11.383 (reused_close), interval=[-0.571, 30.833] (rolling_cqr), p+=0.8579 (ml_uncalibrated) | pre_listing_reused_from_close:2026-10-15T12:30:00+00:00 |
| 11. Pre-listing unavailable when closing record missing | point=None (unavailable), interval=[None, None] (unavailable), p+=None (unavailable) | missing_closing_forecast_record |
| 12. Independent interval qualification on baseline point stage (IN_SME pre_open) | point=2.776 (historical_baseline_policy), interval=[2.05, 61.871] (rolling_cqr), p+=0.8076 (historical_prevalence_only) | policy_historical_baseline_only_pre_open, sub_total, sub_qib, sub_nii, sub_retail, sme_interval_without_subscription_lower_subgroup_coverage |
| 13. Tampered/checksum-mismatched bundle rejection | Rejected cleanly with ResearchBundleError before joblib deserialization | artifact_checksum_mismatch |
