# Exchange-Native Leakage Audit Report (Task 09A.5)

> **Engine:** [`audit_leakage`](../src/ipo_radar/data/exchange_native/leakage.py)  
> **Regression Suite:** [`tests/test_task09a_quality_leakage.py`](../tests/test_task09a_quality_leakage.py)  
> **Fail-Closed Policy:** Any temporal, target, column-layer, provenance-lineage, numeric-alias (`|corr| >= 0.9999` or equality), or cross-fold violation forces `LeakageAuditResult.passed = False` (`schema_version=09a-exchange-native-v1`).

---

## 1. Fail-Closed Guarantees Verified

| Leakage Layer | Enforced Checks |
|---|---|
| **Temporal Causality** | Rejects observations, filings, and identities with `first_available_utc` / `available_at_utc` / `published_at_utc` / `source_time_utc` / `decision_timestamp` `> cutoff_utc`; rejects post-cutoff `revision_time_utc` and backdated provenance (`prov.first_available_utc < max(available_at_utc, revision_time_utc)`). |
| **Same-Day & Issue-Window Market Context** | Rejects `idx_last_date >= open_date` IST, `idx_last_date > cutoff_ist_date`, incomplete same-day NSE session (`< 15:30 IST`), and `idx_ret_issue_window`. |
| **Pre-Close Window Restrictions** | Rejects non-null `issue_price`, bare final subscription columns (`sub_qib`, `sub_nii`, `sub_snii`, `sub_bnii`, `sub_retail`, `sub_employee`, `sub_shareholder`, `sub_total`), and future-day/final-hour trajectory features across `pre_open`, `opening_day`, `day1`, `day2`, and `closing_intraday`. |
| **Rolling Peer Outcomes** | Rejects rolling/contextual peer IPO outcomes whose `outcome_available_utc` (or `listing_outcome_available_utc(listing_date)`) exceeds `cutoff_utc`. |
| **Column Layers & GMP Retirement** | Blocks `LABEL_COLUMNS`, `DIAGNOSTIC_COLUMNS`, `PROHIBITED_FEATURE_TOKENS`, retired GMP aliases (`gmp`, `grey_market`, `kostak`, `subject_to_sauda`, `unofficial_premium`, etc.), and any column outside explicit `allowed_features`. |
| **Lineage & Hidden Target Alias Detection** | Inspects `FeatureProvenance.formula` / `provider` / `value` AND computes pairwise exact equality, Pearson `|corr| >= 0.9999`, and target rank checks against `list_open_gain_pct`, `list_close_gain_pct`, `px_open`, `px_close`, and `label_positive`. |
| **Cross-Fold Isolation** | Rejects any `canonical_ipo_id` appearing in multiple folds (e.g., `day1` in `train`, `close` in `test`) or training rows with `outcome_available_utc >= fold_cutoff_utc`. |

---

## 2. Offline Audit Across Reconstructed India Evidence

Auditing the `2,787` India rows from `reconstruct_historical_evidence()` reconciled via `reconcile_identities()` (`1,556` unique India IPOs with valid `(open_date, close_date)` schedules):

| Audit Run | Scope & Inputs | `passed` | Temporal Violations | Target Violations | Lineage Violations | Measured Findings |
|---|---|---|---:|---:|---:|---|
| **1. Historical Archive (`close` window)** | `1,556` unique IPO `TrainingExample`s built from `historical_records` (`first_available_utc = 2026-12-12T07:34:08Z`) | `False` | `2,546` | `0` | `0` | `1,886` `feature_available_after_cutoff` + `660` `evidence_after_cutoff`: static post-hoc parquet rows have post-issue `first_available_utc` (`2026-12-12`) > historical `close` cutoffs, confirming they cannot masquerade as genuine PIT exchange-native observations. |
| **2. Historical Archive (`day1` window)** | Same `1,556` IPOs audited at `day1` cutoff with `sub_total` / `sub_qib` included | `False` | `4,330` | `0` | `0` | `1,886` `feature_available_after_cutoff` + `1,784` `final_subscription_in_pre_close_window` + `660` `evidence_after_cutoff`: blocks post-close final subscription columns in `day1`. |
| **3. Structural + Market Context Tabular Matrix (missing cutoffs)** | `2,787` India rows (`11` structural + pre-open index context columns), `strict=True`, no `cutoff_utc` | `False` | `2,787` | `0` | `0` | Fail-closed `missing_cutoff_utc` on every eligible row lacking an explicit causal cutoff timestamp. |
| **4. Structural + Market Context Matrix (`pre_open` with cutoffs)** | `1,557` India rows with `open_date`/`close_date` and resolved `pre_open` `cutoff_utc`, `allowed_features` explicit | `True` | `0` | `0` | `0` | All 5 audit checks passed (`prohibited_columns_and_allowlist`, `temporal_causality`, `target_and_alias_isolation`, `provenance_lineage`, `cross_fold_isolation`) with zero false positives across legitimate features. |
| **5. Injected Hidden Target Alias (`alpha_secret_feat`)** | Same `1,557` India rows with `alpha_secret_feat = 1.5 * list_open_gain_pct + 2.0` | `False` | `0` | `1` | `0` | Caught immediately via `near_identity_target_correlation` (`|corr| >= 0.9999`) despite a benign column name. |

---

## 3. Adversarial Regression Coverage (Scenarios 38–46)

Verified offline in [`tests/test_task09a_quality_leakage.py`](../tests/test_task09a_quality_leakage.py) (`tmp_path`-isolated, zero network calls):

- **Scenario 38:** Future market index close mutation (`>= open_date`) leaves `point_in_time_context` features identical (`context_as_of = 2026-01-02`) and passes `audit_leakage`.
- **Scenario 39:** Future listing outcome mutation (`+88%` vs `-32%`) leaves `compute_subscription_features` + `extract_structural_and_fundamental_features` hashes identical and passes `audit_leakage`.
- **Scenario 40:** Final `sub_total` and `issue_price` rejected across all 5 pre-close windows (`pre_open`, `opening_day`, `day1`, `day2`, `closing_intraday`), and `final_hour_change_*` rejected in `closing_intraday`.
- **Scenario 41:** Splitting windows of one `canonical_ipo_id` across `train`/`test` rejected (`cross_fold_ipo_overlap`); training outcomes with `outcome_available_utc >= fold_cutoff_utc` rejected.
- **Scenario 42:** Same-day index close (`idx_last_date >= open_date`), `idx_ret_issue_window`, and future peer IPO outcomes inside rolling features rejected.
- **Scenario 43:** Hidden numeric/rank target aliases (`alpha_secret_feat`, `beta_rank_alias`, `hidden_open_px_copy`), unapproved columns outside `allowed_features`, and `px_open` formulas in `FeatureProvenance` rejected.
- **Scenario 44:** Retired GMP aliases (`gmp_pct`, `grey_market_premium`, `kostak_inr`, `subject_to_sauda_val`) and GMP provenance formulas/providers rejected.
- **Scenario 45:** Late `available_at_utc > cutoff_utc`, post-cutoff `revision_time_utc`, backdated `FeatureProvenance.first_available_utc`, and post-cutoff `identity.decision_timestamp` blocked.
- **Scenario 46 & Order Invariance:** IPOs lacking pre-cutoff evidence or valid cutoffs marked ineligible (`NO_PRE_CUTOFF_EVIDENCE`), extreme valid returns (`+320%`) and `verified_flat` (`0.0%`) preserved without stripping, and row-shuffled datasets yield identical quality/leakage audit verdicts.
