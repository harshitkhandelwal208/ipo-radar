# Exchange-Native Data Quality Audit Report (Task 09A.5)

> **Engine:** [`audit_quality`](../src/ipo_radar/data/exchange_native/quality.py) & [`audit_quality_with_quarantines`](../src/ipo_radar/data/exchange_native/quality.py)  
> **Regression Suite:** [`tests/test_task09a_quality_leakage.py`](../tests/test_task09a_quality_leakage.py)  
> **Audit Policy & Scope:** Read-only offline audit across `reconstruct_historical_evidence()` (`data/processed/ipos.audited-v2.parquet`, `label_quarantine.parquet`, `$IPO_RADAR_CONFIG/state.sqlite`) reconciled against `reconcile_identities()` (`schema_version=09a-exchange-native-v1`, `audit_policy_version=task04.1-v2`, zero network calls, zero scaler/imputer fitting, zero extreme-return stripping).

---

## 1. Executive Summary & Population Integrity Verdict

Running `audit_quality_with_quarantines(historical_records, quarantined=quarantine_records, identities=identities, outcomes=outcome_labels)` on the **`2,787`** reconstructed India records (`IN_MAIN`: `1,029`; `IN_SME`: `1,758`) yields `eligible=False` because static historical archives contain uncollapsed duplicates, unverified timestamps, missing bidding schedules, and an OHLC anomaly.

| Integrity Check | Status | Measured Count / Detail |
|---|---|---|
| `unique_ipo_window_keys` | PASS | `0` duplicate `(canonical_ipo_id, window)` keys in raw `ipo_id` index |
| `unique_event_count_integrity` | PASS | `has_window_dimension=False`, `multi_window_inflation_ratio=1.0` |
| `timeline_ordering` | PASS | `0` rows with `open_date > close_date`, `close_date > listing_date`, or `listing_date < open_date` |
| `finite_numeric_values` | PASS | `0` `+/-inf` values in reconstructed records |
| `positive_denominators` | PASS | `0` non-positive `lot_size` / `issue_size_m` where present (`5` missing `issue_price` tracked separately) |
| `quarantined_label_isolation` | PASS | `0` quarantined/disputed outcomes leaked with non-null `list_open_gain_pct` |
| `outcome_consistency` | PASS | `0` conflicting multi-source `OutcomeLabel`s per legacy `ipo_id` |
| `uncollapsed_exchange_duplicates` | FAIL | **`45`** uncollapsed duplicate rows across **`42`** reconciled `CanonicalIPOIdentity` clusters (`2,787` raw rows -> `2,742` unique events; `87` `UNCOLLAPSED_EXCHANGE_DUPLICATE` records emitted) |
| `invalid_identity_in_eligible_row` | FAIL | **`2`** rows (`Mrs. Bectors Food Specialities`) mapped to a `conflicting` identity (`conflicting_dates`) |
| `invalid_or_negative_prices` | FAIL | **`1`** impossible OHLC row (`IN_MAIN:138`, `power mech projects limited`, `listing_date=2015-08-26`, `list_high_gain_pct=-6.25` < `list_low_gain_pct=3.59375`) |
| `unknown_source_semantics` | FAIL | **`2,045`** rows carry `historical_timestamp_unknown` (missing `open_date`/`close_date` or undated `sub_*_d1/d2/d3`) |
| `eligible_row_without_pre_cutoff_evidence` | FAIL | **`1,148`** non-quarantined rows lack `(open_date, close_date)` needed to build a causal prediction cutoff (`NO_PRE_CUTOFF_EVIDENCE`) |
| `missing_open_label_in_eligible_row` | WARN | **`383`** non-quarantined rows lack a clean open label (`378` `missing_price`, `5` `invalid_denominator`) |

- **Total quarantine counts (input + quality-emitted):** `UNVERIFIED_EVIDENCE_IN_ELIGIBLE_ROW`: `2,045`; `NO_PRE_CUTOFF_EVIDENCE`: `1,148`; `UNRESOLVED`: `121`; `PLACEHOLDER_ZERO`: `90`; `UNCOLLAPSED_EXCHANGE_DUPLICATE`: `87`; `BAD_IDENTITY_IN_ELIGIBLE_ROW`: `2`; `IMPOSSIBLE_OHLC_HIGH_LT_LOW`: `1`.
- **Distinct invalid example IDs flagged:** `2,132` of `2,787`.
- **Supplemental store (`state.sqlite`):** `968` snapshot rows across `21` unique `ipo_id`s, all classified as `legacy_unknown` (`2026-11-02T07:00:12.911777+00:00` to `2026-11-03T16:44:57.594070+00:00`).

---

## 2. Read-Only Target Distribution & Extreme Return Preservation

Extreme valid IPO returns are **never clipped, winsorized, or stripped** (`extremes_stripped=False`), and missing outcomes remain `None`/`NaN`:

| Target | `n` | Mean (%) | Std (%) | Min (%) | P10 (%) | P25 (%) | Median (%) | P75 (%) | P90 (%) | P99 (%) | Max (%) | % > 0 | % == 0.0 (Verified Flat) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `list_open_gain_pct` | 2,193 | 21.0317 | 40.3877 | -50.0000 | -6.5000 | 0.9091 | 6.8056 | 25.3333 | 73.6696 | 181.9905 | 386.6667 | 79.5258 | 0.0000 |
| `list_close_gain_pct` | 2,242 | 12.6797 | 50.1982 | -98.3158 | -35.0592 | -5.0000 | 5.0561 | 27.2151 | 71.9250 | 187.1365 | 411.0000 | 66.1017 | 0.0000 |

- **Extreme valid open returns preserved:** `82` IPOs with `list_open_gain_pct > 100%`, `18` with `> 200%`, `0` with `< -50%`.
- **Zero-value policy:** `0` verified flat open zeros (`verified_flat`); `211` unverified/placeholder `0.0%` candidates remain quarantined (`121` `unresolved`, `90` `placeholder_zero`).

---

## 3. Category Imbalance & Missingness Summary

- **Market split (`2,787` India rows):** `IN_MAIN`: `1,029` (`36.92%`, `overall_missing_rate=0.495538`); `IN_SME`: `1,758` (`63.08%`, `overall_missing_rate=0.671752`).
- **Overall feature missingness across `33` raw fields:** `0.606691`.
- **Exchange token coverage:** `unknown`: `1,593` (`57.16%`), `BSE,NSE`: `718`, `NSE`: `253`, `BSE`: `222`, `BSE,MCX-SX,NSE`: `1`.
- **Selected field missingness rates (`n=2,787`):**
  - Core issue terms: `issue_price` `0.18%` (`5`), `issue_size_m` `3.55%` (`99`), `lot_size` `14.42%` (`402`), `fresh_issue_pct` `66.63%` (`1,857`), `price_low` / `price_high` `79.83%` (`2,225`), `ofs_pct` `92.72%` (`2,584`), `symbol` `59.99%` (`1,672`), `sector` `62.54%` (`1,743`).
  - Final consolidated subscriptions: `sub_total` `49.23%` (`1,372`), `sub_retail` `51.02%` (`1,422`), `sub_qib` `66.09%` (`1,842`), `sub_nii` `67.24%` (`1,874`), `sub_snii` / `sub_bnii` `87.19%` (`2,430`), `sub_employee` `90.24%` (`2,515`), `sub_shareholder` `99.71%` (`2,779`).
  - Legacy day-wise subscriptions: `sub_total_d1` `65.59%` (`1,828`), `sub_total_d2` `65.16%` (`1,816`), `sub_total_d3` `77.00%` (`2,146`), `sub_qib_d1` `87.37%` (`2,435`), `sub_qib_d2` `83.85%` (`2,337`), `sub_qib_d3` `94.22%` (`2,626`).

---

## 4. Year Coverage Drift (`2009`–`2026`)

| Year | Rows | Clean Open | `IN_MAIN` | `IN_SME` | SME Share | Mean Open (%) | Median Open (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2009 | 21 | 12 | 21 | 0 | 0.0000 | 5.7250 | 3.3333 |
| 2010 | 105 | 51 | 105 | 0 | 0.0000 | 11.2468 | 7.1988 |
| 2011 | 58 | 30 | 58 | 0 | 0.0000 | 4.9940 | 3.5970 |
| 2012 | 29 | 25 | 16 | 13 | 0.4483 | 10.3730 | 1.4815 |
| 2013 | 40 | 34 | 6 | 34 | 0.8500 | 13.0173 | 3.5671 |
| 2014 | 50 | 44 | 9 | 41 | 0.8200 | 11.1188 | 4.2000 |
| 2015 | 69 | 57 | 27 | 42 | 0.6087 | 5.9207 | 3.1746 |
| 2016 | 102 | 85 | 36 | 66 | 0.6471 | 9.0452 | 5.5556 |
| 2017 | 230 | 185 | 47 | 183 | 0.7957 | 11.4335 | 7.5000 |
| 2018 | 247 | 204 | 38 | 209 | 0.8462 | 4.5205 | 2.1111 |
| 2019 | 97 | 76 | 24 | 73 | 0.7526 | 7.2487 | 1.9048 |
| 2020 | 69 | 43 | 24 | 45 | 0.6522 | 13.0720 | 1.9500 |
| 2021 | 168 | 116 | 91 | 77 | 0.4583 | 19.8696 | 4.4009 |
| 2022 | 200 | 163 | 46 | 154 | 0.7700 | 29.9357 | 12.7119 |
| 2023 | 334 | 272 | 85 | 249 | 0.7455 | 35.4723 | 19.7826 |
| 2024 | 384 | 326 | 134 | 250 | 0.6510 | 51.1248 | 32.5765 |
| 2025 | 424 | 340 | 154 | 270 | 0.6368 | 11.3658 | 4.8501 |
| 2026 | 160 | 130 | 108 | 52 | 0.3250 | 11.6814 | 6.7567 |

---

## 5. Survivorship & Exclusion Selection Bias Indicators

Comparing included vs excluded cohorts reveals strong non-random missingness:

- **Close return when `list_open_gain_pct` is present (`n=2,006`):** mean `+14.7677%`, median `+7.6250%`, `pct_positive=68.25%`.
- **Close return when `list_open_gain_pct` is missing (`n=236`):** mean **`-5.0681%`**, median **`-0.7292%`**, `pct_positive=47.88%`.
- **Exclusion rates (label-quarantined):** overall `7.57%` (`IN_MAIN`: `4.86%`, `IN_SME`: `9.16%`).
- **Clean open label rate by metadata completeness:**
  - With `(open_date, close_date)` schedule: `85.16%` vs without schedule: `70.49%`.
  - With resolved exchange token: `83.92%` vs without exchange token: `74.76%`.
- **Implication:** Downstream modeling and readiness evaluations must track missing-open exclusions explicitly and avoid silently assuming MCAR across missing listing-open or missing-schedule IPOs.
