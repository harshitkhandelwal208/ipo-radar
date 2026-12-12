# Training Label Audit (Task 04)

Generated 2026-12-12T07:15:20Z. Aggregate counts only (no raw payloads or private paths).

## 1. Exchange Selection, Source Priority, and Zero Policy

- **Exchange selection priority:** `NSE > BSE > MCX-SX` — Prefer NSE whenever NSE appears in resolved exchange tokens (including dual-listed BSE,NSE); use BSE only for BSE-exclusive issues.
- **Reconstruction formula:** `100 * (listing_open / final_offer_price - 1)`
- **Zero & dispute policy:** Verified flat listings (`open == offer > 0` confirmed by primary-exchange OHLC or multi-source agreement) are retained as `0.0%`; unverified placeholder zeros, invalid denominators, missing prices, duplicates, and unresolved conflicts are separated (`list_open_gain_pct = NaN` in primary training) and quarantined.
- **Raw historical archives present locally:** `no`

## 2. Before / After Summary

| Metric | Count |
|---|---|
| Rows audited | 4933 |
| Before: non-null `list_open_gain_pct` | 3958 |
| Before: exact `0.0` `list_open_gain_pct` | 389 |
| After (primary clean): non-null `list_open_gain_pct` | 3569 |
| After (primary clean): verified flat `0.0` kept | 0 |
| Retained non-zero valid labels | 3569 |
| Separated: placeholder zero | 216 |
| Separated: missing listing open price | 970 |
| Separated: invalid/missing denominator (`issue_price <= 0`) | 5 |
| Separated: duplicates dropped | 0 |
| Quarantined: disputed / conflict / impossible | 0 |
| Quarantined: unresolved (raw evidence unavailable) | 173 |
| Secondary exchange quotes excluded before comparison | 0 |

## 3. Aggregate Breakdown by Segment

| Segment | Rows | Before open | Before exact 0 | After clean | Verified 0 kept | Placeholder 0 | Missing price | Invalid denom | Disputed | Unresolved |
|---|---|---|---|---|---|---|---|---|---|---|
| IN_MAIN | 1029 | 658 | 50 | 608 | 0 | 0 | 366 | 5 | 0 | 50 |
| IN_SME | 1758 | 1746 | 161 | 1585 | 0 | 88 | 12 | 0 | 0 | 73 |
| US | 1721 | 1231 | 138 | 1093 | 0 | 128 | 490 | 0 | 0 | 10 |
| HK | 323 | 323 | 40 | 283 | 0 | 0 | 0 | 0 | 0 | 40 |
| OTHER | 102 | 0 | 0 | 0 | 0 | 0 | 102 | 0 | 0 | 0 |

## 4. Aggregate Breakdown by Listing Year

| Year | Rows | Before open | Before exact 0 | After clean | Verified 0 kept | Placeholder 0 | Missing price | Disputed | Unresolved |
|---|---|---|---|---|---|---|---|---|---|
| 2009 | 21 | 16 | 4 | 12 | 0 | 0 | 5 | 0 | 4 |
| 2010 | 173 | 122 | 16 | 106 | 0 | 13 | 49 | 0 | 3 |
| 2011 | 118 | 93 | 15 | 78 | 0 | 12 | 25 | 0 | 3 |
| 2012 | 104 | 100 | 7 | 93 | 0 | 7 | 4 | 0 | 0 |
| 2013 | 177 | 174 | 14 | 160 | 0 | 14 | 3 | 0 | 0 |
| 2014 | 233 | 229 | 30 | 199 | 0 | 30 | 4 | 0 | 0 |
| 2015 | 183 | 172 | 31 | 141 | 0 | 31 | 11 | 0 | 0 |
| 2016 | 189 | 178 | 15 | 163 | 0 | 15 | 11 | 0 | 0 |
| 2017 | 387 | 366 | 30 | 336 | 0 | 12 | 21 | 0 | 18 |
| 2018 | 438 | 414 | 31 | 383 | 0 | 17 | 24 | 0 | 14 |
| 2019 | 232 | 226 | 23 | 203 | 0 | 4 | 5 | 0 | 19 |
| 2020 | 193 | 180 | 24 | 156 | 0 | 6 | 13 | 0 | 18 |
| 2021 | 249 | 201 | 14 | 187 | 0 | 1 | 48 | 0 | 13 |
| 2022 | 312 | 240 | 27 | 213 | 0 | 5 | 71 | 0 | 22 |
| 2023 | 449 | 369 | 42 | 327 | 0 | 11 | 79 | 0 | 31 |
| 2024 | 569 | 357 | 15 | 342 | 0 | 9 | 212 | 0 | 6 |
| 2025 | 631 | 373 | 33 | 340 | 0 | 21 | 258 | 0 | 12 |
| 2026 | 275 | 148 | 18 | 130 | 0 | 8 | 127 | 0 | 10 |

## 5. Aggregate Counts by Reason

| Reason | Count |
|---|---|
| invalid_or_missing_issue_price | 5 |
| missing_listing_open | 970 |
| nonzero_open_gain | 3569 |
| suspected_placeholder_aman_sme_single_source | 85 |
| suspected_placeholder_aman_sme_zero_or_no_close | 1 |
| suspected_placeholder_degenerate_all_zero_bar | 2 |
| suspected_placeholder_thedevastator_spike | 128 |
| unresolved_hk_ohlc_raw_unavailable | 40 |
| unresolved_in_main_multisource_no_ohlc_raw_unavailable | 1 |
| unresolved_in_main_multisource_ohlc_raw_unavailable | 21 |
| unresolved_in_main_single_source_no_ohlc_raw_unavailable | 28 |
| unresolved_in_sme_hf_raw_unavailable | 33 |
| unresolved_in_sme_multisource_raw_unavailable | 40 |
| unresolved_us_ohlc_raw_unavailable | 10 |

## 6. Sensitivity Comparison (Primary Clean vs With Disputed/Unverified)

| Scope | Primary n | Primary med | Primary MAE | Primary %0 | Strict-0-blanked n | Strict MAE | With unresolved n | Unres med | Unres MAE | With disputed/unverified n | All med | All MAE | All %0 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ALL | 3569 | 7.36 | 31.14 | 0.00 | 3569 | 31.14 | 3742 | 6.36 | 30.02 | 3958 | 5.36 | 28.70 | 9.83 |
| IN_MAIN | 608 | 9.12 | 19.45 | 0.00 | 608 | 19.45 | 658 | 6.84 | 18.57 | 658 | 6.84 | 18.57 | 7.60 |
| IN_SME | 1585 | 6.25 | 24.26 | 0.00 | 1585 | 24.26 | 1658 | 5.68 | 23.46 | 1746 | 5.00 | 22.54 | 9.22 |
| US | 1093 | 9.55 | 47.49 | 0.00 | 1093 | 47.49 | 1103 | 9.38 | 47.15 | 1231 | 7.11 | 43.10 | 11.21 |
| HK | 283 | 1.01 | 30.19 | 0.00 | 283 | 30.19 | 323 | 0.00 | 26.48 | 323 | 0.00 | 26.48 | 12.38 |
| OTHER | 0 | n/a | n/a | n/a | 0 | n/a | 0 | n/a | n/a | 0 | n/a | n/a | n/a |

## 7. Evidence Gaps and Notes

- Audited pre-Task-04 processed table (`data/processed/ipos.parquet`, 4,933 rows, matching the pre-zero-fix snapshot with 389 blanked opening returns).
- Reproduce via `.venv/bin/python -m ipo_radar.data.label_audit --out-md docs/LABEL_AUDIT.md` (or `--out-json` / `--out-quarantine`).
- Raw historical HuggingFace workbooks and Kaggle source archives are absent in this checkout; per-source raw px_open prices could not be re-read, so non-placeholder 0.0% candidates remain marked 'unresolved' rather than promoted to 'verified_flat'.
