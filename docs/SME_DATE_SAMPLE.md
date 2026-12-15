# Official SME date recovery sample

Research date: 2026-12-14. Research only; no dataset or production code changes.

## Qualifying audited row

Read directly from `data/processed/ipos.audited-v2.parquet` with pandas:

| Field | Audited value |
| --- | --- |
| ipo_id | `IN_SME:20240105:Kay Cee Energy & I...` |
| company | `Kay Cee Energy & I...` (literal truncation in dataset) |
| market / source | `IN_SME` / `aman_sme` |
| open_date / close_date | null / null |
| listing_date | 2024-01-05 |
| issue_price / lot_size | INR 54 / 2,000 shares |
| issue_size_m | INR 159.3 million |
| list_open_gain_pct | 366.6666666667 |
| list_close_gain_pct | 343.3333333333 |

The row has the required nonmissing lot and opening outcome. It is a date recovery candidate rather than a claim that all readiness gates are satisfied.

## Primary evidence and identity match

[Official NSE archived final prospectus, dated January 3, 2024](https://nsearchives.nseindia.com/emerge/corporates/content/KayCeeEnergy_PROSP.pdf).

| PDF page (one based) | Evidence |
| --- | --- |
| 1 | Legal name Kay Cee Energy & Infra Limited; CIN `U74900RJ2015PLC046976`; public issue opened **2023-12-28**, closed **2024-01-02**. Anchor date is separately identified as 2023-12-27. |
| 2 | Final issue price INR 54, minimum bid and increment 2,000 shares, issue value INR 1,593 lakh, NSE Emerge destination. |
| 51 (printed 48) | Issue timetable repeats the public dates and gives commencement of trading on or before 2024-01-05. |

Legal-name prefix plus exact price, lot, issue value (1,593 lakh = 159.3 million) and compatible listing date provide a strong manual match to the truncated audited row. Proposed research values are `open_date=2023-12-28` and `close_date=2024-01-02`. These are explicit public-issue dates, not dates inferred from listing or anchor bidding.

## Limits and reproducibility

The prospectus trading date is explicitly indicative; it corroborates compatibility with the audited listing date but does not independently establish actual first trading or validate the gain label. No symbol or CIN exists on this audited row, so matching is manually corroborated rather than a stable-key automatic join. Subscription totals, historical publication timestamps, and feature PIT eligibility have not been recovered here. The final prospectus was issued after subscription closed; its retrospective schedule evidence must not be represented as a pre-open observation.

The official PDF was opened and inspected through web PDF extraction (282 pages), including cover, issue terms and timetable. A local curl fetch failed with an HTTP/2 stream reset, so no local PDF artifact or content hash is claimed. Search discovery used `site.nsearchives.nseindia.com "Kay Cee Energy" "PROSPECTUS"`. Recheck the URL and pages before any controlled materialization.

An initial Danish Power prospectus lead was rejected for this sample because the audited Danish row already has opening and closing dates.
