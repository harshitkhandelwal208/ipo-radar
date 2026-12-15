# Fundamental and Prospectus Feature Coverage Audit (Task 09A.4)

This document audits genuine local data coverage for prospectus structural and fundamental features across `data/processed/ipos.audited-v2.parquet` and the private `$IPO_RADAR_CONFIG/filing_import.sqlite` store, strictly separated from synthetic test fixtures.

## 1. Private Filing Store (`$IPO_RADAR_CONFIG/filing_import.sqlite`)

- **Status**: File absent (`0` imported filing records present in the local runtime config directory).
- **Schema compatibility**: Task 08G.4 (`src/ipo_radar/live/filing_import.py`) stores v1 operator-transcribed issue terms (`price_band_low`, `price_band_high`, `issue_price`, `issue_size`, `fresh_issue`, `offer_for_sale`, `face_value`, `lot_size`, `open_date`, `close_date`, `listing_date`) with PDF SHA-256 and page evidence, without an automated financial statement block (`financials = {}`).
- **Genuine verified pre-issue fundamental coverage**: `0.0%` (`0` IPOs).

## 2. Historical Audited Consolidated Dataset (`data/processed/ipos.audited-v2.parquet`)

Total rows: `4,933` (`2,787` India rows = `1,029` `IN_MAIN` + `1,758` `IN_SME`; `1,721` `US`; `323` `HK`; `102` `OTHER`), spanning `2009-03-02` to `2026-10-08` for India (`2009-03-02` to `2026-10-09` overall).

### Fundamental, Valuation, and Underwriting Columns (`0.0%` Genuine Coverage)

Every fundamental and valuation column in `data/processed/ipos.audited-v2.parquet` is **0.0% non-null** across all markets:

| Column | All Markets (`n=4,933`) | India (`n=2,787`) | `IN_MAIN` (`n=1,029`) | `IN_SME` (`n=1,758`) |
|---|---:|---:|---:|---:|
| `pe_issue` | `0` (`0.0%`) | `0` (`0.0%`) | `0` (`0.0%`) | `0` (`0.0%`) |
| `roe` | `0` (`0.0%`) | `0` (`0.0%`) | `0` (`0.0%`) | `0` (`0.0%`) |
| `roce` | `0` (`0.0%`) | `0` (`0.0%`) | `0` (`0.0%`) | `0` (`0.0%`) |
| `debt_equity` | `0` (`0.0%`) | `0` (`0.0%`) | `0` (`0.0%`) | `0` (`0.0%`) |
| `revenue_growth_pct` | `0` (`0.0%`) | `0` (`0.0%`) | `0` (`0.0%`) | `0` (`0.0%`) |
| `pat_margin_pct` | `0` (`0.0%`) | `0` (`0.0%`) | `0` (`0.0%`) | `0` (`0.0%`) |
| `is_loss_making` | `0` (`0.0%`) | `0` (`0.0%`) | `0` (`0.0%`) | `0` (`0.0%`) |
| `mcap_issue_usd_m` | `0` (`0.0%`) | `0` (`0.0%`) | `0` (`0.0%`) | `0` (`0.0%`) |
| `anchor_pct` | `0` (`0.0%`) | `0` (`0.0%`) | `0` (`0.0%`) | `0` (`0.0%`) |
| `n_underwriters` | `0` (`0.0%`) | `0` (`0.0%`) | `0` (`0.0%`) | `0` (`0.0%`) |

### Structural and Schedule Columns in `ipos.audited-v2.parquet`

| Column | All Markets (`n=4,933`) | India (`n=2,787`) | `IN_MAIN` (`n=1,029`) | `IN_SME` (`n=1,758`) | Point-in-Time Caveat |
|---|---:|---:|---:|---:|---|
| `market` | `4,933` (`100.0%`) | `2,787` (`100.0%`) | `1,029` (`100.0%`) | `1,758` (`100.0%`) | Exchange classification |
| `exchange` | `2,691` (`54.6%`) | `1,194` (`42.8%`) | `738` (`71.7%`) | `456` (`25.9%`) | Sparse for historical SME |
| `sector` | `2,688` (`54.5%`) | `1,044` (`37.5%`) | `415` (`40.3%`) | `629` (`35.8%`) | Missing for majority of India rows |
| `open_date` | `1,564` (`31.7%`) | `1,564` (`56.1%`) | `739` (`71.8%`) | `825` (`46.9%`) | Needed for pre-open/session cutoffs |
| `close_date` | `1,559` (`31.6%`) | `1,559` (`55.9%`) | `738` (`71.7%`) | `821` (`46.7%`) | Needed for close cutoff |
| `listing_date` | `4,933` (`100.0%`) | `2,787` (`100.0%`) | `1,029` (`100.0%`) | `1,758` (`100.0%`) | Retrospective anchor only |
| `price_low` / `price_high` | `562` (`11.4%`) | `562` (`20.2%`) | `414` (`40.2%`) | `148` (`8.4%`) | Band-only; scarce pre-2021 & SME |
| `issue_price` | `4,928` (`99.9%`) | `2,782` (`99.8%`) | `1,024` (`99.5%`) | `1,758` (`100.0%`) | **Prohibited before close** (final/post-close) |
| `lot_size` | `2,708` (`54.9%`) | `2,385` (`85.6%`) | `738` (`71.7%`) | `1,647` (`93.7%`) | High coverage in India |
| `issue_size_m` | `4,567` (`92.6%`) | `2,688` (`96.4%`) | `935` (`90.9%`) | `1,753` (`99.7%`) | Retrospective final size in historical rows |
| `fresh_issue_pct` | `930` (`18.9%`) | `930` (`33.4%`) | `596` (`57.9%`) | `334` (`19.0%`) | Partial India coverage |
| `ofs_pct` | `203` (`4.1%`) | `203` (`7.3%`) | `133` (`12.9%`) | `70` (`4.0%`) | Very sparse |

## 3. Genuine Data vs Synthetic Fixtures Separation

- **Genuine fundamental dataset readiness**: `0.0%` coverage in both `ipos.audited-v2.parquet` and `$IPO_RADAR_CONFIG/filing_import.sqlite`. Variant `G_FUNDAMENTAL_MARKET_CONTEXT` cannot train on genuine historical prospectus financials until verified DRHP/RHP/PROSPECTUS filings with v2 financial blocks are acquired and imported with page evidence and publication/availability timestamps.
- **Synthetic test fixtures**: All tests in `tests/test_task09a_fundamentals.py` run offline inside `tmp_path` with synthetic manifests/records (marked clearly as unit verification only and never mixed into genuine coverage counts).
