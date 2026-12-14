# Source Semantic Equivalence Report (NSE vs Chittorgarh vs BSE)

Empirical semantic comparison of NSE Exchange Bid Details (`/api/ipo-bid-details`), Chittorgarh Consolidated Subscription Tables (`ipoBiddingDetails`), and BSE Public Issue Disclosures against the frozen `07d.1-research-v1` training distribution (`ipos.audited-v2.parquet`).

## Executive Finding

**Matching field names (`sub_total`, `sub_qib`, `sub_nii`, `sub_retail`) do NOT denote semantic equivalence across providers.**

Direct comparison across active Mainboard IPOs (`ATOMBERG`, `FIBE`, `LALBABA`, `PRISMOYO`) proves two structural divergences that make **direct NSE-for-Chittorgarh substitution scientifically invalid** under frozen model `07d.1-research-v1`:

1. **Exchange Scope Mismatch (NSE-only Book vs Consolidated `NSE + BSE`):** NSE `/api/ipo-bid-details` reports bids placed only on the NSE book, whereas Chittorgarh (and `ipos.audited-v2.parquet`) records consolidated cumulative demand across both NSE and BSE.
2. **Denominator Mismatch (Anchor Portion Inclusion vs Ex-Anchor Net Public Offer):** On several book-built issues, NSE's `noOfSharesOffered` includes Anchor Investor shares in the QIB and Total denominators, whereas Chittorgarh's offered shares exclude the Anchor portion (`ex-Anchor net public offer`), matching statutory RHP ex-anchor multiples.

## Direct Matched-Issue Comparison (`2026-12-14` NSE vs `2026-12-11` Chittorgarh)

Note: NSE snapshots were captured **66.6 hours later** (`2026-12-14 11:44:38 IST`) than Chittorgarh's stale snapshots (`2026-12-11 17:07:00 IST`). Because IPO cumulative bids cannot decrease over time, any issue where later NSE multiples are **strictly lower** than earlier Chittorgarh multiples proves single-exchange under-coverage and/or denominator inflation.

| Issue (`Symbol` / `ipo_id`) | Metric | NSE Offered (`Dec 14 11:44`) | CG Offered (`Dec 11 17:07`) | NSE Multiple (`Dec 14`) | CG Multiple (`Dec 11`) | Semantic Finding |
|---|---|---:|---:|---:|---:|---|
| **Atomberg Tech** (`ATOMBERG`) | `sub_qib` | `31,307,679` | `21,301,913` | `0.360x` | `0.97x` | **`+10.01M` anchor shares in NSE denominator** + NSE-only book |
| `ATOMBERG` | `sub_total` | `57,736,392` | `47,728,706` | `5.095x` | `2.42x` | Denominator differs by `10,007,686` shares |
| **Social Worth (`FIBE`)** | `sub_qib` | `15,651,497` | `15,651,497` | **`0.357x`** | **`1.20x`** | Identical denominator, **NSE QIB demand is only 30% of earlier CG consolidated QIB** (BSE QIB excluded) |
| `FIBE` | `sub_total` | `56,524,311` | `55,406,600` | **`0.199x`** | **`0.39x`** | NSE single-exchange total misses BSE retail/QIB demand |
| **Lalbaba Eng.** (`LALBABA`) | `sub_qib` | `4,835,002` | `4,835,002` | **`0.0063x`** | **`0.07x`** | Over **11x difference** (`30,275` NSE QIB bids vs BSE-routed QIB bids) |
| `LALBABA` | `sub_total` | `16,922,502` | `16,292,345` | `4.613x` | `1.59x` | Denominator differs by `630,157` shares |
| **Oravel Stays** (`PRISMOYO`) | `sub_qib` | `837,250,000` | `772,846,153` | **`0.469x`** | **`0.55x`** | **`+64.40M` shares in NSE denominator** + BSE demand excluded |
| `PRISMOYO` | `sub_total` | `1,535,867,422` | `1,417,717,946` | `0.402x` | `0.44x` | Denominator differs by `118,149,476` shares |

## Equivalence Classification Table

| Field Group | Mapping | Status | Exact Reason |
|---|---|---|---|
| Market Indices (`NIFTY50`, `INDIAVIX`) | Historical Parquet <-> NSE `/api/allIndices` | **Verified Equivalent** | Exact same underlying closing index series (`0` denominator ambiguity). |
| Schedule (`open_date`, `close_date`) | Chittorgarh <-> NSE `IN_MAIN` | **Verified Equivalent** | Exchange issue window dates align on Mainboard listings. |
| Price Band (`price_low`, `price_high`) | Chittorgarh <-> NSE `IN_MAIN` (`EQ`) | **Verified Equivalent (IN_MAIN)** | Equivalent upper/lower price bounds on Mainboard; **absent on many NSE SMEs**. |
| Structure (`lot_size`, `issue_size_m`, `fresh_issue_pct`, `ofs_pct`, `listing_date`) | Chittorgarh <-> NSE live feed | **Unavailable on NSE** | `nse.py` sets all 5 fields to `None` on open issues. |
| Subscription Multiples (`sub_qib`, `sub_nii`, `sub_snii`, `sub_bnii`, `sub_retail`, `sub_total`) | Chittorgarh <-> NSE `/api/ipo-bid-details` | **Incompatible (`DO NOT SUBSTITUTE`)** | Single-exchange book + anchor-inclusive denominators bias `log_sub_*`, `ratio_*`, and D1->D2->Close growth rates vs consolidated `07d.1-research-v1` training data. |
| SME Category Splits (`HGSINDIALT`, `MAXENGS`, `VPFL`) | Chittorgarh <-> NSE SME `bid-*.json` | **Incompatible / Unavailable** | NSE SME bid payloads returned `rows=0`, `sub={}`. |
| BSE Public Issue Multiples | Consolidated <-> BSE ASPX/XHR | **Unverified** | No verified historical consolidated parity or machine-readable API contract; summing `NSE + BSE` cannot recover unified denominators without anchor deduction & cross-exchange de-duplication. |

## Additional Merge Precedence Finding (`live/merge.py`)

Code inspection of `merge._merge_chittorgarh()` revealed that when both NSE and Chittorgarh supply rows for an active IPO, NSE fields currently take precedence on `sub[k]` while missing keys (e.g., if NSE lacked `sub_qib` while reporting `sub_total`) are filled from Chittorgarh. Consequently:
1. A merged `LiveIPO` record can contain **NSE single-exchange `sub_*` alongside Chittorgarh consolidated `sub_*`**.
2. `07d.1-research-v1` inference cannot silently substitute single-exchange NSE subscription ratios without breaking distribution parity with `ipos.audited-v2.parquet`.

Under Task `08G.2`, `provider_resilience.evaluate_provider_capabilities()` explicitly detects and flags `incompatible_subscription_semantics` whenever single-exchange NSE subscription multiples would be relied upon for frozen `07d.1-research-v1` scoring.
