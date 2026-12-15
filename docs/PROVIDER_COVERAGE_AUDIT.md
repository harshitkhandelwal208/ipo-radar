# Provider Coverage Audit (NSE vs Chittorgarh)

Audit conducted at `2026-12-14T06:16:56Z` (`11:46:56 IST`) across live verification payloads, downloaded provider artifacts, snapshot store history, and audited training records.

## 1. Live Active Coverage Discrepancy (`NSE: 4` vs `Chittorgarh: 5`)

Live provider verification (`verify-live`) observed:
- **NSE (`/api/ipo-current-issue`):** `12` total issues returned (`4` active bidding, `2` upcoming, `6` closed/past).
- **Chittorgarh (list + detail crawl):** `34` total issues parsed (`5` active bidding, `13` upcoming, `16` closed).

### Exact Cause of the 4 vs 5 Active Count Difference

The `1`-IPO difference on `2026-12-14` is **not** caused by alias drift or parser failure; it is a **valid exchange-listing boundary (`BSE-only SME`)**:

| Active IPO (Canonical `ipo_id`) | Segment | Exchanges Listed | In NSE? | In Chittorgarh? | Open–Close Dates | Observation State (`2026-12-14 11:46 IST`) |
|---|---|---|---|---|---|---|
| `social worth technologies` (`FIBE`) | `IN_MAIN` | `BSE, NSE` | Yes | Yes | `2026-12-10` to `2026-12-14` | NSE `11:44:38 IST` (`138s`); CG `2026-12-11 17:07 IST` (`66.67h`, **STALE**) |
| `lalbaba engineering` (`LALBABA`) | `IN_MAIN` | `BSE, NSE` | Yes | Yes | `2026-12-10` to `2026-12-14` | NSE `11:44:38 IST` (`138s`); CG `2026-12-11 17:07 IST` (`66.67h`, **STALE**) |
| `atomberg technologies` (`ATOMBERG`) | `IN_MAIN` | `BSE, NSE` | Yes | Yes | `2026-12-11` to `2026-12-15` | NSE `11:44:38 IST` (`138s`); CG `2026-12-11 17:07 IST` (`66.67h`, **STALE**) |
| `oravel stays` (`PRISMOYO`) | `IN_MAIN` | `BSE, NSE` | Yes | Yes | `2026-12-11` to `2026-12-15` | NSE `11:44:38 IST` (`138s`); CG `2026-12-11 17:07 IST` (`66.67h`, **STALE**) |
| `govindah nutrition` (`--`) | `IN_SME` | **`BSE` only** | **No** (absent) | Yes | `2026-12-11` to `2026-12-15` | NSE N/A (`BSE`-only); CG `2026-12-11 17:07 IST` (`66.67h`, **STALE**) |

Across all `34` discovered Chittorgarh pages (`2026-12-14`):
- `5` active (`4` `IN_MAIN`, `1` BSE-only `IN_SME`).
- `13` upcoming (`7` `IN_MAIN`, `3` BSE-only `IN_SME`, `3` NSE-only `IN_SME`).
- `16` closed (`8` `IN_MAIN`, `4` BSE-only `IN_SME`, `4` NSE-only `IN_SME`).

## 2. Company Identity & Alias Resolution Findings

- **OYO vs Oravel Stays:** Chittorgarh URL slug is `/ipo/oyo-ipo/2843/`, while the detail page `<h1>` is `"Oravel Stays IPO Details"`. NSE symbol is `PRISMOYO` with `companyName = "Oravel Stays Limited"`. Canonical normalization (`keys.company_key`) maps both cleanly to `ipo_id = "oravel stays"`.
- **Legacy Snapshot Store Alias Drift (`state.sqlite`):** Historical pre-v2 snapshot inspection (`968` rows across `21` distinct `ipo_id` values from `2026-11-02..03`) revealed two separate `ipo_id` keys for the same company: `"zetwerk manufacturing business"` and `"zetwerk manufacturing businesses"` (`keys.py` singular/plural suffix normalization preserves pluralization differences unless matched through explicit exchange symbols/ISINs).
- **Identity Policy:** Auto-merging ambiguous fuzzy names without exchange symbol or verified ISIN match remains disabled; unmatched/ambiguous pairs are routed to `AliasQuarantine` instead of silent merges.

## 3. Quantitative Source Dependency Metrics

Every ratio below reports exact measured numerators and denominators (not extrapolated). Live single-cycle counts (`n = 5` active IPOs) are separated cleanly from archived snapshot history (`n = 968`) and audited training history (`n = 2,787` India rows).

### A. Live Verification Cycle (`2026-12-14T06:16:56Z`, `n = 5` Active Issues)

| Metric | Numerator / Denominator | Rate | Notes |
|---|---:|---:|---|
| Active IPOs covered by NSE | `4 / 5` | `80.0%` | Excludes BSE-only `IN_SME` (`Govindah Nutrition`) |
| Active `IN_MAIN` covered by NSE | `4 / 4` | `100.0%` | All 4 Mainboard issues listed on NSE+BSE |
| Active `IN_SME` covered by NSE | `0 / 1` | `0.0%` | Only BSE-SME active at probe time |
| Active IPOs covered by Chittorgarh | `5 / 5` | `100.0%` | Covered all active issues, but all `5 / 5` stale (`66.67h`) |
| Active IPOs with fresh consolidated features | `0 / 5` | `0.0%` | Zero eligible issues under current frozen policy |

### B. Legacy Private Snapshot Store (`state.sqlite`, `2026-11-02..03`)

- Total rows: `968` across `21` unique `ipo_id` keys:
  - `chittorgarh` row share: `896 / 968` (`92.56%`) covering `20 / 21` IPOs (`95.24%`).
  - `nse` row share: `72 / 968` (`7.44%`) covering `4 / 21` IPOs (`19.05%`).
  - Dual-provider IPO overlap: `3 / 21` (`14.29%`) — however **`0 / 968` (`0.0%`)** `(ipo_id, day, category)` keys overlapped between NSE and Chittorgarh in that archive (the NSE SMEs returned `{}` category splits and `Bombay Coated` appeared only from NSE).

### C. Audited Training Corpus Coverage (`ipos.audited-v2.parquet`, `n = 2,787` India Rows)

| Field | `IN_MAIN` (`n = 1,029`) | `IN_SME` (`n = 1,758`) | Live NSE Equivalent Populated? |
|---|---:|---:|---|
| `listing_date` | `1029 / 1029` (`100.0%`) | `1758 / 1758` (`100.0%`) | **No** (`None` until past/listed) |
| `issue_size_m` | `935 / 1029` (`90.86%`) | `1753 / 1758` (`99.72%`) | **No** (`None` on open issues) |
| `lot_size` | `738 / 1029` (`71.72%`) | `1647 / 1758` (`93.69%`) | **No** (`None` in `nse.py`) |
| `price_low` / `price_high` | `414 / 1029` (`40.23%`) | `148 / 1758` (`8.42%`) | Partial (`IN_MAIN` yes; `IN_SME` often missing) |
| `fresh_issue_pct` | `596 / 1029` (`57.92%`) | `334 / 1758` (`19.00%`) | **No** (`None` in `nse.py`) |
| `open_date` / `close_date` | `739 / 1029` (`71.82%`) / `738 / 1029` (`71.72%`) | `825 / 1758` (`46.93%`) / `821 / 1758` (`46.70%`) | Yes (when listed on NSE) |
| `sub_total` | `844 / 1029` (`82.02%`) | `571 / 1758` (`32.48%`) | **No** (NSE book is non-equivalent) |
| `sub_qib` | `848 / 1029` (`82.41%`) | `97 / 1758` (`5.52%`) | **No** (non-equivalent denominator; absent on NSE SMEs) |
| `sub_nii` | `843 / 1029` (`81.92%`) | `70 / 1758` (`3.98%`) | **No** |
| `sub_retail` | `795 / 1029` (`77.26%`) | `570 / 1758` (`32.42%`) | **No** |
| `sub_total_d1` / `sub_total_d2` | `404 / 1029` (`39.26%`) / `411 / 1029` (`39.94%`) | `555 / 1758` (`31.57%`) / `560 / 1758` (`31.85%`) | Historical progression only |
