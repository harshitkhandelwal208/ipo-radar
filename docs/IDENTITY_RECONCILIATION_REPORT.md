# Task 09A.2 — Offline Identity Reconciliation Report (`IDENTITY_RECONCILIATION_REPORT.md`)

> **Engine:** [`reconcile_identities`](../src/ipo_radar/data/exchange_native/identity.py)  
> **Regression Suite:** [`tests/test_task09a_identity.py`](../tests/test_task09a_identity.py) (`9 passed in 0.28s`)  
> **Audit Scope:** Read-only offline reconciliation across `data/processed/ipos.audited-v2.parquet` (India rows), `tests/fixtures/live`, `data/raw/{nse,chittorgarh}`, and `$IPO_RADAR_CONFIG/state.sqlite` (zero network calls, zero protected artifact writes).

---

## 1. Cross-Source Measured Reconciliation Summary

| Dataset / Store | Input Records | Resolved Events | Unique Issuers | Unique Securities | Duplicates Collapsed | Quarantines | Multi-Event Issuers | Reused Symbols |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `data/processed/ipos.audited-v2.parquet` (`country == "IN"`) | 2,787 | 2,742 | 2,736 | 2,738 | 45 | 1 | 6 | 0 |
| `tests/fixtures/live` (Chittorgarh HTML + NSE JSON) | 28 | 19 | 19 | 19 | 9 | 0 | 0 | 0 |
| `data/raw/{nse,chittorgarh}` (cached HTML & JSON) | 67 | 65 | 65 | 65 | 2 | 0 | 0 | 1 (`NSE:TST08F`) |
| `$IPO_RADAR_CONFIG/state.sqlite` (`live_subscription_snapshots`) | 24 distinct keys (`968` rows) | 20 | 20 | 20 | 4 | 0 | 0 | 0 |

Across all four datasets, `unique_event_count == resolved_identity_count` and `len({i.canonical_ipo_id}) == resolved_identity_count` held with **zero** duplicate event emissions.

---

## 2. State & Mapping Method Breakdown

| Dataset | `verified` | `candidate` | `ambiguous` | `conflicting` | `unmatched` | `quarantined` | Primary Mapping Methods |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `ipos.audited-v2.parquet` (`IN`) | 1,091 | 1,617 | 33 | 1 | 0 | 0 | `single_name_date`: 1,609, `single_nse_symbol`: 1,091, `fuzzy_name_date`: 33, `normalized_name_date`: 8, `nse_symbol_window`: 1 |
| `tests/fixtures/live` | 16 | 3 | 0 | 0 | 0 | 0 | `single_nse_symbol`: 10, `nse_symbol_window`: 6, `single_name_date`: 2, `normalized_name_date`: 1 |
| `data/raw/{nse,chittorgarh}` | 1 | 54 | 2 | 0 | 8 | 0 | `single_name_date`: 54, `single_nse_symbol`: 9, `documented_alias_with_id`: 1, `normalized_name_date`: 1 |
| `$IPO_RADAR_CONFIG/state.sqlite` | 0 | 20 | 0 | 0 | 0 | 0 | `single_name_date`: 16, `normalized_name_date`: 3, `documented_alias`: 1 |

### Market & Exchange Breakdown (`ipos.audited-v2.parquet` India)
- **Markets:** `IN_MAIN`: `1,002` resolved events (`1,029` raw rows); `IN_SME`: `1,740` resolved events (`1,758` raw rows).
- **Exchanges:** `BSE,NSE`: `736`, `NSE`: `406`, `BSE`: `203`, `BSE,MCX-SX,NSE`: `1`, `unknown`: `1,396` (legacy rows lacking exchange metadata).

---

## 3. Notable Real-Data Findings & Case Studies

### 3.1 `Zetwerk Manufacturing Business` vs. `Zetwerk Manufacturing Businesses` (`state.sqlite` & `data/raw`)
- **Legacy defect observed:** `$IPO_RADAR_CONFIG/state.sqlite` (`968` snapshot rows) stored `exchange=""` and `exchange_id=""` across all `24` distinct `(ipo_id, source, exchange, exchange_id, provider)` keys and split Zetwerk across two `ipo_id`s: `'zetwerk manufacturing business'` (`7` rows on `2026-11-03`) and `'zetwerk manufacturing businesses'` (`49` rows on `2026-11-02`), while `data/raw/chittorgarh/ipo_zetwerk-ipo_3091.html` carried `open_date=2026-10-15`.
- **Reconciliation behavior:** With `DOCUMENTED_ALIASES` active and matching `open_date`, both collapse into one event (`documented_alias`, state `candidate` without an exchange ID); with `known_aliases=[]`, they collapse via `fuzzy_name_date` as `ambiguous` (never silently `verified`).
- **Additional `state.sqlite` collapses:** `hgs`, `maxwell engineering solutions`, and `vedant poly fabs` (each appearing under both `chittorgarh` and `nse` with `exchange=""` in legacy SQLite) reconciled cleanly across sources (`4` duplicates collapsed total).

### 3.2 `Oravel Stays` / `OYO` / `PRISMOYO` (`data/raw`)
- **Legacy gap:** `data/raw/chittorgarh/ipo_oyo-ipo_2843.html` parses as `company='Oravel Stays'`, `symbol=''`, `market='IN_MAIN'`, `exchange='BSE,NSE'`, `open_date=2026-12-11`, whereas `data/raw/nse/bid-PRISMOYO.json` uses ticker `PRISMOYO` (`updateTime: 14-Dec-2026 11:44:38 hrs`). Pure `company_key` matching (`oravel stays` vs `prismoyo`) fails completely.
- **Reconciliation behavior:** Via the documented `OYO` / `PRISMOYO` <-> `Oravel Stays Limited` alias rule + compatible `open_date`, both merge into `ipo:IN_MAIN:oravel_stays:7f6f30e792` (`resolution_state="verified"`, `mapping_method="documented_alias_with_id"`, `nse_symbol="PRISMOYO"`, `exchanges=("BSE", "NSE")`). When `as_of_utc` precedes the alias timestamp, the alias is strictly excluded.

### 3.3 BSE-Only SME: `Govindah Nutrition` (`data/raw`)
- `data/raw/chittorgarh/ipo_govindah-nutrition-ipo_2744.html` parses as `market='IN_SME'`, `exchange='BSE'`, `open_date=2026-12-11`, `close_date=2026-12-15`, `listing_date=2026-12-18`, with no NSE symbol.
- Reconciles as `ipo:IN_SME:govindah_nutrition:f6b70f704b` (`market="IN_SME"`, `exchanges=("BSE",)`, `nse_symbol=None`, `resolution_state="candidate"` when un-ID'd in HTML cache, upgrading to `"verified"` once BSE scrip code / ISIN is supplied).

### 3.4 Undated Bid Snapshot Guard: `Atomberg Technologies` vs `bid-ATOMBERG.json` (`data/raw`)
- `data/raw/chittorgarh/ipo_atomberg-technologies-ipo_3227.html` carries `open_date=2026-12-11`, while `data/raw/nse/bid-ATOMBERG.json` has only bid rows (`open_date=None`).
- Because `bid-ATOMBERG.json` lacks a compatible date window, `reconcile_identities` refuses to auto-merge by brand name alone and flags both `ipo:IN_MAIN:atomberg_technologies:94546dab84` and `ipo:IN_MAIN:atomberg:accf186b6a` as `ambiguous`.

### 3.5 Legacy Parquet Duplicates, Conflicts & Multi-Event Issuers (`ipos.audited-v2.parquet`)
- **Conflicting Dates Quarantine (`1`):** `Mrs. Bectors Food Specialities` (`BECTORFOOD`, `IN_MAIN:187`, `listing_date=2020-12-24`) vs. `Mrs. Bectors Food IPO` (`BECTORFOOD`, `IN_MAIN:20201228:Mrs. Bectors Food IPO`, `listing_date=2020-12-28`) collapsed into one `conflicting` identity (`ipo:IN_MAIN:mrs_bectors_food_specialities:5a021f0068`) with `QuarantineRecord(reason_code="conflicting_dates")`.
- **Duplicate Rows Collapsed (`45` total):** Includes `33` truncated/pluralized duplicates (`fuzzy_name_date` -> `ambiguous`, e.g., `DU Digital Technologies` vs `DU Digital Global ...`, `Wakefit Innovations Ltd.` vs `Wakefit Innovation...`, `Indian Railway Finance Corporation Limited` vs `indian railway finance corpora`) and `8` exact-name duplicates (`normalized_name_date` -> `candidate`, e.g., `Galaxy Surfactants` x3, `Power Grid Corpora...` x3 in 2010 and x3 in 2013, `Engineers India Lt...` x2 in 2010 and x2 in 2014).
- **Multi-Event Issuers (`6` genuine IPO+FPO issuers):**
  - `DJ Mediaprint & Logistics` (`DJML`: 2020 IPO & 2022 FPO, same `issuer_id` and `security_id`, distinct `event_id`s)
  - `Omfurn India` (`2017-10-13` IPO & `2024-03-28` FPO)
  - `Meera Industries` (`2017-05-15` IPO & `2019-06-26` FPO)
  - `Ashapuri Gold Ornament` (`2019-03-27` IPO & `2021-03-17` FPO)
  - `Madhav Copper` (`2017-02-06` IPO & `2020-02-06` FPO)
  - `Ambition Mica` (`2015-07-14` IPO & `2017-11-29` FPO)
- **Disjoint Legacy Mislink Guard:** Legacy parquet pairs with identical/truncated names but disjoint NSE symbols (`CAREERP` vs `MAPMYINDIA` on `c.e. info systems`, `SANGHVIFOR` vs `SANSERA` on `sansera engineering`, `EQUITAS` vs `EQUITASBNK`) are strictly prevented from sharing `issuer_id` without ISIN/CIN/alias evidence.
