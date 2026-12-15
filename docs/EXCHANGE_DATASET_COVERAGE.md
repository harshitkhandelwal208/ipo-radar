# Exchange Dataset Coverage (Task 09A.6)

Measured offline via `ipo_radar.data.exchange_native.coverage.evaluate_all_variants()` across reconciled unique India IPO events (`canonical_ipo_id`). Repeated snapshot rows, synthetic fixtures, non-India deals (`US`, `HK`, `OTHER`), and retired GMP fields are strictly excluded.

---

## 1. Universe & Variant Coverage Matrix

- **Total Unique India IPO Identifiers Evaluated (`total_unique_ipos`):** `2,763` (`2,742` reconciled events from `2,787` India rows in `ipos.audited-v2.parquet` + `21` legacy `state.sqlite` keys lacking historical parquet matches).
- **Deduplicated Quarantined / Untrusted Events (`quarantine_count`):** `238` (`208` outcome-quarantined events, `1` `conflicting_dates` identity, `29` `ambiguous` fuzzy-name clusters).

| Variant | Semantics Established | Eligible Unique IPOs | `IN_MAIN` Eligible | `IN_SME` Eligible | Positive / Negative / Flat / Missing Outcomes | Effective Sample Size (`independent_listing_events`) |
| :--- | :---: | ---: | ---: | ---: | :---: | ---: |
| `A_STRUCTURAL_BASELINE` | Yes | **1,147** | 527 | 620 | `946 / 201 / 0 / 68` | 1,147 |
| `B_EXISTING_CONSOLIDATED_BENCHMARK` | Yes | **2,148** | 593 | 1,555 | `1,711 / 437 / 0 / 356` | 2,148 |
| `C_NSE_NATIVE` | Yes | **0** | 0 | 0 | `0 / 0 / 0 / 0` | 0 |
| `D_BSE_NATIVE` | Yes | **0** | 0 | 0 | `0 / 0 / 0 / 0` | 0 |
| `E_VERIFIED_CONSOLIDATED_EXCHANGE` | **No** | **0** | 0 | 0 | `0 / 0 / 0 / 0` | 0 |
| `F_SUBSCRIPTION_TRAJECTORY` | Yes | **0** | 0 | 0 | `0 / 0 / 0 / 0` | 0 |
| `G_FUNDAMENTAL_MARKET_CONTEXT` | Yes | **0** | 0 | 0 | `0 / 0 / 0 / 0` | 0 |

---

## 2. Coverage by Year (`A_STRUCTURAL_BASELINE` vs `B_EXISTING_CONSOLIDATED_BENCHMARK`)

| Year | `A_STRUCTURAL_BASELINE` | `B_EXISTING_CONSOLIDATED_BENCHMARK` | `C`/`D`/`E`/`F`/`G` |
| :---: | ---: | ---: | ---: |
| `2009` | 9 | 12 | 0 |
| `2010` | 37 | 50 | 0 |
| `2011` | 27 | 30 | 0 |
| `2012` | 8 | 25 | 0 |
| `2013` | 3 | 34 | 0 |
| `2014` | 5 | 44 | 0 |
| `2015` | 11 | 56 | 0 |
| `2016` | 21 | 84 | 0 |
| `2017` | 71 | 181 | 0 |
| `2018` | 90 | 200 | 0 |
| `2019` | 46 | 70 | 0 |
| `2020` | 31 | 42 | 0 |
| `2021` | 80 | 109 | 0 |
| `2022` | 116 | 159 | 0 |
| `2023` | 208 | 263 | 0 |
| `2024` | 197 | 321 | 0 |
| `2025` | 101 | 338 | 0 |
| `2026` | 86 | 130 | 0 |
| **Total** | **1,147** | **2,148** | **0** |

---

## 3. Coverage by Prediction Window & Exchange

### By Prediction Window
| Variant | `pre_open` | `opening_day` | `day1` | `day2` | `closing_intraday` | `close` | `pre_listing` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `A_STRUCTURAL_BASELINE` | 1,147 | 1,145 | 1,145 | 1,145 | 1,145 | 1,145 | 1,147 |
| `B_EXISTING_CONSOLIDATED_BENCHMARK` *(static schedule only)* | 1,301 | 1,296 | 1,296 | 1,296 | 1,297 | 1,297 | 2,148 |
| `C_NSE_NATIVE` | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `D_BSE_NATIVE` | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `E_VERIFIED_CONSOLIDATED_EXCHANGE` | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `F_SUBSCRIPTION_TRAJECTORY` | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `G_FUNDAMENTAL_MARKET_CONTEXT` | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

### By Resolved Exchange
| Variant | `BSE,NSE` | `NSE` | `BSE` | `BSE,MCX-SX,NSE` | `unknown` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `A_STRUCTURAL_BASELINE` | 526 | 297 | 168 | 0 | 156 |
| `B_EXISTING_CONSOLIDATED_BENCHMARK` | 579 | 358 | 171 | 1 | 1,039 |
| `C`/`D`/`E`/`F`/`G` | 0 | 0 | 0 | 0 | 0 |

---

## 4. Feature Completeness Within Eligible Events

### `A_STRUCTURAL_BASELINE` (`n = 1,147`)
| Feature | Completeness | Provenance Caveat |
| :--- | ---: | :--- |
| `issue_size_m` | `100.0%` | Pre-issue sizing from audited historical table |
| `lot_size` | `100.0%` | Minimum bid lot size |
| `price_ref` (`price_band` or `issue_price`) | `100.0%` | Falls back to `issue_price` when `price_band` missing |
| `idx_ret_5d`, `idx_ret_20d`, `idx_vol_20d` | `100.0%` | Strict-PIT `indices.parquet` (`NIFTY50`), `0` stale cutoffs |
| `vix_level` | `98.8%` | `INDIAVIX` starts `2010-01-04` (`2009` IPOs lack VIX) |
| `fresh_issue_pct` | `62.6%` | Higher in Mainboard than SME |
| `price_band` (`price_low` & `price_high`) | `32.3%` | RHP/DRHP import needed to eliminate `issue_price` fallback |

### `B_EXISTING_CONSOLIDATED_BENCHMARK` (`n = 2,148`)
- `issue_price`: `100.0%`, `issue_size_m`: `97.1%`, `lot_size`: `94.9%`, `open_date`: `60.6%`, `close_date`: `60.4%`, `sub_total`: `43.7%`, `sub_total_d1`: `35.9%`, `fresh_issue_pct`: `35.7%`, `sub_qib`: `25.4%`.
- Note: Historical subscription fields on `B` carry `historical_final_only` / `historical_timestamp_unknown` provenance and cannot be promoted to exchange-native PIT datasets (`C`–`F`).
