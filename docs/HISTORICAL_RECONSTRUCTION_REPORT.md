# Historical Reconstruction Report (Task 09A.1)

Reconstructed strictly offline and read-only via `ipo_radar.data.exchange_native.reconstruct.reconstruct_historical_evidence()` (`schema_version=09a-exchange-native-v1`, `dataset_version=exchange-native-v1`, `audit_policy_version=task04.1-v2`, `read_only=True`, `network_calls=0`).

## 1. Global-to-India Population Reconciliation (`4,933` -> `2,787` / `3,569` -> `2,193`)

Why global audited clean open labels (`3,569`) do **not** equal exchange-native India training examples:

| Stage / Filter | Total Rows | Clean Open Labels | Verified Flat (`0.0%`) | Clean Close Labels | Explanation |
|---|---|---|---|---|---|
| **Global audited input (`ipos.audited-v2.parquet`)** | **4,933** | **3,569** | **0** | **3,893** | Combined historical table across 5 markets |
| Less non-India: `US` | -1,721 | -1,093 | 0 | -1,257 | US deals (`kaggle:thedevastator`, `shivamb`, `iposcoop`); 138 quarantined (`128` `placeholder_zero`, `10` `unresolved`) |
| Less non-India: `HK` | -323 | -283 | 0 | -293 | HKEX deals (`kaggle:ng3412+px_join`); 40 quarantined (`unresolved`) |
| Less non-India: `OTHER` | -102 | 0 | 0 | -101 | Indonesia IDX deals (`kaggle:leanderangelo`) |
| **Non-India total separated** | **-2,146** | **-1,376** | **0** | **-1,651** | Excluded from India exchange-native universe |
| **Reconciled India population (`IN_MAIN` + `IN_SME`)** | **2,787** | **2,193** | **0** | **2,242** | `IN_MAIN`: `1,029` rows (`608` clean open, `682` close); `IN_SME`: `1,758` rows (`1,585` clean open, `1,560` close) |

### Breakdown of India Non-Clean Open Labels (`2,787 - 2,193 = 594` Rows)

- **Quarantined India rows (`211` `QuarantineRecord`s):**
  - `unresolved`: `121` (`IN_MAIN`: `50`; `IN_SME`: `71`) — exact-`0.0%` candidates that cannot be confirmed as verified flat because raw HF/Kaggle source workbooks are absent locally.
  - `placeholder_zero`: `90` (`IN_SME`: `90`) — suspected placeholder zeros (`aman_sme` single-source / all-zero bar patterns).
- **Missing listing open price (`378` rows):** `IN_MAIN`: `366`, `IN_SME`: `12` — retained as `list_open_gain_pct = None` (never imputed to `0.0`).
- **Invalid/missing denominator (`5` rows):** `IN_MAIN`: `5` (`issue_price` missing or `<= 0`).
- **Check:** `2,193 (clean) + 211 (quarantined) + 378 (missing_price) + 5 (invalid_denominator) = 2,787`.

## 2. Why `2,193` India Clean Open Labels Still Are Not Exchange-Native Point-in-Time Examples

1. **Static Post-Hoc Archive Provenance (Zero Intraday Capture Clocks):**
   - `historical_timestamp_unknown`: **`2,045`** India records (missing `open_date` / `close_date` or containing undated day-wise `sub_*_d1/d2/d3` fields; `first_available_utc = None`).
   - `historical_final_only`: **`531`** India records (have `open_date` and `close_date` with post-close static summaries, no intraday observation timestamp; `first_available_utc = 2026-12-12T07:34:08Z`, the parquet audit timestamp — never backdated to `open_date`/`close_date`).
   - `quarantined`: **`211`** India records (quarantined open outcomes).
2. **Schedule & Exchange Token Gaps:**
   - Only **`1,557 / 2,787`** India rows have both `open_date` and `close_date` required to construct causal bidding cutoffs (`pre_open`, `day1`, `day2`, `close`, `pre_listing`).
   - Only **`1,194 / 2,787`** India rows carry a resolved exchange token (`NSE > BSE > MCX-SX` yields `NSE=972`, `BSE=222`, `unknown=1,593`).
3. **Zero Pre-Cutoff Timestamped Observations & Fundamentals in Local Stores:**
   - `state.sqlite` contributes **`968`** supplemental snapshot rows across `21` unique `ipo_id`s, all classified as **`legacy_unknown`** (`observed_at_utc` `2026-11-02` to `2026-11-03`, never backdated).
   - `observation_store.sqlite`: absent (`0` `verified_exchange_timestamped` / `verified_consolidated_timestamped` rows).
   - `filing_import.sqlite`: absent (`0` `local_operator_import` / `verified_preissue_filing` rows).
   - Historical fundamental columns (`pe_issue`, `roe`, `roce`, `debt_equity`, `revenue_growth_pct`, `pat_margin_pct`, `is_loss_making`, `anchor_pct`, `n_underwriters`, `mcap_issue_usd_m`): **`0 / 2,787`**.

## 3. Integrity & Anti-Leakage Guarantees Enforced

- **GMP Retirement:** Any column matching `*gmp*` triggers immediate `TrainingInputError`; `data/raw/gmp/` is excluded from reconstruction.
- **Zero-Return Policy:** `verified_flat` returns (`open == issue_price > 0` confirmed by primary-exchange OHLC or multi-source agreement) are preserved as `0.0`, while unverified/placeholder/unresolved `0.0` candidates are excluded (`None`) and quarantined.
- **Missingness Policy:** Missing outcomes remain `None` (`NaN` in tabular layers) and are never converted to `0.0`.
- **Non-Backdating & `as_of_utc` Enforcement:** Observation `first_available_utc` is bounded below by actual receipt/observation time (`max(source_time, observed_at_utc)`), and `OutcomeLabel.outcome_available_utc` uses conservative `10:00 IST` on `listing_date` (`cutoffs.listing_outcome_available_utc`) and is masked when `as_of_utc < outcome_available_utc`.
