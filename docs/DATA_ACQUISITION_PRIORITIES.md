# Data Acquisition Priorities (Task 09A.6)

Prioritized acquisition roadmap derived directly from measured gaps across the 7 dataset variants. No synthetic outcomes or backdated timestamps are permitted; no speculative collection timelines are claimed.

---

## Priority 1 — Unblock `C_NSE_NATIVE` and `F_SUBSCRIPTION_TRAJECTORY` (Live & Scheduled NSE Capture)
- **Current Measured Gap:** `0` genuine `verified_exchange_timestamped` NSE records (`state.sqlite` holds `72` `legacy_unknown` NSE rows across a handful of recent issues; `observation_store.sqlite` is absent).
- **Required Action:**
  - Persist live NSE bid-book / subscription observations into `observation_store.sqlite` with explicit `source_time_utc`, `available_at_utc` (`source_time_utc <= available_at_utc`), `semantic_scope="nse_single_exchange"`, `quantity_bid`, `quantity_offered`, and `denominator_scope`.
  - Capture across `>= 2` distinct causal windows per issue (`opening_day`, `day1`, `day2`, `closing_intraday`, `close`) to simultaneously unlock `F_SUBSCRIPTION_TRAJECTORY`.
  - Pair every captured issue with verified pre-issue schedule (`open_date`, `close_date`, `listing_date`) and audited listing open price (`outcomes.sqlite` / audited exchange OHLC).

## Priority 2 — Unblock `G_FUNDAMENTAL_MARKET_CONTEXT` and Upgrade `A_STRUCTURAL_BASELINE` (`filing_import.sqlite`)
- **Current Measured Gap:** `filing_import.sqlite` is absent (`0` imported RHP/DRHP filings), historical fundamental columns are `0 / 2,787`, and `A_STRUCTURAL_BASELINE` has `32.3%` `price_band` (`price_low`/`price_high`) and `62.6%` `fresh_issue_pct` completeness.
- **Required Action:**
  - Import statutory RHP/DRHP filings into `filing_import.sqlite` with immutable PDF SHA-256 hashes, explicit `published_at_utc` / `available_at_utc`, page evidence, and `financials` blocks specifying `reporting_period`, `statement_date`, `period_months`, `basis`, `audited`, `source_document`, and explicit monetary units.
  - Extract pre-issue `price_low`, `price_high`, `fresh_issue_pct`, `pre_issue_shares`, and `post_issue_shares` to eliminate fallback to post-issue `issue_price` in `A_STRUCTURAL_BASELINE`.

## Priority 3 — Unblock `D_BSE_NATIVE` (BSE Mainboard & BSE-Only SME Ingestion)
- **Current Measured Gap:** `0` genuine BSE exchange observations (`bse_import` has `0` persisted rows in `observation_store.sqlite`).
- **Required Action:**
  - Import verified BSE public-issue bid/subscription records (`provider="bse"`, `exchange="BSE"`, `semantic_scope="bse_exchange_only"`) with BSE scrip codes and explicit timestamps.
  - Prioritize BSE-only SME offerings (where NSE has no coverage) and verify BSE listing open prices to preserve `IN_SME` coverage independence.

## Priority 4 — Establish Semantics for `E_VERIFIED_CONSOLIDATED_EXCHANGE`
- **Current Measured Gap:** `semantics_established=False` (`0` eligible events); raw historical consolidated rows lack denominator/bid-pool verification.
- **Required Action:**
  - Enforce `CanonicalIPOIdentity.resolution_state == "verified"` (ISIN/CIN/exchange ID linkage) before pairing NSE and BSE records.
  - Explicitly verify and record `non_overlapping_bid_pools`, `denominator_scope`, `anchor_scope`, and `consolidation_verified=True` via `consolidate_exchange_observations()` so consolidated multiples are computed strictly from verified share quantities within `<= 30` minutes.

## Priority 5 — Close Recent SME Schedule & Label Gaps (`A_STRUCTURAL_BASELINE` 2025–2026)
- **Current Measured Gap:** `68` source-ready structural baseline events lack clean open outcomes, and `2026` SME issues (`44` in `B`) lack `open_date` / structural terms required by `A`.
- **Required Action:**
  - Reconcile missing `open_date`, `close_date`, `issue_size_m`, `lot_size`, and primary-exchange listing open prices for `2025–2026` `IN_SME` and `IN_MAIN` offerings without altering protected historical artifacts.
