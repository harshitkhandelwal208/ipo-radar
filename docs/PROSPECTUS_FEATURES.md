# Prospectus and Fundamental Features (Task 09A.4)

`src/ipo_radar/data/exchange_native/fundamentals.py` implements point-in-time statutory filing selection, backward-compatible financial statement normalization, and structural/fundamental/valuation feature extraction against the shared Task 09A contracts in `src/ipo_radar/data/exchange_native/contracts.py`.

## Filing Stages and Point-in-Time Selection

- **Supported filing stages** (`FILING_STAGE_MAP`):
  - `DRHP` -> `draft`
  - `RHP` -> `red_herring`
  - `PROSPECTUS` -> `final`
  - `ADDENDUM` -> `amendment`
  - `HISTORICAL_METADATA` -> `historical_metadata` (permitted **only** when explicitly tagged retrospective via `evidence_class in {"historical_final_only", "historical_timestamp_unknown"}`, `transcription_mode == "historical_metadata_retrospective"`, or `is_retrospective=True` / `build_historical_metadata_filing(...)`).
- **`select_point_in_time_filing(filings, *, cutoff_utc, require_page_evidence=True, allow_historical_fallback=False)`**:
  - Accepts both `FilingEvidenceRecord` instances and Task 08G.4 manifest v1 records from `ipo_radar.live.filing_import.filing_history` (`coerce_filing_record`).
  - Strictly enforces **both** `published_at_utc <= cutoff_utc` and `available_at_utc <= cutoff_utc` (via `ensure_aware_utc`), excluding post-cutoff final prospectuses and future amendments (`future_excluded_count`).
  - When `require_page_evidence=True`, refuses filings or financial blocks lacking positive integer page evidence (`status="refused_missing_page_evidence"`).
  - Detects conflicting term values at identical `(filing_stage, published_at_utc)` and refuses selection (`status="refused_conflicting_filings"`) unless a later pre-cutoff `amendment` (`ADDENDUM`) or higher-stage filing resolves the term.
  - Chronologically overlays eligible `amendment` records onto the latest verified base filing while preserving unamended terms and financials.
  - Falls back to retrospective historical metadata only when no verified statutory filing is eligible and `allow_historical_fallback=True`.

## Backward-Compatible Financial Schema Normalization (`normalize_financial_block`)

- **v1 Manifest Backward Compatibility**: Absent or empty `financials` blocks return `NormalizedFinancialBlock(present=False, valid=True)` so Task 08G.4 v1 manifests (`issue_terms` only) remain fully usable for structural features without modifying `src/ipo_radar/live/filing_import.py`.
- **v2 Financial Block Normalization**:
  - **Monetary units**: Normalizes `INR` (`1`), `INR_lakh` (`1e5`), `INR_millions` (`1e6`), and `INR_crore` (`1e7`) into `INR_millions` (or `INR`) via `normalize_monetary_amount`.
  - **Percentage vs fraction**: Normalizes `percent` / `pct` / `%` (0–100 scale) and `fraction` (0–1 scale, multiplied by `100.0`) via `normalize_percentage_value`.
  - **Period & anti-annualization guards**: Validates `reporting_period` (`FY2025`, `H1_FY26`, `9M_FY26`, `Q1_FY26`, etc.), `statement_date` (ISO `YYYY-MM-DD`), and `period_months` (`3`, `6`, `9`, or `12`). Refuses mismatched period labels vs `period_months`, refuses `annualized=True` / `is_annualized=True`, and **never** silently annualizes partial-period (`6`/`9` month) flows into `pe_ratio`, `roe_pct`, `roce_pct`, or `size_to_revenue`.
  - **Basis, audit, EPS, and provenance metadata**: Enforces `basis in {"consolidated", "standalone"}`, boolean `audited`, non-empty `source_document`, positive integer `page`, explicit `eps_basis in {"basic", "diluted"}`, and allowlisted accounting standards (`IND_AS`, `IGAAP`, `IFRS`, `US_GAAP`). Rejects mixing periods or consolidation bases across numerator/denominator and rejects unsupported metric definitions (`ALLOWED_FINANCIAL_METRICS`).

## Extracted Features and Guards (`extract_structural_and_fundamental_features`)

Every extracted feature attaches a `FeatureProvenance` record (`input_observation_ids`, `provider`, `exchange_scope`, `calculation_version`, `cutoff_utc`, `first_available_utc`, `formula`, `missing_reason`, `eligible`):

1. **Structural features**: `issue_size_m`, `fresh_issue_m`, `ofs_m`, `fresh_issue_pct`, `ofs_pct`, `price_low`, `price_high`, `price_midpoint`, `price_band_mid_proxy`, `price_band_width_pct`, `issue_price`, `lot_size`, `min_application_inr`, `face_value`, `shares_offered`, `qib_shares`, `nii_shares`, `retail_shares`, `qib_allocation_pct`, `nii_allocation_pct`, `retail_allocation_pct`, `market`, `listing_exchange`, `issue_type`, `industry`.
   - **Pre-close `issue_price` prohibition**: For `window in ("pre_open", "opening_day", "day1", "day2")`, `issue_price` is strictly suppressed (`None`, `missing_reason="forbidden_before_close"`, `eligible=False`) and all price-dependent metrics use the explicitly labeled `price_band_mid_proxy`.
2. **Fundamental features** (gated on verified unit, period, and basis): `revenue_m`, `revenue_growth_pct`, `pat_m`, `pat_growth_pct`, `ebitda_m`, `ebitda_margin_pct`, `pat_margin_pct`, `roe_pct`, `roce_pct`, `debt_to_equity`, `net_worth_m`, `eps_inr`, `eps_basis`, `ocf_m`, `ocf_to_pat`, `total_assets_m`, `borrowings_m`, `promoter_holding_pre_pct`, `post_issue_dilution_pct`.
3. **Valuation & denominator guards**: `is_loss_making`, `pe_ratio`, `pb_ratio`, `mcap_m`, `size_to_revenue`, `size_to_net_worth`.
   - **Loss-making P/E guard**: `pe_ratio` is `None` (`missing_reason="loss_making_or_non_positive_earnings"`) whenever `eps_inr <= 0` or `pat_m <= 0`, and sets `is_loss_making = 1.0`.
   - **Share count separation**: `mcap_m` requires `post_issue_shares` (or `pre_issue_shares + fresh_issue_shares`) and refuses to substitute `pre_issue_shares`; `pb_ratio` matches pre-issue shares with `net_worth_m` (or post-issue `mcap_m` with `net_worth_m + fresh_issue_m`) and requires `net_worth_m > 0`.
   - **Zero/negative denominators**: All ratio denominators (`eps_inr`, `net_worth_m`, `revenue_m`, `pat_m`, `capital_employed_m`, `price_low`, `issue_size_m`) are strictly guarded to `None` with explicit `missing_reason` codes.
