# ADR: Provider Resilience & NSE-First Architecture Evaluation

**Status:** Proposed for post-soak / v2 research iteration (Frozen `EXP_08B2_PRIMARY` strict contract preserved unchanged in Task `08G.2`)

**Task 08G.3 implementation note:** Independent collection and schema are documented in [`INDEPENDENT_OBSERVATION_COLLECTION.md`](INDEPENDENT_OBSERVATION_COLLECTION.md), [`OBSERVATION_SCHEMA.md`](OBSERVATION_SCHEMA.md), and [`OBSERVATION_DATA_QUALITY.md`](OBSERVATION_DATA_QUALITY.md). The implementation is observation-only; its private ledger is separate from primary snapshots and forecasting inputs.

## Context

During Task `08G.1` and `08G.2` live verification (`2026-12-14T06:16:56Z`), official `nse` endpoints were `HEALTHY` (`138s` observation age across `4` active `IN_MAIN` IPOs) while `chittorgarh` served `66.67h`-old subscription snapshots across all `5` active IPOs (`4` `IN_MAIN` + `1` BSE-only `IN_SME`). Because `07d.1-research-v1` was trained on `ipos.audited-v2.parquet` consolidated `NSE + BSE` ex-anchor data and prospectus metadata, we evaluate four architectural options without weakening current strict activation gates.

## Options Evaluated

### Option 1 — Keep All Existing Providers Mandatory (`MODE_A` Strict Dual-Provider Only)

- **Predictive Feature Compatibility:** `100%` parity with frozen `07d.1-research-v1` (`83` features populated identically when both providers healthy).
- **Point-in-Time Safety:** Highest (`timestamp_reliability = 1.0`, consolidated timestamps verified).
- **Mainboard & SME Coverage:** Full (`IN_MAIN` + NSE/BSE `IN_SME`), **only while Chittorgarh stays fresh**.
- **Operational Reliability:** Fragile — any upstream staleness on Chittorgarh halts live collection and prospective forecasting completely.
- **Licensing / Open-Source Suitability:** Relies heavily on third-party aggregator availability.
- **Effect on Frozen Protocol:** Zero protocol change (`EXP_08B2_PRIMARY` unchanged).

### Option 2 — Immediate NSE-First Fallback Under Existing Frozen Experiment (`07d.1-research-v1`)

- **Predictive Feature Compatibility:** **INVALID.** Direct substitution fails semantic equivalence:
  - NSE subscription multiples reflect NSE-only book demand and frequently include Anchor shares in QIB/Total denominators (e.g., `FIBE` `0.357x` vs `1.20x` consolidated; `ATOMBERG` `+10.01M` anchor shares in denominator).
  - NSE omits `lot_size`, `issue_size_m`, `fresh_issue_pct`, `ofs_pct`, `listing_date` on active issues and omits `IN_SME` category splits/prices.
- **SME Coverage:** `0%` for BSE-only SMEs (`Govindah Nutrition`), zero category splits for NSE SMEs.
- **Verdict:** **REJECTED.** Silently feeding NSE-only subscription multiples or `NaN`-stripped metadata into `07d.1-research-v1` violates calibration and conformal interval guarantees without a newly trained & calibrated experiment.

### Option 3 — Exchange-Specific NSE + BSE Adapter Stack Without Consolidated Aggregator

- **Predictive Feature Compatibility:** Requires deterministic prospectus parsing (SEBI RHP or exchange circulars) for `lot_size`, `issue_size_m`, `fresh_issue_pct`, `listing_date`, **plus** anchor-adjusted denominator reconciliation (`ex-Anchor`) if combining NSE + BSE bids.
- **Mainboard & SME Coverage:** Covers both NSE and BSE-only SMEs once BSE adapter & SEBI/RHP metadata parser are implemented.
- **Operational Reliability & Licensing:** Higher independence from third-party aggregators, **but** BSE lacks an official open REST API (ASPX/XHR scraping faces anti-bot and layout fragility; SEBI PDF extraction adds parser maintenance). Requires strict prohibition on access-control bypass.
- **Engineering Complexity & Protocol Effect:** High; requires new adapters and **a newly versioned research experiment (`07d.2` / `09A`)** if exact feature semantics shift.

### Option 4 (Recommended) — Decoupled Observation Ingestion + Feature-Validated Abstention (`MODE_C` / `MODE_D`) + Separately Versioned NSE+BSE Experiment Track

- **Core Principle:** Strictly decouple:
  1. **Observation Ingestion (`MODE_C_OBSERVATION_ONLY`):** Allow recording valid, timestamped raw source observations (e.g., healthy NSE snapshots) tagged explicitly with `source`, `semantic_scope` (`nse_single_exchange` vs `consolidated`), and exact UTC timestamps without triggering forecasts.
  2. **Strict Frozen Forecasting (`MODE_A` vs `MODE_D_ABSTENTION`):** Keep `EXP_08B2_PRIMARY` (`07d.1-research-v1`) locked to verified consolidated inputs — automatically emit recorded abstentions (`eligible_windows = []`, explicit `abstention_reasons`) whenever required features or consolidated semantics are absent/stale. Never substitute `0.0`, never reuse stale Chittorgarh data, and never emit NSE-only forecasts under `EXP_08B2_PRIMARY`.
  3. **Future Versioned Research Track:** Only after observing consolidated vs exchange-level parity or rebuilding exchange-native features cleanly (`08G` soak or NSE+BSE+SEBI prospectus ingestion), train and register a **new versioned research bundle & experiment** (e.g. `07d.2-exchange-native`) calibrated natively on NSE-book / NSE+BSE consolidated inputs.

## Comparison Summary Matrix

| Criterion | Option 1 (Mandatory All) | Option 2 (Silent NSE Fallback) | Option 3 (Exchange NSE+BSE) | Option 4 (**Recommended**: Decoupled Obs + Strict Abstain + v2 Track) |
|---|---|---|---|---|
| Semantic Feature Parity (`07d.1`) | High | **Broken** (Invalid) | Requires rebuild | **Preserved** (`EXP_08B2_PRIMARY` intact) |
| Point-in-Time Correctness | High | Broken | Medium-High | **High** |
| Open-Source Suitability | Medium | Low (invalid ML) | High (no 3rd-party HTML dep, local exchange/SEBI fetch) | **High** |
| Operational Resilience | Low (all-or-nothing) | False uptime | High (once built) | **High** (data captured safely; abstains cleanly on missing evidence) |
| Requires New Experiment? | No | Would invalidate `07d.1` | Yes | **No for strict mode; Yes for NSE-native forecasting** |

## Decision

1. **Preserve strict `EXP_08B2_PRIMARY` (`07d.1-research-v1`) unmodified.** Do not relax readiness or substitute NSE single-exchange multiples for consolidated Chittorgarh multiples.
2. **Adopt `PROVIDER_STATES` & Operational Modes (`MODE_A`..`MODE_D`) read-only diagnostics via `ipo research providers capabilities --json`.**
3. **Require a separately versioned research experiment if NSE-only or NSE+BSE direct forecasting is introduced in a future phase**, backed by audited historical training alignment rather than runtime substitution.
4. **Keep Task 08G.3 observation ingestion independent.** `MODE_C_OBSERVATION_ONLY` may retain valid provider readings and coverage for research, but does not populate primary snapshots, fill provider gaps, generate forecasts, or alter promotion. Any future trajectory feature must use as-of available data, explicit freshness and missingness rules, and a separately versioned/calibrated experiment when semantics change.
