# Subscription Feature Coverage & Genuine vs Synthetic Support

Companion coverage audit for Task 09A.3 (`src/ipo_radar/data/exchange_native/subscriptions.py`).

## 1. Genuine Data Support vs Synthetic / Unverified Status

| Source / Evidence Class | Scope | Timestamps & Denominators | Supported Feature Families |
|---|---|---|---|
| `verified_exchange_timestamped` (e.g., prospective `observation_store` NSE cycles + verified local BSE CSV imports) | `nse_single_exchange`, `bse_exchange_only` | Explicit `source_time_utc`, `available_at_utc`; BSE CSV includes `quantity_bid`, `quantity_offered`, `denominator_scope`, `anchor_scope`; NSE adapter currently omits share quantities (`quantity_bid=None`, `quantity_offered=None`). | `sub_<scope>_<cat>`, freshness/density, `delta_sub`, `velocity_per_trading_hour`, `accel_per_trading_hour2` (when `>=3` points), `d1_sub`, `d1_to_d2_change`, `closing_day_change`, `final_hour_change`, `qib_retail_ratio`. `bid_qty_change` requires `quantity_bid`. |
| `verified_consolidated_timestamped` (`consolidate_exchange_observations` output) | `consolidated` | Derived strictly from verified NSE + BSE share quantities (`same_issue` or `disjoint_reserve`), never by adding raw multiples. | All `sub_consolidated_<cat>`, `bid_qty_change`, trajectory, and quantity-weighted `institutional_share` / `category_hhi`. |
| `local_operator_import` (BSE normalized CSV via `ipo_radar.live.bse_import`) | `bse_exchange_only` (or `consolidated` if explicitly labeled) | Explicit `source_time`, actual receipt `available_at_utc`, integer `quantity_bid` / `quantity_offered`, `denominator_scope`, `anchor_scope`. | Exchange-scoped BSE levels, `bid_qty_change`, and quantity-weighted composition; trajectory requires multi-session / multi-timestamp imports. |
| `historical_final_only` / `historical_timestamp_unknown` (legacy scraped consolidated records) | `consolidated` (legacy benchmark) | Typically final EOD or coarse day-wise `sub_by_day` without intraday `source_time_utc`, `available_at_utc`, or share denominators. | Excluded from strict PIT exchange-native trajectory/consolidation unless explicit causal timestamps are present; never backfilled or interpolated synthetically. |
| `synthetic_fixture` (offline unit tests only) | Any test scope | Deterministic test clocks isolated to `tmp_path`. | Exercises all Scenarios 15–27 offline with zero network calls and zero contamination of real datasets. |

## 2. Structural Coverage Constraints

1. **No 3-day assumption**: Shortened 1-day issues abstain on `day2` and `d1_to_d2_change_*`; 2-day and N-day extended issues anchor `closing_intraday` (`14:00 IST`) and `close` (`18:00 IST`) on the actual `close_date` trading session.
2. **No consolidation without denominators**: Because the current live NSE adapter (`ipo_radar.live.observations`) records `quantity_bid=None` and `quantity_offered=None` (`denominator_scope="provider_reported_unreconciled"`), live NSE + BSE observations **cannot** be automatically consolidated into `consolidated` until NSE share quantities and denominator/anchor semantics are explicitly supplied and `consolidation_verified=True`. They remain strictly separated in `nse_single_exchange` and `bse_exchange_only`.
3. **Multi-point trajectory gating**:
   - `delta_sub_*` and `velocity_per_trading_hour_*` require `>= 2` valid observations (and non-zero trading-hour separation for velocity).
   - `accel_per_trading_hour2_*` requires `>= 3` distinct timestamped observations spanning `>= 2` non-zero trading-hour intervals (`10:00-17:00 IST`).
   - `final_hour_change_*` requires both a pre-`16:00 IST` baseline within `<= 1.5` trading hours of the final reading and a closing-day reading in `[16:00, 18:00] IST`.
   - When an IPO only has end-of-day snapshots (or only 1–2 observations), intraday trajectory features deterministically return `None` with explicit `missing_reason` codes in `FeatureProvenance` rather than fabricating interpolated curves.
4. **No monotonicity forcing**: Withdrawals or exchange revisions that lower cumulative subscription produce negative `delta_sub_*`, `bid_qty_change_*`, `velocity_per_trading_hour_*`, and `d1_to_d2_change_*` values without clipping or rejection.
5. **Fail-closed conflict handling**: If two non-correction observations at the same `(scope, category, source_time_utc)` disagree, or two corrections share an identical revision clock with differing values, the series abstains (`None`, `missing_reason="conflicting_observations"`).
