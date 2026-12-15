# Exchange-Native Subscription Features (Task 09A.3)

Specification of point-in-time subscription windows, multi-clock observation selection, exchange consolidation, trading-hour trajectory features, units, required observations, and missing/abstention semantics implemented in `src/ipo_radar/data/exchange_native/subscriptions.py`.

## 1. Prediction Cutoff Windows

`resolve_prediction_windows(...)` reuses `ipo_radar.model.cutoffs.compute_issue_cutoffs` and `ipo_radar.model.scheduler.MarketCalendar` without ever assuming a 3-day issue schedule:

| Window | Session Anchor | IST Time | Handling for Shortened / Extended Issues |
|---|---|---|---|
| `pre_open` | First bidding session (`schedule[0]`) | `09:45 IST` | Unavailable if `open_date` missing or `close_date < open_date`. |
| `opening_day` | First bidding session (`schedule[0]`) | `14:00 IST` | Day-1 intraday snapshot cutoff when Day 1 is open. |
| `day1` | First bidding session (`schedule[0]`) | `17:30 IST` | Unavailable if schedule missing/invalid. |
| `day2` | Second bidding session (`schedule[1]`) | `17:30 IST` | Skipped (`available=False`, `skip_reason="shortened_issue_closed_on_day1"`) for 1-day issues. |
| `closing_intraday` | Actual closing session (`schedule[-1]`) | `14:00 IST` | Adapts dynamically to 1-, 2-, 3-, or N-day bidding schedules (and holiday shifts). |
| `close` | Actual closing session (`schedule[-1]`) | `18:00 IST` | Final bidding close reconciliation cutoff. |
| `pre_listing` | Listing date | `09:00 IST` | Unavailable if `listing_date` missing or `listing_date < close_date`. |

All timestamps are anchored in `Asia/Kolkata` (`IST`) and normalized to UTC ISO-8601 (`timespec="microseconds"`).

## 2. Multi-Clock Point-in-Time Filtering (`select_asof_observations`)

Observations carry distinct clocks that are never conflated or backdated:

1. `source_time_utc`: exchange/provider timestamp of the bid book snapshot.
2. `publication_time_utc` *(optional)*: external publication time.
3. `collected_at_utc` *(optional)*: local collector fetch timestamp.
4. `available_at_utc`: canonical point-in-time availability timestamp when the observation became causally usable.
5. `revision_time_utc` *(optional)*: timestamp when a correction/revision was issued.
6. `cutoff_utc`: prediction decision instant.

### Rejection & Resolution Rules
- **Mandatory clocks**: Both `source_time_utc` and `available_at_utc` must be timezone-aware (naive strings are rejected). Any timezone offset representing the exact same UTC instant (e.g., `+05:30` vs `+00:00` / `Z`) normalizes identically.
- **Strict causality gates**: Rejects any record where:
  - `available_at_utc > cutoff_utc` (late arrival not yet available at cutoff)
  - `source_time_utc > cutoff_utc` (future observation)
  - `revision_time_utc > cutoff_utc` (future correction)
  - `publication_time_utc > cutoff_utc` or `collected_at_utc > cutoff_utc`
  - `source_time_utc > available_at_utc` (causally invalid backdated availability)
- **Valid zero vs missing**: `value == 0.0` is preserved as a valid observation; `value is None`, `NaN`, `Inf`, or `< 0` are rejected.
- **Duplicate deduplication**: Identical `(canonical_ipo_id, provider, exchange, semantic_scope, category, source_time_utc)` with identical content are deduplicated (retaining earliest `available_at_utc`).
- **Same-time corrections (`event_kind="correction"`)**: Selects the latest revision with `revision_time_utc <= cutoff_utc` (falling back to `available_at_utc` when `revision_time_utc` is absent). Future corrections never leak backward.
- **Conflicting observations**: Multiple differing non-correction readings at the same `(scope, category, source_time_utc)`, or tied conflicting revisions, fail closed: the `(scope, category)` is marked conflicted and affected features emit `None` with `missing_reason="conflicting_observations"`.

## 3. Verified Exchange Consolidation (`consolidate_exchange_observations`)

Raw exchange multiples are **never** added (`sub_nse + sub_bse` is prohibited). NSE (`nse_single_exchange`) and BSE (`bse_exchange_only`) observations are consolidated into `consolidated` (`verified_consolidated_timestamped`) **only when all gates pass**:

1. **Verified identity**: `CanonicalIPOIdentity.resolution_state == "verified"` (or `identity_verified=True` with matching non-empty `canonical_ipo_id`).
2. **Explicit verification flags**: `consolidation_verified=True` and `non_overlapping_bid_pools=True`.
3. **Matching category**: normalized category matches (e.g., `rii` / `sub_retail` -> `retail`).
4. **Synchronized instants**: `|nse.source_time_utc - bse.source_time_utc| <= max_time_diff_minutes` (default `30.0` minutes).
5. **Explicit quantities**: both `quantity_bid >= 0` and `quantity_offered > 0` are present integers (missing `quantity_offered` fails with `missing_denominator`).
6. **Consistent anchor treatment**: both `anchor_scope` values are non-empty, known (`!= "unknown"`), and equal.
7. **Verified denominator semantics**:
   - **Same-issue denominator (`same_issue`)**: NSE and BSE quote the identical shared issue tranche (`nse.quantity_offered == bse.quantity_offered`). Consolidated value = `(bid_nse + bid_bse) / offered_shared`.
   - **Disjoint reserve denominator (`disjoint_reserve`)**: NSE and BSE quote separate exchange pools (e.g., `nse_book` and `bse_book`). Consolidated value = `(bid_nse + bid_bse) / (offered_nse + offered_bse)`.
   - Unknown or mismatched denominator semantics fail closed (`consolidated=None`, explicit `missing_reason`).
8. **Conservative consolidated clocks**: `source_time_utc = max(nse_src, bse_src)` and `available_at_utc = max(nse_avail, bse_avail)`.

## 4. Derived Features, Formulas, Units & Missing Behavior

Every feature emits a `FeatureProvenance` entry recording `input_observation_ids`, `provider`, `exchange_scope`, `cutoff_utc`, `first_available_utc` (`max` availability of inputs), `formula`, `eligible`, and `missing_reason`.

### A. Exchange-Scoped Levels & Freshness
| Feature | Unit | Formula | Missing / Abstention Behavior |
|---|---|---|---|
| `sub_<scope>_<cat>` | `x` | Latest valid PIT `value` in `(scope, cat)` (`0.0` preserved) | `None` if absent, future-excluded, or conflicted |
| `obs_valid_count` / `obs_valid_count_<scope>` | count | Count of deduplicated valid PIT obs `<= cutoff_utc` | Always `>= 0` int |
| `obs_excluded_future_count` | count | Rejected future/late/causally invalid observations | Always `>= 0` int |
| `obs_distinct_timestamps` | count | Distinct `source_time_utc` instants across valid obs | Always `>= 0` int |
| `obs_age_seconds` / `obs_age_seconds_<scope>` | seconds | `cutoff_utc - max(source_time_utc)` | `None` when 0 valid observations |
| `obs_available_age_seconds` | seconds | `cutoff_utc - max(available_at_utc)` | `None` when 0 valid observations |
| `obs_is_stale` | bool | `obs_age_seconds > max_age_hours * 3600` (default `18.0h`) | `None` when 0 valid observations |
| `obs_fresh_count` | count | Valid observations with age `<= max_age_hours` | Always `>= 0` int |
| `obs_category_coverage_ratio` / `_<scope>` | ratio `[0,1]` | `|observed_cats & {qib,nii,retail,total}| / 4` | `0.0` when 0 categories observed |
| `obs_density_per_trading_hour` | obs/hr | `obs_valid_count / elapsed_trading_hours_since_open` | `None` if schedule missing or `elapsed_trading_hours == 0` |
| `remaining_trading_hours_until_close` | hours | Trading hours (`10:00-17:00 IST`) in `(cutoff_utc, close_cutoff_utc]` | `None` if close schedule missing |
| `remaining_calendar_hours_until_close` | hours | `max(0, (close_cutoff_utc - cutoff_utc) / 3600)` | `None` if close schedule missing |

### B. Scope-Consistent Trajectory & Composition Features
Trading-hour intervals use `trading_hours_between(t_a, t_b)`: overlap with `10:00-17:00 IST` on `MarketCalendar.is_trading_day(d)` sessions (excluding weekends and holidays, including special trading sessions). Decreases in subscription due to withdrawals or corrections are allowed (monotonicity is never forced). No synthetic interpolation is ever performed.

| Feature | Unit | Required Observations | Formula & Missing Behavior |
|---|---|---|---|
| `delta_sub_<cat>` | `x` | `>= 2` distinct timestamped obs in active scope | `obs[-1].value - obs[-2].value`; `None` if `< 2` obs |
| `bid_qty_change_<cat>` | shares | `>= 2` obs with non-null `quantity_bid` and matching `denominator_scope` | `obs[-1].quantity_bid - obs[-2].quantity_bid`; `None` if quantities missing/mismatched |
| `velocity_per_trading_hour_<cat>` | `x / hr` | `>= 2` obs spanning `dt_tr > 0` trading hours | `(obs[-1].value - obs[-2].value) / dt_tr`; `None` if `dt_tr == 0` |
| `accel_per_trading_hour2_<cat>` | `x / hr^2` | `>= 3` distinct timestamped obs spanning `>= 2` non-zero trading-hour intervals (`dt1 > 0, dt2 > 0`) | `(v2 - v1) / (0.5 * (dt1 + dt2))`; `None` if `< 3` obs or either interval has `0` trading hours |
| `d1_sub_<cat>` | `x` | `>= 1` obs on bidding day 1 (`schedule[0]`) | Latest valid Day-1 obs value; `None` if Day-1 missing |
| `d1_to_d2_change_<cat>` | `x` | `bidding_days >= 2` and `>= 1` obs each on Day 1 and Day 2 | `d2_sub - d1_sub`; `None` on 1-day shortened issues or missing day |
| `closing_day_change_<cat>` | `x` | Closing day obs + prior-day obs (or `>= 2` closing-day obs) | `latest_close_day - latest_prior_day` (fallback: intraday `last - first` on closing day); `None` otherwise |
| `final_hour_change_<cat>` | `x` | Closing-day end obs in `[16:00, 18:00] IST` + baseline `<= 16:00 IST` within `<= 1.5` trading hrs | `end_val - baseline_val`; `None` if baseline or final-hour obs missing |
| `qib_retail_ratio` | ratio | Latest valid `qib` and `retail` in scope (`retail > 0`) | `sub_qib / sub_retail`; `None` if either missing or `retail == 0.0` |
| `institutional_share` | share `[0,1]` | Latest valid `qib`, `nii`, `retail` with `sum > 0` | `bid_qib / sum(bid)` when all 3 `quantity_bid` exist, else `val_qib / sum(val)` (explicitly noted in provenance formula); `None` if any missing or sum is 0 |
| `category_hhi` | index `[1/3,1]` | Latest valid `qib`, `nii`, `retail` with `sum > 0` | `sum(s_c^2)` over `{qib, nii, retail}` using same share basis as `institutional_share` |
