# Observation Data Quality and Analysis Limits

Observation rows are evidence of what a particular adapter reported and when it was available locally. They are not normalized primary features and are never a substitute input to the frozen forecasting pipeline.

## Missing and rejected readings

Validation is performed per IPO and category. Rows can be rejected for missing identity/value, invalid or negative/nonfinite value, unsupported unit, source mismatch, absent/invalid/future timestamp, or stale source timestamp. Threshold is controlled by the collection implementation (currently the provider verification default). Reasons are retained in cycle coverage; do not discard them when exporting or evaluating coverage.

Missing category values are unknown, not zero. Rejection counters and coverage describe adapter output, not the full exchange book. Adapter parser failures, skipped pages/details, and provider failures can reduce coverage. Provider health is not a completeness guarantee. Inspect `coverage`, `health`, and export manifest alongside observation rows.

The current adapters do not provide bid/offered quantities, so those fields are explicitly unavailable. The collector does not synthesize quantities, fill one provider from another, reconcile anchors, or infer consolidated denominators. NSE readings have `nse_single_exchange` scope; Chittorgarh readings have `consolidated` scope. Their values must not be treated as semantically equivalent.

## Time and point-in-time use

`source_time` is the provider's explicit reading timestamp. `observed_at_utc` / `available_at_utc` records local acquisition and therefore indicates when the system could have known the reading. `acquisition_mode` distinguishes `live_http` from `injected_provider` data; keep those cohorts separate. Use availability time to prevent look-ahead in historical replay. A query with `--as-of` filters by locally observed/available time, not by provider source time. Source timestamps later than acquisition are rejected; stale timestamps are rejected by the collector while their reasons remain in coverage.

For trajectory analysis, define both event-time and availability-time rules before extracting features. A trajectory at cutoff `t` may use only rows with `available_at_utc <= t`; it should also verify source-time freshness relative to `t`, preserve each provider and semantic scope, and distinguish observation, correction, and late arrival. Do not retroactively expose a late arrival or correction to an earlier cutoff. The current history command filters provider/IPO/as-of, and export supports provider, IST session-date range, and as-of filters.

## Constraints on future trajectory features

Repeated observations can support research on direction or rate of change only after sufficient prospective history exists. Future features require a declared as-of cutoff, stable cross-cycle IPO identity mapping, cadence and freshness policy, missingness handling, provider-specific semantics, correction/late-arrival policy, and leakage-safe evaluation. Current provider IDs can differ and stable identity attributes may be incomplete; no canonical cross-provider mapping is guaranteed. Do not claim predictive value or coverage from the presence of a few rows. Any feature that changes input semantics requires a separately versioned, trained, and calibrated research experiment. The frozen primary experiment remains unchanged.
