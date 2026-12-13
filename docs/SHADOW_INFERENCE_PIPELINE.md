# Shadow Inference Pipeline (`SHADOW_INFERENCE_PIPELINE.md`)

> **Status:** Task 08B.1 & Task 08B.1.1 complete. Shadow predictions remain **strictly private** inside `$IPO_RADAR_CONFIG/research_ledger.sqlite` and are never exposed through public CLI commands (`ipo live`, `ipo show`, `ipo fetch`, `ipo model`) or the GUI (`gui/`).

---

## 1. Frozen Model Bundle & Policy Contract

Shadow inference uses the Task 07D.1 frozen research bundle (`contract_version = "07d.1-research-v1"`):

- **Primary Cohort (`IN_MAIN`, `close`):** 5-seed untuned LightGBM (`L1`) point regressor, LightGBM quantile triplet + `Rolling-50 CQR` interval, and uncalibrated `LGBMClassifier` probability (`AUC >= 0.60`), compared causally against dynamic `B1` (expanding segment median).
- **Secondary Cohort (`IN_SME`):** 5-seed untuned CatBoost (`MAE`) with mandatory dynamic causal **`B2` rolling-10 fallback** when cutoff subscription inputs are absent, plus independent `Rolling-50 CQR` intervals and `historical_prevalence_only` probabilities.
- **Independent Qualification (`MODEL_POLICY.md`):** Point estimates, intervals, and positive-listing probabilities qualify independently per `(segment, stage)`. Baseline-anchored stages (`IN_MAIN day1/day2`, `IN_SME pre_open`) emit causal `B1`/`B2` point estimates alongside qualified `Rolling-50 CQR` intervals.

---

## 2. Experiment Activation & Protocol Enforcement

At the persistence layer (`ProspectiveLedgerStore.record_shadow_prediction` and `record_eligibility_event` in [`src/ipo_radar/live/forecast_ledger.py`](../src/ipo_radar/live/forecast_ledger.py)), every insertion passes [`validate_experiment_for_forecast`](../src/ipo_radar/model/prospective.py):

1. Experiment exists and passes SHA-256 `protocol_checksum` verification.
2. Experiment `status == "ACTIVE"` (rejects `DRAFT`, `FROZEN`, `PAUSED`, `COMPLETED`, `INVALIDATED`, `ARCHIVED` with `ExperimentNotActiveError`).
3. `activated_at_utc` exists and is valid UTC.
4. Forecast generation time satisfies `predicted_at_utc >= activated_at_utc`.
5. Frozen protocol matches active policy/schema (`protocol_version`, `baseline_policy_version`, `fallback_policy_version`, `feature_schema_version`, `feature_registry_hash`, `preprocessing_config_hash`).
6. Candidate bundle matches `bundle_version`, `bundle_sha256`, `ordered_feature_schema_hash`, `calibration_config_hash`, and `source_fingerprint` (`ProtocolMismatchError` on mismatch).

Read-only queries (`get_forecast`, `list_forecasts`, `list_eligibility_events`, `verify_integrity`, `export_aggregate_only`) remain available regardless of experiment status.

---

## 3. Shared Point-in-Time Market Context & Training Parity

All offline historical context attachment (`add_context`), feature assembly (`features.compute_extended_market_features` and `features.live_to_row`), research bundle scoring (`research_bundle_07d.predict_with_research_bundle`), and scheduled shadow inference (`ShadowScheduler._compute_context_detailed`) share one offline calculation path in [`src/ipo_radar/data/context.py`](../src/ipo_radar/data/context.py) using canonical index symbols **`NIFTY50`** and **`INDIAVIX`** (no parallel second pipeline):

```text
  Raw historical / injected indices DataFrame (zero network calls)
        │
        ▼
  context.filter_indices_as_of(indices, cutoff_utc=...)
   ├─ Excludes rows with ambiguous/naive non-midnight timestamps
   ├─ Excludes dates > cutoff_ist_date and incomplete same-day sessions (< 15:30 IST)
        │
        ▼
  context.point_in_time_context(filtered_indices, open_date=..., cutoff_utc=...)
   ├─ Enforces training-time `< open_date` boundary (as_of = min(open_date - 1d, last_completed_ist))
   ├─ Computes idx_ret_5d / 10d / 20d / 60d, idx_vol_20d, idx_drawdown_60d, vix_level, vix_chg_5d
   ├─ Checks 5-weekday staleness against min(open_date, cutoff_ist_date)
        │
        ▼
  features.live_to_row(..., indices=None if stale_context else filtered_indices)
   └─ Sets market_context_stale_or_missing indicator cleanly without network fetches
```

- **Training Parity:** Extended context (`idx_ret_10d`, `idx_drawdown_60d`) inside `features.compute_extended_market_features(..., cutoff_utc=...)` applies the exact same cutoff filtering so future post-cutoff sessions never shift earlier rows.
- **No Silent Programming Errors:** Schema errors (missing `date`/`symbol`/`close` columns) or contract/API errors are never converted into `missing_market_data`; they emit structured redacted diagnostics with `inference_skipped = True`, `fallback_used = False`.

---

## 4. Point-in-Time Snapshot Replay & Multi-Experiment `pre_listing` Isolation

- **Snapshot Filtering:** Before each due trigger fires, `ShadowScheduler` reads `snapshots.read_events(ipo_ids=..., as_of=scheduled_cutoff_utc)` and reconstructs `LiveIPO` via `cutoffs.replay_snapshots_as_of(...)`, rejecting any observation or `source_time` strictly after `scheduled_cutoff_utc`.
- **Stale-Data & Outage Abstention:** Observations older than `stale_sub_hours` (`24.0h`) trigger `stale_input` abstention (`point_pred = None`). Complete provider outages with zero observations at bidding cutoffs record `source_outage` in `forecast_eligibility_ledger`.
- **Experiment-Scoped `pre_listing` Reuse:** `ExperimentClosingStoreAdapter` scopes `ClosingForecastStore.get(...)` strictly to `(experiment_id, canonical_ipo_id, market_segment, "close")` in `prospective_forecast_ledger`, preventing cross-experiment leakage, refusing to reuse `missed_prediction_window` placeholders, and preserving `reused_from_prediction_id` without double-counting (`counts_toward_universe = 0`).

---

## 5. Private Operational Telemetry & CLI Verification

`ShadowScheduler` records redacted local metrics in `$IPO_RADAR_CONFIG/shadow_scheduler.sqlite` (`0o600`), including heartbeat, phase execution timestamps, collection/failure timestamps, provider latencies, accepted/rejected observation counts, generation/commit latencies, ML/fallback/abstention/missed/duplicate counts, SQLite lock retries/failures, structured internal diagnostics, data freshness, and experiment statuses. All paths and secrets are scrubbed via [`src/ipo_radar/redact.py`](../src/ipo_radar/redact.py).

```bash
ipo research shadow status --json
ipo research shadow verify --json
```
