# Prospective Data Dictionary (`PROSPECTIVE_DATA_DICTIONARY.md`)

Schema reference for `config.RESEARCH_DB` (`SCHEMA_VERSION = 2`), implemented in [`src/ipo_radar/live/forecast_ledger.py`](../src/ipo_radar/live/forecast_ledger.py) and [`src/ipo_radar/model/prospective.py`](../src/ipo_radar/model/prospective.py).

All timestamps use **UTC** ISO-8601 format unless explicitly suffixed `_ist` or labeled as a calendar date (`YYYY-MM-DD`). Unknown values are stored as SQL `NULL` / Python `None` — never fabricated as zeros.

---

## 1. `prospective_experiments`

| Column | Type | Null | Description |
|---|---|---|---|
| `experiment_id` | `TEXT PK` | No | Unique experiment identifier |
| `name` | `TEXT` | No | Human-readable experiment title |
| `status` | `TEXT` | No | `DRAFT`, `FROZEN`, `ACTIVE`, `PAUSED`, `COMPLETED`, `INVALIDATED`, `ARCHIVED` |
| `protocol_version` | `TEXT` | No | Protocol schema version (`08a-prospective-protocol-v1`) |
| `bundle_version` | `TEXT` | No | Bound `ResearchCandidateBundle` version tag |
| `bundle_sha256` | `TEXT` | No | Expected bundle artifact SHA-256 (or `unpacked`) |
| `dataset_sha256` | `TEXT` | No | Audited historical dataset SHA-256 |
| `feature_schema_version` | `TEXT` | No | Feature schema contract version |
| `primary_segment` | `TEXT` | No | Primary market segment (`IN_MAIN`) |
| `primary_stage` | `TEXT` | No | Primary prediction stage (`close`) |
| `created_at_utc` | `TEXT` | No | Registration UTC timestamp |
| `activated_at_utc` | `TEXT` | Yes | First transition to `ACTIVE` timestamp (`NULL` before activation) |
| `planned_review_date` | `TEXT` | No | Pre-registered calendar review date (`YYYY-MM-DD`) |
| `protocol_json` | `TEXT` | No | Canonical JSON serialization of full `ProspectiveExperiment` (includes `feature_registry_hash`, `preprocessing_config_hash`, `calibration_config_hash`, `ordered_feature_schema_hash`, `baseline_policy_version`, `fallback_policy_version`, `source_fingerprint`, `planned_sample_reviews`, `min_eligible_sample_size`, `secondary_hypotheses`, `acceptance_criteria`, `power_analysis`) |
| `protocol_checksum` | `TEXT` | No | SHA-256 checksum over `_protocol_immutable_payload` |

---

## 2. `prospective_forecast_ledger`

Unique constraint: `UNIQUE (experiment_id, canonical_ipo_id, market_segment, requested_stage)`.

| Column | Type | Null | Units / Format | Description |
|---|---|---|---|---|
| `prediction_id` | `TEXT PK` | No | UUID/Hex | Unique forecast record identifier |
| `experiment_id` | `TEXT` | No | String | Owning experiment ID |
| `canonical_ipo_id` | `TEXT` | No | String | Canonicalized IPO key (`F.canonical_ipo_id`, strips alias suffixes) |
| `ipo_id` | `TEXT` | No | String | Original source IPO identifier |
| `company_name` | `TEXT` | No | String | Private company name (never emitted in `--aggregate-only` exports) |
| `market_segment` | `TEXT` | No | Enum | `IN_MAIN`, `IN_SME`, `US`, `HK`, `OTHER` |
| `requested_stage` | `TEXT` | No | Enum | `pre_open`, `day1`, `day2`, `close`, `pre_listing` |
| `source_stage` | `TEXT` | No | Enum | Actual stage used to generate values (`close` when `pre_listing` reuses close; `unavailable` on miss) |
| `reused_from_prediction_id` | `TEXT` | Yes | FK-ref | Original `close` `prediction_id` referenced by a reused `pre_listing` row |
| `is_reused_estimate` | `INTEGER` | No | `0 \| 1` | `1` if reused `pre_listing` estimate |
| `predicted_at_utc` | `TEXT` | No | UTC ISO-8601 | Model inference generation timestamp |
| `committed_at_utc` | `TEXT` | No | UTC ISO-8601 | Atomic SQLite ledger commit timestamp |
| `scheduled_cutoff_utc` | `TEXT` | Yes | UTC ISO-8601 | Official stage cutoff derived from IST schedule |
| `observation_available_utc` | `TEXT` | Yes | UTC ISO-8601 | Source input observation timestamp (must satisfy `<= scheduled_cutoff_utc`) |
| `outcome_available_utc` | `TEXT` | Yes | UTC ISO-8601 | Listing open outcome availability (`10:00 IST` / `04:30 UTC` on `listing_date`) |
| `bundle_version` | `TEXT` | No | String | Research bundle version used |
| `bundle_hash` | `TEXT` | No | Hex SHA-256 | Research bundle artifact hash |
| `source_fingerprint` | `TEXT` | No | Hex SHA-256 | Repository source tree fingerprint recorded at build/inference |
| `ordered_feature_schema_hash` | `TEXT` | No | Hex prefix | Hash of exact ordered stage feature lists |
| `feature_input_hash` | `TEXT` | No | Hex SHA-256 | Hash of raw feature vector inputs |
| `baseline_history_hash` | `TEXT` | Yes | Hex SHA-256 | Hash of contributing causal baseline history rows |
| `data_source_provenance` | `TEXT` | No | String | Provenance classification (`source_and_observed`, `synthetic`, `unknown_schedule`, etc.) |
| `data_freshness_json` | `TEXT` | No | JSON | Observation age / session provenance metadata |
| `subscription_availability_json` | `TEXT` | No | JSON | Flags for available/missing subscription categories |
| `missing_feature_indicators_json` | `TEXT` | No | JSON list | Explicit list of missing model input features |
| `point_pred` | `REAL` | Yes | `% pts` | Predicted listing-open return (%) or `NULL` on abstention |
| `point_source` | `TEXT` | No | Enum | `ml_candidate`, `reused_close`, `historical_baseline_fallback`, `historical_baseline_policy`, `unavailable`, etc. |
| `baseline_pred` | `REAL` | Yes | `% pts` | Causal comparator prediction (`B1`/`B2`) materialized at forecast time |
| `baseline_id` | `TEXT` | No | Enum | `B1`, `B2`, `B1_fallback_from_B2`, `unavailable`, `none` |
| `interval_p10` | `REAL` | Yes | `% pts` | Lower 80%-interval bound (`10th` quantile / CQR) |
| `interval_p90` | `REAL` | Yes | `% pts` | Upper 80%-interval bound (`90th` quantile / CQR) |
| `interval_method` | `TEXT` | No | Enum | `rolling_cqr`, `historical_empirical`, `unavailable` |
| `p_positive` | `REAL` | Yes | `[0, 1]` | Predicted probability of `listing_open_return > 0` |
| `prob_source` | `TEXT` | No | Enum | `ml_uncalibrated`, `historical_prevalence_only`, `unavailable` |
| `calibration_method` | `TEXT` | No | String | Active calibration regime label for this record |
| `fallback_reasons_json` | `TEXT` | No | JSON list | Structured fallback triggers |
| `abstention_reasons_json` | `TEXT` | No | JSON list | Structured abstention / temporal rejection reasons |
| `eligibility_status` | `TEXT` | No | Enum | One of 12 `ELIGIBILITY_STATES` |
| `temporal_status` | `TEXT` | No | Enum | `valid_prospective`, `post_outcome_backfill`, `post_cutoff_observation`, `impossible_timestamp_ordering`, `late_missed_window`, `early_before_window`, `unknown_timestamp_provenance`, `missing_mandatory_schedule` |
| `primary_eval_eligible` | `INTEGER` | No | `0 \| 1` | `1` iff `temporal_status == "valid_prospective"`, non-reused, and `eligibility_status` in `{"forecast_generated", "historical_baseline_fallback"}` |
| `payload_json` | `TEXT` | No | JSON | Canonical full record JSON |
| `record_checksum` | `TEXT` | No | Hex SHA-256 | Checksum over `_forecast_payload_for_checksum` cross-checked against SQL columns |

---

## 3. `forecast_eligibility_ledger`

Primary Key: `(experiment_id, canonical_ipo_id, market_segment, requested_stage)`.

| Column | Type | Null | Description |
|---|---|---|---|
| `eligibility_status` | `TEXT` | No | Exact state in `ELIGIBILITY_STATES` |
| `temporal_status` | `TEXT` | No | Output of `validate_forecast_temporal_integrity` |
| `prediction_id` | `TEXT` | Yes | Linked `prospective_forecast_ledger.prediction_id` (`NULL` when abstained prior to model execution) |
| `counts_toward_universe` | `INTEGER` | No | `1` for primary universe events; `0` for `is_reused_pre_listing` echoes |
| `primary_eval_eligible` | `INTEGER` | No | `1` if valid for paired outcome scoring |
| `direct_ml_eligible` | `INTEGER` | No | `1` iff primary eligible AND `eligibility_status == "forecast_generated"` |
| `fallback_inclusive_eligible` | `INTEGER` | No | `1` iff primary eligible AND `eligibility_status` in `{"forecast_generated", "historical_baseline_fallback"}` |
| `abstained` | `INTEGER` | No | `1` iff excluded from both direct ML and baseline fallback |
| `is_reused_pre_listing` | `INTEGER` | No | `1` if `requested_stage == "pre_listing"` |
| `reasons_json` | `TEXT` | No | Combined fallback + abstention reasons |
| `record_checksum` | `TEXT` | No | SHA-256 integrity seal |

---

## 4. Forecast Ledger Supporting Tables

### `baseline_provenance_log` (`PRIMARY KEY (prediction_id)`)
Private causal audit log storing `experiment_id`, `baseline_id`, `eligible_obs_count`, `contributing_ipo_ids_json`, `ordered_history_hash`, `latest_eligible_outcome_utc`, `baseline_cutoff_utc`, `recorded_at_utc`, and `record_checksum`.

### `closing_forecast_ledger` (`PRIMARY KEY (canonical_ipo_id)`)
Preserved Task 07D.1 schema (`ipo_id`, `market`, `bundle_version`, `bundle_hash`, `predicted_at_utc`, `prediction_cutoff_utc`, `feature_input_hash`, `payload_json`, `record_checksum`) providing `SQLiteClosingForecastStore` backward compatibility for `predict_with_research_bundle`.

### `ledger_audit_events` (`event_id INTEGER PRIMARY KEY AUTOINCREMENT`)
Append-only redacted audit stream recording `event_time_utc`, `event_type`, `experiment_id`, `canonical_ipo_id`, redacted `details_json`, and `event_checksum`.

### `ledger_migrations` (`version INTEGER PRIMARY KEY`)
Records schema migration versions applied (`version = 1` / `2`, `applied_at_utc`, `description`).

## 5. Listing Outcome Tables (Task 08C)

Task 08C adds a separately versioned outcome schema to the same `research_ledger.sqlite` database. It does not alter the forecast schema or its records. Table names, field definitions, units, checksum roles, and revision/link semantics are documented in [`OUTCOME_DATA_DICTIONARY.md`](OUTCOME_DATA_DICTIONARY.md); the reconciliation overview is [`OUTCOME_RECONCILIATION.md`](OUTCOME_RECONCILIATION.md).
