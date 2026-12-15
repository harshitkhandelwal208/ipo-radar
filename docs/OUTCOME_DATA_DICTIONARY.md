# Outcome Ledger Data Dictionary

Task 08C adds outcome tables to the same private SQLite research ledger used by [`forecast_ledger.py`](../src/ipo_radar/live/forecast_ledger.py). The declared outcome schema version is `1`; timestamps are UTC ISO-8601 unless identified as a listing calendar date. See the authoritative table definitions and record contracts in [`outcomes.py`](../src/ipo_radar/live/outcomes.py).

## Tables

| Table | Purpose and key |
|---|---|
| `outcome_migrations` | Applied outcome schema versions and migration descriptions; version primary key. |
| `outcome_ipo_registry` | Canonical identity and listing metadata; `canonical_ipo_id` primary key. |
| `outcome_state_events` | Append-only lifecycle transitions; unique `(canonical_ipo_id, state_seq)`. |
| `outcome_observations` | Normalized source observations, provider metadata, fingerprint, and checksum; unique observation fingerprint. |
| `listing_outcome_events` | Immutable verified outcome or correction; unique `(canonical_ipo_id, revision_seq)` and `(canonical_ipo_id, idempotency_key)`. |
| `prediction_outcome_links` | Immutable forecast-to-outcome links; unique `(prediction_id, outcome_id)`. |
| `listing_outcome_quarantine` | Preserved disputed or unverified submissions; unique quarantine hash. |
| `outcome_quarantine_resolutions` | One append-only reviewed decision per quarantine record. |
| `outcome_audit_events` | Append-only redacted operational audit trail. |

Outcome records and event tables are protected against SQL `UPDATE` and `DELETE`. Schema installation is additive to the research ledger.

## Core fields

| Record | Field | Meaning |
|---|---|---|
| Registry | `canonical_ipo_id` | Stable identity key used to reconcile source aliases. |
| Registry | `issue_exchange`, `symbol`, `exchange_symbols`, `isin` | Exchange and security identity evidence; absent identifiers remain null/empty. |
| Registry | `market_segment`, `open_date`, `close_date`, `scheduled_listing_date` | Issue classification and listing window metadata. |
| Observation | `provider`, `provider_record_id`, `source_ref` | Source attribution and source-local record reference. |
| Observation | `exchange`, `listing_date`, `final_issue_price`, `px_open`, `px_high`, `px_low`, `px_close` | Normalized listing price facts; Indian segments use INR. |
| Observation | `source_published_utc`, `observed_at_utc`, `actual_outcome_available_utc`, `timestamp_provenance` | Time provenance used to establish when the result was available. |
| Observation | `obs_fingerprint`, `record_checksum` | Content deduplication fingerprint and integrity checksum. |
| State event | `state`, `previous_state`, `state_seq`, `reason`, `effective_date` | Ordered lifecycle transition and its explanation. |
| Outcome event | `revision_seq`, `supersedes_outcome_id`, `event_kind`, `revision_reason` | Revision chain and reason for a correction. |
| Outcome event | `scheduled_listing_utc`, `outcome_available_utc`, `provider_published_utc`, `first_observed_utc`, `observed_at_utc`, `ingested_at_utc`, `validated_at_utc`, `committed_at_utc` | Distinct scheduled, source, observed, processing, and commit times. |
| Outcome event | `issue_price`, `px_open`, `open_gain_pct` | Verified issue/open prices and calculated percent return, `(px_open / issue_price - 1) * 100`. |
| Outcome event | `positive_listing`, `is_verified_flat`, `label_status`, `label_reason` | Sign, verified exact-flat classification, and label audit status/reason. |
| Outcome event | `selected_exchange`, `secondary_exchange_excluded`, `sources`, `observation_ids` | Exchange selection and provenance summary. |
| Outcome event | `primary_eval_eligible` | Whether the event qualifies as a primary evaluation label under current validation policy. |
| Link | `prediction_id`, `experiment_id`, `requested_stage`, `outcome_id`, `linked_revision_seq` | Forecast and outcome identities joined by the immutable link. |
| Link | `forecast_checksum`, `outcome_checksum`, `linkage_status` | Integrity and linkage classification at link creation. |
| Link | `temporal_eligible`, `counts_toward_eval_denominator`, `counts_toward_paired_eval`, `reasons` | Explicit time and evaluation inclusion flags with explanations. |
| Quarantine | `quarantine_code`, `quarantine_reason`, `quarantine_status`, `candidate_details` | Stable reason category and compact candidate evidence. |
| Resolution | `decision`, `reviewer`, `resolution_reason`, `evidence_refs`, `resulting_outcome_id` | Manual disposition with reviewer and evidence references. |

Prices are numeric price units (INR for Indian listings); `open_gain_pct` is percentage points. Missing values remain null rather than being imputed as zero. A verified flat outcome is an explicit label state, distinct from missing or placeholder zero data. Detailed reason codes are documented in [`OUTCOME_QUARANTINE.md`](OUTCOME_QUARANTINE.md).

## Coverage accounting

`universe_total` includes non-reused forecasts and eligible windows without any forecast. `without_committed_forecast` counts the latter, including `missed_prediction_windows`. `linked_primary_paired` counts evaluation pairs after checking temporal and label eligibility. A successful link alone does not imply an eligible evaluation pair. `linked_reused_pre_listing` measures reuse separately. Revisions never multiply the number of independent forecasts.
