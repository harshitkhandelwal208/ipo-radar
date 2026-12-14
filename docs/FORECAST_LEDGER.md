# Immutable Shadow Prediction Ledger (`FORECAST_LEDGER.md`)

The Prospective Shadow Prediction Ledger persists immutable, checksum-verified point forecasts, intervals, positive-listing probabilities, baseline provenance, and eligibility denominators cleanly separated from production serving (`config.STATE_DB`) at `config.RESEARCH_DB` (`~/.config/ipo-radar/research_ledger.sqlite`).

Implementation: [`src/ipo_radar/live/forecast_ledger.py`](../src/ipo_radar/live/forecast_ledger.py) (classes `SQLiteClosingForecastStore` and `ProspectiveLedgerStore`).

---

## 1. Forecast Ledger Tables (Schema `v2`)

| Table | Role | Uniqueness / Key |
|---|---|---|
| `closing_forecast_ledger` | Task 07D.1 write-once closing forecasts for `pre_listing` reuse | `PRIMARY KEY (canonical_ipo_id)` |
| `prospective_experiments` | Registered experiment protocols & lifecycle status | `PRIMARY KEY (experiment_id)` |
| `prospective_forecast_ledger` | Immutable multi-experiment shadow predictions & full provenance | `UNIQUE (experiment_id, canonical_ipo_id, market_segment, requested_stage)` |
| `forecast_eligibility_ledger` | Denominator-preserving accounting across all 12 eligibility states | `PRIMARY KEY (experiment_id, canonical_ipo_id, market_segment, requested_stage)` |
| `baseline_provenance_log` | Private log of `B1`/`B2` contributing IPOs, ordered history hash, & cutoff | `PRIMARY KEY (prediction_id)` |
| `ledger_audit_events` | Append-only redacted lifecycle, commit, & eligibility event trail | `INTEGER PRIMARY KEY AUTOINCREMENT` |
| `ledger_migrations` | Versioned forecast-ledger schema migration registry (`v1 -> v2`) | `PRIMARY KEY (version)` |

File and backup artifacts enforce `0o600` POSIX permissions (`_chmod_private`), WAL journaling, `synchronous=NORMAL`, and `busy_timeout=5000`.

---

## 2. Additive Schema Migration (`v1 -> v2`)

`migrate_ledger(db_path)` detects schema state deterministically:
- Empty DB (`v0`): Initializes all `v1` + `v2` tables cleanly and records version `2` in `ledger_migrations`.
- Existing Task 07D.1 DB (`v1`, containing `closing_forecast_ledger` without `ledger_migrations`): Adds the `v2` tables **additively** inside a single `BEGIN IMMEDIATE` transaction while preserving every Task 07D.1 `closing_forecast_ledger` row untouched.
- Any failure or interruption mid-migration executes an atomic `ROLLBACK`, leaving the DB cleanly at `v1`.

---

## 3. Concurrent Writer Correctness & Pre-Listing Parity

Both `SQLiteClosingForecastStore.put_if_absent()` and `ProspectiveLedgerStore.record_shadow_prediction()` execute inside single atomic `BEGIN IMMEDIATE` transactions with bounded exponential backoff + jitter (`_run_write_tx`, up to 12 attempts on lock contention):

1. **Duplicate / Conflicting / Concurrent Submissions:** Canonicalizes `canonical_ipo_id` (via `F.canonical_ipo_id`, merging suffix aliases such as `#2`). If `(experiment_id, canonical_ipo_id, market_segment, requested_stage)` already exists, the existing committed record is verified via SHA-256 and returned intact (`created=False`). Original predictions are **never** overwritten, even by later calls with newer inputs or differing `bundle_version`.
2. **`ResearchPrediction` <-> `ClosingForecastRecord` Agreement:** In `predict_with_research_bundle(..., closing_store=...)`, if a concurrent writer loses the SQLite insert race on `close`, it reconstructs the returned `ResearchPrediction` directly from the authoritative winning `ClosingForecastRecord` (`_prediction_from_closing_record`), guaranteeing field-for-field agreement across point estimates, intervals, probabilities, baselines, and feature hashes.
3. **`pre_listing` Reuse Without Double Counting:** When `requested_stage == "pre_listing"`, the ledger links `reused_from_prediction_id` to the authoritative `close` row in `prospective_forecast_ledger`. If no closing forecast exists, the request abstains (`eligibility_status = "missed_prediction_window"`, `point_pred = None`) and **never** recomputes from post-close inputs. Reused `pre_listing` records set `counts_toward_universe = 0` so closing forecasts and their pre-listing echoes are never double-counted in primary denominators.

---

## 4. Twelve-State Eligibility Denominators (`ELIGIBILITY_STATES`)

Coverage is never computed by dividing successes by successes alone. Every candidate IPO event maps into one of 12 statuses in `forecast_eligibility_ledger`:

- **Counted as Valid Primary Predictions:** `forecast_generated` (Direct ML), `historical_baseline_fallback` (Causal `B1`/`B2` fallback).
- **Counted in Universe Denominator as Non-Primary / Abstentions:** `model_abstained`, `missing_schedule`, `missing_subscription_data`, `source_outage`, `stale_input`, `incompatible_bundle`, `missed_prediction_window`, `invalid_data`, `unsupported_segment`, `ineligible_historical_observation`.

Derived metrics in `aggregate_coverage()`:
- `direct_ml_coverage_pct = 100 * direct_ml_count / universe_denominator`
- `fallback_inclusive_coverage_pct = 100 * fallback_inclusive_count / universe_denominator`
- `abstention_rate_pct = 100 * abstention_or_ineligible_count / max(universe_denominator, total_records)`

---

## 5. Causal Baseline Provenance Isolation

When `record_shadow_prediction()` commits a forecast, it stores a synchronized `baseline_provenance_log` row recording `baseline_id`, `eligible_obs_count`, `contributing_ipo_ids_json`, `ordered_history_hash`, `latest_eligible_outcome_utc`, and `baseline_cutoff_utc`. Because historical baseline values are materialized inside the immutable `ProspectiveForecastRecord` payload at commit time, subsequent post-listing restatements or newly added IPO listings cannot alter historical forecast baselines retroactively.

---

## 6. Integrity Verification, Backup, Restore & Trust Boundaries

| Operation | Command / API | Notes |
|---|---|---|
| Structural + SHA-256 check | `ipo research ledger verify` / `store.verify_integrity()` | Runs `PRAGMA integrity_check` + recomputes canonical SHA-256 checksums + cross-checks forecast-ledger scalar columns against verified JSON |
| Aggregate-safe export | `ipo research ledger export --aggregate-only` | Exports only segment/stage counts & percentages; refuses row-level export to keep private IPO records unexposed |
| Verified backup | `store.backup_database(dir)` | Uses SQLite online backup API (`mode=ro`), sets `0o600`, verifies backup `PRAGMA integrity_check`, returns SHA-256 |
| Atomic restore | `ProspectiveLedgerStore.restore_database(bak, dst)` | Restores via online backup API, removes stale `-wal`/`-shm` sidecars, runs full `verify_integrity()` |

### Known Trust Limitation of Local SQLite Checksums (`SQLITE_INTEGRITY_LIMITATION_NOTE`)

Canonical SHA-256 checksums reliably detect accidental file corruption, partial writes, or naive in-place column tampering (e.g., an inconsistent SQL column vs `payload_json`). **However**, local SQLite checksums cannot cryptographically prevent a privileged OS/database operator from rewriting raw SQLite rows and recomputing matching hashes without an external append-only witness (e.g., signed remote write-once storage). Task 08A relies on local `0o600` filesystem isolation plus offline audit trails as explicit local provenance controls.

## 7. Listing Outcomes (Task 08C)

Task 08C adds an independently versioned, additive outcome schema to this same database. Its nine tables store canonical IPO identities, lifecycle transitions, normalized observations, immutable outcome events, forecast links, quarantine and resolutions, audit events, and outcome migration metadata. Outcome events and forecast rows remain separate: reconciliation never edits a committed forecast or the audited historical dataset. Forecast-to-outcome links store both checksums and the specific outcome revision used. See [`OUTCOME_RECONCILIATION.md`](OUTCOME_RECONCILIATION.md), [`OUTCOME_DATA_DICTIONARY.md`](OUTCOME_DATA_DICTIONARY.md), and [`DISASTER_RECOVERY.md`](DISASTER_RECOVERY.md).

`ipo research outcomes verify --json` checks outcome-specific integrity and chains. The shared storage backup contains the outcome tables as part of `research_ledger.sqlite`; isolated restore verification checks them when the outcome schema exists.
