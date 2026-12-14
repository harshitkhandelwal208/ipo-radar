# Operational Readiness & Live Activation Prerequisites (`OPERATIONAL_READINESS.md`)

> **Purpose:** Structured 23-check operational readiness and Task 08F activation preflight contract implemented in [`src/ipo_radar/live/readiness.py`](../src/ipo_radar/live/readiness.py) and exposed via `ipo research readiness --json`. Strictly offline and read-only (`network_calls: 0`, zero database mutations).

---

## 1. Readiness Stages Distinguished

| Readiness Flag | Required Checks | Pre-Activation Workspace State (`2026-12-14`) |
|---|---|---|
| `ready_for_offline_simulation` | Timezone (`Asia/Kolkata` + UTC), market calendar, scheduler config (`point_in_time_context` API verified, zero `internal_errors_count`) | `true` |
| `ready_for_experiment_registration` | Valid `07d.1-research-v1` bundle (5 checks), audited historical dataset (2 checks), initialized/verified `research_ledger.sqlite`, timezone/calendar, `scheduler_configured`, compliant `0700`/`0600` private storage permissions (or non-POSIX advisory pass) | `false` (`research_ledger.sqlite` intentionally uninitialized in Mode A; `state.sqlite` at `0644`, `live-cache` at `0755`) |
| `ready_for_shadow_logging` | All registration checks + `state.sqlite` v2 schema & integrity + registered experiment + `FROZEN` + `ACTIVE` (`activated_at_utc` present) + matching candidate fingerprint | `false` (until explicit storage prep + human `ACTIVE` transition) |
| `ready_for_live_collection` | `ready_for_shadow_logging` + initialized/intact `shadow_scheduler.sqlite` (`SCHEMA_VERSION = 2`) + non-expired verified live providers (`provider_verification.json` with valid timestamps & healthy provider sub-evidence) | `false` (`pending_live_verification` in Mode A) |
| `preflight.ready_for_operator_activation` | `ready_for_live_collection` + zero storage/backup/runtime-lock/stop-sentinel blockers (`preflight.blocker_reason_codes == []`) | `false` (`preflight_status: "blocked"` until Mode B Steps 1–4 pass) |
| `operational_soak_complete` | `>= 7.0` real elapsed wall-clock days + `>= 1` genuine live IPO bidding session + verified snapshots/continuity + `0` unresolved integrity/lock/duplicate failures (`soak verify`) | `false` (never satisfied by offline simulation) |

---

## 2. Twenty-Three Structured Readiness & Preflight Checks

Every check emits `{"id", "name", "status", "ok", "detail", "failure_reason", "action"}`:

1. `research_bundle_exists` — Bundle directory contains `research_bundle.joblib` and `bundle_manifest.json`.
2. `bundle_manifest_verified` — Manifest JSON parses cleanly with required metadata fields.
3. `bundle_checksum_verified` — SHA-256 of `research_bundle.joblib` matches manifest.
4. `supported_contract_version` — Contract equals `07d.1-research-v1`.
5. `feature_schema_compatible` — Feature schema, group schema, and ordered stage feature lists match active registry.
6. `historical_dataset_available` — Audited training Parquet exists (`data/processed/ipos.audited-v2.parquet`).
7. `historical_dataset_integrity` — Passes `LA.validate_training_parquet(...)` (v2 audit policy, GMP retired).
8. `snapshot_db_available` — `$IPO_RADAR_CONFIG/state.sqlite` exists and passes `PRAGMA integrity_check`.
9. `snapshot_db_schema_version` — `state.sqlite` is at `SCHEMA_VERSION = 2` with coverage and migration tables.
10. `research_db_available` — `$IPO_RADAR_CONFIG/research_ledger.sqlite` exists (read-only check; never creates DB).
11. `research_db_integrity` — `research_ledger.sqlite` passes `PRAGMA integrity_check`, `SCHEMA_VERSION = 2`, and SHA-256 checksum verification across all tables.
12. `experiment_registered` — Target experiment exists in `prospective_experiments`.
13. `experiment_frozen` — Target experiment status is `FROZEN` or downstream (`ACTIVE`, `PAUSED`, `COMPLETED`).
14. `experiment_activated` — Target experiment status is `ACTIVE` with non-null `activated_at_utc`.
15. `candidate_fingerprint_match` — Experiment `bundle_version`, `bundle_sha256`, `ordered_feature_schema_hash`, `calibration_config_hash`, `baseline_policy_version`, `fallback_policy_version`, and `source_fingerprint` match the validated bundle.
16. `timezone_configuration` — `ZoneInfo("Asia/Kolkata")` and `timezone.utc` active.
17. `market_calendar_available` — Versioned `MarketCalendar` (including `special_trading_days` support) loads cleanly.
18. `scheduler_configured` — Offline network guard active, provider throttle `>= 1.0s`, `data.context.point_in_time_context` signature verified, and `shadow_scheduler.sqlite` healthy with `internal_errors_count == 0`.
19. `private_storage_permissions` — Delegated to [`storage.inspect_storage`](../src/ipo_radar/live/storage.py) checking `0700` dirs (`$IPO_RADAR_CONFIG`, `backups/`, `exports/`, `live-cache/`), `0600` DBs/sidecars/backups/cache files, symlink safety, and UID ownership.
20. `live_provider_verified` — Read-only check of `$IPO_RADAR_CONFIG/live-cache/provider_verification.json` (`exists`, valid non-future `verified_at_utc` & unexpired `expires_at_utc`, non-empty healthy per-provider evidence, status `healthy` or `healthy_no_active_ipos`). Zero HTTP calls made during `readiness`.
21. `market_index_freshness` — Read-only inspection of `data/processed/indices.parquet` combined with private `live-cache/live_indices.json` via [`context.inspect_market_index_readiness`](../src/ipo_radar/data/context.py). Current historical Parquet (`NIFTY50` ends `2026-10-13`, `INDIAVIX` ends `2026-10-14`) is reported honestly as `stale_market_data` / `insufficient_market_history` until live sessions populate; never blocks live shadow collection because `07d.1-research-v1` enforces an explicit `missing_context_policy` (`NaN` + `market_context_stale_or_missing` indicator).
22. `operational_soak_verified` — Read-only evaluation via [`soak.evaluate_soak_readonly`](../src/ipo_radar/live/soak.py) confirming real elapsed duration `>= 7.0` days, `>= 1` genuine live bidding session, wall-clock provenance, continuity ratio, and zero integrity/lock/duplicate failures.
23. `private_backup_metadata` — Read-only inspection of `$IPO_RADAR_CONFIG/backups/bundle-*` manifests (`backup_manifest.json` SHA-256 verification, initialized DB coverage, staleness relative to live DB mtimes, and explicit refusal to infer ephemeral `storage verify-restore` receipts without recorded metadata).

Top-level output also exposes `experiment`, `backup_status`, `runtime_lock`, `monitoring_governance`, and `preflight` (`preflight_status`, `ready_for_operator_activation`, `blocker_reason_codes`, `advisory_codes`, `evidence_limitations`, `next_operator_action`). Pass `--strict` to exit `2` whenever `preflight.ready_for_operator_activation` is `false`.

---

## 3. Authorized Activation Workflow Summary

Operators explicitly transition through stages (never auto-executed in preparation mode):

```bash
# 1. Read-only preflight & dry-run previews (zero mutations, zero network calls)
ipo research storage inspect --json
ipo research storage init --dry-run --json
ipo research storage repair-permissions --dry-run --json
ipo research collection verify-live --dry-run --json
ipo research experiments create --dry-run --json
ipo research readiness --json

# 2. Authorized storage initialization & permission hardening (see docs/LIVE_ACTIVATION.md)
ipo research storage init --json
ipo research storage repair-permissions --json

# 3. Authorized live provider verification
ipo research collection verify-live --json

# 4. Experiment creation -> freeze -> human activation
ipo research experiments create --experiment-id EXP_08B2_PRIMARY --json
ipo research experiments freeze EXP_08B2_PRIMARY --json
ipo research experiments activate EXP_08B2_PRIMARY --json

# 5. Start 7-day operational soak + single-instance live scheduler
ipo research soak start --experiment-id EXP_08B2_PRIMARY --json
ipo research scheduler run-once --live --force-poll --json
ipo research readiness --json
```

See [`docs/LIVE_ACTIVATION.md`](LIVE_ACTIVATION.md), [`docs/LIVE_PROVIDER_VERIFICATION.md`](LIVE_PROVIDER_VERIFICATION.md), [`docs/SCHEDULER_OPERATIONS.md`](SCHEDULER_OPERATIONS.md), [`docs/OPERATIONAL_SOAK.md`](OPERATIONAL_SOAK.md), and [`docs/DISASTER_RECOVERY.md`](DISASTER_RECOVERY.md).

## 4. Listing Outcome Reconciliation (Task 08C)

Readiness remains offline and read-only. Its payload includes `outcome_reconciliation`, a read-only summary of any outcome ledger already present; this is diagnostic and does not activate collection or mutate the database. Task 08C reconciliation accepts local fixtures only, preserves forecasts, and records verified outcomes, quarantine, and explicit forecast links in the research ledger. Use [`OUTCOME_RECONCILIATION.md`](OUTCOME_RECONCILIATION.md) for operator commands and [`OUTCOME_SOURCE_POLICY.md`](OUTCOME_SOURCE_POLICY.md) for label evidence requirements. No genuine live outcome source activation is implied by these docs.
