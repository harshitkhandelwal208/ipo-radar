# Operational Readiness & Live Activation Prerequisites (`OPERATIONAL_READINESS.md`)

> **Purpose:** Replace single-flag bundle checks with a strict, multi-stage operational readiness contract implemented in [`src/ipo_radar/live/readiness.py`](../src/ipo_radar/live/readiness.py) and exposed via `ipo research readiness --json`.

---

## 1. Readiness Stages Distinguished

| Readiness Flag | Required Checks | Observed Pre-08B.2 Workspace State |
|---|---|---|
| `ready_for_offline_simulation` | Timezone (`Asia/Kolkata` + UTC), market calendar, scheduler config (including valid `point_in_time_context` API and zero unresolved `internal_errors_count`) | `true` |
| `ready_for_experiment_registration` | Valid `07d.1-research-v1` bundle (5 checks), audited historical dataset (2 checks), initialized/verified `research_ledger.sqlite`, timezone/calendar, `scheduler_configured`, compliant `0700`/`0600` private storage permissions (or non-POSIX advisory pass) | `false` (`research_ledger.sqlite` intentionally uninitialized; `state.sqlite` at `0o644`) |
| `ready_for_shadow_logging` | All registration checks + `state.sqlite` v2 schema & integrity + registered experiment + `FROZEN` + `ACTIVE` (`activated_at_utc` present) + matching candidate fingerprint | `false` (until explicit storage prep + human `ACTIVE` transition) |
| `ready_for_live_collection` | `ready_for_shadow_logging` + live provider verification (`provider_readiness != "pending_live_verification"`) | **Always `false` in offline readiness** |
| `operational_soak_complete` | >= 7 consecutive calendar days of verified live `v2` collection spanning >= 1 live bidding session | **`false`** (never satisfied by simulation) |

---

## 2. Nineteen Structured Readiness Checks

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
17. `market_calendar_available` — Versioned `MarketCalendar` loads cleanly.
18. `scheduler_configured` — Offline network guard active, provider throttle `>= 1.0s`, `data.context.point_in_time_context` signature verified, and `shadow_scheduler.sqlite` healthy with `internal_errors_count == 0` (any logged internal error turns `ready_for_offline_simulation = False`).
19. `private_storage_permissions` — Delegated to [`storage.inspect_storage`](../src/ipo_radar/live/storage.py) checking `0700` dirs (`$IPO_RADAR_CONFIG`, `backups/`, `exports/`, `live_cache/`), `0600` DBs/sidecars/backups, symlink safety, and UID ownership (advisory pass with ACL note on non-POSIX hosts).

---

## 3. Non-Circular State Transition Path & Task 08B.2 Preparation

Experiment registration no longer suffers from a circular dependency ("registration requires `research_ledger.sqlite`, which cannot be inspected/prepared beforehand"). Operators prepare storage explicitly in isolated steps (zero live network calls, zero automatic activation):

```bash
# 1. Read-only inspection of current storage & readiness (zero mutations)
ipo research storage inspect --json
ipo research readiness --json

# 2. Preview storage initialization & permission repair safely
ipo research storage init --dry-run --json
ipo research storage repair-permissions --dry-run --json

# 3. Apply when ready to transition ready_for_experiment_registration -> true (Task 08B.2 prep)
ipo research storage init --json
ipo research storage repair-permissions --json
ipo research readiness --json
# -> ready_for_experiment_registration: true, ready_for_shadow_logging: false

# 4. Register DRAFT experiment -> freeze -> human-activate (Task 08B.2)
# -> ready_for_shadow_logging: true, ready_for_live_collection: false
```

Before live collection starts in **Task 08B.2**, operators must additionally run live provider verification (`nse` and `chittorgarh`, `min_interval_s >= 1.0`) and complete the 7-day operational soak checklist (`docs/SOAK_CHECKLIST.md`). See [`docs/PRIVATE_STORAGE.md`](PRIVATE_STORAGE.md) for storage safety guarantees.
