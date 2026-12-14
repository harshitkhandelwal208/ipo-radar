# Task 08F — Operator-Led Start Preparation: Offline Activation Preflight & Runbook (`TASK_08F.md`)

> **Preflight Version:** `08f-activation-preflight-v1`  
> **Live Activation Status:** **BLOCKED / PENDING EXPLICIT OPERATOR EXECUTION** (`preflight_status: "blocked"`, `ready_for_operator_activation: false`, `network_calls: 0`, `storage_initialized: false`). Zero genuine prospective forecasts or outcomes exist, and no live collection, experiment creation/activation, or operational soak was started.

---

## 1. Implementation Scope

Task 08F prepares the project for an operator-led start of prospective shadow collection by auditing and upgrading the existing offline readiness gate (`ipo research readiness`), hardening read-only SQLite/provider/backup metadata inspection, fixing the private `live-cache` storage path discrepancy, and turning [`docs/LIVE_ACTIVATION.md`](LIVE_ACTIVATION.md) into a step-by-step operator runbook with explicit stop conditions and non-destructive recovery guidance.

### Changed Files (`Task 08F`)

| Path | Change | Purpose |
|---|---|---|
| [`src/ipo_radar/live/storage.py`](../src/ipo_radar/live/storage.py) | Modified | Aligned `StorageTargets.resolve()` to `live-cache` (matching `config.LIVE_CACHE`, `provider_verify.py`, `readiness.py`, and `runtime.py`), switched `_inspect_snapshot_readonly()` to `OC._open_readonly_conn()`, and skipped redundant `snapshots.migrate()` when `state.sqlite` is already at `SCHEMA_VERSION = 2` (`"preserve_existing"`). |
| [`src/ipo_radar/live/snapshots.py`](../src/ipo_radar/live/snapshots.py) | Modified | Updated `read_events()` to open already-migrated v2 databases strictly read-only (`OC._open_readonly_conn()`) so read queries never unlink or recreate `-wal`/`-shm` sidecars. |
| [`src/ipo_radar/live/provider_verify.py`](../src/ipo_radar/live/provider_verify.py) | Modified | Hardened `read_provider_verification_readonly()` so cached `provider_verification.json` cannot pass without valid non-future `verified_at_utc`/`expires_at_utc` timestamps and healthy non-empty `providers` sub-evidence (`evidence_sufficient`, `age_seconds`, `recorded_providers`, `missing_providers`). |
| [`src/ipo_radar/live/readiness.py`](../src/ipo_radar/live/readiness.py) | Modified | Added Check #23 (`private_backup_metadata`), `_inspect_backup_metadata_readonly()`, `_build_experiment_summary()`, `runtime_lock`, `monitoring_governance`, and `_build_preflight_summary()` (`preflight_status`, `ready_for_operator_activation`, `blocker_reason_codes`, `advisory_codes`, `evidence_limitations`, `next_operator_action`). |
| [`src/ipo_radar/cli/commands/research.py`](../src/ipo_radar/cli/commands/research.py) | Modified | Updated `ipo research readiness` with `--backups-dir`, `--strict` (exit `2` when `preflight.ready_for_operator_activation` is `false`), and preflight blocker/next-action console output while preserving `--json` and default exit `0`. |
| [`docs/LIVE_ACTIVATION.md`](LIVE_ACTIVATION.md) | Modified | Upgraded into a numbered Mode A + Mode B (Steps 1–6) operator runbook with mutation/network declarations, inspection gates, stop conditions, genuine-record confirmation criteria, evidence preservation rules, and non-destructive failure recovery table. |
| [`docs/OPERATIONAL_READINESS.md`](OPERATIONAL_READINESS.md) | Modified | Updated documented check inventory to 23 checks and added `preflight`, `backup_status`, `monitoring_governance`, and `--strict` documentation. |
| [`tests/test_task08f.py`](../tests/test_task08f.py) | Added | Isolated synthetic regression tests for preflight blockers, zero-mutation read-only guarantees, Mode B stepwise progression, hardened provider/backup/lock edge cases, governance non-promotion integration, and runbook CLI flag parsing. |
| [`docs/TASK_08F.md`](TASK_08F.md) | Added | Task 08F scope, preflight design, runbook links, limitations, and verification report. |
| [`docs/handoffs/TASK_08F.md`](handoffs/TASK_08F.md) | Added | Task 08F completion handoff and remaining operator actions. |

---

## 2. Offline Activation Preflight (`ipo research readiness --json`)

Implemented inside the existing [`evaluate_readiness`](../src/ipo_radar/live/readiness.py) interface rather than creating a duplicate CLI:
- **Zero-network & zero-mutation invariants:** Declares `offline_only: true`, `network_calls: 0`, `mutated: false`, and opens existing SQLite DBs strictly read-only (`OC._open_readonly_conn()`, creating zero `-wal`/`-shm` sidecars on clean databases).
- **Backup/restore metadata honesty:** `_inspect_backup_metadata_readonly()` inspects existing `backups/bundle-*/backup_manifest.json` SHA-256 digests and live DB coverage without mutating backups; because `storage verify-restore` executes ephemerally inside a `TemporaryDirectory`, preflight sets `restore_verified_in_metadata: false` and `restore_verification_status: "not_recorded_in_metadata"` (or `"unavailable_no_backup_bundle"`) unless persisted metadata proves restore verification.
- **Hardened provider evidence check:** `read_provider_verification_readonly()` refuses to infer prior validity from top-level `"status": "healthy"` when timestamps are missing, unparseable, future-skewed (`> now + 5m`), expired, or missing healthy `providers` entries.
- **Monitoring & governance visibility:** Surfaces Task 08D `genuine_prospective_records_present` and Task 08E `build_checkpoint_review()` state (`review_state`, `disposition_count`, `promotion_decision: "none"`, `evidence_sufficient_for_performance_claims: false`) alongside operational checks.
- **Actionable blocker reason codes:** Emits ordered `blocker_reason_codes` across storage/permissions, backup corruption, provider verification, experiment registration/freeze/activation/fingerprint matching, and scheduler health/locks, plus exact `next_operator_action`.

---

## 3. Runbook & Related Documentation

- Primary operator runbook: [`docs/LIVE_ACTIVATION.md`](LIVE_ACTIVATION.md)
- Supporting references:
  - [`docs/PRIVATE_STORAGE.md`](PRIVATE_STORAGE.md) & [`docs/DISASTER_RECOVERY.md`](DISASTER_RECOVERY.md)
  - [`docs/OPERATIONAL_READINESS.md`](OPERATIONAL_READINESS.md)
  - [`docs/LIVE_PROVIDER_VERIFICATION.md`](LIVE_PROVIDER_VERIFICATION.md)
  - [`docs/SCHEDULER_OPERATIONS.md`](SCHEDULER_OPERATIONS.md)
  - [`docs/OPERATIONAL_SOAK.md`](OPERATIONAL_SOAK.md) & [`docs/SOAK_CHECKLIST.md`](SOAK_CHECKLIST.md)
  - [`docs/PROSPECTIVE_MONITORING.md`](PROSPECTIVE_MONITORING.md) & [`docs/TASK_08E.md`](TASK_08E.md)

---

## 4. Limitations

1. **Real storage uninitialized & live collection inactive:** On this machine `research_ledger.sqlite` and `shadow_scheduler.sqlite` remain absent, `state.sqlite` remains untouched (`0o644`, `968` snapshots), `live-cache/` permissions remain `0o755` (`merged.json` `0o644`), and no live collection has run.
2. **Historical market indices cutoff:** `data/processed/indices.parquet` ends `2026-10-13` (`NIFTY50`) / `2026-10-14` (`INDIAVIX`), reported transparently under `advisory_codes: ["market_index_history_stale"]`; live inference runs under frozen bundle `07d.1-research-v1`'s `missing_context_policy` until 20–60 daily sessions accumulate.
3. **Operational readiness != statistical evaluation:** Clearing Mode B Steps 1–5 permits prospective data collection and 7-day soak verification, not model performance claims or promotion (`promotion_decision: "none"`).

---

## 5. Verification Results (Observed After Final Code Edit)

| Check / Command | Observed Result |
|---|---|
| `env -u TERM .venv/bin/python -m pytest -v tests/test_task08b_1_1.py tests/test_live_snapshots.py tests/test_task08f.py tests/test_task08b_2.py tests/test_task08e.py --tb=short` | **43 passed** in `89.17s` (`0:01:29`) |
| `env -u TERM .venv/bin/python -m pytest -q --tb=short` | **864 passed** in `804.79s` (`0:13:24`) — zero failures, zero skips |
| `node --test gui/server/index.test.mjs && npm --prefix gui run build` | **4/4** GUI server tests passed (`465.98ms`); `tsc --noEmit && vite build` passed (`175ms`, 31 modules) |
| `env -u TERM .venv/bin/ipo research readiness --strict --json` | **Exit `2`**, `network_calls: 0`, `mutated: false`, `preflight_status: "blocked"`, `ready_for_operator_activation: false`, `blocker_reason_codes: ["missing_research_ledger", "missing_scheduler_db", "private_storage_permissions_noncompliant", "missing_provider_verification", "no_registered_experiment"]`, `next_operator_action.step: "step_1_storage_init"` |
| `env -u TERM .venv/bin/ipo research storage inspect --json` | **Exit `0`**, `storage_initialized: false`, `scheduler_db_initialized: false`, `permissions_ok: false`, `state.sqlite` untouched (`0o644`, `968` snapshots) |
| Protected & research artifact checksums (`sha256sum`) | All 4 SHA-256 digests unchanged (`models/bundle.joblib`, `data/processed/ipos.audited-v2.parquet`, `~/.config/ipo-radar/experiments/task07d/research_bundle/research_bundle.joblib`, `bundle_manifest.json`) |
