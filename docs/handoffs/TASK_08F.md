# Task 08F Handoff — Operator-Led Start Preparation (Runbook & Offline Activation Preflight)

**Date:** 2026-12-14  
**Preflight Version:** `08f-activation-preflight-v1`  
**Activation State:** **BLOCKED BY DESIGN (AWAITING EXPLICIT OPERATOR EXECUTION).** `ipo research readiness --strict --json` reports `preflight_status: "blocked"`, `ready_for_operator_activation: false`, `network_calls: 0`, and untouched real private storage (`storage_initialized: false`).  
**Genuine Prospective Cohort:** Empty — live provider verification, live shadow collection, and the 7-day operational soak remain inactive.

---

## 1. What Changed

- **Refined existing offline preflight ([`src/ipo_radar/live/readiness.py`](../../src/ipo_radar/live/readiness.py), [`src/ipo_radar/cli/commands/research.py`](../../src/ipo_radar/cli/commands/research.py)):**
  - Refined `evaluate_readiness()` and `ipo research readiness` instead of introducing a duplicate interface; added `--backups-dir` and `--strict` (`EXIT_NOT_AVAILABLE = 2` when blocked, preserving default exit `0`).
  - Added Check #23 (`private_backup_metadata`) and top-level `backup_status`, `experiment`, `runtime_lock`, `monitoring_governance`, and `preflight` (`preflight_status`, `ready_for_operator_activation`, `blocker_reason_codes`, `advisory_codes`, `evidence_limitations`, `next_operator_action`).
- **Hardened zero-mutation & evidence checks ([`src/ipo_radar/live/storage.py`](../../src/ipo_radar/live/storage.py), [`src/ipo_radar/live/snapshots.py`](../../src/ipo_radar/live/snapshots.py), [`src/ipo_radar/live/provider_verify.py`](../../src/ipo_radar/live/provider_verify.py)):**
  - Aligned `StorageTargets.resolve()` from `live_cache` to `live-cache` so `storage inspect`, `init`, and `repair-permissions` cover `provider_verification.json`, `live_indices.json`, and `merged.json`.
  - Used `OC._open_readonly_conn()` in snapshot read-only inspection (`readiness._inspect_snapshot_db_readonly()`, `storage._inspect_snapshot_readonly()`, `snapshots.read_events()`) and respected `"preserve_existing"` in `storage.init_storage()` so preflight never creates or deletes `-wal`/`-shm` sidecars on clean v2 databases.
  - Hardened `PV.read_provider_verification_readonly()` to reject missing/unparseable/future timestamps or empty/unhealthy `providers` sub-records rather than trusting top-level `"status": "healthy"`.
- **Upgraded Runbook & Recovery Guidance ([`docs/LIVE_ACTIVATION.md`](../LIVE_ACTIVATION.md), [`docs/OPERATIONAL_READINESS.md`](../OPERATIONAL_READINESS.md)):**
  - Wrote numbered Mode A + Mode B (Steps 1–6) activation procedure with explicit mutation/network markers, inspection gates, stop conditions, genuine-record confirmation checks, evidence preservation rules, and non-destructive recovery table.
  - Added [`tests/test_task08f.py`](../../tests/test_task08f.py), [`docs/TASK_08F.md`](../TASK_08F.md), and [`docs/handoffs/TASK_08F.md`](TASK_08F.md). Pre-existing unrelated workspace changes in Tasks 08B.2/08C files were preserved intact.

---

## 2. Exact Verification Commands & Observed Results (After Final Code Edit)

| Command | Observed Result | Acceptance Evidence |
|---|---|---|
| `env -u TERM .venv/bin/python -m pytest -v tests/test_task08b_1_1.py tests/test_live_snapshots.py tests/test_task08f.py tests/test_task08b_2.py tests/test_task08e.py --tb=short` | **43 passed** (`89.17s`) | Verifies Task 08F preflight blockers/progression/zero-mutation, hardened provider/backup/lock checks, runbook command parsing, storage/snapshot WAL sidecar preservation, Task 08B.2, and Task 08E |
| `env -u TERM .venv/bin/python -m pytest -q --tb=short` | **864 passed** (`804.79s`, `0:13:24`) | Zero failures, zero skips across the entire Python repository suite |
| `node --test gui/server/index.test.mjs && npm --prefix gui run build` | **4/4 passed** (`465.98ms`); build passed (`175ms`) | Public GUI isolation and production TypeScript/Vite build (`31` modules) verified intact |
| `env -u TERM .venv/bin/ipo research readiness --strict --json` | **Exit `2`**, `network_calls: 0`, `mutated: false` | Reports `preflight_status: "blocked"`, `ready_for_operator_activation: false`, exact blockers (`missing_research_ledger`, `missing_scheduler_db`, `private_storage_permissions_noncompliant`, `missing_provider_verification`, `no_registered_experiment`), `backup_status.status: "no_multi_db_backup_bundle"`, `monitoring_governance.review_state: "unavailable"`, `promotion_decision: "none"`, `next_operator_action.step: "step_1_storage_init"` |
| `env -u TERM .venv/bin/ipo research storage inspect --json` | **Exit `0`**, `storage_initialized: false` | Confirms genuine `~/.config/ipo-radar/` untouched (`research_ledger.sqlite` & `shadow_scheduler.sqlite` absent; `state.sqlite` preserved at `0o644` with `968` snapshots) |
| `git diff --check` | **Passed** (`exit 0`) | Clean whitespace/EOF diff |
| Doc home-directory scan (`git diff --check` + POSIX home-prefix `rg` scan) | **Passed** (`exit 0`) | Zero POSIX home-directory paths in Task 08F/runbook docs |

### Protected & Research Artifact Checksums (`sha256sum`, Verified Unchanged)

| Artifact | Verified SHA-256 | Status |
|---|---|---|
| Production bundle (`models/bundle.joblib`) | `eae5ac9a311c458200041c50577425530035f9b0ec5d58dd2f40d549d9dff190` | **Unchanged** |
| Audited dataset (`data/processed/ipos.audited-v2.parquet`) | `9b319ffcd14c80ccc93b6903f5765f432bc0f545e13f0f0c4a2c02b8b64eeacb` | **Unchanged** |
| Research bundle (`~/.config/ipo-radar/experiments/task07d/research_bundle/research_bundle.joblib`) | `c1af636ea4de11838c3716c5e072e8de9d23d883262f541786dec2b98ffaa740` | **Unchanged** |
| Research manifest (`~/.config/ipo-radar/experiments/task07d/research_bundle/bundle_manifest.json`) | `ad27870af031c8b09ee288fbdab60256aa65491bb2820df726c87ca9d9f0cfec` | **Unchanged** |

---

## 3. Remaining Risks & Non-Inferred Evidence Boundaries

1. **Zero genuine prospective evidence on disk:** Preflight intentionally distinguishes operational blockers from missing empirical evidence (`no_genuine_prospective_records`, `operational_soak_not_started`, `insufficient_evaluation_evidence`). Even after all Mode B steps succeed (`ready_for_operator_activation: true`), `evidence_sufficient_for_performance_claims` stays `false` and `promotion_decision` stays `"none"`.
2. **Ephemeral restore receipts:** `ipo research storage verify-restore --json` tests restoration in a temporary directory without mutating live backups; offline preflight never infers restore verification occurred unless recorded in manifest metadata (`restore_verification_status: "not_recorded_in_metadata"`).
3. **Stale static index Parquet:** `data/processed/indices.parquet` stops at `2026-10-13` / `2026-10-14` (`advisory_codes: ["market_index_history_stale"]`), handled explicitly under the frozen bundle's `missing_context_policy` until live daily closes accumulate.

---

## 4. Remaining Operator Actions (Explicit Live Sequence Pending Authorization)

After reviewing [`docs/LIVE_ACTIVATION.md`](../LIVE_ACTIVATION.md) and verifying Mode A dry-runs cleanly, the authorized operator sequence is:

1. **Step 1 (Storage, Permissions, Backup & Isolated Restore Verify):**
   - `ipo research storage init --json`
   - `ipo research storage repair-permissions --json`
   - `ipo research storage backup --json`
   - `ipo research storage verify-restore --json`
2. **Step 2 (Authorized Live Provider Verification):**
   - `ipo research collection verify-live --json`
3. **Step 3 (Experiment Registration, Freeze & Explicit Activation):**
   - `ipo research experiments create --experiment-id EXP_08B2_PRIMARY --json`
   - `ipo research experiments validate EXP_08B2_PRIMARY --json`
   - `ipo research experiments freeze EXP_08B2_PRIMARY --reason "Freeze Task 08B.2 protocol criteria" --json`
   - `ipo research experiments activate EXP_08B2_PRIMARY --reason "Authorized operator start of prospective shadow collection" --json`
4. **Step 4 (Strict Offline Preflight Gate):**
   - `ipo research readiness --experiment-id EXP_08B2_PRIMARY --strict --json` (must exit `0` with `blocker_reason_codes: []`)
5. **Step 5 (Start 7-Day Operational Soak & First Live Cycle):**
   - `ipo research soak start --experiment-id EXP_08B2_PRIMARY --notes "Initial 7-day operational soak" --json`
   - `ipo research scheduler run-once --live --force-poll --experiment-id EXP_08B2_PRIMARY --json`
   - `ipo research scheduler status --experiment-id EXP_08B2_PRIMARY --json && ipo research soak status --json`
6. **Step 6 (Confirm Genuine Records & Later Monitoring/Governance Review):**
   - Run `scheduler run --live`, confirm genuine records via `ledger status --json` / `monitor status --json` / `monitor verify --json`, verify Day 7+ soak (`soak verify --json`), back up (`storage backup --json`), and review monitoring/governance (`monitor review --experiment-id EXP_08B2_PRIMARY --json`).
