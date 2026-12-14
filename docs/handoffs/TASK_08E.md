# Task 08E Handoff — Governance and Checkpoint Review Tooling

**Date:** 2026-12-14  
**Contract Version:** `08e-prospective-governance-v1`  
**Task Scope:** Read-only checkpoint governance review layer (`build_checkpoint_review`) over `build_monitoring_report`, pure contract validation and redaction rules, immutable operator governance dispositions with idempotency and audit trail (`governance_dispositions`, `governance_audit_events`), private `ipo research monitor review` and `ipo research monitor disposition list|record` CLI commands, isolated synthetic tests, and documentation.  
**Genuine Prospective Evaluation Status:** **BLOCKED (awaiting authorized live collection and verified listing outcomes).** On this machine `research_ledger.sqlite` does not exist (`storage_initialized: false`), live collection is inactive, and zero genuine prospective records exist. No performance evaluation or model promotion decision can be made from current data.

---

## 1. Architecture & Implementation Summary

- **Pure Governance Contracts & Review Builder ([`src/ipo_radar/model/prospective_governance.py`](../../src/ipo_radar/model/prospective_governance.py)):**
  - Keeps `ipo_radar.model` strictly free of `sqlite3`, `ipo_radar.live`, `ipo_radar.alerts`, and network imports (`test_model_package_never_imports_live_or_alert_state` verified in full suite).
  - Defines `GOVERNANCE_CONTRACT_VERSION = "08e-prospective-governance-v1"`, `GOVERNANCE_DISPOSITIONS`, `REASON_REQUIRED_DISPOSITIONS`, `REVIEW_STATES = ("unavailable", "insufficient_evidence", "reviewable")`, and `MIN_REASON_LENGTH = 3`.
  - Transforms `build_monitoring_report()` outputs deterministically into checkpoint reviews with `checkpoint_digest`, stable `available_evidence` / `missing_evidence` codes, `promotion_decision = "none"`, `evidence_sufficient_for_performance_claims = false`, `source_hashes`, `baseline_history_status`, and non-claim statements for empty/incomplete cohorts.
  - Enforces contract invariants via `validate_checkpoint_review_contract()` and `validate_disposition_response_contract()`.
- **Immutable Governance Storage & Orchestration ([`src/ipo_radar/live/governance.py`](../../src/ipo_radar/live/governance.py)):**
  - Implements strictly read-only `build_checkpoint_review()` and `list_dispositions_readonly()` using `OC._open_readonly_conn()`.
  - Missing, symlinked, or v1-only uninitialized ledgers return structured `unavailable` responses without creating or modifying storage files.
  - Implements `record_governance_disposition()` with read-only preflight, `redact_diagnostic()` scrubbing of untrusted reviewer/reason/notes text, `--dry-run` preview, deterministic idempotent replay, and explicit `GovernanceIdempotencyConflictError` rejection on key/payload mismatch.
  - Lazily adds trigger-protected v1 governance tables (`governance_migrations`, `governance_dispositions`, `governance_audit_events`) only when committing a disposition to an already-initialized intact v2 ledger.
  - Integrates governance trigger, sequence, and SHA-256 verification into `_verify_integrity_on_conn()` ([`src/ipo_radar/live/forecast_ledger.py`](../../src/ipo_radar/live/forecast_ledger.py)), `_verify_all_on_conn()` ([`src/ipo_radar/live/monitoring.py`](../../src/ipo_radar/live/monitoring.py)), and `_ledger_counts()` ([`src/ipo_radar/live/backup.py`](../../src/ipo_radar/live/backup.py)).
- **Private Monitor CLI ([`src/ipo_radar/cli/commands/monitor.py`](../../src/ipo_radar/cli/commands/monitor.py)):**
  - Adds `ipo research monitor review` (with `--strict`, filter flags, `--out` `O_CREAT | O_EXCL` `0o600` export) and `ipo research monitor disposition list|record`.
  - Preserves existing `ipo research monitor verify` exit `1` behavior on a missing ledger while returning exit `2` (`EXIT_NOT_AVAILABLE`) for uninitialized/missing storage across the new Task 08E commands (`--strict` review also exits `2` unless `review_state == "reviewable"`).
  - Keeps governance excluded from the public GUI (`gui/`) and serving API.

---

## 2. Files Added & Modified

| Path | Change | Purpose |
|---|---|---|
| `src/ipo_radar/model/prospective_governance.py` | Added | Pure checkpoint review transformation, disposition validation, and JSON contract validators |
| `src/ipo_radar/live/governance.py` | Added | Read-only checkpoint review/list APIs, immutable SQLite governance tables/triggers, idempotency, redaction, and verification |
| `src/ipo_radar/live/monitoring.py` | Modified | Propagated `source_hashes`, `baseline_history_status`, and governance verification fields into monitoring reports/verifications |
| `src/ipo_radar/live/forecast_ledger.py` | Modified | Integrated `_verify_governance_tables_only_on_conn()` into ledger integrity verification |
| `src/ipo_radar/live/backup.py` | Modified | Included `governance_dispositions` and `governance_audit_events` counts in backup inventory |
| `src/ipo_radar/cli/commands/monitor.py` | Modified | Added `ipo research monitor review` and `ipo research monitor disposition list|record` commands |
| `tests/test_task08e.py` | Added | Isolated synthetic regression suite covering all required Task 08E governance scenarios |
| `docs/PROSPECTIVE_MONITORING.md` | Modified | Updated CLI command table, exit codes, and examples with Task 08E governance commands |
| `docs/TASK_08E.md` | Added | Full Task 08E specification: scope, CLI, contracts, additive schema, idempotency, limits, and results |
| `docs/handoffs/TASK_08E.md` | Added | Task 08E completion handoff and verification evidence |

Unrelated pre-existing working-tree changes in Tasks 08B.2/08C files were left untouched.

---

## 3. Exact Verification Commands & Observed Results

| Command | Observed Result | Acceptance Evidence |
|---|---|---|
| `env -u TERM .venv/bin/python -m pytest -v tests/test_task08e.py --tb=short` | **3 passed** in `6.39s` | Covers missing/v1 storage untouched (exit `2`), `monitor verify` exit `1`, empty-cohort `insufficient_evidence` (`promotion_decision="none"`), explicit `unavailable_without_baseline_history`, deterministic `checkpoint_digest`, dispositions, idempotency/conflicts, required reasons, secret & home-path redaction, non-activation of `FROZEN` experiments, unchanged bundle SHA-256, backup/restore, tamper detection, and contract validators |
| `env -u TERM .venv/bin/python -m pytest -q --tb=short` | **861 passed** in `792.72s` (`0:13:12`) | Zero failures, zero skips across the entire Python test suite |
| `node --test gui/server/index.test.mjs && npm --prefix gui run build` | **4/4 passed** (`459.97ms`); build passed (`167ms`) | Public GUI API tests and TypeScript/Vite build (`31` modules) intact; no governance exposure |
| `env -u TERM .venv/bin/ipo research monitor review --json` | **Exit `2`**, `exists: false`, `review_state: "unavailable"`, `promotion_decision: "none"`, `network_calls: 0` | Missing storage reported explicitly without creating files |
| `env -u TERM .venv/bin/ipo research monitor disposition list --json` | **Exit `2`**, `exists: false`, `status: "unavailable"`, `reason_codes: ["missing_research_ledger"]`, `count: 0` | Read-only unavailability check on empty machine |
| `env -u TERM .venv/bin/ipo research monitor disposition record --experiment-id missing --disposition blocked_pending_evidence --reviewer op --json` | **Exit `2`**, `exists: false`, `mutated: false`, `recorded: false`, `reason_codes: ["missing_research_ledger"]` | Write command refuses to initialize absent storage |
| `env -u TERM .venv/bin/ipo research monitor verify --json` | **Exit `1`**, `exists: false`, `verified: false`, `errors: ["research_ledger_missing"]` | Existing Task 08D verify contract preserved |
| `env -u TERM .venv/bin/ipo research storage inspect --json` | **Exit `0`**, `storage_initialized: false` | Confirms genuine `~/.config/ipo-radar/` untouched (`research_ledger.sqlite` absent, `state.sqlite` at `0o644`, `968` snapshots) |
| `git diff --check` | **Passed** (exit `0`, clean) | Zero trailing whitespace or conflict markers |

### Protected & Research Artifact Checksums (`sha256sum`, Verified Unchanged)

| Artifact | Verified SHA-256 | Status |
|---|---|---|
| Production bundle (`models/bundle.joblib`) | `eae5ac9a311c458200041c50577425530035f9b0ec5d58dd2f40d549d9dff190` | **Unchanged** |
| Audited dataset (`data/processed/ipos.audited-v2.parquet`) | `9b319ffcd14c80ccc93b6903f5765f432bc0f545e13f0f0c4a2c02b8b64eeacb` | **Unchanged** |
| Research bundle (`~/.config/ipo-radar/experiments/task07d/research_bundle/research_bundle.joblib`) | `c1af636ea4de11838c3716c5e072e8de9d23d883262f541786dec2b98ffaa740` | **Unchanged** |
| Research manifest (`~/.config/ipo-radar/experiments/task07d/research_bundle/bundle_manifest.json`) | `ad27870af031c8b09ee288fbdab60256aa65491bb2820df726c87ca9d9f0cfec` | **Unchanged** |

---

## 4. Remaining Risks & Limitations

1. **Genuine Prospective Evaluation Blocked:** Real private storage remains uninitialized (`storage_initialized: false`), live collection has not started, and zero genuine prospective forecasts or reconciled listing outcomes exist. Governance reviews on this machine can only report `unavailable` until storage is explicitly initialized and live prospective collection + outcome reconciliation accumulate real observations.
2. **Governance vs Promotion Separation:** Task 08E intentionally prohibits automated or operator-triggered model promotion (`promotion_decision: "none"`) and experiment activation (`experiment_activation_performed: false`). Any future promotion workflow requires confirmed sample targets (`>= 50` operational gate, `>= 166` `IN_MAIN` `close` confirmatory horizon) plus separate formal release authorization.
3. **Host Trust Assumption:** SQLite `RAISE(ABORT)` triggers and SHA-256 checksums catch accidental corruption and mismatched edits during integrity verification, assuming the local privileged operator does not deliberately rewrite rows, triggers, and checksums in concert without an external audit witness.

---

## 5. Next Task Readiness

- **Engineering Readiness:** Tasks 08A–08E offline research infrastructure (experiment registry, shadow forecast ledger, outcome reconciliation, prospective performance monitoring, and governance/checkpoint review tooling) are implemented and verified.
- **Next Operational Prerequisite (Before Any Performance Evaluation):** When explicitly authorized by the project owner outside this task, repair/initialize private storage permissions (`0700`/`0600`), verify providers, run the 7-day operational soak, register/freeze/activate a prospective experiment, and accumulate reconciled genuine prospective forecast–outcome pairs before running `ipo research monitor review` / `report` for real empirical evaluation.
