# Task 08E — Governance and Checkpoint Review Tooling (`TASK_08E.md`)

> **Contract Version:** `08e-prospective-governance-v1`  
> **Live Prospective Cohort Status:** Empty / inactive (`research_ledger.sqlite` does not exist; `storage_initialized: false`; zero genuine prospective forecasts or outcomes exist). Genuine prospective evaluation remains **blocked** until authorized live collection and outcome reconciliation populate genuine prospective records.

---

## 1. Implementation Scope and Isolation Boundaries

Task 08E adds a read-only checkpoint review layer and an immutable operator governance disposition workflow on top of Task 08D's `build_monitoring_report()` ([`src/ipo_radar/live/monitoring.py`](../src/ipo_radar/live/monitoring.py)).

| Component | Path | Responsibility |
|---|---|---|
| Pure review builder & contract validators | [`src/ipo_radar/model/prospective_governance.py`](../src/ipo_radar/model/prospective_governance.py) | Deterministic `build_checkpoint_review_from_report()`, `validate_disposition_input()`, `validate_checkpoint_review_contract()`, and `validate_disposition_response_contract()`. Zero `sqlite3`, `live`, `alerts`, or network dependencies. |
| Governance storage & audit orchestration | [`src/ipo_radar/live/governance.py`](../src/ipo_radar/live/governance.py) | Read-only `build_checkpoint_review()`, `list_dispositions_readonly()`, `record_governance_disposition()`, and additive v1 schema verification (`_verify_governance_tables_only_on_conn()`). |
| Monitoring enrichment | [`src/ipo_radar/live/monitoring.py`](../src/ipo_radar/live/monitoring.py) | Exposes `source_hashes` and `baseline_history_status` on experiment/overall reports and cross-verifies governance tables when present. |
| Ledger & backup integration | [`src/ipo_radar/live/forecast_ledger.py`](../src/ipo_radar/live/forecast_ledger.py), [`src/ipo_radar/live/backup.py`](../src/ipo_radar/live/backup.py) | Verifies governance checksums/triggers inside `_verify_integrity_on_conn()` when governance tables exist; counts governance rows in `_ledger_counts()`. |
| Private CLI commands | [`src/ipo_radar/cli/commands/monitor.py`](../src/ipo_radar/cli/commands/monitor.py) | Adds `ipo research monitor review` and `ipo research monitor disposition list|record`. |

**Hard operational boundaries:**
1. **No storage side effects on missing/uninitialized DBs:** `review`, `disposition list`, and `disposition record` never create or initialize `research_ledger.sqlite` when missing or lacking the v2 prospective schema.
2. **Zero promotion or experiment activation:** Every review and disposition enforces `promotion_decision = "none"`, `evidence_sufficient_for_performance_claims = false`, `experiment_activation_performed = false`, and `model_weights_modified = false`.
3. **Read-only public serving isolation:** Governance surfaces live solely under private `ipo research monitor` and are excluded from the public GUI server (`gui/`) and serving API.
4. **Zero network calls & protected artifact integrity:** All operations are offline (`network_calls: 0`) and never touch `models/bundle.joblib`, `data/processed/ipos.audited-v2.parquet`, or the Task 07D.1 research bundle/manifest.

---

## 2. Private CLI Commands and Exit Codes

All commands default to `config.RESEARCH_DB` (`~/.config/ipo-radar/research_ledger.sqlite`) and accept `--db PATH` or `--config-dir PATH`, plus `--json` / `--plain`.

| Command | Options | Behavior & Mutability |
|---|---|---|
| `ipo research monitor review` | `[--experiment-id ID] [--segment SEG] [--stage STG] [--listing-from YYYY-MM-DD] [--listing-to YYYY-MM-DD] [--revision-mode latest\|as_originally_observed] [--as-of-utc ISO8601] [--ipos-path PATH] [--out PATH] [--strict] [--db PATH] [--config-dir PATH] [--json] [--plain]` | **Strictly read-only.** Builds deterministic checkpoint review over `build_monitoring_report()`, verifies any existing governance tables, attaches `disposition_count` / `latest_disposition`, and optionally exports `--out` with `O_CREAT \| O_EXCL` (`0o600`). |
| `ipo research monitor disposition list` | `[--experiment-id ID] [--as-of-utc ISO8601] [--db PATH] [--config-dir PATH] [--json] [--plain]` | **Strictly read-only.** Lists checksum-verified immutable governance dispositions (with optional `as_of_utc` filter). |
| `ipo research monitor disposition record` | `--experiment-id ID --disposition DISP --reviewer WHO [--reason TEXT] [--notes TEXT] [--segment SEG] [--stage STG] [--listing-from YYYY-MM-DD] [--listing-to YYYY-MM-DD] [--revision-mode latest\|as_originally_observed] [--as-of-utc ISO8601] [--ipos-path PATH] [--idempotency-key KEY] [--dry-run] [--db PATH] [--config-dir PATH] [--json] [--plain]` | Validates disposition/reason rules, redacts untrusted text, verifies existing ledger integrity and target experiment existence, checks idempotency, and appends an immutable disposition + audit event (unless `--dry-run`). |

### Exit Codes

| Command | Exit `0` | Exit `2` (`EXIT_NOT_AVAILABLE`) | Exit `1` (`EXIT_ERROR`) |
|---|---|---|---|
| `monitor review` | Review computed (`insufficient_evidence` without `--strict`, or `reviewable`) | Missing ledger (`exists: false`), or `--strict` when `review_state != "reviewable"` | Corrupt DB / integrity check failed, symlinked DB, uninitialized DB, missing target `--experiment-id`, invalid args, or `--out` guard violation |
| `monitor disposition list` | Integrity verified and target experiment (if specified) exists | Missing or uninitialized ledger (`missing_research_ledger`, `uninitialized_research_ledger`) | Integrity verification failed, symlinked DB, or missing target `--experiment-id` |
| `monitor disposition record` | Disposition recorded, `idempotent_replay`, or `--dry-run` preview (`dry_run_valid` / `idempotent_replay_preview`) | Missing, symlinked, or uninitialized ledger (`status == "unavailable"`) | Validation error, missing required `--reason`, unknown `--experiment-id`, corrupt DB, or `GovernanceIdempotencyConflictError` |
| `monitor verify` | Ledger, outcome, cross-table, and governance integrity checks all pass | *(Not used; preserved per Task 08D)* | Missing ledger (`errors: ["research_ledger_missing"]`) or any integrity/checksum failure |

---

## 3. Contracts and Semantics

### Checkpoint Review (`08e-prospective-governance-v1`)

Validated by `validate_checkpoint_review_contract()`:
- **Top-level identity & time fields:** `contract_version`, `report_version`, `generated_at_utc`, `checkpoint_time_utc`, `as_of_utc`, `as_of_mode`, `outcome_revision_mode`, `exists`, `integrity_verified`, `experiment_found`, `report_status`, `review_state`, `checkpoint_digest`.
- **Three distinct review states (`REVIEW_STATES`):**
  1. `unavailable`: Missing research ledger, uninitialized v2 schema, failed integrity check, or requested `experiment_id` not found.
  2. `insufficient_evidence`: Valid intact ledger whose cohort is empty or has no cell meeting the descriptive floor (`MIN_DESCRIPTIVE_SAMPLE = 15`). `cohort_claim_statement` states explicitly that empty or incomplete cohorts cannot support model-performance claims or production promotion.
  3. `reviewable`: At least one non-reused cell meets the descriptive floor; still sets `evidence_sufficient_for_performance_claims: false` and `promotion_decision: "none"`.
- **Evidence reason codes:** Emits deterministic `available_evidence` and `missing_evidence` lists (e.g., `missing_research_ledger`, `empty_cohort`, `no_completed_evaluation_pairs`, `below_descriptive_sample_floor`, `below_ci_sample_floor`, `below_protocol_operational_sample`, `confirmatory_horizon_not_reached`, `missing_baseline_history_comparator`, `causal_baseline_history_hash_verified`).
- **Comparator & hash preservation:** Preserves per-experiment `source_hashes` (bundle/dataset SHA-256 hashes, schema/config/calibration/policy hashes, `source_fingerprint`) and `baseline_history_status` (for example, `unavailable_without_baseline_history` is never silently inferred when historical records are absent).
- **Governance invariants:** `governance` object fixes `governance_only: true`, `promotion_decision: "none"`, `experiment_activation_performed: false`, `model_weights_modified: false`, `live_collection_performed: false`, `network_calls: 0`, `read_only: true`.

### Dispositions and Input Validation

Allowed `GOVERNANCE_DISPOSITIONS`:
- `accepted_for_continued_observation`
- `blocked_pending_evidence`
- `rejected` (**requires documented `--reason`**, `len(reason.strip()) >= 3`)
- `override_for_continued_observation` (**requires documented `--reason`**, `len(reason.strip()) >= 3`)

All dispositions require a non-empty `reviewer` identity. Untrusted strings (`reviewer`, `reason`, `notes`, plus serialized diagnostics) are scrubbed with `redact_diagnostic()` / `redact_mapping()` before computing `payload_fingerprint`, storing in SQLite, or emitting JSON/CLI text. Configured secrets (`ntfy_topic`, Telegram bot tokens, Bearer tokens, URL query tokens) and user-home directory paths are stripped.

---

## 4. Storage Behavior, Additive Schema, and Idempotency

### Storage Non-Initialization Guarantee
- Read paths (`build_checkpoint_review()`, `list_dispositions_readonly()`) use `OC._open_readonly_conn()` (`?mode=ro` / `?mode=ro&immutable=1`, symlink guard, `PRAGMA query_only=ON`).
- Write path (`record_governance_disposition()`) performs read-only preflight checks first (`path.is_symlink()`, `not path.exists()`, `FL._current_schema_version(ro_conn) < 2`, `verify_monitoring_integrity`, experiment lookup) and uses `FL._run_write_tx(..., apply_migrations=False)` only when an intact v2 ledger already exists.

### Additive Versioned Schema (`GOVERNANCE_SCHEMA_VERSION = 1`)
Initialized lazily inside `_ensure_governance_tables()` only on the first disposition commit against an existing intact v2 ledger (leaving pre-existing Task 08A–08D databases untouched during reads and legacy-compatible during verification):
- `governance_migrations` (`version INTEGER PRIMARY KEY`, `applied_at_utc`, `description`)
- `governance_dispositions` (append-only; `UNIQUE (experiment_id, disposition_seq)`, `UNIQUE (experiment_id, idempotency_key)`, `FOREIGN KEY (experiment_id) REFERENCES prospective_experiments(experiment_id)`, full JSON payload + SHA-256 `record_checksum`)
- `governance_audit_events` (append-only `GOVERNANCE_DISPOSITION_RECORDED` event log with SHA-256 `event_checksum`)
- SQLite `BEFORE UPDATE` and `BEFORE DELETE` triggers (`RAISE(ABORT, '<table> is immutable')`) protect both `governance_dispositions` and `governance_audit_events`.
- `_verify_governance_tables_only_on_conn()` verifies trigger existence/body, contiguous per-experiment `disposition_seq` (`1..N`), column-payload parity, `promotion_decision == "none"`, and SHA-256 checksums for every row.

### Idempotency Rules
- **Implicit key:** When `--idempotency-key` is omitted, `idempotency_key` defaults to `payload_fingerprint` (SHA-256 over canonicalized `experiment_id`, `disposition`, redacted `reviewer`/`reason`/`notes`, `checkpoint_digest`, `as_of_utc`, `outcome_revision_mode`, and `filters`). Re-running the exact command returns `idempotent_replay: true`, `recorded: false`, `mutated: false`, and the existing `disposition_record`.
- **Explicit key:** Supplying `--idempotency-key KEY` enforces `(experiment_id, idempotency_key)` uniqueness. Re-submitting with matching `payload_fingerprint` yields an idempotent replay; reusing `KEY` with different `disposition`, `reviewer`, `reason`, `notes`, or checkpoint state raises `GovernanceIdempotencyConflictError` (CLI exit `1`).

---

## 5. Limitations

1. **No genuine prospective data exists:** Live collection, genuine experiment activation, 7-day operational soak, and live outcome reconciliation remain inactive (`storage_initialized: false`). All non-empty outputs in verification come from isolated synthetic test ledgers.
2. **Governance is not promotion or activation:** Recording `accepted_for_continued_observation` or `override_for_continued_observation` documents operator review of a monitoring checkpoint only; formal release promotion requires complete pre-registered confirmatory evidence outside Task 08E.
3. **Local privilege boundary:** SQLite triggers and SHA-256 checksums detect accidental corruption and row/trigger tampering when checked by `verify_monitoring_integrity()`, but assume a non-adversarial host OS without an external witness if a local privileged user rewrites rows, triggers, and checksums together.

---

## 6. Verification Results (Observed After Final Code Edit)

| Check / Command | Observed Result |
|---|---|
| `env -u TERM .venv/bin/python -m pytest -v tests/test_task08e.py --tb=short` | **3 passed** in `6.39s` (isolated missing/v1 storage, empty cohort, missing baseline history, deterministic review, dispositions, idempotency/conflicts, redaction, non-activation/non-promotion, backup/restore, tampering, CLI `--out` `0o600` & exit codes) |
| `env -u TERM .venv/bin/python -m pytest -q --tb=short` | **861 passed** in `792.72s` (`0:13:12`) — zero failures, zero skips across the repository |
| `node --test gui/server/index.test.mjs && npm --prefix gui run build` | **4/4** GUI server tests passed (`459.97ms`); `tsc --noEmit && vite build` passed (`167ms`, 31 modules) |
| `env -u TERM .venv/bin/ipo research monitor review --json` | **Exit `2`**, `exists: false`, `review_state: "unavailable"`, `promotion_decision: "none"`, `missing_evidence: ["missing_research_ledger", "no_completed_evaluation_pairs"]` |
| `env -u TERM .venv/bin/ipo research monitor disposition list --json` | **Exit `2`**, `exists: false`, `status: "unavailable"`, `reason_codes: ["missing_research_ledger"]`, `count: 0` |
| `env -u TERM .venv/bin/ipo research monitor disposition record --experiment-id missing --disposition blocked_pending_evidence --reviewer op --json` | **Exit `2`**, `exists: false`, `mutated: false`, `recorded: false`, `status: "unavailable"`, `reason_codes: ["missing_research_ledger"]` |
| `env -u TERM .venv/bin/ipo research monitor verify --json` | **Exit `1`**, `exists: false`, `verified: false`, `errors: ["research_ledger_missing"]` |
| `env -u TERM .venv/bin/ipo research storage inspect --json` | **Exit `0`**, `storage_initialized: false`, `research_ledger.sqlite` absent (`exists: false`), `state.sqlite` untouched (`0o644`, `968` snapshots) |
| Protected artifacts `sha256sum` | All 4 hashes verified unchanged (`models/bundle.joblib`, `data/processed/ipos.audited-v2.parquet`, `~/.config/ipo-radar/experiments/task07d/research_bundle/research_bundle.joblib`, `bundle_manifest.json`) |
