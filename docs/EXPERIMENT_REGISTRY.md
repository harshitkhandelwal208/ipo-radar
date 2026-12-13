# Prospective Experiment Registry (`EXPERIMENT_REGISTRY.md`)

The Experiment Registry provides versioned, cryptographic protocol locking for every prospective shadow evaluation run in IPO Radar. Implementation spans pure protocol definitions in [`src/ipo_radar/model/prospective.py`](../src/ipo_radar/model/prospective.py) and atomic SQLite persistence in [`src/ipo_radar/live/forecast_ledger.py`](../src/ipo_radar/live/forecast_ledger.py).

---

## 1. Registered Experiment Record Fields (`ProspectiveExperiment`)

Every row in `prospective_experiments` records the complete immutable experiment specification alongside operational status:

| Category | Fields |
|---|---|
| **Identity & Metadata** | `experiment_id`, `name`, `protocol_version` (`08a-prospective-protocol-v1`), `status`, `created_at_utc`, `activated_at_utc` |
| **Model & Artifact Hashes** | `bundle_version`, `bundle_sha256`, `dataset_sha256`, `source_fingerprint` |
| **Feature & Config Hashes** | `feature_schema_version`, `feature_registry_hash`, `preprocessing_config_hash`, `calibration_config_hash`, `ordered_feature_schema_hash` |
| **Policy Versions** | `baseline_policy_version` (`causal-b1-b2-lt-cutoff-v2`), `fallback_policy_version` (`07d.1-independent-fallback-v1`) |
| **Design & Statistics** | `primary_segment`, `primary_stage`, `planned_review_date`, `planned_sample_reviews`, `min_eligible_sample_size` (`>= 50`), `secondary_hypotheses`, `acceptance_criteria`, `power_analysis` |
| **Tamper Seal** | `protocol_checksum` (SHA-256 over `_protocol_immutable_payload`, excluding operational `status` and `activated_at_utc`) |

---

## 2. Seven-State Lifecycle & Allowed Transitions

Experiments always register in **`DRAFT`** (attempting to register in `ACTIVE` or any non-`DRAFT` status raises `ExperimentError`).

```
  DRAFT ──────► FROZEN ──────► ACTIVE ◄─────► PAUSED
    │             │  ▲            │              │
    │             │  └────────────┼────(resume)──┘
    │             ▼               ▼              ▼
    ├────────► ARCHIVED ◄──── COMPLETED ◄────────┘
    │                             │
    └───────► INVALIDATED ────────┴──► ARCHIVED
```

Explicit transition matrix enforced by `validate_status_transition()` (`ALLOWED_STATUS_TRANSITIONS`):

| Current Status | Allowed Next States |
|---|---|
| `DRAFT` | `FROZEN`, `INVALIDATED`, `ARCHIVED` |
| `FROZEN` | `ACTIVE`, `PAUSED`, `INVALIDATED`, `ARCHIVED` |
| `ACTIVE` | `PAUSED`, `COMPLETED`, `INVALIDATED` |
| `PAUSED` | `ACTIVE`, `COMPLETED`, `INVALIDATED`, `ARCHIVED` |
| `COMPLETED` | `ARCHIVED`, `INVALIDATED` |
| `INVALIDATED` | `ARCHIVED` |
| `ARCHIVED` | *(terminal — none)* |

All transitions append an immutable event (`EXPERIMENT_<TARGET_STATUS>`) to `ledger_audit_events`. Setting `ACTIVE` stamps `activated_at_utc` once; it does **not** alter `protocol_checksum`.

---

## 3. Frozen Protocol Immutability

- Protocol fields (`bundle_version`, `bundle_sha256`, `dataset_sha256`, feature/preprocessing/calibration hashes, baseline/fallback policy versions, source fingerprint, hypotheses, acceptance criteria, power analysis, review dates) may be updated **only** while `status == "DRAFT"` via `update_experiment_protocol()`.
- Once transitioned to `FROZEN` (or any downstream state), calling `update_experiment_protocol()` raises `ExperimentFrozenError`.
- Material changes (e.g., new model weights, updated calibration threshold, or changed feature set) **must** create a new `experiment_id` so old and new hypotheses never commingle inside the same sample denominator.
- **No automatic activation:** Neither CLI commands, test suites, nor bundle packaging ever promote an experiment to `ACTIVE` automatically.
- **Persistence-layer `ACTIVE` enforcement:** `ProspectiveLedgerStore.record_shadow_prediction()` and `record_eligibility_event()` strictly require `status == "ACTIVE"`, non-null `activated_at_utc`, `predicted_at_utc >= activated_at_utc`, frozen protocol match, and matching bundle/schema/calibration fingerprints. Predictions for `DRAFT`, `FROZEN`, `PAUSED`, `COMPLETED`, `INVALIDATED`, or `ARCHIVED` experiments are rejected while read-only queries remain available.

---

## 4. Multi-Experiment Isolation

Multiple registered experiments can track identical `(canonical_ipo_id, market_segment, requested_stage)` tuples independently without cross-contamination:
- `prospective_forecast_ledger` enforces uniqueness on `(experiment_id, canonical_ipo_id, market_segment, requested_stage)`.
- `forecast_eligibility_ledger` uses `PRIMARY KEY (experiment_id, canonical_ipo_id, market_segment, requested_stage)`.
- `validate_experiment(experiment_id, bundle_dir=...)` cross-checks a target `ResearchCandidateBundle` against the experiment's stored `bundle_version`, `bundle_sha256`, `feature_schema_version`, `ordered_feature_schema_hash`, `calibration_config_hash`, and `source_fingerprint` before inference or recording.

---

## 5. Private Research CLI Reference (Offline & Read-Only)

All commands live under `ipo research` ([`src/ipo_radar/cli/commands/research.py`](../src/ipo_radar/cli/commands/research.py)) and never perform network calls, send alerts, train models, or activate experiments. Bare `ipo research` preserves legacy `RESEARCH.md` execution.

| Command | Description |
|---|---|
| `ipo research experiments list [--db PATH] [--json]` | List registered experiments and statuses |
| `ipo research experiments show <EXPERIMENT_ID> [--db PATH] [--json]` | Inspect complete JSON/text protocol specification |
| `ipo research experiments validate <EXPERIMENT_ID> [--bundle-dir DIR] [--db PATH] [--json]` | Verify `protocol_checksum`, sample floor, and optional bundle match |
| `ipo research readiness [--db PATH] [--bundle-dir DIR] [--json]` | 19-check offline readiness report distinguishing simulation, registration, shadow logging, live collection, and soak |
| `ipo research demo [--json]` | Self-contained synthetic lifecycle + shadow ledger + backup demo in an isolated `TemporaryDirectory` |
| `ipo research scheduler status\|plan [--json]` | Read-only market calendar, lease, and schedule plan inspection |
| `ipo research scheduler simulate\|verify [--days 10] [--json]` | Accelerated synthetic market simulation in an isolated `TemporaryDirectory` |
| `ipo research collection health --offline --json` | Offline collection orchestrator configuration, rate limits, and snapshot DB health |
| `ipo research shadow status\|verify [--json]` | Read-only shadow pipeline status, isolation, and bundle/ledger verification |
