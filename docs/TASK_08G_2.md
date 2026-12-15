# Task 08G.2 — Provider Resilience, NSE-First Architecture Audit, and Live Activation Check

## 1. Objective & Outcome

Task `08G.2` audited provider feature dependencies, exchange coverage differences, official alternative sources, and semantic equivalence across `NSE`, `Chittorgarh`, `BSE`, and statutory sources, implemented an offline read-only provider capability analyzer (`ipo research providers capabilities --json`), simulated 24 outage/failure scenarios cleanly offline, and evaluated activation eligibility under Task `08G` strict readiness rules.

- **Latest Live Verification (`2026-12-14T06:16:56Z` / `11:46:56 IST`):**
  - `nse`: `healthy` (`12` rows: `4` active `IN_MAIN`, `2` upcoming, `6` closed; active observations at `2026-12-14T06:14:38Z` / `11:44:38 IST`, age `138.19s`).
  - `chittorgarh`: `stale_data` (`34` rows: `5` active, `13` upcoming, `16` closed; all `5` active IPOs stuck at `2026-12-11T11:37:00Z` / `17:07:00 IST`, age `239,996.19s` / `66.67h`).
  - `market_indices`: `fresh` (`NIFTY50` `5,439` rows, `INDIAVIX` `4,204` rows, `0` missing sessions through `2026-12-11`).
- **Activation Gate Decision:** Because `chittorgarh` remains `stale_data` (`insufficient_provider_verification_evidence`), strict activation of `EXP_08B2_PRIMARY` remains cleanly **blocked** (`READINESS_EXIT=2`). No experiment was registered, no scheduler polling started, no soak was started, and no freshness gates were relaxed.

## 2. Implemented Capabilities

- Added `src/ipo_radar/live/provider_resilience.py` with:
  - Seven explicit provider states: `HEALTHY`, `STALE`, `UNAVAILABLE`, `PARTIAL`, `SCHEMA_INCOMPATIBLE`, `NO_ACTIVE_ISSUES`, `UNKNOWN`.
  - Four operational modes: `MODE_A_FULL_COVERAGE`, `MODE_B_REDUCED_COVERAGE`, `MODE_C_OBSERVATION_ONLY`, `MODE_D_ABSTENTION`.
  - Read-only `evaluate_provider_capabilities()` auditing per-IPO provider coverage, `07d.1-research-v1` feature dependencies, semantic equivalence checks, explicit abstention reason codes, and historical/training dependency ratios (`numerator` / `denominator`).
  - Strict separation between live eligibility (`current_policy_eligibility.applies_to_live_operation = true`) and hypothetical non-operational analyses (`hypothetical_eligibility.applies_to_live_operation = false`, `requires_new_experiment = true`).
- Added CLI subcommand `ipo research providers capabilities` (`--json`, `--config-dir`, `--live-cache-dir`, `--state-db`, `--indices-parquet`, `--bundle-dir`) in `src/ipo_radar/cli/commands/research.py` with `read_only=true`, `mutated=false`, `network_calls=0`, `experiment_activated=false`, `prediction_emitted=false`.
- Added 25 isolated regression tests in `tests/test_task08g_2.py` covering all 24 failure/outage/equivalence scenarios plus strict CLI storage immutability and zero network invocation.

## 3. Associated Reports & ADRs

- Feature-by-feature dependency matrix (`83` frozen features): `docs/FEATURE_SOURCE_MATRIX.md`
- Coverage discrepancy & alias audit (`NSE 4` vs `CG 5`): `docs/PROVIDER_COVERAGE_AUDIT.md`
- Official alternative source & licensing audit: `docs/ALTERNATIVE_DATA_SOURCES.md`
- NSE vs Chittorgarh semantic equivalence & anchor denominator proof: `docs/SOURCE_EQUIVALENCE_REPORT.md`
- Architecture Decision Record (Options 1–4): `docs/ADR_PROVIDER_RESILIENCE.md`
- Execution & evidence handoff: `docs/handoffs/TASK_08G_2.md`
