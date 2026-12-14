# Task 08D Handoff — Prospective Model Performance Monitoring

**Date:** 2026-12-14  
**Monitoring Version:** `08d-prospective-monitoring-v1`  
**Task Scope:** Read-only monitoring and aggregate-only reporting layer over the prospective experiment registry, immutable shadow forecast ledger, and immutable listing outcome ledger; pure statistical evaluation & minimum-sample guards; reproducible `as_of_utc` and outcome-revision reporting; private `ipo research monitor` CLI; deterministic synthetic test suite; and documentation.  
**Genuine Prospective Cohort Status:** **Empty (`genuine_prospective_records_present: false`, `research_ledger.exists: false`, `live_collection_started: false`).** Zero genuine prospective forecasts or outcomes exist; zero live collection, experiment activations, or promotion decisions were performed.

---

## 1. Architecture & Implementation Summary

- **Pure Statistical & Metric Engine ([`src/ipo_radar/model/prospective_metrics.py`](../../src/ipo_radar/model/prospective_metrics.py)):**
  - Keeps `ipo_radar.model` strictly free of `sqlite3`, `ipo_radar.live`, `ipo_radar.alerts`, or network calls (`test_model_package_never_imports_live_or_alert_state` verified).
  - Implements `evaluate_point_predictions()`, `evaluate_intervals()`, `evaluate_probabilities()`, `summarize_sample_maturity()`, and `sanitize_json_numbers()`.
  - Enforces explicit minimum-sample thresholds: `MIN_DESCRIPTIVE_SAMPLE = 15`, `MIN_CAL_SLOPE_SAMPLE = 20`, `MIN_CI_ROWS = 30`, `MIN_CI_WEEKS = 10`, `MIN_PROTOCOL_SAMPLE = 50`, `MIN_PROTOCOL_WEEKS = 20`. Returns `insufficient_evidence` (`null` metrics) instead of unstable statistics when sample floors are unmet.
  - Computes listing-week block-bootstrap 95% confidence intervals (`n_boot = 2000`, `seed = 11`) for MAE, signed bias, paired MAE difference vs preregistered `B1`/`B2` baseline, interval width, Winkler interval score, Brier score, log loss, and paired differentials, plus Wilson 95% intervals for coverage, directional accuracy, and observed positive rate.
- **Read-Only Monitoring & Snapshot Joiner ([`src/ipo_radar/live/monitoring.py`](../../src/ipo_radar/live/monitoring.py)):**
  - Opens existing SQLite databases strictly via `OC._open_readonly_conn()` (`PRAGMA query_only=ON`, `?mode=ro` / `?mode=ro&immutable=1`, symlink guard) — never creates or mutates `research_ledger.sqlite` and performs zero network calls.
  - Implements `verify_monitoring_integrity()`, `build_monitoring_status()`, and `build_monitoring_report()`.
  - Verifies structural `PRAGMA integrity_check`, SHA-256 checksums, column-payload parity, eligibility-forecast parity, link foreign checksums/revisions, and `pre_listing` reuse parity before emitting metrics.
  - Joins forecasts to outcomes strictly through `prediction_outcome_links`, preserving full non-reused experiment denominators (`eligible_windows`, `direct_model_forecasts`, `baseline_fallbacks`, `generated_forecasts`, `missed_windows`, `abstentions`, `pending_outcomes`, `quarantined_outcomes`, `unavailable_or_cancelled_outcomes`, `verified_outcomes_unlinked`, `linked_ineligible_pairs`, `completed_evaluation_pairs`).
  - Excludes reused `pre_listing` echoes (`counts_toward_universe = 0`) from independent denominators and sample counts while auditing parity separately.
  - Supports reproducible `as_of_utc` snapshots, `latest` vs `as_originally_observed` outcome revisions, `experiment_id`, `segment`, `stage`, and listing-date range filters, plus hash-verified causal comparator reconstruction (`baseline_history_hash`).
  - Redacts all outputs via `redact_mapping()` and `sanitize_json_numbers()` so zero private IPO IDs, company names, symbols, ISINs, or local home paths appear.
- **Private Research CLI ([`src/ipo_radar/cli/commands/monitor.py`](../../src/ipo_radar/cli/commands/monitor.py), [`src/ipo_radar/cli/commands/research.py`](../../src/ipo_radar/cli/commands/research.py)):**
  - Registers `ipo research monitor status`, `ipo research monitor report`, and `ipo research monitor verify` with `--json`, `--plain`, `--db`, `--config-dir`, filter flags, and `O_CREAT | O_EXCL` `0o600` `--out` export guards.

---

## 2. Files Added & Modified

| Path | Change | Purpose |
|---|---|---|
| `src/ipo_radar/model/prospective_metrics.py` | Added | Pure point, interval, probability, uncertainty, and minimum-sample metric functions |
| `src/ipo_radar/live/monitoring.py` | Added | Read-only monitoring integrity verification, snapshot joining, denominator accounting, and aggregate reporting |
| `src/ipo_radar/cli/commands/monitor.py` | Added | Private offline `ipo research monitor status|report|verify` CLI commands |
| `src/ipo_radar/cli/commands/research.py` | Modified | Registered `monitor_app` under `ipo research monitor` |
| `tests/test_task08d.py` | Added | Deterministic synthetic regression tests for Task 08D |
| `docs/PROSPECTIVE_MONITORING.md` | Added | CLI reference, denominators, metric definitions, minimum-sample rules, privacy, limitations, and synthetic examples |
| `docs/handoffs/TASK_08D.md` | Added | Task 08D verification report and Task 08E readiness assessment |

---

## 3. Verification Results (Executed After Final Code Edit)

| Check / Command | Observed Result | Notes |
|---|---|---|
| Focused Task 08D + Model/Outcome Suites (`env -u TERM .venv/bin/python -m pytest -v tests/test_task08d.py tests/test_model_features.py tests/test_outcome_cli.py tests/test_task08c.py --tb=short`) | **48 passed** (`13.91s`) | Covers empty cohorts, missing forecasts, missed/late windows, abstentions, B2 fallback + independent CQR, reused `pre_listing` exclusion & parity, `latest` vs `as_originally_observed` revisions, `as_of_utc` reproducibility, `n=6`/`16`/`32` min-sample tiers, checksum tampering, CLI `--out` `0o600` guards, zero network/writes, and `model/` purity |
| Full Python Suite (`env -u TERM .venv/bin/python -m pytest -q --tb=short`) | **858 passed** (`765.85s`, `0:12:45`) | Zero failures, zero skips across the entire repository suite |
| GUI Server Tests (`node --test gui/server/index.test.mjs`) | **4/4 passed** (`368.61ms`) | Production GUI API contracts and GMP stripping verified intact |
| GUI Production Build (`npm --prefix gui run build`) | **Passed** (`180ms`) | `tsc --noEmit && vite build` transformed 31 modules cleanly |
| `ipo research monitor status --json` | **Passed** (exit `0`, `network_calls: 0`) | `exists: false`, `status: "empty_cohort"`, `cohort_empty: true`, `insufficient_for_evaluation: true`, `genuine_prospective_records_present: false`, `promotion_decision: "none"` |
| `ipo research monitor report --json` | **Passed** (exit `0`, `network_calls: 0`) | `exists: false`, `status: "empty_cohort"`, `cohort_empty: true`, `insufficient_for_evaluation: true`, `eligible_windows: 0`, `completed_evaluation_pairs: 0` |
| `ipo research monitor verify --json` | **Expected exit `1`** (`network_calls: 0`) | `exists: false`, `verified: false`, `errors: ["research_ledger_missing"]` (genuine storage untouched) |
| `ipo research storage inspect --json` | **Verified untouched** | `storage_initialized: false`, `research_ledger.sqlite` absent, `state.sqlite` untouched at `0o644` with `968` snapshots |
| Hygiene Checks (`git diff --check` & doc home-directory prefix scan) | **Passed** | Clean whitespace diff; zero private home paths in Task 08D docs |

### Protected & Research Artifact Checksums (`sha256sum`, Verified Unchanged)

| Artifact | Verified SHA-256 | Status |
|---|---|---|
| Production bundle (`models/bundle.joblib`) | `eae5ac9a311c458200041c50577425530035f9b0ec5d58dd2f40d549d9dff190` | **Unchanged** |
| Audited dataset (`data/processed/ipos.audited-v2.parquet`) | `9b319ffcd14c80ccc93b6903f5765f432bc0f545e13f0f0c4a2c02b8b64eeacb` | **Unchanged** |
| Rebuilt 07D.1 research bundle (`~/.config/ipo-radar/experiments/task07d/research_bundle/research_bundle.joblib`) | `c1af636ea4de11838c3716c5e072e8de9d23d883262f541786dec2b98ffaa740` | **Unchanged** |
| Rebuilt 07D.1 manifest (`~/.config/ipo-radar/experiments/task07d/research_bundle/bundle_manifest.json`) | `ad27870af031c8b09ee288fbdab60256aa65491bb2820df726c87ca9d9f0cfec` | **Unchanged** |

---

## 4. Remaining Limitations

1. **No genuine prospective evidence yet:** Live collection, genuine experiment activation, seven-day operational soak, and live outcome reconciliation remain inactive (`genuine_prospective_records_present: false`). All monitoring outputs verified in Task 08D come from empty-storage reads or isolated synthetic test fixtures.
2. **Local SQLite trust boundary:** SHA-256 checksums catch accidental corruption and mismatched edits, not a privileged local operator rewriting SQLite rows and recomputing matching hashes without an external append-only witness.
3. **Historical comparator availability:** Point baseline comparisons (`B1`/`B2`) always use `baseline_pred` stored on `ProspectiveForecastRecord`, whereas causal interval (`[q10, q90]`) and probability (historical prevalence) comparator differentials depend on matching `baseline_history_hash` against `config.IPOS_PARQUET` (or supplied history) plus visible outcomes; otherwise monitoring reports `unavailable_without_baseline_history` cleanly.

---

## 5. Task 08E Readiness

**Status: READY FOR TASK 08E (Governance, Review Checkpoints, Promotion Gate Evaluation & Reporting Policy) on engineering grounds; genuine statistical evaluation remains blocked on live data accumulation.**

Task 08D's read-only monitoring layer, denominator preservation, minimum-sample guards, independent interval/probability evaluation, `as_of_utc` reproducibility, revision-mode handling, and tamper detection are complete and verified. Task 08E can build formal checkpoint decision gates and operator review workflows on top of `monitoring.build_monitoring_report()`, while keeping production serving disabled until genuine authorized prospective cohorts reach the pre-registered sample and power horizons (`>= 50` operational gate, `>= 166` `IN_MAIN` `close` confirmatory target).
