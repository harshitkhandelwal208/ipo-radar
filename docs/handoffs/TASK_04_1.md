# Task 04.1 Handoff — Remediation and Handoff Verification

Completed `2026-12-12` on top of commit `5ee4fa1ab4e708009a694064cce50fa9d50b1679` (`HEAD`).

## 1. Objective

Remediate integration gaps identified after Tasks 01–04:
1. Reconcile the discrepancy between `data/processed/ipos.parquet` (`4,933` rows, `3,958` non-null opening labels, `389` exact zeros, 4 retired `gmp_*` columns) and the Task 04 audit (`3,569` clean opening labels), generate a versioned audited training dataset while preserving the original privately, preserve verified flat zero returns without blind zero-blanking, record hashes and audit-policy versions, enforce consistent validated inputs across local training, evaluation, hyperparameter search, and Kaggle training without hardcoded counts, and add regression tests.
2. Fix `src/ipo_radar/live/merge.py` so two-provider failures record both failures in `live_snapshot_coverage` before raising `SourceError` (or returning stale fallback), preserve original errors and valid cached data, prevent coverage recording errors from hiding provider failures, and test total/partial/repeated failures and recovery.
3. Verify snapshot database migration and backup restore, verify collection commands and documentation, provide an offline dry-run readiness check, and document how authorized prospective collection starts without fabricating live observations.
4. Reconstruct `docs/handoffs/TASK_01.md` through `TASK_04.md` from actual Git history and repository evidence, and produce `docs/handoffs/TASK_04_1.md`.
5. Run full final verification without training production models, uploading to Kaggle, publishing the repo, or starting Task 05.

## 2. Implementation Summary

### A. Training Data Integrity
- **Root-cause reconciliation:** `data/processed/ipos.parquet` was still the unmodified `2026-10-15` pre-zero-fix table (`SHA-256: 2b9d0fd03d443ee082a1ad937ed5fb15b9b7a6a3d0cf935544821a114cfca1ab`, `4,933` rows, `3,958` non-null `list_open_gain_pct`, `389` exact zeros, `65` columns including 4 retired `gmp_*` columns). Task 04 audited it in memory to produce `docs/LABEL_AUDIT.md` (`3,569` clean labels, `0` verified flat due to missing raw archives), but never materialized an audited training Parquet or wired training/search/Kaggle consumers to validate audit policy and GMP removal.
- **Private preservation:** Backed up original `data/processed/ipos.parquet` and `COVERAGE.md` outside Git under `$IPO_RADAR_CONFIG/backups/` (`ipos.pre-task04_1.20261212T073201Z.parquet`, mode `0600`, SHA-256 `2b9d0fd03d443ee082a1ad937ed5fb15b9b7a6a3d0cf935544821a114cfca1ab`).
- **Audited dataset materialization & zero-policy refinement:**
  - Updated `_classify_existing_zero_row` in `src/ipo_radar/data/label_audit.py` so degenerate all-zero bars with `list_close_gain_pct = NaN` (`IN_SME:44`, `IN_SME:442`) are classified as `placeholder_zero` (`218` placeholder zeros, `171` unresolved zeros where raw historical archives are absent locally, `3,569` clean opening labels).
  - Added `AUDIT_POLICY_VERSION = "task04.1-v2"`, `DATASET_SCHEMA_VERSION = 2`, `AUDITED_IPOS_FILENAME = "ipos.audited-v2.parquet"`, `write_audited_training_parquet`, `materialize_audited_dataset`, and `--materialize` CLI support in `label_audit.py` (also integrated into `data/build.py:build_all`).
  - Verified genuine flat returns (`open_label_status == "verified_flat"`) are preserved as `0.0%` in `india.py`, `build.py`, `write_audited_training_parquet`, and `materialize_audited_dataset` (never blindly replaced with `NaN`).
  - Materialized `data/processed/ipos.audited-v2.parquet` (`v2-cf5d68dc`, SHA-256 `9b319ffcd14c80ccc93b6903f5765f432bc0f545e13f0f0c4a2c02b8b64eeacb`, `data_hash=cf5d68dc`, 61 GMP-free columns, embedded Arrow schema metadata + `data/processed/dataset_manifest.json` + `label_quarantine.parquet` + `label_audit.json` + `COVERAGE.md`), updated `docs/LABEL_AUDIT.md`, and pointed `config.IPOS_PARQUET` to `PROCESSED / "ipos.audited-v2.parquet"`.
- **Consistent validation & rejection (zero hardcoded counts):**
  - Added `TrainingInputError`, `validate_training_frame`, `validate_training_parquet`, and `load_training_parquet` in `label_audit.py` enforcing GMP column absence, schema v2, `AUDIT_POLICY_VERSION`, Arrow/manifest SHA-256 and `data_hash` consistency, and non-inclusion of disputed/placeholder/unresolved/invalid-denominator labels.
  - Wired across `model/train.py`, `model/evaluate.py`, `model/tune.py`, `model/search.py`, `model/experiments.py`, `model/release.py`, `model/kaggle.py`, `model/kaggle_job.py` (`KERNEL_TEMPLATE` now validates via `load_training_parquet` instead of silently dropping `"gmp"` columns), `cli/backend.py`, and `cli/commands/ops.py`.
  - Updated `tests/model_helpers.py` (`make_ipos`, `write_inputs`) to emit GMP-free audited v2 test Parquets.

### B. Snapshot Coverage Integrity
- Updated `src/ipo_radar/live/merge.py`:
  - Added monotonic `_next_fetch_id` (`_FETCH_SEQ`) so repeated fetches/failures within the same microsecond or under a frozen clock receive distinct `fetch_id`s.
  - Added `_record_coverage_safely` wrapping `snapshots.record_fetch_coverage` so coverage storage exceptions are logged and attached as exception notes without hiding the original provider `SourceError`.
  - Updated `_run_timed` and `fetch_state` / `fetch_all` so when both `nse` and `chittorgarh` fail, both provider failure rows (`status="failed"`) are recorded in `live_snapshot_coverage` **before** returning stale fallback or raising `SourceError` (preserving original error message and `__cause__`, and keeping valid cached `merged.json` untouched).
- Added outage/recovery/cache/error-isolation regression tests in `tests/test_live_merge.py`.

### C. Collection Readiness
- Verified existing pre-Task-01 v1 SQLite backup (`state.sqlite.pre-task01.20261212T060412Z.bak`, `PRAGMA integrity_check == ok`, SHA-256 `9b4bccdf...`, 968 rows), verified restore + idempotent `v1 -> v2 -> v2` migration in a temp database, and migrated live `$IPO_RADAR_CONFIG/state.sqlite` to `schema_version = 2` (`968` rows preserved with `timestamp_provenance = 'legacy_unknown'`, `0` fabricated coverage rows).
- Added offline `snapshots.check_collection_readiness` and CLI `python -m ipo_radar.live.snapshots --check-readiness [--json]` plus regression test in `tests/test_live_snapshots.py`.
- Verified collection CLI commands (`ipo fetch --help`, `ipo alerts status`, `ipo alerts run-once --help`) and documented dry-run readiness and prospective collection startup in `docs/SNAPSHOT_COLLECTION.md` and `docs/COVERAGE_LEDGER.md`.

### D. Handoff Documentation
- Created `docs/handoffs/TASK_01.md`, `TASK_02.md`, `TASK_03.md`, `TASK_04.md` (reconstructed from Git history and repository evidence, explicitly marking unverifiable items) and `TASK_04_1.md`.

## 3. Relevant Commit References

- **Starting commit:** `5ee4fa1ab4e708009a694064cce50fa9d50b1679` (`5ee4fa1`, Complete Task 04: audit training labels, exchange selection, and quarantine)
- **Prior baseline commits:** `d0bfa5f`, `58c4c4d`, `338d68d`, `519cf20`
- **Task 04.1 changes:** Present in current working tree (uncommitted).

## 4. Files Changed

### Task 04.1 files modified/added:
- Source: `src/ipo_radar/config.py`, `src/ipo_radar/data/label_audit.py`, `src/ipo_radar/data/build.py`, `src/ipo_radar/live/merge.py`, `src/ipo_radar/live/snapshots.py`, `src/ipo_radar/model/{train,evaluate,tune,search,experiments,release,kaggle,kaggle_job}.py`, `src/ipo_radar/cli/backend.py` (`load_training_history`), `src/ipo_radar/cli/commands/ops.py` (`_training_frame`)
- Tests: `tests/model_helpers.py`, `tests/test_label_audit.py`, `tests/test_live_merge.py`, `tests/test_live_snapshots.py`
- Docs: `docs/LABEL_AUDIT.md`, `docs/SNAPSHOT_COLLECTION.md`, `docs/COVERAGE_LEDGER.md`, `docs/handoffs/{TASK_01,TASK_02,TASK_03,TASK_04,TASK_04_1}.md`
- Local git-ignored artifacts generated under `data/processed/`: `ipos.audited-v2.parquet`, `ipos.parquet`, `dataset_manifest.json`, `label_audit.json`, `LABEL_AUDIT.md`, `label_quarantine.parquet`, `COVERAGE.md`

### Workspace note (external concurrent edits observed):
During this session (`12:56–13:03`), pre-existing/concurrent Task 05 changes also appeared in the workspace (`docs/SOAK_CHECKLIST.md`, `scripts/benchmark_backend.py`, `src/ipo_radar/redact.py`, `tests/test_backend_hardening.py`, and edits in `gui/`, `live/`, `cli/`, `schema.py`, `tests/conftest.py`). Those Task 05 files were not authored by Task 04.1 and were left intact while integrating Task 04.1 fixes cleanly into `live/merge.py`, `cli/backend.py`, and `cli/commands/ops.py`.

## 5. Tests and Actual Results

| Check | Command | Outcome |
|---|---|---|
| Full Python test suite | `env -u TERM .venv/bin/python -m pytest -q` | **`742 passed in 165.58s (0:02:45)`** |
| Targeted Task 04.1 tests | `.venv/bin/python -m pytest -q tests/test_label_audit.py tests/test_live_merge.py tests/test_live_snapshots.py` | **`68 passed in 18.34s`** |
| GUI server tests & production build | `(cd gui && node --test server/index.test.mjs && npm run build)` | **4/4 server tests passed (`16.96s`); `tsc --noEmit && vite build` passed (31 modules, `147ms`)** |
| Diff formatting check (Task 04.1 files) | `git diff --check -- docs/ src/ipo_radar/config.py src/ipo_radar/data/ src/ipo_radar/model/ src/ipo_radar/cli/commands/ops.py src/ipo_radar/live/merge.py src/ipo_radar/live/snapshots.py tests/model_helpers.py tests/test_label_audit.py tests/test_live_merge.py tests/test_live_snapshots.py` | **Passed (0 issues)** |
| Dry-run collection readiness | `.venv/bin/python -m ipo_radar.live.snapshots --check-readiness` | **`READY` (`dry_run=True`, `network_calls=0`, `live_collection_started=False`, 4/4 checks `OK`)** |
| Training consistency & outage verification | Python verification script checking `validate_training_parquet`, `dataset_manifest.json`, legacy backup rejection, and simulated two-provider outage | **Passed (`v2-cf5d68dc` verified, legacy `2b9d0fd0...` rejected as GMP/unaudited, both `nse`/`chittorgarh` `failed` rows recorded before `SourceError`)** |
| Collection CLI commands | `IPO_RADAR_CONFIG=/tmp/ipo-cmd-check .venv/bin/ipo fetch --help`, `ipo alerts status`, `ipo alerts run-once --help` | **All exited 0 with expected CLI options** |

## 6. Acceptance Criteria

- [x] Original `2b9d0fd0...` dataset preserved privately outside Git (`$IPO_RADAR_CONFIG/backups/`).
- [x] Versioned, audited, GMP-free training dataset generated (`ipos.audited-v2.parquet`, `dataset_manifest.json`, `audit_policy_version="task04.1-v2"`).
- [x] Verified genuine zero returns preserved (`verified_flat` retention tested and enforced); unresolved and suspected placeholder labels excluded (`3,569` clean open labels, `218` placeholders, `171` unresolved).
- [x] Dataset hashes and audit-policy versions recorded and validated across local training, evaluation, hyperparameter search, and Kaggle paths; unaudited/GMP/disputed inputs rejected without hardcoded row counts.
- [x] `live/merge.py` records both provider failures before raising `SourceError` or falling back to stale cache, preserves original errors and valid cached data, and prevents coverage errors from hiding provider failures.
- [x] Snapshot DB v1->v2 migration and backup restore verified; collection readiness dry-run and startup docs complete without fabricating live observations.
- [x] All five handoffs (`TASK_01.md`–`TASK_04_1.md`) created.
- [x] Full pytest suite (`742 passed`), GUI tests/build, `git diff --check`, and independent review completed without training production models, uploading to Kaggle, publishing, or starting Task 05.

## 7. Outstanding Limitations

- Raw historical HuggingFace/Kaggle archives are absent locally, so the `171` non-placeholder exact-zero rows in the historical 4,933-row dataset remain conservatively excluded (`unresolved`) rather than promoted to `verified_flat`.
- Prospective `v2` live snapshot collection has not started yet (`live_collection_started=false`, **Pending** authorized run).
- `models/bundle.joblib` remains the legacy `20261018-14663db9` bundle and is intentionally refused at inference time until Task 07 trains a GMP-free model.
- Note that running full `git diff --check` across the whole repo still reports 6 trailing blank lines in the external concurrent Task 05 files (`gui/server/index.mjs`, `gui/server/index.test.mjs`, `cli/service.py`, `live/_http.py`, `live/health.py`, `schema.py`), while all Task 04.1 files pass `git diff --check` cleanly.

## 8. Rollback Procedure

- **Training data:** Restore original `data/processed/ipos.parquet` and `COVERAGE.md` from `$IPO_RADAR_CONFIG/backups/ipos.pre-task04_1.20261212T073201Z.parquet` and revert `config.py` / `label_audit.py` / `build.py` / `model/*.py`.
- **Snapshot DB:** Restore pre-migration v1 DB from `$IPO_RADAR_CONFIG/backups/state.sqlite.pre-task01.20261212T060412Z.bak` via SQLite online `backup()` API (removing `-wal`/`-shm` sidecars first).
- **Code/docs:** Revert Task 04.1 changes in `src/`, `tests/`, and `docs/` cleanly with `git checkout -- <path>`.

## 9. Dependencies for the Next Task

- Review/reconcile the concurrent Task 05 working-tree changes present in the checkout before committing or proceeding with Task 05 (`Harden the backend`).
- Authorized prospective live collection (`ipo fetch --no-alerts`) can be started once ready using the verified readiness check.

## 10. Final Decision

**PASS (for Task 04.1 remediation; prospective live collection remains Pending authorized start)** — All Task 04.1 training integrity, snapshot outage coverage, collection readiness, handoff documentation, and verification checks passed with full offline test/build evidence.
