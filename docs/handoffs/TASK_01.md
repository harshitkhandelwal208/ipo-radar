# Task 01 Handoff — Establish the Baseline

Reconstructed retrospectively from Git history and repository evidence during Task 04.1 remediation (`2026-12-12`).

## 1. Objective

Freeze a reproducible baseline record of the repository before runtime behavior changes, GMP retirement, SQLite snapshot migration, or label re-auditing: record starting commit, environment/tool versions, baseline test/GUI build results, data availability and SHA-256 input hashes (without exposing private paths), back up the local SQLite database privately, create a reusable synthetic IPO lifecycle fixture, and configure offline CI for Python tests and the GUI build.

## 2. Implementation Summary

- Recorded the frozen baseline in `docs/BASELINE.md` from starting commit `d0bfa5f` (with pre-existing `README.md` link and `docs/IMPLEMENTATION_PLAN.md`, `docs/MODEL_TASK_PROMPTS.md` preserved).
- Privately backed up `$IPO_RADAR_CONFIG/state.sqlite` outside the repository (`state.sqlite.pre-task01.20261212T060412Z.bak`, verified `PRAGMA integrity_check == ok`, 968 rows across 21 distinct `ipo_id`s, SHA-256 `9b4bccdf36d580bf9358f501bb59473a818260acb99141f3164a6902bd22bcb3`).
- Added a reusable synthetic IPO lifecycle fixture (`tests/fixtures/lifecycle/synthetic_ipo_lifecycle.json`, `tests/lifecycle_fixture.py`, `tests/conftest.py` fixtures `lifecycle_data`, `lifecycle_events`, `lifecycle_history_df`) covering `SYNPCL` across `announcement -> day1_open -> day1_eod -> day2_midday -> day2_eod -> close -> post_close -> allotment -> listing_today -> listed`, including upward/downward bid revisions, true zero `sub_qib=0.0`, and missing categories (`sub_employee`, `sub_shareholder`).
- Added 6 lifecycle regression tests in `tests/test_lifecycle_fixture.py`.
- Added offline CI workflow `.github/workflows/ci.yml` separating dependency installation from offline execution (`HTTP_PROXY`/`HTTPS_PROXY=http://127.0.0.1:9`, `PIP_NO_INDEX=1`, `npm_config_offline=true`), later fixed for duplicate case-insensitive proxy env keys in `338d68d` and ANSI color handling in `519cf20`.

## 3. Relevant Commit References

- **Starting commit:** `d0bfa5f8bdb385a716e6e2e94c5100a876e91f19` (`d0bfa5f`, Clarify how the GUI finds the ipo CLI)
- **Implementation commit (combined with Tasks 02–03):** `58c4c4d813b4594fc002716b2be29e455d3233eb` (`58c4c4d`, Complete Tasks 01-03: baseline, snapshot v2 pipeline, and GMP retirement)
- **Follow-up CI/test fixes:** `338d68d728f217ee6c81cb65b84bcfecbdb63d15` (`338d68d`, Fix duplicate case-insensitive proxy env keys in CI workflow) and `519cf20bff40867b74d6f6c0c3776d7b6d080123` (`519cf20`, Strip ANSI color sequences in CLI help command test)

## 4. Files Changed

Attributed to Task 01 within `58c4c4d` (and `338d68d`):
- `docs/BASELINE.md`
- `docs/IMPLEMENTATION_PLAN.md`
- `docs/MODEL_TASK_PROMPTS.md`
- `README.md` (link to `docs/IMPLEMENTATION_PLAN.md`)
- `.github/workflows/ci.yml`
- `tests/fixtures/lifecycle/synthetic_ipo_lifecycle.json`
- `tests/lifecycle_fixture.py`
- `tests/conftest.py` (lifecycle fixtures)
- `tests/test_lifecycle_fixture.py`

## 5. Tests and Actual Results

### Recorded in `docs/BASELINE.md` (historical, pre-Task-03; cannot be re-executed identically on HEAD because Tasks 02–04 landed in the same commit `58c4c4d`):
- Pre-Task-01 baseline pytest (`TERM=dumb`): `809 passed, 3 failed in 176.02s` (3 pre-existing `TERM=dumb` CLI color failures in `tests/test_cli_commands.py`).
- Pre-Task-01 CLI color subset (`TERM=xterm-256color` / `env -u TERM`): `3 passed, 71 deselected`.
- Pre-Task-01 GUI build (`cd gui && npm run build`): passed (`tsc --noEmit && vite build`, 31 modules, `197ms`).
- Clean temporary checkout (`git archive` + Task 01 files, `data/` absent, `env -u TERM`, offline env): `818 passed in 173.64s` (812 baseline + 6 lifecycle tests); `npm_config_offline=true npm run build` passed (`155ms`).

### Independently verified on current checkout (`2026-12-12`):
- Private backup `state.sqlite.pre-task01.20261212T060412Z.bak` verified directly: `PRAGMA integrity_check == ok`, SHA-256 `9b4bccdf36d580bf9358f501bb59473a818260acb99141f3164a6902bd22bcb3`, `968` rows, schema `v1`.
- Original `data/processed/ipos.parquet` SHA-256 verified against `docs/BASELINE.md`: `2b9d0fd03d443ee082a1ad937ed5fb15b9b7a6a3d0cf935544821a114cfca1ab` (`4,933` rows, `3,958` non-null `list_open_gain_pct`, `389` exact zeros).
- `tests/test_lifecycle_fixture.py` passes on current HEAD (see `TASK_04_1.md` final test run).

### Cannot be independently verified:
- Standalone pre-Task-02/Task-03 intermediate test run (Tasks 01–03 were squashed into commit `58c4c4d` rather than committed individually).
- Remote execution of `.github/workflows/ci.yml` on GitHub Actions runners (no remote CI logs exist locally).
- Offline `pip install -e ".[dev]"` and `npm ci --offline` in a fresh environment without network/wheelhouse (`docs/BASELINE.md` section 8 documents `ENOTCACHED` / missing local wheelhouse).
- `data_hash(df)` value `ca70f73e` cited in `docs/BASELINE.md:61` could not be reproduced on the `.venv` (`Python 3.12.16`, `pandas 3.1.0`), where `data_hash(df)` on `2b9d0fd0...` evaluated to `07cf78bd` before Task 04.1 materialization.

## 6. Acceptance Criteria

- [x] Starting commit, tool versions, baseline test/build outcomes, and input hashes recorded (`docs/BASELINE.md`).
- [x] Local SQLite database backed up privately outside Git with integrity verified.
- [x] Reusable synthetic IPO lifecycle fixture created and verified (`tests/test_lifecycle_fixture.py`).
- [x] Offline CI workflow created (`.github/workflows/ci.yml`) separating install from offline test/build steps.
- [ ] Remote GitHub Actions CI run: **Pending** remote CI execution.

## 7. Outstanding Limitations

- Historical raw HuggingFace `.xlsx` and Kaggle archives are absent in `data/raw/`, preventing end-to-end `ipo data build` from raw historical sources.
- Pre-existing `TERM=dumb` sensitivity in 3 `tests/test_cli_commands.py` color assertions when `TERM=dumb` is inherited from the shell.
- Offline package installation (`pip install` / `npm ci` without network) requires a pre-populated wheelhouse/npm cache not included in the checkout.

## 8. Rollback Procedure

- Code/docs: `git revert` or reset to `d0bfa5f` (note: because Tasks 01–03 share `58c4c4d`, rolling back commit `58c4c4d` reverts Tasks 01–03 together).
- Database: restore from private backup `~/.config/ipo-radar/backups/state.sqlite.pre-task01.20261212T060412Z.bak` via SQLite online `backup()` API after removing `-wal`/`-shm` sidecars.

## 9. Dependencies for the Next Task

- Task 02 (`Capture reproducible snapshots`) requires Task 01's baseline DB backup, `docs/BASELINE.md`, and synthetic lifecycle fixture (`tests/lifecycle_fixture.py`).

## 10. Final Decision

**PASS (with pending remote CI verification)** — Baseline artifacts, private SQLite backup, synthetic lifecycle fixture, and offline CI workflow are verified in repository history and on disk; isolated pre-Task-02 intermediate runs and remote GitHub Actions execution cannot be independently verified locally.
