# IPO Radar Baseline Record (Task 01)

Frozen 2026-12-12 (Task 01 / PR 01) before modifying runtime application behavior, retiring GMP, migrating SQLite snapshots, or re-auditing training labels.

## 1. Git Baseline

- **Starting commit:** `d0bfa5f8bdb385a716e6e2e94c5100a876e91f19` (`d0bfa5f`, branch `main`, 4 commits ahead of `origin/main`)
- **Pre-existing uncommitted/untracked repository state preserved:**
  - Modified: `README.md` (adds link to `docs/IMPLEMENTATION_PLAN.md`)
  - Untracked: `docs/IMPLEMENTATION_PLAN.md`, `docs/MODEL_TASK_PROMPTS.md`

## 2. Environment and Tool Versions

- **Platform:** Linux x86_64
- **Python:** `3.12.16` (`.venv`)
- **Node.js / npm:** `v22.23.4` / `10.9.9`
- **Git:** `2.56.1`
- **Python packages (installed in `.venv`):**
  - Core: `typer 0.27.3`, `rich 15.0.0`, `httpx 0.28.1`, `selectolax 1.0.2`, `pandas 3.1.0`, `pyarrow 26.0.1`, `numpy 2.5.4`, `scikit-learn 1.9.1`, `lightgbm 4.7.0`, `openpyxl 3.1.5`, `platformdirs 4.14.3`, `tomli_w 1.2.0`, `joblib 1.6.0`
  - Dev: `pytest 9.2.0`, `optuna 5.0.0`, `shap 0.54.1`, `huggingface_hub 2.4.0`
- **GUI packages (`gui/package.json` / `gui/package-lock.json`):**
  - `react 19.3.1`, `react-dom 19.3.1`, `express 4.21.2`, `typescript 5.9.3`, `vite 8.3.5`, `@vitejs/plugin-react 6.2.0`, `playwright-core 1.64.1`

## 3. Baseline Test and Build Outcomes

### Pre-Task-01 baseline checks (workspace checkout)

| Check | Command | Environment | Outcome |
|---|---|---|---|
| Full pytest suite | `.venv/bin/python -m pytest -q` | Default shell (`TERM=dumb`) | `809 passed, 3 failed in 176.02s (0:02:56)` |
| Failing CLI color subset | `.venv/bin/python -m pytest -q tests/test_cli_commands.py -k "colour_mode or after_the_command"` | `TERM=xterm-256color` | `3 passed, 71 deselected in 0.47s` |
| Failing CLI color subset | `.venv/bin/python -m pytest -q tests/test_cli_commands.py -k "colour_mode or after_the_command"` | `env -u TERM` | `3 passed, 71 deselected in 0.53s` |
| GUI build | `(cd gui && npm run build)` | Existing `gui/node_modules` | Passed (`tsc --noEmit && vite build`, 31 modules transformed, `197ms`) |

### Pre-existing failures (3 tests)

All 3 baseline failures occur in `tests/test_cli_commands.py` when `TERM=dumb` is set in the runner environment:

1. `tests/test_cli_commands.py::test_plain_output_has_no_escape_codes_and_colour_mode_does` (line 604)
2. `tests/test_cli_commands.py::test_dashboard_marks_the_same_way_in_colour_mode` (line 649)
3. `tests/test_cli_commands.py::test_plain_is_accepted_after_the_command` (line 686)

- **Observed cause:** `tests/test_cli_commands.py:84` builds subprocess-like `CliRunner` env vars `{"COLUMNS": str(columns), "NO_COLOR": "", **(env_vars or {})}` and the three tests pass `env_vars={"FORCE_COLOR": "1"}` without setting or clearing `TERM`. Under `TERM=dumb`, `rich.console.Console(color_system="auto")` disables ANSI color (`color_system=None`) and enforces 80-column dumb-terminal wrapping even when `FORCE_COLOR=1` and `COLUMNS=200` are set. With `TERM` unset or `TERM=xterm-256color`, all 3 tests pass.

## 4. Data Availability and Reproducible Input Hashes

### Availability summary

- **`data/processed/` (git-ignored, present locally):** `ipos.parquet` (4,933 rows), `indices.parquet` (46,138 rows), `COVERAGE.md`.
- **`data/raw/` (git-ignored, present locally):** Live source captures only (`nse/`: 6 files, `chittorgarh/`: 23 files, `gmp/`: 125 files). Historical raw HuggingFace `.xlsx` and Kaggle archives are **not** present in `data/raw/`, so `ipo data build` cannot be re-run end-to-end from raw historical sources in this checkout.
- **`models/` (tracked in Git):** `bundle.joblib`, `train_report.json`, `release_config.json`, `release_comparison.json`, `experiments.json`, `kaggle-20261015-131100/`, `superseded-zero-fix/`.
  - Note: `models/train_report.json` and `models/superseded-zero-fix/train_report.json` contain legacy author filesystem paths (`model_path`, `metrics_path`); left untouched at baseline.
- **`tests/fixtures/` (tracked in Git):** Offline trimmed fixtures under `global/`, `gmp/`, `india/`, `live/`, plus the new `lifecycle/` fixture added in Task 01.
- **Local runtime state DB (`$IPO_RADAR_CONFIG/state.sqlite`):** Present locally with `live_subscription_snapshots` (968 rows across 21 distinct `ipo_id`s, `taken_at` from `2026-11-02T07:00:12.911777+00:00` to `2026-11-03T16:44:57.594070+00:00`; alert tables `sent_alerts` and `snapshots` not present).
  - **Private backup:** Backed up outside the repository using Python `sqlite3.Connection.backup()` (`PRAGMA integrity_check`: `ok`; `196,608` bytes; SHA-256 `9b4bccdf36d580bf9358f501bb59473a818260acb99141f3164a6902bd22bcb3`). No private filesystem paths or raw DB contents are stored in Git.

### Important provenance discrepancy between `data/processed/ipos.parquet` and `models/bundle.joblib`

- `data/processed/ipos.parquet` (SHA-256 `2b9d0fd0...`) is byte-identical to `models/kaggle-20261015-131100/upload/ipos.parquet` and `models/superseded-zero-fix/ipos.before-zero-fix.parquet` (the **pre-zero-fix** `2026-10-15` table: `3,958` non-null `list_open_gain_pct`, including `389` exact-zero cells; `4,021` non-null `list_close_gain_pct`, including `128` exact-zero cells).
- `models/bundle.joblib` (`20261018-14663db9`, `data_hash: 14663db9`) was trained on the **post-zero-fix** `2026-10-18` table (`n_open = 3,569`, `n_close = 3,893`), which is not present in `data/processed/`.
- Under `pandas 3.1.0`, `ipo_radar.model.train.data_hash(df)` on `data/processed/ipos.parquet` evaluates to `ca70f73e` (different from both `07cf78bd` and `14663db9`, reflecting both the pre-zero-fix contents and `pd.util.hash_pandas_object` versioning).

### SHA-256 file hashes (relative paths only)

| Path | Bytes | SHA-256 |
|---|---:|---|
| `pyproject.toml` | 739 | `901703a4135fc5ad38bd345d862031ef1a000e062f8a79d799759cbfeb63fa00` |
| `gui/package.json` | 864 | `89e4d83a308fc89a9f407e5f2f738477c6d73032e41dd991edb91c6d0979217f` |
| `gui/package-lock.json` | 68,800 | `ec5abff92c221fdd54ded7d353405301d2f01d5d68295bf6169c9218ace839b5` |
| `src/ipo_radar/schema.py` | 5,385 | `8aa9b5c2fee4999f1cddbe9479b316096af4a944c144b33613406458f57d9489` |
| `src/ipo_radar/config.py` | 1,128 | `6477692885c7c45e163bf342ad49c42f8c5b562cbc92b5578c6aead6fe8c54d8` |
| `data/processed/ipos.parquet` | 539,147 | `2b9d0fd03d443ee082a1ad937ed5fb15b9b7a6a3d0cf935544821a114cfca1ab` |
| `data/processed/indices.parquet` | 416,439 | `198c77b997c136382187144a75f31d985b6cdc017e3c7934e30535d7778f3840` |
| `data/processed/COVERAGE.md` | 5,628 | `5abe61aa2fce9973dc4281a543742811163dd5282dca141165bc072e62e7568d` |
| `models/bundle.joblib` | 26,445,101 | `eae5ac9a311c458200041c50577425530035f9b0ec5d58dd2f40d549d9dff190` |
| `models/train_report.json` | 14,988 | `e4f955971c90a4cb0f0ef2af591888470f43c94850f6cb7249ebbc375d31f69f` |
| `models/release_config.json` | 556 | `1bf6e1b70e0311cc3756b393c02eb81e4769c27b6ef344f13e014d8765a19adc` |
| `models/release_comparison.json` | 59,749 | `7c7ad814ac94c93e3a51bf62264e868ceb6b074bd18e15fdcc2ff1425a2d7ada` |
| `models/experiments.json` | 20,006 | `d3bd4ec6afb2581918acea659a1333fae0bb99d7f2133443d5ae55cbd4ad7f5d` |
| `models/kaggle-20261015-131100/upload/ipos.parquet` | 539,147 | `2b9d0fd03d443ee082a1ad937ed5fb15b9b7a6a3d0cf935544821a114cfca1ab` |
| `models/kaggle-20261015-131100/upload/indices.parquet` | 416,439 | `198c77b997c136382187144a75f31d985b6cdc017e3c7934e30535d7778f3840` |
| `models/kaggle-20261015-131100/upload/manifest.json` | 9,000 | `ac30d751297f28512403cb7339414b8a666368b9432b335376d5f3e313a061ee` |
| `models/superseded-zero-fix/ipos.before-zero-fix.parquet` | 539,147 | `2b9d0fd03d443ee082a1ad937ed5fb15b9b7a6a3d0cf935544821a114cfca1ab` |
| `models/superseded-zero-fix/train_report.json` | 11,908 | `e1822d8fea68a3e96b2d165dec41fa4e7b47b41633f6ce596dcfb0a8062e5d06` |
| `models/superseded-zero-fix/locked_headline.json` | 1,273 | `ffea077c5f44276d999b9565ec8a79d5343d591e89384ffaa3dd3d9babd80200` |
| `models/superseded-zero-fix/MODEL_REPORT.before-zero-fix.md` | 17,590 | `6a85fc7fc063109205cc9b1791a5e067750466bda3e54f1584a936ecca0debca` |

## 5. Model Configuration (`models/bundle.joblib`, `models/release_config.json`)

- **Version:** `20261018-14663db9` (trained `2026-10-18T13:44:19+00:00`, `n_rows=4933`, `data_hash=14663db9`)
- **Seeds:** `[7, 8, 9, 10, 11]`
- **Parameters:** `{}` (`params_decision="default"`; 40-trial Optuna search best was not adopted because single-seed 2022–2024 pinball `12.2906` did not beat default `12.2872`)
- **Design:** `conformal=True`, `monotone=True` (classifier only), `gmp_model="blend"`, `routing={"IN_MAIN": "IN_MAIN", "IN_SME": "india", "GLOBAL": "pooled"}`
- **Shrink weights:** `{"pre_open": 1.0, "day1": 1.0, "day2": 1.0, "close": 1.0, "pre_listing": 1.0}`
- **Protocol:** `2022–2024` used as selection/skill walk-forward blocks; `2025–2026` evaluated for caveats only and no longer a clean holdout (`docs/MODEL_REPORT.md`).

## 6. Segment and Stage Counts

### A. `data/processed/ipos.parquet` (4,933 rows, pre-zero-fix table)

All 4,933 rows have non-null `listing_date`. Markets: `IN_MAIN=1029`, `IN_SME=1758`, `US=1721`, `HK=323`, `OTHER=102`.

| Segment | Rows | `open_gain` non-null (non-zero) | `close_gain` non-null | `day1` `sub_total_d1` (with non-zero open) | `day2` `sub_total_d2` (with non-zero open) | `close` `sub_total` (with non-zero open) | `pre_listing` `gmp_pct_last` (with non-zero open) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `IN_MAIN` | 1,029 | 658 (608) | 686 | 414 (306) | 413 (306) | 844 (460) | 165 (123) |
| `IN_SME` | 1,758 | 1,746 (1,585) | 1,581 | 565 (496) | 561 (492) | 571 (502) | 252 (227) |
| `GLOBAL` | 2,146 | 1,554 (1,376) | 1,754 | 0 (0) | 0 (0) | 0 (0) | 0 (0) |
| **Total** | **4,933** | **3,958 (3,569)** | **4,021** | **979 (802)** | **974 (798)** | **1,415 (962)** | **417 (350)** |

Year-block split in `data/processed/ipos.parquet`:

| Block | Total rows | `IN_MAIN` open (nz) / close | `IN_SME` open (nz) / close | `GLOBAL` open (nz) / close |
|---|---:|---:|---:|---:|
| Pre-2022 | 2,697 | 287 (267) / 309 | 772 (695) / 643 | 1,412 (1,255) / 1,020 |
| 2022–2024 | 1,330 | 171 (163) / 177 | 653 (598) / 616 | 142 (121) / 412 |
| 2025–2026 | 906 | 200 (178) / 200 | 321 (292) / 322 | 0 (0) / 322 |

Exact-zero cells present in `data/processed/ipos.parquet` (before the 2026-10-18 blanking): `list_open_gain_pct=389`, `list_close_gain_pct=128`, `gmp_last=50`, `gmp_pct_last=50`, `sub_qib=15`, `sub_retail=15`, `sub_total_d1=20`, `sub_total_d2=3`, `sub_total=0`.

### B. `models/bundle.joblib` (`20261018-14663db9`, post-zero-fix training counts)

Every stage (`pre_open`, `day1`, `day2`, `close`, `pre_listing`) carries the same row counts per routed set:

| Routed set | `n_open` | `n_close` | Markets (`n_open` breakdown) |
|---|---:|---:|---|
| `pooled` | 3,569 | 3,893 | `IN_MAIN`: 608, `IN_SME`: 1,585, `US`: 1,093, `HK`: 283 |
| `IN_MAIN` | 608 | 682 | `IN_MAIN`: 608 |
| `india` | 2,193 | 2,242 | `IN_MAIN`: 608, `IN_SME`: 1,585 |

Feature counts per stage: `pre_open=26`, `day1=32`, `day2=38`, `close=50`, `pre_listing=52` (with `gmp_linear=True` at `pre_listing` only).
Walk-forward evaluation row counts (`docs/MODEL_REPORT.md` / `models/train_report.json`):
- `2022–2024` skill flags (per stage): `IN_MAIN=163`, `IN_SME=598`, `GLOBAL=121` (pooled `882`).
- `2025–2026` locked blocks (per stage): `470` open-gain rows (`IN_MAIN=178`, `IN_SME=292`, `GLOBAL=0`), `819` close-gain rows.

## 7. Task 01 Deliverables Added

1. **Baseline record:** `docs/BASELINE.md` (this file) + private outside-repo backup of `$IPO_RADAR_CONFIG/state.sqlite`.
2. **Reusable synthetic IPO lifecycle fixture:**
   - `tests/fixtures/lifecycle/synthetic_ipo_lifecycle.json` (`SYNPCL`, synthetic Indian mainboard IPO spanning `announcement` -> `day1_open` -> `day1_eod` -> `day2_midday` -> `day2_eod` -> `close` -> `post_close` -> `allotment` -> `listing_today` -> `listed`, with upward & downward bid revisions, true zero `sub_qib=0.0` at Day 1, missing categories `sub_employee`/`sub_shareholder`, final offer price `250.0`, listing open `295.0` / `+18.0%`).
   - `tests/lifecycle_fixture.py` and `tests/conftest.py` (`lifecycle_data`, `lifecycle_events`, `lifecycle_history_df`).
   - `tests/test_lifecycle_fixture.py` (6 regression tests covering statuses, true zero vs missing distinction, double replay determinism, JSON round-trip, and `ALL_COLS` schema alignment).
3. **Offline CI workflow:** `.github/workflows/ci.yml` with separate `python-tests` and `gui-build` jobs, keeping package installation (`pip install -e ".[dev]"`, `npm ci`) separate from offline execution (`HTTP_PROXY`/`HTTPS_PROXY=http://127.0.0.1:9`, `PIP_NO_INDEX=1`, isolated `IPO_RADAR_CONFIG`, `npm_config_offline=true`).

## 8. Clean Temporary Checkout Validation

Validated on a clean temporary export (`git archive HEAD` plus Task 01 files, without git-ignored `data/processed/`, `data/raw/`, `.venv/`, `gui/node_modules/`, `gui/dist/`, or user `~/.config/ipo-radar`):

1. **Offline dependency installation gap (documented):**
   - `npm ci --offline` in the clean checkout failed with `ENOTCACHED` (`yargs-parser-22.0.0.tgz` absent from local `~/.npm/_cacache`).
   - `.venv` has no `setuptools` or `wheel` installed and `~/.cache/pip/wheels` lacks the full dependency wheelhouse, so a fresh offline `pip install -e ".[dev]"` could not be executed without PyPI access.
   - Because of this, `.github/workflows/ci.yml` keeps `pip install -e ".[dev]"` and `npm ci` in dedicated install steps, strictly separated from the offline test and build steps.
2. **Offline execution in the clean temporary checkout (`data/` absent):**
   - Preinstalled `.venv` third-party site-packages (excluding `ipo_radar` and editable `.pth` hooks) and `gui/node_modules` were symlinked into the clean checkout, with `src/` mapped via `.pth` so `ipo_radar` imported directly from the clean checkout (`has data/: False`).
   - **GUI build** (`npm_config_offline=true npm run build`): passed (`tsc --noEmit && vite build`, 31 modules transformed, `155ms`).
   - **Full pytest suite** (`env -u TERM`, `IPO_RADAR_CONFIG` set to an empty temp dir, `HTTP_PROXY`/`HTTPS_PROXY=http://127.0.0.1:9`, `PIP_NO_INDEX=1`): **`818 passed in 173.64s (0:02:53)`** (812 baseline tests + 6 `tests/test_lifecycle_fixture.py` tests).
   - **Targeted clean-checkout check under default `TERM=dumb`** (154 tests across `test_lifecycle_fixture.py`, `test_build.py`, `test_live_snapshots.py`, `test_live_merge.py`, `test_cli_commands.py`): `151 passed, 3 failed in 2.67s` (same 3 `TERM=dumb` CLI color failures).
   - **GitHub Actions CI execution:** `.github/workflows/ci.yml` has not been executed on a GitHub Actions runner in this local-only task (**pending** remote CI run).
