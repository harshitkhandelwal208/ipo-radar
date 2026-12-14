# ipo-radar

[Implementation plan](docs/IMPLEMENTATION_PLAN.md)

IPO Radar tracks Indian IPOs and compares demand with earlier listings. Run the synthetic demo with Python 3.12 or later. No account, model weights, or private dataset is needed for the demo.

## What it is

- **Live tracker (India only).** Subscription by category (QIB, NII/HNI with sNII and bNII where reported, retail, employee, shareholder, total), dates, price band and lot size. Grey-market premium (GMP) collection, features, model blending, alerts, and display fields have been retired end-to-end.
- **Model research.** The [model card](docs/MODEL_CARD.md) describes the private experiments and their limitations. No forecast has qualified for release.
- **Phone alerts.** Sent through ntfy.sh (a free app, no account) or a Telegram bot. Alerts are de-duplicated locally.
- **One CLI.** `ipo`. The subcommands are listed under Quick start.

## Status

The [release candidates](https://github.com/darshan-200710/ipo-radar/releases) include a Python wheel and a curated Python source archive. The development checkout also includes the GUI, tests and historical artifacts. For a first installation, download the wheel and use a fresh environment.

## Not investment advice

Historical returns describe past listings. The [chronological benchmark](docs/TASK_09B.md) found no reliable improvement over the rolling median.

## Install

Use the downloaded wheel from its containing directory. The following example uses a POSIX shell. On Windows use the Python executable under `.venv\Scripts` and run `.venv\Scripts\ipo.exe research demo --json`. Continuous observation scheduling currently requires POSIX locks.

```bash
python -m venv .venv
.venv/bin/python -m pip install ipo_radar-0.2.0rc2-py3-none-any.whl
.venv/bin/ipo research demo --json
```

For development, clone this repository and install with `.venv/bin/python -m pip install -e ".[dev]"`. See [Contributing](CONTRIBUTING.md) and the [roadmap](docs/POST_RC_ROADMAP.md).

The `dev` extra adds pytest, optuna and huggingface_hub, used by the tests, the model search and the HuggingFace data download. It also lists shap, which the code does not import.

## Offline outcome demo

Run `.venv/bin/ipo research outcomes demo --json` to replay a synthetic IPO listing, correction and database restore in temporary storage. See the [outcome reconciliation guide](docs/OUTCOME_RECONCILIATION.md) for the input format and eligibility rules.

## Quick start

Every command below is taken from `ipo --help` and the help of each subcommand.

Dashboard and analysis:

```
.venv/bin/ipo fetch --no-alerts       # refresh live sources and show the dashboard
.venv/bin/ipo live                    # the dashboard from the cache (goes to the network if the cache is over 5 minutes old)
.venv/bin/ipo show <name-or-symbol>   # detailed analysis of one IPO
.venv/bin/ipo history --market in_main --sort gain --limit 20
.venv/bin/ipo doctor                  # check packages, data files, model, live sources, alerts and config
```

Phone alerts:

```
.venv/bin/ipo alerts setup            # create an ntfy topic and print how to subscribe on the phone
.venv/bin/ipo alerts test             # one labelled test notification to every configured channel
.venv/bin/ipo alerts status
.venv/bin/ipo alerts run-once         # one alert cycle (what the systemd timer runs)
.venv/bin/ipo alerts install-timer    # write systemd user units, enable a timer every 15 minutes
```

Data, model and reports (these write files):

```
.venv/bin/ipo data build              # build data/processed/ from the raw downloads in data/raw/
.venv/bin/ipo train                   # train locally into models/ (--quick for a fast sanity check, --out-dir for a scratch folder)
.venv/bin/ipo eval                    # walk-forward evaluation; rewrites docs/MODEL_REPORT.md
.venv/bin/ipo research                # rewrites docs/RESEARCH.md
```

`ipo data build` needs the raw downloads under `data/raw/`. They are not in the repository; `docs/data_sources/` says what to download and from where.

`ipo train --where kaggle` uploads the history table as a private Kaggle dataset and runs the search on a Kaggle kernel. Use it only if you accept that upload.

## Web interface

A local React dashboard lives in `gui/`. A small Express server calls the same `ipo` CLI for live data, history and diagnostics, so install the Python package first.

Requires Node.js 22.12 or newer.

```
cd gui
npm install
npm run dev        # http://127.0.0.1:5173, API on 127.0.0.1:8787
```

For one local server serving the built assets:

```
cd gui
npm run build
npm start          # http://127.0.0.1:8787
```

The monitor opens from the last valid version-2 snapshot (`gui/.cache/dashboard.json`, invalidating pre-Task-03 unversioned caches) and does not hit the network until **Fetch live** is pressed. History and System call `ipo history --json` and `ipo doctor --json`; when the CLI is unavailable they show its error. The server looks for `ipo` in `~/.local/bin` and on `PATH`; set `IPO_BIN` to override that, and `IPO_RADAR_ROOT` if the repository is elsewhere.

## Data sources

| Source | Used for | Licence | Notes |
|---|---|---|---|
| HuggingFace `sohomghosh/Indian_IPO_datasets` | India IPO anchor rows, NSE listing prices, subscriptions (historical GMP files ignored/not downloaded) | CC BY-NC-SA 4.0 | Derived tables carry the same non-commercial, share-alike restriction. See `docs/data_sources/india.md`. |
| Kaggle, India IPO datasets (8 used) | Lot size, dates, subscription categories, listing prices (GMP columns ignored) | Varies: CC0-1.0, CC BY-SA 4.0, MIT, DbCL-1.0, and "other" (two datasets) | Licence per dataset in `docs/data_sources/kaggle.md`. Several catalogued datasets have licence "unknown"; they are rejected or not used. |
| Kaggle, global IPO and price datasets | US first-day data (2010-2021), HK (2020-2024), Indonesia (2022-2023), price joins | CC0-1.0, MIT, Apache-2.0, CC BY-NC-SA 4.0 (Indonesia) | The Apache-2.0 HK price dataset carries a description copied from another dataset; only its numbers are used. See `docs/data_sources/global.md`. |
| Kaggle, index history | NIFTY 50, SENSEX, India VIX, S&P 500, NASDAQ, NYSE composite, US VIX, Hang Seng, Shanghai composite | CC0-1.0, CC BY 4.0, Apache-2.0, DbCL-1.0, CC BY-SA 4.0, "copyright-authors" (no reuse grant), "other" | Series derived from Yahoo Finance may be subject to Yahoo's terms. See `docs/data_sources/indices.md`. |
| IPO Scoop (iposcoop.com) priced-IPO tables | US listings 2024-2026 | Not stated; no terms page found | robots.txt allows the pages. |
| Live sites: NSE, Chittorgarh | Live subscription, dates, lot size, price band | Not licensed | Scraped for personal use. Their terms have not been cleared. Live GMP scrapers were retired in Task 03. |

The repository preserves earlier release artifacts under `models/` and fixtures under `tests/fixtures/` separately for historical audit; active pipelines ignore legacy GMP fields and refuse pre-v2 model bundles (`models/bundle.joblib`).

## Archived model research

The model estimates the listing-day open gain (the figures below summarize the **historical 0.1.0 benchmark** recorded before GMP retirement). It is trained on the history table, with one model per segment: IN_MAIN (India mainboard), IN_SME (India SME) and GLOBAL (US, HK and OTHER). Active v2 training and inference exclude GMP and the `pre_listing` stage; fresh GMP-free evaluation is pending Tasks 04–07.

Historical walk-forward evaluation (pre-Task-03 0.1.0 snapshot, including legacy GMP in `pre_listing`): every listing block is predicted by a model trained only on IPOs listed before it. The archived numbers below come from `docs/MODEL_REPORT.md`, which is preserved unmodified for audit.

**2022-2024 walk-forward (archived 0.1.0 baseline), pooled over segments.** "p50 - median" is the model's median-guess error minus the segment's training-median error, in percentage points of the issue price, with a 95% bootstrap interval. Negative means the model is closer.

| stage | n | p50 - median (95% CI) | worse than median | beats median |
|---|---|---|---|---|
| pre_open | 882 | -1.0 [-1.4, -0.6] | no | yes |
| day1 | 882 | -3.2 [-4.1, -2.3] | no | yes |
| day2 | 882 | -3.6 [-4.6, -2.7] | no | yes |
| close | 882 | -4.7 [-5.7, -3.7] | no | yes |
| pre_listing (retired) | 882 | -6.5 [-7.9, -5.3] | no | yes |

**2025-2026, locked (archived 0.1.0 baseline).** Recorded once. Units are percentage points of the issue price.

| stage | n | MAE p50 | MAE median | p50 - median (95% CI) | coverage p10-p90 % | AUC |
|---|---|---|---|---|---|---|
| pre_open | 470 | 20.5 | 18.4 | +2.1 [+1.4, +2.8] | 94 | 0.463 |
| day1 | 470 | 19.8 | 18.4 | +1.4 [+0.8, +1.9] | 94 | 0.475 |
| day2 | 470 | 19.9 | 18.4 | +1.4 [+0.9, +1.9] | 94 | 0.494 |
| close | 470 | 18.4 | 18.4 | -0.1 [-0.9, +0.8] | 95 | 0.641 |
| pre_listing (retired) | 470 | 18.3 | 18.4 | -0.1 [-0.9, +0.6] | 95 | 0.644 |

What this historical 0.1.0 evaluation showed:

- **2022-2024:** the model beat the historical median, pooled over segments, at all five stages. Per segment, not every stage passed; the per-stage flags are in the archived `docs/MODEL_REPORT.md`.
- **2025-2026:** the model was worse than the median at pre-open, day 1 and day 2, and not clearly different at close and retired pre-listing. It was not better than the median at any stage.
- **Dashboard:** at stages where the active model contract is unavailable, refused (legacy v1 bundle), or worse than the median on latest blocks, the dashboard displays an explicit reason and falls back to the segment median or hides unsupported estimates.
- **2025-2026 is no longer a holdout.** It has been used for serving caveats and reviewed repeatedly. No clean holdout remains until new IPOs are tracked prospectively.
- **In-sample numbers are not evidence.** A bundle trained on all IPOs says nothing about out-of-sample accuracy.

Active v2 settings (pending retraining in Task 07): five seeds, default LightGBM parameters, conformal interval widening, monotone constraints on log-subscription features in the classifier, and no GMP features or constraints.

Descriptive statistics from the archived 0.1.0 table are preserved unmodified in `docs/RESEARCH.md`.

## Limitations

- **No US IPOs from 2022 or 2023** in the table.
- **Hong Kong** rows end in 2024; the price source for the joined HK rows ends in May 2024.
- **SME category subscription** is almost entirely missing after 2023 (2024: 2% of rows have retail subscription; 2025-2026: none).
- **sNII and bNII** exist only from 2022 onward.
- **GMP retired:** GMP endpoints, features, blend baselines, alerts, and display fields are disabled across active code, and legacy v1 bundles/caches referencing GMP are rejected or invalidated. Historical pre-Task-03 reports (`docs/MODEL_REPORT.md`, `docs/RESEARCH.md`) and legacy `models/` artifacts remain untouched solely for audit.
- **Open-gain targets** are missing for US IPOs from 2024 and for all OTHER (Indonesia) IPOs, so GLOBAL has no open-gain outcome in 2025-2026.
- **Survivorship bias.** The table holds only IPOs that listed, and the joined price rows (US 2019-2021, HK) are a selected subset. Every estimate is optimistic for the average issue.
- **Small samples.** In 2022-2024 each segment has 121 to 598 IPOs per stage (IN_MAIN 163, IN_SME 598, GLOBAL 121). The 2025-2026 block has 470 per stage.
- **Sources disagree.** When two sources give different values for a field, the build blanks the field rather than choosing one. Many cells are therefore missing.
- **No valuation or financial inputs at serving time.** The live feed carries no valuation or financial ratios, so those model inputs are missing when the tool runs.
- **The interval is too wide on recent data.** On 2025-2026 the p10-p90 band held 94-95% of outcomes against a target of 80%. The width was fitted on 2022-2024 and does not transfer.
- **The probability of opening above the issue price is weakly informative.** AUC on 2025-2026 runs from 0.46 to 0.64 in the archived 0.1.0 evaluation.
- **No live US or HK source.** The live tracker covers India only.

## Security note

Model bundles (`models/*.joblib`) are Python pickles. Loading a pickle can run code, so load only bundles you made or trust. `ipo train --where kaggle` downloads a bundle and checks it before replacing the local one, but it still loads a pickle; do not point it at a bundle from anywhere else.

## Licence

Two licences, depending on the file. The full scope is in [NOTICE.md](NOTICE.md).

- **Software** (source, tests, docs written here): MIT, see [LICENSE](LICENSE).
- **Data and trained model** (`models/`, and the analysis reports): CC BY-NC-SA 4.0, see [LICENSE-DATA](LICENSE-DATA). The source dataset is non-commercial and share-alike, so the model may not be used commercially.
- **Third-party material** in `tests/fixtures/` keeps its original terms, which this project does not change.

## More

- [docs/SPEC.md](docs/SPEC.md): the build rules this project follows
- [docs/MODEL_REPORT.md](docs/MODEL_REPORT.md): full model evaluation
- [docs/RESEARCH.md](docs/RESEARCH.md): descriptive research on listing-day gains
- [docs/DATA_SOURCES.md](docs/DATA_SOURCES.md): index of the data-source notes
- [CHANGELOG.md](CHANGELOG.md): release history
