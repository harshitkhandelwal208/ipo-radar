# IPO Radar implementation plan

[Copyable coding-agent prompts and handoff template](MODEL_TASK_PROMPTS.md)

Proposed roadmap • 12 December 2026 • India mainboard and SME first

**Goal** — Make the local backend reliable, prove exactly what the model can do, then publish a reproducible open-source project that works without private data or paid services. Keep the existing Python CLI, SQLite, Parquet, LightGBM and local web interface. Defer hosted infrastructure, redesign, monetization and new markets.

**Schedule assumption** — One maintainer working regularly, approximately 10–12 engineering weeks. Fresh IPO evidence has its own timeline. Begin recording immediately. Complete model evaluation tooling, fallback behavior and backend checks before opening the project. Publish forecasts only for combinations of stage and segment that independently qualify. A release with historical analytics and forecasts disabled is a valid outcome.

## Starting evidence

- [Model report](MODEL_REPORT.md) shows pooled 2025–2026 mean absolute errors (MAE) for the median forecast of 20.5 vs 18.4 percentage points at pre-open and 18.4 vs 18.4 at close (rounded). The early model loses. Later results are inconclusive. These years were inspected repeatedly and are development data. Recompute India-only results before drawing conclusions about either segment.
- The zero cleanup discarded 389 opening returns. Some may be genuine flat listings. Resolve labels before tuning.
- `live/snapshots.py` stores category readings in SQLite. The historical model does not consume them. Missed intraday observations cannot be reconstructed from final totals.
- The code has an MIT license. [Source inventory](DATA_SOURCES.md), [data license](../LICENSE-DATA) and [notices](../NOTICE.md) require separate attention. Git tracks a model bundle and Kaggle artifacts including Parquet files.
- Follow the [SEBI GMP advisory](https://www.sebi.gov.in/sebi_data/attachdocs/nov-2026/1795441481174.pdf) by retiring GMP distribution. Review publication rights and the scope of any public forecasts separately.

## Milestone 1 · Preserve evidence and remove GMP · Weeks 1–2

Work in this pull request order. Paths below are relative to `src/ipo_radar` unless otherwise stated.

1. **PR 01 — Freeze the baseline.** Record commit, environment, input hashes, model configuration, current tests and per-stage row counts. Back up the local database privately. Create a synthetic IPO lifecycle fixture from announcement to listing, including a revised bid, zero bids and a missing category. Run pytest and the GUI build in CI without live market requests.
2. **PR 02 — Start prospective capture.** Extend `live/snapshots.py` with an additive migration. Store stable issue ID, exchange, source, category, value, unit, source timestamp when known, observed UTC time, bidding session in IST and revision identity. Preserve earlier observations. Deduplicate retries of the same fetch. Track missed sessions, holidays and extensions. Use permitted feeds at an allowed cadence. Export immutable dated Parquet snapshots with hashes. Record coverage daily.
3. **PR 03 — Disconnect GMP.** Remove requests from live fetch, schema outputs, CLI, GUI server and views, alerts, exports and training paths including Kaggle. Stop reading legacy fields, invalidate old caches and reject incompatible bundles. Preserve private historical inputs separately for audit. Update examples and replace obsolete tests with regression tests using legacy payloads.
4. **PR 04 — Verify labels.** Reconcile offer price and first exchange opening price against permitted records. Define a consistent exchange-selection rule before comparison. Keep verified zeros, distinguish missing from disputed values and quarantine unresolved conflicts. Publish counts by year, segment and reason. Compare results with and without disputed records as a sensitivity check.

**Exit check** — Replay the fixture twice with identical results, restore a pre-migration database from backup, verify no GMP requests or output even with old cache files, and reproduce label counts from the manifest. If feeds are unavailable, continue offline engineering and mark the missing collection window explicitly.

## Milestone 2 · Stabilize the backend · Weeks 3–4

Use one path for both clients. Keep source adapters in `live/`, validation in `schema.py`, orchestration in `cli/service.py` and I/O in `cli/backend.py`. Inspect the existing bridge in `gui/server/index.mjs` before changing its interface.

| Work package | Acceptance test |
|---|---|
| Define versioned responses for issue list, detail, subscription history, source health and model status | CLI and GUI contract tests agree on identifiers, units, timestamps, missing values and fallback reasons |
| Define source precedence per field, retain provenance and quarantine ambiguous aliases | Two similarly named companies stay separate. Conflicting sources produce an explicit diagnostic |
| Bound timeouts and retries, respect rate limits, implement atomic cache replacement and single-writer refresh | Replay timeout, HTTP 429, malformed markup, partial success and concurrent refresh. Last valid data survives with age and stale flag |
| Separate read-only views from refresh and notification side effects | Opening the GUI never sends alerts. Replaying a successful refresh after restart emits no duplicate alert |
| Add structured diagnostics for latency, freshness, row counts, parser failures and model version | A local health command identifies the failing provider without logging tokens or user identifiers |

**Exit check** — Run a seven-day local soak including at least one bidding session. Require zero silent data-loss events, zero duplicate alerts in replay and correct stale states for every injected outage. Benchmark 100 cached detail reads on a documented machine. Proposed target is p95 under 500 ms for the service excluding process startup. Measure end-to-end CLI and GUI times separately. Extend the soak if there is no live issue.

## Milestone 3 · Validate the model · Weeks 5–8

### A. Build a point-in-time dataset

- Target listing opening return in percentage points, calculated as 100 × (opening price / final offer price − 1). Final offer price is allowed in the label. Features use only prices available by the prediction cutoff.
- Define five cutoffs in IST before building features. Use immediately before bidding opens, session one close, session two close, final bidding close and a fixed time before listing trading begins. Record actual timestamps. Skip unavailable stages and identify coincident cutoffs.
- Join snapshots by observation time at or before cutoff. Use only labels available before training time. Group all records of one issue together. Exclude late corrections from earlier predictions. Mark historical rows lacking reliable availability times separately.
- Add tests that mutate future subscription totals, listing prices and later market data. Earlier feature vectors and predictions must remain unchanged. Use the same feature builder for replay and live inference.

### B. Run controlled experiments

1. In `model/walkforward.py` and `model/evaluate.py`, evaluate expanding chronological folds separately for IN_MAIN and IN_SME. Report sample size, missingness, period and exclusions for every cell. Use 2022–2026 as retrospective evidence only.
2. Compare training-segment median, trailing median, regularized linear model and GMP-free LightGBM on identical rows. Fit preprocessing and interval calibration inside each training window. Select the strongest simple baseline on development folds.
3. Add one feature family per run. Start with category demand and day-to-day changes, then prior market returns, volatility and recent completed IPO outcomes. Test intraday acceleration only after timestamp coverage supports it. Defer RHP valuation and anchor features until dated, permitted inputs exist.
4. Save data hash, code commit, seed, feature list, split dates, predictions, runtime and metrics. Reject features with unstable gains across periods or low live coverage. Start with close-stage results. Reuse the close estimate at pre-listing only if clearly labeled with its original time.
5. Freeze one candidate, baseline and evaluation protocol per eligible cell. Log forecasts privately before outcomes arrive, including failures and abstentions. Never backfill a missed forecast. A changed candidate needs a new prospective cohort.

### C. Decide what can ship

These are proposed engineering thresholds. Freeze them before seeing prospective outcomes. Document any revisions for the next cohort.

| Decision | Required evidence |
|---|---|
| Promote a point forecast | At a predeclared review date, at least 50 new eligible IPOs per segment and stage, predictions on at least 90% of eligible cases, at least 5% relative MAE reduction vs frozen baseline and upper bound of paired 95% confidence interval for MAE difference below zero |
| Show an 80% prediction interval | Point forecast qualifies, observed coverage 75–85%, report uncertainty and width, and interval score improves on historical quantiles |
| Show a gain probability | Separate calibration report and better Brier score than historical prevalence on the same prospective cases |
| Insufficient evidence, stale inputs or incompatible artifact | Display dated historical statistics with sample size or an unavailable reason. Suppress unsupported outputs |

Predeclare one primary comparison before collection, with other cells exploratory until independently confirmed. Bootstrap paired errors by listing week to account for shared market shocks. Assess sample size using development error variability before freezing the protocol. Fifty is a floor and may be insufficient. Avoid repeatedly testing until a result passes. Report errors on all eligible cases with baseline fallback as well as forecast-only cases.

**Exit check** — A clean environment can reproduce the report from authorized inputs. Synthetic tests cover all serving decisions. The prospective log is active, the model card documents limitations and the prior bundle can be disabled without breaking either client. A pending prospective test keeps forecasts off.

## Milestone 4 · Prove usefulness locally · Weeks 9–10

Build only two initial user workflows on the validated backend.

1. **Demand timeline** — Show category changes, observation age, gaps and source. Compare the same elapsed bidding session across issues. Suppress velocity when readings are too sparse.
2. **Historical peers** — Filter by segment, issue size and stage using only earlier completed listings. Show matching criteria, count, return distribution and negative outcomes. Proposed minimum is 20 matches. Explain insufficient coverage instead of widening criteria silently.

Run five local walkthroughs with synthetic data. Ask testers to locate a subscription change, identify stale data and explain whether a displayed number is historical or predicted. Target four of five completing each task unaided. Fix any confusion between past outcomes and forecasts before release.

## Milestone 5 · Open-source release · Weeks 11–12

- [ ] Audit tracked files and Git history for credentials, personal state, logs, datasets, fixtures, generated kernels and model artifacts. Rotate exposed secrets if found. If history cannot be redistributed, publish a clean reviewed export preserving attribution. Keep the original repository intact.
- [ ] Maintain a source matrix covering collection, storage, training, redistribution, attribution and commercial use. Exclude unclear inputs and weights from release. Keep restricted adapters disabled by default. Never load untrusted joblib files.
- [ ] Provide an offline demo with synthetic data, a small training example, expected output and a one-command verification script. Ensure the CLI works without weights, source credentials or alert tokens.
- [ ] Add CONTRIBUTING.md, SECURITY.md, a code of conduct, issue forms, PR checklist, architecture diagram, model card and migration notes. Document Python 3.12+, Node 22.12+, setup and troubleshooting.
- [ ] Run clean-install CI on Linux and Windows, offline pytest, contract tests, GUI build, wheel installation and package-content checks. Run optional live smoke checks separately using permitted sources.
- [ ] Tag a local-first v0.2.0 release after a fresh-clone rehearsal. Include checksums, release notes, known limitations and explicit status for each forecast stage. Keep public forecast distribution subject to a separate regulatory review.

**Contributor launch** — Seed small issues for a synthetic parser fixture, a timestamp edge case, a Windows setup check, an accessibility improvement and a model-report example. Assign each a relevant file, expected behavior and test command. Require reproducible evidence for model changes and provenance for new sources. Review incoming issues weekly.

**First month after launch** — Track voluntary setup reports, time to first successful demo, external merged PRs, issue response time and confirmed data errors. Initial targets are a demo within ten minutes on a documented clean setup, three external contributors and first responses within seven days. Publish a monthly quality report including missed observations and failed model comparisons.

## Release decision

The maintainer records each milestone as pass, blocked or pending with links to evidence. Block public release on unresolved redistribution issues, unsafe defaults, broken clean installs or silent data corruption. Keep unqualified predictions disabled independently. Defer hosted APIs, accounts, mobile apps, paid plans and additional ML frameworks until repeat users identify a concrete need.
