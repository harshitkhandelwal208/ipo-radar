# IPO Radar coding agent playbook

Give a fresh coding assistant repository access and paste the starter below, replacing 01 with the next ready task. If the assistant cannot read files, attach this guide, the implementation plan and the relevant source and tests. Use one task per reviewable change. Store each handoff in the project issue or pass it directly to the next assistant.

## Copy this starter

```text
Implement task 01 from docs/MODEL_TASK_PROMPTS.md in the current IPO Radar checkout. Follow its shared instructions and handoff format. Read docs/IMPLEMENTATION_PLAN.md and inspect the actual source, tests, git status and previous handoff before editing. Check prerequisites against the checkout. If a prerequisite is incomplete, identify the missing evidence and do only independent work. Implement the change, run the relevant checks, review your diff and report evidence. Do not silently advance to the next task. If you cannot access the repo, request the missing files and never claim execution.
```

## Shared instructions for every task

- Work as the maintainer of a local-first Python 3.12+ project with an existing Node 22.12+ GUI. Paths below are relative to src/ipo_radar unless rooted at the repository by context. Preserve unrelated edits, existing CLI behavior outside scope and compatibility with offline use.
- Read the relevant parts of README.md, docs/MODEL_REPORT.md, docs/DATA_SOURCES.md and NOTICE.md. Distinguish historical reports from current behavior. Prefer extending existing modules over adding services or dependencies.
- Use synthetic fixtures, temporary databases and fake HTTP in automated tests. Never send alerts, upload data, launch a remote job, publish, rewrite Git history or replace a production bundle as part of these tasks. Keep tokens, raw provider payloads and restricted datasets out of patches.
- Add a regression test for each failure mode. Run focused tests with `.venv/bin/python -m pytest -q tests/<file>.py`, then the full suite when feasible. For GUI changes run `(cd gui && npm run build)` with dependencies installed. Check `git diff --check` and inspect untracked files. Record failures and missing prerequisites honestly.
- A test using synthetic data verifies behavior only. Never invent performance, prospective observations, user feedback, data rights or soak results. Label work awaiting real observations as pending. A passed unit test cannot close a live evidence requirement.

## 01 · Establish the baseline

Read pyproject.toml, gui/package.json, tests/conftest.py, tests/model_synth.py and the model report. Record commit, tool versions, current test/build outcomes, data availability and reproducible input hashes without private paths. Record stage and segment counts if authorized inputs are present. Create a reusable synthetic IPO fixture spanning opening, revised bids, a missing category, a true zero, close and listing. Add offline CI for pytest and the GUI build using existing package managers. Separate dependency installation from offline test execution. Validate from a clean temporary checkout or document gaps. Deliver a baseline record, fixture, CI configuration and a list of pre-existing failures.

## 02 · Capture reproducible snapshots · Requires 01

Trace live/snapshots.py, live/keys.py, live/merge.py and the SQLite lifecycle. Extend the existing store with a versioned additive migration. Preserve old readings and mark unknown timestamp provenance. Store stable issue and exchange IDs, category, unit, provider, source time if known, UTC observation time, IST session and fetch/revision identity. Preserve corrections as later events. Deduplicate retries without deleting unchanged readings from distinct fetches. Add deterministic as-of reads, immutable Parquet export and a manifest with content hashes and coverage gaps. Document the local collection and backup/restore procedure. Test migration twice, rollback on failure, replay, out-of-order corrections, extended sessions and late arrivals. Verify an earlier query cannot see a later correction. Start a coverage ledger as soon as authorized collection begins.

## 03 · Retire GMP end to end · Requires 01–02

Inventory references across Python, GUI, alerts, schema, exports, training, model design and generated Kaggle template. Remove requests, features, constraints, blending, display fields and alerts. Version caches and model contracts. Ignore old fields on import and refuse incompatible bundles before inference. Keep historical audit records separate and label old reports. Update README and replace obsolete assertions with tests that inject legacy caches and payloads. Use mocked HTTP to prove no removed provider endpoint is requested. Verify CLI, GUI and notification payloads contain no GMP values. Explain every remaining active-code reference. Do not edit archived results to appear GMP-free.

## 04 · Audit training labels · Requires 01–03

Trace the India data builder and zero policy through tests/test_build.py and source documentation. Specify exchange selection and source priority before evaluating changes. Reconstruct opening return as 100 × (listing open / final offer price − 1). Retain verified flat listings. Separate placeholders, missing prices, invalid denominators, duplicates and unresolved conflicts. Preserve raw inputs privately. Generate a reproducible aggregate audit by year, segment and reason with before/after counts. Investigate the previously blanked 389 opening returns without assuming all were valid. Test each category, rounding and conflicting exchanges. Keep disputed rows out of primary training and report sensitivity separately. If evidence is unavailable, report unresolved counts.

## 05 · Harden the backend · Requires 02–04

Trace cli/backend.py, cli/service.py, live/_http.py, live/health.py, live/merge.py, alerts and gui/server/index.mjs. First define versioned contracts for list, detail, timeline, source health and model availability. Then implement bounded retries, rate-limit handling, atomic cache updates, coordinated refresh and explicit stale/error states. Keep client reads free of notification side effects. Add redacted local diagnostics. Test simultaneous refresh, restart, timeout, 429, malformed data, ambiguous aliases, missing model and partial outage. Compare both clients against identical fixtures. Supply a repeatable 100-read benchmark and seven-day soak checklist from milestone 2. Record observed timings separately from targets. Split contract and reliability changes into separate patches if needed.

## 06 · Build leakage-safe features · Requires 02–05

Inspect model/features.py, model/predict.py and model/walkforward.py. Define precise IST cutoff rules for pre-open, day one, day two, close and pre-listing. Handle shortened, extended and coincident stages. Use observed-at times for as-of joins and label availability for training eligibility. Keep historical records with unknown availability separate. Share feature code between replay and inference. Do not infer earlier demand from final totals. Test that changing later prices, subscriptions, corrections and market closes leaves earlier inputs and predictions unchanged. Deliver a feature dictionary with source, unit, earliest availability, missingness policy and coverage by stage. Prove offline/live parity on the lifecycle fixture.

## 07 · Benchmark and train on CPU · Requires 04–06

Inspect model/evaluate.py, walkforward.py, train.py, metrics.py, fitting.py and release.py. Start with India close-stage data, then report each segment and stage separately. Use expanding chronological development folds. Treat 2022–2026 as previously inspected. Compare segment median, trailing median, regularized linear regression and GMP-free LightGBM on identical eligible rows. Fit preprocessing, tuning and calibration inside training windows. Evaluate demand, market context and recent IPO outcomes one family at a time. Log exclusions and missingness. Use fixed seeds and bounded CPU threads. Time a single fold before larger searches. Write only to a fresh scratch directory. Save a reproducible run manifest, paired predictions, MAE in percentage points, coverage, interval width, runtime and failure cases. If no candidate beats the baseline, retain the baseline. Do not promote weights.

## 08 · Freeze and monitor the candidate · Requires 07

Implement an append-only private prediction ledger with issue, cutoff, observed inputs hash, model version, baseline, prediction, abstention reason and later outcome link. Freeze the primary segment/stage, cohort start, sample-size rationale, review date and metrics before collecting qualifying outcomes. Earlier snapshots are development evidence only. Prevent backfills and duplicate records. Implement the exact milestone 3 decision table in docs/IMPLEMENTATION_PLAN.md including paired listing-week bootstrap, separate interval and probability gates and fallback behavior. Test every threshold boundary, insufficient weeks, zero baseline error, stale data and incompatible bundles. A new candidate starts a new cohort. Deliver a model card, machine-readable decision report and rollback test. Keep unqualified outputs disabled.

## 09 · Validate two local workflows · Requires 05–08 tooling

Use the existing CLI and GUI. Build category timelines that disclose age, missing readings and source. Suppress unsupported velocity. Add historical comparisons using earlier completed issues at the same stage and segment with documented size matching. Require 20 matches and explain smaller samples. Test 19 vs 20, missing data, ties and exclusion of future listings. Keep historical results distinct from forecasts. Provide a five-person walkthrough script and record actual feedback only when available. Defer redesign and hosting.

## 10 · Prepare the open-source release · Requires 01–09

Audit tracked files, distribution contents and history, especially models/, Kaggle uploads, logs and fixtures. Report sensitive findings by path and category without quoting secrets. Create a licensing matrix separating code, data, training, weights and redistribution. Prepare a clean export manifest excluding uncertain artifacts. Provide synthetic offline demo and training commands, Linux and Windows CI, wheel smoke tests, contributor and security guides, issue templates, model card, architecture notes and proposed release notes. Rehearse a fresh install without private files. Prepare five beginner issues with target files and test commands. Record pass, pending or blocked for every release criterion. Do not publish or tag. Forecast evidence may remain pending only if those outputs are disabled.

## Independent review prompt

```text
Review the completed task against docs/MODEL_TASK_PROMPTS.md and docs/IMPLEMENTATION_PLAN.md. Read the diff, relevant unchanged call sites and prior handoff. Independently run focused offline checks. Look for data leakage, real zero loss, silent stale data, incompatible artifacts, unintended network calls and licensing issues. Report findings by severity with file and line, reproduction, impact and smallest fix. Separate observed defects from unverified risks. Give a pass, pending or blocked decision and identify the next ready task. Do not edit files.
```

## Required handoff

```text
Task number and status
Starting commit and relevant prior changes
Files changed and user-visible behavior
Exact commands run and results, including failures
Acceptance criteria with evidence or pending reason
Data/schema changes and rollback procedure
Remaining risks and deferred real-world checks
Next ready task and prerequisites
```

## CPU smoke test for task 07

From the repository root with a configured environment and authorized history table, verify flags first. This smoke test alone does not measure model quality.

```bash
.venv/bin/ipo train --help
scratch_dir="$(mktemp -d)" && .venv/bin/ipo train --quick --out-dir "$scratch_dir"
```

The existing Kaggle job disables GPU and internet. Its remote workflow uploads data and can replace the local bundle after verification. Keep routine experiments local. The current default evaluation command rewrites docs/MODEL_REPORT.md, so use an isolated checkout or implement an explicit scratch report destination first.
