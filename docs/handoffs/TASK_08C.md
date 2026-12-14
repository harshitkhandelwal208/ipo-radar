# Task 08C · Offline listing outcome reconciliation

## Scope

Started from `5994bec` with uncommitted 08B.2 and partial 08C work already present. The existing CLI and tests referred to different provider, submission and result interfaces. The earlier draft also used the scheduled listing time in some historical feature calculations, even when the actual outcome was available later.

This handoff covers offline code, isolated SQLite fixtures and a synthetic lifecycle. There are no live outcome observations from this work. Model selection, performance monitoring and release decisions are outside 08C.

## Implementation

- [Source inputs](../OUTCOME_SOURCE_POLICY.md) and [reconciliation](../OUTCOME_RECONCILIATION.md) use `live/outcome_sources.py` and `live/outcomes.py`. The research database gets an additive version 1 outcome schema. Its nine tables are listed in the [data dictionary](../OUTCOME_DATA_DICTIONARY.md). Identity conflicts, unreliable timing and unsupported prices go to quarantine.
- [Manual review](../OUTCOME_QUARANTINE.md) and [corrections](../OUTCOME_REVISION_POLICY.md) preserve prior evidence. Approval and its corresponding outcome write share one transaction. A correction refers to its predecessor. Concurrent writers cannot both supersede the same event. A history query hides later links, states and quarantines.
- `live/forecast_ledger.py`, `live/backup.py` and `live/readiness.py` include outcome verification, restore checks and aggregate inspection. Read-only inspection handles active SQLite WAL snapshots without copying a changing database and WAL separately.
- `model/features.py` and `model/walkforward.py` share availability logic. `model/baselines.py` and `model/research_bundle_07d.py` retain revision IDs in private provenance. A causal history view must be built for the prediction cutoff. Equal-time corrections preserve the prior version. Unavailable prospective timestamps cannot silently default to historical schedule times.
- `cli/commands/outcomes.py` registers under `ipo research outcomes` via `cli/commands/research.py`. Fixture imports require an isolated destination. Aggregate exports create a new private file and refuse overwrites. Existing production endpoints remain separate.
- Experiment summaries restrict issue counts to the selected cohort, preserve missed windows without predictions and distinguish a reused close from an independent evaluation pair.

## Verification

Run from the repository root with project dependencies installed.

```bash
env -u TERM .venv/bin/python -m pytest -q tests/test_task08c.py tests/test_outcome*.py --tb=short
env -u TERM .venv/bin/python -m pytest -q --tb=short --ignore=tests/test_task08c.py --ignore=tests/test_outcomes.py --ignore=tests/test_outcome_cli.py --ignore=tests/test_outcome_feedback.py
.venv/bin/ipo research outcomes demo --json
.venv/bin/ipo research scheduler verify --days 10 --json
.venv/bin/ipo research scheduler fault-inject --json
node --test gui/server/index.test.mjs
npm --prefix gui run build
git diff --check
```

For a single run of every Python test, use `env -u TERM .venv/bin/python -m pytest -q --tb=short`. All 853 collected tests passed across two runs. The broader run started during integration before the new feedback tests existed. The commands above explicitly separate them for repeatability.

- 815 existing Python tests passed in 749.18 seconds.
- 38 outcome tests passed in 11.34 seconds after the final changes. They cover the provider and store lifecycle, concurrency, revision and quarantine history, baseline feedback, CLI isolation, and corruption detection.
- A separate overlapping run of the ledger, calibration, point-in-time, model baseline, label audit, runtime and outcome suites passed 90 tests in 378.07 seconds.

- The synthetic demo verified the initial 22% return, its 23% revision, one independent evaluation pair, one pre-listing reuse and successful backup restoration. No provider calls occurred.
- The scheduler simulation passed 36 of 36 checks across 11 virtual days with the real research bundle. All 13 isolated fault scenarios passed. Neither run counts as a real soak.
- All four GUI server tests passed with local loopback access. The sandbox initially denied the temporary listener. The TypeScript and Vite production build passed.
- The four SHA-256 values matched the 08B.2 reference values for the production bundle, audited Parquet, research bundle and research manifest. No weights or training data were replaced.

## Operations and recovery

Use the [backup and recovery guide](../DISASTER_RECOVERY.md) before adding outcome tables to any operational ledger. Preserve existing forecasts and all revisions. If an upgrade fails, stop writers, restore into isolated storage and verify counts, integrity and checksums before resuming. Avoid restoring an older database over newer prospective evidence.

Task 08D can develop private monitoring against the synthetic fixtures. Keep real collection, activation and any public forecast release separate. An authorized source adapter, verified issue mapping and actual publication timing are prerequisites for real reconciliation. The exchange provider is a disabled interface. No live feed adapter was activated. Review and revision are store APIs. There is no manual approval CLI. Use the original frozen experiment criteria for future evaluation.
