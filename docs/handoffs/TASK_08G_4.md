# Task 08G.4 Handoff — Offline BSE and Filing Imports

## Deliverable

Task 08G.4 provides offline, operator-driven acquisition of BSE subscription observations and statutory filing evidence. It preserves acquisition mode and provenance in private stores while keeping these records outside primary snapshots, model features, forecasts, live collection, alerts, activation, and promotion.

## Implementation files

- `src/ipo_radar/live/bse_import.py` — strict normalized CSV validation, session and identity checks, source-file hashing, dry-run/apply behavior, and append into the separate observation store.
- `src/ipo_radar/live/filing_import.py` — manifest/PDF validation, checksum and page/unit evidence, immutable revision history, duplicate handling, private PDF retention, and read-only history.
- `src/ipo_radar/cli/commands/acquire.py` — `acquire bse`, `acquire filing`, and `acquire filing-history` commands; preview is the default and persistence requires `--apply` for imports.
- `src/ipo_radar/live/backup.py` — optional online backups and isolated restore verification for `observation_store.sqlite` and `filing_import.sqlite` when present.

## Operator references

- [BSE import guide](../BSE_IMPORT.md)
- [Filing import guide](../FILING_IMPORT.md)
- [Exchange and SEBI acquisition notes](../EXCHANGE_ACQUISITION_NOTES.md)
- [Task summary](../TASK_08G_4.md)

## Boundaries and evidence limits

BSE rows are operator-normalized; the importer neither fetches BSE data nor infers denominator or anchor semantics. One file contains one IST source session. Source/API stability, historical retention, automated-use terms, and exchange-versus-consolidated meaning remain unestablished by the import implementation.

Filing terms and PDF page references are operator-transcribed assertions. The importer validates local PDF structure and bytes against a hash but does not parse page contents or independently verify the issuer, source, latest filing stage, or term values. Local publication and actual availability timestamps are distinct. Both stores are private and separate; the standard storage backup includes each optional store if it exists and verifies its retained data in an isolated restore.

No real BSE observations or prospectus filings were imported for this task. No live source access, forecasts, experiment activation, or promotion decision was performed. Regression tests cover isolated import, validation, CLI, and backup behavior; this handoff does not claim a live acquisition result.

## Verification

The baseline run of `env -u TERM .venv/bin/python -m pytest -q --tb=short` passed all 956 existing tests in 757.98 seconds. It started before the acquisition changes were complete.

The following integration run passed 140 tests in 57.51 seconds, including the four new test modules.

```bash
env -u TERM .venv/bin/python -m pytest -q tests/test_bse_import.py tests/test_filing_import.py tests/test_acquisition_cli.py tests/test_acquisition_backup.py tests/test_observation_store.py tests/test_observation_collection.py tests/test_observation_cli.py tests/test_task08b_2.py --tb=short
```

The four protected artifact hashes matched the baseline. Git whitespace checks and the home-path scan passed. The baseline and integration runs overlap and do not represent a single run of the expanded suite.
