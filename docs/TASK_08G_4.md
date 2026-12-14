# Task 08G.4 — Offline BSE and Prospectus Evidence Acquisition

## Scope and outcome

Task 08G.4 adds two explicit, offline paths for operator-supplied evidence: normalized BSE subscription observations and locally retained statutory filing documents with transcribed issue terms. These paths preserve local provenance and availability timestamps in private stores. They do not scrape BSE or SEBI, populate primary market snapshots, feed features or forecasts, change experiment state, or make promotion decisions.

## Operator documentation

- [BSE normalized CSV import](BSE_IMPORT.md): CSV contract, preview/apply workflow, validation, history, and source limitations.
- [Prospectus filing import](FILING_IMPORT.md): manifest v1, page and unit evidence, preview/apply, immutable revisions, and backup procedure.
- [Exchange and SEBI acquisition notes](EXCHANGE_ACQUISITION_NOTES.md): source discovery context and availability uncertainties.
- [Task handoff](handoffs/TASK_08G_4.md): implementation files, behavior, and scope boundaries.

## Implemented paths

- `ipo research acquire bse <csv> [--apply]` validates the entire normalized file before appending rows to `observation_store.sqlite`. It requires one IST source session, explicit issue identity and semantic scope, integer share quantities, and valid source timestamps. It records the file digest, local import mode, operator transcription provenance, and actual availability time. Exact replay deduplicates; changed same-time evidence is preserved as a correction. BSE remains unavailable to live collection.
- `ipo research acquire filing <manifest.json> [--apply]` validates an adjacent PDF against its SHA-256 and a schema-versioned manifest, then appends a private immutable record and PDF bytes to `filing_import.sqlite`. It records term-level page/unit claims, publication and actual receipt/availability timestamps, and explicitly marks the content as operator-transcribed and not independently verified. Consecutive identical manifests deduplicate; changed manifests append revisions.
- `ipo research acquire filing-history --ipo-id <id>` reads filing revisions offline without initializing storage.
- `ipo research storage backup` now includes optional `observation_store.sqlite` and `filing_import.sqlite` when present. The online SQLite backup includes committed WAL content; `storage verify-restore` checks hashes, records, and counts in isolated temporary storage. Missing optional stores are not created.

## Limits and status

BSE import does not establish an API, automated acquisition permission, historical retention, update cadence, or whether an observed view is exchange-only or consolidated. Those semantics must come from the operator's source evidence; unknown values must remain `unknown`. The filing importer does not fetch or parse source documents, check page contents, independently verify transcription, or establish that a filing is latest or applicable. Hashes establish local byte integrity only.

Import commands are offline and separate from forecasts, primary snapshots, alerts, feature generation, experiment activation, and promotion. No real BSE CSV or prospectus was imported for this task. No live collection or experiment activation was performed. Automated acquisition and historical training use remain outside scope.

Regression coverage is in `tests/test_bse_import.py`, `tests/test_filing_import.py`, `tests/test_acquisition_cli.py`, and `tests/test_acquisition_backup.py`. No live source access is required by these tests.
