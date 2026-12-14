# Local Prospectus Filing Import (Task 08G.4)

This workflow records operator-transcribed issue terms from a locally obtained statutory filing. It is offline and separate from snapshots, provider observations, forecasts, model features, alerts, experiment activation, and promotion decisions. Importing a document does not make its terms authoritative or independently verified.

For official source discovery context and availability limitations, see [Exchange and SEBI acquisition notes](EXCHANGE_ACQUISITION_NOTES.md).

## Prepare a manifest and PDF

Place one PDF beside a UTF-8 JSON manifest. `pdf_path` must be the PDF basename (no directory components); the SHA-256 must be computed from the exact local PDF bytes. Use an issuer and `ipo_id` consistent with your research identity convention.

```json
{
  "schema_version": 1,
  "ipo_id": "IN_MAIN:EXAMPLE",
  "issuer_name": "Example Industries Limited",
  "filing_type": "RHP",
  "source_url": "https://www.sebi.gov.in/filings/example-rhp.pdf",
  "pdf_path": "example-rhp.pdf",
  "sha256": "REPLACE_WITH_64_HEX_SHA256_OF_THE_PDF",
  "published_at": "2026-12-10T12:00:00+05:30",
  "issue_terms": {
    "price_band_low": {"value": 100, "unit": "INR", "page": 12},
    "price_band_high": {"value": 110, "unit": "INR", "page": 12},
    "issue_size": {"value": 500, "unit": "INR_crore", "page": 35},
    "fresh_issue": {"value": 400, "unit": "INR_crore", "page": 35},
    "offer_for_sale": {"value": 100, "unit": "INR_crore", "page": 35},
    "face_value": {"value": 10, "unit": "INR", "page": 12},
    "lot_size": {"value": 135, "unit": "shares", "page": 14},
    "open_date": {"value": "2026-12-15", "unit": "date", "page": 14},
    "close_date": {"value": "2026-12-17", "unit": "date", "page": 14},
    "listing_date": {"value": "2026-12-22", "unit": "date", "page": 14}
  }
}
```

The example values are illustrative; replace them with what the cited filing states. Supported `filing_type` values are `DRHP`, `RHP`, `PROSPECTUS`, and `ADDENDUM`, mapped to `draft`, `red_herring`, `final`, and `amendment`. Supported terms are price-band low/high, issue price, issue size, fresh issue, offer for sale, face value, lot size, open date, close date, and listing date. Financial values must be positive finite numbers. Price and face-value terms require `INR`; lot size requires an integer and `shares`; issue size, fresh issue, and offer for sale accept `INR` or `INR_crore`; dates use ISO `YYYY-MM-DD` and unit `date`.

Every term needs evidence for a one-based printed PDF page. Supply `page` inside the term as above, or use the alternate `page_evidence` mapping when page evidence is kept separate. A recorded page number is an operator assertion: the importer does not parse the PDF, verify the page contents, or check that a term appears there. The importer records `transcription: operator_transcribed` and `pdf_contents_independently_verified: false` for this reason.

`source_url` documents provenance only; it must be a public HTTP(S) URL without credentials or query parameters. The importer does not open that URL, download a filing, validate availability, or determine whether the local PDF is the latest or applicable version. It checks that the adjacent file looks like a PDF, has a matching SHA-256, and is safely readable. The digest protects local byte identity; it is not proof of issuer, source, publication date, completeness, or accuracy. `published_at` must include a timezone and cannot be later than the actual local import receipt time.

## Preview, then apply

From the repository root, pass the manifest path. Omit `--apply` to validate and preview without creating storage or writing a record:

```bash
.venv/bin/ipo research acquire filing ./example-rhp.json --config-dir /secure/private/ipo-radar --json
```

Review the returned record, issuer identity, filing stage, term values, explicit units, pages, source URL, hash, and timestamps. If correct, explicitly append the revision:

```bash
.venv/bin/ipo research acquire filing ./example-rhp.json --config-dir /secure/private/ipo-radar --apply --json
```

The `--config-dir` must be a private directory with mode `0700`; the importer creates it when needed. The filing database is `$CONFIG_DIR/filing_import.sqlite`, created with mode `0600`. Symlink paths, wrong ownership, non-regular files, unsafe permissions, malformed or duplicate-key JSON, unsupported fields, mismatched hashes, invalid dates/units/pages, and conflicting issuer identity for an existing `ipo_id` are refused. The importer makes no network calls in either mode. Dry-run does not initialize the database or mutate directories; `--apply` writes only to the separate filing store.

Exact consecutive repeats of the same normalized manifest return `duplicate` and do not append another revision. A changed manifest appends a new immutable revision. Thus A → B → A becomes revisions 1, 2, and 3; earlier PDF bytes and records remain retained. An existing `ipo_id` cannot be reused for a different issuer name (case-insensitive comparison).

## Inspect revision history

History is read-only, offline, and does not initialize a missing store:

```bash
.venv/bin/ipo research acquire filing-history --ipo-id IN_MAIN:EXAMPLE --config-dir /secure/private/ipo-radar --json
```

Each record includes `revision`, manifest digest, `received_at`, and `available_at`. These are local evidence-availability timestamps, not filing publication times. History reports `network_calls: 0` and `offline_only: true`.

## Retention and backup

The PDF bytes are stored privately inside `filing_import.sqlite` alongside each immutable revision. Keep the config directory private. `ipo research storage backup` includes `filing_import.sqlite` and `observation_store.sqlite` when either store is present, using SQLite's online backup API so committed WAL content is included. Its restore verification checks filing record/PDF hashes and revisions, plus observation integrity, in an isolated temporary location. Absent optional stores are not initialized. After an import, create a backup and verify that bundle before relying on retained evidence:

```bash
.venv/bin/ipo research storage backup --config-dir /secure/private/ipo-radar --json
.venv/bin/ipo research storage verify-restore --config-dir /secure/private/ipo-radar --json
```

The backup output identifies the bundle; pass its path using `--backup-bundle` when verifying a specific bundle. Preserve old revisions; the importer deliberately provides no editing or deletion path.
