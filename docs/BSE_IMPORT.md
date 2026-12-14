# Local BSE Subscription Import (Task 08G.4)

This command imports an operator-normalized CSV into the separate provider observation store. It does not scrape BSE, call a live endpoint, populate primary IPO snapshots, generate forecasts, or activate an experiment. The operator is responsible for transcription and for preserving the source page's timestamp, issue identity, category, and scope.

For the official discovery paths and current availability limitations, see [Exchange and SEBI acquisition notes](EXCHANGE_ACQUISITION_NOTES.md). The notes do not establish a stable BSE endpoint, historical archive, automated-use permission, timestamp contract, or exchange-versus-consolidated semantics. Confirm those details for the specific source before recording observations.

## Normalized CSV contract

Use a UTF-8 CSV with one header row and at least one data row. Required headers are shown below. Optional headers are `company` and `subscription_multiple`; the latter, when supplied, must agree with `quantity_bid / quantity_offered` within a small tolerance. Quantities are integer shares without commas or decimals. `quantity_offered` must be positive; `quantity_bid` may be zero.

```csv
ipo_id,exchange_id,segment,category,source_timestamp,session_date_ist,semantic_scope,quantity_bid,quantity_offered,denominator_scope,anchor_scope,source_url,company,subscription_multiple
IN_MAIN:EXAMPLE,BSE123,IN_MAIN,qib,2026-01-01T12:30:00+05:30,2026-01-01,bse_exchange_only,100,100,bse_book,excluded,https://www.bseindia.com/ipo/example,Example Industries Limited,1.0
IN_MAIN:EXAMPLE,BSE123,IN_MAIN,rii,2026-01-01T12:30:00+05:30,2026-01-01,bse_exchange_only,200,100,bse_book,excluded,https://www.bseindia.com/ipo/example,Example Industries Limited,2.0
```

This is an illustrative, structurally valid example; replace the identifiers and values with observed source evidence. Use the explicit canonical `ipo_id` and exchange issue ID in every row for the same issue. A file may contain multiple categories and issues, but all rows must belong to exactly one `session_date_ist`. Each source timestamp must include a timezone, be no later than import receipt, and resolve to that IST session date. A given issue/category/scope/source instant may appear only once. An `ipo_id` must keep the same `exchange_id` and `segment` throughout the file and in already stored BSE observations.

`segment` is `IN_MAIN` or `IN_SME`. `category` is one of `qib`, `nii`, `bnii`, `snii`, `rii`, `total`, `employee`, `shareholder`, `policyholder`, or `other`. `semantic_scope` must be `bse_exchange_only`, `consolidated`, or `unknown`; `denominator_scope` and `anchor_scope` are required descriptive labels. Record `unknown` when the source does not establish semantics. Do not assume that a BSE view is exchange-only or consolidated from its URL or page title. Bid/offered quantities and their ratio are retained without inferring a denominator or anchor meaning.

## Preview and apply

Save the CSV locally, then preview it. Preview validates the complete file without creating the private config directory or observation database:

```bash
.venv/bin/ipo research acquire bse ./bse-session.csv --config-dir /secure/private/ipo-radar --json
```

Review all normalized rows, quantities, session, source file SHA-256, URL, semantic scope, and identity. When the transcription is ready to retain, explicitly apply:

```bash
.venv/bin/ipo research acquire bse ./bse-session.csv --config-dir /secure/private/ipo-radar --apply --json
```

Apply writes only to `$CONFIG_DIR/observation_store.sqlite`, using the existing immutable observation and coverage ledgers. Output records `acquisition_mode: local_import`, `provider_state: LOCAL_IMPORT`, the source file digest, actual local receipt/availability time, and operator transcription provenance. Exact replay of the same file deduplicates; a changed same-time observation is retained as a correction. The command makes zero network calls. Validation rejects malformed headers/rows, unsupported labels, ambiguous or future timestamps, multiple IST sessions, duplicate observations, unsafe paths, and inconsistent issue identity before writing any rows.

To inspect retained values offline, use the observation commands:

```bash
.venv/bin/ipo research observations history --ipo-id IN_MAIN:EXAMPLE --provider bse --config-dir /secure/private/ipo-radar --json
.venv/bin/ipo research observations coverage --provider bse --config-dir /secure/private/ipo-radar --json
```

The BSE provider remains unavailable to live `observations collect` and scheduler collection. This import path is a local transcription aid, not an automated BSE adapter or evidence of historical availability. The observation store is private (`0700` config directory and `0600` database); the standard storage backup includes it when present. See [FILING_IMPORT.md](FILING_IMPORT.md) for backup and isolated restore verification commands.
