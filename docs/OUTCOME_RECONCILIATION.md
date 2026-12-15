# Listing Outcome Reconciliation

Use the private research CLI to match a verified listing outcome to a forecast without changing the forecast. The [store](../src/ipo_radar/live/outcomes.py) adds outcome tables to a research database. [Source adapters](../src/ipo_radar/live/outcome_sources.py) normalize exchange, price and timing evidence.

## Try the isolated demo

From the checkout with the project environment installed, run

```bash
.venv/bin/ipo research outcomes demo --json
```

The demo creates a temporary ledger. It records a close forecast, reuses it before listing, selects NSE for a dual-listed issue, and revises a synthetic return from 22% to 23%. Look for `integrity_verified: true`, two history events, one primary evaluation pair and one pre-listing reuse. The demo also tests backup and restoration. Neither the example nor its forecasts count toward a live cohort.

## Inspect or preview evidence

```bash
ipo research outcomes status --json
ipo research outcomes pending --json
ipo research outcomes verify --json
ipo research outcomes quarantine --unresolved-only --json
ipo research outcomes history IPO_ID --json
ipo research outcomes show IPO_ID --resolution-mode as_originally_observed --json
ipo research outcomes show OUTCOME_ID --json
ipo research outcomes reconcile --fixture path/to/observations.json --dry-run --json
ipo research outcomes export --aggregate-only --json
```

Replace identifiers and paths with local values. Read commands and previews do not collect data. To write fixtures, specify an isolated database with `--db` and omit `--dry-run`. The [CLI](../src/ipo_radar/cli/commands/outcomes.py) refuses fixture writes to the configured research ledger. Use a separate, already registered synthetic issue for linkage tests. The demo handles registration automatically. Each submission commits separately, so retries of a partially processed batch must keep the same evidence identifiers.

JSON accepts a list of observations or an object with an `observations` list. CSV and Parquet accept one observation per row. Here is a synthetic JSON example.

```json
[{
  "provider": "nse",
  "provider_record_id": "synthetic-001",
  "canonical_ipo_id": "IN_MAIN:EXAMPLE",
  "company_name": "Example Ltd",
  "market_segment": "IN_MAIN",
  "symbol": "EXAMPLE",
  "exchange": "NSE",
  "issue_exchange": "NSE",
  "listing_date": "2026-12-08",
  "final_issue_price": 100,
  "px_open": 122,
  "source_published_utc": "2026-12-08T04:30:00Z",
  "observed_at_utc": "2026-12-08T04:35:00Z",
  "timestamp_provenance": "exchange_timestamp"
}]
```

Aggregate exports omit row data. Use a new file for `--out`. Use `--experiment-id` to restrict exports to the experiment's IPOs and linked predictions. An IPO can be shared across experiments.

## Reconciliation lifecycle

An IPO is registered under a canonical identity and advances through append-only states such as `AWAITING_LISTING`, `LISTING_RESCHEDULED`, `AWAITING_PRICE_DISCOVERY`, `OUTCOME_OBSERVED`, `OUTCOME_VERIFIED`, `OUTCOME_QUARANTINED`, `OUTCOME_REVISED`, `FORECAST_LINKED`, `LISTING_CANCELLED`, `LISTING_SUSPENDED`, or `OUTCOME_UNAVAILABLE`. State changes are validated; the history retains prior states.

Input observations are normalized, fingerprinted, and checked for identity, dates, timestamps, currency/unit, exchange, prices, and OHLC consistency. Accepted labels are calculated from final issue price and opening price using decimal arithmetic at percentage precision. Outcomes then link many-to-one to committed forecast IDs; each link records the forecast and outcome checksums, revision, temporal eligibility, and evaluation-denominator flags. A listing event can therefore be compared with forecasts from multiple experiments or stages without changing those forecasts.

## Integrity and interpretation

Records use canonical SHA-256 checksums and immutable SQLite update/delete guards. `outcomes verify` checks records, revision chains, links, and database integrity. These local hashes detect accidental or inconsistent edits but are not a cryptographic witness against a privileged operator who can rewrite the database and recompute hashes. Evaluation must use the eligible link flags and the selected revision mode; an observed or quarantined candidate is not automatically a verified evaluation label.

The schema tables and fields are listed in [`OUTCOME_DATA_DICTIONARY.md`](OUTCOME_DATA_DICTIONARY.md). Source acceptance is in [`OUTCOME_SOURCE_POLICY.md`](OUTCOME_SOURCE_POLICY.md), manual disposition in [`OUTCOME_QUARANTINE.md`](OUTCOME_QUARANTINE.md), and correction semantics in [`OUTCOME_REVISION_POLICY.md`](OUTCOME_REVISION_POLICY.md).
