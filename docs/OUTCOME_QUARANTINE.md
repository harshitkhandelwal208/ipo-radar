# Outcome Quarantine and Review

Quarantine preserves evidence that cannot safely become a verified label. A quarantined submission does not overwrite an existing event, does not count as a verified outcome, and cannot be resolved by changing or deleting the original quarantine row. Review APIs and records are implemented in [`outcomes.py`](../src/ipo_radar/live/outcomes.py); operator views are `ipo research outcomes quarantine` and `history`.

## Reason code guide

| Code | Typical reason |
|---|---|
| `UNKNOWN_IPO_IDENTITY`, `AMBIGUOUS_ALIAS` | No unique canonical issue match. |
| `EXCHANGE_MISMATCH`, `MARKET_SEGMENT_MISMATCH`, `SYMBOL_MISMATCH`, `ISIN_MISMATCH` | Supplied identity fields conflict with registered issue metadata. |
| `MISSING_FINAL_ISSUE_PRICE`, `MISSING_OPENING_PRICE`, `INVALID_NUMERIC_VALUE`, `INVALID_CURRENCY_OR_UNIT`, `INVALID_OHLC`, `PLACEHOLDER_ZERO` | Price evidence is missing or invalid. |
| `CONFLICTING_OPENING_PRICES`, `CONFLICTING_ISSUE_PRICES`, `DUPLICATE_CONFLICT` | Multiple observations cannot be reconciled within policy. |
| `LISTING_DATE_MISMATCH` | Listing date is missing, contradictory, before issue close, or unapproved reschedule. |
| `UNKNOWN_TIMESTAMP_PROVENANCE`, `OUTCOME_BEFORE_PREDICTION` | Availability time cannot be trusted or precedes the forecast cutoff. |
| `CORRUPT_FORECAST_RECORD` | A target forecast fails integrity validation. |
| `UNVERIFIED_REVISION` | Correction lacks required explicit review/reason/evidence. |

## Manual resolution

Reviewers may approve, reject, or supersede a quarantined candidate through the store's resolution API. Each decision requires a reviewer and reason; evidence references are retained. The resolution is append-only and tied to the original quarantine ID. Approval must satisfy normal identity, price, exchange, and temporal checks; it does not waive validation. A correction to an already verified outcome uses the revision process in [`OUTCOME_REVISION_POLICY.md`](OUTCOME_REVISION_POLICY.md).

Do not use quarantine to record a guessed return or to force an evaluation inclusion. Review `candidate_details` and source provenance, resolve only with traceable evidence, then run `ipo research outcomes verify --json` and inspect history. Aggregate exports omit row-level private data.
