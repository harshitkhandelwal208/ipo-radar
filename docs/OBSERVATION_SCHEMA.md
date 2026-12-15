# Observation Schema

The private SQLite ledger stores source observations and provider-cycle coverage separately. Schema version is currently `1`; the parser identifies itself as `08g.3-observation-v1`. Records are append-only and immutable. Exact repeats deduplicate by a locally derived fingerprint; corrections and late arrivals append as distinct events.

## Observation fields

Each accepted category reading includes:

| Field | Meaning |
|---|---|
| `provider`, `source` | Source identity (`nse` or `chittorgarh`); never inferred from another source. |
| `ipo_id`, `provider_ipo_id`, `stable_identity` | Provider identity and available exchange/issue/company/date attributes. IDs from different providers are not guaranteed to match. |
| `category`, `value`, `unit` | Subscription category, finite nonnegative value, and currently `x`. |
| `source_time`, `original_source_timestamp` | Explicit provider timestamp normalized to UTC plus the original timestamp representation. |
| `observed_at_utc`, `available_at_utc` | Local acquisition/availability time in UTC. This is distinct from source time. |
| `session_date_ist` | IST date of the collection cycle. |
| `semantic_scope`, `consolidation_scope` | `nse_single_exchange` or `consolidated` as declared by adapter. These scopes are not interchangeable. |
| `exchange`, `exchange_id`, `segment` | Exchange and segment metadata when exposed. |
| `timestamp_provenance` | `provider_explicit` for source timestamps accepted by this adapter. |
| `denominator_scope`, `anchor_scope` | Provider-reported scope and anchor reconciliation status; currently unreconciled/unknown. |
| `event_kind`, `revision_id`, `fingerprint` | Observation, correction, or late-arrival classification and immutable identity/checksum fields. |
| `parser_version`, `schema_version`, `observation_mode`, `acquisition_mode` | Parser/schema provenance, `MODE_C_OBSERVATION_ONLY`, and acquisition channel (`live_http` or `injected_provider`). These modes are isolated from each other for revision and deduplication. |
| `payload`, `provenance`, `source_fingerprint` | Preserved evidence and adapter metadata. Payload quantity fields remain null with an explicit missing reason when not exposed. |

## Provider-cycle coverage

Every provider attempt appends a cycle record, including failed or empty attempts. It carries `fetch_id`, `observed_at_utc`, provider state and redacted failure reason, acquisition mode, accepted/inserted/duplicate/revision/late-arrival/rejected/unknown counts, rejection reasons, source-time bounds, `coverage_details`, and a request checksum. Coverage details include the IPO/category counts, segment counts, semantic coverage scope, unsupported BSE-only status where applicable, adapter parse/skip statistics, and per-category missing reasons. A collection with no usable readings can therefore still provide evidence of an attempted cycle.

Acquisition mode is part of observation identity for retry handling and provider history. A live HTTP reading and an injected/test reading with otherwise matching fields are retained independently. For a source timestamp in the same provider, issue, category, scope, and acquisition mode, exact consecutive repeats deduplicate; changed values append corrections. A sequence A→B→A appends the final A as a new correction rather than suppressing it as a duplicate of the first A.

The ledger is not a reconciled IPO master. Preserve provider identity and scope when joining or comparing. See [OBSERVATION_DATA_QUALITY.md](OBSERVATION_DATA_QUALITY.md) for missingness and timing rules.
