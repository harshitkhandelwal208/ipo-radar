# Outcome Revision Policy

Verified outcome events are immutable. When better authoritative evidence corrects a listing result, append a new revision that references the prior event; never edit the old row or a committed forecast. Revision handling is implemented by `OutcomeStore.revise_outcome()` in [`outcomes.py`](../src/ipo_radar/live/outcomes.py).

Each revision has a monotonically increasing per-IPO `revision_seq`, a `supersedes_outcome_id`, an explicit `revision_reason`, new source observations, and a fresh checksum. The chain is validated for missing parents, cycles, and conflicting identities. Idempotency keys prevent accidental duplicate commits. Forecast-to-outcome links preserve the specific linked revision and both record checksums; a later revision does not silently rewrite an earlier link.

For reporting, select a consistent interpretation:

- `latest`: use the latest verified revision available in the ledger for current corrected results.
- `as_originally_observed`: retain the original event to reproduce what was first verified.
- `as_of_utc`: restrict the selected history to evidence recorded by the requested UTC instant where supported.

Use `ipo research outcomes show IPO_ID --resolution-mode as_originally_observed --json` to select the original verified event. Looking up a specific outcome ID pins that exact revision. Both `show` and `history` accept `--as-of-utc` and include records committed at the requested instant. Links must belong to the displayed revision. Future corrections, links, states and quarantine decisions must not affect an earlier view.

Forecasts use a stricter boundary. Build the baseline history for each prediction timestamp using `build_causal_baseline_history_frame(as_of_utc=...)`. For prospective inputs, the outcome must be available, ingested and committed **before** the cutoff. A correction committed exactly at the cutoff leaves the previous revision in force. The historical regime features use the same availability rule. Each selected outcome ID identifies its immutable revision and is included in the baseline fingerprint. The original forecast keeps the history it used.
