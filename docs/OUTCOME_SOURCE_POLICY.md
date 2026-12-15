# Listing Outcome Source Policy

Outcome labels are based on listing-day exchange price facts and attributable source evidence. The source abstraction is [`outcome_sources.py`](../src/ipo_radar/live/outcome_sources.py); validation and source ordering are implemented in [`outcomes.py`](../src/ipo_radar/live/outcomes.py).

## Permitted inputs

Supported source categories are exchange listing information (`NSE`, `BSE`), official exchange announcements, authorized historical feeds, and validated local CSV/JSON/Parquet imports. Synthetic observations are suitable for isolated demos and tests only. Live provider access is disabled unless separately and explicitly authorized; CLI reconciliation itself reads only the supplied local fixture.

Unofficial grey-market premium (GMP), expected listing estimates, and scraped speculation are excluded as outcome evidence. Raw HTML/JSON payloads are not persisted as outcome records. Store compact normalized observations, source identifiers/references, timestamps, quality flags, and hashes.

## Validation rules

- Resolve canonical IPO identity using available identifiers and issue metadata. Ambiguous names/aliases, segment or exchange mismatch, and contradictory ISIN/symbol evidence are not silently merged.
- Keep issue exchange distinct from the exchange where a listing price was observed. Primary exchange selection follows audited exchange priority (`NSE`, then `BSE`, then `MCX-SX`). Conflicting or incomplete primary evidence is quarantined; an explicitly permitted secondary fallback remains marked and is not treated as primary eligible by default.
- Require a positive final issue price and positive opening price. Indian issue prices are INR. Parse finite numerics strictly; malformed values, incompatible units, placeholder zero, or impossible OHLC bars are rejected from verification.
- Require coherent listing dates and trustworthy availability provenance. Listing return must be available after the close forecast cutoff. Preserve publication, first observation, and ingest times separately.
- Compare multiple issue/open prices pairwise using a 0.5% relative agreement tolerance. Material disagreements are quarantined rather than averaged.
- Calculate percent return using the audited decimal reconstruction. A zero opening return requires corroboration from multiple sources or a price move in primary exchange OHLC; an all-flat OHLC bar or unsupported zero is quarantined as a likely placeholder. Missing prices are not converted to a flat label.

Only validated, eligible exchange-backed observations can produce primary evaluation outcomes. See [`OUTCOME_QUARANTINE.md`](OUTCOME_QUARANTINE.md) for disputed evidence and [`OUTCOME_REVISION_POLICY.md`](OUTCOME_REVISION_POLICY.md) for later corrections.
