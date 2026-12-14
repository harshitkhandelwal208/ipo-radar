# Two local workflows

Use `ipo timeline "<company or symbol>"` (`--json` for the contract) for stored category observations, and `ipo show "<company or symbol>"` (`--json`) for historical peers. In the local GUI select an issue and read Demand timeline and Historical peers in its existing detail panel. These are read-only operations; they do not send alerts or request a forced refresh.

## Demand timeline

Each observation discloses its observation timestamp, age, source, category, value and missing status. Change is the difference from the preceding stored nonmissing reading for the same category, provider and unit, not a velocity or proof of continuous coverage. Absent categories have no observed history; an empty timeline says so. Recorded coverage gaps are disclosed; zero recorded gaps never certifies complete coverage. All velocity is conservatively suppressed because regular, comparable bidding-session intervals have not been established. Cache age is distinct from observation age. The CLI shows the last 15 and the GUI last 24 observations; JSON retains all stored observations.

## Historical peers

The shared Python analysis produces both clients' `historical_peers` result. It is a historical description, separate from model estimates; it neither enables nor modifies forecast publication gates.

Matching is explicit and never widened: exact market segment; issue size in the same dataset unit (million), inclusive 0.5–2 times the target; listing date strictly earlier than both the target opening date and today; finite listing-open return; target identity excluded. Duplicate peer identities are excluded as ambiguous. Missing target opening date, size or segment disables comparison.

An open issue uses the latest available completed day-1/day-2 reading in `sub_by_day`; the opening day without a completed reading is unmatched. There is no intraday-to-final comparison. After the close date, use final subscription; before open, use the pre-open cohort without subscription ranking. Historical day stages require the corresponding `_d1`/`_d2` field; final stages require final totals. Missing stage readings are excluded. This relies on upstream day-reading provenance: it does not infer exchange holidays or a session from the calendar. Intraday snapshot matching at equal elapsed minutes remains unavailable and is suppressed.

Count is reported for every available cohort. Fewer than 20 matches suppresses distribution, negative-outcome statistics and subscription percentile with an explanation. At 20 or more, show empirical listing-open P10/P50/P90 (linear quantiles), count and percentage strictly below zero, and the percentage of same-session total readings at or below the target (ties included). Missing target subscription suppresses that percentile. Legacy all-stage per-category percentiles are suppressed to avoid comparing live readings with final totals. Historical results do not imply a prediction or trading recommendation.

## Five-person local walkthrough

Prepare synthetic local fixtures only, including two category changes, a stale observation, a missing category, a recorded gap, cohorts of 19 and 20, ties, a future listing and unavailable forecasts. Use an isolated config/cache/snapshot directory; never overwrite personal stores. Give each of five participants the same existing CLI and GUI and no hints.

1. Select the synthetic issue; locate a category change and name both observations and their source.
2. Identify the old observation and distinguish its age from cache age. Explain why missing coverage cannot be treated as zero demand.
3. Explain why velocity is absent and why intraday totals cannot be compared to final totals.
4. Inspect the 19-match issue, explain what is withheld, then inspect the 20-match issue and identify matching criteria and negative outcomes.
5. Explain whether the historical distribution predicts this issue, and identify the separate unavailable forecast state.

Record participant ID (P1–P5), client, task, unaided success, duration, exact confusion/feedback and follow-up fix. Target at least four of five completing each task unaided. Any confusion between historical returns and forecasts blocks claiming the walkthrough exit check. Run the script again after a material comprehension fix.

Actual feedback: **not collected**. No participant results or usability success rate is claimed.

## Focused verification

` .venv/bin/python -m pytest tests/test_local_workflows.py -q` exercises synthetic 19/20 cohorts, ties, future/same-date listings, missing stages, segment/size exclusion, duplicate identity exclusion, missing values and per-reading ages. `cd gui && npm run build` checks client integration. Tests run without network or writes to user observation stores. Observed on this checkout: 4 passed; GUI TypeScript/Vite build passed. Human walkthrough and same-elapsed-minute cross-issue matching remain unvalidated/unavailable.
