# Two local workflows

Use `ipo timeline "<company or symbol>"` (`--json` for the contract) for stored category observations, and `ipo show "<company or symbol>"` (`--json`) for historical peers. In the local GUI select an issue and read Demand timeline and Historical peers in its existing detail panel. These are read-only operations; they do not send alerts or request a forced refresh.

## Demand timeline

Each observation discloses its observation timestamp, age, source, category, value and missing status. Change is the difference from the preceding stored nonmissing reading for the same category, provider and unit, not a velocity or proof of continuous coverage. Absent categories have no observed history; an empty timeline says so. Recorded coverage gaps are disclosed; zero recorded gaps never certifies complete coverage. All velocity is conservatively suppressed because regular, comparable bidding-session intervals have not been established. Cache age is distinct from observation age. The CLI shows the last 15 and the GUI last 24 observations; JSON retains all stored observations.

## Historical peers

The shared Python analysis produces both clients' `historical_peers` result. It is a historical description, separate from model estimates; it neither enables nor modifies forecast publication gates.

Matching is explicit and never widened: exact market segment; issue size in the same dataset unit (million), inclusive 0.5–2 times the target; listing date strictly earlier than both the target opening date and today; finite listing-open return; target identity excluded. Duplicate peer identities are excluded as ambiguous. Missing target opening date, size or segment disables comparison.

An open issue uses the latest available completed day-1/day-2 reading in `sub_by_day`; the opening day without a completed reading is unmatched. There is no intraday-to-final comparison. After the close date, use final subscription; before open, use the pre-open cohort without subscription ranking. Historical day stages require the corresponding `_d1`/`_d2` field; final stages require final totals. Missing stage readings are excluded. This relies on upstream day-reading provenance: it does not infer exchange holidays or a session from the calendar. Intraday snapshot matching at equal elapsed minutes remains unavailable and is suppressed.

Count is reported for every available cohort. Fewer than 20 matches suppresses distribution, negative-outcome statistics and subscription percentile with an explanation. At 20 or more, show empirical listing-open P10/P50/P90 (linear quantiles), count and percentage strictly below zero, and the percentage of same-session total readings at or below the target (ties included). Missing target subscription suppresses that percentile. Legacy all-stage per-category percentiles are suppressed to avoid comparing live readings with final totals. Historical results do not imply a prediction or trading recommendation.

## Prepare an isolated synthetic walkthrough

From the repository root:

```bash
.venv/bin/python scripts/prepare_walkthrough.py
# Or select a NEW directory; an existing path is refused, never overwritten:
.venv/bin/python scripts/prepare_walkthrough.py --output /tmp/ipo-walkthrough-session
```

Use the directory printed by the script as `DEMO_DIR` below. The script writes synthetic history, a separate config/live cache, a snapshot SQLite store, a copied GUI with its own `.cache`, an offline CLI wrapper, facilitator answer key, and blank score sheet. It does not read or copy personal stores or model artifacts. Its wrapper permits only `live`, `show`, `timeline`, `history`, and `doctor`, blocks socket connections before importing the app, and rejects fetch/refresh and write commands. Do not substitute the ordinary `ipo` executable during the walkthrough.

```bash
DEMO_DIR=/tmp/ipo-walkthrough-session # replace with the printed directory
"$DEMO_DIR/bin/ipo" live --json
"$DEMO_DIR/bin/ipo" show DEMO19 --json
"$DEMO_DIR/bin/ipo" show DEMO20 --json
"$DEMO_DIR/bin/ipo" timeline DEMO20 --json
source "$DEMO_DIR/environment.sh"
cd "$DEMO_DIR/gui"
PORT=8799 npm start
# Open http://127.0.0.1:8799 (when a built dist/ was copied).
```

The GUI copy uses the repository's installed `node_modules` through a symlink; run `npm ci` in the repository GUI first if dependencies are absent. If `gui/dist` was absent or outdated when generated, run `npm run build` inside the isolated GUI copy before `npm start`, or build the repository GUI and create a new fixture directory. Port 8799 avoids replacing an existing local GUI. Close the demo server after the session. All GUI dashboard snapshots stay inside the copied GUI directory. The source application is used unchanged; no app files are edited.

For facilitators only: `DEMO19` and `DEMO20` are both completed `day1` comparisons with exact counts 19 and 20. Their disjoint issue sizes keep the cohorts separate without changing stage or widening criteria. Day-1 totals are tied at 2x, so the 20-peer percentile is 100%; ten outcomes are strictly negative (50%). Each cohort includes an additional future-listing row which must be excluded. Neither issue has a model forecast. `facilitator-answer-key.json` records expected historical outputs; do not show it before unaided tasks.

Each timeline contains total and retail readings at roughly 48, 24, and 2 hours before preparation: two successive changes per category, old observation ages, and a recorded partial-coverage gap. QIB is unknown in the issue detail and has **no observed history** in the numeric snapshot store. That is the missing-category example: the store deliberately does not invent a null or zero observation. Velocity remains suppressed. These timestamps and completed-day provenance are synthetic teaching inputs, not evidence of real exchange sessions or calendar correctness. The recent synthetic cache fetch differs from each old observation timestamp. The wrapper updates only cache file freshness to keep repeated offline reads usable; the disclosed original cache timestamp continues to age.

The generated `score-sheet.csv` has 50 blank rows: five participants × two clients × five tasks. Record actual observations only; leave unavailable results blank. Keep the facilitator key and scores separate from participant instructions. Fixtures use dates relative to preparation: create a fresh directory for a later session, especially after the synthetic close date. Delete only that generated directory when no longer needed; retained scores may contain participant feedback.

Validation on 14 December 2026: a fresh isolated generation passed assertions for both day-1 cohorts, 19-peer suppression, 20-peer ties/negative outcomes, unavailable models, six aged readings, one recorded gap, velocity suppression, 50 blank score rows, and refusal of `fetch`. The copied GUI server returned successful local HTTP list, detail (both issues), and timeline responses through the offline wrapper; its dashboard snapshot was written inside the fixture copy. No browser interaction or human walkthrough was performed. No participant feedback or usability result is inferred from these technical checks.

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
