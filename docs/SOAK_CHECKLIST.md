# Milestone 2 · Seven-Day Local Soak & Injected Fault Checklist

Status: **PENDING** (checklist authored in Task 05; live 7-day observation window has not started yet and cannot be closed by offline unit tests).

## Objectives (from `docs/IMPLEMENTATION_PLAN.md`)
1. Collect at least **7 consecutive calendar days** locally, spanning at least **one live NSE + Chittorgarh bidding session** (extend the window if no public IPO opens during the 7 days).
2. Verify **zero silent data-loss events** across restarts, partial outages, and cache refreshes.
3. Verify **zero duplicate alerts** when replaying an identical refresh payload after a process restart.
4. Verify **explicit stale/error states** (`cache.stale = true`, `age_seconds`, `stale_reason`) for every injected outage (timeout, HTTP 429, malformed HTML/JSON, partial source down).
5. Confirm **zero side effects from read-only clients** (opening CLI `ipo live` / `ipo show` / `ipo timeline` or GUI `/api/dashboard`, `/api/ipos*`, `/api/health`, `/api/model` never evaluates or sends alerts).

---

## Pre-Soak Setup

- [ ] Back up `~/.config/ipo-radar/state.sqlite` and `~/.config/ipo-radar/live-cache/merged.json` to an untracked private folder outside the Git workspace.
- [ ] Run `ipo doctor --json` and confirm Python packages, SQLite snapshot access, and redacted diagnostic output (no secret credentials or local usernames in JSON logs/payloads).
- [ ] Run `ipo research readiness --json` and `ipo research scheduler verify --days 10 --json`; verify private storage permissions (`chmod 600 ~/.config/ipo-radar/*.sqlite`) and confirm `ready_for_shadow_logging: true` after explicit experiment activation (Task 08B.2).
- [ ] Verify `--no-alerts` is respected by GUI manual refreshes (`GET /api/dashboard?refresh=1`).
- [ ] Record starting SQLite row count via `ipo doctor --json` (`diagnostics.snapshots.rows`) and daily snapshot coverage ledger (`live/snapshots.py`).

## Daily Local Verification Log (Days 1–7)

| Day | Date (IST) | Active Issue / Bidding Session? | Scheduled Fetch Run (`ipo fetch` / timer) | Snapshot Rows Δ | Coverage Gaps | Duplicate Alerts | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | |
| 2 | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | |
| 3 | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | |
| 4 | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | |
| 5 | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | |
| 6 | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | |
| 7 | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | |

## Injected Outage & Restart Drills (Local Controlled Checks)

Record each controlled drill against the running local setup (using temporary proxy blackhole or local test server, without sending real alerts):

- [ ] **Timeout Outage Drill**: Force scraper timeout while valid v2 `merged.json` exists -> confirm `ipo live --json` & GUI `/api/dashboard?refresh=1` preserve last valid IPO rows with `cache.stale = true`, `cache.mode = "stale_fallback"`, positive `age_seconds`, and sanitized `stale_reason`. Result: `PENDING` (offline automated coverage in `tests/test_backend_hardening.py` & `gui/server/index.test.mjs`).
- [ ] **HTTP 429 Rate-Limit Drill**: Inject HTTP `429` + `Retry-After` -> confirm bounded retries respect `Retry-After` cap (`MAX_RETRY_AFTER_S`) and escalate cleanly to stale fallback on exhaustion. Result: `PENDING` live / covered offline.
- [ ] **Malformed Markup / JSON Drill**: Inject non-JSON NSE body or changed Chittorgarh HTML layout -> confirm parser failure count increments in telemetry (`parser_failures >= 1`) without corrupting existing cache on disk. Result: `PENDING` live / covered offline.
- [ ] **Partial Outage Drill**: Take down NSE while Chittorgarh responds -> confirm issues return with `"nse unavailable"` warning, clean `merged.json` is not corrupted, and source health marks `nse` as `"down"` while `chittorgarh` remains `"ok"`. Result: `PENDING` live / covered offline.
- [ ] **Restart Replay Dedupe Drill**: Run alert cycle on open IPO, restart Python process (`State(STATE_DB)`), replay identical live payload -> confirm `0` duplicate notifications sent and snapshot history remains append-only. Result: `PENDING` live / covered offline.
- [ ] **GUI Read-Only Safety Drill**: Open all GUI tabs (`Live`, `System`, `IPO Detail`) and refresh with `GET /api/dashboard?refresh=1` -> confirm notifier dispatch count increases by `0`. Result: `PENDING` live / covered offline.

## Exit Sign-off Criteria

- [ ] At least one full bidding session captured in `state.sqlite` and exported to dated Parquet (`ipo_radar.live.snapshots.export_parquet`).
- [ ] Zero silent data-loss incidents (every outage either recovered or surfaced explicit stale/error state).
- [ ] Zero duplicate alerts across process restarts.
- [ ] Zero leaked tokens, topics, URLs, or personal paths in logs/diagnostics.
- [ ] Parity verified between CLI `--json` and GUI `/api/*` responses during the soak window.
