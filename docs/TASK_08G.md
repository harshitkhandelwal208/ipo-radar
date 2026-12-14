# Task 08G — Live Activation Attempt, Diagnostics, and Operations Readiness (`TASK_08G.md`)

> **Final State:** `BLOCKED — activation prerequisite failed`  
> **Runbook:** [`LIVE_OPERATIONS.md`](LIVE_OPERATIONS.md) | **Handoff:** [`handoffs/TASK_08G.md`](handoffs/TASK_08G.md)

---

## 1. Execution Scope Summary

Authorized execution covered Tasks 08G Steps 1–7 up to the hard provider-verification and strict-readiness stop gates:

1. **Initial state captured (`2026-12-14T05:00:58+00:00` / `10:30:58 IST`):**
   - `state.sqlite` v2 present (`968` historical snapshots, mode `0o644`, `503,808` bytes); `research_ledger.sqlite` and `shadow_scheduler.sqlite` absent; `0` scheduler processes running; `/dev/nvme0n1p3` `379G` available (`20%` used).
   - Initial strict readiness exited `2` with blockers: `missing_research_ledger`, `missing_scheduler_db`, `private_storage_permissions_noncompliant`, `missing_provider_verification`, `no_registered_experiment`.
2. **Pre-initialization WAL-consistent backup & isolated verify:**
   - Created `bundle-20261214T050133Z-d39218` (`state.sqlite.bak`, `503,808` bytes, SHA-256 `738efd212538c699c86931c79bc1db1f0031cca1baab9a433d42592427ba58bd`, `968` snapshots).
   - Isolated temp restore verified (`verified: true`, `mutated_live_storage: false`, `errors: []`).
3. **Private storage initialization & permission hardening:**
   - `ipo research storage init --json` initialized `research_ledger.sqlite` v2 (`experiments: 0`, `prospective_forecasts: 0`, `audit_events: 1`) and `shadow_scheduler.sqlite` v2 (`tracked_ipos: 0`), preserving `968` historical snapshots in `state.sqlite` v2.
   - `ipo research storage repair-permissions --json` and `ipo research storage inspect --json` confirmed `permissions_ok: true`, `symlinks_safe: true`, `ownership_ok: true`, `issues: []` (`0o700` dirs; `0o600` DBs, WAL/SHM sidecars, caches, and backups).
4. **Post-initialization multi-DB backup & isolated restore verify:**
   - Created `bundle-20261214T050158Z-dbe85d` (`2026-12-14T05:01:58.843596+00:00`) covering `state_db` (`968` snapshots, `503,808` B), `research_db` (`73,728` B, `1` audit event), and `scheduler_db` (`65,536` B), `skipped_absent: []`.
   - `ipo research storage verify-restore --json` confirmed `verified: true`, `isolated_temp_restore: true`, `mutated_live_storage: false`, `ledger_verified: true`, `outcomes_verified: true`, `scheduler_schema_version: 2`, `state_db.counts.snapshots: 968`, `errors: []`.
   - Operational nuance preserved: because `verify-restore` runs ephemerally without mutating storage metadata, `readiness` keeps `restore_verification_status: "not_recorded_in_metadata"`.
5. **Live provider verification & market-history defect remediation (`EXIT=1`, `BLOCKED`):**
   - `nse`: `healthy` (`12` rows: `4` active, `2` upcoming, `6` closed; `0` parser failures; latest observation `2026-12-14T05:06:19+00:00`, `130.21s` old).
   - `chittorgarh`: `stale_data` (`34` rows: `5` active, `13` upcoming, `16` closed; `0` parser failures; `0` skipped pages; latest observation `2026-12-11T12:24:00+00:00`, `233,069.21s` / `64.74h` old on repeat verification at `2026-12-14T05:08:29+00:00`). Raw HTML inspection confirmed Chittorgarh's server responses legitimately carried Friday `Dec 11, 2026 17:07 IST` timestamps (`"redish_timeout":86400`), not a local parser bug.
   - `index_live_sync`: `ok` (`2` rows cached: `NIFTY50 = 25921.8`, `INDIAVIX = 14.85`, latest market date `2026-12-11`), with `index_readiness.recent_history_complete = false` (`44` missing market sessions between `2026-10-13` in `data/raw/indices.parquet` and `2026-12-11`).
6. **Experiment activation, strict gate, soak, and continuous scheduler:**
   - Per [`LIVE_ACTIVATION.md`](LIVE_ACTIVATION.md) stop rules and hard gate requirements (`verify-live` failed with `EXIT=1` / `stale_data`; strict `readiness` exited `2` with `["insufficient_provider_verification_evidence", "no_registered_experiment"]`), `EXP_08B2_PRIMARY` was **not** created/frozen/activated, `soak start` was **not** started, and neither `scheduler run-once --live` nor `scheduler run --live` was executed.

---

## 2. Genuine Code Defect Fixed During Diagnostics

Investigation of the `market_index_history_stale` / missing-history advisory uncovered a point-in-time feature bug in [`src/ipo_radar/data/context.py`](../src/ipo_radar/data/context.py):

- **Root cause:** When `live_indices.json` bridged across the `43`-weekday (`44`-session) gap from `data/raw/indices.parquet` (`2026-10-13`) to `2026-12-11`, `point_in_time_context()` indexed `close[pos - k]` strictly by row offset (`5`, `10`, `20`, `DRAWDOWN_WINDOW - 1`) without checking whether consecutive trading rows inside that trailing window were separated by more than `max_stale_weekdays` (`5`). That produced invalid `idx_ret_5d = 14.68%` and `idx_vol_20d = 49.33%` while reporting `stale = False, status = "ok"`.
- **Fix ([`src/ipo_radar/data/context.py`](../src/ipo_radar/data/context.py)):** Added `_trailing_window_has_gap()` and `_fill_bench_context()` so any trailing window (`5`, `10`, `20`, `DRAWDOWN_WINDOW - 1`) spanning an interior weekday gap `> max_stale_weekdays` leaves trailing return/volatility/drawdown features as `NaN` with `status = "insufficient_market_history"` and `stale = True`, while preserving valid `vix_level = 14.85` and leaving the continuous 21-year `indices.parquet` backtest unaffected (max holiday gap `4 <= 5`).
- **Regression tests ([`tests/test_context.py`](../tests/test_context.py)):** Added deterministic regression coverage verifying fail-closed `NaN` trailing index features (`stale=True, status="insufficient_market_history"`) across multi-week index history gaps while keeping valid spot `vix_level`.

---

## 3. Verification Results

| Check | Command | Observed Result |
| :--- | :--- | :--- |
| Focused Context / Readiness Tests | `env -u TERM .venv/bin/python -m pytest tests/test_context.py tests/test_task08b_1_1.py tests/test_task08b_2.py tests/test_task08f.py -q` | **`57 passed in 84.15s`** |
| Full Python Test Suite | `env -u TERM .venv/bin/python -m pytest -q --tb=short` | **`865 passed in 818.99s (0:13:38)`** |
| GUI Server Tests & Build | `node --test gui/server/index.test.mjs && npm --prefix gui run build` | **`4/4` passed (`587.30ms`); Vite build ok (`163ms`, `31` modules)** |
| Diff Formatting & Public Doc Hygiene | `git diff --check` + user-home path scan on `docs/LIVE_OPERATIONS.md`, `docs/TASK_08G.md`, `docs/handoffs/TASK_08G.md` | **Pass (`0` whitespace errors, `0` user-home paths)** |
| Protected Artifact Checksums | `sha256sum` on all 4 artifacts | **All 4 unchanged (`eae5ac9a...`, `9b319ffc...`, `c1af636e...`, `ad27870a...`)** |
