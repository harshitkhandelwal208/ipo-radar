# Task 08G Handoff — Live Activation Attempt & Readiness Block (`TASK_08G.md`)

- **Task:** 08G — Live Activation of Private Prospective Research Environment
- **Date (UTC):** `2026-12-14` (`10:30`–`10:55 IST`)
- **Truthful Final State:** **`BLOCKED — activation prerequisite failed`**

---

## 1. Activation Gate Outcome

Private research storage initialization, permission hardening (`0700`/`0600`), pre-init backup, post-init multi-DB backup, and isolated restore verification all **succeeded** with `968` historical snapshots preserved intact.

Activation stopped cleanly at **Live Provider Verification (`ipo research collection verify-live --json`)** and **Strict Activation Gate (`ipo research readiness --experiment-id EXP_08B2_PRIMARY --strict --json`)** because **Chittorgarh** (`chittorgarh.com`) served Friday `Dec 11, 2026 17:07 IST` timestamps (`2026-12-11T12:24:00+00:00`, `233,069.21s` / `64.74h` old on repeat verification at `2026-12-14T05:08:29+00:00`), returning `EXIT=1` (`status: "stale_data"`, `verified: false`). Per hard Task 08G rules, provider verification was not bypassed and neither `EXP_08B2_PRIMARY` activation nor soak/scheduler execution proceeded.

---

## 2. Observed Evidence Across All 18 Handoff Items

1. **Private storage initialization:** Initialized (`research_ledger.sqlite` v2, `shadow_scheduler.sqlite` v2, `state.sqlite` v2); `storage_initialized: true`, `scheduler_db_initialized: true`.
2. **Historical snapshot preservation:** `968` historical snapshots preserved (`0` lost; initial `0o644` -> hardened `0o600`).
3. **Permission compliance:** `permissions_ok: true`, `symlinks_safe: true`, `ownership_ok: true`, `issues: []`; private directories `0o700`, SQLite DBs/WAL/SHM/caches/backups `0o600`.
4. **Backup and restore verification:**
   - Pre-init backup `bundle-20261214T050133Z-d39218`: `state.sqlite.bak` (`503,808` B, SHA-256 `738efd212538c699c86931c79bc1db1f0031cca1baab9a433d42592427ba58bd`, `968` snapshots), isolated restore `verified: true`.
   - Post-init backup `bundle-20261214T050158Z-dbe85d`: `state_db` (`968` snapshots, `503,808` B), `research_db` (`73,728` B, `1` audit event), `scheduler_db` (`65,536` B), `skipped_absent: []`; `verify-restore --json` returned `verified: true`, `isolated_temp_restore: true`, `mutated_live_storage: false`, `ledger_verified: true`, `outcomes_verified: true`, `scheduler_schema_version: 2`, `errors: []`.
5. **Provider verification results:** Repeated `verify-live --json` after PIT fix (`2026-12-14T05:08:29+00:00`, `network_calls: 3`): `EXIT=1`, `verified: false`, `status: "stale_data"` (`nse: healthy`, `12` rows, `0` parser failures, `130.21s` old; `chittorgarh: stale_data`, `34` rows, `0` parser failures, `233,069.21s` / `64.74h` old; `index_live_sync: ok`, `rows_cached: 2`).
6. **Market history freshness:** `live_indices.json` updated (`NIFTY50 = 25921.8`, `INDIAVIX = 14.85`, date `2026-12-11`), while `data/raw/indices.parquet` ends `2026-10-13` (`44` missing sessions; `index_readiness.recent_history_complete = false`). Fixed a genuine PIT gap bug in [`src/ipo_radar/data/context.py`](../../src/ipo_radar/data/context.py) so trailing window returns/volatility/drawdowns across multi-week gaps become `NaN` (`status: "insufficient_market_history"`, `stale: true`) while preserving valid `vix_level`.
7. **Experiment registration and frozen identity:** Not registered (`0` experiments; target `EXP_08B2_PRIMARY` / `07d.1-research-v1` deferred until live provider gate passes).
8. **Strict readiness result:** `ipo research readiness --experiment-id EXP_08B2_PRIMARY --strict --json` exited `2` (`network_calls: 0`, `ready_for_operator_activation: false`, `blocker_reason_codes: ["insufficient_provider_verification_evidence", "no_registered_experiment"]`).
9. **Initial live collection result:** Not run (gated by failed strict readiness / `verify-live` stop rule).
10. **Genuine observation count:** `0` prospective experiment observations (`968` historical pre-activation snapshots preserved in `state.sqlite`; `0` prospective rows in `research_ledger.sqlite` / `shadow_scheduler.sqlite` `tracked_ipos: 0`).
11. **Genuine forecast count:** `0` (`prospective_forecasts: 0`, `monitor status --json` -> `cohort_empty: true`, `status: "empty_cohort"`).
12. **Scheduler running status:** Idle / not running (`runtime_lock.lock_held: false`, `scheduler_state: "idle"`).
13. **Scheduler start/stop/restart instructions:** Documented in [`docs/LIVE_OPERATIONS.md`](../LIVE_OPERATIONS.md) (`ipo research scheduler run --live --experiment-id EXP_08B2_PRIMARY --poll-interval 300 --json`, `ipo research scheduler stop --json`, `scheduler status --json`).
14. **Soak start timestamp:** Not started (`soak_status: "not_started"`, `elapsed_days: 0.0`).
15. **Earliest possible soak verification timestamp:** `soak_start_utc + 7.0 days` once started, subject to `>= 1` qualifying live bidding session, `<= 0.25` downtime gap ratio, and `0` integrity/lock/duplicate failures.
16. **Remaining blockers and advisories:**
    - Blockers: `insufficient_provider_verification_evidence` (`chittorgarh: stale_data`), `no_registered_experiment`.
    - Advisories: `restore_verification_not_recorded_in_metadata`, `market_index_history_stale`, `operational_soak_not_started`, `no_genuine_prospective_records`, `insufficient_evaluation_evidence`.
17. **Protected artifact checksums (all unchanged):**
    - `models/bundle.joblib`: `eae5ac9a311c458200041c50577425530035f9b0ec5d58dd2f40d549d9dff190`
    - `data/processed/ipos.audited-v2.parquet`: `9b319ffcd14c80ccc93b6903f5765f432bc0f545e13f0f0c4a2c02b8b64eeacb`
    - Research bundle (`~/.config/ipo-radar/experiments/task07d/research_bundle/research_bundle.joblib`): `c1af636ea4de11838c3716c5e072e8de9d23d883262f541786dec2b98ffaa740`
    - Bundle manifest (`~/.config/ipo-radar/experiments/task07d/research_bundle/bundle_manifest.json`): `ad27870af031c8b09ee288fbdab60256aa65491bb2820df726c87ca9d9f0cfec`
18. **Changed files & verification results:**
    - Modified: [`src/ipo_radar/data/context.py`](../../src/ipo_radar/data/context.py), [`tests/test_context.py`](../../tests/test_context.py)
    - Created: [`docs/LIVE_OPERATIONS.md`](../LIVE_OPERATIONS.md), [`docs/TASK_08G.md`](../TASK_08G.md), [`docs/handoffs/TASK_08G.md`](TASK_08G.md)
    - Verification: focused pytest `57 passed in 84.15s`; full Python suite **`865 passed in 818.99s (0:13:38)`**; GUI tests `4/4 passed` + Vite build `31` modules (`163ms`); `git diff --check` clean; zero user-home paths in Task 08G docs.

---

## 3. Next Operator Action When Unblocked

Once Chittorgarh serves fresh intraday session timestamps, follow Section 2 of [`docs/LIVE_OPERATIONS.md`](../LIVE_OPERATIONS.md): re-run `verify-live --json` until `EXIT=0`, then register/validate/freeze/activate `EXP_08B2_PRIMARY`, pass `readiness --strict --json` (`EXIT=0`), start `soak start` + `run-once --live`, and launch `scheduler run --live`.
