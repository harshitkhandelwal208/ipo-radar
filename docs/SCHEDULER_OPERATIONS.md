# Live Scheduler Operations & Runtime Control (`SCHEDULER_OPERATIONS.md`)

> **Implementation:** [`src/ipo_radar/live/runtime.py`](../src/ipo_radar/live/runtime.py) + [`src/ipo_radar/live/shadow_scheduler.py`](../src/ipo_radar/live/shadow_scheduler.py) | **CLI:** `ipo research scheduler`

---

## 1. Runtime Coordination & Safety Controls

- **Single-Instance `flock` Lock:** Acquires POSIX `fcntl.flock(..., LOCK_EX | LOCK_NB)` on `$IPO_RADAR_CONFIG/shadow_scheduler.pid.lock` (`0600`) with PID metadata; concurrent starts raise `RuntimeLockError` immediately. OS crash automatically releases kernel `flock`.
- **Prerequisite Gate (`_check_runtime_prerequisites_readonly`):** Live mode (`--live`) refuses execution unless private storage is initialized and intact, the research bundle validates, an experiment is `ACTIVE`, bundle fingerprints match, and `provider_verification.json` is unexpired and healthy.
- **Graceful Shutdown:** Handles `SIGINT`, `SIGTERM`, and sentinel file `$IPO_RADAR_CONFIG/shadow_scheduler.stop` (`ipo research scheduler stop`) between atomic cycles—never aborting mid-SQLite transaction.
- **Point-in-Time Recovery:** Every cycle starts with `ShadowScheduler.recover()`, reclaiming expired worker leases, syncing committed ledger records, and marking post-deadline missed windows (including `"paused_during_prediction_window"` denominator accounting after pause/resume).
- **Timestamp Integrity:** Records separate UTC timestamps for cycle start, provider request/response, observation availability, feature generation, prediction generation, `BEGIN IMMEDIATE` persistence attempt, and operation completion.

---

## 2. Scheduler CLI Operations

```bash
# Read-only inspection & schedule planning (0 mutations, 0 network calls)
ipo research scheduler status --json
ipo research scheduler plan --json

# Preview runtime readiness before running
ipo research scheduler run-once --dry-run --json
ipo research scheduler run --live --dry-run --json

# Authorized live single-cycle and bounded/continuous loop
ipo research scheduler run-once --live --force-poll --json
ipo research scheduler run --live --poll-interval 300 --json

# Graceful stop signal (for an active foreground/service run)
ipo research scheduler stop --json

# Offline verification & isolated fault injection (temporary directories only)
ipo research scheduler verify --days 10 --json
ipo research scheduler fault-inject --json
```

---

## 3. Private 20-Field Operational Dashboard (`scheduler status` / `shadow status`)

All telemetry paths/tokens are scrubbed via `redact_mapping`, and zero private predicted return/quantile values are ever printed or exposed on public CLI/GUI routes. Tracked dashboard metrics include:

1. `experiment_id` & `experiment_status`
2. `scheduler_state` (`running` / `idle` / `uninitialized`)
3. `last_heartbeat_utc` & `last_successful_collection_utc`
4. `latest_index_observation` & `index_context_fresh_for_live`
5. `active_bidding_ipo_count` & `upcoming_prediction_triggers`
6. `last_committed_forecast_utc` & `eligible_ipo_count`
7. `direct_ml_forecast_count`, `fallback_count`, `abstention_count`, `missed_window_count`
8. `provider_failure_count`, `database_lock_failure_count`, `duplicate_suppression_count`
9. `ledger_integrity_status`, `soak_start_utc`, `elapsed_soak_days`, `soak_status`, `operational_soak_complete`

---

## 4. Optional Non-Root Linux `systemd` User Service

No background service is ever installed automatically. Operators can inspect the generated configurable template (`<REPO_DIR>`, `<VENV_DIR>`, `<CONFIG_DIR>` placeholders) with:

```bash
ipo research scheduler service-template --json
ipo research scheduler service-template --repo-dir /opt/ipo-radar --venv-dir /opt/ipo-radar/.venv --config-dir ~/.config/ipo-radar
```

### Operational Limitations of Local `systemd --user`
- **Machine Sleep / Power-Off:** Local timers and services pause during suspend/power-off; downtime gaps longer than `5400s` (90 min) are automatically logged against `soak_downtime_gaps`.
- **Session Logout:** User-level `systemd` services terminate upon logout unless explicitly enabled with `loginctl enable-linger <user>`.
- **Network Interruptions:** Extended network loss logs provider failures cleanly without fabricating observations.

### Installation & Clean Uninstall Commands (User-Controlled Only)
```bash
# Install & inspect status/logs (optional, Mode B only)
mkdir -p ~/.config/systemd/user
ipo research scheduler service-template --repo-dir <REPO_DIR> --venv-dir <VENV_DIR> --config-dir <CONFIG_DIR> > ~/.config/systemd/user/ipo-radar-shadow-scheduler.service
systemctl --user daemon-reload
systemctl --user enable --now ipo-radar-shadow-scheduler.service
systemctl --user status ipo-radar-shadow-scheduler.service
journalctl --user -u ipo-radar-shadow-scheduler.service -n 100 --no-pager

# Clean uninstall
systemctl --user disable --now ipo-radar-shadow-scheduler.service
rm -f ~/.config/systemd/user/ipo-radar-shadow-scheduler.service
systemctl --user daemon-reload
```
