# Offline Market Simulation (`OFFLINE_MARKET_SIMULATION.md`)

> **Important Distinction:** Offline virtual simulation validates scheduler, collection, concurrency, and ledger logic using synthetic data and a controllable clock. **Simulation results NEVER satisfy or substitute for the seven-day live operational soak (`operational_soak_complete: false`).**

---

## 1. Simulator Design (`src/ipo_radar/live/simulation.py`)

`run_offline_simulation(days=10, bundle_dir=..., verify=True)` runs an accelerated synthetic market timeline inside an isolated `tempfile.TemporaryDirectory()` (`sim_research_ledger.sqlite`, `sim_state.sqlite`, `sim_scheduler.sqlite`, and temporary cache). Genuine `RESEARCH_DB`, `STATE_DB`, `SCHEDULER_DB`, and network sockets are untouched.

When the rebuilt Task 07D.1 bundle (`$IPO_RADAR_CONFIG/experiments/task07d/research_bundle/`) is present, simulation executes real LightGBM and CatBoost candidate inference (`bundle_mode: "real_07d_1"`); in clean CI checkouts without private artifacts, it falls back deterministically to an isolated synthetic `07d.1-research-v1` bundle (`bundle_mode: "synthetic_fallback"`).

---

## 2. Simulated Scenarios & Verified Outcomes (36 Checks)

Across **11+ virtual market days** (including a mid-week exchange holiday and weekends) plus isolated remediation sub-scenarios using canonical `NIFTY50`/`INDIAVIX` history, `verify_simulation_outcomes()` asserts **36 invariants**:

| Scenario Group | Expected Behavior Verified |
|---|---|
| 1. Mainboard & SME | `IN_MAIN` LightGBM at `close`; `IN_SME` CatBoost across `day1/day2/close` |
| 2. Normal 3-session IPO | Full `pre_open -> day1 -> day2 -> close -> pre_listing` progression |
| 3. Extended bidding | 5-session Mainboard issue skips holiday/weekend and closes on Day 5 |
| 4. Shortened bidding | 1-session SME issue skips `day2` (`shortened_issue_closed_on_day1`) |
| 5. Missing QIB sub | `sub_qib` logged in `missing_feature_indicators` without crashing |
| 6. Missing retail sub | `sub_retail` logged in `missing_feature_indicators` without crashing |
| 7. Genuine `0.0x` sub | `IN_SME` zero subscription preserved as ML inference (`ml_candidate`), not `B2` fallback |
| 8. Missing complete sub | `IN_SME` falls back to causal `B2` (`historical_baseline_fallback`) with independent `rolling_cqr` |
| 9. Source disagreement | NSE overrides Chittorgarh and preserves `"subscription sources differ"` warning |
| 10. Partial outage | Chittorgarh outage recorded while NSE observations commit valid forecasts |
| 11. Complete outage | Both providers fail -> `source_outage` abstention recorded, stale cache preserved |
| 12. Late obs correction | Post-cutoff (`18:10 IST`) correction excluded from `close` and `pre_listing` |
| 13. Rescheduled close | Close moved before old cutoff updates scheduler plan without premature commit |
| 14. Missed window | Clock advance past `close + 60m` logs `missed_prediction_window` without backfill |
| 15. Scheduler restart | Restarted scheduler reclaims expired worker lease via `recover()` |
| 16. Concurrent workers | Simultaneous worker threads converge to 1 commit; re-trigger increments `duplicate_trigger_count` |
| 17. SQLite lock contention | Contended write transaction retries with backoff and commits cleanly |
| 18. Unsupported bundle | Corrupted/wrong-contract bundle refused before deserialization (`incompatible_bundle`) |
| 19. Missing close at `pre_listing` | `pre_listing` returns `point_pred=None`, `missed_prediction_window` (never recomputes) |
| 20. Pause & resume | `PAUSED` experiment skips cycle cleanly; `ACTIVE` resume processes remaining windows |
| 21. PIT Market Context Parity (`valid_market_context_generated`, `market_context_reaches_inference`, `future_market_data_excluded`) | Bull vs bear `NIFTY50`/`INDIAVIX` inputs change feature hash and model output (`market_context_stale_or_missing: false`), while post-`open_date` future index shocks produce identical hashes and point predictions |
| 22. Context Fallback vs Error Visibility (`missing_context_fallback_recorded`, `unexpected_context_failure_visible`) | Empty/`None` index history records `market_context_stale_or_missing`, whereas malformed index schema logs visible `invalid_input_schema` diagnostics (`inference_skipped: true`, `fallback_used: false`) and flips `ready_for_offline_simulation: false` |
| 23. Execution Timestamps & Deadline Rejection (`independent_generation_and_persistence_timestamps`, `delayed_persistence_timestamp_recorded`, `deadline_crossing_rejected`) | Independent phase timestamps increment monotonically under simulated provider/context/lock delays (`committed_at_utc > predicted_at_utc != cycle_started_at_utc`); slow work crossing the 3600s deadline rejects primary eligibility (`missed_prediction_window`, `late_missed_window`) |
| 24. Private Storage & Readiness Transitions (`private_storage_initialized`, `permission_repair_dry_run_safe`, `database_integrity_preserved`, `readiness_state_transitions`) | Isolated `--dry-run` init/permission-repair leave modes intact; real init preserves pre-existing snapshot rows (`PRAGMA integrity_check` + backup/restore verified); readiness cleanly steps uninitialized -> initialized (`ready_for_experiment_registration: true`) -> `ACTIVE` (`ready_for_shadow_logging: true`, `ready_for_live_collection: false`, `operational_soak_complete: false`) |

---

## 3. Reproducible Simulation Commands

```bash
# Run 10+ day accelerated offline simulation and emit full JSON report
env -u TERM .venv/bin/ipo research scheduler simulate --days 10 --json

# Run verification summary (exits 0 iff all 36 assertions pass)
env -u TERM .venv/bin/ipo research scheduler verify --days 10 --json
```

In the rebuilt Task 07D.1 verification run (`bundle_mode: "real_07d_1"`), the simulator executed `11` virtual days, `0` network calls, `58` prospective forecast records, `73` eligibility entries, `internal_errors_count: 0`, and passed `36 / 36` checks (`live_soak_complete: false`).
