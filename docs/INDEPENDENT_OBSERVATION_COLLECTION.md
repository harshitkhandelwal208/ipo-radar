# Independent Observation Collection

The observation collector records source-specific subscription readings for research. It runs in `MODE_C_OBSERVATION_ONLY`: it does not merge providers, construct primary snapshots, generate forecasts, emit alerts, or change experiment promotion state. The primary prospective pipeline and its readiness gates remain independent. See [LIVE_OPERATIONS.md](LIVE_OPERATIONS.md) for the primary runbook and [ADR_PROVIDER_RESILIENCE.md](ADR_PROVIDER_RESILIENCE.md) for the architecture decision.

## Commands

Use the installed CLI (`.venv/bin/ipo`) from the repository root. The project currently exposes `ipo` as its console script; do not rely on `python -m ipo_radar` unless a module entry point is added.

```bash
.venv/bin/ipo research observations status --json
.venv/bin/ipo research observations health --json
.venv/bin/ipo research observations scheduler-status --json
.venv/bin/ipo research observations coverage --provider all --json
.venv/bin/ipo research observations verify --json
```

These inspection commands are offline and read-only. A missing store is not initialized by inspection. The default private store is `observation_store.sqlite` under the application config directory; override with `--db PATH` or `--config-dir PATH`.

### One collection

Live network collection requires explicit authorization on every invocation:

```bash
.venv/bin/ipo research observations collect --live --provider all --json
```

`--provider` accepts `all`, `nse`, or `chittorgarh`. Each provider is fetched, validated, and persisted independently. Collection shares the primary runtime lock to avoid simultaneous provider polling. It still does not invoke the forecasting path.

### Bounded polling

```bash
.venv/bin/ipo research observations run --live --provider all --poll-interval 300 --json
```

Polling runs in the foreground continuously until stopped. Use `--max-cycles N` to bound iterations (1–10000). The minimum interval is 300 seconds; default is 300. Collection occurs only on a configured trading day from 09:00 inclusive to 17:00 exclusive Asia/Kolkata time. Outside-session iterations are skipped. Configure and review the market calendar under the chosen config directory before relying on holiday behavior.

Use a supervised local process if longer collection is intended. Protect any redirected logs as private operational data. Do not start duplicate workers: the observation scheduler uses its own non-blocking lock, and each collection also obtains the shared primary runtime lock.

### Stop and resume

Check the dedicated process lock and most recent provider health:

```bash
.venv/bin/ipo research observations scheduler-status --json
.venv/bin/ipo research observations health --json
```

Request graceful stop with:

```bash
.venv/bin/ipo research observations stop --json
```

The stop command affects only the observation scheduler. `SIGINT` and `SIGTERM` also stop the loop between cycles. A currently executing fetch/write finishes before the worker exits. After reboot or interruption, inspect scheduler status, verify store integrity, and resume with `observations run`; there is no replay or backfill of missed poll times. Do not manually remove lock or SQLite journal files while a worker may be active.

### Recovery and export

Verify the private ledger offline before analysis or recovery:

```bash
.venv/bin/ipo research observations verify --json
```

For a damaged database, stop the observation worker, preserve the original as quarantined evidence, and restore from an operator-managed private backup. Re-run `verify` before resuming. The observation database is distinct from the primary `state.sqlite`, research ledger, and scheduler databases; primary storage backup commands do not imply an observation-store backup.

Export a deterministic filtered snapshot and checksum manifest:

```bash
.venv/bin/ipo research observations export --output "$HOME/.config/ipo-radar/exports" --format parquet \
  --provider all --as-of 2026-12-14T12:00:00Z --json
```

Optional filters are `--start-date` and `--end-date` (IST session dates). Exports are immutable, private Parquet files accompanied by a JSON manifest containing coverage, filters, counts, and checksums. Choose a new output tag/name for each export; existing artifacts are not overwritten. Export performs no network collection. Replace the example output directory with a private directory appropriate to the deployment.

## Operating interpretation

Read provider health together with coverage details. `HEALTHY` describes the individual fetch and accepted readings; `INCOMPLETE`, `STALE`, and provider failure states must remain visible in analysis. An absent category does not mean zero demand. In particular, the adapters do not expose quantity bid/offered, and the observation record marks those quantities unavailable. See [OBSERVATION_DATA_QUALITY.md](OBSERVATION_DATA_QUALITY.md) before comparing providers or building trajectory features.
