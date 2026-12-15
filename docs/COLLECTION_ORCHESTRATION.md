# Data Collection Orchestration (`COLLECTION_ORCHESTRATION.md`)

> **Status:** Task 08B.1 collection orchestrator implemented in [`src/ipo_radar/live/collection.py`](../src/ipo_radar/live/collection.py). **Genuine live network fetching remains disabled (`allow_live_network=False`)** until Task 08B.2 operator authorization.

---

## 1. Provider Abstraction & Live Network Safety Guard

`CollectionOrchestrator` (`08b.1-collection-v1`) unifies synthetic, historical-replay, mock, and future authorized HTTP providers behind the `DataProvider` protocol:

| Provider Class | Purpose | Task 08B.1 Status |
|---|---|---|
| `SyntheticDataProvider` | Deterministic callback provider for accelerated simulation and tests | **Active (offline)** |
| `ReplayDataProvider` | Point-in-time replay from `live_subscription_snapshots` (`as_of <= cutoff`) | **Active (offline)** |
| `HttpLiveProvider` | Wraps `live/nse.py` and `live/chittorgarh.py` (`min_interval_s >= 1.0`) | **Blocked unless `allow_live_network=True`** |

Attempting to invoke `HttpLiveProvider` with `allow_live_network=False` raises `LiveCollectionDisabledError`, guaranteeing zero accidental network calls during offline simulation, readiness checks, or unit tests.

---

## 2. Rate Limiting, Retries, Backoff & Coalescing

`CollectionOrchestrator` integrates with `live/_http.py`, `live/merge.py`, and `live/snapshots.py`:

- **Configurable Polling Cadence (`CollectionConfig`):**
  - `active_poll_interval_s = 300.0` (5 min when active bidding or due cutoff windows exist).
  - `idle_poll_interval_s = 1800.0` (30 min when idle).
  - `skip_when_no_active_ipo = True`: skips provider requests via `MS.should_poll_providers(...)` on exchange holidays, weekends, or when no active/due IPO exists.
- **Per-Provider Minimum Interval & 429 Cooldown (`ProviderRateLimiter`):**
  - Enforces `min_interval_s >= 1.0` for all `HttpLiveProvider` instances.
  - Parses HTTP `429` `Retry-After` headers (bounded by `_http.MAX_RETRY_AFTER_S = 10.0`) and applies thread-safe per-provider cooldown windows.
- **Bounded Retries & Timeouts:**
  - Retries up to `max_retries` with exponential backoff (`min(max_backoff_s, base_backoff_s * 2**attempt)`), honoring `Retry-After` on 429 and tracking `timeout_hits` on `httpx.TimeoutException` / `TimeoutError`.
- **Duplicate Request Coalescing:**
  - Singleflight coordination (`_inflight` lock + `threading.Event`) collapses simultaneous requests for the same `coalesce_key` into one provider fetch, returning `coalesced=True` to followers.

---

## 3. Snapshot Persistence, Atomic Cache & Outage Handling

- **Normalized Merge & Quarantine:** Reuses `merge.merge_sources_with_diagnostics(...)` to reconcile NSE over Chittorgarh, quarantine ambiguous aliases, and attach source-disagreement warnings.
- **Append-Only Snapshot Store:** Calls `snapshots.record(...)` and `snapshots.record_fetch_coverage(...)` into `state.sqlite` — original observations are **never** overwritten.
- **Atomic Cache Updates:** On full provider success (`failures == {}`), writes `$IPO_RADAR_CONFIG/live-cache/shadow_merged.json` via temporary file + `fsync` + `os.replace` (`0o600`).
- **Partial Outage:** Persists observations from surviving providers, logs `failed` coverage for the unavailable provider, preserves warnings, and marks `outage_type = "partial"`.
- **Complete Outage:** Records `failed` coverage rows, **never overwrites** existing cache, returns cached rows marked `cache_stale = True` with redacted `stale_reason`, and sets `outage_type = "complete"`.

---

## 4. Offline Collection Health Inspection

```bash
# Offline collection orchestrator health & snapshot store check (zero network calls)
ipo research collection health --offline --json

# Attempting --live in Task 08B.1 exits non-zero cleanly
ipo research collection health --live
```
