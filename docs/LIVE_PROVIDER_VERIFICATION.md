# Authorized Live Provider Verification (`LIVE_PROVIDER_VERIFICATION.md`)

> **Implementation:** [`src/ipo_radar/live/provider_verify.py`](../src/ipo_radar/live/provider_verify.py) + [`src/ipo_radar/data/context.py`](../src/ipo_radar/data/context.py) | **CLI:** `ipo research collection verify-live`

---

## 1. Authorized Sources & Polite Access Rules

IPO Radar reuses existing source adapters (`nse.py` and `chittorgarh.py`) and enforces all source policies:
- Per-host throttling `>= 1.0` second (`_http.MIN_INTERVAL_S`)
- Bounded HTTP timeout (`_http.TIMEOUT_S = 20.0s`) and bounded retries (`_http.MAX_RETRIES = 2`) with `Retry-After` cap (`<= 10.0s`)
- Browser-compatible `User-Agent` header without attempting CAPTCHA solving, credential spoofing, or access-control circumvention
- Private verification cache stored at `$IPO_RADAR_CONFIG/live-cache/provider_verification.json` (`0600`) with explicit TTL (`--ttl-hours 24.0` default)
- Normal offline readiness (`ipo research readiness --json`) and collection health (`ipo research collection health --offline --json`) **never** make HTTP calls; they inspect `provider_verification.json` read-only.

---

## 2. Nine-State Verification Taxonomy

HTTP `200 OK` alone does **not** certify provider readiness. Each provider and overall verification report is classified strictly into one of 9 machine-readable states:

| Status | Meaning | Qualifies `ready_for_live_collection`? |
|---|---|---|
| `healthy` | Valid schema, active bidding IPOs parsed, canonical IDs, segments (`IN_MAIN`/`IN_SME`), schedules, fresh observation timestamps | Yes (`verified: true`) |
| `healthy_no_active_ipos` | Valid schema and connectivity with zero open bidding IPOs (explicitly distinguished from parser breakdown) | Yes (`verified: true`) |
| `incomplete_response` | Partial provider failure or active IPO missing mandatory schedule / exhibiting future observation timestamps | No (`verified: false`) |
| `stale_data` | Reported observation timestamps exceed `stale_threshold_seconds` (`18h`) | No (`verified: false`) |
| `unsupported_schema` | Parser failure (`parser_failures > 0`), changed JSON shape, invalid canonical IPO ID, or broken HTML discovery | No (`verified: false`) |
| `rate_limited` | HTTP `429` returned by exchange/source | No (`verified: false`) |
| `temporarily_unavailable` | Network timeout, DNS/connection error, or HTTP `5xx` | No (`verified: false`) |
| `not_authorized` | HTTP `401` or `403` / blocked access | No (`verified: false`) |
| `verification_pending` | Not yet verified, dry-run preview, corrupt record, or verification TTL expired | No (`verified: false`) |

---

## 3. Verification Dimensions Checked

1. **Connectivity & HTTP Status:** Separate classification of `401`/`403`, `429`, `5xx`, timeouts, and empty bodies.
2. **Parser Compatibility:** Tracks `parser_failures` across NSE (`CURRENT`, `UPCOMING`, `PAST`) and Chittorgarh list/detail pages.
3. **Identity & Market Segment:** Confirms `canonical_ipo_id(ipo_id)` non-empty and checks `IN_MAIN` / `IN_SME` classification.
4. **Subscription Category & Zero Semantics:** Records observed categories (`sub_total`, `sub_qib`, `sub_nii`, `sub_retail`), preserves `None` as missing rather than coercing to `0.0`, and tracks genuine `0.0x` readings separately.
5. **Schedules & Freshness:** Confirms `open_date` / `close_date` on active bidding issues and verifies `latest_observation_age_seconds <= 18h`.
6. **Market Index Freshness (`context.inspect_market_index_readiness`):** Probes NSE `/api/allIndices` previous-day close for `NIFTY50` and `INDIAVIX` and appends atomically (`0600`) to `$IPO_RADAR_CONFIG/live-cache/live_indices.json` without mutating or forging `data/processed/indices.parquet`.

---

## 4. CLI Usage

```bash
# Offline dry-run preview (0 network requests, 0 disk writes)
ipo research collection verify-live --dry-run --json

# Offline inspection of rate limits & cached verification status
ipo research collection health --offline --json

# Authorized live provider verification (Mode B only)
ipo research collection verify-live --json
```
