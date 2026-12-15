# Market Data Recovery & Feature Validation (`MARKET_DATA_RECOVERY.md`)

> **Implementations:** [`src/ipo_radar/data/indices.py`](../src/ipo_radar/data/indices.py) | [`src/ipo_radar/data/context.py`](../src/ipo_radar/data/context.py) | [`src/ipo_radar/model/scheduler.py`](../src/ipo_radar/model/scheduler.py)

---

## 1. Original State & Pre-Recovery Preservation

Before updating `data/processed/indices.parquet`, the original file was backed up privately under `$IPO_RADAR_CONFIG/backups/` (`0o600`):

- **Original SHA-256 (`data/processed/indices.parquet`):** `198c77b997c136382187144a75f31d985b6cdc017e3c7934e30535d7778f3840`
- **Private backup:** `$IPO_RADAR_CONFIG/backups/indices.parquet.20261214T054024Z.bak` (`indices.parquet.20261214T054024Z.meta.json`)
- **Schema:** `{"date": "datetime64[us]", "symbol": "str", "close": "float64"}`
- **Total rows before recovery:** `46,138` (`NIFTY50`: `5,398` rows `2005-01-03`..`2026-10-13`; `INDIAVIX`: `4,164` rows `2010-01-04`..`2026-10-14`; 7 additional symbols preserved intact)
- **Protected artifacts untouched:** `models/bundle.joblib`, `data/processed/ipos.audited-v2.parquet`, and Task 07D.1 `research_bundle.joblib` / `bundle_manifest.json` were not modified.

---

## 2. Authoritative Calendar & True Missing Sessions

Official 2026 Capital Market (`CM`) holidays and special sessions were verified directly from NSE `/api/holiday-master?type=trading` (`2026-12-14`) and stored in `scheduler.NSE_2026_HOLIDAYS` / `NSE_2026_SPECIAL_TRADING_DAYS` and private `$IPO_RADAR_CONFIG/config.toml` (`0o600`):

- **Oct–Dec 2026 weekday holidays:** `2026-10-02` (Mahatma Gandhi Jayanti), `2026-10-20` (Dussehra), `2026-11-10` (Diwali-Balipratipada), `2026-11-24` (Guru Nanak Jayanti), `2026-12-25` (Christmas).
- **Special trading session:** `2026-11-08` (Sunday, Diwali Laxmi Pujan Muhurat Trading — confirmed present in both NSE `NIFTY 50` and `INDIA VIX` historical closes).

### True Missing Session Counts Before Recovery (to `2026-12-11` Last Completed Session)

- **`NIFTY50`:** `41` missing NSE trading sessions from `2026-10-14` through `2026-12-11` (`40` prior to `2026-12-11`, which was already cached in `live_indices.json`).
  - *Why Task 08G reported `44`:* `inspect_market_index_readiness()` scanned a 95-day window (`2026-09-07`..`2026-12-11`) with `holidays=()` and `special_trading_days=()`, counting `5` unconfigured NSE holidays (`2026-09-14`, `2026-10-02`, `2026-10-20`, `2026-11-10`, `2026-11-24`) minus `1` unconfigured Sunday special session (`2026-11-08`) = `40 + 5 - 1 = 44`.
- **`INDIAVIX`:** `40` missing NSE trading sessions from `2026-10-15` through `2026-12-11` (`39` prior to `2026-12-11`).

---

## 3. Incremental Recovery Execution & Results

Executed `indices.sync_missing_market_indices(...)` using official NSE historical endpoints (`/api/historicalOR/indicesHistory?indexType=NIFTY%2050` and `/api/historicalOR/vixhistory`) with `MIN_INTERVAL_S >= 1.0s`, `TIMEOUT_S = 20.0s`, `MAX_RETRIES = 2`:

- **Overlap verification (`<= 0.5%` tolerance):**
  - `NIFTY50` `2026-10-13`: local `22721.9492` vs NSE `22721.95` (`0.0000%` diff)
  - `INDIAVIX` `2026-10-13`: local `14.12` vs NSE `14.12` (`0.0000%` diff); `2026-10-14`: local `14.625` vs NSE `14.63` (`0.0342%` diff)
  - `2026-12-11`: `NIFTY50 = 25921.8`, `INDIAVIX = 14.85` (exact match with `live_indices.json`)
- **Recovered rows:** `41` `NIFTY50` + `40` `INDIAVIX` = **`81` rows added** (`46,138` -> `46,219` rows; `NIFTY50` `5,439` rows, `INDIAVIX` `4,204` rows).
- **Updated SHA-256 (`data/processed/indices.parquet`):** `3cecdd8d7b7db8cb14fad5116b6ead824436e701646937b83eebf5e9488dfd00`.
- **Remaining missing sessions:** **`0`** for both `NIFTY50` and `INDIAVIX`; `inspect_market_index_readiness()` reports `status: "fresh"`, `recent_history_complete: true`, `recent_20d_ok: true`, `recent_60d_ok: true`, `limitations: []`.
- **Idempotency verified:** Re-running `sync_missing_market_indices()` added `0` rows and preserved the exact SHA-256.
- **No synthetic data:** Zero prices were interpolated or forward-filled; provenance (`nse_historicalOR`, `available_at_utc`, `retrieved_at_utc`) is stored in `$IPO_RADAR_CONFIG/live-cache/live_indices.json` (`0o600`).

---

## 4. Market Feature Mathematics & Calendar-Aware Gap Guard

Verified in `src/ipo_radar/data/context.py`:
- **`idx_ret_5d` / `idx_ret_10d` / `idx_ret_20d`:** `(close[pos] / close[pos - k] - 1.0) * 100.0` (percent, requiring `pos >= k`).
- **`idx_vol_20d`:** Sample standard deviation (`ddof=1`) of the trailing `20` daily log returns (`pos - 19 .. pos`, requiring `21` closes), annualized by `sqrt(252)`, in percent.
- **`idx_drawdown_60d`:** `(close[pos] / max(close[pos - 59 : pos + 1]) - 1.0) * 100.0` (`<= 0`, requiring `60` closes).
- **`vix_level`:** Latest `INDIAVIX` close strictly before `open_date` (or on/before `cutoff_ist_date` when `open_date` is `None`).
- **Same-day leakage prevention:** `filter_indices_as_of()` enforces `15:30 IST` (`10:00 UTC`) market-close availability for `NIFTY50` and `INDIAVIX`, excluding incomplete same-day sessions.
- **Gap-tolerance improvement (`_trailing_window_has_gap`):** Previously, `max_gap_weekdays = 5` could silently allow up to `4` missing trading sessions inside a trailing window. When `holidays` or `special_trading_days` are supplied, `_trailing_window_has_gap()` now verifies every consecutive session gap against expected exchange trading days so **any** missing trading session triggers `NaN` (`insufficient_market_history`) while legitimate multi-day exchange closures remain valid.

---

## 5. Rollback Procedure

To restore the pre-recovery `indices.parquet` cleanly:
1. Verify backup metadata at `$IPO_RADAR_CONFIG/backups/indices.parquet.20261214T054024Z.meta.json`.
2. Copy `$IPO_RADAR_CONFIG/backups/indices.parquet.20261214T054024Z.bak` atomically via a temp file in `data/processed/` + `os.replace` onto `data/processed/indices.parquet`.
3. Confirm `sha256sum data/processed/indices.parquet` matches `198c77b997c136382187144a75f31d985b6cdc017e3c7934e30535d7778f3840`.
