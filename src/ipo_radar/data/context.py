"""Market-regime features, from the last trading day STRICTLY BEFORE the date of interest (no look-ahead).

Benchmarks (SPEC): IN_MAIN and IN_SME -> NIFTY50 with INDIAVIX, US -> SP500 with VIX, HK -> HSI with no
volatility series (vix_level NaN), OTHER -> none. Each lookup uses the benchmark's own trading calendar, so a
weekend or holiday date maps to the previous trading day.

Definitions:
- idx_ret_5d / idx_ret_20d: percent change of the close over the trailing 5 / 20 trading days.
- idx_vol_20d: sample stdev of the last 20 daily log returns, annualised with sqrt(252), in percent.
- vix_level: the volatility index close on its last trading day before the date.
- idx_ret_issue_window: percent change from the last close before open_date to the last close on or before
  close_date. It uses data from inside the issue and is known only at close_date, so it is EXCLUDED from any
  pre-open prediction. live_context never fills it.

NaN is written (documented, never guessed) when: open_date or close_date is missing or unparseable; open_date is
before the index history starts; the trailing window is longer than the history before open_date; the market
has no benchmark or no volatility series. A benchmark symbol missing from the indices frame raises ValueError,
because that is a broken input and not a missing value.

NYSE_COMP and NASDAQ_COMP are not in schema.CONTEXT_COLS, so they are not filled here.

Live (live_context): the same features as of today. The benchmark's last close must be at most
LIVE_MAX_STALE_WEEKDAYS weekdays old, or its features are NaN with a note. For NIFTY 50 and INDIA VIX the
previous close from NSE allIndices (a dated close, not the intraday quote) is appended to the local series when it
is newer. NSE is optional: when it cannot be reached, the local series is used alone.
"""
from __future__ import annotations

import math
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from datetime import date, datetime, time, timezone
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from ipo_radar.data import indices as index_data
from ipo_radar.errors import SourceError
from ipo_radar.live import _http, nse
from ipo_radar.schema import CONTEXT_COLS, MARKETS

BENCHMARKS: dict[str, tuple[str | None, str | None]] = {
    "IN_MAIN": ("NIFTY50", "INDIAVIX"),
    "IN_SME": ("NIFTY50", "INDIAVIX"),
    "US": ("SP500", "VIX"),
    "HK": ("HSI", None),
    "OTHER": (None, None),
}
assert set(BENCHMARKS) == set(MARKETS)

EXTENDED_CONTEXT_COLS: tuple[str, ...] = (*CONTEXT_COLS, "idx_ret_10d", "idx_drawdown_60d")
TRADING_DAYS = 252
DRAWDOWN_WINDOW = 60
LIVE_MAX_STALE_WEEKDAYS = 5          # weekdays, not exchange holidays: a holiday counts as a day, so this is stricter
NSE_NAMES = {"NIFTY50": "NIFTY 50", "INDIAVIX": "INDIA VIX"}   # NSE allIndices row names
NSE_MISMATCH = 0.005                 # relative gap that is reported when NSE and the local close disagree on a date
MARKET_TIMEZONE_NAME = "Asia/Kolkata"
MARKET_TZ = ZoneInfo(MARKET_TIMEZONE_NAME)
_SYMBOL_SESSION_CLOSE: dict[str, tuple[ZoneInfo, time]] = {
    "NIFTY50": (MARKET_TZ, time(15, 30)),
    "INDIAVIX": (MARKET_TZ, time(15, 30)),
    "SENSEX": (MARKET_TZ, time(15, 30)),
    "HSI": (ZoneInfo("Asia/Hong_Kong"), time(16, 0)),
    "SP500": (ZoneInfo("America/New_York"), time(16, 0)),
    "VIX": (ZoneInfo("America/New_York"), time(16, 0)),
}


@dataclass(frozen=True)
class _Calendar:
    dates: np.ndarray   # datetime64[ns], strictly increasing
    close: np.ndarray   # float, all > 0


def _calendar_from_frame(frame: pd.DataFrame) -> _Calendar:
    rows = frame[["date", "close"]].dropna()
    rows = rows[rows["close"] > 0].sort_values("date").drop_duplicates("date", keep="last")
    if rows.empty:
        raise ValueError("no usable rows for the benchmark")
    dates = pd.to_datetime(rows["date"]).to_numpy("datetime64[ns]")
    return _Calendar(dates, rows["close"].to_numpy(float))


def _calendar(indices: pd.DataFrame, symbol: str) -> _Calendar:
    rows = indices.loc[indices["symbol"] == symbol]
    if rows.empty:
        raise ValueError(f"indices frame has no rows for {symbol}")
    return _calendar_from_frame(rows)


def _last_before(cal: _Calendar, when: np.ndarray) -> np.ndarray:
    """Position of the last trading day strictly before each date; -1 if none or the date is NaT."""
    pos = np.searchsorted(cal.dates, when, side="left") - 1
    return np.where(np.isnat(when), -1, pos)


def _last_on_or_before(cal: _Calendar, when: np.ndarray) -> np.ndarray:
    pos = np.searchsorted(cal.dates, when, side="right") - 1
    return np.where(np.isnat(when), -1, pos)


def _trailing(cal: _Calendar, pos: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """ret_5d, ret_20d (percent) and vol_20d (annualised percent) at each position; NaN where history is short."""
    ret5, _, ret20, vol, _ = _trailing_extended(cal, pos)
    return ret5, ret20, vol


def _trailing_extended(
    cal: _Calendar, pos: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """ret_5d, ret_10d, ret_20d (percent), vol_20d (annualised percent), and drawdown_60d (percent <= 0)."""
    close = cal.close
    rets = []
    for k in (5, 10, 20):
        ret = np.full(len(pos), np.nan)
        ok = pos >= k
        ret[ok] = (close[pos[ok]] / close[pos[ok] - k] - 1.0) * 100.0
        rets.append(ret)
    log_ret = np.full(len(close), np.nan)
    log_ret[1:] = np.diff(np.log(close))
    vol = np.full(len(pos), np.nan)
    ok = pos >= 20
    if ok.any():
        # Window j holds log_ret[j:j+20]; the 20 returns ending at position p start at p-19 (always >= 1 here).
        windows = sliding_window_view(log_ret, 20)
        vol[ok] = windows[pos[ok] - 19].std(axis=1, ddof=1) * np.sqrt(TRADING_DAYS) * 100.0
    dd = np.full(len(pos), np.nan)
    ok_dd = pos >= (DRAWDOWN_WINDOW - 1)
    if ok_dd.any() and len(close) >= DRAWDOWN_WINDOW:
        peaks = sliding_window_view(close, DRAWDOWN_WINDOW).max(axis=1)
        p_ok = pos[ok_dd]
        dd[ok_dd] = (close[p_ok] / peaks[p_ok - (DRAWDOWN_WINDOW - 1)] - 1.0) * 100.0
    return rets[0], rets[1], rets[2], vol, dd


def _issue_window(cal: _Calendar, pos_pre: np.ndarray, close_when: np.ndarray) -> np.ndarray:
    """Percent change from the pre-open close to the close on or before close_date. NaN unless a trading day lies in it."""
    pos_close = _last_on_or_before(cal, close_when)
    ok = (pos_pre >= 0) & (pos_close > pos_pre)
    out = np.full(len(pos_pre), np.nan)
    out[ok] = (cal.close[pos_close[ok]] / cal.close[pos_pre[ok]] - 1.0) * 100.0
    return out


def add_context(ipos: pd.DataFrame, indices: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ipos with CONTEXT_COLS filled from the index closes. The input is not modified."""
    out = ipos.copy()
    for col in CONTEXT_COLS:
        out[col] = np.nan
    open_when = pd.to_datetime(out["open_date"], errors="coerce").to_numpy("datetime64[ns]")
    close_when = pd.to_datetime(out["close_date"], errors="coerce").to_numpy("datetime64[ns]")
    for market, (bench, vol) in BENCHMARKS.items():
        mask = (out["market"] == market).to_numpy()
        if bench is None or not mask.any():
            continue
        cal = _calendar(indices, bench)
        pos = _last_before(cal, open_when[mask])
        ret5, ret20, vol20 = _trailing(cal, pos)
        out.loc[mask, "idx_ret_5d"] = ret5
        out.loc[mask, "idx_ret_20d"] = ret20
        out.loc[mask, "idx_vol_20d"] = vol20
        out.loc[mask, "idx_ret_issue_window"] = _issue_window(cal, pos, close_when[mask])
        if vol is not None:
            vcal = _calendar(indices, vol)
            vpos = _last_before(vcal, open_when[mask])
            vix = np.full(len(vpos), np.nan)
            ok = vpos >= 0
            vix[ok] = vcal.close[vpos[ok]]
            out.loc[mask, "vix_level"] = vix
    return out


def compute_extended_market_features(
    ipos: pd.DataFrame,
    indices: pd.DataFrame,
    *,
    date_col: str = "open_date",
    cutoff_utc: datetime | None = None,
) -> pd.DataFrame:
    """Compute strictly pre-cutoff `idx_ret_10d` and `idx_drawdown_60d` for each row without mutating `ipos`."""
    out = pd.DataFrame(
        {
            "idx_ret_10d": np.full(len(ipos), np.nan, dtype="float64"),
            "idx_drawdown_60d": np.full(len(ipos), np.nan, dtype="float64"),
        },
        index=ipos.index,
    )
    if ipos.empty or indices is None or indices.empty or date_col not in ipos.columns:
        return out
    eff_indices = filter_indices_as_of(indices, cutoff_utc=cutoff_utc) if cutoff_utc is not None else indices
    if eff_indices.empty:
        return out
    when = pd.to_datetime(ipos[date_col], errors="coerce").to_numpy("datetime64[ns]")
    available_symbols = set(eff_indices["symbol"].dropna().astype(str).unique())
    for market, (bench, _) in BENCHMARKS.items():
        mask = (ipos["market"].astype(str) == market).to_numpy()
        if bench is None or not mask.any() or bench not in available_symbols:
            continue
        cal = _calendar(eff_indices, bench)
        pos = _last_before(cal, when[mask])
        _, ret10, _, _, dd60 = _trailing_extended(cal, pos)
        out.loc[mask, "idx_ret_10d"] = ret10
        out.loc[mask, "idx_drawdown_60d"] = dd60
    return out


# ---- live ------------------------------------------------------------------------------------------

def _nse_previous_closes() -> tuple[dict[str, tuple[pd.Timestamp, float]], list[str]]:
    """Dated previous closes for NIFTY 50 and INDIA VIX from NSE allIndices. Empty dict plus a note on failure."""
    client = _http.make_client()
    try:
        nse._warm(client)
        payload = nse._api_json(client, "/api/allIndices")
    except SourceError as exc:
        return {}, [f"NSE allIndices unavailable, local series used: {exc}"]
    finally:
        client.close()
    rows = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(rows, list):
        return {}, ["NSE allIndices has no data list (layout changed?), local series used"]
    out: dict[str, tuple[pd.Timestamp, float]] = {}
    notes: list[str] = []
    for symbol, name in NSE_NAMES.items():
        row = next((r for r in rows if isinstance(r, dict) and r.get("index") == name), None)
        if row is None:
            notes.append(f"NSE allIndices has no {name} row")
            continue
        try:
            when = pd.to_datetime(row["previousDay"], format="%d-%b-%Y")
            close = float(row["previousDayVal"])
        except (KeyError, TypeError, ValueError) as exc:
            notes.append(f"NSE {name} previous close unreadable ({type(exc).__name__})")
            continue
        if not math.isfinite(close) or close <= 0:
            notes.append(f"NSE {name} previous close not positive: {close}")
            continue
        out[symbol] = (when, close)
    return out, notes


def _live_calendar(local: pd.DataFrame | None, symbol: str, nse_point: tuple[pd.Timestamp, float] | None
                   ) -> tuple[_Calendar | None, list[str]]:
    """Local closes plus, when newer, the dated NSE previous close. Never overwrites a local value."""
    notes: list[str] = []
    frame = (local.loc[local["symbol"] == symbol, ["date", "close"]] if local is not None
             else pd.DataFrame(columns=["date", "close"]))
    if nse_point is not None:
        when, close = nse_point
        last = frame["date"].max() if len(frame) else None
        if last is None or when > last:
            frame = pd.concat([frame, pd.DataFrame({"date": [when], "close": [close]})], ignore_index=True)
            notes.append(f"{symbol}: NSE previous close {when.date()} appended")
        elif when == last:
            local_close = float(frame.loc[frame["date"] == last, "close"].iloc[-1])
            if abs(close / local_close - 1.0) > NSE_MISMATCH:
                notes.append(f"{symbol}: NSE close {close} differs from local {local_close} on {when.date()}")
    if frame.empty or frame["close"].dropna().empty:
        return None, notes + [f"no local data for {symbol}"]
    return _calendar_from_frame(frame), notes


def _is_fresh(cal: _Calendar, today: pd.Timestamp) -> bool:
    last = pd.Timestamp(cal.dates[-1]).to_datetime64().astype("datetime64[D]")
    return int(np.busday_count(last, today.to_datetime64().astype("datetime64[D]"))) <= LIVE_MAX_STALE_WEEKDAYS


def _live_benchmark(cal: _Calendar | None, symbol: str, today: pd.Timestamp, notes: list[str]
                    ) -> tuple[np.ndarray | None, pd.Timestamp | None]:
    """Position of the last close before today, as a one-element array, with that date. (None, None) when stale or missing."""
    if cal is None:
        return None, None
    if not _is_fresh(cal, today):
        last = pd.Timestamp(cal.dates[-1]).date()
        notes.append(f"{symbol} last close {last} is older than {LIVE_MAX_STALE_WEEKDAYS} trading days; NaN")
        return None, None
    pos = int(_last_before(cal, np.array([today.to_datetime64()]))[0])
    if pos < 0:
        notes.append(f"{symbol} has no close before {today.date()}; NaN")
        return None, None
    return np.array([pos]), pd.Timestamp(cal.dates[pos])


def live_context(market: str, today: date | None = None) -> dict:
    """EXTENDED_CONTEXT_COLS as of today for a live IPO in `market`, plus 'context_as_of' and 'context_notes'.

    idx_ret_issue_window is always NaN here: it needs the close of the issue, which does not exist yet.
    """
    if market not in BENCHMARKS:
        raise ValueError(f"unknown market {market!r}")
    today_ts = pd.Timestamp(today or date.today())
    bench, vol = BENCHMARKS[market]
    out: dict = {col: math.nan for col in EXTENDED_CONTEXT_COLS}
    notes: list[str] = []
    as_of = None
    if bench is None:
        notes.append(f"{market} has no benchmark index; context NaN")
        return {**out, "context_as_of": None, "context_notes": notes}
    local = index_data.load_indices()
    if local is None:
        notes.append("indices.parquet not built; context NaN")
        return {**out, "context_as_of": None, "context_notes": notes}

    nse_points: dict[str, tuple[pd.Timestamp, float]] = {}
    if market in ("IN_MAIN", "IN_SME"):
        nse_points, nse_notes = _nse_previous_closes()
        notes.extend(nse_notes)

    bench_cal, bench_notes = _live_calendar(local, bench, nse_points.get(bench))
    notes.extend(bench_notes)
    pos, as_of_ts = _live_benchmark(bench_cal, bench, today_ts, notes)
    if pos is not None:
        ret5, ret10, ret20, vol20, dd60 = _trailing_extended(bench_cal, pos)
        out["idx_ret_5d"] = float(ret5[0])
        out["idx_ret_10d"] = float(ret10[0])
        out["idx_ret_20d"] = float(ret20[0])
        out["idx_vol_20d"] = float(vol20[0])
        out["idx_drawdown_60d"] = float(dd60[0])
        as_of = as_of_ts.date()
    notes.append("idx_ret_issue_window not computed live: it needs the issue close")

    if vol is not None:
        vol_cal, vol_notes = _live_calendar(local, vol, nse_points.get(vol))
        notes.extend(vol_notes)
        vpos, _ = _live_benchmark(vol_cal, vol, today_ts, notes)
        if vpos is not None:
            out["vix_level"] = float(vol_cal.close[vpos[0]])
    return {**out, "context_as_of": as_of, "context_notes": notes}


_EXPLICIT_TS_COLS = ("available_at_utc", "timestamp_utc", "observed_at_utc", "source_timestamp")


def _coerce_cutoff_utc(cutoff_utc: datetime) -> datetime:
    if not isinstance(cutoff_utc, datetime) or cutoff_utc.tzinfo is None or cutoff_utc.utcoffset() is None:
        raise ValueError("cutoff_utc must be a timezone-aware datetime")
    return cutoff_utc.astimezone(timezone.utc)


def _coerce_plain_date(value: date | datetime | pd.Timestamp | str | None) -> date | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        if value.tzinfo is not None and value.utcoffset() is not None:
            return value.astimezone(MARKET_TZ).date()
        return value.date()
    if isinstance(value, date):
        return value
    ts = pd.to_datetime(value, errors="coerce")
    if pd.isna(ts):
        raise ValueError(f"unparseable open_date: {value!r}")
    return ts.date()


def _parse_explicit_utc(value: Any) -> datetime | None:
    """Parse an explicit availability timestamp; returns None for missing, unparseable, or tz-naive inputs."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    if isinstance(value, pd.Timestamp):
        if pd.isna(value) or value.tzinfo is None or value.utcoffset() is None:
            return None
        return value.to_pydatetime().astimezone(timezone.utc)
    if isinstance(value, datetime):
        if value.tzinfo is None or value.utcoffset() is None:
            return None
        return value.astimezone(timezone.utc)
    if isinstance(value, str):
        txt = value.strip()
        if not txt:
            return None
        if txt.endswith("Z"):
            txt = f"{txt[:-1]}+00:00"
        try:
            dt = datetime.fromisoformat(txt)
        except ValueError:
            return None
        if dt.tzinfo is None or dt.utcoffset() is None:
            return None
        return dt.astimezone(timezone.utc)
    return None


def _parse_index_row_date(
    value: Any,
    *,
    symbol: str,
) -> tuple[date | None, datetime | None, str | None]:
    """Return `(trading_date, available_utc, failure_kind)` for one index row."""
    if value is None:
        return None, None, "unknown_timestamp"
    if isinstance(value, float) and math.isnan(value):
        return None, None, "unknown_timestamp"
    if isinstance(value, str):
        txt = value.strip()
        if not txt:
            return None, None, "unknown_timestamp"
        if txt.endswith("Z"):
            txt = f"{txt[:-1]}+00:00"
        try:
            if len(txt) == 10 and txt[4] == "-" and txt[7] == "-":
                value = date.fromisoformat(txt)
            else:
                value = datetime.fromisoformat(txt)
        except ValueError:
            parsed = pd.to_datetime(txt, errors="coerce")
            if pd.isna(parsed):
                return None, None, "unknown_timestamp"
            value = parsed

    sym_tz, close_t = _SYMBOL_SESSION_CLOSE.get(symbol, (MARKET_TZ, time(15, 30)))

    if isinstance(value, pd.Timestamp):
        if pd.isna(value):
            return None, None, "unknown_timestamp"
        if value.tzinfo is not None and value.utcoffset() is not None:
            dt_utc = value.to_pydatetime().astimezone(timezone.utc)
            trading_d = dt_utc.astimezone(sym_tz).date()
            sess_close = datetime.combine(trading_d, close_t, tzinfo=sym_tz).astimezone(timezone.utc)
            non_midnight = (dt_utc.hour, dt_utc.minute, dt_utc.second, dt_utc.microsecond) != (0, 0, 0, 0)
            avail = max(dt_utc, sess_close) if non_midnight else sess_close
            return trading_d, avail, None
        non_midnight = (value.hour, value.minute, value.second, value.microsecond) != (0, 0, 0, 0)
        if non_midnight:
            return None, None, "unknown_timestamp"
        trading_d = value.date()
        sess_close = datetime.combine(trading_d, close_t, tzinfo=sym_tz).astimezone(timezone.utc)
        return trading_d, sess_close, None

    if isinstance(value, datetime):
        if value.tzinfo is not None and value.utcoffset() is not None:
            dt_utc = value.astimezone(timezone.utc)
            trading_d = dt_utc.astimezone(sym_tz).date()
            sess_close = datetime.combine(trading_d, close_t, tzinfo=sym_tz).astimezone(timezone.utc)
            non_midnight = (dt_utc.hour, dt_utc.minute, dt_utc.second, dt_utc.microsecond) != (0, 0, 0, 0)
            avail = max(dt_utc, sess_close) if non_midnight else sess_close
            return trading_d, avail, None
        non_midnight = (value.hour, value.minute, value.second, value.microsecond) != (0, 0, 0, 0)
        if non_midnight:
            return None, None, "unknown_timestamp"
        trading_d = value.date()
        sess_close = datetime.combine(trading_d, close_t, tzinfo=sym_tz).astimezone(timezone.utc)
        return trading_d, sess_close, None

    if isinstance(value, date):
        sess_close = datetime.combine(value, close_t, tzinfo=sym_tz).astimezone(timezone.utc)
        return value, sess_close, None

    parsed = pd.to_datetime(value, errors="coerce")
    if pd.isna(parsed):
        return None, None, "unknown_timestamp"
    return _parse_index_row_date(parsed, symbol=symbol)


def _validate_indices_schema(indices: pd.DataFrame) -> None:
    if not isinstance(indices, pd.DataFrame):
        raise TypeError(f"indices must be a pandas DataFrame or None, got {type(indices).__name__}")
    req = {"date", "symbol", "close"}
    missing = sorted(req - set(indices.columns))
    if missing:
        raise ValueError(f"indices frame missing required columns: {missing}")


def filter_indices_as_of(
    indices: pd.DataFrame,
    *,
    cutoff_utc: datetime,
    holidays: Collection[date] = (),
    return_stats: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, dict[str, int]]:
    """Keep strictly eligible index closes whose session closed at or before `cutoff_utc`.

    Unknown, missing, unparseable, or timezone-naive non-midnight timestamps remain ineligible.
    Same-day incomplete sessions before exchange close (`15:30 IST` for NSE benchmarks) are excluded.
    """
    _validate_indices_schema(indices)
    cutoff_dt = _coerce_cutoff_utc(cutoff_utc)
    if indices.empty:
        empty = pd.DataFrame(columns=["date", "symbol", "close"])
        stats = {"total_rows": 0, "eligible_rows": 0, "dropped_unknown_timestamp": 0, "dropped_future_or_incomplete": 0, "dropped_invalid_close": 0, "dropped_holiday": 0}
        return (empty, stats) if return_stats else empty

    hol_set = set(holidays or ())
    ts_col = next((c for c in _EXPLICIT_TS_COLS if c in indices.columns), None)
    explicit_vals = indices[ts_col].tolist() if ts_col is not None else [None] * len(indices)

    kept_rows: list[dict[str, Any]] = []
    dropped_unknown = 0
    dropped_future = 0
    dropped_invalid_close = 0
    dropped_holiday = 0

    for raw_dt, raw_sym, raw_close, raw_exp_ts in zip(
        indices["date"].tolist(),
        indices["symbol"].tolist(),
        indices["close"].tolist(),
        explicit_vals,
    ):
        if raw_sym is None or (isinstance(raw_sym, float) and math.isnan(raw_sym)):
            dropped_unknown += 1
            continue
        sym = str(raw_sym).strip()
        if not sym:
            dropped_unknown += 1
            continue

        trading_d, avail_utc, err_kind = _parse_index_row_date(raw_dt, symbol=sym)
        if trading_d is None or avail_utc is None or err_kind is not None:
            dropped_unknown += 1
            continue

        if ts_col is not None:
            exp_utc = _parse_explicit_utc(raw_exp_ts)
            if exp_utc is None:
                dropped_unknown += 1
                continue
            avail_utc = max(avail_utc, exp_utc)

        if avail_utc > cutoff_dt:
            dropped_future += 1
            continue
        if trading_d in hol_set:
            dropped_holiday += 1
            continue

        try:
            close_val = float(raw_close)
        except (TypeError, ValueError):
            dropped_invalid_close += 1
            continue
        if not math.isfinite(close_val) or close_val <= 0.0:
            dropped_invalid_close += 1
            continue

        kept_rows.append({"date": pd.Timestamp(trading_d), "symbol": sym, "close": close_val})

    out_df = pd.DataFrame(kept_rows, columns=["date", "symbol", "close"])
    if not out_df.empty:
        out_df["date"] = pd.to_datetime(out_df["date"])
        out_df["close"] = out_df["close"].astype(float)
    stats = {
        "total_rows": len(indices),
        "eligible_rows": len(out_df),
        "dropped_unknown_timestamp": dropped_unknown,
        "dropped_future_or_incomplete": dropped_future,
        "dropped_invalid_close": dropped_invalid_close,
        "dropped_holiday": dropped_holiday,
    }
    return (out_df, stats) if return_stats else out_df


def point_in_time_context(
    market: str,
    *,
    indices: pd.DataFrame | None,
    cutoff_utc: datetime,
    open_date: date | datetime | pd.Timestamp | str | None = None,
    holidays: Collection[date] = (),
    max_stale_weekdays: int = LIVE_MAX_STALE_WEEKDAYS,
) -> dict[str, Any]:
    """Shared offline point-in-time market context matching historical training & live contracts.

    Uses only completed trading sessions available at or before `cutoff_utc` (zero network calls).
    When `open_date` is known, preserves the training definition (closes strictly before `open_date`).
    """
    if market not in BENCHMARKS:
        raise ValueError(f"unknown market {market!r}")
    cutoff_dt = _coerce_cutoff_utc(cutoff_utc)
    cutoff_ist_date = cutoff_dt.astimezone(MARKET_TZ).date()
    open_d = _coerce_plain_date(open_date)

    out: dict[str, float] = {col: math.nan for col in EXTENDED_CONTEXT_COLS}
    notes: list[str] = ["idx_ret_issue_window excluded before issue close settlement"]

    bench, vol = BENCHMARKS[market]
    if bench is None:
        notes.append(f"{market} has no benchmark index; context NaN")
        return {
            **out,
            "stale": True,
            "status": "no_benchmark",
            "context_as_of": None,
            "context_notes": notes,
            "filtered_indices": pd.DataFrame(columns=["date", "symbol", "close"]),
            "filter_stats": {},
        }

    if indices is None:
        notes.append("indices frame missing; context NaN")
        return {
            **out,
            "stale": True,
            "status": "missing_market_data",
            "context_as_of": None,
            "context_notes": notes,
            "filtered_indices": None,
            "filter_stats": {},
        }

    _validate_indices_schema(indices)
    if indices.empty:
        notes.append("indices history empty; context NaN")
        return {
            **out,
            "stale": True,
            "status": "empty_market_history",
            "context_as_of": None,
            "context_notes": notes,
            "filtered_indices": pd.DataFrame(columns=["date", "symbol", "close"]),
            "filter_stats": {"total_rows": 0, "eligible_rows": 0},
        }

    eligible_df, stats = filter_indices_as_of(
        indices,
        cutoff_utc=cutoff_dt,
        holidays=holidays,
        return_stats=True,
    )
    if stats["dropped_unknown_timestamp"]:
        notes.append(f"excluded {stats['dropped_unknown_timestamp']} rows with unknown/unparseable market timestamps")
    if stats["dropped_future_or_incomplete"]:
        notes.append(f"excluded {stats['dropped_future_or_incomplete']} future or incomplete session rows")

    ref_date = min(open_d, cutoff_ist_date) if open_d is not None else cutoff_ist_date
    ref_ts = pd.Timestamp(ref_date)

    def _eligible_symbol_cal(symbol: str) -> _Calendar | None:
        sub = eligible_df.loc[eligible_df["symbol"] == symbol]
        if open_d is not None and not sub.empty:
            sub = sub.loc[sub["date"] < pd.Timestamp(open_d)]
        if sub.empty:
            return None
        return _calendar_from_frame(sub)

    bench_cal = _eligible_symbol_cal(bench)
    as_of: date | None = None
    bench_ok = False
    bench_stale = False

    if bench_cal is None:
        notes.append(f"no eligible {bench} closes at cutoff {cutoff_dt.isoformat()}")
    else:
        last_bench_date = pd.Timestamp(bench_cal.dates[-1]).date()
        age_weekdays = int(
            np.busday_count(
                pd.Timestamp(last_bench_date).to_datetime64().astype("datetime64[D]"),
                ref_ts.to_datetime64().astype("datetime64[D]"),
            )
        )
        if age_weekdays > int(max_stale_weekdays):
            bench_stale = True
            notes.append(f"{bench} last close {last_bench_date} is older than {max_stale_weekdays} trading days; NaN")
        else:
            pos_arr = _last_on_or_before(bench_cal, np.array([ref_ts.to_datetime64()]))
            pos = int(pos_arr[0])
            if pos < 0:
                notes.append(f"{bench} has no eligible close on or before {ref_date}; NaN")
            else:
                ret5, ret10, ret20, vol20, dd60 = _trailing_extended(bench_cal, pos_arr)
                out["idx_ret_5d"] = float(ret5[0])
                out["idx_ret_10d"] = float(ret10[0])
                out["idx_ret_20d"] = float(ret20[0])
                out["idx_vol_20d"] = float(vol20[0])
                out["idx_drawdown_60d"] = float(dd60[0])
                as_of = pd.Timestamp(bench_cal.dates[pos]).date()
                bench_ok = math.isfinite(out["idx_ret_5d"])

    if vol is not None:
        vol_cal = _eligible_symbol_cal(vol)
        if vol_cal is None:
            notes.append(f"no eligible {vol} closes at cutoff {cutoff_dt.isoformat()}")
        else:
            last_vol_date = pd.Timestamp(vol_cal.dates[-1]).date()
            vol_age = int(
                np.busday_count(
                    pd.Timestamp(last_vol_date).to_datetime64().astype("datetime64[D]"),
                    ref_ts.to_datetime64().astype("datetime64[D]"),
                )
            )
            if vol_age > int(max_stale_weekdays):
                notes.append(f"{vol} last close {last_vol_date} is older than {max_stale_weekdays} trading days; vix_level NaN")
            else:
                vpos_arr = _last_on_or_before(vol_cal, np.array([ref_ts.to_datetime64()]))
                vpos = int(vpos_arr[0])
                if vpos >= 0:
                    out["vix_level"] = float(vol_cal.close[vpos])

    any_finite = any(math.isfinite(float(v)) for v in out.values() if v is not None)
    if bench_stale:
        status = "stale_market_data"
        stale = True
    elif bench_cal is None:
        status = "insufficient_or_ineligible_market_data"
        stale = True
    elif not bench_ok or not any_finite:
        status = "insufficient_market_history"
        stale = True
    else:
        status = "ok"
        stale = False

    return {
        **out,
        "stale": stale,
        "status": status,
        "context_as_of": as_of,
        "context_notes": notes,
        "filtered_indices": eligible_df,
        "filter_stats": stats,
    }
