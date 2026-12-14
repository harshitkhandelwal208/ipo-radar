"""Daily closes for the index symbols used as market context -> data/processed/indices.parquet.

Offline by design: every rung reads a file already downloaded under data/raw/kaggle/<owner>__<slug>/
(catalogue and warnings in docs/data_sources/kaggle.md). No network is used here; live values come from
context.live_context.

Source ladder per symbol: the first rung is the primary series. Later rungs are spliced in only where
they overlap the series so far and agree on the overlap: the largest close difference must be at most
MAX_DIFF, measured over at least MIN_OVERLAP shared dates. A rung that disagrees stops the splice for that
symbol and is reported. Missing days are never forward-filled, so a gap stays a gap (context becomes NaN).

Known exclusions (see docs/data_sources/kaggle.md):
- debashis74017 VIX_History.csv is US VIX, not India VIX.
- saurabhbadole NIFTY and SENSEX files hold about one month (rolling); only its India VIX file is used.
- ruanqian Shanghai file is forward-adjusted (前复权), so it differs from raw closes; not used.
- mukhazarahmad INDICES_DATA.csv has a two-row header and is not needed for any symbol; not used.
"""
from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any
from urllib.parse import quote
import zipfile
from zoneinfo import ZoneInfo

import httpx
import pandas as pd

from ipo_radar import config
from ipo_radar.errors import SourceError

SYMBOLS = ("NIFTY50", "SENSEX", "INDIAVIX", "SP500", "NYSE_COMP", "NASDAQ_COMP", "VIX", "HSI", "SHCOMP")
START = pd.Timestamp("2005-01-01")      # India VIX simply starts later (2009/2010)
KAGGLE = config.RAW / "kaggle"
MAX_DIFF = 0.005                        # 0.5 %: largest close difference allowed on an overlap
MIN_OVERLAP = 20                        # shared dates needed before two sources can be compared
MAX_BAD_ROWS = 0.001                    # share of rows with an unreadable date or close before a file is rejected
_IST = ZoneInfo("Asia/Kolkata")
_NSE_SESSION_CLOSE = time(15, 30)
_NSE_HISTORY_ENDPOINTS: dict[str, tuple[str, str]] = {
    "NIFTY50": ("/api/historicalOR/indicesHistory", "NIFTY 50"),
    "INDIAVIX": ("/api/historicalOR/vixhistory", "INDIA VIX"),
}


@dataclass(frozen=True)
class Layout:
    date_col: str
    close_col: str
    symbol_col: str | None = None       # long files: keep the rows whose symbol_col equals the rung key
    date_format: str | None = None
    skiprows: tuple[int, ...] | None = None
    excel: bool = False


@dataclass(frozen=True)
class Rung:
    label: str                          # shown in coverage notes and docs
    folder: str                         # folder name under data/raw/kaggle/
    pattern: str                        # file name or glob inside that folder
    layout: Layout
    key: str | None = None              # symbol inside a long file (e.g. "^GSPC")


BELBINO = "belbino__global-financial-markets-dataset-2010-present"
BELBINO_FILE = "global_financial_markets_2000_Now.csv"
MATTIUZC = "mattiuzc__stock-exchange-data"
MATTIUZC_FILE = "indexProcessed.csv"
_LONG_BELBINO = Layout("date", "close", symbol_col="symbol")
_LONG_MATTIUZC = Layout("Date", "Close", symbol_col="Index")

# Ordered per symbol: primary first. Only files that were checked on disk are listed.
LADDER: dict[str, list[Rung]] = {
    "SP500": [
        Rung("belbino ^GSPC", BELBINO, BELBINO_FILE, _LONG_BELBINO, key="^GSPC"),
        Rung("henryhan117 SPX.csv", "henryhan117__sp-500-historical-data", "SPX.csv", Layout("Date", "Close")),
    ],
    "NASDAQ_COMP": [
        Rung("belbino ^IXIC", BELBINO, BELBINO_FILE, _LONG_BELBINO, key="^IXIC"),
        Rung("mattiuzc IXIC", MATTIUZC, MATTIUZC_FILE, _LONG_MATTIUZC, key="IXIC"),
    ],
    "HSI": [
        Rung("belbino ^HSI", BELBINO, BELBINO_FILE, _LONG_BELBINO, key="^HSI"),
        Rung("rushil999 HSI.csv", "rushil999__hang-seng-historical-prices", "HSI.csv", Layout("Date", "Close")),
        Rung("mattiuzc HSI", MATTIUZC, MATTIUZC_FILE, _LONG_MATTIUZC, key="HSI"),
    ],
    "SHCOMP": [
        Rung("belbino 000001.SS", BELBINO, BELBINO_FILE, _LONG_BELBINO, key="000001.SS"),
        Rung("mattiuzc 000001.SS", MATTIUZC, MATTIUZC_FILE, _LONG_MATTIUZC, key="000001.SS"),
        Rung("code1110 YF000001-SS", "code1110__yfinance-world-indices-price-data", "YF000001-SS.csv",
             Layout("date", "close")),
    ],
    "SENSEX": [
        Rung("belbino ^BSESN", BELBINO, BELBINO_FILE, _LONG_BELBINO, key="^BSESN"),
        Rung("avtnshm CSVForDate (1).xlsx", "avtnshm__bombay-stock-exchange-bse-sensex-index-2005-2024",
             "CSVForDate (1).xlsx", Layout("Date", "Close", excel=True)),
    ],
    "NIFTY50": [
        Rung("belbino ^NSEI", BELBINO, BELBINO_FILE, _LONG_BELBINO, key="^NSEI"),
        Rung("sudalairajkumar NIFTY 50.csv", "sudalairajkumar__nifty-indices-dataset", "NIFTY 50.csv",
             Layout("Date", "Close")),
        Rung("debashis74017 NIFTY 50_Data.csv", "debashis74017__stock-market-index-data-india-1990-2022",
             "NIFTY 50_Data.csv", Layout("Date", "Close", date_format="%d %b %Y")),
    ],
    # A rung that conflicts stops the splice, so the agreeing extension (saurabhbadole, to today) comes
    # before the conflicting ones (alangeorgev, sudalairajkumar; see docs/data_sources/indices.md).
    "INDIAVIX": [
        Rung("ahaanverma00 INDIA VIX", "ahaanverma00__nifty-500-and-india-vix-daily-data-2010-2026",
             "INDIA VIX*.csv", Layout("Date", "Close", date_format="%d %b %Y")),
        Rung("saurabhbadole India VIX", "saurabhbadole__indian-stock-market-indices-daily-updates",
             "India VIX.csv", Layout("Price", "Close", skiprows=(1, 2))),
        Rung("alangeorgev India VIX", "alangeorgev__india-vix-historical-2025",
             "India VIX Historical Data 101.csv", Layout("Date", "Price", date_format="%d-%m-%Y")),
        Rung("sudalairajkumar INDIAVIX", "sudalairajkumar__nifty-indices-dataset", "INDIAVIX.csv",
             Layout("Date", "Close")),
    ],
    "VIX": [
        Rung("guillemservera vix_daily", "guillemservera__vix-cboe-volatility-index-daily-updated",
             "vix_daily.csv", Layout("date", "close")),
        Rung("debashis74017 VIX_History (US CBOE)", "debashis74017__stock-market-index-data-india-1990-2022",
             "VIX_History.csv", Layout("DATE", "CLOSE", date_format="%m/%d/%Y")),
        Rung("code1110 YF-VIX", "code1110__yfinance-world-indices-price-data", "YF-VIX.csv",
             Layout("date", "close")),
    ],
    "NYSE_COMP": [
        Rung("mattiuzc NYA", MATTIUZC, MATTIUZC_FILE, _LONG_MATTIUZC, key="NYA"),
        Rung("pavankrishnanarne ^NYA", "pavankrishnanarne__global-stock-market-2008-present",
             "*_Glob*_Data.csv", Layout("Date", "Close", symbol_col="Ticker"), key="^NYA"),
        Rung("code1110 YF-NYA", "code1110__yfinance-world-indices-price-data", "YF-NYA.csv",
             Layout("date", "close")),
    ],
}


@dataclass(frozen=True)
class SymbolCoverage:
    symbol: str
    status: str                          # "ok" or "no source"
    sources: tuple[str, ...]             # rungs whose rows are in the series, primary first
    first: pd.Timestamp | None
    last: pd.Timestamp | None
    rows: int
    notes: tuple[str, ...] = field(default=())


@dataclass(frozen=True)
class IndicesBuild:
    frame: pd.DataFrame                  # columns date, symbol, close
    coverage: tuple[SymbolCoverage, ...]


def _read_one(path: Path, rung: Rung) -> pd.DataFrame:
    """One file -> frame[date, close]. Unreadable rows beyond MAX_BAD_ROWS reject the file (layout changed)."""
    lay = rung.layout
    try:
        raw = pd.read_excel(path) if lay.excel else pd.read_csv(path, skiprows=lay.skiprows)
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:
        raise SourceError(f"{rung.label}: unreadable file {path.name} ({type(exc).__name__})") from exc
    if lay.symbol_col is not None:
        if lay.symbol_col not in raw.columns:
            raise SourceError(f"{rung.label}: column {lay.symbol_col!r} missing (layout changed?)")
        raw = raw[raw[lay.symbol_col] == rung.key]
    missing = [c for c in (lay.date_col, lay.close_col) if c not in raw.columns]
    if missing:
        raise SourceError(f"{rung.label}: columns {missing} missing in {path.name} (layout changed?)")

    dates = pd.to_datetime(raw[lay.date_col], format=lay.date_format, errors="coerce")
    closes = pd.to_numeric(raw[lay.close_col], errors="coerce")
    bad_dates = dates.isna() & raw[lay.date_col].notna()
    bad_closes = closes.isna() & raw[lay.close_col].notna()
    n = max(len(raw), 1)
    if (bad_dates.sum() + bad_closes.sum()) / n > MAX_BAD_ROWS:
        raise SourceError(f"{rung.label}: {int(bad_dates.sum())} unreadable dates and "
                          f"{int(bad_closes.sum())} unreadable closes in {path.name} (layout changed?)")
    out = pd.DataFrame({"date": dates, "close": closes}).dropna()     # blanks stay missing, never 0
    out = out[out["close"] > 0].sort_values("date").drop_duplicates("date", keep="last")
    return out.reset_index(drop=True)


def _load_rung(rung: Rung) -> pd.DataFrame:
    files = sorted(p for p in (KAGGLE / rung.folder).glob(rung.pattern) if p.is_file())
    if not files:
        raise SourceError(f"{rung.label}: no file matching {rung.pattern!r} in {rung.folder}")
    frames = [_read_one(p, rung) for p in files]
    return pd.concat(frames, ignore_index=True).sort_values("date").drop_duplicates("date", keep="last")


def splice(symbol: str, loaded: list[tuple[str, pd.DataFrame]]) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Merge rungs in ladder order. Returns (frame, labels used, notes).

    A later rung adds only the dates the series does not have yet. Dates are never filled from a
    neighbour, so a gap stays a gap. A rung whose overlap disagrees by more than MAX_DIFF stops the splice.
    """
    notes: list[str] = []
    if not loaded:
        return pd.DataFrame(columns=["date", "close"]), [], notes
    label0, acc = loaded[0]
    used = [label0]
    notes.append(f"{label0}: primary, {len(acc)} rows")
    for label, cand in loaded[1:]:
        both = acc.merge(cand, on="date", suffixes=("_acc", "_cand"))
        if len(both) < MIN_OVERLAP:
            notes.append(f"{label}: {len(both)} shared dates (need {MIN_OVERLAP}), not used")
            continue
        worst = float(((both["close_cand"] / both["close_acc"]) - 1.0).abs().max())
        if worst > MAX_DIFF:
            notes.append(f"{label}: closes differ by up to {worst:.2%} on {len(both)} shared dates "
                         f"(limit {MAX_DIFF:.1%}); splicing stopped for {symbol}")
            break
        new = cand[~cand["date"].isin(acc["date"])]
        acc = pd.concat([acc, new], ignore_index=True).sort_values("date").reset_index(drop=True)
        used.append(label)
        notes.append(f"{label}: agrees on {len(both)} shared dates (max diff {worst:.3%}), added {len(new)} rows")
    return acc, used, notes


def _build_symbol(symbol: str) -> tuple[pd.DataFrame, SymbolCoverage]:
    loaded: list[tuple[str, pd.DataFrame]] = []
    notes: list[str] = []
    for rung in LADDER.get(symbol, []):
        try:
            frame = _load_rung(rung)
        except SourceError as exc:
            notes.append(str(exc))
            continue
        frame = frame[frame["date"] >= START].reset_index(drop=True)
        if frame.empty:
            notes.append(f"{rung.label}: no rows on or after {START.date()}")
            continue
        loaded.append((rung.label, frame))
    series, used, splice_notes = splice(symbol, loaded)
    notes.extend(splice_notes)
    series = series[series["date"] >= START].reset_index(drop=True)
    if series.empty:
        cov = SymbolCoverage(symbol, "no source", (), None, None, 0, tuple(notes))
        return pd.DataFrame(columns=["date", "symbol", "close"]), cov
    out = series.assign(symbol=symbol)[["date", "symbol", "close"]]
    cov = SymbolCoverage(symbol, "ok", tuple(used), out["date"].min(), out["date"].max(), len(out), tuple(notes))
    return out, cov


def build_report() -> IndicesBuild:
    """Build every symbol that has a source. Raises SourceError only if no symbol could be built."""
    frames: list[pd.DataFrame] = []
    coverage: list[SymbolCoverage] = []
    for symbol in SYMBOLS:
        frame, cov = _build_symbol(symbol)
        coverage.append(cov)
        if cov.status == "ok":
            frames.append(frame)
    if not frames:
        raise SourceError("no index symbol could be built: " + " ; ".join(
            f"{c.symbol}: {'; '.join(c.notes) or 'no rung'}" for c in coverage))
    out = pd.concat(frames, ignore_index=True).sort_values(["symbol", "date"]).reset_index(drop=True)
    config.INDICES_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(config.INDICES_PARQUET, index=False)
    return IndicesBuild(out, tuple(coverage))


def build_indices() -> pd.DataFrame:
    """Build and write data/processed/indices.parquet (columns date, symbol, close)."""
    return build_report().frame


def load_indices() -> pd.DataFrame | None:
    """The written series, or None when indices.parquet has not been built yet."""
    if not config.INDICES_PARQUET.exists():
        return None
    return pd.read_parquet(config.INDICES_PARQUET)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(65536):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_parquet(frame: pd.DataFrame, target: Path) -> None:
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    os.close(fd)
    tmp_p = Path(tmp_name)
    try:
        frame.to_parquet(tmp_p, index=False)
        with tmp_p.open("rb") as fh:
            os.fsync(fh.fileno())
        os.replace(tmp_p, target)
    finally:
        if tmp_p.exists():
            tmp_p.unlink(missing_ok=True)


def _atomic_write_private_json(payload: Mapping[str, Any], target: Path) -> None:
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(target.parent, 0o700)
    except OSError:
        pass
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    tmp_p = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(dict(payload), fh, indent=2, sort_keys=True)
            fh.flush()
            os.fsync(fh.fileno())
        try:
            os.chmod(tmp_p, 0o600)
        except OSError:
            pass
        os.replace(tmp_p, target)
        try:
            os.chmod(target, 0o600)
        except OSError:
            pass
    finally:
        if tmp_p.exists():
            tmp_p.unlink(missing_ok=True)


def inspect_indices_file(indices_path: Path) -> dict[str, Any]:
    """Capture SHA-256, schema, total row counts, and per-symbol date ranges for an indices Parquet."""
    p = Path(indices_path)
    if not p.is_file():
        return {"exists": False, "path": p.name, "sha256": None, "row_count": 0, "schema": {}, "symbols": {}}
    df = pd.read_parquet(p)
    syms: dict[str, dict[str, Any]] = {}
    if not df.empty:
        for sym, grp in df.groupby("symbol"):
            ds = pd.to_datetime(grp["date"])
            syms[str(sym)] = {
                "rows": int(len(grp)),
                "first_date": ds.min().date().isoformat(),
                "last_date": ds.max().date().isoformat(),
            }
    return {
        "exists": True,
        "path": p.name,
        "sha256": _sha256_file(p),
        "row_count": int(len(df)),
        "schema": {str(c): str(t) for c, t in df.dtypes.items()},
        "symbols": syms,
    }


def preserve_indices_backup(
    indices_path: Path | None = None,
    *,
    backup_dir: Path | None = None,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Privately preserve existing indices.parquet with 0o600 permissions and checksum metadata."""
    src = Path(indices_path or config.INDICES_PARQUET)
    if not src.is_file():
        raise FileNotFoundError(f"indices file not found: {src}")
    meta = inspect_indices_file(src)
    bdir = Path(backup_dir) if backup_dir is not None else (config.CONFIG_DIR / "backups")
    bdir.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(bdir, 0o700)
    except OSError:
        pass
    stamp = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    dst = bdir / f"indices.parquet.{stamp}.bak"
    shutil.copyfile(src, dst)
    try:
        os.chmod(dst, 0o600)
    except OSError:
        pass
    meta_path = bdir / f"indices.parquet.{stamp}.meta.json"
    _atomic_write_private_json({**meta, "backup_file": dst.name, "backed_up_at_utc": stamp}, meta_path)
    return {**meta, "backup_path": str(dst), "backup_file": dst.name, "metadata_file": meta_path.name}


def _expected_trading_days(
    start_d: date,
    end_d: date,
    *,
    holidays: Collection[date] = (),
    special_trading_days: Collection[date] = (),
) -> list[date]:
    if end_d < start_d:
        return []
    hol_set = frozenset(holidays)
    spec_set = frozenset(special_trading_days)
    out: list[date] = []
    cur = start_d
    while cur <= end_d:
        if (cur.weekday() < 5 or cur in spec_set) and cur not in hol_set:
            out.append(cur)
        cur += timedelta(days=1)
    return out


def _last_completed_session(
    now_utc: datetime,
    *,
    holidays: Collection[date] = (),
    special_trading_days: Collection[date] = (),
) -> date:
    now_ist = now_utc.astimezone(_IST)
    hol_set = frozenset(holidays)
    spec_set = frozenset(special_trading_days)
    cur = now_ist.date()
    if (cur.weekday() < 5 or cur in spec_set) and cur not in hol_set and now_ist.time() >= _NSE_SESSION_CLOSE:
        return cur
    cur -= timedelta(days=1)
    for _ in range(30):
        if (cur.weekday() < 5 or cur in spec_set) and cur not in hol_set:
            return cur
        cur -= timedelta(days=1)
    return cur


def fetch_nse_historical_index(
    symbol: str,
    start_date: date,
    end_date: date,
    *,
    client: httpx.Client | None = None,
    now_utc: datetime | None = None,
    chunk_days: int = 90,
) -> list[dict[str, Any]]:
    """Fetch dated EOD closes for `NIFTY50` or `INDIAVIX` from NSE historicalOR endpoints."""
    if symbol not in _NSE_HISTORY_ENDPOINTS:
        raise ValueError(f"unsupported NSE historical symbol {symbol!r}")
    if end_date < start_date:
        return []

    from ipo_radar.live import _http, nse

    endpoint, index_type = _NSE_HISTORY_ENDPOINTS[symbol]
    retrieved_dt = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    owns = client is None
    eff_client = client or _http.make_client()
    deduped: dict[date, dict[str, Any]] = {}
    try:
        nse._warm(eff_client)
        cur_start = start_date
        step = max(1, int(chunk_days))
        while cur_start <= end_date:
            cur_end = min(end_date, cur_start + timedelta(days=step - 1))
            from_s = cur_start.strftime("%d-%m-%Y")
            to_s = cur_end.strftime("%d-%m-%Y")
            if symbol == "NIFTY50":
                path = f"{endpoint}?indexType={quote(index_type)}&from={from_s}&to={to_s}"
            else:
                path = f"{endpoint}?from={from_s}&to={to_s}"
            payload = nse._api_json(eff_client, path)
            if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
                raise SourceError(f"nse_historicalOR: {symbol} response missing 'data' list")
            for row in payload["data"]:
                if not isinstance(row, dict):
                    continue
                raw_dt = row.get("EOD_TIMESTAMP")
                raw_close = row.get("EOD_CLOSE_INDEX_VAL")
                if not isinstance(raw_dt, str) or not raw_dt.strip():
                    raise SourceError(f"nse_historicalOR: {symbol} row missing EOD_TIMESTAMP")
                try:
                    obs_d = datetime.strptime(raw_dt.strip(), "%d-%b-%Y").date()
                    close_val = float(raw_close)  # type: ignore[arg-type]
                except (TypeError, ValueError) as exc:
                    raise SourceError(f"nse_historicalOR: {symbol} invalid row ({raw_dt!r}, {raw_close!r})") from exc
                if not math.isfinite(close_val) or close_val <= 0.0:
                    raise SourceError(f"nse_historicalOR: {symbol} non-positive close on {obs_d}: {close_val!r}")
                if obs_d > end_date or obs_d < start_date:
                    continue
                avail_utc = datetime.combine(obs_d, _NSE_SESSION_CLOSE, tzinfo=_IST).astimezone(timezone.utc).isoformat()
                src_hi = row.get("HI_TIMESTAMP") or row.get("HI_TIMESTAMP_ORDER")
                rec = {
                    "date": obs_d.isoformat(),
                    "symbol": symbol,
                    "close": close_val,
                    "available_at_utc": avail_utc,
                    "source_timestamp": str(src_hi) if src_hi else avail_utc,
                    "retrieved_at_utc": retrieved_dt.isoformat(),
                    "source": "nse_historicalOR",
                }
                if obs_d in deduped and abs(deduped[obs_d]["close"] / close_val - 1.0) > MAX_DIFF:
                    raise SourceError(f"nse_historicalOR: conflicting duplicate {symbol} close on {obs_d}")
                deduped[obs_d] = rec
            cur_start = cur_end + timedelta(days=1)
    finally:
        if owns:
            eff_client.close()

    return [deduped[d] for d in sorted(deduped)]


def sync_missing_market_indices(
    *,
    indices_path: Path | None = None,
    live_cache_path: Path | None = None,
    backup_dir: Path | None = None,
    client: httpx.Client | None = None,
    symbols: tuple[str, ...] = ("NIFTY50", "INDIAVIX"),
    holidays: Collection[date] = (),
    special_trading_days: Collection[date] = (),
    end_date: date | None = None,
    now_utc: datetime | None = None,
    max_diff: float = MAX_DIFF,
    allow_live_network: bool = False,
    create_backup: bool = True,
) -> dict[str, Any]:
    """Incrementally recover missing NSE trading sessions into indices.parquet + private provenance cache.

    Preserves existing valid rows, checks overlap agreement (`<= max_diff`), validates dates/values,
    backs up original history privately before mutation, writes atomically, and is safe to repeat.
    """
    if not allow_live_network and client is None:
        raise SourceError("live market index sync disabled; pass allow_live_network=True or inject client")

    now_dt = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    target_end = end_date or _last_completed_session(
        now_dt,
        holidays=holidays,
        special_trading_days=special_trading_days,
    )
    pq_path = Path(indices_path or config.INDICES_PARQUET)
    lc_path = Path(live_cache_path) if live_cache_path is not None else (config.LIVE_CACHE / "live_indices.json")

    if pq_path.is_file():
        base_df = pd.read_parquet(pq_path)
    else:
        base_df = pd.DataFrame(columns=["date", "symbol", "close"])

    before_meta = inspect_indices_file(pq_path)
    existing_by_sym: dict[str, dict[date, float]] = {}
    if not base_df.empty:
        for sym, grp in base_df.groupby("symbol"):
            existing_by_sym[str(sym)] = {
                pd.Timestamp(r["date"]).date(): float(r["close"])
                for _, r in grp.iterrows()
            }

    existing_cache_obs: dict[tuple[str, str], dict[str, Any]] = {}
    if lc_path.is_file():
        try:
            raw_lc = json.loads(lc_path.read_text(encoding="utf-8"))
            for item in raw_lc.get("observations") or []:
                if isinstance(item, Mapping) and item.get("date") and item.get("symbol"):
                    existing_cache_obs[(str(item["date"]), str(item["symbol"]))] = dict(item)
        except (OSError, ValueError):
            existing_cache_obs = {}

    new_rows_for_parquet: list[dict[str, Any]] = []
    recovered_provenance: list[dict[str, Any]] = []
    per_symbol_report: dict[str, Any] = {}

    for sym in symbols:
        sym_map = existing_by_sym.get(sym, {})
        existing_dates = sorted(sym_map)
        last_existing = existing_dates[-1] if existing_dates else None
        search_start = (last_existing + timedelta(days=1)) if last_existing is not None else (target_end - timedelta(days=95))
        missing_expected = [
            d
            for d in _expected_trading_days(
                search_start,
                target_end,
                holidays=holidays,
                special_trading_days=special_trading_days,
            )
            if d not in sym_map
        ]

        if not missing_expected:
            per_symbol_report[sym] = {
                "existing_last_date": last_existing.isoformat() if last_existing else None,
                "target_end_date": target_end.isoformat(),
                "missing_before": 0,
                "fetched_rows": 0,
                "added_rows": 0,
                "remaining_missing_after": 0,
                "status": "already_up_to_date",
            }
            continue

        fetch_start = last_existing if last_existing is not None else missing_expected[0]
        fetched = fetch_nse_historical_index(
            sym,
            fetch_start,
            target_end,
            client=client,
            now_utc=now_dt,
        )

        # Verify overlap consistency against existing parquet and existing live cache
        overlap_checked = 0
        for rec in fetched:
            obs_d = date.fromisoformat(rec["date"])
            px = float(rec["close"])
            if obs_d in sym_map:
                overlap_checked += 1
                rel_diff = abs(px / sym_map[obs_d] - 1.0)
                if rel_diff > max_diff:
                    raise SourceError(
                        f"conflicting observation for {sym} on {obs_d.isoformat()}: "
                        f"existing={sym_map[obs_d]} vs fetched={px} (diff={rel_diff:.4%})"
                    )
            cache_key = (rec["date"], sym)
            if cache_key in existing_cache_obs:
                c_px = float(existing_cache_obs[cache_key]["close"])
                rel_diff = abs(px / c_px - 1.0)
                if rel_diff > max_diff:
                    raise SourceError(
                        f"conflicting live-cache observation for {sym} on {obs_d.isoformat()}: "
                        f"cached={c_px} vs fetched={px} (diff={rel_diff:.4%})"
                    )

        added_sym = 0
        added_dates: set[date] = set()
        for rec in fetched:
            obs_d = date.fromisoformat(rec["date"])
            if obs_d not in sym_map and obs_d <= target_end:
                new_rows_for_parquet.append({
                    "date": pd.Timestamp(obs_d),
                    "symbol": sym,
                    "close": float(rec["close"]),
                })
                added_sym += 1
                added_dates.add(obs_d)
            recovered_provenance.append(rec)

        remaining_missing = [d.isoformat() for d in missing_expected if d not in added_dates]
        per_symbol_report[sym] = {
            "existing_last_date": last_existing.isoformat() if last_existing else None,
            "target_end_date": target_end.isoformat(),
            "missing_before": len(missing_expected),
            "fetched_rows": len(fetched),
            "overlap_checked": overlap_checked,
            "added_rows": added_sym,
            "remaining_missing_after": len(remaining_missing),
            "remaining_missing_dates": remaining_missing,
            "status": "recovered" if not remaining_missing else "partial_recovery",
        }

    backup_info: dict[str, Any] | None = None
    if new_rows_for_parquet:
        if create_backup and pq_path.is_file():
            backup_info = preserve_indices_backup(pq_path, backup_dir=backup_dir, now_utc=now_dt)
        add_df = pd.DataFrame(new_rows_for_parquet)
        add_df["date"] = pd.to_datetime(add_df["date"]).astype("datetime64[us]")
        add_df["close"] = add_df["close"].astype("float64")
        if not base_df.empty:
            base_norm = base_df[["date", "symbol", "close"]].copy()
            base_norm["date"] = pd.to_datetime(base_norm["date"]).astype("datetime64[us]")
            base_norm["close"] = base_norm["close"].astype("float64")
            merged = pd.concat([base_norm, add_df], ignore_index=True)
        else:
            merged = add_df
        merged = (
            merged.drop_duplicates(subset=["symbol", "date"], keep="first")
            .sort_values(["symbol", "date"])
            .reset_index(drop=True)
        )
        _atomic_write_parquet(merged, pq_path)

    if recovered_provenance:
        for rec in recovered_provenance:
            key = (str(rec["date"]), str(rec["symbol"]))
            if key not in existing_cache_obs:
                existing_cache_obs[key] = rec
        obs_sorted = sorted(existing_cache_obs.values(), key=lambda x: (str(x["date"]), str(x["symbol"])))
        _atomic_write_private_json(
            {
                "schema_version": 1,
                "updated_at_utc": now_dt.isoformat(),
                "observations": obs_sorted,
            },
            lc_path,
        )

    after_meta = inspect_indices_file(pq_path)
    return {
        "ok": all(v["remaining_missing_after"] == 0 for v in per_symbol_report.values()),
        "target_end_date": target_end.isoformat(),
        "total_added_rows": len(new_rows_for_parquet),
        "backup": backup_info,
        "before": before_meta,
        "after": after_meta,
        "symbols": per_symbol_report,
    }


def _print(report: IndicesBuild) -> None:
    print(f"{'symbol':<12}{'status':<11}{'first':<12}{'last':<12}{'rows':>7}  sources")
    for c in report.coverage:
        first = c.first.date() if c.first is not None else "-"
        last = c.last.date() if c.last is not None else "-"
        print(f"{c.symbol:<12}{c.status:<11}{str(first):<12}{str(last):<12}{c.rows:>7}  {' + '.join(c.sources) or '-'}")
    for c in report.coverage:
        for note in c.notes:
            print(f"  [{c.symbol}] {note}")
    print(f"wrote {config.INDICES_PARQUET} ({len(report.frame)} rows)")


def main() -> None:
    _print(build_report())


if __name__ == "__main__":
    main()
