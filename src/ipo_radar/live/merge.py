"""Combine NSE and Chittorgarh into one list of LiveIPO, flagging every disagreement.

Rules: the exchange (NSE) wins for subscription and for any field both sources report. Chittorgarh fills
gaps. A failed source never crashes the run: it is a warning on each IPO and its fields stay missing. If
both NSE and Chittorgarh fail there is no data at all, so SourceError is raised.

Matching: exact company_key, then symbol, then keys.same_company (a conservative alias rule that needs open
dates and markets to agree).

Subscription warnings: one per IPO. A category is compared only when both sources report it, and only when
the difference is over 5% and over 0.05x. At most three categories are named. The warning is dropped when the
two samples were taken more than 10 minutes apart and the issue is still open (the figures are still moving).
Same-moment mismatches, and any mismatch after close, are kept.
"""
from __future__ import annotations

import json
import logging
import os
from dataclasses import fields, is_dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from ipo_radar import config
from ipo_radar.errors import SourceError
from ipo_radar.live import chittorgarh, nse, snapshots
from ipo_radar.live.keys import company_key, same_company
from ipo_radar.schema import SUB_COLS, LiveIPO, Sourced

_log = logging.getLogger(__name__)
CACHE_SCHEMA_VERSION = 2
SUB_TOLERANCE = 0.05             # relative difference between two sources on the same category
SUB_ABS_TOLERANCE = 0.05         # times subscribed; below this a difference is noise
SUB_NAMED_MAX = 3                # categories named in one warning
SAMPLE_GAP = timedelta(minutes=10)
SUB_LABEL = {"sub_qib": "QIB", "sub_nii": "NII", "sub_bnii": "bNII", "sub_snii": "sNII",
             "sub_retail": "retail", "sub_employee": "employee", "sub_shareholder": "shareholder",
             "sub_total": "total"}
_DATE_FIELDS = ("open_date", "close_date", "allotment_date", "listing_date")
_SCALAR_FIELDS = ("price_low", "price_high", "issue_price", "lot_size", "issue_size_m", "fresh_issue_pct")
_LIVE_IPO_FIELDS = frozenset(f.name for f in fields(LiveIPO))


def _today() -> date:
    """Single place that reads the clock, so tests can patch it."""
    return date.today()


def _aware(stamp: datetime) -> datetime:
    return stamp if stamp.tzinfo else stamp.astimezone()


def derive_status(ipo: LiveIPO, today: date) -> str:
    """upcoming | open | closed | allotment | listing_today | listed | unknown, from the dates alone."""
    if ipo.open_date is None:
        return "unknown"
    if today < ipo.open_date:
        return "upcoming"
    if today <= (ipo.close_date or ipo.open_date):
        return "open"
    if ipo.listing_date is None or today < ipo.listing_date:
        if ipo.allotment_date is not None and today >= ipo.allotment_date:
            return "allotment"
        return "closed"
    if today == ipo.listing_date:
        return "listing_today"
    return "listed"


def _find(records: list[LiveIPO], keys: dict[str, LiveIPO], row: LiveIPO) -> LiveIPO | None:
    """The record a Chittorgarh row belongs to: exact key, then symbol, then the alias rule."""
    key = company_key(row.company)
    if key in keys:
        return keys[key]
    if row.symbol:
        for rec in records:
            if rec.symbol and rec.symbol == row.symbol:
                return rec
    for rec in records:
        if same_company(key, rec.ipo_id, market_a=row.market, market_b=rec.market,
                        open_a=row.open_date, open_b=rec.open_date):
            return rec
    return None


def _differs(a: float | date | None, b: float | date | None) -> bool:
    return a is not None and b is not None and a != b


def _merge_chittorgarh(rec: LiveIPO, other: LiveIPO) -> None:
    """Fill the gaps in rec (NSE-sourced) from Chittorgarh. Scalar disagreements are warnings, not overwrites.
    Subscription is compared separately, once the status is known (see _subscription_warning)."""
    if not rec.market:
        rec.market = other.market
    if not rec.symbol:
        rec.symbol = other.symbol
    if not rec.exchange and other.exchange:
        rec.exchange = other.exchange
    if not rec.exchange_id and (other.exchange_id or other.symbol):
        rec.exchange_id = other.exchange_id or other.symbol
    for attr in _DATE_FIELDS:
        mine, theirs = getattr(rec, attr), getattr(other, attr)
        if mine is None:
            setattr(rec, attr, theirs)
        elif _differs(mine, theirs):
            rec.warnings.append(f"{attr} disagree: nse {mine} vs chittorgarh {theirs}")
    for attr in _SCALAR_FIELDS:
        mine, theirs = getattr(rec, attr), getattr(other, attr)
        if mine is None:
            setattr(rec, attr, theirs)
        elif _differs(mine, theirs) and attr in ("price_low", "price_high", "issue_price"):
            rec.warnings.append(f"{attr} disagree: nse {mine} vs chittorgarh {theirs}")
    for key in SUB_COLS:
        if key in other.sub and key not in rec.sub:
            rec.sub[key] = other.sub[key]
    if not rec.sub_by_day and other.sub_by_day:
        rec.sub_by_day = other.sub_by_day
    rec.sources += [s for s in other.sources if s not in rec.sources]


def _fmt(value: float) -> str:
    """'1.2', '10', '0.05'; below 0.1 keep significant digits so '0.0004836' reads as '0.00048'."""
    if abs(value) >= 0.1:
        return f"{value:.2f}".rstrip("0").rstrip(".")
    return f"{value:.2g}"


def _subscription_warning(rec: LiveIPO, cg_sub: dict[str, Sourced]) -> str | None:
    """One line per IPO: the categories where NSE and Chittorgarh both report and differ by over 5% and 0.05x."""
    diffs = []
    for key in SUB_COLS:
        a, b = rec.sub.get(key), cg_sub.get(key)
        if a is None or b is None or a.source != "nse" or b.source == "nse":
            continue
        if a.value is None or b.value is None or a.value == b.value:
            continue
        gap, base = abs(a.value - b.value), max(abs(a.value), abs(b.value))
        if gap > SUB_TOLERANCE * base and gap > SUB_ABS_TOLERANCE:
            diffs.append((key, a, b))
    if not diffs:
        return None
    spreads = [abs(_aware(a.fetched_at) - _aware(b.fetched_at))
               for _, a, b in diffs if a.fetched_at is not None and b.fetched_at is not None]
    sampled_apart = len(spreads) == len(diffs) and max(spreads) > SAMPLE_GAP
    if sampled_apart and rec.status == "open":
        return None  # taken minutes apart while bids still arrive: the gap is timing, not a disagreement
    parts = [f"{SUB_LABEL[k]} {_fmt(a.value)}x ({a.source}) vs {_fmt(b.value)}x ({b.source})"
             for k, a, b in diffs[:SUB_NAMED_MAX]]
    text = "subscription sources differ: " + ", ".join(parts)
    more = len(diffs) - SUB_NAMED_MAX
    if more > 0:
        text += f" and {more} more categor{'y' if more == 1 else 'ies'}"
    return text


def merge_sources(nse_rows: list[LiveIPO], cg_rows: list[LiveIPO],
                  *, failures: dict[str, str], today: date, now: datetime | None = None) -> list[LiveIPO]:
    """Pure reconcile step. `failures` maps a source name to its error text; a failed source warns on every IPO."""
    now = now or datetime.now().astimezone()
    records: list[LiveIPO] = []
    keys: dict[str, LiveIPO] = {}
    cg_subs: dict[str, dict[str, Sourced]] = {}  # ipo_id -> Chittorgarh subscription, kept for the comparison
    for row in nse_rows:
        if row.ipo_id in keys:  # same company twice in the NSE feed (e.g. current and past)
            _merge_chittorgarh(keys[row.ipo_id], row)
            continue
        records.append(row)
        keys[row.ipo_id] = row
    for row in cg_rows:
        target = _find(records, keys, row)
        if target is None:
            records.append(row)
            keys[row.ipo_id] = row
        else:
            _merge_chittorgarh(target, row)
            cg_subs.setdefault(target.ipo_id, {}).update(row.sub)
    for rec in records:
        rec.status = derive_status(rec, today)
        if not rec.market:
            rec.warnings.append("market unknown: no source states the segment (main board or SME)")
        if rec.status == "closed" and rec.listing_date is None and rec.close_date and (today - rec.close_date).days > 3:
            rec.warnings.append("listing date not reported by any source; status stays 'closed'")
        if rec.ipo_id in cg_subs:
            warning = _subscription_warning(rec, cg_subs[rec.ipo_id])
            if warning:
                rec.warnings.append(warning)
    for source, error in failures.items():
        for rec in records:
            rec.warnings.append(f"{source} unavailable: {error}")
    records.sort(key=lambda r: (r.open_date or date.max, r.company))
    return records


def apply_own_snapshots(records: list[LiveIPO], figures: dict[str, dict[int, dict[str, float]]]) -> None:
    """Fill sub_by_day days the sites gave nothing for, from our own end-of-day rows (live/snapshots.py).

    A day a site supplied is never overwritten. Filled days are marked with the source 'own snapshot'.
    """
    for rec in records:
        own = figures.get(rec.ipo_id)
        if not own:
            continue
        added = [day for day in sorted(own) if day not in rec.sub_by_day]
        if not added:
            continue
        for day in added:
            rec.sub_by_day[day] = dict(own[day])
        marks = [m for m in rec.sub_by_day_source.split("; ") if m]
        if snapshots.OWN_SOURCE not in marks:
            marks.append(snapshots.OWN_SOURCE)
        rec.sub_by_day_source = "; ".join(marks)


def _run(name: str, fn) -> tuple[list[LiveIPO] | None, str | None]:
    try:
        return fn(), None
    except SourceError as exc:
        _log.warning("%s failed: %s", name, exc)
        return None, str(exc)


def fetch_all(use_cache: bool = True, ttl_seconds: int = 120) -> list[LiveIPO]:
    """NSE and Chittorgarh merged. Cached as versioned JSON for ttl_seconds once both succeed."""
    if use_cache:
        cached = _read_cache(ttl_seconds)
        if cached is not None:
            return cached
    nse_rows, nse_err = _run("nse", nse.fetch)
    cg_rows, cg_err = _run("chittorgarh", chittorgarh.fetch)
    if nse_rows is None and cg_rows is None:
        raise SourceError(f"no IPO data: nse: {nse_err}; chittorgarh: {cg_err}")
    failures = {k: v for k, v in (("nse", nse_err), ("chittorgarh", cg_err)) if v}
    today = _today()
    now = datetime.now().astimezone()
    fetch_id = f"fetch-{now.astimezone(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}"
    merged = merge_sources(nse_rows or [], cg_rows or [], failures=failures, today=today, now=now)
    snapshots.record(merged, day=today, taken_at=now, fetch_id=fetch_id)  # our own day-wise history, one row per value
    snapshots.record_fetch_coverage(merged, day=today, taken_at=now, failures=failures, fetch_id=fetch_id)
    apply_own_snapshots(merged, snapshots.day_figures(merged, as_of=now))
    if nse_err is None and cg_err is None:
        _write_cache(merged)
    return merged


# ---- JSON cache -----------------------------------------------------------------------------------
def to_json(ipos: list[LiveIPO]) -> str:
    """Lossless for the schema types: dates and datetimes as ISO strings, int keys and tuples restored on read."""
    return json.dumps({"schema_version": CACHE_SCHEMA_VERSION, "ipos": [_encode(i) for i in ipos]}, indent=1)


def from_json(text: str) -> list[LiveIPO]:
    payload = json.loads(text)
    items = payload if isinstance(payload, list) else payload.get("ipos") if isinstance(payload, dict) else None
    if not isinstance(items, list):
        raise ValueError("invalid live cache payload")
    return [_decode(d) for d in items]


def _encode(obj):
    if is_dataclass(obj):
        return {f.name: _encode(getattr(obj, f.name)) for f in fields(obj)}
    if isinstance(obj, (date, datetime)):
        return obj.isoformat()
    if isinstance(obj, dict):
        return {str(k): _encode(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_encode(v) for v in obj]
    return obj


def _decode_sourced(d: dict) -> Sourced:
    src_ts = datetime.fromisoformat(d["source_timestamp"]) if d.get("source_timestamp") else None
    return Sourced(
        d["value"],
        d["source"],
        datetime.fromisoformat(d["fetched_at"]) if d.get("fetched_at") else None,
        d["note"],
        source_timestamp=src_ts,
        unit=d.get("unit", ""),
    )


def _decode(d: dict) -> LiveIPO:
    # Drop retired/unknown keys (for example legacy cached 'gmp' or 'gmp_history') on import.
    out = {k: v for k, v in d.items() if k in _LIVE_IPO_FIELDS}
    for attr in _DATE_FIELDS:
        if out.get(attr):
            out[attr] = date.fromisoformat(out[attr])
    out["sub"] = {k: _decode_sourced(v) for k, v in d.get("sub", {}).items()}
    out["sub_by_day"] = {int(k): v for k, v in d.get("sub_by_day", {}).items()}
    return LiveIPO(**out)


def _cache_path() -> Path:
    return config.LIVE_CACHE / "merged.json"


def _read_cache(ttl_seconds: int) -> list[LiveIPO] | None:
    path = _cache_path()
    try:
        if not path.exists() or (datetime.now().timestamp() - path.stat().st_mtime) > ttl_seconds:
            return None
        raw = path.read_text(encoding="utf-8")
        payload = json.loads(raw)
        if not isinstance(payload, dict) or payload.get("schema_version") != CACHE_SCHEMA_VERSION:
            _log.info("invalidating incompatible/legacy live cache %s", path)
            return None
        return [_decode(d) for d in payload["ipos"]]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        _log.warning("ignoring unreadable live cache %s: %s", path, exc)
        return None


def _write_cache(ipos: list[LiveIPO]) -> None:
    path = _cache_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(to_json(ipos), encoding="utf-8")
    os.replace(tmp, path)
