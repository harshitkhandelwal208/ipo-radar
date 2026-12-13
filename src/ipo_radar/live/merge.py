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

import itertools
import json
import logging
import os
import threading
import time
import uuid

try:
    import fcntl
except ImportError:
    fcntl = None  # type: ignore[assignment]

try:
    import msvcrt
except ImportError:
    msvcrt = None  # type: ignore[assignment]
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from ipo_radar import config
from ipo_radar.errors import SourceError
from ipo_radar.live import chittorgarh, nse, snapshots
from ipo_radar.live.keys import company_key, same_company
from ipo_radar.redact import redact_diagnostic
from ipo_radar.schema import (
    CONTRACT_VERSION,
    SUB_COLS,
    AliasQuarantine,
    CacheStatus,
    LiveIPO,
    Sourced,
)

_log = logging.getLogger(__name__)
_FETCH_SEQ = itertools.count(1)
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
_IDENTITY_FIELDS = ("market", "symbol", "exchange", "exchange_id")
_LIVE_IPO_FIELDS = frozenset(f.name for f in fields(LiveIPO))
_process_lock = threading.Lock()


@dataclass
class LiveState:
    ipos: list[LiveIPO]
    cache_status: CacheStatus
    last_error: str | None = None
    quarantined_aliases: list[AliasQuarantine] = field(default_factory=list)
    source_metrics: dict[str, dict[str, Any]] = field(default_factory=dict)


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


def _find_candidates(records: list[LiveIPO], keys: dict[str, LiveIPO], row: LiveIPO) -> tuple[list[LiveIPO], str]:
    """Candidate target records in priority order: exact key, symbol, then conservative alias rule."""
    key = company_key(row.company)
    if key in keys:
        exact = [rec for rec in records if rec.ipo_id == key or company_key(rec.company) == key]
        if exact:
            return exact, "company_key"
        return [keys[key]], "company_key"
    if row.symbol:
        by_symbol = [rec for rec in records if rec.symbol and rec.symbol == row.symbol]
        if by_symbol:
            return by_symbol, "symbol"
    by_alias = [
        rec for rec in records
        if same_company(key, rec.ipo_id, market_a=row.market, market_b=rec.market,
                        open_a=row.open_date, open_b=rec.open_date)
    ]
    if by_alias:
        return by_alias, "alias"
    return [], ""


def _unique_ipo_id(base_id: str, row: LiveIPO, records: list[LiveIPO]) -> str:
    existing = {r.ipo_id for r in records}
    suffix = company_key(row.symbol) if row.symbol else (row.sources[0] if row.sources else "alt")
    candidate = f"{base_id}#{suffix}" if suffix else f"{base_id}#alt"
    idx = 2
    while candidate in existing:
        candidate = f"{base_id}#{suffix or 'alt'}{idx}"
        idx += 1
    return candidate


def _set_initial_provenance(rec: LiveIPO) -> None:
    primary = rec.sources[0] if rec.sources else "unknown"
    for attr in (*_IDENTITY_FIELDS, *_DATE_FIELDS, *_SCALAR_FIELDS):
        val = getattr(rec, attr)
        if val not in (None, ""):
            rec.provenance.setdefault(attr, primary)
    for key, sourced in rec.sub.items():
        if sourced.source:
            rec.provenance.setdefault(f"sub.{key}", sourced.source)
    if rec.sub_by_day and rec.sub_by_day_source:
        rec.provenance.setdefault("sub_by_day", rec.sub_by_day_source)


def _differs(a: float | date | None, b: float | date | None) -> bool:
    return a is not None and b is not None and a != b


def _merge_chittorgarh(rec: LiveIPO, other: LiveIPO) -> None:
    """Fill the gaps in rec (NSE-sourced) from Chittorgarh. Scalar disagreements are warnings, not overwrites.
    Subscription is compared separately, once the status is known (see _subscription_warning)."""
    other_source = other.sources[0] if other.sources else "chittorgarh"
    if not rec.market and other.market:
        rec.market = other.market
        rec.provenance["market"] = other_source
    if not rec.symbol and other.symbol:
        rec.symbol = other.symbol
        rec.provenance["symbol"] = other_source
    if not rec.exchange and other.exchange:
        rec.exchange = other.exchange
        rec.provenance["exchange"] = other_source
    if not rec.exchange_id and (other.exchange_id or other.symbol):
        rec.exchange_id = other.exchange_id or other.symbol
        rec.provenance["exchange_id"] = other_source
    for attr in _DATE_FIELDS:
        mine, theirs = getattr(rec, attr), getattr(other, attr)
        if mine is None and theirs is not None:
            setattr(rec, attr, theirs)
            rec.provenance[attr] = other_source
        elif _differs(mine, theirs):
            rec.warnings.append(f"{attr} disagree: nse {mine} vs chittorgarh {theirs}")
    for attr in _SCALAR_FIELDS:
        mine, theirs = getattr(rec, attr), getattr(other, attr)
        if mine is None and theirs is not None:
            setattr(rec, attr, theirs)
            rec.provenance[attr] = other_source
        elif _differs(mine, theirs) and attr in ("price_low", "price_high", "issue_price"):
            rec.warnings.append(f"{attr} disagree: nse {mine} vs chittorgarh {theirs}")
    for key in SUB_COLS:
        if key in other.sub and key not in rec.sub:
            rec.sub[key] = other.sub[key]
            rec.provenance[f"sub.{key}"] = other.sub[key].source or other_source
    if not rec.sub_by_day and other.sub_by_day:
        rec.sub_by_day = other.sub_by_day
        if other.sub_by_day_source:
            rec.sub_by_day_source = other.sub_by_day_source
        rec.provenance["sub_by_day"] = other.sub_by_day_source or other_source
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


def merge_sources_with_diagnostics(
    nse_rows: list[LiveIPO],
    cg_rows: list[LiveIPO],
    *,
    failures: dict[str, str],
    today: date,
    now: datetime | None = None,
) -> tuple[list[LiveIPO], list[AliasQuarantine]]:
    """Reconcile NSE and Chittorgarh while keeping ambiguous matches separate and returning diagnostics."""
    now = now or datetime.now().astimezone()
    records: list[LiveIPO] = []
    keys: dict[str, LiveIPO] = {}
    cg_subs: dict[str, dict[str, Sourced]] = {}
    quarantined: list[AliasQuarantine] = []

    for row in nse_rows:
        _set_initial_provenance(row)
        existing = keys.get(row.ipo_id)
        if existing is not None:
            same_sym = (not row.symbol or not existing.symbol or row.symbol == existing.symbol)
            if same_sym:
                _merge_chittorgarh(existing, row)
                continue
            row.ipo_id = _unique_ipo_id(row.ipo_id, row, records)
            warn = (
                f"ambiguous alias quarantined: '{row.company}' ({row.symbol}) collided with "
                f"'{existing.company}' ({existing.symbol}) in nse"
            )
            row.warnings.append(warn)
            existing.warnings.append(warn)
            quarantined.append(AliasQuarantine(
                source="nse",
                candidate_company=row.company,
                candidate_symbol=row.symbol,
                candidate_market=row.market,
                open_date=row.open_date.isoformat() if row.open_date else None,
                matching_targets=[{"ipo_id": existing.ipo_id, "company": existing.company, "symbol": existing.symbol}],
                reason="exact company_key collision with differing symbols",
            ))
        records.append(row)
        keys.setdefault(row.ipo_id, row)

    for row in cg_rows:
        _set_initial_provenance(row)
        candidates, matched_by = _find_candidates(records, keys, row)
        if len(candidates) > 1:
            row_source = row.sources[0] if row.sources else "chittorgarh"
            names = ", ".join(f"{c.company} ({c.symbol or c.ipo_id})" for c in candidates)
            warn = f"ambiguous alias quarantined: '{row.company}' ({row_source}) matched {len(candidates)} issues by {matched_by}: {names}"
            row.warnings.append(warn)
            for target in candidates:
                target.warnings.append(warn)
            if row.ipo_id in keys:
                row.ipo_id = _unique_ipo_id(row.ipo_id, row, records)
            records.append(row)
            quarantined.append(AliasQuarantine(
                source=row_source,
                candidate_company=row.company,
                candidate_symbol=row.symbol,
                candidate_market=row.market,
                open_date=row.open_date.isoformat() if row.open_date else None,
                matching_targets=[
                    {"ipo_id": c.ipo_id, "company": c.company, "symbol": c.symbol}
                    for c in candidates
                ],
                reason=f"multiple {matched_by} matches",
            ))
            continue
        if len(candidates) == 1:
            target = candidates[0]
            _merge_chittorgarh(target, row)
            cg_subs.setdefault(target.ipo_id, {}).update(row.sub)
            continue
        records.append(row)
        keys[row.ipo_id] = row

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
        clean_err = redact_diagnostic(error)
        for rec in records:
            rec.warnings.append(f"{source} unavailable: {clean_err}")
    records.sort(key=lambda r: (r.open_date or date.max, r.company))
    return records, quarantined


def merge_sources(nse_rows: list[LiveIPO], cg_rows: list[LiveIPO],
                  *, failures: dict[str, str], today: date, now: datetime | None = None) -> list[LiveIPO]:
    """Pure reconcile step. `failures` maps a source name to its error text; a failed source warns on every IPO."""
    records, _ = merge_sources_with_diagnostics(nse_rows, cg_rows, failures=failures, today=today, now=now)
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
        if "sub_by_day" not in rec.provenance:
            rec.provenance["sub_by_day"] = rec.sub_by_day_source


def _next_fetch_id(now: datetime) -> str:
    return f"fetch-{now.astimezone(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}-{next(_FETCH_SEQ)}"


def _record_coverage_safely(
    ipos: list[LiveIPO],
    *,
    day: date,
    taken_at: datetime,
    failures: dict[str, str],
    fetch_id: str,
) -> Exception | None:
    """Persist fetch coverage without allowing coverage storage failures to mask provider errors."""
    try:
        snapshots.record_fetch_coverage(ipos, day=day, taken_at=taken_at, failures=failures, fetch_id=fetch_id)
        return None
    except Exception as exc:
        _log.warning("failed to record fetch coverage (%s): %s", fetch_id, exc)
        return exc


def _run_timed(
    name: str,
    fn: Callable[[], list[LiveIPO]],
    stats_fn: Callable[[], dict[str, Any]],
) -> tuple[list[LiveIPO] | None, str | None, SourceError | None, dict[str, Any]]:
    start = time.monotonic()
    try:
        rows = fn()
        latency_ms = round((time.monotonic() - start) * 1000, 1)
        stats = stats_fn()
        metric = {
            "name": name,
            "ok": True,
            "latency_ms": latency_ms,
            "row_count": len(rows),
            "parser_failures": int(stats.get("parser_failures", 0)),
            "skipped": int(stats.get("skipped_details", stats.get("skipped_pages", 0))),
            "error": None,
        }
        return rows, None, None, metric
    except SourceError as exc:
        latency_ms = round((time.monotonic() - start) * 1000, 1)
        stats = stats_fn()
        err = redact_diagnostic(str(exc))
        _log.warning("%s failed: %s", name, err)
        metric = {
            "name": name,
            "ok": False,
            "latency_ms": latency_ms,
            "row_count": 0,
            "parser_failures": int(stats.get("parser_failures", 0)),
            "skipped": int(stats.get("skipped_details", stats.get("skipped_pages", 0))),
            "error": err,
        }
        return None, err, exc, metric


def _acquire_file_lock(handle: Any, *, timeout_s: float = 30.0) -> None:
    if fcntl is not None:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        return
    if msvcrt is not None:
        handle.seek(0, os.SEEK_END)
        if handle.tell() == 0:
            handle.write(b"\0")
            handle.flush()
        deadline = time.monotonic() + timeout_s
        while True:
            handle.seek(0)
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                return
            except OSError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.02)


def _release_file_lock(handle: Any) -> None:
    if fcntl is not None:
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    elif msvcrt is not None:
        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)


@contextmanager
def _refresh_guard():
    """Serialize refreshes across threads and local worker processes."""
    lock_file = _cache_path().parent / ".refresh.lock"
    with _process_lock:
        handle = None
        locked = False
        try:
            lock_file.parent.mkdir(parents=True, exist_ok=True)
            handle = lock_file.open("a+b")
            _acquire_file_lock(handle)
            locked = True
        except OSError as exc:
            _log.warning("file lock unavailable for %s: %s", lock_file, exc)
            if handle is not None:
                handle.close()
                handle = None
        try:
            yield
        finally:
            if handle is not None:
                try:
                    if locked:
                        _release_file_lock(handle)
                finally:
                    handle.close()


def _cache_state_from_record(
    record: dict[str, Any],
    *,
    now: datetime,
    stale: bool,
    mode: str,
    stale_reason: str | None = None,
    last_error: str | None = None,
) -> LiveState:
    ipos = list(record["ipos"])
    fetched_at = record["fetched_at"]
    age_seconds = round(max(0.0, (now - fetched_at).total_seconds()), 1)
    if stale and stale_reason:
        marker = f"stale cache fallback ({round(age_seconds)}s old): {stale_reason}"
        for rec in ipos:
            if marker not in rec.warnings:
                rec.warnings.append(marker)
    return LiveState(
        ipos=ipos,
        cache_status=CacheStatus(
            state="stale" if stale else "fresh",
            mode=mode,
            stale=stale,
            age_seconds=age_seconds,
            fetched_at=fetched_at.isoformat(),
            stale_reason=stale_reason,
            cache_schema_version=CACHE_SCHEMA_VERSION,
        ),
        last_error=last_error,
        quarantined_aliases=list(record.get("quarantined_aliases", [])),
        source_metrics=dict(record.get("source_metrics", {})),
    )


def fetch_state(
    use_cache: bool = True,
    ttl_seconds: int = 120,
    *,
    allow_stale_fallback: bool = True,
) -> LiveState:
    """Coordinated fetch returning merged IPOs plus explicit cache, provenance and source telemetry."""
    now = datetime.now().astimezone()
    if use_cache:
        cached = _read_cache_record()
        if cached is not None and _is_fresh(cached, now=now, ttl_seconds=ttl_seconds):
            return _cache_state_from_record(cached, now=now, stale=False, mode="cache")

    with _refresh_guard():
        now = datetime.now().astimezone()
        if use_cache:
            cached = _read_cache_record()
            if cached is not None and _is_fresh(cached, now=now, ttl_seconds=ttl_seconds):
                return _cache_state_from_record(cached, now=now, stale=False, mode="cache")

        nse_rows, nse_err, nse_exc, nse_metric = _run_timed("nse", nse.fetch, nse.last_fetch_stats)
        cg_rows, cg_err, cg_exc, cg_metric = _run_timed(
            "chittorgarh", chittorgarh.fetch, chittorgarh.last_fetch_stats
        )
        metrics = {"nse": nse_metric, "chittorgarh": cg_metric}
        failures = {k: v for k, v in (("nse", nse_err), ("chittorgarh", cg_err)) if v}
        today = _today()
        now = datetime.now().astimezone()
        fetch_id = _next_fetch_id(now)

        if nse_rows is None and cg_rows is None:
            cov_exc = _record_coverage_safely([], day=today, taken_at=now, failures=failures, fetch_id=fetch_id)
            combined_err = redact_diagnostic(f"no IPO data: nse: {nse_err}; chittorgarh: {cg_err}")
            if allow_stale_fallback:
                stale_record = _read_cache_record()
                if stale_record is not None:
                    return _cache_state_from_record(
                        stale_record,
                        now=now,
                        stale=True,
                        mode="stale_fallback",
                        stale_reason=combined_err,
                        last_error=combined_err,
                    )
            err = SourceError(combined_err)
            if cov_exc is not None:
                err.add_note(f"coverage recording failed ({type(cov_exc).__name__}: {cov_exc})")
            raise err from (nse_exc or cg_exc)

        merged, quarantined = merge_sources_with_diagnostics(
            nse_rows or [], cg_rows or [], failures=failures, today=today, now=now
        )
        snapshots.record(merged, day=today, taken_at=now, fetch_id=fetch_id)
        _record_coverage_safely(merged, day=today, taken_at=now, failures=failures, fetch_id=fetch_id)
        apply_own_snapshots(merged, snapshots.day_figures(merged, as_of=now))

        partial_err = "; ".join(f"{k}: {v}" for k, v in failures.items()) if failures else None
        if nse_err is None and cg_err is None:
            _write_cache(merged, fetched_at=now, quarantined_aliases=quarantined, source_metrics=metrics)

        return LiveState(
            ipos=merged,
            cache_status=CacheStatus(
                state="partial" if failures else "live",
                mode="refresh",
                stale=bool(failures),
                age_seconds=0.0,
                fetched_at=now.isoformat(),
                stale_reason=partial_err,
                cache_schema_version=CACHE_SCHEMA_VERSION,
            ),
            last_error=partial_err,
            quarantined_aliases=quarantined,
            source_metrics=metrics,
        )


def fetch_all(
    use_cache: bool = True,
    ttl_seconds: int = 120,
    *,
    allow_stale_fallback: bool | None = None,
) -> list[LiveIPO]:
    """NSE and Chittorgarh merged. Cached as versioned JSON for ttl_seconds once both succeed."""
    fallback = use_cache if allow_stale_fallback is None else allow_stale_fallback
    return fetch_state(use_cache=use_cache, ttl_seconds=ttl_seconds, allow_stale_fallback=fallback).ipos


# ---- JSON cache -----------------------------------------------------------------------------------
def to_json(
    ipos: list[LiveIPO],
    *,
    fetched_at: datetime | None = None,
    quarantined_aliases: list[AliasQuarantine] | None = None,
    source_metrics: dict[str, dict[str, Any]] | None = None,
) -> str:
    """Lossless for the schema types: dates and datetimes as ISO strings, int keys and tuples restored on read."""
    payload: dict[str, Any] = {
        "schema_version": CACHE_SCHEMA_VERSION,
        "contract_version": CONTRACT_VERSION,
        "fetched_at": (fetched_at or datetime.now().astimezone()).isoformat(),
        "ipos": [_encode(i) for i in ipos],
        "quarantined_aliases": [asdict(q) for q in (quarantined_aliases or [])],
        "source_metrics": source_metrics or {},
    }
    return json.dumps(payload, indent=1)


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


def _decode_quarantine(d: dict[str, Any]) -> AliasQuarantine:
    return AliasQuarantine(
        source=str(d.get("source", "")),
        candidate_company=str(d.get("candidate_company", "")),
        candidate_symbol=str(d.get("candidate_symbol", "")),
        candidate_market=str(d.get("candidate_market", "")),
        open_date=d.get("open_date"),
        matching_targets=list(d.get("matching_targets", [])),
        reason=str(d.get("reason", "")),
    )


def _decode(d: dict) -> LiveIPO:
    # Drop retired/unknown keys (for example legacy cached 'gmp' or 'gmp_history') on import.
    out = {k: v for k, v in d.items() if k in _LIVE_IPO_FIELDS}
    for attr in _DATE_FIELDS:
        if out.get(attr):
            out[attr] = date.fromisoformat(out[attr])
    out["sub"] = {k: _decode_sourced(v) for k, v in d.get("sub", {}).items()}
    out["sub_by_day"] = {int(k): v for k, v in d.get("sub_by_day", {}).items()}
    if "provenance" in out and isinstance(out["provenance"], dict):
        out["provenance"] = {str(k): str(v) for k, v in out["provenance"].items()}
    return LiveIPO(**out)


def _cache_path() -> Path:
    return config.LIVE_CACHE / "merged.json"


def _is_fresh(record: dict[str, Any], *, now: datetime, ttl_seconds: int) -> bool:
    if ttl_seconds < 0:
        return False
    mtime = float(record.get("mtime", 0.0))
    return (time.time() - mtime) <= ttl_seconds


def _read_cache_record() -> dict[str, Any] | None:
    path = _cache_path()
    try:
        if not path.exists():
            return None
        mtime = path.stat().st_mtime
        raw = path.read_text(encoding="utf-8")
        payload = json.loads(raw)
        if not isinstance(payload, dict) or payload.get("schema_version") != CACHE_SCHEMA_VERSION:
            _log.info("invalidating incompatible/legacy live cache %s", path)
            return None
        items = payload.get("ipos")
        if not isinstance(items, list):
            return None
        ipos = [_decode(d) for d in items]
        stamp_text = payload.get("fetched_at")
        if isinstance(stamp_text, str) and stamp_text:
            fetched_at = _aware(datetime.fromisoformat(stamp_text))
        else:
            fetched_at = datetime.fromtimestamp(mtime, timezone.utc).astimezone()
        quarantined = [_decode_quarantine(q) for q in payload.get("quarantined_aliases", []) if isinstance(q, dict)]
        metrics = payload.get("source_metrics")
        return {
            "ipos": ipos,
            "fetched_at": fetched_at,
            "mtime": mtime,
            "quarantined_aliases": quarantined,
            "source_metrics": metrics if isinstance(metrics, dict) else {},
        }
    except (OSError, ValueError, KeyError, TypeError) as exc:
        _log.warning("ignoring unreadable live cache %s: %s", path, exc)
        return None


def _read_cache(ttl_seconds: int) -> list[LiveIPO] | None:
    record = _read_cache_record()
    if record is None:
        return None
    if not _is_fresh(record, now=datetime.now().astimezone(), ttl_seconds=ttl_seconds):
        return None
    return list(record["ipos"])


def _write_cache(
    ipos: list[LiveIPO],
    *,
    fetched_at: datetime | None = None,
    quarantined_aliases: list[AliasQuarantine] | None = None,
    source_metrics: dict[str, dict[str, Any]] | None = None,
) -> None:
    path = _cache_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    content = to_json(
        ipos,
        fetched_at=fetched_at,
        quarantined_aliases=quarantined_aliases,
        source_metrics=source_metrics,
    )
    try:
        with tmp.open("w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
