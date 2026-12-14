"""Timezone-aware prediction cutoff engine for Indian mainboard and SME IPOs.

Market sessions are anchored in Asia/Kolkata (IST), and observation timestamps are normalized to UTC.
This module is pure and offline: it never imports network, cache, or database modules.
"""
from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from ipo_radar.schema import SUB_COLS, LiveIPO, Sourced

IST = ZoneInfo("Asia/Kolkata")
UTC = timezone.utc

CUTOFF_STAGES: tuple[str, ...] = ("pre_open", "day1", "day2", "close", "pre_listing")

PRE_OPEN_TIME_IST = time(9, 45)       # 15 min before standard 10:00 IST bidding open
SESSION_CLOSE_TIME_IST = time(17, 30) # Day 1 / Day 2 EOD snapshot boundary after 17:00 IST close
FINAL_CLOSE_TIME_IST = time(18, 0)    # Final bidding close reconciliation cutoff
PRE_LISTING_TIME_IST = time(9, 0)     # Pre-market cutoff before listing open (09:15/10:00 IST)
LISTING_OPEN_TIME_IST = time(10, 0)   # Conservative listing open time for causal outcome availability

_EVENT_PRIORITY = {
    "legacy": 0,
    "observation": 1,
    "late_arrival": 2,
    "correction": 3,
}

PROVENANCE_RELIABILITY = {
    "source_and_observed": 1.0,
    "observed_only": 0.7,
    "exact_schedule": 0.4,
    "holiday_adjusted": 0.4,
    "unknown_schedule": 0.0,
    "legacy_unknown": 0.0,
}


@dataclass(frozen=True)
class CutoffPoint:
    """Resolved prediction cutoff in IST and UTC with schedule and coincidence metadata."""

    stage: str
    session_date_ist: date | None
    cutoff_ist: datetime | None
    cutoff_utc: datetime | None
    available: bool
    skipped: bool
    skip_reason: str | None = None
    coincident_with: tuple[str, ...] = ()
    provenance: str = "exact_schedule"
    bidding_days: int | None = None
    session_day: int | None = None
    elapsed_sessions_from_open: float | None = None
    elapsed_sessions_since_prev: float | None = None


@dataclass(frozen=True)
class ReplayQuality:
    """Point-in-time snapshot quality diagnostics at a given cutoff (never fabricated)."""

    obs_count: int
    categories_present: tuple[str, ...]
    newest_observed_utc: datetime | None
    source_age_hours: float | None
    is_stale: bool | None
    timestamp_reliability: float
    provenance: str
    future_or_late_excluded: int


def coerce_date(value: object) -> date | None:
    """Normalize date / Timestamp / ISO string / NaT into `datetime.date | None`."""
    if value is None:
        return None
    try:
        if pd.isna(value):  # type: ignore[arg-type]
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, datetime):
        return value.astimezone(IST).date() if value.tzinfo else value.date()
    if isinstance(value, date):
        return value
    try:
        ts = pd.Timestamp(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    if pd.isna(ts):
        return None
    return ts.date()


def normalize_utc(ts: datetime | str) -> datetime:
    """Parse or convert a timestamp into timezone-aware UTC. Naive timestamps are rejected."""
    if isinstance(ts, str):
        dt = datetime.fromisoformat(ts)
    elif isinstance(ts, datetime):
        dt = ts
    else:
        raise TypeError(f"expected datetime or ISO string, got {type(ts).__name__}")
    if dt.tzinfo is None:
        raise ValueError("timestamp must be timezone-aware (IST or UTC)")
    return dt.astimezone(UTC)


def ist_to_utc(session_date: date, local_time: time) -> tuple[datetime, datetime]:
    """Return `(ist_dt, utc_dt)` for an IST wall-clock date and time."""
    dt_ist = datetime.combine(session_date, local_time, tzinfo=IST)
    return dt_ist, dt_ist.astimezone(UTC)


def listing_outcome_available_utc(listing_date: object) -> datetime | None:
    """Earliest UTC instant when an IPO's listing open outcome is genuinely known (10:00 IST on listing_date)."""
    d = coerce_date(listing_date)
    if d is None:
        return None
    _, utc_dt = ist_to_utc(d, LISTING_OPEN_TIME_IST)
    return utc_dt


def trading_days_between(
    open_date: date,
    close_date: date,
    *,
    holidays: Collection[date] = (),
    special_trading_days: Collection[date] = (),
) -> tuple[date, ...]:
    """Chronological trading sessions in `[open_date, close_date]`, skipping weekends and `holidays` (unless special session)."""
    if close_date < open_date:
        return ()
    holiday_set = frozenset(holidays)
    special_set = frozenset(special_trading_days)
    days: list[date] = []
    cur = open_date
    while cur <= close_date:
        if (cur.weekday() < 5 or cur in special_set) and cur not in holiday_set:
            days.append(cur)
        cur += timedelta(days=1)
    return tuple(days)


def bidding_day_index(
    open_date: date,
    session_date: date,
    *,
    holidays: Collection[date] = (),
    special_trading_days: Collection[date] = (),
) -> int | None:
    """1-based active bidding session index from `open_date`, skipping weekends and `holidays` (unless special session)."""
    if session_date < open_date:
        return None
    holiday_set = frozenset(holidays)
    special_set = frozenset(special_trading_days)
    count = 0
    cur = open_date
    while cur <= session_date:
        if (cur.weekday() < 5 or cur in special_set) and cur not in holiday_set:
            count += 1
        cur += timedelta(days=1)
    return count if count > 0 else None


def _has_holiday_in_window(
    open_date: date,
    close_date: date,
    holidays: Collection[date],
    special_trading_days: Collection[date] = (),
) -> bool:
    if not holidays and not special_trading_days:
        return False
    holiday_set = frozenset(holidays)
    special_set = frozenset(special_trading_days)
    cur = open_date
    while cur <= close_date:
        if cur in holiday_set or (cur.weekday() >= 5 and cur not in special_set):
            return True
        cur += timedelta(days=1)
    return False


def compute_issue_cutoffs(
    open_date: object,
    close_date: object,
    listing_date: object,
    *,
    holidays: Collection[date] = (),
    special_trading_days: Collection[date] = (),
    timestamp_provenance: str | None = None,
) -> dict[str, CutoffPoint]:
    """Resolve explicit IST and UTC cutoffs for all 5 stages (`pre_open`, `day1`, `day2`, `close`, `pre_listing`).

    Handles market holidays, special weekend trading sessions, weekends, extended bidding (>3 sessions),
    shortened bidding (1-2 sessions), coincident prediction stages, and missing/unknown schedules.
    """
    od = coerce_date(open_date)
    cd = coerce_date(close_date)
    ld = coerce_date(listing_date)
    holiday_set = frozenset(holidays)
    special_set = frozenset(special_trading_days)

    if timestamp_provenance == "legacy_unknown":
        base_prov = "legacy_unknown"
    elif od is None or cd is None:
        base_prov = "unknown_schedule"
    elif _has_holiday_in_window(od, cd, holiday_set, special_set):
        base_prov = "holiday_adjusted"
    else:
        base_prov = "exact_schedule"

    schedule: tuple[date, ...] = ()
    invalid_order = False
    if od is not None and cd is not None:
        if cd < od:
            invalid_order = True
        else:
            schedule = trading_days_between(od, cd, holidays=holiday_set, special_trading_days=special_set)
            if not schedule:
                # Dirty metadata where both open and close fall inside weekend/holiday: keep bounding dates.
                schedule = (od,) if od == cd else (od, cd)
                base_prov = "holiday_adjusted"
    n_days = len(schedule) if schedule else None

    raw: dict[str, dict[str, Any]] = {}

    # 1. pre_open: immediately before Day-1 bidding opens
    if od is None or invalid_order:
        raw["pre_open"] = dict(
            session_date=None, dt=None, available=False, skipped=True,
            reason="invalid_issue_dates" if invalid_order else "missing_open_date",
            prov="unknown_schedule" if timestamp_provenance != "legacy_unknown" else "legacy_unknown",
            session_day=None, elapsed_open=None, elapsed_prev=None,
        )
    else:
        anchor_day = schedule[0] if schedule else od
        ist_dt, utc_dt = ist_to_utc(anchor_day, PRE_OPEN_TIME_IST)
        raw["pre_open"] = dict(
            session_date=anchor_day, dt=(ist_dt, utc_dt), available=True, skipped=False,
            reason=None, prov=base_prov, session_day=0, elapsed_open=0.0, elapsed_prev=None,
        )

    # 2. day1: end of first bidding session
    if od is None or cd is None or invalid_order or not schedule:
        raw["day1"] = dict(
            session_date=None, dt=None, available=False, skipped=True,
            reason="invalid_issue_dates" if invalid_order else "missing_issue_schedule",
            prov="unknown_schedule" if timestamp_provenance != "legacy_unknown" else "legacy_unknown",
            session_day=None, elapsed_open=None, elapsed_prev=None,
        )
    else:
        d1 = schedule[0]
        raw["day1"] = dict(
            session_date=d1, dt=ist_to_utc(d1, SESSION_CLOSE_TIME_IST), available=True, skipped=False,
            reason=None, prov=base_prov, session_day=1, elapsed_open=1.0, elapsed_prev=1.0,
        )

    # 3. day2: end of second bidding session (skipped if 1-day shortened issue)
    if od is None or cd is None or invalid_order or not schedule:
        raw["day2"] = dict(
            session_date=None, dt=None, available=False, skipped=True,
            reason="invalid_issue_dates" if invalid_order else "missing_issue_schedule",
            prov="unknown_schedule" if timestamp_provenance != "legacy_unknown" else "legacy_unknown",
            session_day=None, elapsed_open=None, elapsed_prev=None,
        )
    elif len(schedule) < 2:
        raw["day2"] = dict(
            session_date=None, dt=None, available=False, skipped=True,
            reason="shortened_issue_closed_on_day1", prov=base_prov,
            session_day=None, elapsed_open=None, elapsed_prev=None,
        )
    else:
        d2 = schedule[1]
        raw["day2"] = dict(
            session_date=d2, dt=ist_to_utc(d2, SESSION_CLOSE_TIME_IST), available=True, skipped=False,
            reason=None, prov=base_prov, session_day=2, elapsed_open=2.0, elapsed_prev=1.0,
        )

    # 4. close: final bidding close (actual close_date, accommodating shortened or extended issues)
    if cd is None or invalid_order:
        raw["close"] = dict(
            session_date=None, dt=None, available=False, skipped=True,
            reason="invalid_issue_dates" if invalid_order else "missing_close_date",
            prov="unknown_schedule" if timestamp_provenance != "legacy_unknown" else "legacy_unknown",
            session_day=None, elapsed_open=None, elapsed_prev=None,
        )
    elif od is None:
        # Close date known while open_date is unknown: close cutoff timestamp exists, elapsed duration unknown.
        raw["close"] = dict(
            session_date=cd, dt=ist_to_utc(cd, FINAL_CLOSE_TIME_IST), available=True, skipped=False,
            reason=None, prov="unknown_schedule" if timestamp_provenance != "legacy_unknown" else "legacy_unknown",
            session_day=None, elapsed_open=None, elapsed_prev=None,
        )
    else:
        close_day = schedule[-1] if schedule else cd
        assert n_days is not None
        elapsed_prev = float(n_days - 2) if n_days >= 3 else None
        raw["close"] = dict(
            session_date=close_day, dt=ist_to_utc(close_day, FINAL_CLOSE_TIME_IST), available=True, skipped=False,
            reason=None, prov=base_prov, session_day=n_days,
            elapsed_open=float(n_days), elapsed_prev=elapsed_prev,
        )

    # 5. pre_listing: fixed morning time before listing opens
    if ld is None or (cd is not None and ld < cd):
        raw["pre_listing"] = dict(
            session_date=None, dt=None, available=False, skipped=True,
            reason="listing_before_close" if (cd is not None and ld is not None and ld < cd) else "missing_listing_date",
            prov="unknown_schedule" if timestamp_provenance != "legacy_unknown" else "legacy_unknown",
            session_day=None, elapsed_open=None, elapsed_prev=None,
        )
    else:
        pl_prov = (
            "legacy_unknown"
            if timestamp_provenance == "legacy_unknown"
            else (base_prov if od is not None and cd is not None else "unknown_schedule")
        )
        raw["pre_listing"] = dict(
            session_date=ld, dt=ist_to_utc(ld, PRE_LISTING_TIME_IST), available=True, skipped=False,
            reason=None, prov=pl_prov,
            session_day=None,
            elapsed_open=float((ld - od).days) if od is not None else None,
            elapsed_prev=float((ld - cd).days) if cd is not None else None,
        )

    # Detect coincident prediction stages (same session_date_ist among active bidding/listing cutoffs).
    out: dict[str, CutoffPoint] = {}
    for stage in CUTOFF_STAGES:
        info = raw[stage]
        sdate = info["session_date"]
        coincident: list[str] = []
        if info["available"] and sdate is not None:
            for other in CUTOFF_STAGES:
                if other == stage:
                    continue
                oinfo = raw[other]
                if oinfo["available"] and oinfo["session_date"] == sdate:
                    # pre_open (09:45) and day1 (17:30) naturally share Day-1 date; only same-close/listing collide.
                    if {stage, other} == {"pre_open", "day1"}:
                        continue
                    coincident.append(other)
        dt_pair = info["dt"]
        out[stage] = CutoffPoint(
            stage=stage,
            session_date_ist=sdate,
            cutoff_ist=dt_pair[0] if dt_pair else None,
            cutoff_utc=dt_pair[1] if dt_pair else None,
            available=bool(info["available"]),
            skipped=bool(info["skipped"]),
            skip_reason=info["reason"],
            coincident_with=tuple(coincident),
            provenance=info["prov"],
            bidding_days=n_days,
            session_day=info["session_day"],
            elapsed_sessions_from_open=info["elapsed_open"],
            elapsed_sessions_since_prev=info["elapsed_prev"],
        )
    return out


def timestamp_reliability_score(
    provenance: str | None,
    *,
    has_schedule: bool,
) -> float:
    """Deterministic reliability score in `[0.0, 1.0]` for timestamp provenance."""
    if provenance in PROVENANCE_RELIABILITY:
        score = PROVENANCE_RELIABILITY[provenance]
        if score == 0.0 and has_schedule and provenance is None:
            return 0.4
        return score
    return 0.4 if has_schedule else 0.0


def _event_obs_utc(ev: Mapping[str, Any]) -> datetime | None:
    raw = ev.get("observed_at_utc") or ev.get("taken_at")
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return None
    if isinstance(raw, datetime):
        return raw.replace(tzinfo=UTC) if raw.tzinfo is None else raw.astimezone(UTC)
    s = str(raw).strip()
    if not s:
        return None
    dt = datetime.fromisoformat(s)
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)


def _event_sort_key(ev: Mapping[str, Any], idx: int) -> tuple[Any, ...]:
    obs = _event_obs_utc(ev) or datetime.min.replace(tzinfo=UTC)
    kind = str(ev.get("event_kind") or "observation")
    prio = _EVENT_PRIORITY.get(kind, 4)
    rev = str(ev.get("revision_id") or "")
    return (obs, prio, rev, idx)


def replay_snapshots_as_of(
    events: Iterable[Mapping[str, Any]] | pd.DataFrame,
    *,
    ipo_id: str,
    market: str,
    company: str,
    as_of_utc: datetime,
    symbol: str = "",
    exchange: str = "",
    open_date: date | None = None,
    close_date: date | None = None,
    allotment_date: date | None = None,
    listing_date: date | None = None,
    price_low: float | None = None,
    price_high: float | None = None,
    issue_price: float | None = None,
    lot_size: int | None = None,
    issue_size_m: float | None = None,
    fresh_issue_pct: float | None = None,
    holidays: Collection[date] = (),
    stale_after_hours: float = 24.0,
) -> tuple[LiveIPO, ReplayQuality]:
    """Reconstruct a point-in-time `LiveIPO` strictly from snapshot events observed at or before `as_of_utc`.

    Events with `observed_at_utc > as_of_utc` (including future observations, late arrivals, and later corrections)
    are strictly excluded. Missing readings stay absent (`None`), while true `0.0` readings are preserved.
    """
    cutoff_utc = normalize_utc(as_of_utc)
    if isinstance(events, pd.DataFrame):
        event_list: list[Mapping[str, Any]] = events.to_dict("records")
    else:
        event_list = list(events)

    visible: list[tuple[tuple[Any, ...], Mapping[str, Any]]] = []
    excluded = 0
    for idx, ev in enumerate(event_list):
        if str(ev.get("ipo_id", ipo_id)) != ipo_id:
            continue
        obs = _event_obs_utc(ev)
        if obs is None:
            excluded += 1
            continue
        if obs > cutoff_utc:
            excluded += 1
            continue
        visible.append((_event_sort_key(ev, idx), ev))

    visible.sort(key=lambda item: item[0])

    # Latest visible reading per (session_date_ist, category)
    by_day_cat: dict[tuple[str, str], Mapping[str, Any]] = {}
    latest_by_cat: dict[str, Mapping[str, Any]] = {}
    for _, ev in visible:
        cat = str(ev.get("category") or "")
        if cat not in SUB_COLS:
            continue
        val = ev.get("value")
        if val is None or (isinstance(val, float) and pd.isna(val)):
            continue
        sdate = str(ev.get("session_date_ist") or ev.get("day") or "")
        if not sdate:
            obs = _event_obs_utc(ev)
            assert obs is not None
            sdate = obs.astimezone(IST).date().isoformat()
        by_day_cat[(sdate, cat)] = ev
        latest_by_cat[cat] = ev

    sub_by_day: dict[int, dict[str, float]] = {}
    if open_date is not None:
        for (sdate_text, cat), ev in by_day_cat.items():
            try:
                sdate = date.fromisoformat(sdate_text[:10])
            except ValueError:
                continue
            d_idx = bidding_day_index(open_date, sdate, holidays=holidays)
            if d_idx is None:
                continue
            sub_by_day.setdefault(d_idx, {})[cat] = float(ev["value"])

    sub: dict[str, Sourced] = {}
    newest_obs: datetime | None = None
    best_prov = "legacy_unknown"
    prov_rank = {"legacy_unknown": 0, "unknown_schedule": 0, "observed_only": 1, "source_and_observed": 2}
    for cat, ev in latest_by_cat.items():
        obs = _event_obs_utc(ev)
        if obs is not None and (newest_obs is None or obs > newest_obs):
            newest_obs = obs
        src_raw = ev.get("source_time")
        src_dt = None
        if src_raw is not None and not (isinstance(src_raw, float) and pd.isna(src_raw)) and str(src_raw).strip():
            src_dt = _event_obs_utc({"observed_at_utc": src_raw})
        prov = str(ev.get("timestamp_provenance") or ("source_and_observed" if src_dt else "observed_only"))
        if prov_rank.get(prov, 0) > prov_rank.get(best_prov, 0):
            best_prov = prov
        sub[cat] = Sourced(
            value=float(ev["value"]),
            source=str(ev.get("provider") or ev.get("source") or "snapshot"),
            fetched_at=obs,
            note=str(ev.get("event_kind") or "observation"),
            source_timestamp=src_dt,
            unit=str(ev.get("unit") or "x"),
        )

    cutoff_ist_date = cutoff_utc.astimezone(IST).date()
    if listing_date is not None and cutoff_ist_date >= listing_date:
        status = "listed"
    elif close_date is not None and cutoff_ist_date > close_date:
        status = "closed"
    elif open_date is not None and cutoff_ist_date >= open_date:
        status = "open"
    else:
        status = "upcoming"

    has_schedule = open_date is not None and close_date is not None
    if not visible:
        best_prov = "exact_schedule" if has_schedule else "unknown_schedule"
    rel = timestamp_reliability_score(best_prov, has_schedule=has_schedule)
    age_h = (cutoff_utc - newest_obs).total_seconds() / 3600.0 if newest_obs is not None else None
    is_stale = (age_h > stale_after_hours) if age_h is not None else None

    live = LiveIPO(
        ipo_id=ipo_id,
        market=market,
        company=company,
        symbol=symbol,
        exchange=exchange,
        status=status,
        open_date=open_date,
        close_date=close_date,
        allotment_date=allotment_date,
        listing_date=listing_date,
        price_low=price_low,
        price_high=price_high,
        issue_price=issue_price if status in ("closed", "allotment", "listing_today", "listed") else None,
        lot_size=lot_size,
        issue_size_m=issue_size_m,
        fresh_issue_pct=fresh_issue_pct,
        sub=sub,
        sub_by_day=sub_by_day,
        sub_by_day_source="own snapshot" if sub_by_day else "",
        sources=sorted({s.source for s in sub.values() if s.source}),
        provenance={"timestamp_provenance": best_prov},
    )
    quality = ReplayQuality(
        obs_count=len(visible),
        categories_present=tuple(sorted(latest_by_cat)),
        newest_observed_utc=newest_obs,
        source_age_hours=age_h,
        is_stale=is_stale,
        timestamp_reliability=rel,
        provenance=best_prov,
        future_or_late_excluded=excluded,
    )
    return live, quality
