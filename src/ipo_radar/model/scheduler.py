"""Task 08B.1 — Deterministic, timezone-aware market session scheduler and cutoff window engine.

Market calendar interpretation uses `Asia/Kolkata` (IST), internal persistence and comparisons use UTC,
and all time lookups support injectable clocks for deterministic automated simulation and tests.

This module lives in `ipo_radar.model` and stays strictly free of database, network, or alert dependencies.
"""
from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
import tomllib
from typing import Any

from ipo_radar import config
from ipo_radar.model import cutoffs, features as F, prospective as PR
from ipo_radar.schema import LiveIPO

CALENDAR_CONFIG_VERSION = "ist-exchange-calendar-2026-v1"
CALENDAR_CONFIG_SOURCE = "ipo_radar.model.cutoffs IST session schedule + configurable exchange holiday table"

# Verified against official NSE /api/holiday-master?type=trading (Capital Market `CM` segment, 2026-12-14).
NSE_2026_HOLIDAYS: frozenset[date] = frozenset({
    date(2026, 1, 15),   # Municipal Corporation Election - Maharashtra
    date(2026, 1, 26),   # Republic Day
    date(2026, 3, 3),    # Holi
    date(2026, 3, 26),   # Shri Ram Navami
    date(2026, 3, 31),   # Shri Mahavir Jayanti
    date(2026, 4, 3),    # Good Friday
    date(2026, 4, 14),   # Dr. Baba Saheb Ambedkar Jayanti
    date(2026, 5, 1),    # Maharashtra Day
    date(2026, 5, 28),   # Bakri Id
    date(2026, 6, 26),   # Muharram
    date(2026, 9, 14),   # Ganesh Chaturthi
    date(2026, 10, 2),   # Mahatma Gandhi Jayanti
    date(2026, 10, 20),  # Dussehra
    date(2026, 11, 10),  # Diwali-Balipratipada
    date(2026, 11, 24),  # Prakash Gurpurb Sri Guru Nanak Dev
    date(2026, 12, 25),  # Christmas
})
NSE_2026_SPECIAL_TRADING_DAYS: frozenset[date] = frozenset({
    date(2026, 11, 8),   # Diwali Laxmi Pujan (Muhurat Trading special Sunday session)
})

WINDOW_STATES: tuple[str, ...] = (
    "pending",
    "due",
    "expired_missed",
    "skipped",
    "cancelled",
    "withdrawn",
    "unavailable",
)

SCHEDULE_STATUSES: tuple[str, ...] = (
    "valid",
    "unavailable",
    "uncertain",
    "withdrawn",
    "cancelled",
)


@dataclass(frozen=True)
class MarketCalendar:
    """Versioned IST market calendar configuration with configurable exchange holidays and special sessions."""

    timezone_name: str = "Asia/Kolkata"
    holidays: frozenset[date] = frozenset()
    special_trading_days: frozenset[date] = frozenset()
    version: str = CALENDAR_CONFIG_VERSION
    source: str = CALENDAR_CONFIG_SOURCE
    late_tolerance_seconds: float = float(PR.TIMING_TOLERANCES["late_creation_tolerance_seconds"])

    def is_weekend(self, day: date) -> bool:
        return day.weekday() >= 5

    def is_holiday(self, day: date) -> bool:
        return day in self.holidays

    def is_special_trading_day(self, day: date) -> bool:
        return day in self.special_trading_days and day not in self.holidays

    def is_trading_day(self, day: date) -> bool:
        if self.is_holiday(day):
            return False
        if self.is_special_trading_day(day):
            return True
        return not self.is_weekend(day)

    def metadata(self) -> dict[str, Any]:
        return {
            "timezone": self.timezone_name,
            "calendar_version": self.version,
            "calendar_source": self.source,
            "holidays_configured": len(self.holidays),
            "special_trading_days_configured": len(self.special_trading_days),
            "late_tolerance_seconds": self.late_tolerance_seconds,
        }


def load_market_calendar(
    holidays: Collection[date] | None = None,
    *,
    special_trading_days: Collection[date] | None = None,
    late_tolerance_seconds: float | None = None,
    config_dir: Path | str | None = None,
) -> MarketCalendar:
    """Load versioned IST MarketCalendar, reading optional holidays/special sessions from user config."""
    cfg_sch: dict[str, Any] = {}
    if holidays is None or special_trading_days is None:
        try:
            if config_dir is not None:
                cfg_path = Path(config_dir) / "config.toml"
                cfg = tomllib.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
            else:
                cfg = config.load_config()
            cfg_sch = dict(cfg.get("scheduler") or {})
        except Exception:
            cfg_sch = {}
    if holidays is None:
        parsed_h: set[date] = set()
        for item in cfg_sch.get("holidays") or ():
            d = cutoffs.coerce_date(item)
            if d is not None:
                parsed_h.add(d)
        holiday_set = frozenset(parsed_h)
    else:
        holiday_set = frozenset(holidays)
    if special_trading_days is None:
        parsed_s: set[date] = set()
        for item in cfg_sch.get("special_trading_days") or ():
            d = cutoffs.coerce_date(item)
            if d is not None:
                parsed_s.add(d)
        special_set = frozenset(parsed_s)
    else:
        special_set = frozenset(special_trading_days)
    tol = (
        float(late_tolerance_seconds)
        if late_tolerance_seconds is not None
        else float(PR.TIMING_TOLERANCES["late_creation_tolerance_seconds"])
    )
    return MarketCalendar(holidays=holiday_set, special_trading_days=special_set, late_tolerance_seconds=tol)


@dataclass(frozen=True)
class ScheduledStageWindow:
    """Single stage cutoff window for a canonical IPO with deterministic due/pending/missed state."""

    canonical_ipo_id: str
    ipo_id: str
    company_name: str
    market_segment: str
    stage: str
    session_date_ist: date | None
    scheduled_cutoff_utc: datetime | None
    late_deadline_utc: datetime | None
    outcome_available_utc: datetime | None
    bidding_days: int | None
    session_day: int | None
    coincident_with: tuple[str, ...]
    provenance: str
    window_state: str
    skip_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "canonical_ipo_id": self.canonical_ipo_id,
            "ipo_id": self.ipo_id,
            "company_name": self.company_name,
            "market_segment": self.market_segment,
            "stage": self.stage,
            "session_date_ist": self.session_date_ist.isoformat() if self.session_date_ist else None,
            "scheduled_cutoff_utc": self.scheduled_cutoff_utc.isoformat() if self.scheduled_cutoff_utc else None,
            "late_deadline_utc": self.late_deadline_utc.isoformat() if self.late_deadline_utc else None,
            "outcome_available_utc": self.outcome_available_utc.isoformat() if self.outcome_available_utc else None,
            "bidding_days": self.bidding_days,
            "session_day": self.session_day,
            "coincident_with": list(self.coincident_with),
            "provenance": self.provenance,
            "window_state": self.window_state,
            "skip_reason": self.skip_reason,
        }


@dataclass(frozen=True)
class IPOScheduleResolution:
    """Complete deterministic schedule resolution for an IPO at a given clock instant."""

    canonical_ipo_id: str
    ipo_id: str
    company_name: str
    market_segment: str
    issue_state: str
    schedule_status: str
    session_state: str
    bidding_days: int | None
    open_date: date | None
    close_date: date | None
    listing_date: date | None
    rescheduled: bool
    windows: dict[str, ScheduledStageWindow] = field(default_factory=dict)
    reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "canonical_ipo_id": self.canonical_ipo_id,
            "ipo_id": self.ipo_id,
            "company_name": self.company_name,
            "market_segment": self.market_segment,
            "issue_state": self.issue_state,
            "schedule_status": self.schedule_status,
            "session_state": self.session_state,
            "bidding_days": self.bidding_days,
            "open_date": self.open_date.isoformat() if self.open_date else None,
            "close_date": self.close_date.isoformat() if self.close_date else None,
            "listing_date": self.listing_date.isoformat() if self.listing_date else None,
            "rescheduled": self.rescheduled,
            "reasons": list(self.reasons),
            "windows": {k: v.to_dict() for k, v in self.windows.items()},
        }


def _detect_withdrawn_or_cancelled(ipo: LiveIPO, issue_state: str | None) -> str | None:
    candidates = [str(issue_state or ""), str(ipo.status or "")]
    candidates.extend(str(w) for w in (ipo.warnings or ()))
    blob = " ".join(candidates).lower()
    if "withdrawn" in blob:
        return "withdrawn"
    if "cancelled" in blob or "canceled" in blob:
        return "cancelled"
    return None


def _has_conflicting_schedule_warnings(ipo: LiveIPO) -> bool:
    for w in ipo.warnings or ():
        low = str(w).lower()
        if any(
            tok in low
            for tok in (
                "open_date disagree",
                "close_date disagree",
                "listing_date disagree",
                "conflicting schedule",
                "schedule_conflict",
            )
        ):
            return True
    return False


def resolve_ipo_schedule(
    ipo: LiveIPO,
    calendar: MarketCalendar,
    *,
    now_utc: datetime,
    issue_state: str | None = None,
    previous_schedule: Mapping[str, Any] | None = None,
) -> IPOScheduleResolution:
    """Resolve deterministic IST market session state and all 5 UTC cutoff windows for an IPO."""
    now_dt = cutoffs.normalize_utc(now_utc)
    now_ist = now_dt.astimezone(cutoffs.IST)
    today_ist = now_ist.date()

    canon_id = F.canonical_ipo_id(ipo.ipo_id) or str(ipo.ipo_id)
    seg = str(ipo.market or "OTHER")
    od = cutoffs.coerce_date(ipo.open_date)
    cd = cutoffs.coerce_date(ipo.close_date)
    ld = cutoffs.coerce_date(ipo.listing_date)

    reasons: list[str] = []
    rescheduled = False
    if previous_schedule is not None:
        prev_od = cutoffs.coerce_date(previous_schedule.get("open_date"))
        prev_cd = cutoffs.coerce_date(previous_schedule.get("close_date"))
        prev_ld = cutoffs.coerce_date(previous_schedule.get("listing_date"))
        if (prev_od != od) or (prev_cd != cd) or (prev_ld != ld):
            rescheduled = True
            reasons.append("schedule_rescheduled")

    cancelled_or_withdrawn = _detect_withdrawn_or_cancelled(ipo, issue_state)
    if cancelled_or_withdrawn is not None:
        reasons.append(f"issue_{cancelled_or_withdrawn}")
        schedule_status = cancelled_or_withdrawn
        eff_issue_state = cancelled_or_withdrawn
        session_state = cancelled_or_withdrawn
        bidding_days = None
        c_pts = cutoffs.compute_issue_cutoffs(
            od, cd, ld, holidays=calendar.holidays, special_trading_days=calendar.special_trading_days
        )
        out_utc = cutoffs.listing_outcome_available_utc(ld)
        windows: dict[str, ScheduledStageWindow] = {}
        for st in cutoffs.CUTOFF_STAGES:
            pt = c_pts[st]
            windows[st] = ScheduledStageWindow(
                canonical_ipo_id=canon_id,
                ipo_id=ipo.ipo_id,
                company_name=ipo.company,
                market_segment=seg,
                stage=st,
                session_date_ist=pt.session_date_ist,
                scheduled_cutoff_utc=pt.cutoff_utc,
                late_deadline_utc=None,
                outcome_available_utc=out_utc,
                bidding_days=pt.bidding_days,
                session_day=pt.session_day,
                coincident_with=pt.coincident_with,
                provenance=pt.provenance,
                window_state=cancelled_or_withdrawn,
                skip_reason=f"issue_{cancelled_or_withdrawn}",
            )
        return IPOScheduleResolution(
            canonical_ipo_id=canon_id,
            ipo_id=ipo.ipo_id,
            company_name=ipo.company,
            market_segment=seg,
            issue_state=eff_issue_state,
            schedule_status=schedule_status,
            session_state=session_state,
            bidding_days=bidding_days,
            open_date=od,
            close_date=cd,
            listing_date=ld,
            rescheduled=rescheduled,
            windows=windows,
            reasons=tuple(reasons),
        )

    # Check missing or conflicting schedules
    schedule_status = "valid"
    if _has_conflicting_schedule_warnings(ipo):
        schedule_status = "uncertain"
        reasons.append("conflicting_source_schedule")
    if od is not None and cd is not None and cd < od:
        schedule_status = "uncertain"
        reasons.append("close_before_open")
    if cd is not None and ld is not None and ld < cd:
        schedule_status = "uncertain"
        reasons.append("listing_before_close")
    if od is None and cd is None:
        if schedule_status == "valid":
            schedule_status = "unavailable"
        reasons.append("missing_issue_schedule")
    elif od is None or cd is None:
        if schedule_status == "valid":
            schedule_status = "uncertain"
        reasons.append("partial_issue_schedule")

    prov_hint = str((ipo.provenance or {}).get("timestamp_provenance") or "") or None
    c_pts = cutoffs.compute_issue_cutoffs(
        od,
        cd,
        ld,
        holidays=calendar.holidays,
        special_trading_days=calendar.special_trading_days,
        timestamp_provenance=prov_hint,
    )
    out_utc = cutoffs.listing_outcome_available_utc(ld)
    bidding_days = c_pts["close"].bidding_days or c_pts["day1"].bidding_days

    if schedule_status == "valid" and od is not None and cd is not None:
        sessions = cutoffs.trading_days_between(
            od,
            cd,
            holidays=calendar.holidays,
            special_trading_days=calendar.special_trading_days,
        )
        if not sessions:
            schedule_status = "uncertain"
            reasons.append("no_trading_days_in_issue_window")

    windows = {}
    tol_td = timedelta(seconds=float(calendar.late_tolerance_seconds))
    for st in cutoffs.CUTOFF_STAGES:
        pt = c_pts[st]
        if schedule_status in ("unavailable", "uncertain"):
            w_state = "unavailable"
            late_dl = None
            s_reason = reasons[0] if reasons else schedule_status
        elif pt.skipped or not pt.available or pt.cutoff_utc is None:
            w_state = "skipped"
            late_dl = None
            s_reason = pt.skip_reason or "stage_skipped"
        else:
            cutoff_dt = pt.cutoff_utc
            raw_dl = cutoff_dt + tol_td
            if out_utc is not None and raw_dl >= out_utc:
                late_dl = out_utc - timedelta(microseconds=1)
            else:
                late_dl = raw_dl
            if now_dt < cutoff_dt:
                w_state = "pending"
            elif now_dt <= late_dl and (out_utc is None or now_dt < out_utc):
                w_state = "due"
            else:
                w_state = "expired_missed"
            s_reason = None

        windows[st] = ScheduledStageWindow(
            canonical_ipo_id=canon_id,
            ipo_id=ipo.ipo_id,
            company_name=ipo.company,
            market_segment=seg,
            stage=st,
            session_date_ist=pt.session_date_ist,
            scheduled_cutoff_utc=pt.cutoff_utc,
            late_deadline_utc=late_dl,
            outcome_available_utc=out_utc,
            bidding_days=pt.bidding_days,
            session_day=pt.session_day,
            coincident_with=pt.coincident_with,
            provenance=pt.provenance,
            window_state=w_state,
            skip_reason=s_reason,
        )

    # Determine session_state & issue_state
    if schedule_status == "unavailable":
        session_state = "schedule_unavailable"
        eff_issue_state = "unavailable"
    elif schedule_status == "uncertain":
        session_state = "schedule_uncertain"
        eff_issue_state = "uncertain"
    elif ld is not None and today_ist >= ld:
        session_state = "listed"
        eff_issue_state = "listed"
    elif cd is not None and today_ist > cd:
        session_state = "post_close_pre_listing"
        eff_issue_state = "post_close"
    elif od is not None and today_ist < od:
        session_state = "upcoming"
        eff_issue_state = "upcoming"
    elif not calendar.is_trading_day(today_ist):
        session_state = "non_trading_day"
        eff_issue_state = "rescheduled" if rescheduled else "active"
    else:
        assert od is not None and cd is not None
        s_day = cutoffs.bidding_day_index(
            od,
            today_ist,
            holidays=calendar.holidays,
            special_trading_days=calendar.special_trading_days,
        )
        eff_issue_state = "rescheduled" if rescheduled else "active"
        if s_day == 1 and now_ist.time() < cutoffs.PRE_OPEN_TIME_IST:
            session_state = "pre_open"
        elif s_day == 1 and today_ist < cd:
            session_state = "opening_session"
        elif today_ist == cd:
            session_state = "extended_bidding_session" if (bidding_days is not None and bidding_days > 3) else "final_bidding_session"
        elif s_day is not None and s_day > 3:
            session_state = "extended_bidding_session"
        else:
            session_state = "intermediate_session"

    return IPOScheduleResolution(
        canonical_ipo_id=canon_id,
        ipo_id=ipo.ipo_id,
        company_name=ipo.company,
        market_segment=seg,
        issue_state=eff_issue_state,
        schedule_status=schedule_status,
        session_state=session_state,
        bidding_days=bidding_days,
        open_date=od,
        close_date=cd,
        listing_date=ld,
        rescheduled=rescheduled,
        windows=windows,
        reasons=tuple(dict.fromkeys(reasons)),
    )


def evaluate_market_day_context(now_utc: datetime, calendar: MarketCalendar) -> dict[str, Any]:
    """Summarize IST wall-clock trading day / weekend / holiday / special-session status for a UTC instant."""
    dt_utc = cutoffs.normalize_utc(now_utc)
    dt_ist = dt_utc.astimezone(cutoffs.IST)
    day_ist = dt_ist.date()
    return {
        "now_utc": dt_utc.isoformat(),
        "now_ist": dt_ist.isoformat(),
        "date_ist": day_ist.isoformat(),
        "is_weekend": calendar.is_weekend(day_ist),
        "is_holiday": calendar.is_holiday(day_ist),
        "is_special_trading_day": calendar.is_special_trading_day(day_ist),
        "is_trading_day": calendar.is_trading_day(day_ist),
        **calendar.metadata(),
    }


def should_poll_providers(
    resolutions: Sequence[IPOScheduleResolution],
    calendar: MarketCalendar,
    *,
    now_utc: datetime,
    poll_when_empty: bool = True,
) -> tuple[bool, str]:
    """Decide whether provider polling is needed, avoiding unnecessary requests when idle/holiday."""
    if not resolutions:
        return (True, "no_tracked_ipos_discovery") if poll_when_empty else (False, "no_tracked_ipos")

    dt_utc = cutoffs.normalize_utc(now_utc)
    day_ist = dt_utc.astimezone(cutoffs.IST).date()

    # Check if any tracked IPO has a due window right now (even if delayed onto next morning or pre_listing)
    for res in resolutions:
        if res.schedule_status in ("withdrawn", "cancelled"):
            continue
        for w in res.windows.values():
            if w.window_state == "due":
                return True, f"due_stage:{res.canonical_ipo_id}:{w.stage}"

    # Check if any tracked IPO is actively in an open bidding session on a trading day
    if calendar.is_trading_day(day_ist):
        for res in resolutions:
            if res.schedule_status != "valid":
                continue
            if res.open_date is not None and res.close_date is not None:
                if res.open_date <= day_ist <= res.close_date:
                    return True, f"active_bidding_session:{res.canonical_ipo_id}"
            if res.listing_date is not None and res.listing_date == day_ist:
                return True, f"listing_day_pre_listing:{res.canonical_ipo_id}"

    if not calendar.is_trading_day(day_ist):
        return False, "non_trading_day_no_due_windows"
    return False, "no_active_or_due_ipo"
