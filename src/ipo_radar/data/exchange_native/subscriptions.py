"""Task 09A.3 — Point-in-time exchange subscription features, trading-hour trajectories, and safe consolidation.

Pure, offline, deterministic module operating over `SourceObservationRecord` and `observation_store` rows.
Strictly separates source, publication, collection, availability, revision, and prediction cutoff clocks;
never forces monotonicity; never fills missing values with zero; and never adds raw exchange multiples.
"""
from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, time
import math
from typing import Any

from ipo_radar.data.exchange_native.contracts import (
    CODE_VERSION,
    CanonicalIPOIdentity,
    FeatureProvenance,
    PredictionCutoffSpec,
    SourceObservationRecord,
    ensure_aware_utc,
    IST,
    UTC,
)
from ipo_radar.model import cutoffs
from ipo_radar.model.scheduler import MarketCalendar

PREDICTION_WINDOWS: tuple[str, ...] = (
    "pre_open",
    "opening_day",
    "day1",
    "day2",
    "closing_intraday",
    "close",
    "pre_listing",
)

INTRADAY_CUTOFF_TIME_IST = time(14, 0)
TRADING_OPEN_TIME_IST = time(10, 0)
TRADING_CLOSE_TIME_IST = time(17, 0)
FINAL_HOUR_START_TIME_IST = time(16, 0)

SEMANTIC_SCOPES: tuple[str, ...] = (
    "nse_single_exchange",
    "bse_exchange_only",
    "consolidated",
)

CORE_CATEGORIES: tuple[str, ...] = (
    "qib",
    "nii",
    "snii",
    "bnii",
    "retail",
    "employee",
    "shareholder",
    "total",
)
TRAJECTORY_CATEGORIES: tuple[str, ...] = ("qib", "nii", "retail", "total")
COVERAGE_CATEGORIES: tuple[str, ...] = ("qib", "nii", "retail", "total")

_CATEGORY_ALIASES: dict[str, str] = {
    "qib": "qib",
    "sub_qib": "qib",
    "nii": "nii",
    "sub_nii": "nii",
    "snii": "snii",
    "sub_snii": "snii",
    "bnii": "bnii",
    "sub_bnii": "bnii",
    "retail": "retail",
    "rii": "retail",
    "sub_retail": "retail",
    "employee": "employee",
    "sub_employee": "employee",
    "shareholder": "shareholder",
    "sub_shareholder": "shareholder",
    "total": "total",
    "sub_total": "total",
    "policyholder": "policyholder",
    "sub_policyholder": "policyholder",
    "other": "other",
}

_SAME_ISSUE_DENOM_ALIASES: frozenset[str] = frozenset({
    "same_issue",
    "full_issue",
    "full_issue_tranche",
    "shared_issue_tranche",
    "common_issue_denominator",
})

_DISJOINT_RESERVE_DENOM_ALIASES: frozenset[str] = frozenset({
    "disjoint_reserve",
    "exchange_reserve",
    "separate_exchange_reserve",
    "nse_book",
    "bse_book",
})

_UNRESOLVED_DENOM_SCOPES: frozenset[str] = frozenset({
    "",
    "unknown",
    "provider_reported_unreconciled",
})

_EVENT_PRIORITY: dict[str, int] = {
    "legacy": 0,
    "late_arrival": 1,
    "observation": 2,
    "correction": 3,
}


def _iso_utc(dt: datetime | None) -> str | None:
    if dt is None:
        return None
    return dt.astimezone(UTC).isoformat(timespec="microseconds")


def _iso_ist(dt: datetime | None) -> str | None:
    if dt is None:
        return None
    return dt.astimezone(IST).isoformat()


def _coerce_date_collection(items: Collection[date | str] | None) -> frozenset[date]:
    out: set[date] = set()
    for item in items or ():
        d = cutoffs.coerce_date(item)
        if d is not None:
            out.add(d)
    return frozenset(out)


def normalize_category(category: str | None) -> str:
    """Normalize provider/schema category names (e.g. `sub_retail`, `rii` -> `retail`)."""
    raw = str(category or "").strip().lower()
    if raw in _CATEGORY_ALIASES:
        return _CATEGORY_ALIASES[raw]
    if raw.startswith("sub_") and raw[4:] in _CATEGORY_ALIASES:
        return _CATEGORY_ALIASES[raw[4:]]
    return raw


def _parse_optional_utc(value: Any, name: str) -> tuple[datetime | None, str | None]:
    if value is None:
        return None, None
    if isinstance(value, str) and not value.strip():
        return None, None
    try:
        return ensure_aware_utc(value, name=name), None
    except (TypeError, ValueError):
        return None, f"invalid_{name}"


def _finite_nonneg_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num) or num < 0.0:
        return None
    return num


def _optional_nonneg_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    if isinstance(value, float):
        if not math.isfinite(value) or value < 0 or not value.is_integer():
            return None
        return int(value)
    if isinstance(value, str):
        s = value.strip()
        if not s:
            return None
        try:
            num = int(s)
            return num if num >= 0 else None
        except ValueError:
            return None
    return None


def coerce_observation_record(raw: SourceObservationRecord | Mapping[str, Any]) -> SourceObservationRecord:
    """Convert a `SourceObservationRecord` or `observation_store` dict into a `SourceObservationRecord`."""
    if isinstance(raw, SourceObservationRecord):
        return raw
    if not isinstance(raw, Mapping):
        raise TypeError(f"expected SourceObservationRecord or Mapping, got {type(raw).__name__}")
    obs_id = str(raw.get("observation_id") or raw.get("fingerprint") or raw.get("revision_id") or "")
    canon_id = str(raw.get("canonical_ipo_id") or raw.get("ipo_id") or "")
    provider = str(raw.get("provider") or raw.get("source") or "")
    exchange = str(raw.get("exchange") or ("NSE" if provider == "nse" else "BSE" if provider == "bse" else ""))
    scope = str(raw.get("semantic_scope") or "")
    acq = str(raw.get("acquisition_mode") or "unknown")
    evidence_class = str(raw.get("evidence_class") or "historical_timestamp_unknown")
    # Observation-store rows have no evidence_class. Infer only from the
    # explicitly recorded live acquisition and matching provider semantics.
    if not raw.get("evidence_class"):
        if acq == "synthetic_fixture":
            evidence_class = "synthetic_fixture"
        elif acq == "local_import":
            evidence_class = "local_operator_import"
        elif acq == "live_http":
            if (provider, scope) in (("nse", "nse_single_exchange"), ("bse", "bse_exchange_only")):
                evidence_class = "verified_exchange_timestamped"
            elif (provider, scope) == ("chittorgarh", "consolidated"):
                evidence_class = "verified_consolidated_timestamped"
    cat = str(raw.get("category") or "")
    val = raw.get("value")
    parsed_val = float(val) if isinstance(val, (int, float)) and not isinstance(val, bool) else None
    payload = raw.get("payload") if isinstance(raw.get("payload"), Mapping) else {}
    q_bid = _optional_nonneg_int(raw.get("quantity_bid") if raw.get("quantity_bid") is not None else payload.get("quantity_bid"))
    q_off = _optional_nonneg_int(raw.get("quantity_offered") if raw.get("quantity_offered") is not None else payload.get("quantity_offered"))
    src_raw = raw.get("source_time_utc") if raw.get("source_time_utc") is not None else (raw.get("source_time") or raw.get("source_timestamp"))
    avail_raw = raw.get("available_at_utc") if raw.get("available_at_utc") is not None else raw.get("observed_at_utc")
    return SourceObservationRecord(
        observation_id=obs_id,
        canonical_ipo_id=canon_id,
        provider=provider,
        exchange=exchange,
        semantic_scope=scope,
        acquisition_mode=acq,
        category=cat,
        value=parsed_val,
        unit=str(raw.get("unit") or "x"),
        quantity_bid=q_bid,
        quantity_offered=q_off,
        denominator_scope=str(raw.get("denominator_scope") or "unknown"),
        anchor_scope=str(raw.get("anchor_scope") or "unknown"),
        consolidation_scope=str(raw.get("consolidation_scope") or scope or "unknown"),
        source_time_utc=src_raw if isinstance(src_raw, str) else (_iso_utc(src_raw) if isinstance(src_raw, datetime) else None),
        publication_time_utc=raw.get("publication_time_utc") if isinstance(raw.get("publication_time_utc"), str) else (_iso_utc(raw.get("publication_time_utc")) if isinstance(raw.get("publication_time_utc"), datetime) else None),
        collected_at_utc=raw.get("collected_at_utc") if isinstance(raw.get("collected_at_utc"), str) else (_iso_utc(raw.get("collected_at_utc")) if isinstance(raw.get("collected_at_utc"), datetime) else None),
        available_at_utc=avail_raw if isinstance(avail_raw, str) else (_iso_utc(avail_raw) if isinstance(avail_raw, datetime) else None),
        revision_time_utc=raw.get("revision_time_utc") if isinstance(raw.get("revision_time_utc"), str) else (_iso_utc(raw.get("revision_time_utc")) if isinstance(raw.get("revision_time_utc"), datetime) else None),
        event_kind=str(raw.get("event_kind") or "observation"),
        evidence_class=evidence_class,
        segment=raw.get("segment"),
        provenance=dict(raw.get("provenance") or {}),
    )


def resolve_prediction_windows(
    open_date: object,
    close_date: object,
    listing_date: object,
    *,
    canonical_ipo_id: str,
    holidays: Collection[date | str] = (),
    special_trading_days: Collection[date | str] = (),
) -> dict[str, PredictionCutoffSpec]:
    """Resolve IST/UTC cutoffs for all 7 prediction windows without assuming 3 bidding days.

    Extends `cutoffs.compute_issue_cutoffs` (`pre_open`, `day1`, `day2`, `close`, `pre_listing`)
    with `opening_day` (14:00 IST on bidding day 1) and `closing_intraday` (14:00 IST on close date).
    """
    holiday_set = _coerce_date_collection(holidays)
    special_set = _coerce_date_collection(special_trading_days)
    base = cutoffs.compute_issue_cutoffs(
        open_date,
        close_date,
        listing_date,
        holidays=holiday_set,
        special_trading_days=special_set,
    )

    out: dict[str, PredictionCutoffSpec] = {}
    for stage in ("pre_open", "day1", "day2", "close", "pre_listing"):
        pt = base[stage]
        out[stage] = PredictionCutoffSpec(
            canonical_ipo_id=canonical_ipo_id,
            window=stage,
            session_date_ist=pt.session_date_ist.isoformat() if pt.session_date_ist else None,
            cutoff_ist=_iso_ist(pt.cutoff_ist),
            cutoff_utc=_iso_utc(pt.cutoff_utc),
            bidding_days=pt.bidding_days,
            available=pt.available,
            skip_reason=pt.skip_reason,
        )

    # opening_day: Day-1 intraday cutoff (14:00 IST on first bidding session if issue is open)
    d1_pt = base["day1"]
    if d1_pt.available and d1_pt.session_date_ist is not None:
        od_ist, od_utc = cutoffs.ist_to_utc(d1_pt.session_date_ist, INTRADAY_CUTOFF_TIME_IST)
        out["opening_day"] = PredictionCutoffSpec(
            canonical_ipo_id=canonical_ipo_id,
            window="opening_day",
            session_date_ist=d1_pt.session_date_ist.isoformat(),
            cutoff_ist=_iso_ist(od_ist),
            cutoff_utc=_iso_utc(od_utc),
            bidding_days=d1_pt.bidding_days,
            available=True,
            skip_reason=None,
        )
    else:
        out["opening_day"] = PredictionCutoffSpec(
            canonical_ipo_id=canonical_ipo_id,
            window="opening_day",
            session_date_ist=None,
            cutoff_ist=None,
            cutoff_utc=None,
            bidding_days=d1_pt.bidding_days,
            available=False,
            skip_reason=d1_pt.skip_reason or "missing_opening_day",
        )

    # closing_intraday: 14:00 IST on the actual close session date (adapts to 1-, 2-, 3-, or N-day issues)
    close_pt = base["close"]
    if close_pt.available and close_pt.session_date_ist is not None:
        ci_ist, ci_utc = cutoffs.ist_to_utc(close_pt.session_date_ist, INTRADAY_CUTOFF_TIME_IST)
        out["closing_intraday"] = PredictionCutoffSpec(
            canonical_ipo_id=canonical_ipo_id,
            window="closing_intraday",
            session_date_ist=close_pt.session_date_ist.isoformat(),
            cutoff_ist=_iso_ist(ci_ist),
            cutoff_utc=_iso_utc(ci_utc),
            bidding_days=close_pt.bidding_days,
            available=True,
            skip_reason=None,
        )
    else:
        out["closing_intraday"] = PredictionCutoffSpec(
            canonical_ipo_id=canonical_ipo_id,
            window="closing_intraday",
            session_date_ist=None,
            cutoff_ist=None,
            cutoff_utc=None,
            bidding_days=close_pt.bidding_days,
            available=False,
            skip_reason=close_pt.skip_reason or "missing_close_date",
        )

    return {w: out[w] for w in PREDICTION_WINDOWS}


def trading_hours_between(
    start_utc: datetime | str,
    end_utc: datetime | str,
    *,
    holidays: Collection[date | str] = (),
    special_trading_days: Collection[date | str] = (),
) -> float:
    """Elapsed exchange bidding hours (`10:00-17:00 IST` on trading days) inside `[start_utc, end_utc]`."""
    start_dt = ensure_aware_utc(start_utc, name="start_utc")
    end_dt = ensure_aware_utc(end_utc, name="end_utc")
    assert start_dt is not None and end_dt is not None
    if end_dt <= start_dt:
        return 0.0
    cal = MarketCalendar(
        holidays=_coerce_date_collection(holidays),
        special_trading_days=_coerce_date_collection(special_trading_days),
    )
    cur_date = start_dt.astimezone(IST).date()
    end_date = end_dt.astimezone(IST).date()
    total_seconds = 0.0
    while cur_date <= end_date:
        if cal.is_trading_day(cur_date):
            _, sess_open_utc = cutoffs.ist_to_utc(cur_date, TRADING_OPEN_TIME_IST)
            _, sess_close_utc = cutoffs.ist_to_utc(cur_date, TRADING_CLOSE_TIME_IST)
            ov_start = max(start_dt, sess_open_utc)
            ov_end = min(end_dt, sess_close_utc)
            if ov_end > ov_start:
                total_seconds += (ov_end - ov_start).total_seconds()
        cur_date = date.fromordinal(cur_date.toordinal() + 1)
    return total_seconds / 3600.0


@dataclass(frozen=True)
class AsOfSelectionResult:
    """Strictly causal point-in-time observation slice as of `cutoff_utc`."""

    cutoff_utc: str
    max_age_hours: float
    observations: tuple[SourceObservationRecord, ...]
    latest_by_scope_category: dict[tuple[str, str], SourceObservationRecord]
    conflicts: tuple[dict[str, Any], ...]
    conflicted_scope_categories: frozenset[tuple[str, str]]
    rejected: tuple[dict[str, Any], ...]
    rejection_counts: dict[str, int]
    excluded_future_count: int
    duplicate_count: int
    revision_resolved_count: int
    newest_source_time_utc: str | None
    newest_available_at_utc: str | None
    observation_age_seconds: float | None
    available_age_seconds: float | None
    is_stale: bool | None
    fresh_count: int


@dataclass(frozen=True)
class _ParsedObs:
    record: SourceObservationRecord
    category: str
    source_dt: datetime
    available_dt: datetime
    publication_dt: datetime | None
    collected_dt: datetime | None
    revision_dt: datetime | None
    value: float
    index: int


def _effective_revision_dt(item: _ParsedObs) -> datetime:
    return item.revision_dt or item.available_dt


def _same_observation_content(a: _ParsedObs, b: _ParsedObs) -> bool:
    return (
        math.isclose(a.value, b.value, rel_tol=1e-12, abs_tol=1e-12)
        and a.record.quantity_bid == b.record.quantity_bid
        and a.record.quantity_offered == b.record.quantity_offered
        and a.record.denominator_scope == b.record.denominator_scope
        and a.record.anchor_scope == b.record.anchor_scope
        and a.record.unit == b.record.unit
    )


def _values_conflict(a: SourceObservationRecord, b: SourceObservationRecord) -> bool:
    if a.denominator_scope != b.denominator_scope or a.anchor_scope != b.anchor_scope:
        return True
    if a.value is None or b.value is None:
        return True
    scale = max(1.0, abs(a.value), abs(b.value))
    if not math.isclose(a.value, b.value, rel_tol=1e-6, abs_tol=1e-6 * scale):
        return True
    if a.quantity_bid is not None and b.quantity_bid is not None and a.quantity_bid != b.quantity_bid:
        return True
    if a.quantity_offered is not None and b.quantity_offered is not None and a.quantity_offered != b.quantity_offered:
        return True
    return False


def select_asof_observations(
    observations: Iterable[SourceObservationRecord | Mapping[str, Any]],
    *,
    cutoff_utc: datetime | str,
    max_age_hours: float = 18.0,
    canonical_ipo_id: str | None = None,
    enforce_max_age: bool = False,
) -> AsOfSelectionResult:
    """Select strictly point-in-time observations as of `cutoff_utc`, rejecting future/late/causal violations.

    Distinguishes `source_time_utc`, `publication_time_utc`, `collected_at_utc`, `available_at_utc`,
    `revision_time_utc`, and `cutoff_utc`. Deduplicates identical source instants (across any TZ offsets),
    resolves same-time corrections (`event_kind="correction"`) without leaking future revisions backward,
    and fails closed on conflicting non-correction readings.
    """
    cutoff_dt = ensure_aware_utc(cutoff_utc, name="cutoff_utc")
    assert cutoff_dt is not None
    cutoff_iso = _iso_utc(cutoff_dt)
    assert cutoff_iso is not None

    rejected: list[dict[str, Any]] = []
    rejection_counts: dict[str, int] = {}
    excluded_future_count = 0
    parsed: list[_ParsedObs] = []

    def _reject(obs_id: str, reason: str, *, is_future: bool = False) -> None:
        nonlocal excluded_future_count
        rejected.append({"observation_id": obs_id, "reason": reason})
        rejection_counts[reason] = rejection_counts.get(reason, 0) + 1
        if is_future:
            excluded_future_count += 1

    for idx, raw in enumerate(observations):
        rec = coerce_observation_record(raw)
        if canonical_ipo_id is not None and rec.canonical_ipo_id and rec.canonical_ipo_id != canonical_ipo_id:
            continue
        obs_id = rec.observation_id or f"obs_{idx}"

        src_dt, src_err = _parse_optional_utc(rec.source_time_utc, "source_time_utc")
        avail_dt, avail_err = _parse_optional_utc(rec.available_at_utc, "available_at_utc")
        pub_dt, pub_err = _parse_optional_utc(rec.publication_time_utc, "publication_time_utc")
        col_dt, col_err = _parse_optional_utc(rec.collected_at_utc, "collected_at_utc")
        rev_dt, rev_err = _parse_optional_utc(rec.revision_time_utc, "revision_time_utc")

        if src_err or avail_err or pub_err or col_err or rev_err:
            _reject(obs_id, src_err or avail_err or pub_err or col_err or rev_err or "invalid_timestamp")
            continue
        if src_dt is None:
            _reject(obs_id, "missing_source_time")
            continue
        if avail_dt is None:
            _reject(obs_id, "missing_available_at")
            continue
        if avail_dt > cutoff_dt:
            _reject(obs_id, "late_or_future_available_at", is_future=True)
            continue
        if src_dt > cutoff_dt:
            _reject(obs_id, "future_source_time", is_future=True)
            continue
        if rev_dt is not None and rev_dt > cutoff_dt:
            _reject(obs_id, "future_revision_time", is_future=True)
            continue
        if pub_dt is not None and pub_dt > cutoff_dt:
            _reject(obs_id, "future_publication_time", is_future=True)
            continue
        if col_dt is not None and col_dt > cutoff_dt:
            _reject(obs_id, "future_collected_at", is_future=True)
            continue
        if src_dt > avail_dt:
            _reject(obs_id, "source_after_available", is_future=True)
            continue
        if enforce_max_age and (cutoff_dt - src_dt).total_seconds() > max_age_hours * 3600.0:
            _reject(obs_id, "exceeds_max_age_hours")
            continue

        val = _finite_nonneg_float(rec.value)
        if val is None:
            reason = "missing_value" if rec.value is None else "invalid_value"
            _reject(obs_id, reason)
            continue
        cat = normalize_category(rec.category)
        if not cat or not rec.semantic_scope:
            _reject(obs_id, "missing_category_or_scope")
            continue
        if rec.unit != "x":
            _reject(obs_id, f"unsupported_unit:{rec.unit}")
            continue

        normalized_rec = SourceObservationRecord(
            observation_id=obs_id,
            canonical_ipo_id=rec.canonical_ipo_id,
            provider=rec.provider,
            exchange=rec.exchange,
            semantic_scope=rec.semantic_scope,
            acquisition_mode=rec.acquisition_mode,
            category=cat,
            value=val,
            unit=rec.unit,
            quantity_bid=rec.quantity_bid,
            quantity_offered=rec.quantity_offered,
            denominator_scope=rec.denominator_scope,
            anchor_scope=rec.anchor_scope,
            consolidation_scope=rec.consolidation_scope,
            source_time_utc=_iso_utc(src_dt),
            publication_time_utc=_iso_utc(pub_dt),
            collected_at_utc=_iso_utc(col_dt),
            available_at_utc=_iso_utc(avail_dt),
            revision_time_utc=_iso_utc(rev_dt),
            event_kind=rec.event_kind,
            evidence_class=rec.evidence_class,
            segment=rec.segment,
            provenance=dict(rec.provenance),
        )
        parsed.append(
            _ParsedObs(
                record=normalized_rec,
                category=cat,
                source_dt=src_dt,
                available_dt=avail_dt,
                publication_dt=pub_dt,
                collected_dt=col_dt,
                revision_dt=rev_dt,
                value=val,
                index=idx,
            )
        )

    # Group by (canonical_ipo_id, provider, exchange, semantic_scope, category, source_dt)
    # so timezone offsets representing the exact same UTC instant unify cleanly.
    groups: dict[tuple[str, str, str, str, str, datetime], list[_ParsedObs]] = {}
    for item in parsed:
        key = (
            item.record.canonical_ipo_id,
            item.record.provider,
            item.record.exchange.upper(),
            item.record.semantic_scope,
            item.category,
            item.source_dt,
        )
        groups.setdefault(key, []).append(item)

    duplicate_count = 0
    revision_resolved_count = 0
    conflicts: list[dict[str, Any]] = []
    conflicted_scope_cats: set[tuple[str, str]] = set()
    resolved_items: list[_ParsedObs] = []

    for (_, provider, _, scope, cat, src_dt), grp in sorted(groups.items(), key=lambda kv: (kv[0][5], kv[0][3], kv[0][4], kv[0][1])):
        if len(grp) == 1:
            resolved_items.append(grp[0])
            continue
        first = grp[0]
        if all(_same_observation_content(first, other) for other in grp[1:]):
            # Identical readings at same instant -> deduplicate, keep earliest availability.
            winner = min(grp, key=lambda x: (x.available_dt, x.index))
            duplicate_count += len(grp) - 1
            resolved_items.append(winner)
            continue

        corrections = [x for x in grp if x.record.event_kind == "correction"]
        if not corrections:
            # Multiple differing non-correction readings at the same source instant -> conflict.
            conflicts.append({
                "scope": scope,
                "category": cat,
                "provider": provider,
                "source_time_utc": _iso_utc(src_dt),
                "reason": "conflicting_same_time_observations",
                "observation_ids": [x.record.observation_id for x in grp],
            })
            conflicted_scope_cats.add((scope, cat))
            continue

        # Choose latest correction revision with revision_time_utc <= cutoff_utc;
        # detect if two corrections share the exact same revision clock with differing values.
        ranked = sorted(
            corrections,
            key=lambda x: (
                _effective_revision_dt(x),
                x.available_dt,
                _EVENT_PRIORITY.get(x.record.event_kind, 0),
                x.index,
            ),
        )
        top = ranked[-1]
        tied_top = [
            x for x in ranked[:-1]
            if _effective_revision_dt(x) == _effective_revision_dt(top)
            and x.available_dt == top.available_dt
            and not _same_observation_content(x, top)
        ]
        if tied_top:
            conflicts.append({
                "scope": scope,
                "category": cat,
                "provider": provider,
                "source_time_utc": _iso_utc(src_dt),
                "reason": "conflicting_same_revision_corrections",
                "observation_ids": [x.record.observation_id for x in [*tied_top, top]],
            })
            conflicted_scope_cats.add((scope, cat))
            continue

        revision_resolved_count += 1
        resolved_items.append(top)

    # Check cross-provider conflicts within the same (semantic_scope, category, source_dt)
    by_scope_cat_time: dict[tuple[str, str, datetime], list[_ParsedObs]] = {}
    for item in resolved_items:
        by_scope_cat_time.setdefault((item.record.semantic_scope, item.category, item.source_dt), []).append(item)

    clean_items: list[_ParsedObs] = []
    for (scope, cat, src_dt), grp in sorted(by_scope_cat_time.items(), key=lambda kv: (kv[0][2], kv[0][0], kv[0][1])):
        if (scope, cat) in conflicted_scope_cats:
            continue
        if len(grp) > 1:
            base_rec = grp[0].record
            if any(_values_conflict(base_rec, other.record) for other in grp[1:]):
                conflicts.append({
                    "scope": scope,
                    "category": cat,
                    "providers": sorted({x.record.provider for x in grp}),
                    "source_time_utc": _iso_utc(src_dt),
                    "reason": "conflicting_cross_provider_observations",
                    "observation_ids": [x.record.observation_id for x in grp],
                })
                conflicted_scope_cats.add((scope, cat))
                continue
            duplicate_count += len(grp) - 1
            clean_items.append(min(grp, key=lambda x: (x.available_dt, x.index)))
        else:
            clean_items.append(grp[0])

    # Remove any series points belonging to a conflicted (scope, cat) so we fail closed.
    final_items = [x for x in clean_items if (x.record.semantic_scope, x.category) not in conflicted_scope_cats]
    final_items.sort(key=lambda x: (x.source_dt, x.available_dt, x.record.semantic_scope, x.category, x.index))

    # Also detect cross-provider disagreement on latest reading for the same (scope, category)
    latest_by_scope_cat: dict[tuple[str, str], SourceObservationRecord] = {}
    latest_dt_by_scope_cat: dict[tuple[str, str], datetime] = {}
    for item in final_items:
        key = (item.record.semantic_scope, item.category)
        latest_by_scope_cat[key] = item.record
        latest_dt_by_scope_cat[key] = item.source_dt

    newest_src_dt = max((x.source_dt for x in final_items), default=None)
    newest_avail_dt = max((x.available_dt for x in final_items), default=None)
    obs_age_sec = (cutoff_dt - newest_src_dt).total_seconds() if newest_src_dt is not None else None
    avail_age_sec = (cutoff_dt - newest_avail_dt).total_seconds() if newest_avail_dt is not None else None
    is_stale = (obs_age_sec > max_age_hours * 3600.0) if obs_age_sec is not None else None
    fresh_count = sum(
        1 for x in final_items if (cutoff_dt - x.source_dt).total_seconds() <= max_age_hours * 3600.0
    )

    return AsOfSelectionResult(
        cutoff_utc=cutoff_iso,
        max_age_hours=float(max_age_hours),
        observations=tuple(x.record for x in final_items),
        latest_by_scope_category=latest_by_scope_cat,
        conflicts=tuple(conflicts),
        conflicted_scope_categories=frozenset(conflicted_scope_cats),
        rejected=tuple(rejected),
        rejection_counts=rejection_counts,
        excluded_future_count=excluded_future_count,
        duplicate_count=duplicate_count,
        revision_resolved_count=revision_resolved_count,
        newest_source_time_utc=_iso_utc(newest_src_dt),
        newest_available_at_utc=_iso_utc(newest_avail_dt),
        observation_age_seconds=obs_age_sec,
        available_age_seconds=avail_age_sec,
        is_stale=is_stale,
        fresh_count=fresh_count,
    )


@dataclass(frozen=True)
class ConsolidationResult:
    """Result of verified NSE + BSE exchange consolidation (never adds raw multiples)."""

    consolidated: SourceObservationRecord | None
    eligible: bool
    missing_reason: str | None = None
    denominator_semantics: str | None = None
    time_diff_minutes: float | None = None
    details: dict[str, Any] = field(default_factory=dict)


def _classify_denominator_scope(scope: str) -> str | None:
    low = str(scope or "").strip().lower()
    if low in _UNRESOLVED_DENOM_SCOPES:
        return None
    if low in _SAME_ISSUE_DENOM_ALIASES:
        return "same_issue"
    if low in _DISJOINT_RESERVE_DENOM_ALIASES:
        return "disjoint_reserve"
    return None


def consolidate_exchange_observations(
    nse_obs: SourceObservationRecord | Mapping[str, Any] | None,
    bse_obs: SourceObservationRecord | Mapping[str, Any] | None,
    *,
    identity: CanonicalIPOIdentity | None = None,
    identity_verified: bool | None = None,
    max_time_diff_minutes: float = 30.0,
    non_overlapping_bid_pools: bool = False,
    consolidation_verified: bool = False,
    denominator_semantics: str | None = None,
) -> ConsolidationResult:
    """Safely consolidate exchange-native NSE and BSE observations from quantities, never raw multiples.

    Distinguishes `same_issue` (shared tranche denominator) vs `disjoint_reserve` (separate NSE/BSE pools).
    Returns `consolidated=None` with an explicit `missing_reason` if any verification condition fails.
    """
    if nse_obs is None or bse_obs is None:
        return ConsolidationResult(consolidated=None, eligible=False, missing_reason="missing_exchange_observation")

    nse = coerce_observation_record(nse_obs)
    bse = coerce_observation_record(bse_obs)

    if identity is not None:
        if identity.resolution_state != "verified":
            return ConsolidationResult(consolidated=None, eligible=False, missing_reason="identity_not_verified")
        if (nse.canonical_ipo_id and nse.canonical_ipo_id != identity.canonical_ipo_id) or (
            bse.canonical_ipo_id and bse.canonical_ipo_id != identity.canonical_ipo_id
        ):
            return ConsolidationResult(consolidated=None, eligible=False, missing_reason="identity_mismatch")
    elif not identity_verified:
        return ConsolidationResult(consolidated=None, eligible=False, missing_reason="identity_not_verified")
    elif not nse.canonical_ipo_id or nse.canonical_ipo_id != bse.canonical_ipo_id:
        return ConsolidationResult(consolidated=None, eligible=False, missing_reason="identity_mismatch")

    if not consolidation_verified:
        return ConsolidationResult(consolidated=None, eligible=False, missing_reason="consolidation_not_verified")

    if not non_overlapping_bid_pools:
        return ConsolidationResult(consolidated=None, eligible=False, missing_reason="non_overlapping_bid_pools_unverified")

    if nse.semantic_scope != "nse_single_exchange" or bse.semantic_scope != "bse_exchange_only":
        return ConsolidationResult(consolidated=None, eligible=False, missing_reason="incompatible_semantic_scopes")
    if nse.exchange.strip().upper() != "NSE" or bse.exchange.strip().upper() != "BSE":
        return ConsolidationResult(consolidated=None, eligible=False, missing_reason="exchange_mismatch")

    nse_cat = normalize_category(nse.category)
    bse_cat = normalize_category(bse.category)
    if not nse_cat or nse_cat != bse_cat:
        return ConsolidationResult(consolidated=None, eligible=False, missing_reason="category_mismatch")

    nse_src, nse_src_err = _parse_optional_utc(nse.source_time_utc, "source_time_utc")
    bse_src, bse_src_err = _parse_optional_utc(bse.source_time_utc, "source_time_utc")
    nse_avail, nse_avail_err = _parse_optional_utc(nse.available_at_utc, "available_at_utc")
    bse_avail, bse_avail_err = _parse_optional_utc(bse.available_at_utc, "available_at_utc")
    if nse_src is None or bse_src is None or nse_avail is None or bse_avail is None or nse_src_err or bse_src_err or nse_avail_err or bse_avail_err:
        return ConsolidationResult(consolidated=None, eligible=False, missing_reason="missing_or_invalid_timestamp")
    if nse_src > nse_avail or bse_src > bse_avail:
        return ConsolidationResult(consolidated=None, eligible=False, missing_reason="source_after_available")

    diff_minutes = abs((nse_src - bse_src).total_seconds()) / 60.0
    if diff_minutes > max_time_diff_minutes:
        return ConsolidationResult(
            consolidated=None,
            eligible=False,
            missing_reason="time_diff_exceeds_limit",
            time_diff_minutes=diff_minutes,
        )

    if nse.quantity_offered is None or nse.quantity_offered <= 0 or bse.quantity_offered is None or bse.quantity_offered <= 0:
        return ConsolidationResult(
            consolidated=None,
            eligible=False,
            missing_reason="missing_denominator",
            time_diff_minutes=diff_minutes,
        )
    if nse.quantity_bid is None or nse.quantity_bid < 0 or bse.quantity_bid is None or bse.quantity_bid < 0:
        return ConsolidationResult(
            consolidated=None,
            eligible=False,
            missing_reason="missing_bid_quantity",
            time_diff_minutes=diff_minutes,
        )

    nse_anchor = str(nse.anchor_scope or "").strip().lower()
    bse_anchor = str(bse.anchor_scope or "").strip().lower()
    if not nse_anchor or nse_anchor == "unknown" or not bse_anchor or bse_anchor == "unknown" or nse_anchor != bse_anchor:
        return ConsolidationResult(
            consolidated=None,
            eligible=False,
            missing_reason="inconsistent_or_unknown_anchor_scope",
            time_diff_minutes=diff_minutes,
        )

    nse_denom_cls = _classify_denominator_scope(nse.denominator_scope)
    bse_denom_cls = _classify_denominator_scope(bse.denominator_scope)
    if nse_denom_cls is None or bse_denom_cls is None:
        return ConsolidationResult(
            consolidated=None,
            eligible=False,
            missing_reason="unknown_denominator_semantics",
            time_diff_minutes=diff_minutes,
        )
    if nse_denom_cls != bse_denom_cls:
        return ConsolidationResult(
            consolidated=None,
            eligible=False,
            missing_reason="different_denominator_semantics",
            time_diff_minutes=diff_minutes,
        )
    if denominator_semantics is not None:
        req_cls = _classify_denominator_scope(denominator_semantics)
        if req_cls != nse_denom_cls:
            return ConsolidationResult(
                consolidated=None,
                eligible=False,
                missing_reason="denominator_semantics_mismatch",
                time_diff_minutes=diff_minutes,
            )

    # Check individual value consistency with quantities when values are supplied.
    for tag, rec in (("nse", nse), ("bse", bse)):
        if rec.value is not None:
            implied = rec.quantity_bid / rec.quantity_offered  # type: ignore[operator]
            if not math.isclose(float(rec.value), implied, rel_tol=0.01, abs_tol=0.01):
                return ConsolidationResult(
                    consolidated=None,
                    eligible=False,
                    missing_reason=f"{tag}_quantity_multiple_mismatch",
                    time_diff_minutes=diff_minutes,
                )

    total_bid = int(nse.quantity_bid) + int(bse.quantity_bid)
    if nse_denom_cls == "same_issue":
        if nse.quantity_offered != bse.quantity_offered:
            return ConsolidationResult(
                consolidated=None,
                eligible=False,
                missing_reason="same_issue_denominator_mismatch",
                denominator_semantics=nse_denom_cls,
                time_diff_minutes=diff_minutes,
            )
        total_offered = int(nse.quantity_offered)
    else:
        total_offered = int(nse.quantity_offered) + int(bse.quantity_offered)

    consolidated_value = total_bid / total_offered
    cons_src = max(nse_src, bse_src)
    cons_avail = max(nse_avail, bse_avail)
    canon_id = identity.canonical_ipo_id if identity is not None else nse.canonical_ipo_id

    consolidated_rec = SourceObservationRecord(
        observation_id=f"cons:{canon_id}:{nse_cat}:{_iso_utc(cons_src)}",
        canonical_ipo_id=canon_id,
        provider="consolidated_exchange",
        exchange="NSE+BSE",
        semantic_scope="consolidated",
        acquisition_mode="verified_exchange_consolidation",
        category=nse_cat,
        value=consolidated_value,
        unit="x",
        quantity_bid=total_bid,
        quantity_offered=total_offered,
        denominator_scope=nse_denom_cls,
        anchor_scope=nse_anchor,
        consolidation_scope="consolidated",
        source_time_utc=_iso_utc(cons_src),
        publication_time_utc=None,
        collected_at_utc=None,
        available_at_utc=_iso_utc(cons_avail),
        revision_time_utc=None,
        event_kind="observation",
        evidence_class="verified_consolidated_timestamped",
        segment=nse.segment or bse.segment,
        provenance={
            "input_observation_ids": [nse.observation_id, bse.observation_id],
            "nse_value": nse.value,
            "bse_value": bse.value,
            "nse_quantity_bid": nse.quantity_bid,
            "nse_quantity_offered": nse.quantity_offered,
            "bse_quantity_bid": bse.quantity_bid,
            "bse_quantity_offered": bse.quantity_offered,
            "denominator_semantics": nse_denom_cls,
            "time_diff_minutes": diff_minutes,
        },
    )
    return ConsolidationResult(
        consolidated=consolidated_rec,
        eligible=True,
        missing_reason=None,
        denominator_semantics=nse_denom_cls,
        time_diff_minutes=diff_minutes,
        details=dict(consolidated_rec.provenance),
    )


def consolidate_exchange_series(
    observations: Sequence[SourceObservationRecord | Mapping[str, Any]],
    *,
    identity: CanonicalIPOIdentity | None = None,
    identity_verified: bool | None = None,
    max_time_diff_minutes: float = 30.0,
    non_overlapping_bid_pools: bool = False,
    consolidation_verified: bool = False,
    denominator_semantics: str | None = None,
) -> tuple[list[SourceObservationRecord], list[ConsolidationResult]]:
    """Pair chronological NSE and BSE observations per category within `max_time_diff_minutes`."""
    coerced = [coerce_observation_record(r) for r in observations]
    nse_by_cat: dict[str, list[SourceObservationRecord]] = {}
    bse_by_cat: dict[str, list[SourceObservationRecord]] = {}
    for rec in coerced:
        cat = normalize_category(rec.category)
        if rec.semantic_scope == "nse_single_exchange" and rec.exchange.strip().upper() == "NSE":
            nse_by_cat.setdefault(cat, []).append(rec)
        elif rec.semantic_scope == "bse_exchange_only" and rec.exchange.strip().upper() == "BSE":
            bse_by_cat.setdefault(cat, []).append(rec)

    consolidated_records: list[SourceObservationRecord] = []
    results: list[ConsolidationResult] = []
    for cat in sorted(set(nse_by_cat) & set(bse_by_cat)):
        n_list = sorted(nse_by_cat[cat], key=lambda r: r.source_time_utc or "")
        b_list = sorted(bse_by_cat[cat], key=lambda r: r.source_time_utc or "")
        used_b: set[int] = set()
        for n_rec in n_list:
            n_src, _ = _parse_optional_utc(n_rec.source_time_utc, "source_time_utc")
            if n_src is None:
                continue
            best_idx: int | None = None
            best_diff = float("inf")
            for bi, b_rec in enumerate(b_list):
                if bi in used_b:
                    continue
                b_src, _ = _parse_optional_utc(b_rec.source_time_utc, "source_time_utc")
                if b_src is None:
                    continue
                diff = abs((n_src - b_src).total_seconds()) / 60.0
                if diff < best_diff:
                    best_diff = diff
                    best_idx = bi
            if best_idx is None:
                continue
            res = consolidate_exchange_observations(
                n_rec,
                b_list[best_idx],
                identity=identity,
                identity_verified=identity_verified,
                max_time_diff_minutes=max_time_diff_minutes,
                non_overlapping_bid_pools=non_overlapping_bid_pools,
                consolidation_verified=consolidation_verified,
                denominator_semantics=denominator_semantics,
            )
            results.append(res)
            if res.eligible and res.consolidated is not None:
                used_b.add(best_idx)
                consolidated_records.append(res.consolidated)
    return consolidated_records, results


@dataclass(frozen=True)
class SubscriptionFeatureBundle:
    """Point-in-time subscription features + full `FeatureProvenance` lineage for one IPO window."""

    canonical_ipo_id: str
    window: str
    cutoff_utc: str
    features: dict[str, float | int | bool | str | None]
    provenance: dict[str, FeatureProvenance]
    selection: AsOfSelectionResult
    trajectory_scope: str | None
    missing_reasons: dict[str, str]


def _make_prov(
    feature_name: str,
    value: float | int | bool | str | None,
    *,
    obs_list: Sequence[SourceObservationRecord] = (),
    exchange_scope: str = "",
    cutoff_utc: str,
    formula: str,
    missing_reason: str | None = None,
) -> FeatureProvenance:
    eligible = value is not None and missing_reason is None
    ids = tuple(dict.fromkeys(r.observation_id for r in obs_list if r.observation_id))
    providers = ",".join(sorted({r.provider for r in obs_list if r.provider}))
    avail_dts = [
        dt for dt in (_parse_optional_utc(r.available_at_utc, "available_at_utc")[0] for r in obs_list)
        if dt is not None
    ]
    first_avail = _iso_utc(max(avail_dts)) if avail_dts else None
    return FeatureProvenance(
        feature_name=feature_name,
        value=value,
        input_observation_ids=ids,
        provider=providers,
        exchange_scope=exchange_scope,
        calculation_version=CODE_VERSION,
        cutoff_utc=cutoff_utc,
        first_available_utc=first_avail,
        formula=formula,
        missing_reason=missing_reason if not eligible else None,
        eligible=eligible,
    )


def _select_trajectory_scope(
    selection: AsOfSelectionResult,
    *,
    preferred_scope: str | None,
) -> tuple[str | None, str | None]:
    if preferred_scope is not None:
        return preferred_scope, None
    present_scopes = {
        rec.semantic_scope for rec in selection.observations
    }
    if "consolidated" in present_scopes:
        return "consolidated", None
    if len(present_scopes) == 1:
        return next(iter(present_scopes)), None
    if not present_scopes:
        return None, "no_valid_observations_asof_cutoff"
    return None, "multiple_unconsolidated_scopes"


def compute_subscription_features(
    observations: Iterable[SourceObservationRecord | Mapping[str, Any]],
    *,
    cutoff_utc: datetime | str,
    canonical_ipo_id: str,
    window: str = "close",
    open_date: object = None,
    close_date: object = None,
    listing_date: object = None,
    holidays: Collection[date | str] = (),
    special_trading_days: Collection[date | str] = (),
    max_age_hours: float = 18.0,
    preferred_scope: str | None = None,
    enforce_max_age: bool = False,
) -> SubscriptionFeatureBundle:
    """Derive point-in-time exchange-scoped, freshness, trajectory, and composition features with provenance."""
    cutoff_dt = ensure_aware_utc(cutoff_utc, name="cutoff_utc")
    assert cutoff_dt is not None
    cutoff_iso = _iso_utc(cutoff_dt)
    assert cutoff_iso is not None

    holiday_set = _coerce_date_collection(holidays)
    special_set = _coerce_date_collection(special_trading_days)
    selection = select_asof_observations(
        observations,
        cutoff_utc=cutoff_dt,
        max_age_hours=max_age_hours,
        canonical_ipo_id=canonical_ipo_id,
        enforce_max_age=enforce_max_age,
    )

    features: dict[str, float | int | bool | str | None] = {}
    provenance: dict[str, FeatureProvenance] = {}
    missing_reasons: dict[str, str] = {}

    def _record(
        name: str,
        val: float | int | bool | str | None,
        *,
        obs_list: Sequence[SourceObservationRecord] = (),
        scope: str = "",
        formula: str,
        missing_reason: str | None = None,
    ) -> None:
        features[name] = val
        prov = _make_prov(
            name,
            val,
            obs_list=obs_list,
            exchange_scope=scope,
            cutoff_utc=cutoff_iso,
            formula=formula,
            missing_reason=missing_reason,
        )
        provenance[name] = prov
        if prov.missing_reason is not None:
            missing_reasons[name] = prov.missing_reason

    # 1. Exchange-scoped category levels (`sub_<scope>_<cat>`)
    for scope in SEMANTIC_SCOPES:
        scope_obs = [r for r in selection.observations if r.semantic_scope == scope]
        for cat in CORE_CATEGORIES:
            fname = f"sub_{scope}_{cat}"
            if (scope, cat) in selection.conflicted_scope_categories:
                _record(fname, None, scope=scope, formula="latest valid PIT observation value", missing_reason="conflicting_observations")
                continue
            rec = selection.latest_by_scope_category.get((scope, cat))
            if rec is None:
                reason = "excluded_future_or_late" if selection.excluded_future_count > 0 else "missing_category_observation"
                _record(fname, None, scope=scope, formula="latest valid PIT observation value", missing_reason=reason)
            else:
                _record(fname, float(rec.value), obs_list=[rec], scope=scope, formula="latest valid PIT observation value")

        # Per-scope freshness & coverage
        _record(
            f"obs_valid_count_{scope}",
            len(scope_obs),
            obs_list=scope_obs,
            scope=scope,
            formula=f"count of valid deduplicated PIT observations in scope={scope}",
        )
        scope_newest = max(
            (dt for dt in (_parse_optional_utc(r.source_time_utc, "source_time_utc")[0] for r in scope_obs) if dt is not None),
            default=None,
        )
        scope_age = (cutoff_dt - scope_newest).total_seconds() if scope_newest is not None else None
        _record(
            f"obs_age_seconds_{scope}",
            scope_age,
            obs_list=scope_obs,
            scope=scope,
            formula="(cutoff_utc - max(source_time_utc)) in seconds",
            missing_reason=None if scope_age is not None else "no_valid_observations",
        )
        scope_cov_cats = {normalize_category(r.category) for r in scope_obs} & set(COVERAGE_CATEGORIES)
        _record(
            f"obs_category_coverage_ratio_{scope}",
            len(scope_cov_cats) / float(len(COVERAGE_CATEGORIES)),
            obs_list=scope_obs,
            scope=scope,
            formula="|observed core categories & {qib,nii,retail,total}| / 4",
        )

    # 2. Overall observation density, freshness & remaining schedule time
    all_obs = selection.observations
    _record(
        "obs_valid_count",
        len(all_obs),
        obs_list=all_obs,
        scope="all_valid",
        formula="count of deduplicated/revision-resolved valid PIT observations <= cutoff_utc",
    )
    _record(
        "obs_excluded_future_count",
        selection.excluded_future_count,
        scope="all_valid",
        formula="count of observations excluded due to future/late clocks or source_time > available_at",
    )
    _record(
        "obs_distinct_timestamps",
        len({r.source_time_utc for r in all_obs if r.source_time_utc is not None}),
        obs_list=all_obs,
        scope="all_valid",
        formula="count of distinct source_time_utc instants among valid PIT observations",
    )
    _record(
        "obs_age_seconds",
        selection.observation_age_seconds,
        obs_list=all_obs,
        scope="all_valid",
        formula="(cutoff_utc - newest_source_time_utc).total_seconds()",
        missing_reason=None if selection.observation_age_seconds is not None else "no_valid_observations",
    )
    _record(
        "obs_available_age_seconds",
        selection.available_age_seconds,
        obs_list=all_obs,
        scope="all_valid",
        formula="(cutoff_utc - newest_available_at_utc).total_seconds()",
        missing_reason=None if selection.available_age_seconds is not None else "no_valid_observations",
    )
    _record(
        "obs_is_stale",
        selection.is_stale,
        obs_list=all_obs,
        scope="all_valid",
        formula=f"obs_age_seconds > {max_age_hours} * 3600",
        missing_reason=None if selection.is_stale is not None else "no_valid_observations",
    )
    _record(
        "obs_fresh_count",
        selection.fresh_count,
        obs_list=all_obs,
        scope="all_valid",
        formula=f"count of valid observations with age <= {max_age_hours} hours",
    )
    cov_cats = {normalize_category(r.category) for r in all_obs} & set(COVERAGE_CATEGORIES)
    _record(
        "obs_category_coverage_ratio",
        len(cov_cats) / float(len(COVERAGE_CATEGORIES)),
        obs_list=all_obs,
        scope="all_valid",
        formula="|observed categories & {qib,nii,retail,total}| / 4 across valid observations",
    )

    # Schedule-based elapsed & remaining trading hours
    windows = resolve_prediction_windows(
        open_date,
        close_date,
        listing_date,
        canonical_ipo_id=canonical_ipo_id,
        holidays=holiday_set,
        special_trading_days=special_set,
    )
    od_parsed = cutoffs.coerce_date(open_date)
    cd_parsed = cutoffs.coerce_date(close_date)
    schedule: tuple[date, ...] = ()
    if od_parsed is not None and cd_parsed is not None and cd_parsed >= od_parsed:
        schedule = cutoffs.trading_days_between(
            od_parsed, cd_parsed, holidays=holiday_set, special_trading_days=special_set
        )

    close_win = windows["close"]
    if close_win.available and close_win.cutoff_utc is not None:
        close_dt = ensure_aware_utc(close_win.cutoff_utc, name="close_cutoff_utc")
        assert close_dt is not None
        rem_cal = max(0.0, (close_dt - cutoff_dt).total_seconds() / 3600.0)
        rem_tr = trading_hours_between(
            cutoff_dt, close_dt, holidays=holiday_set, special_trading_days=special_set
        )
        _record(
            "remaining_calendar_hours_until_close",
            rem_cal,
            scope="schedule",
            formula="max(0, (close_cutoff_utc - cutoff_utc) / 3600)",
        )
        _record(
            "remaining_trading_hours_until_close",
            rem_tr,
            scope="schedule",
            formula="trading_hours_between(cutoff_utc, close_cutoff_utc, 10:00-17:00 IST)",
        )
    else:
        _record(
            "remaining_calendar_hours_until_close",
            None,
            scope="schedule",
            formula="max(0, (close_cutoff_utc - cutoff_utc) / 3600)",
            missing_reason="missing_close_schedule",
        )
        _record(
            "remaining_trading_hours_until_close",
            None,
            scope="schedule",
            formula="trading_hours_between(cutoff_utc, close_cutoff_utc, 10:00-17:00 IST)",
            missing_reason="missing_close_schedule",
        )

    if schedule:
        _, open_start_utc = cutoffs.ist_to_utc(schedule[0], TRADING_OPEN_TIME_IST)
        elapsed_tr = trading_hours_between(
            open_start_utc, cutoff_dt, holidays=holiday_set, special_trading_days=special_set
        )
        if elapsed_tr > 0.0:
            _record(
                "obs_density_per_trading_hour",
                len(all_obs) / elapsed_tr,
                obs_list=all_obs,
                scope="all_valid",
                formula="obs_valid_count / elapsed_trading_hours_since_open",
            )
        else:
            _record(
                "obs_density_per_trading_hour",
                None,
                obs_list=all_obs,
                scope="all_valid",
                formula="obs_valid_count / elapsed_trading_hours_since_open",
                missing_reason="no_elapsed_trading_hours",
            )
    else:
        _record(
            "obs_density_per_trading_hour",
            None,
            obs_list=all_obs,
            scope="all_valid",
            formula="obs_valid_count / elapsed_trading_hours_since_open",
            missing_reason="missing_issue_schedule",
        )

    # 3. Scope-consistent trajectory features (never mixing exchange scopes!)
    traj_scope, scope_err = _select_trajectory_scope(selection, preferred_scope=preferred_scope)
    closing_day = schedule[-1] if schedule else cd_parsed

    for cat in TRAJECTORY_CATEGORIES:
        delta_name = f"delta_sub_{cat}"
        qty_chg_name = f"bid_qty_change_{cat}"
        vel_name = f"velocity_per_trading_hour_{cat}"
        acc_name = f"accel_per_trading_hour2_{cat}"
        d1_name = f"d1_sub_{cat}"
        d12_name = f"d1_to_d2_change_{cat}"
        close_day_name = f"closing_day_change_{cat}"
        final_hr_name = f"final_hour_change_{cat}"

        if traj_scope is None:
            reason = scope_err or "unavailable_trajectory_scope"
            for fn, form in (
                (delta_name, "obs[-1].value - obs[-2].value"),
                (qty_chg_name, "obs[-1].quantity_bid - obs[-2].quantity_bid"),
                (vel_name, "(obs[-1].value - obs[-2].value) / trading_hours(t[-2], t[-1])"),
                (acc_name, "(v2 - v1) / (0.5 * (dt1 + dt2))"),
                (d1_name, "latest Day-1 observation value"),
                (d12_name, "d2_sub - d1_sub"),
                (close_day_name, "closing-day subscription change"),
                (final_hr_name, "final bidding hour subscription change"),
            ):
                _record(fn, None, scope=preferred_scope or "", formula=form, missing_reason=reason)
            continue

        if (traj_scope, cat) in selection.conflicted_scope_categories:
            for fn, form in (
                (delta_name, "obs[-1].value - obs[-2].value"),
                (qty_chg_name, "obs[-1].quantity_bid - obs[-2].quantity_bid"),
                (vel_name, "(obs[-1].value - obs[-2].value) / trading_hours(t[-2], t[-1])"),
                (acc_name, "(v2 - v1) / (0.5 * (dt1 + dt2))"),
                (d1_name, "latest Day-1 observation value"),
                (d12_name, "d2_sub - d1_sub"),
                (close_day_name, "closing-day subscription change"),
                (final_hr_name, "final bidding hour subscription change"),
            ):
                _record(fn, None, scope=traj_scope, formula=form, missing_reason="conflicting_observations")
            continue

        series = [
            r for r in selection.observations
            if r.semantic_scope == traj_scope and normalize_category(r.category) == cat
        ]
        series_dts = [ensure_aware_utc(r.source_time_utc, name="source_time_utc") for r in series]
        # `select_asof_observations` already sorts & deduplicates per instant, so timestamps strictly increase.

        # delta_sub, bid_qty_change, velocity_per_trading_hour (>= 2 obs)
        if len(series) < 2:
            _record(delta_name, None, obs_list=series, scope=traj_scope, formula="obs[-1].value - obs[-2].value", missing_reason="insufficient_observations_lt_2")
            _record(qty_chg_name, None, obs_list=series, scope=traj_scope, formula="obs[-1].quantity_bid - obs[-2].quantity_bid", missing_reason="insufficient_observations_lt_2")
            _record(vel_name, None, obs_list=series, scope=traj_scope, formula="(obs[-1].value - obs[-2].value) / trading_hours(t[-2], t[-1])", missing_reason="insufficient_observations_lt_2")
        else:
            prev_r, last_r = series[-2], series[-1]
            prev_dt, last_dt = series_dts[-2], series_dts[-1]
            assert prev_dt is not None and last_dt is not None
            _record(
                delta_name,
                float(last_r.value) - float(prev_r.value),  # type: ignore[arg-type]
                obs_list=[prev_r, last_r],
                scope=traj_scope,
                formula="obs[-1].value - obs[-2].value (allows decreases on withdrawals/revisions)",
            )
            if (
                prev_r.quantity_bid is not None
                and last_r.quantity_bid is not None
                and prev_r.denominator_scope == last_r.denominator_scope
            ):
                _record(
                    qty_chg_name,
                    int(last_r.quantity_bid) - int(prev_r.quantity_bid),
                    obs_list=[prev_r, last_r],
                    scope=traj_scope,
                    formula="obs[-1].quantity_bid - obs[-2].quantity_bid",
                )
            else:
                q_reason = (
                    "denominator_scope_mismatch"
                    if (prev_r.quantity_bid is not None and last_r.quantity_bid is not None)
                    else "missing_bid_quantity"
                )
                _record(
                    qty_chg_name,
                    None,
                    obs_list=[prev_r, last_r],
                    scope=traj_scope,
                    formula="obs[-1].quantity_bid - obs[-2].quantity_bid",
                    missing_reason=q_reason,
                )

            dt_last = trading_hours_between(prev_dt, last_dt, holidays=holiday_set, special_trading_days=special_set)
            if dt_last > 0.0:
                _record(
                    vel_name,
                    (float(last_r.value) - float(prev_r.value)) / dt_last,  # type: ignore[arg-type]
                    obs_list=[prev_r, last_r],
                    scope=traj_scope,
                    formula="(obs[-1].value - obs[-2].value) / trading_hours(t[-2], t[-1])",
                )
            else:
                _record(
                    vel_name,
                    None,
                    obs_list=[prev_r, last_r],
                    scope=traj_scope,
                    formula="(obs[-1].value - obs[-2].value) / trading_hours(t[-2], t[-1])",
                    missing_reason="zero_trading_hour_interval",
                )

        # accel_per_trading_hour2: requires >= 3 distinct timestamped observations spanning >= 2 non-zero intervals
        if len(series) < 3:
            _record(
                acc_name,
                None,
                obs_list=series,
                scope=traj_scope,
                formula="(v2 - v1) / (0.5 * (dt1 + dt2))",
                missing_reason="insufficient_observations_lt_3",
            )
        else:
            r0, r1, r2 = series[-3], series[-2], series[-1]
            t0, t1, t2 = series_dts[-3], series_dts[-2], series_dts[-1]
            assert t0 is not None and t1 is not None and t2 is not None
            dt1 = trading_hours_between(t0, t1, holidays=holiday_set, special_trading_days=special_set)
            dt2 = trading_hours_between(t1, t2, holidays=holiday_set, special_trading_days=special_set)
            if dt1 > 0.0 and dt2 > 0.0:
                v1 = (float(r1.value) - float(r0.value)) / dt1  # type: ignore[arg-type]
                v2 = (float(r2.value) - float(r1.value)) / dt2  # type: ignore[arg-type]
                accel = (v2 - v1) / (0.5 * (dt1 + dt2))
                _record(
                    acc_name,
                    accel,
                    obs_list=[r0, r1, r2],
                    scope=traj_scope,
                    formula="(v2 - v1) / (0.5 * (dt1 + dt2)) across >=2 non-zero trading-hour intervals",
                )
            else:
                _record(
                    acc_name,
                    None,
                    obs_list=[r0, r1, r2],
                    scope=traj_scope,
                    formula="(v2 - v1) / (0.5 * (dt1 + dt2))",
                    missing_reason="insufficient_non_zero_trading_hour_intervals",
                )

        # Bidding-day anchored trajectory features
        if not schedule:
            for fn, form in (
                (d1_name, "latest Day-1 observation value"),
                (d12_name, "d2_sub - d1_sub"),
                (close_day_name, "closing-day subscription change"),
                (final_hr_name, "final bidding hour subscription change"),
            ):
                _record(fn, None, obs_list=series, scope=traj_scope, formula=form, missing_reason="missing_issue_schedule")
            continue

        by_day_idx: dict[int, list[tuple[datetime, SourceObservationRecord]]] = {}
        for dt, rec in zip(series_dts, series):
            assert dt is not None
            sdate = dt.astimezone(IST).date()
            if sdate in schedule:
                idx_1based = schedule.index(sdate) + 1
                by_day_idx.setdefault(idx_1based, []).append((dt, rec))

        d1_obs = by_day_idx.get(1, [])
        if d1_obs:
            d1_dt, d1_rec = d1_obs[-1]
            _record(d1_name, float(d1_rec.value), obs_list=[d1_rec], scope=traj_scope, formula="latest valid PIT observation on bidding day 1")  # type: ignore[arg-type]
        else:
            d1_dt, d1_rec = None, None
            _record(d1_name, None, scope=traj_scope, formula="latest valid PIT observation on bidding day 1", missing_reason="missing_day1_observation")

        if len(schedule) < 2:
            _record(d12_name, None, obs_list=d1_obs[-1:] if d1_obs else (), scope=traj_scope, formula="d2_sub - d1_sub", missing_reason="shortened_issue_no_day2")
        else:
            d2_obs = by_day_idx.get(2, [])
            if d1_rec is not None and d2_obs:
                _, d2_rec = d2_obs[-1]
                _record(
                    d12_name,
                    float(d2_rec.value) - float(d1_rec.value),  # type: ignore[arg-type]
                    obs_list=[d1_rec, d2_rec],
                    scope=traj_scope,
                    formula="latest Day-2 value - latest Day-1 value",
                )
            else:
                _record(
                    d12_name,
                    None,
                    obs_list=[x[1] for x in (d1_obs[-1:] + d2_obs[-1:])],
                    scope=traj_scope,
                    formula="latest Day-2 value - latest Day-1 value",
                    missing_reason="missing_day1_or_day2_observation",
                )

        # closing_day_change_<cat>
        assert closing_day is not None
        closing_day_obs = [(dt, r) for dt, r in zip(series_dts, series) if dt is not None and dt.astimezone(IST).date() == closing_day]
        prior_day_obs = [(dt, r) for dt, r in zip(series_dts, series) if dt is not None and dt.astimezone(IST).date() < closing_day]
        if closing_day_obs and prior_day_obs:
            _, p_rec = prior_day_obs[-1]
            _, c_rec = closing_day_obs[-1]
            _record(
                close_day_name,
                float(c_rec.value) - float(p_rec.value),  # type: ignore[arg-type]
                obs_list=[p_rec, c_rec],
                scope=traj_scope,
                formula="latest closing-day value - latest prior-bidding-day value",
            )
        elif len(closing_day_obs) >= 2:
            _, c_first = closing_day_obs[0]
            _, c_last = closing_day_obs[-1]
            _record(
                close_day_name,
                float(c_last.value) - float(c_first.value),  # type: ignore[arg-type]
                obs_list=[c_first, c_last],
                scope=traj_scope,
                formula="latest closing-day value - earliest closing-day value (same-day baseline)",
            )
        else:
            _record(
                close_day_name,
                None,
                obs_list=[r for _, r in closing_day_obs],
                scope=traj_scope,
                formula="closing-day subscription change",
                missing_reason="insufficient_closing_day_observations",
            )

        # final_hour_change_<cat>: change from baseline in (14:30..16:00 IST] to end reading in [16:00..18:00 IST] on closing_day
        _, fh_start_utc = cutoffs.ist_to_utc(closing_day, FINAL_HOUR_START_TIME_IST)
        _, fh_end_utc = cutoffs.ist_to_utc(closing_day, cutoffs.FINAL_CLOSE_TIME_IST)
        end_candidates = [(dt, r) for dt, r in closing_day_obs if fh_start_utc <= dt <= fh_end_utc]
        if end_candidates:
            end_dt, end_rec = end_candidates[-1]
            base_candidates = [
                (dt, r) for dt, r in closing_day_obs
                if dt <= fh_start_utc
                and dt < end_dt
                and 0.0 < trading_hours_between(dt, end_dt, holidays=holiday_set, special_trading_days=special_set) <= 1.5
            ]
            if base_candidates:
                _, base_rec = base_candidates[-1]
                _record(
                    final_hr_name,
                    float(end_rec.value) - float(base_rec.value),  # type: ignore[arg-type]
                    obs_list=[base_rec, end_rec],
                    scope=traj_scope,
                    formula="closing-day final reading [16:00-18:00 IST] - pre-16:00 IST baseline (<=1.5 trading hrs prior)",
                )
            else:
                _record(
                    final_hr_name,
                    None,
                    obs_list=[end_rec],
                    scope=traj_scope,
                    formula="closing-day final-hour change",
                    missing_reason="missing_final_hour_baseline",
                )
        else:
            _record(
                final_hr_name,
                None,
                obs_list=[r for _, r in closing_day_obs],
                scope=traj_scope,
                formula="closing-day final-hour change",
                missing_reason="missing_final_hour_observation",
            )

    # 4. Cross-category composition features within `traj_scope`
    if traj_scope is None:
        reason = scope_err or "unavailable_trajectory_scope"
        _record("qib_retail_ratio", None, scope=preferred_scope or "", formula="sub_qib / sub_retail", missing_reason=reason)
        _record("institutional_share", None, scope=preferred_scope or "", formula="institutional share across {qib,nii,retail}", missing_reason=reason)
        _record("category_hhi", None, scope=preferred_scope or "", formula="sum_c s_c^2 across {qib,nii,retail}", missing_reason=reason)
    else:
        qib_r = None if (traj_scope, "qib") in selection.conflicted_scope_categories else selection.latest_by_scope_category.get((traj_scope, "qib"))
        nii_r = None if (traj_scope, "nii") in selection.conflicted_scope_categories else selection.latest_by_scope_category.get((traj_scope, "nii"))
        ret_r = None if (traj_scope, "retail") in selection.conflicted_scope_categories else selection.latest_by_scope_category.get((traj_scope, "retail"))

        if qib_r is None or ret_r is None:
            _record(
                "qib_retail_ratio",
                None,
                obs_list=[r for r in (qib_r, ret_r) if r is not None],
                scope=traj_scope,
                formula="sub_qib / sub_retail",
                missing_reason="missing_qib_or_retail_observation",
            )
        elif float(ret_r.value) == 0.0:  # type: ignore[arg-type]
            _record(
                "qib_retail_ratio",
                None,
                obs_list=[qib_r, ret_r],
                scope=traj_scope,
                formula="sub_qib / sub_retail",
                missing_reason="zero_retail_denominator",
            )
        else:
            _record(
                "qib_retail_ratio",
                float(qib_r.value) / float(ret_r.value),  # type: ignore[arg-type]
                obs_list=[qib_r, ret_r],
                scope=traj_scope,
                formula="sub_qib / sub_retail",
            )

        if qib_r is None or nii_r is None or ret_r is None:
            comp_obs = [r for r in (qib_r, nii_r, ret_r) if r is not None]
            _record("institutional_share", None, obs_list=comp_obs, scope=traj_scope, formula="institutional share across {qib,nii,retail}", missing_reason="missing_category_for_composition")
            _record("category_hhi", None, obs_list=comp_obs, scope=traj_scope, formula="sum_c s_c^2 across {qib,nii,retail}", missing_reason="missing_category_for_composition")
        else:
            comp_obs = [qib_r, nii_r, ret_r]
            all_qty = all(r.quantity_bid is not None for r in comp_obs)
            if all_qty:
                vals = [float(r.quantity_bid) for r in comp_obs]  # type: ignore[arg-type]
                basis = "quantity_bid_share"
            else:
                vals = [float(r.value) for r in comp_obs]  # type: ignore[arg-type]
                basis = "multiple_intensity_share"
            total_mass = sum(vals)
            if total_mass <= 0.0:
                _record("institutional_share", None, obs_list=comp_obs, scope=traj_scope, formula=basis, missing_reason="zero_total_demand")
                _record("category_hhi", None, obs_list=comp_obs, scope=traj_scope, formula=f"HHI via {basis}", missing_reason="zero_total_demand")
            else:
                shares = [v / total_mass for v in vals]
                _record(
                    "institutional_share",
                    shares[0],
                    obs_list=comp_obs,
                    scope=traj_scope,
                    formula=f"{basis}: qib / (qib + nii + retail)",
                )
                _record(
                    "category_hhi",
                    sum(s * s for s in shares),
                    obs_list=comp_obs,
                    scope=traj_scope,
                    formula=f"sum(s_c^2) across {{qib,nii,retail}} via {basis}",
                )

    return SubscriptionFeatureBundle(
        canonical_ipo_id=canonical_ipo_id,
        window=window,
        cutoff_utc=cutoff_iso,
        features=features,
        provenance=provenance,
        selection=selection,
        trajectory_scope=traj_scope,
        missing_reasons=missing_reasons,
    )
