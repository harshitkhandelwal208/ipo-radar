"""Task 08B.2 — Authorized live provider verification with strict offline boundaries.

Validates NSE and Chittorgarh provider connectivity, response schemas, timestamps,
canonical IPO identity mapping, segment classification, subscription category
semantics, schedule presence, freshness, and rate-limit compliance. Stores an
expiring private verification record under `live-cache/provider_verification.json` (`0600`)
so offline readiness commands inspect verification status with zero network calls.
"""
from __future__ import annotations

import json
import os
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, time as dtime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx

from ipo_radar import config
from ipo_radar.data import context as ctx_mod
from ipo_radar.live import _http, chittorgarh, nse
from ipo_radar.live.collection import LiveCollectionDisabledError
from ipo_radar.model import cutoffs, features as F, scheduler as MS
from ipo_radar.redact import redact_diagnostic, redact_mapping
from ipo_radar.schema import LiveIPO

PROVIDER_VERIFICATION_FILENAME = "provider_verification.json"
DEFAULT_VERIFICATION_TTL_HOURS = 24.0
DEFAULT_STALE_OBSERVATION_SECONDS = 18.0 * 3600.0
ALLOWED_MARKET_SEGMENTS = frozenset({"IN_MAIN", "IN_SME", "OTHER"})
RECOGNIZED_SUB_CATEGORIES = ("sub_total", "sub_qib", "sub_nii", "sub_retail")

PROVIDER_VERIFICATION_STATUSES: tuple[str, ...] = (
    "healthy",
    "healthy_no_active_ipos",
    "incomplete_response",
    "stale_data",
    "unsupported_schema",
    "rate_limited",
    "temporarily_unavailable",
    "not_authorized",
    "verification_pending",
)


def verification_file_path(
    *,
    config_dir: Path | str | None = None,
    live_cache_dir: Path | str | None = None,
) -> Path:
    """Resolve the private `provider_verification.json` location."""
    if live_cache_dir is not None:
        return Path(live_cache_dir) / PROVIDER_VERIFICATION_FILENAME
    if config_dir is not None:
        return Path(config_dir) / "live-cache" / PROVIDER_VERIFICATION_FILENAME
    return config.LIVE_CACHE / PROVIDER_VERIFICATION_FILENAME


def _atomic_write_private_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(path.parent, 0o700)
    except OSError:
        pass
    tmp = path.parent / f".{path.name}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        tmp.write_text(json.dumps(dict(payload), indent=2, sort_keys=True, default=str), encoding="utf-8")
        try:
            os.chmod(tmp, 0o600)
        except OSError:
            pass
        os.replace(tmp, path)
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def _utc_now(clock: Callable[[], datetime] | None = None, now_utc: datetime | None = None) -> datetime:
    if now_utc is not None:
        return cutoffs.normalize_utc(now_utc)
    if clock is not None:
        return cutoffs.normalize_utc(clock())
    return datetime.now(timezone.utc)


def _market_session_summary(now_dt: datetime, calendar: MS.MarketCalendar) -> dict[str, Any]:
    """Summarize IST exchange session phase without relaxing strict staleness gates."""
    day_ctx = MS.evaluate_market_day_context(now_dt, calendar)
    now_ist = now_dt.astimezone(cutoffs.IST)
    t_ist = now_ist.time()
    if day_ctx["is_holiday"]:
        phase = "exchange_holiday"
    elif day_ctx["is_weekend"] and not day_ctx["is_special_trading_day"]:
        phase = "weekend"
    elif t_ist < dtime(10, 0):
        phase = "pre_market"
    elif t_ist < dtime(17, 0):
        phase = "active_bidding"
    else:
        phase = "after_market"
    return {
        **day_ctx,
        "session_phase": phase,
    }


def _inspect_ipo_rows(
    rows: Sequence[LiveIPO],
    *,
    now_dt: datetime,
    stale_threshold_seconds: float,
) -> dict[str, Any]:
    """Validate field completeness, provider observation timestamps, canonical IDs, segments, and freshness.

    Strict timestamp rule: only `Sourced.source_timestamp` (explicit provider observation time) counts
    as observation time. Local `fetched_at` never silently substitutes for missing provider timestamps.
    Closed/listed IPOs are tracked separately so historical close timestamps neither mask stale active
    IPOs nor cause false staleness when zero IPOs are open.
    """
    invalid_ids: list[str] = []
    missing_schedules = 0
    recognized_segments = 0
    sub_categories_seen: set[str] = set()
    zero_sub_count = 0
    missing_sub_count = 0
    missing_timestamp_on_open_count = 0
    categories_missing_timestamp: set[str] = set()
    active_obs_timestamps: list[datetime] = []
    closed_obs_timestamps: list[datetime] = []
    upcoming_obs_timestamps: list[datetime] = []
    active_ipo_freshness: list[dict[str, Any]] = []
    stale_active_ipo_count = 0
    fresh_active_ipo_count = 0
    future_timestamps = 0
    today_ist = now_dt.astimezone(cutoffs.IST).date()
    active_bidding_count = 0
    upcoming_count = 0
    closed_or_listed_count = 0

    for ipo in rows:
        canon = F.canonical_ipo_id(ipo.ipo_id)
        if not canon:
            invalid_ids.append(str(ipo.ipo_id))
        if ipo.market in ("IN_MAIN", "IN_SME"):
            recognized_segments += 1
        is_open = (
            ipo.status == "open"
            or (ipo.open_date is not None and ipo.close_date is not None and ipo.open_date <= today_ist <= ipo.close_date)
            or (bool(ipo.sub) and ipo.listing_date is None and (ipo.close_date is None or ipo.close_date >= today_ist))
        )
        is_upcoming = (not is_open) and (
            ipo.status == "upcoming" or (ipo.open_date is not None and ipo.open_date > today_ist)
        )
        is_closed = (not is_open and not is_upcoming) and (
            ipo.status in ("closed", "listed", "allotment", "listing_today")
            or (ipo.close_date is not None and ipo.close_date < today_ist)
        )
        if is_open:
            active_bidding_count += 1
        elif is_upcoming:
            upcoming_count += 1
        elif is_closed:
            closed_or_listed_count += 1

        if is_open and (ipo.open_date is None or ipo.close_date is None):
            missing_schedules += 1
        has_any_sub = False
        row_source_timestamps: list[datetime] = []
        for k in RECOGNIZED_SUB_CATEGORIES:
            sval = ipo.sub.get(k)
            if sval is not None and sval.value is not None:
                has_any_sub = True
                sub_categories_seen.add(k)
                if float(sval.value) == 0.0:
                    zero_sub_count += 1
                if sval.source_timestamp is not None:
                    ts_dt = cutoffs.normalize_utc(sval.source_timestamp)
                    row_source_timestamps.append(ts_dt)
                    if ts_dt > now_dt + timedelta(minutes=5):
                        future_timestamps += 1
                else:
                    categories_missing_timestamp.add(k)

        if is_open:
            if not has_any_sub:
                missing_sub_count += 1
            elif not row_source_timestamps:
                missing_timestamp_on_open_count += 1

            row_latest = max(row_source_timestamps) if row_source_timestamps else None
            row_age_s = round((now_dt - row_latest).total_seconds(), 2) if row_latest is not None else None
            row_stale = bool(row_age_s is not None and row_age_s > float(stale_threshold_seconds))
            if row_latest is not None:
                active_obs_timestamps.append(row_latest)
                if row_stale:
                    stale_active_ipo_count += 1
                else:
                    fresh_active_ipo_count += 1
            active_ipo_freshness.append({
                "ipo_id": canon or str(ipo.ipo_id),
                "open_date": ipo.open_date.isoformat() if ipo.open_date else None,
                "close_date": ipo.close_date.isoformat() if ipo.close_date else None,
                "latest_observation_utc": row_latest.isoformat() if row_latest else None,
                "latest_observation_ist": row_latest.astimezone(cutoffs.IST).isoformat() if row_latest else None,
                "age_seconds": row_age_s,
                "is_stale": row_stale,
                "missing_subscription": not has_any_sub,
                "missing_source_timestamp": has_any_sub and (row_latest is None),
            })
        elif is_closed:
            closed_obs_timestamps.extend(row_source_timestamps)
        else:
            upcoming_obs_timestamps.extend(row_source_timestamps)

    latest_active_dt = max(active_obs_timestamps) if active_obs_timestamps else None
    oldest_active_dt = min(active_obs_timestamps) if active_obs_timestamps else None
    latest_closed_dt = max(closed_obs_timestamps) if closed_obs_timestamps else None
    all_obs_timestamps = active_obs_timestamps + closed_obs_timestamps + upcoming_obs_timestamps
    latest_any_dt = max(all_obs_timestamps) if all_obs_timestamps else None

    latest_age_s = (
        round((now_dt - latest_active_dt).total_seconds(), 2)
        if latest_active_dt is not None
        else None
    )
    oldest_age_s = (
        round((now_dt - oldest_active_dt).total_seconds(), 2)
        if oldest_active_dt is not None
        else None
    )
    is_stale = stale_active_ipo_count > 0

    return {
        "row_count": len(rows),
        "active_bidding_count": active_bidding_count,
        "upcoming_count": upcoming_count,
        "closed_or_listed_count": closed_or_listed_count,
        "canonical_ids_valid": len(invalid_ids) == 0,
        "invalid_id_count": len(invalid_ids),
        "recognized_segments_count": recognized_segments,
        "missing_schedule_on_open_count": missing_schedules,
        "subscription_categories_seen": sorted(sub_categories_seen),
        "missing_sub_on_open_count": missing_sub_count,
        "missing_timestamp_on_open_count": missing_timestamp_on_open_count,
        "categories_missing_source_timestamp": sorted(categories_missing_timestamp),
        "explicit_zero_sub_count": zero_sub_count,
        "latest_observation_utc": latest_active_dt.isoformat() if latest_active_dt else None,
        "latest_observation_ist": latest_active_dt.astimezone(cutoffs.IST).isoformat() if latest_active_dt else None,
        "latest_observation_age_seconds": latest_age_s,
        "oldest_active_observation_utc": oldest_active_dt.isoformat() if oldest_active_dt else None,
        "oldest_active_observation_ist": oldest_active_dt.astimezone(cutoffs.IST).isoformat() if oldest_active_dt else None,
        "oldest_active_observation_age_seconds": oldest_age_s,
        "latest_closed_observation_utc": latest_closed_dt.isoformat() if latest_closed_dt else None,
        "latest_closed_observation_ist": latest_closed_dt.astimezone(cutoffs.IST).isoformat() if latest_closed_dt else None,
        "latest_any_observation_utc": latest_any_dt.isoformat() if latest_any_dt else None,
        "fresh_active_ipo_count": fresh_active_ipo_count,
        "stale_active_ipo_count": stale_active_ipo_count,
        "active_ipo_freshness": active_ipo_freshness,
        "future_observation_timestamp_count": future_timestamps,
        "is_stale": is_stale,
    }


def _classify_exception(exc: Exception) -> tuple[str, str]:
    """Map HTTP/Source exceptions strictly into the 9-state verification taxonomy."""
    msg = redact_diagnostic(str(exc))
    lower = msg.lower()
    if isinstance(exc, _http.HTTPStatusError):
        code = getattr(exc, "status", getattr(exc, "status_code", None))
        if code in (401, 403):
            return "not_authorized", msg
        if code == 429:
            return "rate_limited", msg
        return "temporarily_unavailable", msg
    if "429" in lower or "rate limit" in lower:
        return "rate_limited", msg
    if "401" in lower or "403" in lower or "not authorized" in lower or "blocked" in lower:
        return "not_authorized", msg
    if any(tok in lower for tok in ("layout", "did not return json", "non-numeric", "implausible", "no company heading", "unreadable", "no ipo links", "without bid_date")):
        return "unsupported_schema", msg
    return "temporarily_unavailable", msg


def _verify_single_provider(
    name: str,
    fetch_fn: Callable[[], list[LiveIPO]],
    stats_fn: Callable[[], dict[str, Any]],
    *,
    now_dt: datetime,
    stale_threshold_seconds: float,
) -> dict[str, Any]:
    t0 = time.monotonic()
    try:
        rows = fetch_fn()
        latency_ms = round((time.monotonic() - t0) * 1000.0, 2)
        stats = dict(stats_fn())
    except Exception as exc:
        latency_ms = round((time.monotonic() - t0) * 1000.0, 2)
        try:
            stats = dict(stats_fn())
        except Exception:
            stats = {}
        status, err_msg = _classify_exception(exc)
        return {
            "provider": name,
            "status": status,
            "connectivity_ok": status not in ("temporarily_unavailable", "not_authorized", "rate_limited"),
            "parser_compatible": status != "unsupported_schema",
            "latency_ms": latency_ms,
            "error": err_msg,
            "stats": stats,
            "rate_limit_policy": {
                "min_interval_seconds": _http.MIN_INTERVAL_S,
                "timeout_seconds": _http.TIMEOUT_S,
                "max_retries": _http.MAX_RETRIES,
            },
            "row_diagnostics": None,
        }

    parser_failures = int(stats.get("parser_failures", 0))
    row_diag = _inspect_ipo_rows(rows, now_dt=now_dt, stale_threshold_seconds=stale_threshold_seconds)

    if parser_failures > 0 or not row_diag["canonical_ids_valid"]:
        status = "unsupported_schema"
    elif len(rows) == 0:
        status = "healthy_no_active_ipos"
    elif (
        row_diag["missing_schedule_on_open_count"] > 0
        or row_diag["future_observation_timestamp_count"] > 0
        or row_diag["missing_timestamp_on_open_count"] > 0
    ):
        status = "incomplete_response"
    elif row_diag["active_bidding_count"] == 0:
        status = "healthy_no_active_ipos"
    elif row_diag["is_stale"]:
        status = "stale_data"
    else:
        status = "healthy"

    return {
        "provider": name,
        "status": status,
        "connectivity_ok": True,
        "parser_compatible": status != "unsupported_schema",
        "latency_ms": latency_ms,
        "error": None,
        "stats": stats,
        "rate_limit_policy": {
            "min_interval_seconds": _http.MIN_INTERVAL_S,
            "timeout_seconds": _http.TIMEOUT_S,
            "max_retries": _http.MAX_RETRIES,
        },
        "row_diagnostics": row_diag,
    }


def _aggregate_overall_status(provider_results: Mapping[str, Mapping[str, Any]]) -> str:
    """Derive overall verification classification across NSE and Chittorgarh results."""
    statuses = [str(v.get("status") or "verification_pending") for v in provider_results.values()]
    if not statuses or all(s == "verification_pending" for s in statuses):
        return "verification_pending"
    for prio in ("not_authorized", "rate_limited", "unsupported_schema"):
        if prio in statuses:
            return prio
    if all(s == "temporarily_unavailable" for s in statuses):
        return "temporarily_unavailable"
    if "temporarily_unavailable" in statuses or "incomplete_response" in statuses:
        return "incomplete_response"
    if "stale_data" in statuses:
        return "stale_data"
    if "healthy" in statuses:
        return "healthy"
    if all(s == "healthy_no_active_ipos" for s in statuses):
        return "healthy_no_active_ipos"
    return "incomplete_response"


def read_provider_verification_readonly(
    *,
    config_dir: Path | str | None = None,
    live_cache_dir: Path | str | None = None,
    now_utc: datetime | None = None,
    clock: Callable[[], datetime] | None = None,
) -> dict[str, Any]:
    """Inspect persisted provider verification record with zero network calls or mutations."""
    now_dt = _utc_now(clock=clock, now_utc=now_utc)
    path = verification_file_path(config_dir=config_dir, live_cache_dir=live_cache_dir)
    if not path.exists():
        return redact_mapping({
            "exists": False,
            "status": "verification_pending",
            "verified": False,
            "expired": True,
            "network_calls": 0,
            "verified_at_utc": None,
            "expires_at_utc": None,
            "providers": {},
            "index_readiness": None,
            "reason": "live_provider_verification_not_yet_executed",
        })
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("verification record is not a JSON object")
    except Exception as exc:
        return redact_mapping({
            "exists": True,
            "status": "verification_pending",
            "verified": False,
            "expired": True,
            "network_calls": 0,
            "verified_at_utc": None,
            "expires_at_utc": None,
            "providers": {},
            "index_readiness": None,
            "reason": redact_diagnostic(f"corrupt_verification_record: {type(exc).__name__}: {exc}"),
        })

    status = str(raw.get("status") or "verification_pending")
    ver_str = raw.get("verified_at_utc")
    exp_str = raw.get("expires_at_utc")
    ver_dt: datetime | None = None
    exp_dt: datetime | None = None
    ts_valid = False
    future_ts = False
    if ver_str and exp_str:
        try:
            ver_dt = cutoffs.normalize_utc(str(ver_str))
            exp_dt = cutoffs.normalize_utc(str(exp_str))
            if ver_dt > now_dt + timedelta(minutes=5):
                future_ts = True
            elif exp_dt > ver_dt:
                ts_valid = True
        except Exception:
            ts_valid = False

    expired = True if not ts_valid else (now_dt >= exp_dt)  # type: ignore[operator]
    providers_map = raw.get("providers")
    recorded_providers = sorted(providers_map.keys()) if isinstance(providers_map, Mapping) else []
    provider_evidence_ok = (
        isinstance(providers_map, Mapping)
        and len(providers_map) >= 1
        and all(
            isinstance(v, Mapping) and str(v.get("status") or "") in ("healthy", "healthy_no_active_ipos")
            for v in providers_map.values()
        )
    )
    missing_providers = [p for p in ("nse", "chittorgarh") if p not in recorded_providers]
    is_operational_status = status in ("healthy", "healthy_no_active_ipos")
    evidence_sufficient = bool(ts_valid and not future_ts and provider_evidence_ok)
    verified = bool(is_operational_status and evidence_sufficient and not expired)
    reason = raw.get("reason")
    if future_ts:
        reason = "future_verification_timestamp"
    elif not ts_valid:
        reason = "missing_or_invalid_verification_timestamps"
    elif not provider_evidence_ok:
        reason = "insufficient_provider_verification_evidence"
    elif expired:
        reason = "provider_verification_ttl_expired"

    age_seconds = max(0.0, round((now_dt - ver_dt).total_seconds(), 2)) if ver_dt is not None and not future_ts else None
    return redact_mapping({
        **raw,
        "exists": True,
        "network_calls": 0,
        "expired": expired,
        "evidence_sufficient": evidence_sufficient,
        "age_seconds": age_seconds,
        "recorded_providers": recorded_providers,
        "missing_providers": missing_providers,
        "reason": reason,
        "verified": verified,
    })


def verify_live_providers(
    *,
    config_dir: Path | str | None = None,
    live_cache_dir: Path | str | None = None,
    allow_live_network: bool = False,
    dry_run: bool = False,
    nse_client: httpx.Client | None = None,
    chittorgarh_client: httpx.Client | None = None,
    index_client: httpx.Client | None = None,
    now_utc: datetime | None = None,
    clock: Callable[[], datetime] | None = None,
    ttl_hours: float = DEFAULT_VERIFICATION_TTL_HOURS,
    stale_threshold_seconds: float = DEFAULT_STALE_OBSERVATION_SECONDS,
    persist: bool = True,
    indices_parquet: Path | str | None = None,
) -> dict[str, Any]:
    """Run live (or injected-client) provider verification and optionally save expiring private evidence."""
    now_dt = _utc_now(clock=clock, now_utc=now_utc)
    cfg_dir = Path(config_dir) if config_dir is not None else config.CONFIG_DIR
    lc_dir = Path(live_cache_dir) if live_cache_dir is not None else (cfg_dir / "live-cache")
    cal = MS.load_market_calendar(config_dir=cfg_dir if config_dir is not None else None)
    market_session = _market_session_summary(now_dt, cal)
    has_injected_clients = (nse_client is not None) or (chittorgarh_client is not None) or (index_client is not None)

    if dry_run:
        existing = read_provider_verification_readonly(live_cache_dir=lc_dir, now_utc=now_dt)
        idx_ro = ctx_mod.inspect_market_index_readiness(
            indices_path=Path(indices_parquet) if indices_parquet is not None else None,
            live_cache_path=lc_dir / ctx_mod.LIVE_INDEX_CACHE_FILENAME,
            now_utc=now_dt,
            holidays=cal.holidays,
            special_trading_days=cal.special_trading_days,
        )
        return redact_mapping({
            "dry_run": True,
            "mutated": False,
            "network_calls": 0,
            "status": "verification_pending" if not existing.get("verified") else existing.get("status"),
            "market_session": market_session,
            "would_verify_providers": ["nse", "chittorgarh", "nse_indices"],
            "endpoints": {
                "nse": [nse.CURRENT, nse.UPCOMING, nse.PAST],
                "chittorgarh": [chittorgarh.BASE + p for p in chittorgarh.LIST_PAGES],
                "nse_indices": ["https://www.nseindia.com/api/allIndices"],
            },
            "rate_limit_policy": {
                "min_interval_seconds": _http.MIN_INTERVAL_S,
                "timeout_seconds": _http.TIMEOUT_S,
                "max_retries": _http.MAX_RETRIES,
            },
            "existing_verification": existing,
            "index_readiness": idx_ro,
        })

    if not allow_live_network and not has_injected_clients:
        raise LiveCollectionDisabledError(
            "live provider network verification is disabled; pass allow_live_network=True or dry_run=True"
        )

    network_calls = 0
    provider_results: dict[str, dict[str, Any]] = {}

    if nse_client is not None or allow_live_network:
        network_calls += 1
        provider_results["nse"] = _verify_single_provider(
            "nse",
            lambda: nse.fetch(client=nse_client, today=now_dt.astimezone(cutoffs.IST).date()),
            nse.last_fetch_stats,
            now_dt=now_dt,
            stale_threshold_seconds=stale_threshold_seconds,
        )
    if chittorgarh_client is not None or allow_live_network:
        network_calls += 1
        provider_results["chittorgarh"] = _verify_single_provider(
            "chittorgarh",
            lambda: chittorgarh.fetch(client=chittorgarh_client),
            chittorgarh.last_fetch_stats,
            now_dt=now_dt,
            stale_threshold_seconds=stale_threshold_seconds,
        )

    index_live_sync: dict[str, Any] = {"attempted": False, "ok": False, "rows_cached": 0, "error": None}
    if index_client is not None or allow_live_network:
        network_calls += 1
        index_live_sync["attempted"] = True
        try:
            idx_res = ctx_mod.fetch_nse_live_index_points(
                client=index_client,
                cache_path=lc_dir / ctx_mod.LIVE_INDEX_CACHE_FILENAME,
                persist=bool(persist),
                now_utc=now_dt,
            )
            index_live_sync["ok"] = bool(idx_res.get("ok"))
            index_live_sync["rows_cached"] = len(idx_res.get("points") or {})
        except Exception as exc:
            index_live_sync["error"] = redact_diagnostic(f"{type(exc).__name__}: {exc}")

    idx_readiness = ctx_mod.inspect_market_index_readiness(
        indices_path=Path(indices_parquet) if indices_parquet is not None else None,
        live_cache_path=lc_dir / ctx_mod.LIVE_INDEX_CACHE_FILENAME,
        now_utc=now_dt,
        holidays=cal.holidays,
        special_trading_days=cal.special_trading_days,
    )

    overall_status = _aggregate_overall_status(provider_results)
    expires_dt = now_dt + timedelta(hours=float(ttl_hours))
    verified_flag = overall_status in ("healthy", "healthy_no_active_ipos")

    warnings: list[str] = []
    if not idx_readiness.get("recent_history_complete"):
        warnings.append("market_index_history_stale_or_insufficient_for_full_rolling_context")
    if overall_status == "healthy_no_active_ipos":
        warnings.append("no_active_bidding_ipos_currently_open")

    report = redact_mapping({
        "dry_run": False,
        "network_calls": network_calls,
        "status": overall_status,
        "verified": verified_flag,
        "expired": False,
        "verified_at_utc": now_dt.isoformat(),
        "verified_at_ist": now_dt.astimezone(cutoffs.IST).isoformat(),
        "expires_at_utc": expires_dt.isoformat(),
        "ttl_hours": float(ttl_hours),
        "stale_threshold_seconds": float(stale_threshold_seconds),
        "market_session": market_session,
        "providers": provider_results,
        "index_live_sync": index_live_sync,
        "index_readiness": idx_readiness,
        "warnings": warnings,
    })

    if persist:
        _atomic_write_private_json(verification_file_path(live_cache_dir=lc_dir), report)

    return report
