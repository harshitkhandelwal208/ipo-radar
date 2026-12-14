"""Task 08G.2 — Offline provider resilience taxonomy, capability analysis, and abstention contracts.

Pure read-only analysis over cached provider verification, cached/injected IPO payloads,
snapshot databases, market index readiness, and the frozen `07d.1-research-v1` feature contract.
Never performs live network requests, mutates private storage, activates experiments, weakens
strict readiness gates, or emits/persists synthetic forecasts.
"""
from __future__ import annotations

import json
import sqlite3
from collections.abc import Mapping, Sequence
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ipo_radar import config
from ipo_radar.data import context as ctx_mod
from ipo_radar.live import merge as merge_mod, provider_verify as PV, snapshots as snap_mod
from ipo_radar.model import cutoffs, features as F, registry, research_bundle_07d as RB7, scheduler as MS
from ipo_radar.redact import redact_diagnostic, redact_mapping
from ipo_radar.schema import LiveIPO, SUB_COLS

ACTIVE_POLICY_VERSION = "task-08g-strict-v1"
RESEARCH_BUNDLE_ID = "07d.1-research-v1"

PROVIDER_STATES: tuple[str, ...] = (
    "HEALTHY",
    "STALE",
    "UNAVAILABLE",
    "PARTIAL",
    "SCHEMA_INCOMPATIBLE",
    "NO_ACTIVE_ISSUES",
    "UNKNOWN",
)

OPERATIONAL_MODES: tuple[str, ...] = (
    "MODE_A_FULL_COVERAGE",
    "MODE_B_REDUCED_COVERAGE",
    "MODE_C_OBSERVATION_ONLY",
    "MODE_D_ABSTENTION",
)

LIVE_PROVIDERS: tuple[str, ...] = ("nse", "chittorgarh")

SOURCE_SEMANTIC_COMPATIBILITY: dict[str, dict[str, Any]] = {
    "chittorgarh_consolidated_sub": {
        "field_group": "subscription_multiples",
        "source": "chittorgarh",
        "semantic_scope": "consolidated_nse_bse_public_ex_anchor",
        "compatible_with_07d1": True,
        "status": "verified_training_reference",
        "notes": "Matches consolidated NSE+BSE post-anchor-exclusion basis in ipos.audited-v2.parquet.",
    },
    "nse_single_exchange_sub": {
        "field_group": "subscription_multiples",
        "source": "nse",
        "semantic_scope": "nse_only_exchange_book_varies_anchor_denominator",
        "compatible_with_07d1": False,
        "status": "incompatible",
        "notes": (
            "NSE /api/ipo-bid-details reports NSE-only demand and often includes anchor shares in offered "
            "QIB/total denominators; direct substitution into consolidated 07d.1-research-v1 multiples is biased."
        ),
    },
    "bse_public_issue_sub": {
        "field_group": "subscription_multiples",
        "source": "bse",
        "semantic_scope": "bse_only_or_exchange_notice_unverified",
        "compatible_with_07d1": False,
        "status": "unverified",
        "notes": "No public machine-readable historical API parity verified against consolidated training denominators.",
    },
    "nse_mainboard_price_and_dates": {
        "field_group": "mainboard_price_band_and_dates",
        "source": "nse",
        "semantic_scope": "exchange_prospectus_schedule_and_band",
        "compatible_with_07d1": True,
        "status": "verified_equivalent_when_mainboard",
        "notes": "Verified equivalent on IN_MAIN dual-listed issues; NSE omits SME price bands, lot_size, issue_size_m, and listing_date.",
    },
    "nse_structure_metadata": {
        "field_group": "issue_size_lot_fresh_listing",
        "source": "nse",
        "semantic_scope": "missing_in_nse_ipo_current_issue",
        "compatible_with_07d1": False,
        "status": "unavailable_on_nse",
        "notes": "nse.py sets issue_size_m, lot_size, fresh_issue_pct, ofs_pct, and listing_date to None on open issues.",
    },
    "nse_official_market_indices": {
        "field_group": "market_context_indices",
        "source": "nse_indices",
        "semantic_scope": "official_nifty50_and_india_vix_eod",
        "compatible_with_07d1": True,
        "status": "verified_equivalent",
        "notes": "Official NIFTY 50 & INDIA VIX closing levels synchronized incrementally with point-in-time close lag.",
    },
}

_REQUIRED_RAW_BY_STAGE: dict[str, tuple[str, ...]] = {
    "pre_open": ("open_date", "close_date", "price_low", "price_high", "lot_size", "issue_size_m", "market_indices"),
    "day1": ("open_date", "close_date", "price_low", "price_high", "lot_size", "issue_size_m", "market_indices", "sub_day1_or_current"),
    "day2": ("open_date", "close_date", "price_low", "price_high", "lot_size", "issue_size_m", "market_indices", "sub_day1_or_current", "sub_day2_or_current"),
    "close": ("open_date", "close_date", "price_low", "price_high", "lot_size", "issue_size_m", "market_indices", "sub_total", "sub_categories_consolidated"),
    "pre_listing": ("open_date", "close_date", "listing_date", "price_low", "price_high", "lot_size", "issue_size_m", "market_indices", "sub_total", "sub_categories_consolidated"),
}


def _now_utc(now_utc: datetime | None = None) -> datetime:
    if now_utc is not None:
        return cutoffs.normalize_utc(now_utc)
    return datetime.now(timezone.utc)


def _ratio_metric(num: int, den: int) -> dict[str, Any]:
    return {
        "numerator": int(num),
        "denominator": int(den),
        "rate": round(num / den, 6) if den > 0 else None,
    }


def classify_provider_state(
    entry: Mapping[str, Any] | None,
    *,
    expired: bool = False,
) -> dict[str, Any]:
    """Map raw provider verification diagnostics cleanly into the 7 canonical provider states."""
    if not entry:
        return {
            "state": "UNKNOWN",
            "raw_status": "missing",
            "connectivity_ok": False,
            "parser_compatible": False,
            "freshness_status": "unknown",
            "stale_active_ipo_count": 0,
            "fresh_active_ipo_count": 0,
            "reasons": ["provider_verification_missing"],
        }

    raw_status = str(entry.get("status") or "unknown")
    connectivity_ok = bool(entry.get("connectivity_ok", False))
    parser_compatible = bool(entry.get("parser_compatible", False))
    row_diag = dict(entry.get("row_diagnostics") or {})
    stats = dict(entry.get("stats") or {})
    active_count = int(row_diag.get("active_bidding_count", 0) or 0)
    row_count = int(row_diag.get("row_count", 0) or 0)
    fresh_active = int(row_diag.get("fresh_active_ipo_count", 0) or 0)
    stale_active = int(row_diag.get("stale_active_ipo_count", 0) or 0)
    missing_sub = int(row_diag.get("missing_sub_on_open_count", 0) or 0)
    missing_ts = int(row_diag.get("missing_timestamp_on_open_count", 0) or 0)
    missing_sched = int(row_diag.get("missing_schedule_on_open_count", 0) or 0)
    future_ts = int(row_diag.get("future_observation_timestamp_count", 0) or 0)
    parser_failures = int(stats.get("parser_failures", 0) or 0)
    skipped_pages = int(stats.get("skipped_pages", 0) or 0)
    is_stale = bool(row_diag.get("is_stale", False)) or raw_status == "stale_data" or stale_active > 0

    reasons: list[str] = []
    if raw_status == "verification_pending":
        state = "UNKNOWN"
        reasons.append("verification_pending")
    elif raw_status == "unsupported_schema" or not parser_compatible or parser_failures > 0 and row_count == 0:
        state = "SCHEMA_INCOMPATIBLE"
        reasons.append(f"raw_status={raw_status}")
    elif raw_status in ("temporarily_unavailable", "rate_limited", "not_authorized") or not connectivity_ok:
        state = "UNAVAILABLE"
        reasons.append(f"raw_status={raw_status}")
    elif raw_status == "healthy_no_active_ipos" or (row_count == 0 and connectivity_ok and parser_compatible):
        state = "NO_ACTIVE_ISSUES"
        reasons.append("no_rows_returned")
    elif active_count == 0 and row_count > 0:
        state = "NO_ACTIVE_ISSUES"
        reasons.append("no_active_bidding_issues")
    elif is_stale and fresh_active == 0:
        state = "STALE"
        reasons.append("all_active_observations_stale")
    elif stale_active > 0 and fresh_active > 0:
        state = "PARTIAL"
        reasons.append("mixed_fresh_and_stale_active_ipos")
    elif (
        raw_status == "incomplete_response"
        or parser_failures > 0
        or skipped_pages > 0
        or missing_sub > 0
        or missing_ts > 0
        or missing_sched > 0
        or future_ts > 0
    ):
        state = "PARTIAL"
        if missing_ts > 0:
            reasons.append(f"missing_source_timestamp_active={missing_ts}")
        if missing_sub > 0:
            reasons.append(f"missing_subscription_active={missing_sub}")
        if missing_sched > 0:
            reasons.append(f"missing_schedule_active={missing_sched}")
        if future_ts > 0:
            reasons.append(f"future_source_timestamp={future_ts}")
        if parser_failures > 0 or skipped_pages > 0:
            reasons.append(f"partial_parse_failures={parser_failures},skipped={skipped_pages}")
    elif raw_status == "healthy":
        state = "UNKNOWN" if expired else "HEALTHY"
        if expired:
            reasons.append("verification_record_expired")
    else:
        state = "UNKNOWN"
        reasons.append(f"unclassified_status={raw_status}")

    freshness_status = (
        "unknown"
        if state == "UNKNOWN"
        else (
            "unavailable"
            if state in ("UNAVAILABLE", "SCHEMA_INCOMPATIBLE")
            else (
                "no_active_issues"
                if state == "NO_ACTIVE_ISSUES"
                else ("stale" if stale_active > 0 and fresh_active == 0 else ("mixed_partial" if stale_active > 0 else "fresh"))
            )
        )
    )

    return {
        "state": state,
        "raw_status": raw_status,
        "connectivity_ok": connectivity_ok,
        "parser_compatible": parser_compatible,
        "freshness_status": freshness_status,
        "expired": bool(expired),
        "row_count": row_count,
        "active_bidding_count": active_count,
        "upcoming_count": int(row_diag.get("upcoming_count", 0) or 0),
        "closed_or_listed_count": int(row_diag.get("closed_or_listed_count", 0) or 0),
        "fresh_active_ipo_count": fresh_active,
        "stale_active_ipo_count": stale_active,
        "latest_observation_utc": row_diag.get("latest_observation_utc"),
        "latest_observation_ist": row_diag.get("latest_observation_ist"),
        "latest_observation_age_seconds": row_diag.get("latest_observation_age_seconds"),
        "oldest_active_observation_age_seconds": row_diag.get("oldest_active_observation_age_seconds"),
        "missing_sub_on_open_count": missing_sub,
        "missing_timestamp_on_open_count": missing_ts,
        "missing_schedule_on_open_count": missing_sched,
        "future_observation_timestamp_count": future_ts,
        "active_ipo_freshness": list(row_diag.get("active_ipo_freshness") or []),
        "reasons": reasons,
    }


def _load_bundle_feature_contract(bundle_dir: Path | None) -> tuple[dict[str, list[str]], dict[str, Any]]:
    """Return frozen 07d.1-research-v1 features per stage without mutating files."""
    if bundle_dir is not None and (bundle_dir / "bundle_manifest.json").is_file() and (bundle_dir / "research_bundle.joblib").is_file():
        try:
            bundle = RB7.load_and_validate_research_bundle(bundle_dir)
            feats = {s: list(bundle.ordered_features_by_stage[s]) for s in F.STAGES}
            feats["pre_listing"] = list(bundle.ordered_features_by_stage["close"])
            return feats, {
                "loaded": True,
                "bundle_version": bundle.bundle_version,
                "bundle_hash": bundle.bundle_hash,
                "feature_schema_version": bundle.feature_schema_version,
            }
        except Exception as exc:
            meta = {"loaded": False, "error": redact_diagnostic(f"{type(exc).__name__}: {exc}")}
    else:
        meta = {"loaded": False, "error": None}

    feats = {s: list(F.stage_features(s)) for s in F.STAGES}
    feats["pre_listing"] = list(F.stage_features("close"))
    return feats, meta


def _synthesize_ipos_from_verification(pv_providers: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Construct read-only per-IPO diagnostic records from provider_verification active rows."""
    by_id: dict[str, dict[str, Any]] = {}
    for pname in LIVE_PROVIDERS:
        pinfo = pv_providers.get(pname) or {}
        rdiag = pinfo.get("row_diagnostics") or {}
        for row in rdiag.get("active_ipo_freshness") or []:
            iid = str(row.get("ipo_id") or "").strip().lower()
            if not iid:
                continue
            rec = by_id.setdefault(
                iid,
                {
                    "ipo_id": iid,
                    "market": "IN_MAIN",
                    "exchange": None,
                    "status": "open",
                    "open_date": row.get("open_date"),
                    "close_date": row.get("close_date"),
                    "listing_date": None,
                    "providers": {},
                    "live_ipo": None,
                },
            )
            rec["providers"][pname] = dict(row)
    out: list[dict[str, Any]] = []
    for iid in sorted(by_id):
        rec = by_id[iid]
        provs = set(rec["providers"])
        if provs == {"chittorgarh"} and rec["market"] == "IN_MAIN":
            # Single-provider Chittorgarh-only active IPOs are frequently BSE-only SMEs or non-NSE issues.
            rec["inferred_from_single_provider"] = True
        out.append(rec)
    return out


def _read_cached_merged_ipos(live_cache_dir: Path) -> tuple[list[LiveIPO], dict[str, Any]]:
    """Read `merged.json` strictly offline from `live_cache_dir` without touching globals."""
    path = live_cache_dir / "merged.json"
    if not path.is_file():
        return [], {"exists": False, "fetched_at_utc": None, "quarantined_aliases": [], "count": 0}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return [], {"exists": True, "error": redact_diagnostic(f"{type(exc).__name__}: {exc}"), "count": 0}
    items = payload.get("ipos") if isinstance(payload, dict) else None
    if not isinstance(items, list):
        return [], {"exists": True, "error": "invalid_merged_cache_payload", "count": 0}
    ipos: list[LiveIPO] = []
    for raw in items:
        if isinstance(raw, dict):
            try:
                ipos.append(merge_mod._decode(raw))
            except Exception:
                continue
    quarantined = list(payload.get("quarantined_aliases") or []) if isinstance(payload, dict) else []
    return ipos, {
        "exists": True,
        "fetched_at_utc": payload.get("fetched_at") if isinstance(payload, dict) else None,
        "quarantined_aliases": quarantined,
        "count": len(ipos),
    }


def _evaluate_live_ipo_features(
    live: LiveIPO | None,
    prov_rows: Mapping[str, Mapping[str, Any]],
    *,
    market_indices_ready: bool,
    provider_states: Mapping[str, Mapping[str, Any]],
    conflict_flags: Sequence[str] = (),
) -> dict[str, Any]:
    """Compute strict per-IPO feature coverage, semantic compatibility, and abstention reasons."""
    providers_present = sorted(prov_rows.keys())
    if live is not None:
        providers_present = sorted(set(providers_present) | set(live.sources or ()))
        for sval in (live.sub or {}).values():
            if sval is not None and sval.source:
                providers_present = sorted(set(providers_present) | {sval.source})

    has_schedule = (
        live.open_date is not None and live.close_date is not None
        if live is not None
        else any(bool(r.get("open_date") and r.get("close_date")) for r in prov_rows.values())
    )
    has_price_band = (live is not None and live.price_low is not None and live.price_high is not None)
    has_lot = live is not None and live.lot_size is not None
    has_size = live is not None and live.issue_size_m is not None
    has_listing = live is not None and live.listing_date is not None

    sub_sources: dict[str, str] = {}
    sub_values: dict[str, float] = {}
    if live is not None:
        for k in SUB_COLS:
            sv = (live.sub or {}).get(k)
            if sv is not None and sv.value is not None:
                sub_values[k] = float(sv.value)
                sub_sources[k] = str(sv.source or "")

    has_sub_total = "sub_total" in sub_values
    has_category_splits = all(k in sub_values for k in ("sub_qib", "sub_nii", "sub_retail"))
    nse_only_sub = bool(sub_sources) and all(s == "nse" for s in sub_sources.values())
    cg_present_fresh = (
        "chittorgarh" in prov_rows
        and not bool(prov_rows["chittorgarh"].get("is_stale"))
        and not bool(prov_rows["chittorgarh"].get("missing_subscription"))
        and not bool(prov_rows["chittorgarh"].get("missing_source_timestamp"))
    )
    nse_present_fresh = (
        "nse" in prov_rows
        and not bool(prov_rows["nse"].get("is_stale"))
        and not bool(prov_rows["nse"].get("missing_subscription"))
        and not bool(prov_rows["nse"].get("missing_source_timestamp"))
    )
    if live is not None and prov_rows == {}:
        cg_present_fresh = any(s == "chittorgarh" for s in sub_sources.values())
        nse_present_fresh = any(s == "nse" for s in sub_sources.values())

    abstention_reasons: list[str] = []
    incompatible_semantics: list[str] = []

    if not has_schedule:
        abstention_reasons.append("missing_schedule")
    if not market_indices_ready:
        abstention_reasons.append("missing_market_index_history")
    for pname in LIVE_PROVIDERS:
        pstate = provider_states.get(pname, {}).get("state", "UNKNOWN")
        row = prov_rows.get(pname)
        if row is not None:
            if row.get("is_stale"):
                abstention_reasons.append(f"{pname}_observation_stale")
            if row.get("missing_source_timestamp"):
                abstention_reasons.append(f"{pname}_missing_source_timestamp")
            if row.get("missing_subscription"):
                abstention_reasons.append(f"{pname}_missing_subscription")
        elif pstate in ("UNAVAILABLE", "SCHEMA_INCOMPATIBLE", "UNKNOWN"):
            abstention_reasons.append(f"{pname}_{pstate.lower()}")

    if nse_only_sub or (nse_present_fresh and not cg_present_fresh):
        incompatible_semantics.append("nse_single_exchange_sub_incompatible_with_consolidated_07d1")
        abstention_reasons.append("incompatible_subscription_semantics")

    if live is not None:
        if not has_price_band:
            abstention_reasons.append("missing_price_band")
        if not has_lot:
            abstention_reasons.append("missing_lot_size")
        if not has_size:
            abstention_reasons.append("missing_issue_size_m")
        if live.market == "IN_MAIN" and not has_category_splits and has_sub_total:
            abstention_reasons.append("missing_category_splits")

    for cf in conflict_flags:
        if cf not in abstention_reasons:
            abstention_reasons.append(cf)

    # Deduplicate stably
    abstention_reasons = list(dict.fromkeys(abstention_reasons))
    incompatible_semantics = list(dict.fromkeys(incompatible_semantics))

    missing_required_features: list[str] = []
    if not has_size:
        missing_required_features.append("log_issue_size_m")
    if not has_lot:
        missing_required_features.append("lot_size")
    if not has_price_band:
        missing_required_features.extend(["log_price_ref", "price_band_width_pct"])
    if not has_schedule:
        missing_required_features.extend(["missing_schedule_flag", "days_close_to_listing"])
    if not has_listing:
        missing_required_features.extend(["listing_month", "listing_weekday", "days_close_to_listing"])
    if not market_indices_ready:
        missing_required_features.extend(["idx_ret_5d", "idx_ret_10d", "idx_ret_20d", "idx_vol_20d", "idx_drawdown_60d", "vix_level"])
    if nse_only_sub or not cg_present_fresh:
        missing_required_features.extend(["log_sub_total", "log_sub_qib", "log_sub_nii", "log_sub_retail"])

    is_closed_issue = live is not None and str(live.status or "").lower() in ("closed", "listed", "allotment", "listing_today")
    if is_closed_issue:
        abstention_reasons.insert(0, "issue_not_active_bidding")

    strict_gate_ok = (
        not is_closed_issue
        and provider_states.get("nse", {}).get("state") == "HEALTHY"
        and provider_states.get("chittorgarh", {}).get("state") == "HEALTHY"
        and market_indices_ready
        and len(abstention_reasons) == 0
        and len(incompatible_semantics) == 0
    )

    eligible_windows_current: list[str] = []
    if strict_gate_ok:
        eligible_windows_current.append("close")
        if has_listing:
            eligible_windows_current.append("pre_listing")
        if has_schedule:
            eligible_windows_current.insert(0, "pre_open")

    hypothetical_nse_first_eligible: list[str] = []
    if (
        not is_closed_issue
        and nse_present_fresh
        and has_schedule
        and market_indices_ready
        and not any(r in ("alias_quarantine", "duplicate_observation_conflict", "timestamp_conflict", "future_source_timestamp") for r in abstention_reasons)
        and (live is None or live.market == "IN_MAIN")
    ):
        hypothetical_nse_first_eligible = ["close"]

    return {
        "providers_present": providers_present,
        "has_schedule": has_schedule,
        "has_price_band": has_price_band if live is not None else None,
        "has_lot_size": has_lot if live is not None else None,
        "has_issue_size_m": has_size if live is not None else None,
        "has_listing_date": has_listing if live is not None else None,
        "has_sub_total": has_sub_total if live is not None else (cg_present_fresh or nse_present_fresh),
        "has_category_splits": has_category_splits if live is not None else None,
        "subscription_sources": sub_sources,
        "nse_observation_fresh": nse_present_fresh,
        "chittorgarh_observation_fresh": cg_present_fresh,
        "missing_required_features": list(dict.fromkeys(missing_required_features)),
        "incompatible_source_semantics": incompatible_semantics,
        "eligible_windows_current_policy": eligible_windows_current,
        "hypothetical_nse_first_new_experiment_windows": hypothetical_nse_first_eligible,
        "explicit_abstention_reasons": abstention_reasons,
    }


def compute_historical_dependency_metrics(
    *,
    state_db: Path | None = None,
    audited_parquet: Path | None = None,
) -> dict[str, Any]:
    """Compute exact numerator/denominator source & completeness metrics offline."""
    metrics: dict[str, Any] = {
        "snapshot_store": {"available": False},
        "audited_training_dataset": {"available": False},
    }

    sdb = Path(state_db) if state_db is not None else config.STATE_DB
    if sdb.is_file():
        try:
            tbl = snap_mod.TABLE
            with closing(sqlite3.connect(f"file:{sdb}?mode=ro", uri=True)) as conn:
                total_rows = int(conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0])
                total_ipos = int(conn.execute(f"SELECT COUNT(DISTINCT ipo_id) FROM {tbl}").fetchone()[0])
                nse_rows = int(conn.execute(f"SELECT COUNT(*) FROM {tbl} WHERE source='nse'").fetchone()[0])
                cg_rows = int(conn.execute(f"SELECT COUNT(*) FROM {tbl} WHERE source='chittorgarh'").fetchone()[0])
                nse_ipos = int(conn.execute(f"SELECT COUNT(DISTINCT ipo_id) FROM {tbl} WHERE source='nse'").fetchone()[0])
                cg_ipos = int(conn.execute(f"SELECT COUNT(DISTINCT ipo_id) FROM {tbl} WHERE source='chittorgarh'").fetchone()[0])
                both_ipos = int(
                    conn.execute(
                        f"SELECT COUNT(*) FROM ("
                        f"SELECT ipo_id FROM {tbl} WHERE source='nse' "
                        f"INTERSECT SELECT ipo_id FROM {tbl} WHERE source='chittorgarh')"
                    ).fetchone()[0]
                )
                matched_keys = int(
                    conn.execute(
                        f"SELECT COUNT(*) FROM ("
                        f"SELECT ipo_id, day, category FROM {tbl} WHERE source='nse' "
                        f"INTERSECT SELECT ipo_id, day, category FROM {tbl} WHERE source='chittorgarh')"
                    ).fetchone()[0]
                )
            metrics["snapshot_store"] = {
                "available": True,
                "total_rows": total_rows,
                "total_ipos": total_ipos,
                "nse_row_share": _ratio_metric(nse_rows, total_rows),
                "chittorgarh_row_share": _ratio_metric(cg_rows, total_rows),
                "nse_ipo_coverage": _ratio_metric(nse_ipos, total_ipos),
                "chittorgarh_ipo_coverage": _ratio_metric(cg_ipos, total_ipos),
                "dual_provider_ipo_overlap": _ratio_metric(both_ipos, total_ipos),
                "matched_ipo_day_category_observations": _ratio_metric(matched_keys, total_rows),
            }
        except Exception as exc:
            metrics["snapshot_store"] = {
                "available": False,
                "error": redact_diagnostic(f"{type(exc).__name__}: {exc}"),
            }

    pq = Path(audited_parquet) if audited_parquet is not None else config.IPOS_PARQUET
    if pq.is_file():
        try:
            df = pd.read_parquet(pq)
            india = df[df["market"].isin(["IN_MAIN", "IN_SME"])]
            seg_stats: dict[str, dict[str, Any]] = {}
            for seg in ("IN_MAIN", "IN_SME"):
                sub_df = india[india["market"] == seg]
                den = len(sub_df)
                fields = (
                    "price_low", "price_high", "lot_size", "issue_size_m", "fresh_issue_pct",
                    "open_date", "close_date", "listing_date", "sub_qib", "sub_nii",
                    "sub_retail", "sub_total", "sub_total_d1", "sub_total_d2",
                )
                seg_stats[seg] = {
                    f: _ratio_metric(int(sub_df[f].notna().sum()) if f in sub_df.columns else 0, den)
                    for f in fields
                }
                seg_stats[seg]["rows"] = _ratio_metric(den, len(india))
            metrics["audited_training_dataset"] = {
                "available": True,
                "total_india_rows": int(len(india)),
                "segments": seg_stats,
            }
        except Exception as exc:
            metrics["audited_training_dataset"] = {
                "available": False,
                "error": redact_diagnostic(f"{type(exc).__name__}: {exc}"),
            }

    return metrics


def evaluate_provider_capabilities(
    *,
    config_dir: Path | str | None = None,
    live_cache_dir: Path | str | None = None,
    state_db: Path | str | None = None,
    indices_parquet: Path | str | None = None,
    audited_parquet: Path | str | None = None,
    bundle_dir: Path | str | None = None,
    now_utc: datetime | None = None,
    verification_override: Mapping[str, Any] | None = None,
    ipos_override: Sequence[LiveIPO] | None = None,
    index_readiness_override: Mapping[str, Any] | None = None,
    quarantined_aliases_override: Sequence[Mapping[str, Any]] | None = None,
    duplicate_conflicts_override: Sequence[Mapping[str, Any]] | None = None,
    timestamp_conflicts_override: Sequence[Mapping[str, Any]] | None = None,
    experiment_policy_override: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Perform a strictly offline, read-only capability and resilience assessment."""
    eval_dt = _now_utc(now_utc)
    cfg_dir = Path(config_dir) if config_dir is not None else config.CONFIG_DIR
    lc_dir = Path(live_cache_dir) if live_cache_dir is not None else (cfg_dir / "live-cache" if config_dir is not None else config.LIVE_CACHE)
    sdb_path = Path(state_db) if state_db is not None else (cfg_dir / "state.sqlite" if config_dir is not None else config.STATE_DB)
    bdir = Path(bundle_dir) if bundle_dir is not None else (cfg_dir / "experiments" / "task07d" / "research_bundle")

    cal = MS.load_market_calendar(config_dir=cfg_dir)

    if verification_override is not None:
        pv = dict(verification_override)
        pv_exists = bool(pv.get("exists", True))
        pv_expired = bool(pv.get("expired", False))
    else:
        pv = PV.read_provider_verification_readonly(config_dir=cfg_dir, live_cache_dir=lc_dir, now_utc=eval_dt)
        pv_exists = bool(pv.get("exists"))
        pv_expired = bool(pv.get("expired"))

    if index_readiness_override is not None:
        idx_readiness = dict(index_readiness_override)
    else:
        idx_readiness = ctx_mod.inspect_market_index_readiness(
            indices_path=Path(indices_parquet) if indices_parquet is not None else None,
            live_cache_path=lc_dir / ctx_mod.LIVE_INDEX_CACHE_FILENAME,
            now_utc=eval_dt,
            holidays=cal.holidays,
            special_trading_days=cal.special_trading_days,
        )
    market_indices_ready = bool(idx_readiness.get("recent_history_complete", False))

    pv_providers = dict(pv.get("providers") or {})
    nse_state = classify_provider_state(pv_providers.get("nse"), expired=pv_expired)
    cg_state = classify_provider_state(pv_providers.get("chittorgarh"), expired=pv_expired)
    idx_state = {
        "state": "HEALTHY" if market_indices_ready else ("UNAVAILABLE" if int(idx_readiness.get("row_count", 0) or 0) == 0 else "STALE"),
        "freshness_status": str(idx_readiness.get("freshness_status") or "unknown"),
        "recent_history_complete": market_indices_ready,
        "missing_recent_sessions": int(idx_readiness.get("missing_recent_sessions", 0) or 0),
        "latest_date": idx_readiness.get("latest_date"),
    }
    provider_health = {"nse": nse_state, "chittorgarh": cg_state, "market_indices": idx_state}

    stage_features_map, bundle_meta = _load_bundle_feature_contract(bdir)

    # Load offline IPO cache only if explicit override isn't supplied; align cleanly with pv rows.
    cached_ipos: list[LiveIPO] = []
    cache_meta: dict[str, Any] = {"exists": False}
    if ipos_override is not None:
        cached_ipos = list(ipos_override)
        cache_meta = {"exists": True, "source": "override", "count": len(cached_ipos)}
    else:
        cached_ipos, cache_meta = _read_cached_merged_ipos(lc_dir)

    quarantined = list(quarantined_aliases_override or cache_meta.get("quarantined_aliases") or [])
    quarantine_by_id: dict[str, list[str]] = {}
    for q in quarantined:
        for key in (q.get("left_id"), q.get("right_id"), q.get("ipo_id")):
            if key:
                quarantine_by_id.setdefault(str(key).strip().lower(), []).append("alias_quarantine")

    dup_conflicts: dict[str, list[str]] = {}
    for d in (duplicate_conflicts_override or []):
        iid = str(d.get("ipo_id") or "").strip().lower()
        if iid:
            dup_conflicts.setdefault(iid, []).append("duplicate_observation_conflict")

    ts_conflicts: dict[str, list[str]] = {}
    for t in (timestamp_conflicts_override or []):
        iid = str(t.get("ipo_id") or "").strip().lower()
        if iid:
            ts_conflicts.setdefault(iid, []).append("timestamp_conflict")

    # Map per-IPO active freshness rows from provider_verification
    prov_rows_by_ipo: dict[str, dict[str, Mapping[str, Any]]] = {}
    for pname, pinfo in (("nse", nse_state), ("chittorgarh", cg_state)):
        for row in pinfo.get("active_ipo_freshness") or []:
            iid = str(row.get("ipo_id") or "").strip().lower()
            if iid:
                prov_rows_by_ipo.setdefault(iid, {})[pname] = row

    live_by_id: dict[str, LiveIPO] = {}
    if ipos_override is not None:
        for item in cached_ipos:
            live_by_id[str(item.ipo_id).strip().lower()] = item
    else:
        # Only match cached merged.json rows if cache wasn't from a stale past month compared to active verification rows
        pv_active_ids = set(prov_rows_by_ipo.keys())
        for item in cached_ipos:
            iid = str(item.ipo_id).strip().lower()
            if not pv_active_ids or iid in pv_active_ids:
                live_by_id[iid] = item

    all_ipo_ids = sorted(set(prov_rows_by_ipo.keys()) | set(live_by_id.keys()))
    source_coverage_by_ipo: dict[str, Any] = {}
    feature_coverage_by_ipo: dict[str, Any] = {}
    abstention_reasons_by_ipo: dict[str, list[str]] = {}
    eligible_current_by_ipo: dict[str, list[str]] = {}
    hypothetical_by_ipo: dict[str, list[str]] = {}
    incompatible_global: list[dict[str, Any]] = []
    missing_required_global: dict[str, list[str]] = {}

    for iid in all_ipo_ids:
        live = live_by_id.get(iid)
        prows = prov_rows_by_ipo.get(iid, {})
        conflicts = (
            quarantine_by_id.get(iid, [])
            + dup_conflicts.get(iid, [])
            + ts_conflicts.get(iid, [])
        )
        if experiment_policy_override and not experiment_policy_override.get("compatible", True):
            conflicts.append("experiment_protocol_incompatible")

        eval_ipo = _evaluate_live_ipo_features(
            live,
            prows,
            market_indices_ready=market_indices_ready,
            provider_states=provider_health,
            conflict_flags=conflicts,
        )
        market_seg = live.market if live is not None else ("IN_SME" if list(prows.keys()) == ["chittorgarh"] else "IN_MAIN")
        exchange = live.exchange if live is not None else ("BSE" if list(prows.keys()) == ["chittorgarh"] else "NSE/BSE")
        status = live.status if live is not None else "open"

        source_coverage_by_ipo[iid] = {
            "ipo_id": iid,
            "market": market_seg,
            "exchange": exchange,
            "status": status,
            "open_date": live.open_date.isoformat() if live and live.open_date else next((r.get("open_date") for r in prows.values() if r.get("open_date")), None),
            "close_date": live.close_date.isoformat() if live and live.close_date else next((r.get("close_date") for r in prows.values() if r.get("close_date")), None),
            "providers_present": eval_ipo["providers_present"],
            "missing_providers": [p for p in LIVE_PROVIDERS if p not in eval_ipo["providers_present"]],
            "per_provider_freshness": dict(prows),
            "nse_observation_fresh": eval_ipo["nse_observation_fresh"],
            "chittorgarh_observation_fresh": eval_ipo["chittorgarh_observation_fresh"],
        }
        feature_coverage_by_ipo[iid] = {
            "market": market_seg,
            "total_frozen_close_features": len(stage_features_map["close"]),
            "has_schedule": eval_ipo["has_schedule"],
            "has_price_band": eval_ipo["has_price_band"],
            "has_lot_size": eval_ipo["has_lot_size"],
            "has_issue_size_m": eval_ipo["has_issue_size_m"],
            "has_listing_date": eval_ipo["has_listing_date"],
            "has_sub_total": eval_ipo["has_sub_total"],
            "has_category_splits": eval_ipo["has_category_splits"],
            "subscription_sources": eval_ipo["subscription_sources"],
            "missing_required_features": eval_ipo["missing_required_features"],
            "incompatible_source_semantics": eval_ipo["incompatible_source_semantics"],
        }
        if eval_ipo["missing_required_features"]:
            missing_required_global[iid] = eval_ipo["missing_required_features"]
        for sem in eval_ipo["incompatible_source_semantics"]:
            incompatible_global.append({"ipo_id": iid, "code": sem})
        eligible_current_by_ipo[iid] = eval_ipo["eligible_windows_current_policy"]
        hypothetical_by_ipo[iid] = eval_ipo["hypothetical_nse_first_new_experiment_windows"]
        if eval_ipo["explicit_abstention_reasons"]:
            abstention_reasons_by_ipo[iid] = eval_ipo["explicit_abstention_reasons"]

    # Determine operational mode under strict frozen protocol
    nse_ok = nse_state["state"] == "HEALTHY"
    cg_ok = cg_state["state"] == "HEALTHY"
    any_eligible = any(bool(w) for w in eligible_current_by_ipo.values())
    exp_ok = True if not experiment_policy_override else bool(experiment_policy_override.get("compatible", True))
    if not exp_ok:
        operational_mode = "MODE_D_ABSTENTION"
    elif nse_ok and cg_ok and market_indices_ready and (any_eligible or (nse_state["active_bidding_count"] == 0 and cg_state["active_bidding_count"] == 0)):
        operational_mode = "MODE_A_FULL_COVERAGE"
    elif (nse_state["state"] in ("HEALTHY", "PARTIAL") and nse_state["fresh_active_ipo_count"] > 0) or (
        cg_state["state"] in ("HEALTHY", "PARTIAL") and cg_state["fresh_active_ipo_count"] > 0
    ):
        operational_mode = "MODE_C_OBSERVATION_ONLY"
    else:
        operational_mode = "MODE_D_ABSTENTION"

    any_hypothetical = any(bool(w) for w in hypothetical_by_ipo.values())
    market_session = pv.get("market_session") or PV._market_session_summary(eval_dt, cal)

    report = {
        "schema_version": "task-08g-2-capabilities-v1",
        "evaluated_at_utc": eval_dt.isoformat(),
        "evaluated_at_ist": eval_dt.astimezone(cutoffs.IST).isoformat(),
        "read_only": True,
        "mutated": False,
        "network_calls": 0,
        "experiment_activated": False,
        "prediction_emitted": False,
        "active_policy_version": ACTIVE_POLICY_VERSION,
        "research_bundle_id": RESEARCH_BUNDLE_ID,
        "bundle_metadata": bundle_meta,
        "frozen_feature_counts_by_stage": {s: len(v) for s, v in stage_features_map.items()},
        "required_raw_inputs_by_stage": {s: list(v) for s, v in _REQUIRED_RAW_BY_STAGE.items()},
        "operational_mode": operational_mode,
        "mode_b_available_under_current_protocol": False,
        "mode_b_block_reason": (
            "NSE single-exchange subscription multiples and absent structure fields (lot_size, issue_size_m, "
            "listing_date, SME price_band/splits) are non-equivalent to 07d.1-research-v1 consolidated training inputs."
        ),
        "market_session": market_session,
        "provider_verification_present": pv_exists,
        "provider_verification_expired": pv_expired,
        "provider_health": provider_health,
        "provider_freshness": {
            "nse": nse_state["freshness_status"],
            "chittorgarh": cg_state["freshness_status"],
            "market_indices": idx_state["freshness_status"],
            "legacy_merged_cache": {
                "exists": cache_meta.get("exists", False),
                "fetched_at_utc": cache_meta.get("fetched_at_utc"),
                "count": cache_meta.get("count", 0),
                "quarantined_alias_count": len(quarantined),
            },
        },
        "source_coverage_by_ipo": source_coverage_by_ipo,
        "feature_coverage_by_ipo": feature_coverage_by_ipo,
        "verified_alternative_sources": SOURCE_SEMANTIC_COMPATIBILITY,
        "missing_required_features": missing_required_global,
        "incompatible_source_semantics": incompatible_global,
        "current_policy_eligibility": {
            "applies_to_live_operation": True,
            "policy_version": ACTIVE_POLICY_VERSION,
            "ready_for_forecasting": operational_mode == "MODE_A_FULL_COVERAGE" and exp_ok and any_eligible,
            "eligible_prediction_windows": eligible_current_by_ipo,
            "eligible_ipo_count": sum(1 for v in eligible_current_by_ipo.values() if v),
        },
        "hypothetical_eligibility": {
            "applies_to_live_operation": False,
            "requires_new_experiment": True,
            "warning": "HYPOTHETICAL_ONLY: Cannot trigger live activation or override frozen 07d.1-research-v1 gates.",
            "scenarios": {
                "nse_first_mainboard_new_experiment": {
                    "applies_to_live_operation": False,
                    "requires_new_experiment": True,
                    "eligible_prediction_windows": hypothetical_by_ipo,
                    "would_cover_ipo_count": sum(1 for v in hypothetical_by_ipo.values() if v),
                    "any_ipo_would_qualify": any_hypothetical,
                },
                "observation_only_mode_c": {
                    "applies_to_live_operation": False,
                    "collects_observations": operational_mode in ("MODE_A_FULL_COVERAGE", "MODE_C_OBSERVATION_ONLY"),
                    "emits_forecasts": False,
                },
            },
        },
        "explicit_abstention_reasons": abstention_reasons_by_ipo,
        "historical_dependency_metrics": compute_historical_dependency_metrics(
            state_db=sdb_path,
            audited_parquet=Path(audited_parquet) if audited_parquet is not None else None,
        ),
    }
    return redact_mapping(report)
