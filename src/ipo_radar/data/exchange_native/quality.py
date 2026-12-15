"""Task 09A.5 — Read-only data quality, population integrity, and statistical diagnostics audit.

Detects duplicate `(canonical_ipo_id, window)` rows, multi-window event inflation, uncollapsed
NSE/BSE duplicates, conflicting/duplicate listing outcomes, impossible timelines, invalid prices
or nonpositive denominators, non-finite/NaN corruptions, unknown source semantics, and
disputed/quarantined label leaks into eligible rows.

Computes strictly read-only descriptive statistics without fitting any scaler/imputer across
the dataset and without stripping extreme valid IPO returns.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
import math
from typing import Any

import numpy as np
import pandas as pd

from ipo_radar.data.exchange_native.contracts import (
    EVIDENCE_CLASSES,
    SCHEMA_VERSION,
    CanonicalIPOIdentity,
    DatasetQualityResult,
    HistoricalIssueRecord,
    OutcomeLabel,
    QuarantineRecord,
    TrainingExample,
    deterministic_content_hash,
    ensure_aware_utc,
)
from ipo_radar.data.label_audit import (
    DISALLOWED_OPEN_LABEL_STATUSES,
    STATUS_VERIFIED_FLAT,
    valid_open_label_mask,
)
from ipo_radar.live.keys import company_key
from ipo_radar.model import cutoffs

_POSITIVE_PRICE_FIELDS = ("issue_price", "price_low", "price_high", "px_open", "px_close", "px_high", "px_low")
_POSITIVE_DENOM_FIELDS = ("lot_size", "issue_size_m", "shares_offered", "quantity_offered")
_NONNEG_SUB_PREFIXES = ("sub_",)
_SIGNED_SUB_CHANGE_PREFIXES = (
    "delta_sub_",
    "bid_qty_change_",
    "velocity_per_trading_hour_",
    "accel_per_trading_hour2_",
    "d1_to_d2_change_",
    "closing_day_change_",
    "final_hour_change_",
)
_GAIN_FIELDS = ("list_open_gain_pct", "list_close_gain_pct", "list_high_gain_pct", "list_low_gain_pct")
_BAD_IDENTITY_STATES = frozenset({"conflicting", "quarantined", "unmatched"})
_UNVERIFIED_EVIDENCE_CLASSES = frozenset({"unknown", "quarantined", "legacy_unknown", "historical_timestamp_unknown"})


@dataclass
class _QualityRow:
    example_id: str
    canonical_ipo_id: str
    issuer_id: str | None
    event_id: str | None
    window: str | None
    market: str
    exchange: str
    exchanges: tuple[str, ...]
    isin: str | None
    issuer_name: str
    open_date: date | None
    close_date: date | None
    listing_date: date | None
    year_key: str
    evidence_class: str
    cutoff_utc: str | None
    cutoff_available: bool
    eligible: bool
    has_pre_cutoff_evidence: bool
    resolution_state: str | None
    features: dict[str, Any]
    raw_fields: dict[str, Any]
    observations: list[Any]
    outcome: dict[str, Any]
    diagnostics: dict[str, Any]


def _is_missing(val: Any) -> bool:
    if val is None or val is pd.NA or val is pd.NaT:
        return True
    if isinstance(val, float) and math.isnan(val):
        return True
    try:
        if pd.isna(val):
            return True
    except (TypeError, ValueError):
        pass
    return False


def _raw_float(val: Any) -> float | None:
    if _is_missing(val) or isinstance(val, bool):
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _finite_float(val: Any) -> float | None:
    f = _raw_float(val)
    if f is None or not math.isfinite(f):
        return None
    return f


def _get_field(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _as_dict(obj: Any) -> dict[str, Any]:
    if obj is None:
        return {}
    if isinstance(obj, Mapping):
        return dict(obj)
    if hasattr(obj, "to_dict"):
        return dict(obj.to_dict())
    return {}


def _parse_exchanges(val: Any, selected: Any = None) -> tuple[str, ...]:
    tokens: set[str] = set()
    for src in (val, selected):
        if _is_missing(src):
            continue
        if isinstance(src, (list, tuple, set)):
            items = src
        else:
            items = str(src).replace("/", ",").split(",")
        for tok in items:
            cleaned = str(tok).strip().upper()
            if cleaned in {"NSE", "BSE", "MCX-SX"}:
                tokens.add(cleaned)
    return tuple(sorted(tokens))


def _normalize_inputs(
    examples_or_rows: Sequence[TrainingExample | HistoricalIssueRecord | Mapping[str, Any]] | pd.DataFrame,
    *,
    identities: Sequence[CanonicalIPOIdentity | Mapping[str, Any]] | None,
    outcomes: Sequence[OutcomeLabel | Mapping[str, Any]] | None,
) -> tuple[list[_QualityRow], dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], bool]:
    """Normalize heterogeneous row/example inputs into `_QualityRow` objects + side tables."""
    attrs: dict[str, Any] = {}
    identity_list = [_as_dict(i) for i in identities] if identities is not None else []
    outcome_list = [_as_dict(o) for o in outcomes] if outcomes is not None else []

    id_by_ipo: dict[str, dict[str, Any]] = {}
    for ident_d in identity_list:
        cid = ident_d.get("canonical_ipo_id")
        if cid:
            id_by_ipo[str(cid)] = ident_d
            id_by_ipo[str(cid).strip()] = ident_d
        ev = ident_d.get("evidence")
        if isinstance(ev, Mapping):
            for rid in ev.get("record_ids") or ():
                if rid:
                    id_by_ipo.setdefault(str(rid), ident_d)
                    id_by_ipo.setdefault(str(rid).strip(), ident_d)
    outcome_by_ipo: dict[str, list[dict[str, Any]]] = {}
    for o in outcome_list:
        oid = str(o.get("canonical_ipo_id") or o.get("ipo_id") or "")
        if oid:
            outcome_by_ipo.setdefault(oid, []).append(o)

    rows: list[_QualityRow] = []
    has_window_dimension = False

    if isinstance(examples_or_rows, pd.DataFrame):
        attrs = dict(getattr(examples_or_rows, "attrs", {}) or {})
        raw_items: list[Any] = examples_or_rows.to_dict(orient="records")
    elif isinstance(examples_or_rows, Iterable) and not isinstance(examples_or_rows, (str, bytes, Mapping)):
        raw_items = list(examples_or_rows)
    else:
        raise TypeError("examples_or_rows must be a DataFrame or iterable of TrainingExample/HistoricalIssueRecord/Mapping")

    for idx, item in enumerate(raw_items):
        if isinstance(item, TrainingExample):
            ipo_id = item.canonical_ipo_id
            win = item.window or item.cutoff.window
            has_window_dimension = has_window_dimension or (win is not None)
            ident = item.identity
            out_dict = item.outcome.to_dict()
            elig_flag = bool(item.eligibility.eligible)
            ev_class = item.eligibility.evidence_class or "unknown"
            cut_utc = item.cutoff.cutoff_utc
            cut_avail = bool(item.cutoff.available)
            feats = dict(item.features)
            raw_fields = dict(item.raw_evidence)
            norm_obs = list((item.normalized_evidence or {}).get("observations") or [])
            if not norm_obs:
                norm_obs = list((item.raw_evidence or {}).get("observations") or [])
            non_null_feats = [v for v in feats.values() if not _is_missing(v)]
            has_ev = bool(non_null_feats) or bool(norm_obs) or bool((item.normalized_evidence or {}).get("filings"))
            open_d = cutoffs.coerce_date(ident.open_date)
            close_d = cutoffs.coerce_date(ident.close_date)
            list_d = cutoffs.coerce_date(ident.listing_date)
            year_d = list_d or open_d or close_d
            ex_id = f"{ipo_id}::{win}" if win else ipo_id
            rows.append(
                _QualityRow(
                    example_id=ex_id,
                    canonical_ipo_id=ipo_id,
                    issuer_id=ident.issuer_id,
                    event_id=ident.event_id,
                    window=win,
                    market=ident.market or str(feats.get("market") or "UNKNOWN"),
                    exchange=",".join(ident.exchanges) if ident.exchanges else "unknown",
                    exchanges=tuple(ident.exchanges),
                    isin=ident.isin,
                    issuer_name=ident.issuer_name,
                    open_date=open_d,
                    close_date=close_d,
                    listing_date=list_d,
                    year_key=str(year_d.year) if year_d else "unknown",
                    evidence_class=ev_class,
                    cutoff_utc=cut_utc,
                    cutoff_available=cut_avail,
                    eligible=elig_flag,
                    has_pre_cutoff_evidence=has_ev,
                    resolution_state=ident.resolution_state,
                    features=feats,
                    raw_fields=raw_fields,
                    observations=norm_obs,
                    outcome=out_dict,
                    diagnostics=dict(item.diagnostics),
                )
            )
            continue

        if isinstance(item, HistoricalIssueRecord):
            ipo_id = item.canonical_ipo_id
            ident_d = id_by_ipo.get(ipo_id) or id_by_ipo.get(ipo_id.strip()) or {}
            out_candidates = outcome_by_ipo.get(ipo_id, [])
            out_dict = out_candidates[0] if out_candidates else {}
            open_d = cutoffs.coerce_date(item.open_date)
            close_d = cutoffs.coerce_date(item.close_date)
            list_d = cutoffs.coerce_date(item.listing_date)
            year_d = list_d or open_d or close_d
            exs = _parse_exchanges(item.exchange, item.selected_exchange)
            raw_f = dict(item.raw_fields)
            # For HistoricalIssueRecord, eligible means clean non-quarantined open/close record
            elig_flag = item.evidence_class != "quarantined" and not bool(out_dict.get("is_quarantined"))
            rows.append(
                _QualityRow(
                    example_id=f"{ipo_id}#row{idx}",
                    canonical_ipo_id=ipo_id,
                    issuer_id=ident_d.get("issuer_id"),
                    event_id=ident_d.get("event_id"),
                    window=None,
                    market=item.market or "UNKNOWN",
                    exchange=",".join(exs) if exs else (item.selected_exchange or "unknown"),
                    exchanges=exs,
                    isin=ident_d.get("isin"),
                    issuer_name=str(raw_f.get("company") or ident_d.get("issuer_name") or ""),
                    open_date=open_d,
                    close_date=close_d,
                    listing_date=list_d,
                    year_key=str(year_d.year) if year_d else "unknown",
                    evidence_class=item.evidence_class,
                    cutoff_utc=item.first_available_utc,
                    cutoff_available=(open_d is not None and close_d is not None),
                    eligible=elig_flag,
                    has_pre_cutoff_evidence=bool(raw_f),
                    resolution_state=ident_d.get("resolution_state"),
                    features=raw_f,
                    raw_fields=raw_f,
                    observations=[],
                    outcome=out_dict,
                    diagnostics={"source": item.source, "source_dataset": item.source_dataset},
                )
            )
            continue

        if isinstance(item, Mapping):
            # Generic mapping or DataFrame row
            if "features" in item and "cutoff" in item:
                # Dict-serialized TrainingExample
                ident_d = _as_dict(item.get("identity"))
                cut_d = _as_dict(item.get("cutoff"))
                elig_d = _as_dict(item.get("eligibility"))
                out_d = _as_dict(item.get("outcome"))
                ipo_id = str(item.get("canonical_ipo_id") or ident_d.get("canonical_ipo_id") or f"row_{idx}")
                win = item.get("window") or cut_d.get("window")
                has_window_dimension = has_window_dimension or (win is not None)
                feats = dict(item.get("features") or {})
                open_d = cutoffs.coerce_date(ident_d.get("open_date"))
                close_d = cutoffs.coerce_date(ident_d.get("close_date"))
                list_d = cutoffs.coerce_date(ident_d.get("listing_date"))
                year_d = list_d or open_d or close_d
                exs = _parse_exchanges(ident_d.get("exchanges"))
                non_null_feats = [v for v in feats.values() if not _is_missing(v)]
                norm_ev = _as_dict(item.get("normalized_evidence"))
                raw_ev = _as_dict(item.get("raw_evidence"))
                obs = list(norm_ev.get("observations") or raw_ev.get("observations") or [])
                rows.append(
                    _QualityRow(
                        example_id=f"{ipo_id}::{win}" if win else ipo_id,
                        canonical_ipo_id=ipo_id,
                        issuer_id=ident_d.get("issuer_id"),
                        event_id=ident_d.get("event_id"),
                        window=str(win) if win is not None else None,
                        market=str(ident_d.get("market") or feats.get("market") or "UNKNOWN"),
                        exchange=",".join(exs) if exs else "unknown",
                        exchanges=exs,
                        isin=ident_d.get("isin"),
                        issuer_name=str(ident_d.get("issuer_name") or ""),
                        open_date=open_d,
                        close_date=close_d,
                        listing_date=list_d,
                        year_key=str(year_d.year) if year_d else "unknown",
                        evidence_class=str(elig_d.get("evidence_class") or "unknown"),
                        cutoff_utc=cut_d.get("cutoff_utc"),
                        cutoff_available=bool(cut_d.get("available", cut_d.get("cutoff_utc") is not None)),
                        eligible=bool(elig_d.get("eligible", True)),
                        has_pre_cutoff_evidence=bool(non_null_feats) or bool(obs),
                        resolution_state=ident_d.get("resolution_state"),
                        features=feats,
                        raw_fields=raw_ev,
                        observations=obs,
                        outcome=out_d,
                        diagnostics=_as_dict(item.get("diagnostics")),
                    )
                )
            else:
                ipo_id = str(item.get("canonical_ipo_id") or item.get("ipo_id") or f"row_{idx}")
                ident_d = id_by_ipo.get(ipo_id, {})
                win = item.get("window")
                has_window_dimension = has_window_dimension or (win is not None)
                out_candidates = outcome_by_ipo.get(ipo_id, [])
                out_d = dict(out_candidates[0]) if out_candidates else {
                    k: item.get(k)
                    for k in (
                        "list_open_gain_pct",
                        "list_close_gain_pct",
                        "list_high_gain_pct",
                        "list_low_gain_pct",
                        "open_label_status",
                        "open_label_reason",
                        "is_disputed",
                        "is_quarantined",
                        "outcome_available_utc",
                        "px_open",
                        "px_close",
                        "px_high",
                        "px_low",
                    )
                    if k in item
                }
                open_d = cutoffs.coerce_date(item.get("open_date") or ident_d.get("open_date"))
                close_d = cutoffs.coerce_date(item.get("close_date") or ident_d.get("close_date"))
                list_d = cutoffs.coerce_date(item.get("listing_date") or ident_d.get("listing_date"))
                year_d = list_d or open_d or close_d
                exs = _parse_exchanges(item.get("exchange") or item.get("exchanges") or ident_d.get("exchanges"), item.get("selected_exchange"))
                elig_raw = item.get("eligible")
                elig_flag = True if _is_missing(elig_raw) else bool(elig_raw)
                non_meta_feats = {
                    str(k): v
                    for k, v in item.items()
                    if str(k) not in {
                        "canonical_ipo_id", "ipo_id", "issuer_id", "event_id", "window", "market",
                        "exchange", "exchanges", "selected_exchange", "open_date", "close_date",
                        "listing_date", "evidence_class", "cutoff_utc", "eligible", "is_disputed",
                        "is_quarantined", "open_label_status", "open_label_reason",
                        "list_open_gain_pct", "list_close_gain_pct", "list_high_gain_pct", "list_low_gain_pct",
                    }
                }
                non_null_feats = [v for v in non_meta_feats.values() if not _is_missing(v)]
                rows.append(
                    _QualityRow(
                        example_id=f"{ipo_id}::{win}" if win else ipo_id,
                        canonical_ipo_id=ipo_id,
                        issuer_id=item.get("issuer_id") or ident_d.get("issuer_id"),
                        event_id=item.get("event_id") or ident_d.get("event_id"),
                        window=str(win) if not _is_missing(win) else None,
                        market=str(item.get("market") or ident_d.get("market") or "UNKNOWN"),
                        exchange=",".join(exs) if exs else "unknown",
                        exchanges=exs,
                        isin=item.get("isin") or ident_d.get("isin"),
                        issuer_name=str(item.get("company") or item.get("issuer_name") or ident_d.get("issuer_name") or ""),
                        open_date=open_d,
                        close_date=close_d,
                        listing_date=list_d,
                        year_key=str(year_d.year) if year_d else "unknown",
                        evidence_class=str(item.get("evidence_class") or "unknown"),
                        cutoff_utc=item.get("cutoff_utc"),
                        cutoff_available=bool(item.get("cutoff_available", True)),
                        eligible=elig_flag,
                        has_pre_cutoff_evidence=bool(non_null_feats),
                        resolution_state=item.get("resolution_state") or ident_d.get("resolution_state"),
                        features=dict(item),
                        raw_fields=dict(item),
                        observations=[],
                        outcome=out_d,
                        diagnostics=dict(item),
                    )
                )
            continue

        raise TypeError(f"Unsupported row entry type: {type(item).__name__}")

    return rows, attrs, identity_list, outcome_list, has_window_dimension


def _emit_quarantine(
    emitted: list[QuarantineRecord],
    seen_q_keys: set[tuple[str, str, str]],
    invalid_ids: set[str],
    *,
    example_id: str,
    canonical_ipo_id: str,
    scope: str,
    reason_code: str,
    detail: str,
    source: str = "quality_audit",
) -> None:
    invalid_ids.add(example_id)
    dedup_key = (canonical_ipo_id, reason_code, detail)
    if dedup_key in seen_q_keys:
        return
    seen_q_keys.add(dedup_key)
    qid = "q_qual_" + deterministic_content_hash({
        "canonical_ipo_id": canonical_ipo_id,
        "scope": scope,
        "reason_code": reason_code,
        "detail": detail,
    })[:12]
    emitted.append(
        QuarantineRecord(
            record_id=qid,
            canonical_ipo_id=canonical_ipo_id,
            scope=scope,
            reason_code=reason_code,
            detail=detail,
            source=source,
            quarantined_at_utc="1970-01-01T00:00:00+00:00",
        )
    )


def _descriptive_summary(values: list[float]) -> dict[str, Any]:
    if not values:
        return {
            "n": 0, "mean": None, "std": None, "min": None,
            "p10": None, "p25": None, "median": None, "p75": None, "p90": None, "p99": None, "max": None,
            "pct_positive": None, "pct_exact_zero": None,
        }
    arr = np.asarray(values, dtype=float)
    return {
        "n": int(len(arr)),
        "mean": round(float(np.mean(arr)), 4),
        "std": round(float(np.std(arr, ddof=1)), 4) if len(arr) > 1 else 0.0,
        "min": round(float(np.min(arr)), 4),
        "p10": round(float(np.percentile(arr, 10)), 4),
        "p25": round(float(np.percentile(arr, 25)), 4),
        "median": round(float(np.median(arr)), 4),
        "p75": round(float(np.percentile(arr, 75)), 4),
        "p90": round(float(np.percentile(arr, 90)), 4),
        "p99": round(float(np.percentile(arr, 99)), 4),
        "max": round(float(np.max(arr)), 4),
        "pct_positive": round(float((arr > 0.0).mean() * 100.0), 4),
        "pct_exact_zero": round(float((arr == 0.0).mean() * 100.0), 4),
    }


def _compute_missingness_and_diagnostics(
    rows: list[_QualityRow],
    *,
    emitted_quarantines: list[QuarantineRecord],
    input_quarantined_ids: set[str],
    has_window_dimension: bool,
    uncollapsed_dup_count: int,
    dup_key_count: int,
    conflicting_outcome_count: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    n_rows = len(rows)
    unique_ipos = {r.canonical_ipo_id for r in rows}
    unique_events = {r.event_id for r in rows if r.event_id} or unique_ipos

    # Collect feature names deterministically (exclude purely structural/label columns if raw DataFrame)
    exclude_feat_keys = {
        "canonical_ipo_id", "ipo_id", "issuer_id", "event_id", "window", "cutoff_utc",
        "list_open_gain_pct", "list_close_gain_pct", "list_high_gain_pct", "list_low_gain_pct",
        "open_label_status", "open_label_reason", "is_disputed", "is_quarantined", "outcome_available_utc",
    }
    feature_names = sorted({
        str(k)
        for r in rows
        for k in r.features
        if str(k) not in exclude_feat_keys
    })

    # 1. Missingness by feature, year, market, window
    by_feature: dict[str, dict[str, Any]] = {}
    total_cells = 0
    total_missing = 0
    for fname in feature_names:
        miss = sum(1 for r in rows if _is_missing(r.features.get(fname)))
        total_cells += n_rows
        total_missing += miss
        by_feature[fname] = {
            "missing_count": miss,
            "total_count": n_rows,
            "missing_rate": round(miss / n_rows, 6) if n_rows else 0.0,
        }

    def _group_missingness(groups: dict[str, list[_QualityRow]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for gkey in sorted(groups):
            grows = groups[gkey]
            gn = len(grows)
            g_miss = 0
            g_cells = gn * len(feature_names)
            f_rates: dict[str, float] = {}
            for fname in feature_names:
                m = sum(1 for r in grows if _is_missing(r.features.get(fname)))
                g_miss += m
                f_rates[fname] = round(m / gn, 6) if gn else 0.0
            out[gkey] = {
                "row_count": gn,
                "unique_ipos": len({r.canonical_ipo_id for r in grows}),
                "overall_missing_rate": round(g_miss / g_cells, 6) if g_cells else 0.0,
                "feature_missing_rates": f_rates,
            }
        return out

    by_year_groups: dict[str, list[_QualityRow]] = {}
    by_market_groups: dict[str, list[_QualityRow]] = {}
    by_window_groups: dict[str, list[_QualityRow]] = {}
    for r in rows:
        by_year_groups.setdefault(r.year_key, []).append(r)
        by_market_groups.setdefault(r.market, []).append(r)
        by_window_groups.setdefault(r.window or "ipo_level", []).append(r)

    missingness_summary = {
        "overall_missing_rate": round(total_missing / total_cells, 6) if total_cells else 0.0,
        "feature_count": len(feature_names),
        "by_feature": by_feature,
        "by_year": _group_missingness(by_year_groups),
        "by_market": _group_missingness(by_market_groups),
        "by_window": _group_missingness(by_window_groups),
    }

    # 2. Target & extreme / zero counts (NEVER stripped or imputed!)
    clean_open_vals: list[float] = []
    clean_close_vals: list[float] = []
    verified_flat_open = 0
    unverified_zero_open = 0
    extreme_open_gt_100 = 0
    extreme_open_gt_200 = 0
    extreme_open_lt_neg50 = 0
    close_when_open_present: list[float] = []
    close_when_open_missing: list[float] = []

    for r in rows:
        out = r.outcome
        og = _finite_float(out.get("list_open_gain_pct"))
        cg = _finite_float(out.get("list_close_gain_pct"))
        st = str(out.get("open_label_status") or "")
        is_disp = bool(out.get("is_disputed")) or bool(out.get("is_quarantined")) or st in DISALLOWED_OPEN_LABEL_STATUSES

        if og is not None and not is_disp and r.canonical_ipo_id not in input_quarantined_ids:
            clean_open_vals.append(og)
            if og == 0.0:
                if st == STATUS_VERIFIED_FLAT:
                    verified_flat_open += 1
                else:
                    unverified_zero_open += 1
            if og > 100.0:
                extreme_open_gt_100 += 1
            if og > 200.0:
                extreme_open_gt_200 += 1
            if og < -50.0:
                extreme_open_lt_neg50 += 1
        elif og == 0.0:
            unverified_zero_open += 1

        if cg is not None and cg >= -100.0:
            clean_close_vals.append(cg)
            if og is not None and not is_disp:
                close_when_open_present.append(cg)
            else:
                close_when_open_missing.append(cg)

    # Zero-value and IQR outlier counts by numeric feature (strictly descriptive)
    zero_counts_by_feature: dict[str, int] = {}
    iqr_outlier_counts: dict[str, int] = {}
    for fname in feature_names:
        nums = [
            v for v in (_finite_float(r.features.get(fname)) for r in rows) if v is not None
        ]
        if not nums:
            continue
        zc = sum(1 for v in nums if v == 0.0)
        if zc > 0:
            zero_counts_by_feature[fname] = zc
        if len(nums) >= 4:
            arr = np.asarray(nums, dtype=float)
            q1, q3 = float(np.percentile(arr, 25)), float(np.percentile(arr, 75))
            iqr = q3 - q1
            if iqr > 0.0:
                lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
                outliers = int(np.sum((arr < lo) | (arr > hi)))
                if outliers > 0:
                    iqr_outlier_counts[fname] = outliers

    # 3. Category imbalance
    market_counts = {k: len(v) for k, v in sorted(by_market_groups.items())}
    window_counts = {k: len(v) for k, v in sorted(by_window_groups.items())}
    exchange_counts: dict[str, int] = {}
    ev_class_counts: dict[str, int] = {}
    for r in rows:
        exchange_counts[r.exchange] = exchange_counts.get(r.exchange, 0) + 1
        ev_class_counts[r.evidence_class] = ev_class_counts.get(r.evidence_class, 0) + 1

    # 4. Year coverage drift & SME share shift
    year_drift: dict[str, Any] = {}
    for yk in sorted(by_year_groups):
        yrows = by_year_groups[yk]
        y_open = [
            _finite_float(r.outcome.get("list_open_gain_pct"))
            for r in yrows
            if _finite_float(r.outcome.get("list_open_gain_pct")) is not None
            and not bool(r.outcome.get("is_disputed"))
            and not bool(r.outcome.get("is_quarantined"))
            and str(r.outcome.get("open_label_status") or "") not in DISALLOWED_OPEN_LABEL_STATUSES
        ]
        y_open_clean = [v for v in y_open if v is not None]
        y_main = sum(1 for r in yrows if r.market == "IN_MAIN")
        y_sme = sum(1 for r in yrows if r.market == "IN_SME")
        year_drift[yk] = {
            "total_rows": len(yrows),
            "unique_ipos": len({r.canonical_ipo_id for r in yrows}),
            "eligible_rows": sum(1 for r in yrows if r.eligible),
            "clean_open_labels": len(y_open_clean),
            "mainboard_count": y_main,
            "sme_count": y_sme,
            "sme_share": round(y_sme / len(yrows), 4) if yrows else 0.0,
            "mean_open_gain_pct": round(float(np.mean(y_open_clean)), 4) if y_open_clean else None,
            "median_open_gain_pct": round(float(np.median(y_open_clean)), 4) if y_open_clean else None,
        }

    # 5. Survivorship / exclusion selection bias indicators
    elig_rows = [r for r in rows if r.eligible]
    inelig_rows = [r for r in rows if not r.eligible]
    with_dates = [r for r in rows if r.open_date is not None and r.close_date is not None]
    without_dates = [r for r in rows if r.open_date is None or r.close_date is None]
    with_exch = [r for r in rows if bool(r.exchanges)]
    without_exch = [r for r in rows if not r.exchanges]

    def _clean_open_rate(sub: list[_QualityRow]) -> float | None:
        if not sub:
            return None
        cnt = sum(
            1
            for r in sub
            if _finite_float(r.outcome.get("list_open_gain_pct")) is not None
            and not bool(r.outcome.get("is_disputed"))
            and not bool(r.outcome.get("is_quarantined"))
            and str(r.outcome.get("open_label_status") or "") not in DISALLOWED_OPEN_LABEL_STATUSES
        )
        return round(cnt / len(sub), 4)

    sme_share_all = round(sum(1 for r in rows if r.market == "IN_SME") / n_rows, 4) if n_rows else 0.0
    sme_share_elig = round(sum(1 for r in elig_rows if r.market == "IN_SME") / len(elig_rows), 4) if elig_rows else 0.0

    selection_bias = {
        "exclusion_rate_overall": round(len(inelig_rows) / n_rows, 4) if n_rows else 0.0,
        "exclusion_rate_by_market": {
            mkt: round(sum(1 for r in grows if not r.eligible) / len(grows), 4)
            for mkt, grows in sorted(by_market_groups.items())
        },
        "clean_open_rate_with_dates": _clean_open_rate(with_dates),
        "clean_open_rate_without_dates": _clean_open_rate(without_dates),
        "clean_open_rate_with_exchange": _clean_open_rate(with_exch),
        "clean_open_rate_without_exchange": _clean_open_rate(without_exch),
        "sme_share_all_rows": sme_share_all,
        "sme_share_eligible_rows": sme_share_elig,
        "close_gain_when_open_present": _descriptive_summary(close_when_open_present),
        "close_gain_when_open_missing": _descriptive_summary(close_when_open_missing),
    }

    sorted_emitted = sorted(
        (q.to_dict() for q in emitted_quarantines),
        key=lambda d: (d["canonical_ipo_id"], d["reason_code"], d["record_id"]),
    )

    diagnostics = {
        "population_counts": {
            "total_rows": n_rows,
            "unique_canonical_ipos": len(unique_ipos),
            "unique_events": len(unique_events),
            "eligible_rows": len(elig_rows),
            "ineligible_rows": len(inelig_rows),
            "has_window_dimension": has_window_dimension,
            "multi_window_inflation_ratio": round(n_rows / len(unique_ipos), 4) if unique_ipos else 0.0,
            "duplicate_key_rows": dup_key_count,
            "uncollapsed_exchange_duplicates": uncollapsed_dup_count,
            "conflicting_outcome_ipos": conflicting_outcome_count,
        },
        "outlier_and_extreme_counts": {
            "extremes_stripped": False,
            "open_gain_gt_100_pct": extreme_open_gt_100,
            "open_gain_gt_200_pct": extreme_open_gt_200,
            "open_gain_lt_minus_50_pct": extreme_open_lt_neg50,
            "iqr_outlier_counts_by_feature": dict(sorted(iqr_outlier_counts.items())),
        },
        "zero_value_counts": {
            "verified_flat_open_zeros": verified_flat_open,
            "unverified_or_quarantined_open_zeros": unverified_zero_open,
            "by_feature": dict(sorted(zero_counts_by_feature.items())),
        },
        "category_imbalance": {
            "market_counts": market_counts,
            "exchange_counts": dict(sorted(exchange_counts.items())),
            "window_counts": window_counts,
            "evidence_class_counts": dict(sorted(ev_class_counts.items())),
            "positive_open_rate_pct": _descriptive_summary(clean_open_vals)["pct_positive"],
        },
        "target_summary": {
            "list_open_gain_pct": _descriptive_summary(clean_open_vals),
            "list_close_gain_pct": _descriptive_summary(clean_close_vals),
        },
        "year_coverage_drift": year_drift,
        "selection_bias_indicators": selection_bias,
        "emitted_quarantine_records": sorted_emitted,
    }
    return missingness_summary, diagnostics


def audit_quality_with_quarantines(
    examples_or_rows: Sequence[TrainingExample | HistoricalIssueRecord | Mapping[str, Any]] | pd.DataFrame,
    *,
    quarantined: Sequence[QuarantineRecord | Mapping[str, Any]] | None = None,
    identities: Sequence[CanonicalIPOIdentity | Mapping[str, Any]] | None = None,
    outcomes: Sequence[OutcomeLabel | Mapping[str, Any]] | None = None,
    allow_archival_baseline: bool = False,
) -> tuple[DatasetQualityResult, list[QuarantineRecord]]:
    """Run population integrity and read-only statistical diagnostics, returning `(result, new_quarantines)`."""
    rows, attrs, identity_list, outcome_list, has_window_dim = _normalize_inputs(
        examples_or_rows, identities=identities, outcomes=outcomes
    )

    quarantine_counts: dict[str, int] = {}
    input_quarantined_ids: set[str] = set()
    label_quarantined_ids: set[str] = set()
    if quarantined is not None:
        for q in quarantined:
            qd = _as_dict(q)
            qid = str(qd.get("canonical_ipo_id") or qd.get("ipo_id") or "")
            rc = str(qd.get("reason_code") or qd.get("open_label_status") or "QUARANTINED").upper()
            q_scope = str(qd.get("scope") or "").lower()
            if qid:
                input_quarantined_ids.add(qid)
                if q_scope in {"outcome_label", "historical_label", "label", ""} or rc in {
                    "PLACEHOLDER_ZERO",
                    "UNRESOLVED",
                    "DISPUTED",
                    "DUPLICATE",
                    "CONFLICTING_OUTCOME_SOURCES",
                }:
                    label_quarantined_ids.add(qid)
            quarantine_counts[rc] = quarantine_counts.get(rc, 0) + 1

    emitted_quarantines: list[QuarantineRecord] = []
    seen_q_keys: set[tuple[str, str, str]] = set()
    invalid_ids: set[str] = set()
    failed_checks: set[str] = set()
    warning_checks: set[str] = set()
    passed_checks: set[str] = set()

    # 1. Duplicate (canonical_ipo_id, window) or duplicate canonical_ipo_id
    key_counts: dict[tuple[str, str], list[_QualityRow]] = {}
    for r in rows:
        k = (r.canonical_ipo_id, r.window or "")
        key_counts.setdefault(k, []).append(r)
    dup_key_rows = 0
    for (cid, win), grp in sorted(key_counts.items()):
        if len(grp) > 1:
            dup_key_rows += len(grp) - 1
            failed_checks.add("duplicate_ipo_window")
            for gr in grp:
                _emit_quarantine(
                    emitted_quarantines,
                    seen_q_keys,
                    invalid_ids,
                    example_id=gr.example_id,
                    canonical_ipo_id=cid,
                    scope="population",
                    reason_code="DUPLICATE_IPO_WINDOW",
                    detail=f"duplicate ({cid}, {win or 'ipo_level'}) count={len(grp)}",
                )
    if "duplicate_ipo_window" not in failed_checks:
        passed_checks.add("unique_ipo_window_keys")

    # 2. Multi-window false independence check
    unique_ipos = {r.canonical_ipo_id for r in rows}
    claimed_unique = attrs.get("claimed_unique_ipos") or attrs.get("independent_listing_events")
    if claimed_unique is not None and int(claimed_unique) > len(unique_ipos):
        failed_checks.add("multi_window_false_independence")
    elif has_window_dim and len(rows) > len(unique_ipos):
        # Also check if any row diagnostics claim independent_listing_events == len(rows)
        if any(
            r.diagnostics.get("claimed_unique_ipos") == len(rows)
            for r in rows
            if r.diagnostics.get("claimed_unique_ipos") is not None
        ):
            failed_checks.add("multi_window_false_independence")
        else:
            passed_checks.add("unique_event_count_integrity")
    else:
        passed_checks.add("unique_event_count_integrity")

    # 3. NSE/BSE uncollapsed duplicates & duplicate event_ids
    isin_map: dict[str, set[str]] = {}
    event_win_map: dict[tuple[str, str], set[str]] = {}
    name_date_exch_map: dict[tuple[str, str], list[tuple[str, tuple[str, ...]]]] = {}
    for r in rows:
        if r.isin:
            isin_map.setdefault(r.isin, set()).add(r.canonical_ipo_id)
        if r.event_id:
            event_win_map.setdefault((r.event_id, r.window or ""), set()).add(r.canonical_ipo_id)
        ck = company_key(r.issuer_name)
        if ck and r.open_date is not None:
            name_date_exch_map.setdefault((ck, r.open_date.isoformat()), []).append((r.canonical_ipo_id, r.exchanges))

    id_isin_map: dict[str, set[str]] = {}
    id_event_map: dict[str, set[str]] = {}
    for ident in identity_list:
        cid = str(ident.get("canonical_ipo_id") or "")
        isin = ident.get("isin")
        ev_id = ident.get("event_id")
        if isin and cid:
            id_isin_map.setdefault(str(isin), set()).add(cid)
        if ev_id and cid:
            id_event_map.setdefault(str(ev_id), set()).add(cid)

    uncollapsed_dup_count = 0
    for isin, cids in sorted(isin_map.items()):
        if len(cids) > 1:
            uncollapsed_dup_count += len(cids) - 1
            failed_checks.add("uncollapsed_exchange_duplicates")
            for cid in sorted(cids):
                _emit_quarantine(
                    emitted_quarantines,
                    seen_q_keys,
                    invalid_ids,
                    example_id=cid,
                    canonical_ipo_id=cid,
                    scope="identity",
                    reason_code="UNCOLLAPSED_EXCHANGE_DUPLICATE",
                    detail=f"ISIN {isin} appears under multiple canonical_ipo_ids {sorted(cids)}",
                )
    for isin, cids in sorted(id_isin_map.items()):
        if len(cids) > 1:
            uncollapsed_dup_count += len(cids) - 1
            failed_checks.add("uncollapsed_exchange_duplicates")
            for cid in sorted(cids):
                _emit_quarantine(
                    emitted_quarantines,
                    seen_q_keys,
                    invalid_ids,
                    example_id=cid,
                    canonical_ipo_id=cid,
                    scope="identity",
                    reason_code="UNCOLLAPSED_EXCHANGE_DUPLICATE",
                    detail=f"identity ISIN {isin} appears under multiple canonical_ipo_ids {sorted(cids)}",
                )
    for (ev_id, win), cids in sorted(event_win_map.items()):
        if len(cids) > 1:
            uncollapsed_dup_count += len(cids) - 1
            failed_checks.add("uncollapsed_exchange_duplicates")
            for cid in sorted(cids):
                _emit_quarantine(
                    emitted_quarantines,
                    seen_q_keys,
                    invalid_ids,
                    example_id=f"{cid}::{win}" if win else cid,
                    canonical_ipo_id=cid,
                    scope="identity",
                    reason_code="UNCOLLAPSED_EXCHANGE_DUPLICATE",
                    detail=f"event_id {ev_id} window={win or 'ipo_level'} split across {sorted(cids)}",
                )
    for ev_id, cids in sorted(id_event_map.items()):
        if len(cids) > 1:
            uncollapsed_dup_count += len(cids) - 1
            failed_checks.add("uncollapsed_exchange_duplicates")
            for cid in sorted(cids):
                _emit_quarantine(
                    emitted_quarantines,
                    seen_q_keys,
                    invalid_ids,
                    example_id=cid,
                    canonical_ipo_id=cid,
                    scope="identity",
                    reason_code="UNCOLLAPSED_EXCHANGE_DUPLICATE",
                    detail=f"identity event_id {ev_id} split across {sorted(cids)}",
                )
    for (ck, od), entries in sorted(name_date_exch_map.items()):
        distinct_cids = {cid for cid, _ in entries}
        all_exs = {ex for _, exs in entries for ex in exs}
        if len(distinct_cids) > 1 and ("NSE" in all_exs or "BSE" in all_exs):
            uncollapsed_dup_count += len(distinct_cids) - 1
            failed_checks.add("uncollapsed_exchange_duplicates")
            for cid in sorted(distinct_cids):
                _emit_quarantine(
                    emitted_quarantines,
                    seen_q_keys,
                    invalid_ids,
                    example_id=cid,
                    canonical_ipo_id=cid,
                    scope="identity",
                    reason_code="UNCOLLAPSED_EXCHANGE_DUPLICATE",
                    detail=f"company '{ck}' open_date={od} split across {sorted(distinct_cids)} ({sorted(all_exs)})",
                )
    if "uncollapsed_exchange_duplicates" not in failed_checks:
        passed_checks.add("exchange_deduplication")

    # 4. Duplicate listing outcomes & conflicting outcome sources
    outcomes_by_cid: dict[str, list[dict[str, Any]]] = {}
    for out_d in outcome_list:
        cid = str(out_d.get("canonical_ipo_id") or out_d.get("ipo_id") or "")
        if cid:
            outcomes_by_cid.setdefault(cid, []).append(out_d)
    if not outcomes_by_cid:
        for r in rows:
            if r.outcome:
                outcomes_by_cid.setdefault(r.canonical_ipo_id, []).append(r.outcome)

    conflicting_outcome_count = 0
    for cid, outs in sorted(outcomes_by_cid.items()):
        if len(outs) <= 1:
            continue
        # Multiple outcomes for same canonical_ipo_id across distinct rows/sources
        # When rows have multiple windows for same IPO, identical outcomes are expected!
        # Conflict occurs if values/statuses disagree OR explicit duplicate outcomes in `outcomes` arg.
        distinct_open = {
            round(v, 6) for v in (_finite_float(o.get("list_open_gain_pct")) for o in outs) if v is not None
        }
        distinct_close = {
            round(v, 6) for v in (_finite_float(o.get("list_close_gain_pct")) for o in outs) if v is not None
        }
        distinct_status = {str(o.get("open_label_status") or "") for o in outs if o.get("open_label_status")}
        if len(distinct_open) > 1 or len(distinct_close) > 1 or len(distinct_status) > 1:
            conflicting_outcome_count += 1
            failed_checks.add("conflicting_outcome_sources")
            _emit_quarantine(
                emitted_quarantines,
                seen_q_keys,
                invalid_ids,
                example_id=cid,
                canonical_ipo_id=cid,
                scope="outcome_label",
                reason_code="CONFLICTING_OUTCOME_SOURCES",
                detail=f"conflicting outcomes for {cid}: open={sorted(distinct_open)}, close={sorted(distinct_close)}",
            )
        elif outcome_list:
            failed_checks.add("duplicate_listing_outcomes")
            _emit_quarantine(
                emitted_quarantines,
                seen_q_keys,
                invalid_ids,
                example_id=cid,
                canonical_ipo_id=cid,
                scope="outcome_label",
                reason_code="DUPLICATE_LISTING_OUTCOME",
                detail=f"duplicate listing outcome records ({len(outs)}) for {cid}",
            )
    if "conflicting_outcome_sources" not in failed_checks and "duplicate_listing_outcomes" not in failed_checks:
        passed_checks.add("outcome_consistency")

    # 5-9. Per-row checks (timelines, prices/denominators, non-finite/NaN, semantics, quarantined/disputed leaks, no evidence)
    # Reuse label_audit.valid_open_label_mask on outcome DataFrame!
    if rows:
        out_df = pd.DataFrame([
            {
                "is_disputed": bool(r.outcome.get("is_disputed", False)),
                "open_label_status": r.outcome.get("open_label_status"),
            }
            for r in rows
        ])
        valid_mask_arr, disputed_mask_arr = valid_open_label_mask(out_df)
    else:
        valid_mask_arr = np.ones(0, dtype=bool)
        disputed_mask_arr = np.zeros(0, dtype=bool)

    for idx, r in enumerate(rows):
        # 5. Impossible timelines
        if r.open_date is not None and r.close_date is not None and r.open_date > r.close_date:
            failed_checks.add("impossible_timeline")
            _emit_quarantine(
                emitted_quarantines, seen_q_keys, invalid_ids,
                example_id=r.example_id, canonical_ipo_id=r.canonical_ipo_id,
                scope="schedule", reason_code="IMPOSSIBLE_TIMELINE_OPEN_AFTER_CLOSE",
                detail=f"open_date={r.open_date} > close_date={r.close_date}",
            )
        if r.close_date is not None and r.listing_date is not None and r.close_date > r.listing_date:
            failed_checks.add("impossible_timeline")
            _emit_quarantine(
                emitted_quarantines, seen_q_keys, invalid_ids,
                example_id=r.example_id, canonical_ipo_id=r.canonical_ipo_id,
                scope="schedule", reason_code="IMPOSSIBLE_TIMELINE_CLOSE_AFTER_LISTING",
                detail=f"close_date={r.close_date} > listing_date={r.listing_date}",
            )
        if r.open_date is not None and r.listing_date is not None and r.listing_date < r.open_date:
            failed_checks.add("impossible_timeline")
            _emit_quarantine(
                emitted_quarantines, seen_q_keys, invalid_ids,
                example_id=r.example_id, canonical_ipo_id=r.canonical_ipo_id,
                scope="schedule", reason_code="IMPOSSIBLE_TIMELINE_LISTING_BEFORE_OPEN",
                detail=f"listing_date={r.listing_date} < open_date={r.open_date}",
            )
        out_avail_raw = r.outcome.get("outcome_available_utc")
        if out_avail_raw is not None and r.listing_date is not None:
            try:
                oa_dt = ensure_aware_utc(out_avail_raw, name="outcome_available_utc")
                if oa_dt is not None and oa_dt.date() < r.listing_date:
                    # Note: UTC date can match IST listing_date; only strictly before listing_date - 1d or IST date < listing_date is impossible
                    from ipo_radar.data.exchange_native.contracts import IST
                    if oa_dt.astimezone(IST).date() < r.listing_date:
                        failed_checks.add("impossible_timeline")
                        _emit_quarantine(
                            emitted_quarantines, seen_q_keys, invalid_ids,
                            example_id=r.example_id, canonical_ipo_id=r.canonical_ipo_id,
                            scope="schedule", reason_code="IMPOSSIBLE_OUTCOME_BEFORE_LISTING",
                            detail=f"outcome_available_ist={oa_dt.astimezone(IST).date()} < listing_date={r.listing_date}",
                        )
            except (TypeError, ValueError):
                failed_checks.add("impossible_timeline")

        # 6 & 7. Non-finite (+/-inf), invalid/negative prices, nonpositive denominators, impossible returns
        all_numeric_sources = {**r.raw_fields, **r.features, **r.outcome}
        for k, val in all_numeric_sources.items():
            rf = _raw_float(val)
            if rf is not None and not math.isfinite(rf):
                failed_checks.add("non_finite_inf_values")
                _emit_quarantine(
                    emitted_quarantines, seen_q_keys, invalid_ids,
                    example_id=r.example_id, canonical_ipo_id=r.canonical_ipo_id,
                    scope="feature", reason_code="NON_FINITE_INF_VALUE",
                    detail=f"field '{k}' has non-finite value {val!r}",
                )

        for pf in _POSITIVE_PRICE_FIELDS:
            pv = _finite_float(all_numeric_sources.get(pf))
            if pv is not None and pv <= 0.0:
                failed_checks.add("invalid_or_negative_prices")
                _emit_quarantine(
                    emitted_quarantines, seen_q_keys, invalid_ids,
                    example_id=r.example_id, canonical_ipo_id=r.canonical_ipo_id,
                    scope="feature", reason_code="INVALID_PRICE_NON_POSITIVE",
                    detail=f"price field '{pf}'={pv} <= 0",
                )

        p_low = _finite_float(all_numeric_sources.get("price_low"))
        p_high = _finite_float(all_numeric_sources.get("price_high"))
        if p_low is not None and p_high is not None and p_low > p_high:
            failed_checks.add("invalid_or_negative_prices")
            _emit_quarantine(
                emitted_quarantines, seen_q_keys, invalid_ids,
                example_id=r.example_id, canonical_ipo_id=r.canonical_ipo_id,
                scope="feature", reason_code="INVALID_PRICE_BAND_ORDER",
                detail=f"price_low={p_low} > price_high={p_high}",
            )

        for df_col in _POSITIVE_DENOM_FIELDS:
            dv = _finite_float(all_numeric_sources.get(df_col))
            if dv is not None and dv <= 0.0:
                failed_checks.add("nonpositive_denominators")
                _emit_quarantine(
                    emitted_quarantines, seen_q_keys, invalid_ids,
                    example_id=r.example_id, canonical_ipo_id=r.canonical_ipo_id,
                    scope="feature", reason_code="NONPOSITIVE_DENOMINATOR",
                    detail=f"denominator '{df_col}'={dv} <= 0",
                )

        for k, val in r.features.items():
            kl = str(k).lower()
            if kl.startswith(_NONNEG_SUB_PREFIXES) and not kl.startswith(_SIGNED_SUB_CHANGE_PREFIXES):
                sv = _finite_float(val)
                if sv is not None and sv < 0.0:
                    failed_checks.add("invalid_or_negative_prices")
                    _emit_quarantine(
                        emitted_quarantines, seen_q_keys, invalid_ids,
                        example_id=r.example_id, canonical_ipo_id=r.canonical_ipo_id,
                        scope="feature", reason_code="NEGATIVE_SUBSCRIPTION_MULTIPLE",
                        detail=f"subscription '{k}'={sv} < 0",
                    )

        for gf in _GAIN_FIELDS:
            gv = _finite_float(r.outcome.get(gf))
            if gv is not None and gv < -100.0:
                failed_checks.add("invalid_or_negative_prices")
                _emit_quarantine(
                    emitted_quarantines, seen_q_keys, invalid_ids,
                    example_id=r.example_id, canonical_ipo_id=r.canonical_ipo_id,
                    scope="outcome_label", reason_code="IMPOSSIBLE_RETURN_BELOW_MINUS_100",
                    detail=f"outcome '{gf}'={gv} < -100%",
                )

        og = _finite_float(r.outcome.get("list_open_gain_pct"))
        hg = _finite_float(r.outcome.get("list_high_gain_pct"))
        lg = _finite_float(r.outcome.get("list_low_gain_pct"))
        if hg is not None and lg is not None and hg < lg:
            if r.eligible:
                failed_checks.add("invalid_or_negative_prices")
            else:
                warning_checks.add("ineligible_row_price_or_ohlc_anomaly")
            _emit_quarantine(
                emitted_quarantines, seen_q_keys, invalid_ids,
                example_id=r.example_id, canonical_ipo_id=r.canonical_ipo_id,
                scope="outcome_label", reason_code="IMPOSSIBLE_OHLC_HIGH_LT_LOW",
                detail=f"list_high_gain_pct={hg} < list_low_gain_pct={lg}",
            )
        if og is not None and hg is not None and og > hg + 1e-6:
            warning_checks.add("open_exceeds_high_gain")
        if og is not None and lg is not None and og < lg - 1e-6:
            warning_checks.add("open_below_low_gain")

        # 8. Unknown source semantics
        if r.evidence_class not in EVIDENCE_CLASSES and not (r.evidence_class == "unknown" and not r.eligible):
            failed_checks.add("unknown_source_semantics")
            _emit_quarantine(
                emitted_quarantines, seen_q_keys, invalid_ids,
                example_id=r.example_id, canonical_ipo_id=r.canonical_ipo_id,
                scope="semantics", reason_code="UNKNOWN_EVIDENCE_CLASS",
                detail=f"unrecognized evidence_class={r.evidence_class!r}",
            )
        elif r.eligible and r.evidence_class in _UNVERIFIED_EVIDENCE_CLASSES:
            if allow_archival_baseline:
                warning_checks.add("archival_baseline_unverified_timestamps")
            else:
                failed_checks.add("unknown_source_semantics")
                _emit_quarantine(
                    emitted_quarantines, seen_q_keys, invalid_ids,
                    example_id=r.example_id, canonical_ipo_id=r.canonical_ipo_id,
                    scope="semantics", reason_code="UNVERIFIED_EVIDENCE_IN_ELIGIBLE_ROW",
                    detail=f"eligible row uses unverified/unknown evidence_class={r.evidence_class!r}",
                )
        for obs in r.observations:
            sem_scope = str(_get_field(obs, "semantic_scope") or "")
            denom_scope = str(_get_field(obs, "denominator_scope") or "")
            if r.eligible and (sem_scope in {"", "unknown"} or denom_scope in {"", "unknown"}):
                failed_checks.add("unknown_source_semantics")
                _emit_quarantine(
                    emitted_quarantines, seen_q_keys, invalid_ids,
                    example_id=r.example_id, canonical_ipo_id=r.canonical_ipo_id,
                    scope="semantics", reason_code="UNKNOWN_OBSERVATION_SEMANTICS",
                    detail=f"observation semantic_scope={sem_scope!r} denominator_scope={denom_scope!r}",
                )

        # 9. Disputed / quarantined labels leaking into eligible rows or carrying non-null open labels
        has_open_label = og is not None
        out_status = str(r.outcome.get("open_label_status") or "")
        is_outcome_quarantined = (
            bool(r.outcome.get("is_quarantined"))
            or bool(r.outcome.get("is_disputed"))
            or out_status in {"disputed", "unresolved", "placeholder_zero", "duplicate"}
            or r.canonical_ipo_id in label_quarantined_ids
        )
        is_any_quarantined = is_outcome_quarantined or (r.canonical_ipo_id in input_quarantined_ids)
        is_unusable_label_status = (not bool(valid_mask_arr[idx])) or bool(disputed_mask_arr[idx])
        if (is_any_quarantined and r.eligible) or (is_outcome_quarantined and has_open_label):
            failed_checks.add("quarantined_or_disputed_label_leak")
            _emit_quarantine(
                emitted_quarantines, seen_q_keys, invalid_ids,
                example_id=r.example_id, canonical_ipo_id=r.canonical_ipo_id,
                scope="outcome_label", reason_code="QUARANTINED_LABEL_IN_ELIGIBLE_ROW",
                detail=f"quarantined/disputed label leaked (eligible={r.eligible}, status={out_status!r}, list_open_gain_pct={og})",
            )
        elif is_unusable_label_status and has_open_label:
            failed_checks.add("quarantined_or_disputed_label_leak")
            _emit_quarantine(
                emitted_quarantines, seen_q_keys, invalid_ids,
                example_id=r.example_id, canonical_ipo_id=r.canonical_ipo_id,
                scope="outcome_label", reason_code="QUARANTINED_LABEL_IN_ELIGIBLE_ROW",
                detail=f"disallowed open_label_status={out_status!r} with non-null list_open_gain_pct={og}",
            )
        elif is_unusable_label_status and r.eligible and not has_open_label:
            warning_checks.add("missing_open_label_in_eligible_row")

        # 10. Eligible row missing required fields or having zero pre-cutoff evidence (Scenario 46)
        if r.eligible:
            if not r.has_pre_cutoff_evidence or not r.cutoff_available:
                failed_checks.add("eligible_row_without_pre_cutoff_evidence")
                _emit_quarantine(
                    emitted_quarantines, seen_q_keys, invalid_ids,
                    example_id=r.example_id, canonical_ipo_id=r.canonical_ipo_id,
                    scope="eligibility", reason_code="NO_PRE_CUTOFF_EVIDENCE",
                    detail=f"row marked eligible=True without pre-cutoff evidence or valid cutoff (cutoff_available={r.cutoff_available})",
                )
            if r.resolution_state in _BAD_IDENTITY_STATES:
                failed_checks.add("invalid_identity_in_eligible_row")
                _emit_quarantine(
                    emitted_quarantines, seen_q_keys, invalid_ids,
                    example_id=r.example_id, canonical_ipo_id=r.canonical_ipo_id,
                    scope="identity", reason_code="BAD_IDENTITY_IN_ELIGIBLE_ROW",
                    detail=f"eligible row has identity resolution_state={r.resolution_state!r}",
                )

    for chk, pass_name in (
        ("impossible_timeline", "timeline_ordering"),
        ("non_finite_inf_values", "finite_numeric_values"),
        ("invalid_or_negative_prices", "valid_prices_and_returns"),
        ("nonpositive_denominators", "positive_denominators"),
        ("unknown_source_semantics", "known_source_semantics"),
        ("quarantined_or_disputed_label_leak", "quarantined_label_isolation"),
        ("eligible_row_without_pre_cutoff_evidence", "pre_cutoff_evidence_gating"),
        ("invalid_identity_in_eligible_row", "identity_resolution_gating"),
    ):
        if chk not in failed_checks:
            passed_checks.add(pass_name)

    for q in emitted_quarantines:
        quarantine_counts[q.reason_code] = quarantine_counts.get(q.reason_code, 0) + 1

    missingness_summary, statistical_diagnostics = _compute_missingness_and_diagnostics(
        rows,
        emitted_quarantines=emitted_quarantines,
        input_quarantined_ids=input_quarantined_ids,
        has_window_dimension=has_window_dim,
        uncollapsed_dup_count=uncollapsed_dup_count,
        dup_key_count=dup_key_rows,
        conflicting_outcome_count=conflicting_outcome_count,
    )

    result = DatasetQualityResult(
        schema_version=SCHEMA_VERSION,
        passed_checks=tuple(sorted(passed_checks)),
        failed_checks=tuple(sorted(failed_checks)),
        warning_checks=tuple(sorted(warning_checks)),
        quarantine_counts=dict(sorted(quarantine_counts.items())),
        invalid_example_ids=tuple(sorted(invalid_ids)),
        missingness_summary=missingness_summary,
        statistical_diagnostics=statistical_diagnostics,
        eligible=(len(failed_checks) == 0),
    )
    return result, emitted_quarantines


def audit_quality(
    examples_or_rows: Sequence[TrainingExample | HistoricalIssueRecord | Mapping[str, Any]] | pd.DataFrame,
    *,
    quarantined: Sequence[QuarantineRecord | Mapping[str, Any]] | None = None,
    identities: Sequence[CanonicalIPOIdentity | Mapping[str, Any]] | None = None,
    outcomes: Sequence[OutcomeLabel | Mapping[str, Any]] | None = None,
    allow_archival_baseline: bool = False,
) -> DatasetQualityResult:
    """Audit dataset integrity and compute read-only descriptive quality diagnostics."""
    result, _ = audit_quality_with_quarantines(
        examples_or_rows,
        quarantined=quarantined,
        identities=identities,
        outcomes=outcomes,
        allow_archival_baseline=allow_archival_baseline,
    )
    return result


__all__ = [
    "audit_quality",
    "audit_quality_with_quarantines",
]
