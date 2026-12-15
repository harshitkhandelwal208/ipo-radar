"""Task 09A.5 — Fail-closed temporal, target, lineage, and cross-fold leakage audit.

Enforces strict point-in-time causality, layer separation (`LABEL_COLUMNS` / `DIAGNOSTIC_COLUMNS`),
retired GMP prohibition, `FeatureProvenance` lineage verification, numeric/rank target-alias
detection (`|corr| >= 0.9999` or exact equality), and cross-fold IPO isolation.
"""
from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, time
import math
from typing import Any

import numpy as np
import pandas as pd

from ipo_radar.data.exchange_native.contracts import (
    DIAGNOSTIC_COLUMNS,
    IST,
    LABEL_COLUMNS,
    PROHIBITED_FEATURE_TOKENS,
    SCHEMA_VERSION,
    FeatureProvenance,
    LeakageAuditResult,
    OutcomeLabel,
    TrainingExample,
    ensure_aware_utc,
)
from ipo_radar.model import cutoffs

PRE_CLOSE_WINDOWS: frozenset[str] = frozenset({
    "pre_open",
    "opening_day",
    "day1",
    "day2",
    "closing_intraday",
})
POST_CLOSE_WINDOWS: frozenset[str] = frozenset({"close", "pre_listing"})

FINAL_SUBSCRIPTION_COLUMNS: frozenset[str] = frozenset({
    "sub_qib",
    "sub_nii",
    "sub_snii",
    "sub_bnii",
    "sub_retail",
    "sub_employee",
    "sub_shareholder",
    "sub_total",
})

RETIRED_GMP_ALIASES: tuple[str, ...] = (
    "gmp",
    "grey_market",
    "gray_market",
    "grey_mkt",
    "gray_mkt",
    "kostak",
    "subject_to_sauda",
    "unofficial_premium",
    "kerb_premium",
    "kerb_price",
    "implied_listing_gain",
)

ROLLING_FEATURE_PREFIXES: tuple[str, ...] = (
    "rolling_",
    "peer_",
    "recent_ipo_",
    "sector_recent_",
    "market_heat_",
)

NUMERIC_ALIAS_TARGETS: tuple[str, ...] = (
    "list_open_gain_pct",
    "list_close_gain_pct",
    "list_high_gain_pct",
    "list_low_gain_pct",
    "px_open",
    "px_close",
    "reconstructed_open_gain_pct",
    "label_positive",
)

RANK_ALIAS_TARGETS: tuple[str, ...] = (
    "list_open_gain_pct",
    "list_close_gain_pct",
    "px_open",
    "px_close",
)

TARGET_CORRELATION_THRESHOLD = 0.9999
NSE_SESSION_CLOSE_IST = time(15, 30)

_LABEL_COLS_LOWER = frozenset(c.lower() for c in LABEL_COLUMNS)
_DIAGNOSTIC_COLS_LOWER = frozenset(c.lower() for c in DIAGNOSTIC_COLUMNS)

_TEMPORAL_PROHIBITED_TOKENS = frozenset({"post_listing", "idx_ret_issue_window"})
_TARGET_PROHIBITED_TOKENS = frozenset(PROHIBITED_FEATURE_TOKENS) - _TEMPORAL_PROHIBITED_TOKENS


@dataclass
class _AuditRow:
    row_idx: int
    canonical_ipo_id: str | None
    window: str | None
    cutoff_utc: datetime | None
    cutoff_ist_date: date | None
    cutoff_ist_time: time | None
    open_date: date | None
    close_date: date | None
    listing_date: date | None
    features: dict[str, Any]
    provenance: dict[str, FeatureProvenance]
    raw_evidence: Mapping[str, Any]
    normalized_evidence: Mapping[str, Any]
    identity: Mapping[str, Any] | Any | None
    outcome: Mapping[str, Any] | OutcomeLabel | None
    eligible: bool
    diagnostics: Mapping[str, Any]
    fold: str | None
    fold_cutoff_utc: datetime | None
    extra_meta: dict[str, Any]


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


def _finite_float(val: Any) -> float | None:
    if _is_missing(val) or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _get_field(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _safe_parse_utc(ts: Any, name: str) -> tuple[datetime | None, str | None]:
    if _is_missing(ts):
        return None, None
    try:
        dt = ensure_aware_utc(ts, name=name)
        return dt, None
    except (TypeError, ValueError) as exc:
        return None, f"{name}: {exc}"


def _coerce_prov_map(
    raw_prov: Any,
) -> dict[str, FeatureProvenance]:
    if not raw_prov or not isinstance(raw_prov, Mapping):
        return {}
    out: dict[str, FeatureProvenance] = {}
    for k, v in raw_prov.items():
        if isinstance(v, FeatureProvenance):
            out[str(k)] = v
        elif isinstance(v, Mapping):
            out[str(k)] = FeatureProvenance(
                feature_name=str(v.get("feature_name") or k),
                value=v.get("value"),
                input_observation_ids=tuple(v.get("input_observation_ids") or ()),
                provider=str(v.get("provider") or ""),
                exchange_scope=str(v.get("exchange_scope") or ""),
                calculation_version=str(v.get("calculation_version") or ""),
                cutoff_utc=v.get("cutoff_utc"),
                first_available_utc=v.get("first_available_utc"),
                formula=str(v.get("formula") or ""),
                missing_reason=v.get("missing_reason"),
                eligible=bool(v.get("eligible", False)),
            )
    return out


def _resolve_row_provenance(
    row_idx: int,
    ipo_id: str | None,
    window: str | None,
    feature_provenance: Any,
    embedded_prov: Any,
) -> dict[str, FeatureProvenance]:
    merged = _coerce_prov_map(embedded_prov)
    if feature_provenance is None:
        return merged
    if isinstance(feature_provenance, Sequence) and not isinstance(feature_provenance, (str, bytes)):
        if row_idx < len(feature_provenance):
            merged.update(_coerce_prov_map(feature_provenance[row_idx]))
        return merged
    if isinstance(feature_provenance, Mapping):
        if ipo_id and window and (ipo_id, window) in feature_provenance:
            merged.update(_coerce_prov_map(feature_provenance[(ipo_id, window)]))
        elif ipo_id and ipo_id in feature_provenance:
            val = feature_provenance[ipo_id]
            if isinstance(val, Mapping) and not isinstance(val, FeatureProvenance):
                merged.update(_coerce_prov_map(val))
        else:
            # Flat {feature_name: FeatureProvenance} shared across rows
            if any(isinstance(v, FeatureProvenance) or (isinstance(v, Mapping) and "formula" in v) for v in feature_provenance.values()):
                merged.update(_coerce_prov_map(feature_provenance))
    return merged


def _resolve_fold_for_row(
    row_idx: int,
    ipo_id: str | None,
    fold_assignments: Any,
    diag: Mapping[str, Any],
    lbl: Mapping[str, Any] | OutcomeLabel | None,
) -> tuple[str | None, Any]:
    fold_val = _get_field(diag, "fold") or _get_field(diag, "fold_id") or _get_field(diag, "split")
    fold_cut = _get_field(diag, "fold_cutoff_utc")
    if fold_val is None and lbl is not None:
        fold_val = _get_field(lbl, "fold") or _get_field(lbl, "fold_id") or _get_field(lbl, "split")
    if fold_cut is None and lbl is not None:
        fold_cut = _get_field(lbl, "fold_cutoff_utc")

    if fold_assignments is None:
        return (str(fold_val) if not _is_missing(fold_val) else None), fold_cut

    if isinstance(fold_assignments, Sequence) and not isinstance(fold_assignments, (str, bytes)):
        if row_idx < len(fold_assignments):
            entry = fold_assignments[row_idx]
            if isinstance(entry, Mapping):
                fv = entry.get("fold") or entry.get("fold_id") or entry.get("split")
                fc = entry.get("fold_cutoff_utc") or entry.get("cutoff_utc") or fold_cut
                return (str(fv) if not _is_missing(fv) else None), fc
            return (str(entry) if not _is_missing(entry) else None), fold_cut
        return None, fold_cut

    if isinstance(fold_assignments, Mapping):
        if fold_cut is None:
            fold_cut = fold_assignments.get("fold_cutoff_utc")
        if ipo_id and ipo_id in fold_assignments:
            entry = fold_assignments[ipo_id]
            if isinstance(entry, Mapping):
                fv = entry.get("fold") or entry.get("fold_id") or entry.get("split")
                fc = entry.get("fold_cutoff_utc") or entry.get("cutoff_utc") or fold_cut
                return (str(fv) if not _is_missing(fv) else None), fc
            return (str(entry) if not _is_missing(entry) else None), fold_cut
        # Also support {"train": [...ids...], "test": [...ids...]}
        if ipo_id:
            for fk, members in fold_assignments.items():
                if fk == "fold_cutoff_utc":
                    continue
                if isinstance(members, (list, tuple, set, frozenset)) and ipo_id in members:
                    return str(fk), fold_cut
    return (str(fold_val) if not _is_missing(fold_val) else None), fold_cut


def _extract_label_records(
    label_frame: pd.DataFrame | Sequence[OutcomeLabel | Mapping[str, Any]] | None,
    n_rows: int,
) -> list[dict[str, Any] | None]:
    if label_frame is None:
        return [None] * n_rows
    if isinstance(label_frame, pd.DataFrame):
        records = label_frame.to_dict(orient="records")
    elif isinstance(label_frame, Iterable):
        records = [
            (item.to_dict() if hasattr(item, "to_dict") else dict(item))  # type: ignore[arg-type]
            for item in label_frame
        ]
    else:
        raise TypeError(f"label_frame must be DataFrame or iterable, got {type(label_frame).__name__}")
    if len(records) < n_rows:
        records.extend([None] * (n_rows - len(records)))
    return records[:n_rows]


def _build_audit_rows(
    examples_or_frame: Sequence[TrainingExample | Mapping[str, Any]] | pd.DataFrame,
    *,
    feature_provenance: Any = None,
    label_frame: pd.DataFrame | Sequence[OutcomeLabel | Mapping[str, Any]] | None = None,
    fold_assignments: Any = None,
) -> tuple[list[_AuditRow], list[str]]:
    parse_errors: list[str] = []
    rows: list[_AuditRow] = []

    if isinstance(examples_or_frame, pd.DataFrame):
        df = examples_or_frame
        lbl_records = _extract_label_records(label_frame, len(df))
        col_names = [str(c) for c in df.columns]
        raw_records = df.to_dict(orient="records")
        for idx, raw_feat in enumerate(raw_records):
            lbl = lbl_records[idx] or {}
            ipo_id_raw = lbl.get("canonical_ipo_id") or lbl.get("ipo_id") or raw_feat.get("canonical_ipo_id")
            ipo_id = str(ipo_id_raw) if not _is_missing(ipo_id_raw) else None
            win_raw = lbl.get("window") or raw_feat.get("window")
            window = str(win_raw) if not _is_missing(win_raw) else None
            cut_dt, cut_err = _safe_parse_utc(lbl.get("cutoff_utc") or raw_feat.get("cutoff_utc"), "cutoff_utc")
            if cut_err:
                parse_errors.append(f"row={idx} {cut_err}")
            cut_ist = cut_dt.astimezone(IST) if cut_dt is not None else None
            prov = _resolve_row_provenance(idx, ipo_id, window, feature_provenance, None)
            fold_val, raw_fold_cut = _resolve_fold_for_row(idx, ipo_id, fold_assignments, {}, lbl)
            fold_cut_dt, fc_err = _safe_parse_utc(raw_fold_cut, "fold_cutoff_utc")
            if fc_err:
                parse_errors.append(f"row={idx} {fc_err}")
            elig_raw = lbl.get("eligible")
            eligible = True if _is_missing(elig_raw) else bool(elig_raw)
            rows.append(
                _AuditRow(
                    row_idx=idx,
                    canonical_ipo_id=ipo_id,
                    window=window,
                    cutoff_utc=cut_dt,
                    cutoff_ist_date=cut_ist.date() if cut_ist is not None else None,
                    cutoff_ist_time=cut_ist.time() if cut_ist is not None else None,
                    open_date=cutoffs.coerce_date(lbl.get("open_date")),
                    close_date=cutoffs.coerce_date(lbl.get("close_date")),
                    listing_date=cutoffs.coerce_date(lbl.get("listing_date")),
                    features={str(c): raw_feat[c] for c in col_names},
                    provenance=prov,
                    raw_evidence={},
                    normalized_evidence={},
                    identity=None,
                    outcome=lbl if lbl else raw_feat,
                    eligible=eligible,
                    diagnostics=lbl,
                    fold=fold_val,
                    fold_cutoff_utc=fold_cut_dt,
                    extra_meta=lbl,
                )
            )
        return rows, parse_errors

    if not isinstance(examples_or_frame, Iterable) or isinstance(examples_or_frame, (str, bytes, Mapping)):
        raise TypeError("examples_or_frame must be a DataFrame or sequence of TrainingExample/mappings")

    items = list(examples_or_frame)
    lbl_records = _extract_label_records(label_frame, len(items))
    for idx, item in enumerate(items):
        lbl_override = lbl_records[idx]
        if isinstance(item, TrainingExample):
            ipo_id = item.canonical_ipo_id
            window = item.window or item.cutoff.window
            cut_dt, cut_err = _safe_parse_utc(item.cutoff.cutoff_utc, "cutoff_utc")
            open_d = cutoffs.coerce_date(item.identity.open_date)
            close_d = cutoffs.coerce_date(item.identity.close_date)
            list_d = cutoffs.coerce_date(item.identity.listing_date)
            features = dict(item.features)
            embedded_prov = item.feature_provenance
            raw_ev = item.raw_evidence
            norm_ev = item.normalized_evidence
            ident = item.identity
            outcome = lbl_override if lbl_override is not None else item.outcome
            eligible = bool(item.eligibility.eligible)
            diag = item.diagnostics
        elif isinstance(item, Mapping):
            # Support TrainingExample-like dicts or flat feature dicts
            is_structured = "features" in item or "cutoff" in item or "identity" in item
            ident = item.get("identity")
            cut_obj = item.get("cutoff")
            elig_obj = item.get("eligibility")
            diag = item.get("diagnostics") if isinstance(item.get("diagnostics"), Mapping) else {}
            ipo_id_raw = item.get("canonical_ipo_id") or _get_field(ident, "canonical_ipo_id") or (lbl_override or {}).get("canonical_ipo_id")
            ipo_id = str(ipo_id_raw) if not _is_missing(ipo_id_raw) else None
            win_raw = item.get("window") or _get_field(cut_obj, "window") or (lbl_override or {}).get("window")
            window = str(win_raw) if not _is_missing(win_raw) else None
            raw_cut_utc = _get_field(cut_obj, "cutoff_utc") or item.get("cutoff_utc") or (lbl_override or {}).get("cutoff_utc")
            cut_dt, cut_err = _safe_parse_utc(raw_cut_utc, "cutoff_utc")
            open_d = cutoffs.coerce_date(_get_field(ident, "open_date") or item.get("open_date") or (lbl_override or {}).get("open_date"))
            close_d = cutoffs.coerce_date(_get_field(ident, "close_date") or item.get("close_date") or (lbl_override or {}).get("close_date"))
            list_d = cutoffs.coerce_date(_get_field(ident, "listing_date") or item.get("listing_date") or (lbl_override or {}).get("listing_date"))
            features = dict(item.get("features") or {}) if is_structured else {str(k): v for k, v in item.items()}
            embedded_prov = item.get("feature_provenance")
            raw_ev = item.get("raw_evidence") if isinstance(item.get("raw_evidence"), Mapping) else {}
            norm_ev = item.get("normalized_evidence") if isinstance(item.get("normalized_evidence"), Mapping) else {}
            outcome = lbl_override if lbl_override is not None else item.get("outcome")
            elig_raw = _get_field(elig_obj, "eligible")
            eligible = bool(elig_raw) if elig_raw is not None else True
        else:
            raise TypeError(f"Unsupported example entry type: {type(item).__name__}")

        if cut_err:
            parse_errors.append(f"row={idx} ipo={ipo_id} {cut_err}")
        cut_ist = cut_dt.astimezone(IST) if cut_dt is not None else None
        prov = _resolve_row_provenance(idx, ipo_id, window, feature_provenance, embedded_prov)
        fold_val, raw_fold_cut = _resolve_fold_for_row(idx, ipo_id, fold_assignments, diag, lbl_override)
        fold_cut_dt, fc_err = _safe_parse_utc(raw_fold_cut, "fold_cutoff_utc")
        if fc_err:
            parse_errors.append(f"row={idx} ipo={ipo_id} {fc_err}")
        rows.append(
            _AuditRow(
                row_idx=idx,
                canonical_ipo_id=ipo_id,
                window=window,
                cutoff_utc=cut_dt,
                cutoff_ist_date=cut_ist.date() if cut_ist is not None else None,
                cutoff_ist_time=cut_ist.time() if cut_ist is not None else None,
                open_date=open_d,
                close_date=close_d,
                listing_date=list_d,
                features=features,
                provenance=prov,
                raw_evidence=raw_ev,
                normalized_evidence=norm_ev,
                identity=ident,
                outcome=outcome,
                eligible=eligible,
                diagnostics=diag,
                fold=fold_val,
                fold_cutoff_utc=fold_cut_dt,
                extra_meta=lbl_override or {},
            )
        )
    return rows, parse_errors


def _add_violation(
    violations: list[dict[str, Any]],
    *,
    kind: str,
    code: str,
    detail: str,
    row: _AuditRow | None = None,
    feature: str | None = None,
) -> None:
    violations.append({
        "kind": kind,
        "code": code,
        "detail": detail,
        "row_idx": row.row_idx if row is not None else None,
        "canonical_ipo_id": row.canonical_ipo_id if row is not None else None,
        "window": row.window if row is not None else None,
        "feature": feature,
    })


def _match_prohibited_token(name: str) -> tuple[str | None, str | None]:
    """Return `(token, category)` if `name` violates prohibited column/token rules."""
    low = name.lower()
    if low in _LABEL_COLS_LOWER:
        return name, "label_column"
    if low in _DIAGNOSTIC_COLS_LOWER:
        return name, "diagnostic_column"
    for alias in RETIRED_GMP_ALIASES:
        if alias in low:
            return alias, "retired_gmp_alias"
    for tok in PROHIBITED_FEATURE_TOKENS:
        if tok in low:
            cat = "temporal_prohibited_token" if tok in _TEMPORAL_PROHIBITED_TOKENS else "prohibited_token"
            return tok, cat
    return None, None


def _collect_evidence_records(container: Mapping[str, Any]) -> list[tuple[str, Mapping[str, Any] | Any]]:
    records: list[tuple[str, Mapping[str, Any] | Any]] = []
    if not container:
        return records
    for key in ("observations", "selected_observations", "filings", "selected_filings", "historical_records", "identities"):
        val = container.get(key)
        if isinstance(val, Sequence) and not isinstance(val, (str, bytes)):
            for item in val:
                records.append((key, item))
        elif val is not None and not isinstance(val, (str, bytes, int, float, bool)):
            records.append((key, val))
    return records


def _check_evidence_record_clocks(
    rec_kind: str,
    rec: Any,
    *,
    cutoff_utc: datetime,
    row: _AuditRow,
    violations: list[dict[str, Any]],
) -> datetime | None:
    """Validate all multi-clock timestamps on an observation, filing, or historical record."""
    rec_id = str(
        _get_field(rec, "observation_id")
        or _get_field(rec, "filing_id")
        or _get_field(rec, "record_id")
        or rec_kind
    )
    ts_fields = (
        "source_time_utc",
        "source_time",
        "publication_time_utc",
        "published_at_utc",
        "published_at",
        "collected_at_utc",
        "received_at",
        "available_at_utc",
        "available_at",
        "first_available_utc",
        "revision_time_utc",
        "decision_timestamp",
    )
    parsed: dict[str, datetime] = {}
    for tf in ts_fields:
        raw = _get_field(rec, tf)
        dt, err = _safe_parse_utc(raw, tf)
        if err:
            _add_violation(
                violations,
                kind="temporal",
                code="unparseable_evidence_timestamp",
                detail=f"{rec_kind}({rec_id}) has unparseable {err}",
                row=row,
            )
            continue
        if dt is not None:
            parsed[tf] = dt
            if dt > cutoff_utc:
                code = "post_cutoff_revision_used" if "revision" in tf else "evidence_after_cutoff"
                _add_violation(
                    violations,
                    kind="temporal",
                    code=code,
                    detail=f"{rec_kind}({rec_id}) {tf}={dt.isoformat()} > cutoff_utc={cutoff_utc.isoformat()}",
                    row=row,
                )

    src_dt = parsed.get("source_time_utc") or parsed.get("source_time")
    pub_dt = parsed.get("publication_time_utc") or parsed.get("published_at_utc") or parsed.get("published_at")
    avail_dt = parsed.get("available_at_utc") or parsed.get("available_at") or parsed.get("first_available_utc")
    rev_dt = parsed.get("revision_time_utc")

    if src_dt is not None and avail_dt is not None and src_dt > avail_dt:
        _add_violation(
            violations,
            kind="temporal",
            code="backdated_availability_clock",
            detail=f"{rec_kind}({rec_id}) source_time={src_dt.isoformat()} > available_at={avail_dt.isoformat()}",
            row=row,
        )
    if pub_dt is not None and avail_dt is not None and pub_dt > avail_dt:
        _add_violation(
            violations,
            kind="temporal",
            code="filing_available_before_published",
            detail=f"{rec_kind}({rec_id}) published_at={pub_dt.isoformat()} > available_at={avail_dt.isoformat()}",
            row=row,
        )
    effective_dts = [d for d in (avail_dt, rev_dt) if d is not None]
    return max(effective_dts) if effective_dts else None


def _check_temporal_and_lineage_for_row(
    row: _AuditRow,
    *,
    strict: bool,
    violations: list[dict[str, Any]],
) -> None:
    if row.cutoff_utc is None:
        if strict and row.eligible:
            _add_violation(
                violations,
                kind="temporal",
                code="missing_cutoff_utc",
                detail="eligible row is missing cutoff_utc for temporal verification",
                row=row,
            )
    else:
        # 1. Identity decision timestamp check
        if row.identity is not None:
            dec_raw = _get_field(row.identity, "decision_timestamp")
            dec_dt, dec_err = _safe_parse_utc(dec_raw, "decision_timestamp")
            if dec_err:
                _add_violation(
                    violations,
                    kind="temporal",
                    code="unparseable_identity_timestamp",
                    detail=dec_err,
                    row=row,
                )
            elif dec_dt is not None and dec_dt > row.cutoff_utc:
                _add_violation(
                    violations,
                    kind="temporal",
                    code="identity_decision_after_cutoff",
                    detail=f"identity.decision_timestamp={dec_dt.isoformat()} > cutoff_utc={row.cutoff_utc.isoformat()}",
                    row=row,
                )

        # 2. Evidence clock checks
        obs_effective_avail: dict[str, datetime] = {}
        referenced_ids: set[str] = set()
        for prov in row.provenance.values():
            referenced_ids.update(prov.input_observation_ids)

        # Top-level timestamps on raw/normalized evidence containers
        for label_name, container in (("normalized_evidence", row.normalized_evidence), ("raw_evidence", row.raw_evidence)):
            if not container:
                continue
            for tf in ("first_available_utc", "available_at_utc", "published_at_utc", "source_time_utc", "revision_time_utc"):
                if tf in container and container.get(tf) is not None:
                    dt, err = _safe_parse_utc(container.get(tf), f"{label_name}.{tf}")
                    if err:
                        _add_violation(violations, kind="temporal", code="unparseable_evidence_timestamp", detail=err, row=row)
                    elif dt is not None and dt > row.cutoff_utc:
                        _add_violation(
                            violations,
                            kind="temporal",
                            code="evidence_after_cutoff",
                            detail=f"{label_name}.{tf}={dt.isoformat()} > cutoff_utc={row.cutoff_utc.isoformat()}",
                            row=row,
                        )

        # Always check normalized_evidence records; check raw_evidence records if referenced OR no normalized_evidence pool exists
        norm_records = _collect_evidence_records(row.normalized_evidence)
        for rk, rec in norm_records:
            eff = _check_evidence_record_clocks(rk, rec, cutoff_utc=row.cutoff_utc, row=row, violations=violations)
            rid = _get_field(rec, "observation_id") or _get_field(rec, "filing_id")
            if rid and eff is not None:
                obs_effective_avail[str(rid)] = eff

        raw_records = _collect_evidence_records(row.raw_evidence)
        has_norm_pool = bool(norm_records)
        for rk, rec in raw_records:
            rid = _get_field(rec, "observation_id") or _get_field(rec, "filing_id")
            is_referenced = bool(rid and str(rid) in referenced_ids)
            if not has_norm_pool or is_referenced:
                eff = _check_evidence_record_clocks(f"raw.{rk}", rec, cutoff_utc=row.cutoff_utc, row=row, violations=violations)
                if rid and eff is not None:
                    obs_effective_avail[str(rid)] = max(obs_effective_avail.get(str(rid), eff), eff)

        # 3. Market index same-day / post-cutoff context check
        ctx_sources = (
            row.diagnostics,
            row.extra_meta,
            row.normalized_evidence.get("market_context") if isinstance(row.normalized_evidence.get("market_context"), Mapping) else {},
            row.raw_evidence.get("market_context") if isinstance(row.raw_evidence.get("market_context"), Mapping) else {},
        )
        for src in ctx_sources:
            if not src:
                continue
            raw_idx_d = src.get("idx_last_date") or src.get("context_as_of") or src.get("market_context_as_of")
            idx_d = cutoffs.coerce_date(raw_idx_d)
            if idx_d is not None:
                if row.open_date is not None and idx_d >= row.open_date:
                    _add_violation(
                        violations,
                        kind="temporal",
                        code="same_day_or_future_index_context",
                        detail=f"idx_last_date={idx_d.isoformat()} >= open_date={row.open_date.isoformat()} IST",
                        row=row,
                    )
                if row.cutoff_ist_date is not None:
                    if idx_d > row.cutoff_ist_date:
                        _add_violation(
                            violations,
                            kind="temporal",
                            code="future_index_context_date",
                            detail=f"idx_last_date={idx_d.isoformat()} > cutoff_ist_date={row.cutoff_ist_date.isoformat()}",
                            row=row,
                        )
                    elif idx_d == row.cutoff_ist_date and row.cutoff_ist_time is not None and row.cutoff_ist_time < NSE_SESSION_CLOSE_IST:
                        _add_violation(
                            violations,
                            kind="temporal",
                            code="incomplete_session_index_close",
                            detail=f"idx_last_date={idx_d.isoformat()} used at {row.cutoff_ist_time} IST before 15:30 IST close",
                            row=row,
                        )

        # 4. Rolling contextual feature future-outcome check
        rolling_sources = (
            row.diagnostics,
            row.extra_meta,
            row.normalized_evidence.get("rolling_context") if isinstance(row.normalized_evidence.get("rolling_context"), Mapping) else {},
        )
        for src in rolling_sources:
            if not src:
                continue
            for key in ("rolling_context_cutoff_utc", "peer_outcome_available_utc", "latest_peer_outcome_utc"):
                if src.get(key) is not None:
                    p_dt, err = _safe_parse_utc(src.get(key), key)
                    if err:
                        _add_violation(violations, kind="temporal", code="unparseable_rolling_timestamp", detail=err, row=row)
                    elif p_dt is not None and p_dt > row.cutoff_utc:
                        _add_violation(
                            violations,
                            kind="temporal",
                            code="future_ipo_outcome_in_rolling_feature",
                            detail=f"{key}={p_dt.isoformat()} > cutoff_utc={row.cutoff_utc.isoformat()}",
                            row=row,
                        )
            peer_list = src.get("peer_outcomes")
            if isinstance(peer_list, Sequence) and not isinstance(peer_list, (str, bytes)):
                for peer in peer_list:
                    p_avail_raw = _get_field(peer, "outcome_available_utc")
                    p_avail, _ = _safe_parse_utc(p_avail_raw, "peer.outcome_available_utc")
                    if p_avail is None:
                        p_avail = cutoffs.listing_outcome_available_utc(_get_field(peer, "listing_date"))
                    if p_avail is not None and p_avail > row.cutoff_utc:
                        _add_violation(
                            violations,
                            kind="temporal",
                            code="future_ipo_outcome_in_rolling_feature",
                            detail=f"peer outcome_available_utc={p_avail.isoformat()} > cutoff_utc={row.cutoff_utc.isoformat()}",
                            row=row,
                        )

        # 5. FeatureProvenance causal + lineage checks
        for fname, prov in row.provenance.items():
            if prov.first_available_utc is not None:
                fa_dt, fa_err = _safe_parse_utc(prov.first_available_utc, f"provenance[{fname}].first_available_utc")
                if fa_err:
                    _add_violation(violations, kind="lineage", code="unparseable_provenance_timestamp", detail=fa_err, row=row, feature=fname)
                elif fa_dt is not None:
                    if fa_dt > row.cutoff_utc:
                        _add_violation(
                            violations,
                            kind="temporal",
                            code="feature_available_after_cutoff",
                            detail=f"{fname} first_available_utc={fa_dt.isoformat()} > cutoff_utc={row.cutoff_utc.isoformat()}",
                            row=row,
                            feature=fname,
                        )
                    for obs_id in prov.input_observation_ids:
                        obs_dt = obs_effective_avail.get(obs_id)
                        if obs_dt is not None and fa_dt < obs_dt:
                            _add_violation(
                                violations,
                                kind="temporal",
                                code="late_availability_backdated_in_provenance",
                                detail=f"{fname} first_available_utc={fa_dt.isoformat()} < input({obs_id}) effective availability {obs_dt.isoformat()}",
                                row=row,
                                feature=fname,
                            )

            if prov.cutoff_utc is not None:
                pc_dt, pc_err = _safe_parse_utc(prov.cutoff_utc, f"provenance[{fname}].cutoff_utc")
                if pc_err:
                    _add_violation(violations, kind="lineage", code="unparseable_provenance_cutoff", detail=pc_err, row=row, feature=fname)
                elif pc_dt is not None and pc_dt > row.cutoff_utc:
                    _add_violation(
                        violations,
                        kind="temporal",
                        code="provenance_cutoff_exceeds_row_cutoff",
                        detail=f"{fname} prov.cutoff_utc={pc_dt.isoformat()} > row cutoff_utc={row.cutoff_utc.isoformat()}",
                        row=row,
                        feature=fname,
                    )

    # Lineage checks independent of cutoff_utc
    for fname, prov in row.provenance.items():
        formula_low = prov.formula.lower()
        prov_low = prov.provider.lower()
        is_explicit_prohibition = formula_low.startswith("prohibited_before_close:") and prov.value is None and not prov.eligible

        if not is_explicit_prohibition:
            for bad_tok in (*PROHIBITED_FEATURE_TOKENS, *RETIRED_GMP_ALIASES, *LABEL_COLUMNS):
                if bad_tok.lower() in formula_low:
                    _add_violation(
                        violations,
                        kind="lineage",
                        code="prohibited_source_in_formula",
                        detail=f"feature '{fname}' formula '{prov.formula}' references prohibited token '{bad_tok}'",
                        row=row,
                        feature=fname,
                    )
                    break

        for bad_tok in (*RETIRED_GMP_ALIASES, "post_listing", "outcome"):
            if bad_tok in prov_low:
                _add_violation(
                    violations,
                    kind="lineage",
                    code="prohibited_provider_in_lineage",
                    detail=f"feature '{fname}' provider '{prov.provider}' is prohibited",
                    row=row,
                    feature=fname,
                )
                break

        if fname in row.features:
            fval = row.features[fname]
            ff = _finite_float(fval)
            pf = _finite_float(prov.value)
            if ff is not None and pf is not None and not math.isclose(ff, pf, rel_tol=1e-7, abs_tol=1e-9):
                _add_violation(
                    violations,
                    kind="lineage",
                    code="provenance_value_mismatch",
                    detail=f"feature '{fname}' value={ff} disagrees with provenance.value={pf}",
                    row=row,
                    feature=fname,
                )

    # 6. Pre-close window feature & formula guards
    if row.window in PRE_CLOSE_WINDOWS:
        for fname, fval in row.features.items():
            low = fname.lower()
            has_val = not _is_missing(fval)
            if low == "issue_price" and has_val:
                _add_violation(
                    violations,
                    kind="temporal",
                    code="issue_price_in_pre_close_window",
                    detail=f"issue_price={fval!r} is forbidden in pre-close window '{row.window}'",
                    row=row,
                    feature=fname,
                )
            if (
                low in FINAL_SUBSCRIPTION_COLUMNS
                or low.startswith("final_sub_")
                or low.startswith("sub_final_")
                or low.endswith("_final_sub")
            ) and has_val:
                _add_violation(
                    violations,
                    kind="temporal",
                    code="final_subscription_in_pre_close_window",
                    detail=f"final subscription '{fname}'={fval!r} leaked into pre-close window '{row.window}'",
                    row=row,
                    feature=fname,
                )
            if low == "idx_ret_issue_window" and has_val:
                _add_violation(
                    violations,
                    kind="temporal",
                    code="issue_window_index_return_before_close",
                    detail=f"idx_ret_issue_window leaked into pre-close window '{row.window}'",
                    row=row,
                    feature=fname,
                )
            if row.window == "pre_open" and has_val and (
                low.startswith("sub_") or low.startswith("d1_") or low.startswith("closing_day_") or low.startswith("final_hour_")
            ):
                _add_violation(
                    violations,
                    kind="temporal",
                    code="bidding_subscription_in_pre_open",
                    detail=f"subscription feature '{fname}'={fval!r} non-null in pre_open window",
                    row=row,
                    feature=fname,
                )
            if row.window in {"opening_day", "day1"} and has_val and (
                low.startswith("d1_to_d2_change_")
                or low.endswith("_d2")
                or low.endswith("_d3")
                or low.startswith("closing_day_change_")
                or low.startswith("final_hour_change_")
            ):
                _add_violation(
                    violations,
                    kind="temporal",
                    code="future_bidding_day_feature_in_day1",
                    detail=f"feature '{fname}'={fval!r} leaked into '{row.window}'",
                    row=row,
                    feature=fname,
                )
            if row.window == "day2" and has_val and (low.endswith("_d3") or low.startswith("final_hour_change_")):
                _add_violation(
                    violations,
                    kind="temporal",
                    code="future_bidding_day_feature_in_day2",
                    detail=f"feature '{fname}'={fval!r} leaked into 'day2'",
                    row=row,
                    feature=fname,
                )
            if row.window == "closing_intraday" and has_val and low.startswith("final_hour_change_"):
                _add_violation(
                    violations,
                    kind="temporal",
                    code="final_hour_change_in_closing_intraday",
                    detail=f"final_hour_change feature '{fname}' leaked into 14:00 IST closing_intraday",
                    row=row,
                    feature=fname,
                )

        # Also inspect provenance formulas for hidden issue_price / final_sub usage in pre-close
        for fname, prov in row.provenance.items():
            formula_low = prov.formula.lower()
            is_explicit_prohibition = formula_low.startswith("prohibited_before_close:") and prov.value is None and not prov.eligible
            if is_explicit_prohibition:
                continue
            if "issue_price" in formula_low and (prov.value is not None or prov.eligible):
                _add_violation(
                    violations,
                    kind="temporal",
                    code="issue_price_lineage_in_pre_close_window",
                    detail=f"feature '{fname}' uses issue_price in formula '{prov.formula}' during '{row.window}'",
                    row=row,
                    feature=fname,
                )
            if any(marker in formula_low for marker in ("final_subscription", "final_sub", "close_sub")):
                _add_violation(
                    violations,
                    kind="temporal",
                    code="final_subscription_lineage_in_pre_close_window",
                    detail=f"feature '{fname}' uses final subscription in formula '{prov.formula}' during '{row.window}'",
                    row=row,
                    feature=fname,
                )


def _extract_target_vectors(rows: list[_AuditRow]) -> dict[str, np.ndarray]:
    n = len(rows)
    targets: dict[str, list[float]] = {k: [math.nan] * n for k in NUMERIC_ALIAS_TARGETS}
    for i, row in enumerate(rows):
        out = row.outcome
        if out is None:
            continue
        for key in NUMERIC_ALIAS_TARGETS:
            val = _get_field(out, key)
            fv = _finite_float(val)
            if fv is not None:
                targets[key][i] = fv
        # Derive px_open / px_close from issue_price if absent
        issue_px = _finite_float(_get_field(out, "issue_price") or row.extra_meta.get("issue_price"))
        open_g = _finite_float(_get_field(out, "list_open_gain_pct"))
        close_g = _finite_float(_get_field(out, "list_close_gain_pct"))
        if math.isnan(targets["px_open"][i]) and issue_px is not None and issue_px > 0 and open_g is not None:
            targets["px_open"][i] = issue_px * (1.0 + open_g / 100.0)
        if math.isnan(targets["px_close"][i]) and issue_px is not None and issue_px > 0 and close_g is not None:
            targets["px_close"][i] = issue_px * (1.0 + close_g / 100.0)
        if math.isnan(targets["label_positive"][i]) and open_g is not None:
            targets["label_positive"][i] = 1.0 if open_g > 0.0 else 0.0

    arrays: dict[str, np.ndarray] = {}
    for k, vals in targets.items():
        arr = np.asarray(vals, dtype=float)
        if np.isfinite(arr).sum() >= 2:
            arrays[k] = arr
    return arrays


def _check_numeric_target_aliases(
    rows: list[_AuditRow],
    feature_names: list[str],
    violations: list[dict[str, Any]],
) -> None:
    targets = _extract_target_vectors(rows)
    if not targets or not rows:
        return

    rank_targets: dict[str, np.ndarray] = {}
    for tname in RANK_ALIAS_TARGETS:
        if tname in targets:
            s = pd.Series(targets[tname])
            rank_targets[tname] = s.rank(method="average").to_numpy(dtype=float)

    for fname in feature_names:
        low = fname.lower()
        if low in _LABEL_COLS_LOWER or low in _DIAGNOSTIC_COLS_LOWER:
            continue
        x_vals = [_finite_float(r.features.get(fname)) for r in rows]
        x = np.asarray([v if v is not None else math.nan for v in x_vals], dtype=float)
        if np.isfinite(x).sum() < 2:
            continue

        flagged = False
        for tname, y in targets.items():
            mask = np.isfinite(x) & np.isfinite(y)
            n_pair = int(mask.sum())
            if n_pair < 2:
                continue
            xm, ym = x[mask], y[mask]
            if np.std(ym) > 0.0 and np.allclose(xm, ym, rtol=1e-9, atol=1e-9):
                _add_violation(
                    violations,
                    kind="target",
                    code="exact_target_alias",
                    detail=f"feature '{fname}' exactly equals target '{tname}' across {n_pair} rows",
                    feature=fname,
                )
                flagged = True
                break
            if n_pair >= 4 and np.std(xm) > 0.0 and np.std(ym) > 0.0:
                corr = float(np.corrcoef(xm, ym)[0, 1])
                if math.isfinite(corr) and abs(corr) >= TARGET_CORRELATION_THRESHOLD:
                    _add_violation(
                        violations,
                        kind="target",
                        code="near_identity_target_correlation",
                        detail=f"feature '{fname}' has |corr|={abs(corr):.6f} with '{tname}' across {n_pair} rows",
                        feature=fname,
                    )
                    flagged = True
                    break

        if flagged:
            continue

        for tname, y_full in targets.items():
            if tname not in RANK_ALIAS_TARGETS:
                continue
            mask = np.isfinite(x) & np.isfinite(y_full)
            n_pair = int(mask.sum())
            if n_pair < 4:
                continue
            xm = x[mask]
            yr = pd.Series(y_full[mask]).rank(method="average").to_numpy(dtype=float)
            if np.std(yr) > 0.0 and np.allclose(xm, yr, rtol=1e-9, atol=1e-9):
                _add_violation(
                    violations,
                    kind="target",
                    code="exact_target_rank_alias",
                    detail=f"feature '{fname}' matches rank({tname}) across {n_pair} rows",
                    feature=fname,
                )
                break
            if n_pair >= 8 and np.std(xm) > 0.0 and np.std(yr) > 0.0:
                xr = pd.Series(xm).rank(method="average").to_numpy(dtype=float)
                corr_r = float(np.corrcoef(xr, yr)[0, 1])
                if math.isfinite(corr_r) and abs(corr_r) >= TARGET_CORRELATION_THRESHOLD:
                    _add_violation(
                        violations,
                        kind="target",
                        code="monotonic_target_rank_alias",
                        detail=f"feature '{fname}' has rank |corr|={abs(corr_r):.6f} with '{tname}' across {n_pair} rows",
                        feature=fname,
                    )
                    break


def _check_cross_fold_isolation(
    rows: list[_AuditRow],
    violations: list[dict[str, Any]],
) -> None:
    folds_by_ipo: dict[str, set[str]] = {}
    for row in rows:
        if row.canonical_ipo_id and row.fold is not None:
            folds_by_ipo.setdefault(row.canonical_ipo_id, set()).add(row.fold)
        if row.fold_cutoff_utc is not None and row.outcome is not None:
            out_avail_raw = _get_field(row.outcome, "outcome_available_utc")
            out_avail_dt, _ = _safe_parse_utc(out_avail_raw, "outcome_available_utc")
            if out_avail_dt is None and row.listing_date is not None:
                out_avail_dt = cutoffs.listing_outcome_available_utc(row.listing_date)
            fold_low = (row.fold or "").lower()
            is_train_row = fold_low == "" or "train" in fold_low or fold_low.startswith("fold")
            if is_train_row and out_avail_dt is not None and out_avail_dt >= row.fold_cutoff_utc:
                _add_violation(
                    violations,
                    kind="temporal",
                    code="outcome_unavailable_at_fold_cutoff",
                    detail=(
                        f"training row outcome_available_utc={out_avail_dt.isoformat()} >= "
                        f"fold_cutoff_utc={row.fold_cutoff_utc.isoformat()}"
                    ),
                    row=row,
                )

    for ipo_id, folds in sorted(folds_by_ipo.items()):
        if len(folds) > 1:
            _add_violation(
                violations,
                kind="target",
                code="cross_fold_ipo_overlap",
                detail=f"canonical_ipo_id '{ipo_id}' appears in multiple folds: {sorted(folds)}",
                row=next((r for r in rows if r.canonical_ipo_id == ipo_id), None),
            )


def audit_leakage(
    examples_or_frame: Sequence[TrainingExample | Mapping[str, Any]] | pd.DataFrame,
    *,
    allowed_features: Collection[str] | None = None,
    feature_provenance: Mapping[str, FeatureProvenance] | Sequence[Mapping[str, FeatureProvenance]] | None = None,
    label_frame: pd.DataFrame | Sequence[OutcomeLabel | Mapping[str, Any]] | None = None,
    fold_assignments: Mapping[str, Any] | Sequence[Any] | None = None,
    strict: bool = True,
    require_verified_timestamps: bool = False,
) -> LeakageAuditResult:
    """Run fail-closed temporal, target, provenance lineage, and cross-fold leakage checks."""
    rows, parse_errors = _build_audit_rows(
        examples_or_frame,
        feature_provenance=feature_provenance,
        label_frame=label_frame,
        fold_assignments=fold_assignments,
    )

    violations: list[dict[str, Any]] = []
    for err in parse_errors:
        _add_violation(
            violations,
            kind="temporal",
            code="unparseable_cutoff_or_fold_timestamp",
            detail=err,
        )

    # Collect all feature names in deterministic order
    seen_features: dict[str, None] = {}
    for r in rows:
        for fname in r.features:
            seen_features.setdefault(fname, None)
    feature_names = list(seen_features.keys())

    allowed_set = set(allowed_features) if allowed_features is not None else None
    prohibited_cols: list[str] = []

    for fname in feature_names:
        tok, cat = _match_prohibited_token(fname)
        if tok is not None:
            prohibited_cols.append(fname)
            kind = "temporal" if cat == "temporal_prohibited_token" else "target"
            _add_violation(
                violations,
                kind=kind,
                code=f"prohibited_column_{cat}",
                detail=f"predictor column '{fname}' violates prohibited layer/token '{tok}'",
                feature=fname,
            )
            continue
        if allowed_set is not None and fname not in allowed_set:
            prohibited_cols.append(fname)
            _add_violation(
                violations,
                kind="lineage",
                code="unapproved_feature_not_in_allowlist",
                detail=f"predictor column '{fname}' is absent from explicit allowed_features allowlist",
                feature=fname,
            )

    unverified_archival_rows = 0
    for row in rows:
        _check_temporal_and_lineage_for_row(row, strict=strict, violations=violations)
        ev_cls = str(row.diagnostics.get("evidence_class") or "")
        avail_status = str(row.diagnostics.get("historical_availability_status") or "")
        is_unknown_archival = (
            ev_cls in ("historical_timestamp_unknown", "historical_final_only", "legacy_unknown")
            or avail_status == "unknown_historical_availability"
        )
        if is_unknown_archival:
            unverified_archival_rows += 1
            if require_verified_timestamps:
                _add_violation(
                    violations,
                    kind="temporal",
                    code="unknown_historical_availability_not_verified_pre_cutoff",
                    detail=(
                        f"row '{row.canonical_ipo_id or f'row:{row.row_idx}'}' has evidence_class='{ev_cls or avail_status}' "
                        "without verified historical source availability timestamp"
                    ),
                    row=row,
                )

    _check_numeric_target_aliases(rows, feature_names, violations)
    _check_cross_fold_isolation(rows, violations)

    temporal_count = sum(1 for v in violations if v["kind"] == "temporal")
    target_count = sum(1 for v in violations if v["kind"] == "target")
    lineage_count = sum(1 for v in violations if v["kind"] == "lineage")

    passed_checks: list[str] = []
    if not prohibited_cols:
        passed_checks.append("prohibited_columns_and_allowlist")
    if temporal_count == 0:
        if unverified_archival_rows == 0:
            passed_checks.append("temporal_causality")
            passed_checks.append("verified_precutoff_temporal_causality")
        else:
            passed_checks.append("temporal_causality_with_unverified_archival_metadata")
    if target_count == 0:
        passed_checks.append("target_and_alias_isolation")
    if lineage_count == 0:
        passed_checks.append("provenance_lineage")
    if not any(v["code"] in {"cross_fold_ipo_overlap", "outcome_unavailable_at_fold_cutoff"} for v in violations):
        passed_checks.append("cross_fold_isolation")

    return LeakageAuditResult(
        schema_version=SCHEMA_VERSION,
        passed=(len(violations) == 0),
        passed_checks=tuple(passed_checks),
        violations=tuple(violations),
        prohibited_columns_detected=tuple(sorted(set(prohibited_cols))),
        temporal_violation_count=temporal_count,
        target_violation_count=target_count,
        lineage_violation_count=lineage_count,
    )


__all__ = [
    "FINAL_SUBSCRIPTION_COLUMNS",
    "POST_CLOSE_WINDOWS",
    "PRE_CLOSE_WINDOWS",
    "RETIRED_GMP_ALIASES",
    "TARGET_CORRELATION_THRESHOLD",
    "audit_leakage",
]
