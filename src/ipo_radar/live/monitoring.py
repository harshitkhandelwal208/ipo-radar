"""Task 08D — Private, strictly read-only prospective performance monitoring and reporting.

Joins immutable shadow forecasts to verified listing outcomes through existing `prediction_outcome_links`,
verifies SHA-256 checksums and eligibility flags, preserves full experiment denominators, supports
reproducible `as_of_utc` and outcome-revision reporting, and emits aggregate-only summaries.

Never initiates network calls, writes to SQLite, activates experiments, or makes promotion decisions.
"""
from __future__ import annotations

import hmac
import json
import sqlite3
from collections.abc import Mapping, Sequence
from contextlib import closing
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ipo_radar import config
from ipo_radar.live import forecast_ledger as FL, outcomes as OC
from ipo_radar.model import (
    baselines as BL,
    cutoffs,
    features as F,
    prospective as PR,
    prospective_metrics as PM,
)
from ipo_radar.redact import redact_diagnostic, redact_mapping

MONITORING_REPORT_VERSION = "08d-prospective-monitoring-v1"
VALID_REVISION_MODES: tuple[str, ...] = ("latest", "as_originally_observed")
_UNAVAILABLE_STATES = frozenset({"OUTCOME_UNAVAILABLE", "LISTING_CANCELLED", "LISTING_SUSPENDED"})


class MonitoringError(RuntimeError):
    """Base error for prospective performance monitoring."""


class MonitoringIntegrityError(MonitoringError):
    """Raised or surfaced when ledger, outcome, or link integrity verification fails."""


def _parse_optional_utc(value: datetime | str | None, *, label: str) -> datetime | None:
    if value is None:
        return None
    try:
        return cutoffs.normalize_utc(value)
    except Exception as exc:
        raise ValueError(f"invalid {label}: {value!r}") from exc


def _parse_optional_date(value: date | str | None, *, label: str) -> date | None:
    if value is None:
        return None
    if isinstance(value, date) and not isinstance(value, datetime):
        return value
    try:
        return date.fromisoformat(str(value).strip())
    except Exception as exc:
        raise ValueError(f"invalid {label} (expected YYYY-MM-DD): {value!r}") from exc


def _validate_revision_mode(mode: str) -> str:
    norm = str(mode or "latest").strip()
    if norm not in VALID_REVISION_MODES:
        raise ValueError(f"unsupported outcome_revision_mode {mode!r}; expected one of {VALID_REVISION_MODES}")
    return norm


def _resolve_db_path(db_path: Path | str | None = None) -> Path:
    return Path(db_path) if db_path is not None else config.RESEARCH_DB


def _ist_date_from_utc(ts: str | None) -> str | None:
    if not ts:
        return None
    try:
        return cutoffs.normalize_utc(ts).astimezone(cutoffs.IST).date().isoformat()
    except Exception:
        return None


def _verify_all_on_conn(
    conn: sqlite3.Connection,
    *,
    experiment_id: str | None = None,
) -> dict[str, Any]:
    """Run structural, forecast, outcome, and cross-table monitoring integrity verification on open snapshot."""
    ledger_ver = FL.ProspectiveLedgerStore._verify_integrity_on_conn(conn, _include_outcomes=False)
    oc_ver = OC.OutcomeStore._verify_outcome_only_on_conn(conn, require_tables=False)

    errors: list[str] = list(ledger_ver.get("errors", [])) + list(oc_ver.get("errors", []))
    counts = dict(ledger_ver.get("counts", {}))
    counts.update(oc_ver.get("counts", {}))

    cross_errors: list[str] = []
    forecasts_by_pid: dict[str, FL.ProspectiveForecastRecord] = {}
    if FL._table_exists(conn, FL.FORECAST_TABLE):
        for pid, pj, csum in conn.execute(
            f"SELECT prediction_id, payload_json, record_checksum FROM {FL.FORECAST_TABLE}"
        ).fetchall():
            try:
                rec = FL.verify_prospective_record_integrity(json.loads(str(pj)))
                if hmac.compare_digest(rec.record_checksum, str(csum)):
                    forecasts_by_pid[str(pid)] = rec
            except Exception:
                pass

    # Cross-check pre_listing reuse parity against referenced closing forecast
    for rec in forecasts_by_pid.values():
        if experiment_id is not None and rec.experiment_id != experiment_id:
            continue
        if rec.is_reused_estimate and rec.reused_from_prediction_id:
            src = forecasts_by_pid.get(rec.reused_from_prediction_id)
            if src is None:
                cross_errors.append(f"monitoring:reused_missing_source:{rec.prediction_id}")
            elif (
                src.canonical_ipo_id != rec.canonical_ipo_id
                or src.experiment_id != rec.experiment_id
                or src.point_pred != rec.point_pred
                or src.interval_p10 != rec.interval_p10
                or src.interval_p90 != rec.interval_p90
                or src.p_positive != rec.p_positive
                or src.predicted_at_utc != rec.predicted_at_utc
            ):
                cross_errors.append(f"monitoring:reused_parity_mismatch:{rec.prediction_id}")

    # Cross-check eligibility <-> forecast parity when prediction_id is linked
    if FL._table_exists(conn, FL.ELIGIBILITY_TABLE):
        for row in conn.execute(
            f"""
            SELECT experiment_id, canonical_ipo_id, market_segment, requested_stage,
                   eligibility_status, temporal_status, prediction_id, primary_eval_eligible
            FROM {FL.ELIGIBILITY_TABLE}
            """
        ).fetchall():
            eid, cid, seg, stg, el_st, tmp_st, pid, prim = row
            if experiment_id is not None and str(eid) != experiment_id:
                continue
            if pid is None:
                continue
            fc = forecasts_by_pid.get(str(pid))
            if fc is None:
                cross_errors.append(f"monitoring:eligibility_missing_forecast:{eid}:{cid}:{stg}")
            elif (
                fc.experiment_id != str(eid)
                or fc.canonical_ipo_id != str(cid)
                or fc.market_segment != str(seg)
                or fc.requested_stage != str(stg)
                or fc.eligibility_status != str(el_st)
                or fc.temporal_status != str(tmp_st)
                or int(fc.primary_eval_eligible) != int(prim)
            ):
                cross_errors.append(f"monitoring:eligibility_forecast_mismatch:{eid}:{cid}:{stg}")

    # Cross-check prediction_outcome_links against forecasts and outcomes
    if OC._has_outcome_schema(conn):
        outcomes_by_oid: dict[str, OC.ListingOutcomeEvent] = {}
        for oid, pj, csum in conn.execute(
            f"SELECT outcome_id, payload_json, record_checksum FROM {OC.OUTCOME_EVENTS_TABLE}"
        ).fetchall():
            try:
                ev = OC.verify_outcome_event_integrity(json.loads(str(pj)))
                if hmac.compare_digest(ev.record_checksum, str(csum)):
                    outcomes_by_oid[str(oid)] = ev
            except Exception:
                pass
        for lid, pj, csum in conn.execute(
            f"SELECT link_id, payload_json, record_checksum FROM {OC.OUTCOME_LINKS_TABLE}"
        ).fetchall():
            try:
                lnk = OC.verify_outcome_link_integrity(json.loads(str(pj)))
            except Exception:
                continue
            if experiment_id is not None and lnk.experiment_id != experiment_id:
                continue
            fc = forecasts_by_pid.get(lnk.prediction_id)
            ev = outcomes_by_oid.get(lnk.outcome_id)
            if fc is None:
                cross_errors.append(f"monitoring:link_missing_forecast:{lid}")
            else:
                if fc.experiment_id != lnk.experiment_id or fc.canonical_ipo_id != lnk.canonical_ipo_id:
                    cross_errors.append(f"monitoring:link_forecast_identity_mismatch:{lid}")
                if fc.market_segment != lnk.market_segment or fc.requested_stage != lnk.requested_stage:
                    cross_errors.append(f"monitoring:link_forecast_cell_mismatch:{lid}")
                if not hmac.compare_digest(fc.record_checksum, lnk.forecast_checksum):
                    cross_errors.append(f"monitoring:link_forecast_checksum_mismatch:{lid}")
            if ev is None:
                cross_errors.append(f"monitoring:link_missing_outcome:{lid}")
            else:
                if ev.canonical_ipo_id != lnk.canonical_ipo_id or ev.revision_seq != lnk.linked_revision_seq:
                    cross_errors.append(f"monitoring:link_outcome_revision_mismatch:{lid}")
                if not hmac.compare_digest(ev.record_checksum, lnk.outcome_checksum):
                    cross_errors.append(f"monitoring:link_outcome_checksum_mismatch:{lid}")

    all_errors = list(dict.fromkeys(errors + cross_errors))
    extra_gov: dict[str, Any] = {}
    if "governance_schema_version" in ledger_ver:
        extra_gov["governance_schema_version"] = int(ledger_ver["governance_schema_version"])
        extra_gov["governance_checksums_ok"] = bool(ledger_ver.get("governance_checksums_ok", True))
    return {
        "sqlite_integrity_ok": bool(ledger_ver.get("sqlite_integrity_ok")),
        "schema_version": int(ledger_ver.get("schema_version") or 0),
        "outcome_schema_version": int(oc_ver.get("outcome_schema_version") or 0),
        "ledger_verified": bool(ledger_ver.get("verified")),
        "outcome_checksums_ok": bool(oc_ver.get("outcome_checksums_ok")),
        "monitoring_cross_checks_ok": len(cross_errors) == 0,
        "verified": bool(ledger_ver.get("verified")) and bool(oc_ver.get("outcome_checksums_ok")) and len(all_errors) == 0,
        "counts": counts,
        "errors": all_errors,
        "integrity_limitation_note": FL.SQLITE_INTEGRITY_LIMITATION_NOTE,
        **extra_gov,
    }


def verify_monitoring_integrity(
    db_path: Path | str | None = None,
    *,
    experiment_id: str | None = None,
) -> dict[str, Any]:
    """Strictly read-only structural, checksum, and cross-table monitoring verification."""
    path = _resolve_db_path(db_path)
    if path.is_symlink():
        return redact_mapping({
            "exists": True,
            "read_only": True,
            "network_calls": 0,
            "verified": False,
            "sqlite_integrity_ok": False,
            "ledger_verified": False,
            "outcome_checksums_ok": False,
            "monitoring_cross_checks_ok": False,
            "schema_version": 0,
            "outcome_schema_version": 0,
            "counts": {},
            "errors": ["refusing_symlinked_research_db"],
        })
    if not path.exists():
        return redact_mapping({
            "exists": False,
            "read_only": True,
            "network_calls": 0,
            "verified": False,
            "sqlite_integrity_ok": False,
            "ledger_verified": False,
            "outcome_checksums_ok": False,
            "monitoring_cross_checks_ok": False,
            "schema_version": 0,
            "outcome_schema_version": 0,
            "counts": {},
            "errors": ["research_ledger_missing"],
        })
    try:
        _, conn = OC._open_readonly_conn(path)
        if conn is None:
            return redact_mapping({"exists": False, "read_only": True, "network_calls": 0, "verified": False, "errors": ["research_ledger_missing"]})
        with closing(conn):
            ver = _verify_all_on_conn(conn, experiment_id=experiment_id)
            return redact_mapping({
                "exists": True,
                "read_only": True,
                "network_calls": 0,
                **ver,
            })
    except (sqlite3.Error, FL.LedgerError, OC.OutcomeError, PR.ExperimentError, OSError, ValueError, KeyError) as exc:
        return redact_mapping({
            "exists": True,
            "read_only": True,
            "network_calls": 0,
            "verified": False,
            "sqlite_integrity_ok": False,
            "ledger_verified": False,
            "outcome_checksums_ok": False,
            "monitoring_cross_checks_ok": False,
            "schema_version": 0,
            "outcome_schema_version": 0,
            "counts": {},
            "errors": [redact_diagnostic(f"monitoring_integrity_error: {type(exc).__name__}: {exc}")],
        })


def _load_snapshot_records(
    conn: sqlite3.Connection,
    *,
    as_of_dt: datetime | None,
) -> dict[str, Any]:
    """Load verified records from an open read-only snapshot filtered strictly to `<= as_of_dt`."""
    experiments: list[PR.ProspectiveExperiment] = []
    if FL._table_exists(conn, FL.EXPERIMENTS_TABLE):
        for pj, csum in conn.execute(
            f"SELECT protocol_json, protocol_checksum FROM {FL.EXPERIMENTS_TABLE} ORDER BY created_at_utc ASC, experiment_id ASC"
        ).fetchall():
            exp = PR.verify_experiment_integrity(json.loads(str(pj)))
            if not hmac.compare_digest(exp.protocol_checksum, str(csum)):
                raise MonitoringIntegrityError(f"experiment_checksum_mismatch:{exp.experiment_id}")
            experiments.append(exp)

    forecasts: dict[str, FL.ProspectiveForecastRecord] = {}
    if FL._table_exists(conn, FL.FORECAST_TABLE):
        for pj, csum in conn.execute(
            f"SELECT payload_json, record_checksum FROM {FL.FORECAST_TABLE} ORDER BY committed_at_utc ASC, prediction_id ASC"
        ).fetchall():
            rec = FL.verify_prospective_record_integrity(json.loads(str(pj)))
            if not hmac.compare_digest(rec.record_checksum, str(csum)):
                raise MonitoringIntegrityError(f"forecast_checksum_mismatch:{rec.prediction_id}")
            if as_of_dt is not None and cutoffs.normalize_utc(rec.committed_at_utc) > as_of_dt:
                continue
            forecasts[rec.prediction_id] = rec

    eligibility_rows: list[dict[str, Any]] = []
    seen_el_keys: set[tuple[str, str, str, str]] = set()
    if FL._table_exists(conn, FL.ELIGIBILITY_TABLE):
        for r in conn.execute(
            f"""
            SELECT experiment_id, canonical_ipo_id, company_name, market_segment, requested_stage,
                   eligibility_status, temporal_status, prediction_id, scheduled_cutoff_utc, recorded_at_utc,
                   counts_toward_universe, primary_eval_eligible, direct_ml_eligible,
                   fallback_inclusive_eligible, abstained, is_reused_pre_listing, reasons_json
            FROM {FL.ELIGIBILITY_TABLE}
            ORDER BY recorded_at_utc ASC, experiment_id ASC, canonical_ipo_id ASC, requested_stage ASC
            """
        ).fetchall():
            if as_of_dt is not None and cutoffs.normalize_utc(str(r[9])) > as_of_dt:
                continue
            pid = str(r[7]) if r[7] is not None else None
            if pid is not None and pid not in forecasts:
                continue
            key = (str(r[0]), str(r[1]), str(r[3]), str(r[4]))
            seen_el_keys.add(key)
            eligibility_rows.append({
                "experiment_id": str(r[0]),
                "canonical_ipo_id": str(r[1]),
                "market_segment": str(r[3]),
                "requested_stage": str(r[4]),
                "eligibility_status": str(r[5]),
                "temporal_status": str(r[6]),
                "prediction_id": pid,
                "scheduled_cutoff_utc": str(r[8]) if r[8] is not None else None,
                "recorded_at_utc": str(r[9]),
                "counts_toward_universe": bool(r[10]),
                "primary_eval_eligible": bool(r[11]),
                "direct_ml_eligible": bool(r[12]),
                "fallback_inclusive_eligible": bool(r[13]),
                "abstained": bool(r[14]),
                "is_reused_pre_listing": bool(r[15]),
                "reasons": json.loads(str(r[16])),
            })

    # Defensive fallback: include any forecast row lacking a corresponding eligibility entry
    for fc in forecasts.values():
        key = (fc.experiment_id, fc.canonical_ipo_id, fc.market_segment, fc.requested_stage)
        if key in seen_el_keys:
            continue
        is_reused = bool(fc.is_reused_estimate or fc.requested_stage == "pre_listing")
        direct_ml = bool(fc.primary_eval_eligible and fc.eligibility_status == "forecast_generated" and not is_reused)
        fb_incl = bool(fc.primary_eval_eligible and fc.eligibility_status in ("forecast_generated", "historical_baseline_fallback") and not is_reused)
        eligibility_rows.append({
            "experiment_id": fc.experiment_id,
            "canonical_ipo_id": fc.canonical_ipo_id,
            "market_segment": fc.market_segment,
            "requested_stage": fc.requested_stage,
            "eligibility_status": fc.eligibility_status,
            "temporal_status": fc.temporal_status,
            "prediction_id": fc.prediction_id,
            "scheduled_cutoff_utc": fc.scheduled_cutoff_utc,
            "recorded_at_utc": fc.committed_at_utc,
            "counts_toward_universe": not is_reused,
            "primary_eval_eligible": bool(fc.primary_eval_eligible),
            "direct_ml_eligible": direct_ml,
            "fallback_inclusive_eligible": fb_incl,
            "abstained": fc.eligibility_status not in ("forecast_generated", "historical_baseline_fallback"),
            "is_reused_pre_listing": is_reused,
            "reasons": list(dict.fromkeys(list(fc.fallback_reasons) + list(fc.abstention_reasons))),
        })

    has_outcomes = OC._has_outcome_schema(conn)
    registries: dict[str, OC.OutcomeRegistryRecord] = {}
    latest_states: dict[str, str] = {}
    outcomes_by_id: dict[str, OC.ListingOutcomeEvent] = {}
    outcomes_by_cid: dict[str, list[OC.ListingOutcomeEvent]] = {}
    links_by_pid: dict[str, list[OC.PredictionOutcomeLink]] = {}
    unresolved_quarantines: list[OC.QuarantinedOutcomeRecord] = []
    all_quarantines: list[OC.QuarantinedOutcomeRecord] = []

    if has_outcomes:
        for pj, csum in conn.execute(
            f"SELECT payload_json, record_checksum FROM {OC.OUTCOME_REGISTRY_TABLE}"
        ).fetchall():
            reg = OC.verify_registry_record_integrity(json.loads(str(pj)))
            if not hmac.compare_digest(reg.record_checksum, str(csum)):
                raise MonitoringIntegrityError(f"registry_checksum_mismatch:{reg.canonical_ipo_id}")
            if as_of_dt is not None and cutoffs.normalize_utc(reg.registered_at_utc) > as_of_dt:
                continue
            registries[reg.canonical_ipo_id] = reg

        for pj, csum in conn.execute(
            f"SELECT payload_json, record_checksum FROM {OC.OUTCOME_STATE_EVENTS_TABLE} ORDER BY canonical_ipo_id ASC, state_seq ASC"
        ).fetchall():
            se = OC.verify_state_event_integrity(json.loads(str(pj)))
            if not hmac.compare_digest(se.record_checksum, str(csum)):
                raise MonitoringIntegrityError(f"state_event_checksum_mismatch:{se.state_event_id}")
            if as_of_dt is not None and cutoffs.normalize_utc(se.recorded_at_utc) > as_of_dt:
                continue
            latest_states[se.canonical_ipo_id] = se.state

        for pj, csum in conn.execute(
            f"SELECT payload_json, record_checksum FROM {OC.OUTCOME_EVENTS_TABLE} ORDER BY canonical_ipo_id ASC, revision_seq ASC"
        ).fetchall():
            ev = OC.verify_outcome_event_integrity(json.loads(str(pj)))
            if not hmac.compare_digest(ev.record_checksum, str(csum)):
                raise MonitoringIntegrityError(f"outcome_checksum_mismatch:{ev.outcome_id}")
            if as_of_dt is not None and cutoffs.normalize_utc(ev.committed_at_utc) > as_of_dt:
                continue
            outcomes_by_id[ev.outcome_id] = ev
            outcomes_by_cid.setdefault(ev.canonical_ipo_id, []).append(ev)

        for pj, csum in conn.execute(
            f"SELECT payload_json, record_checksum FROM {OC.OUTCOME_LINKS_TABLE} ORDER BY linked_revision_seq ASC, linked_at_utc ASC"
        ).fetchall():
            lnk = OC.verify_outcome_link_integrity(json.loads(str(pj)))
            if not hmac.compare_digest(lnk.record_checksum, str(csum)):
                raise MonitoringIntegrityError(f"link_checksum_mismatch:{lnk.link_id}")
            if as_of_dt is not None and cutoffs.normalize_utc(lnk.linked_at_utc) > as_of_dt:
                continue
            if lnk.prediction_id not in forecasts or lnk.outcome_id not in outcomes_by_id:
                continue
            links_by_pid.setdefault(lnk.prediction_id, []).append(lnk)

        resolved_qids: set[str] = set()
        for pj, csum in conn.execute(
            f"SELECT payload_json, record_checksum FROM {OC.OUTCOME_QUARANTINE_RES_TABLE}"
        ).fetchall():
            rr = OC.verify_quarantine_resolution_integrity(json.loads(str(pj)))
            if not hmac.compare_digest(rr.record_checksum, str(csum)):
                raise MonitoringIntegrityError(f"quarantine_res_checksum_mismatch:{rr.resolution_id}")
            if as_of_dt is not None and cutoffs.normalize_utc(rr.reviewed_at_utc) > as_of_dt:
                continue
            resolved_qids.add(rr.quarantine_id)

        for pj, csum in conn.execute(
            f"SELECT payload_json, record_checksum FROM {OC.OUTCOME_QUARANTINE_TABLE} ORDER BY quarantined_at_utc ASC"
        ).fetchall():
            qr = OC.verify_quarantine_record_integrity(json.loads(str(pj)))
            if not hmac.compare_digest(qr.record_checksum, str(csum)):
                raise MonitoringIntegrityError(f"quarantine_checksum_mismatch:{qr.quarantine_id}")
            if as_of_dt is not None and cutoffs.normalize_utc(qr.quarantined_at_utc) > as_of_dt:
                continue
            all_quarantines.append(qr)
            if qr.quarantine_id not in resolved_qids:
                unresolved_quarantines.append(qr)

    return {
        "experiments": experiments,
        "forecasts": forecasts,
        "eligibility_rows": eligibility_rows,
        "has_outcomes": has_outcomes,
        "registries": registries,
        "latest_states": latest_states,
        "outcomes_by_id": outcomes_by_id,
        "outcomes_by_cid": outcomes_by_cid,
        "links_by_pid": links_by_pid,
        "all_quarantines": all_quarantines,
        "unresolved_quarantines": unresolved_quarantines,
    }


def _select_outcome_for_cid(
    events: Sequence[OC.ListingOutcomeEvent],
    *,
    revision_mode: str,
) -> OC.ListingOutcomeEvent | None:
    if not events:
        return None
    if revision_mode == "as_originally_observed":
        for ev in events:
            if ev.revision_seq == 1:
                return ev
        return None
    return max(events, key=lambda e: (e.revision_seq, cutoffs.normalize_utc(e.committed_at_utc)))


def _select_link_for_prediction(
    links: Sequence[OC.PredictionOutcomeLink],
    *,
    revision_mode: str,
) -> OC.PredictionOutcomeLink | None:
    if not links:
        return None
    if revision_mode == "as_originally_observed":
        for lnk in links:
            if lnk.linked_revision_seq == 1:
                return lnk
        return None
    return max(links, key=lambda l: (l.linked_revision_seq, cutoffs.normalize_utc(l.linked_at_utc)))


def _resolve_window_listing_date(
    *,
    cid: str,
    fc: FL.ProspectiveForecastRecord | None,
    outcomes_by_cid: Mapping[str, Sequence[OC.ListingOutcomeEvent]],
    registries: Mapping[str, OC.OutcomeRegistryRecord],
    revision_mode: str,
) -> str | None:
    ev = _select_outcome_for_cid(outcomes_by_cid.get(cid, ()), revision_mode=revision_mode)
    if ev is not None and ev.listing_date:
        return str(ev.listing_date)
    reg = registries.get(cid)
    if reg is not None and reg.scheduled_listing_date:
        return str(reg.scheduled_listing_date)
    if fc is not None and fc.outcome_available_utc:
        return _ist_date_from_utc(fc.outcome_available_utc)
    return None


def _build_readonly_merged_history(
    *,
    outcomes_by_cid: Mapping[str, Sequence[OC.ListingOutcomeEvent]],
    revision_mode: str,
    history_df: pd.DataFrame | None,
    ipos_path: Path | str | None,
) -> tuple[pd.DataFrame | None, ...]:
    """Build candidate history DataFrames strictly read-only for hash-verified comparator matching."""
    base_hist: pd.DataFrame | None = None
    if history_df is not None:
        base_hist = history_df.copy()
    else:
        cand_path = Path(ipos_path) if ipos_path is not None else config.IPOS_PARQUET
        if cand_path.exists() and not cand_path.is_symlink():
            try:
                base_hist = pd.read_parquet(cand_path)
            except Exception:
                base_hist = None

    existing_cids: set[str] = set()
    if base_hist is not None and not base_hist.empty and "ipo_id" in base_hist.columns:
        existing_cids = {F.canonical_ipo_id(x) for x in base_hist["ipo_id"] if F.canonical_ipo_id(x)}

    def _rows_for_mode(mode: str) -> pd.DataFrame | None:
        rows: list[dict[str, Any]] = []
        for cid, evs in sorted(outcomes_by_cid.items()):
            ev = _select_outcome_for_cid(evs, revision_mode=mode)
            if ev is None or not ev.primary_eval_eligible or ev.label_status not in OC.VALID_OUTCOME_LABEL_STATUSES:
                continue
            row = {c: np.nan for c in OC.ALL_COLS}
            row.update({
                "ipo_id": ev.canonical_ipo_id,
                "market": ev.market_segment,
                "country": "IN",
                "exchange": ev.selected_exchange,
                "company": ev.company_name,
                "symbol": ev.symbol,
                "listing_date": pd.Timestamp(ev.listing_date),
                "currency": ev.currency,
                "issue_price": float(ev.issue_price),
                "list_open_gain_pct": float(ev.open_gain_pct),
                "open_label_status": ev.label_status,
                "is_disputed": False,
                "source": f"prospective:{'+'.join(ev.sources)}",
                "n_missing_core": 0,
                "_outcome_id": ev.outcome_id,
                "_revision_seq": ev.revision_seq,
                "_outcome_available_utc": max(
                    cutoffs.normalize_utc(t)
                    for t in (ev.outcome_available_utc, ev.ingested_at_utc, ev.committed_at_utc)
                ).isoformat(),
            })
            rows.append(row)
        return pd.DataFrame(rows) if rows else None

    ledger_df = _rows_for_mode(revision_mode)
    orig_ledger_df = _rows_for_mode("as_originally_observed") if revision_mode != "as_originally_observed" else ledger_df

    def _merge(b_df: pd.DataFrame | None, l_df: pd.DataFrame | None) -> pd.DataFrame | None:
        if b_df is None or b_df.empty:
            return l_df
        if l_df is None or l_df.empty:
            return b_df
        extra = l_df[~l_df["ipo_id"].isin(existing_cids)]
        if extra.empty:
            return b_df
        return pd.concat([b_df, extra], ignore_index=True, sort=False)

    full_hist = _merge(base_hist, ledger_df)
    orig_full_hist = _merge(base_hist, orig_ledger_df) if orig_ledger_df is not ledger_df else full_hist

    candidates: list[pd.DataFrame | None] = []
    for cand in (full_hist, orig_full_hist, base_hist, ledger_df, orig_ledger_df):
        if cand is not None and not cand.empty:
            candidates.append(cand)
    return tuple(candidates)


def _reconstruct_causal_comparators(
    pairs: Sequence[dict[str, Any]],
    *,
    history_candidates: Sequence[pd.DataFrame | None],
) -> tuple[list[float | None], list[float | None], list[float | None], str]:
    """Reconstruct hash-verified causal `(q10, q90, pos_rate)` comparators without guessing."""
    if not pairs:
        return [], [], [], "empty"

    comp_q10: list[float | None] = []
    comp_q90: list[float | None] = []
    comp_pos: list[float | None] = []
    matched = 0

    for item in pairs:
        fc: FL.ProspectiveForecastRecord = item["forecast"]
        if not fc.baseline_history_hash or not fc.scheduled_cutoff_utc:
            comp_q10.append(None)
            comp_q90.append(None)
            comp_pos.append(None)
            continue
        req_bid = "B2" if (fc.market_segment == "IN_SME" or "B2" in fc.baseline_id) else "B1"
        found: BL.CausalBaselineResolution | None = None
        for pool in history_candidates:
            if pool is None or pool.empty:
                continue
            res = BL.resolve_causal_baseline(
                pool,
                segment=fc.market_segment,
                prediction_cutoff_utc=fc.scheduled_cutoff_utc,
                current_ipo_id=fc.canonical_ipo_id,
                baseline_id=req_bid,
            )
            if res.history_hash == fc.baseline_history_hash:
                found = res
                break
        if found is not None and found.value is not None:
            comp_q10.append(found.q10)
            comp_q90.append(found.q90)
            comp_pos.append(found.pos_rate)
            matched += 1
        else:
            comp_q10.append(None)
            comp_q90.append(None)
            comp_pos.append(None)

    if matched == 0:
        status = "unavailable_without_baseline_history"
    elif matched < len(pairs):
        status = "partial_hash_verified_causal_history"
    else:
        status = "hash_verified_causal_history"
    return comp_q10, comp_q90, comp_pos, status


def _is_primary_eligible_pair(
    *,
    exp: PR.ProspectiveExperiment,
    el: Mapping[str, Any],
    fc: FL.ProspectiveForecastRecord,
    lnk: OC.PredictionOutcomeLink,
    ev: OC.ListingOutcomeEvent,
) -> bool:
    """Strictly verify forecast, link, outcome, and temporal eligibility flags for primary evaluation."""
    if exp.status in OC.INCOMPATIBLE_LINK_EXPERIMENT_STATUSES:
        return False
    if el["is_reused_pre_listing"] or fc.is_reused_estimate or fc.requested_stage == "pre_listing":
        return False
    if not el["counts_toward_universe"] or not el["primary_eval_eligible"] or not fc.primary_eval_eligible:
        return False
    if fc.temporal_status != "valid_prospective":
        return False
    if fc.eligibility_status not in ("forecast_generated", "historical_baseline_fallback"):
        return False
    if lnk.linkage_status != "LINKED_PRIMARY":
        return False
    if not (lnk.temporal_eligible and lnk.counts_toward_eval_denominator and lnk.counts_toward_paired_eval):
        return False
    if not ev.primary_eval_eligible or ev.label_status not in OC.VALID_OUTCOME_LABEL_STATUSES:
        return False
    pred_dt = max(cutoffs.normalize_utc(fc.predicted_at_utc), cutoffs.normalize_utc(fc.committed_at_utc))
    avail_dt = cutoffs.normalize_utc(ev.outcome_available_utc)
    if pred_dt >= avail_dt:
        return False
    return True


def _empty_denominator_summary() -> dict[str, Any]:
    return {
        "eligible_windows": 0,
        "committed_forecast_rows": 0,
        "without_committed_forecast": 0,
        "generated_forecasts": 0,
        "direct_model_forecasts": 0,
        "baseline_fallbacks": 0,
        "abstentions": 0,
        "abstentions_including_missed": 0,
        "missed_windows": 0,
        "pending_outcomes": 0,
        "quarantined_outcomes": 0,
        "unresolved_quarantine_records": 0,
        "total_quarantine_records": 0,
        "unavailable_or_cancelled_outcomes": 0,
        "verified_outcomes": 0,
        "verified_outcomes_unlinked": 0,
        "linked_ineligible_pairs": 0,
        "completed_evaluation_pairs": 0,
        "direct_ml_evaluation_pairs": 0,
        "fallback_inclusive_evaluation_pairs": 0,
        "direct_ml_coverage_pct": None,
        "fallback_inclusive_coverage_pct": None,
        "abstention_rate_pct": None,
        "paired_completion_pct": None,
        "eligibility_status_breakdown": {},
    }


def _finalize_denominator_summary(raw: dict[str, Any]) -> dict[str, Any]:
    denom = int(raw["eligible_windows"])
    out = dict(raw)
    out["direct_ml_coverage_pct"] = round(100.0 * raw["direct_model_forecasts"] / denom, 2) if denom > 0 else None
    out["fallback_inclusive_coverage_pct"] = round(100.0 * raw["generated_forecasts"] / denom, 2) if denom > 0 else None
    out["abstention_rate_pct"] = round(100.0 * raw["abstentions_including_missed"] / denom, 2) if denom > 0 else None
    out["paired_completion_pct"] = round(100.0 * raw["completed_evaluation_pairs"] / denom, 2) if denom > 0 else None
    out["eligibility_status_breakdown"] = dict(sorted(raw["eligibility_status_breakdown"].items()))
    return out


def _empty_reused_summary() -> dict[str, Any]:
    return {
        "reused_pre_listing_records": 0,
        "reused_pre_listing_linked": 0,
        "reused_pre_listing_missed_close": 0,
        "reused_parity_verified": 0,
        "reused_parity_mismatches": 0,
        "independent_observations_count": 0,
        "independent_eval_allowed": False,
        "note": "Reused pre_listing predictions echo immutable close forecasts and are never treated as independent observations.",
    }


def _evaluate_experiment(
    exp: PR.ProspectiveExperiment,
    *,
    snap: Mapping[str, Any],
    segment: str | None,
    stage: str | None,
    listing_from: date | None,
    listing_to: date | None,
    revision_mode: str,
    as_of_dt: datetime | None,
    history_candidates: Sequence[pd.DataFrame | None],
    include_historical_comparator: bool,
) -> dict[str, Any]:
    """Assemble denominator-preserving monitoring report for one registered experiment."""
    forecasts: Mapping[str, FL.ProspectiveForecastRecord] = snap["forecasts"]
    outcomes_by_id: Mapping[str, OC.ListingOutcomeEvent] = snap["outcomes_by_id"]
    outcomes_by_cid: Mapping[str, Sequence[OC.ListingOutcomeEvent]] = snap["outcomes_by_cid"]
    links_by_pid: Mapping[str, Sequence[OC.PredictionOutcomeLink]] = snap["links_by_pid"]
    registries: Mapping[str, OC.OutcomeRegistryRecord] = snap["registries"]
    latest_states: Mapping[str, str] = snap["latest_states"]
    all_quarantines: Sequence[OC.QuarantinedOutcomeRecord] = snap["all_quarantines"]
    unresolved_quarantines: Sequence[OC.QuarantinedOutcomeRecord] = snap["unresolved_quarantines"]

    exp_el_rows = [r for r in snap["eligibility_rows"] if r["experiment_id"] == exp.experiment_id]
    cohort_cids = {r["canonical_ipo_id"] for r in exp_el_rows}

    unresolved_q_cids = {
        q.canonical_ipo_id
        for q in unresolved_quarantines
        if q.canonical_ipo_id and (q.experiment_id == exp.experiment_id or (q.experiment_id is None and q.canonical_ipo_id in cohort_cids))
    }

    excluded_by_date = 0
    cell_buckets: dict[tuple[str, str], list[dict[str, Any]]] = {}

    for el in exp_el_rows:
        seg = el["market_segment"]
        stg = el["requested_stage"]
        if segment is not None and seg != segment:
            continue
        if stage is not None and stg != stage:
            continue
        pid = el["prediction_id"]
        fc = forecasts.get(pid) if pid is not None else None
        cid = el["canonical_ipo_id"]
        ld_str = _resolve_window_listing_date(
            cid=cid, fc=fc, outcomes_by_cid=outcomes_by_cid, registries=registries, revision_mode=revision_mode,
        )
        if listing_from is not None or listing_to is not None:
            if ld_str is None:
                excluded_by_date += 1
                continue
            ld_val = date.fromisoformat(ld_str)
            if (listing_from is not None and ld_val < listing_from) or (listing_to is not None and ld_val > listing_to):
                excluded_by_date += 1
                continue

        cell_buckets.setdefault((seg, stg), []).append({
            "el": el,
            "fc": fc,
            "cid": cid,
            "listing_date": ld_str,
        })

    exp_denom = _empty_denominator_summary()
    exp_reused = _empty_reused_summary()
    cells_out: list[dict[str, Any]] = []

    def _quarantine_counts_for_cell(cell_cids: set[str], seg_v: str, stg_v: str) -> tuple[int, int]:
        tot_q = 0
        unres_q = 0
        for q in all_quarantines:
            if q.experiment_id is not None and q.experiment_id != exp.experiment_id:
                continue
            if q.experiment_id is None and q.canonical_ipo_id not in cell_cids:
                continue
            if q.market_segment is not None and q.market_segment != seg_v:
                continue
            if q.requested_stage is not None and q.requested_stage != stg_v:
                continue
            tot_q += 1
        for q in unresolved_quarantines:
            if q.experiment_id is not None and q.experiment_id != exp.experiment_id:
                continue
            if q.experiment_id is None and q.canonical_ipo_id not in cell_cids:
                continue
            if q.market_segment is not None and q.market_segment != seg_v:
                continue
            if q.requested_stage is not None and q.requested_stage != stg_v:
                continue
            unres_q += 1
        return tot_q, unres_q

    for (seg, stg), items in sorted(cell_buckets.items()):
        is_reused_cell = stg == "pre_listing" or all(it["el"]["is_reused_pre_listing"] for it in items)
        if is_reused_cell:
            cell_reused = _empty_reused_summary()
            for it in items:
                el = it["el"]
                fc = it["fc"]
                cell_reused["reused_pre_listing_records"] += 1
                if fc is None or el["eligibility_status"] == "missed_prediction_window":
                    cell_reused["reused_pre_listing_missed_close"] += 1
                    continue
                if fc.reused_from_prediction_id and fc.reused_from_prediction_id in forecasts:
                    src_fc = forecasts[fc.reused_from_prediction_id]
                    if (
                        src_fc.point_pred == fc.point_pred
                        and src_fc.interval_p10 == fc.interval_p10
                        and src_fc.interval_p90 == fc.interval_p90
                        and src_fc.p_positive == fc.p_positive
                        and src_fc.predicted_at_utc == fc.predicted_at_utc
                    ):
                        cell_reused["reused_parity_verified"] += 1
                    else:
                        cell_reused["reused_parity_mismatches"] += 1
                lnk = _select_link_for_prediction(links_by_pid.get(fc.prediction_id, ()), revision_mode=revision_mode)
                if lnk is not None and lnk.linkage_status == "LINKED_REUSED_PRE_LISTING":
                    cell_reused["reused_pre_listing_linked"] += 1

            for k in (
                "reused_pre_listing_records",
                "reused_pre_listing_linked",
                "reused_pre_listing_missed_close",
                "reused_parity_verified",
                "reused_parity_mismatches",
            ):
                exp_reused[k] += cell_reused[k]

            cells_out.append({
                "market_segment": seg,
                "stage": stg,
                "is_reused_only": True,
                "independent_eval_allowed": False,
                "independent_observations_count": 0,
                "reused_pre_listing_summary": cell_reused,
                "denominator": None,
                "point_evaluation": None,
                "interval_evaluation": None,
                "probability_evaluation": None,
                "protocol_look_progress": None,
            })
            continue

        cell_denom = _empty_denominator_summary()
        cell_cids: set[str] = set()
        eval_pairs: list[dict[str, Any]] = []

        for it in items:
            el = it["el"]
            fc = it["fc"]
            cid = it["cid"]
            cell_cids.add(cid)
            est = el["eligibility_status"]
            cell_denom["eligible_windows"] += 1
            cell_denom["eligibility_status_breakdown"][est] = cell_denom["eligibility_status_breakdown"].get(est, 0) + 1

            if fc is not None:
                cell_denom["committed_forecast_rows"] += 1
            else:
                cell_denom["without_committed_forecast"] += 1

            if est == "forecast_generated":
                cell_denom["direct_model_forecasts"] += 1
                cell_denom["generated_forecasts"] += 1
            elif est == "historical_baseline_fallback":
                cell_denom["baseline_fallbacks"] += 1
                cell_denom["generated_forecasts"] += 1
            elif est == "missed_prediction_window":
                cell_denom["missed_windows"] += 1
                cell_denom["abstentions_including_missed"] += 1
            else:
                cell_denom["abstentions"] += 1
                cell_denom["abstentions_including_missed"] += 1

            lnk = _select_link_for_prediction(links_by_pid.get(fc.prediction_id, ()), revision_mode=revision_mode) if fc else None
            ev = outcomes_by_id.get(lnk.outcome_id) if lnk is not None else None

            if lnk is not None and ev is not None and fc is not None:
                cell_denom["verified_outcomes"] += 1
                if _is_primary_eligible_pair(exp=exp, el=el, fc=fc, lnk=lnk, ev=ev):
                    cell_denom["completed_evaluation_pairs"] += 1
                    cell_denom["fallback_inclusive_evaluation_pairs"] += 1
                    if est == "forecast_generated":
                        cell_denom["direct_ml_evaluation_pairs"] += 1
                    eval_pairs.append({
                        "forecast": fc,
                        "outcome": ev,
                        "link": lnk,
                        "is_direct_ml": est == "forecast_generated",
                        "listing_date": ev.listing_date,
                    })
                else:
                    cell_denom["linked_ineligible_pairs"] += 1
            else:
                vis_ev = _select_outcome_for_cid(outcomes_by_cid.get(cid, ()), revision_mode=revision_mode)
                if vis_ev is not None:
                    cell_denom["verified_outcomes"] += 1
                    cell_denom["verified_outcomes_unlinked"] += 1
                elif cid in unresolved_q_cids:
                    cell_denom["quarantined_outcomes"] += 1
                elif latest_states.get(cid) in _UNAVAILABLE_STATES:
                    cell_denom["unavailable_or_cancelled_outcomes"] += 1
                else:
                    cell_denom["pending_outcomes"] += 1

        tot_q, unres_q = _quarantine_counts_for_cell(cell_cids, seg, stg)
        cell_denom["total_quarantine_records"] = tot_q
        cell_denom["unresolved_quarantine_records"] = unres_q
        final_cell_denom = _finalize_denominator_summary(cell_denom)

        for k in (
            "eligible_windows", "committed_forecast_rows", "without_committed_forecast",
            "generated_forecasts", "direct_model_forecasts", "baseline_fallbacks",
            "abstentions", "abstentions_including_missed", "missed_windows",
            "pending_outcomes", "quarantined_outcomes", "unavailable_or_cancelled_outcomes",
            "verified_outcomes", "verified_outcomes_unlinked", "linked_ineligible_pairs",
            "completed_evaluation_pairs", "direct_ml_evaluation_pairs", "fallback_inclusive_evaluation_pairs",
        ):
            exp_denom[k] += cell_denom[k]
        for st_k, st_v in cell_denom["eligibility_status_breakdown"].items():
            exp_denom["eligibility_status_breakdown"][st_k] = exp_denom["eligibility_status_breakdown"].get(st_k, 0) + st_v

        # Reconstruct hash-verified causal comparators if evaluation pairs exist
        y_vals = [float(p["outcome"].open_gain_pct) for p in eval_pairs]
        ld_vals = [p["listing_date"] for p in eval_pairs]
        pt_vals = [p["forecast"].point_pred for p in eval_pairs]
        bl_vals = [p["forecast"].baseline_pred for p in eval_pairs]
        bl_ids = [p["forecast"].baseline_id for p in eval_pairs]
        ml_flags = [bool(p["is_direct_ml"]) for p in eval_pairs]
        p10_vals = [p["forecast"].interval_p10 for p in eval_pairs]
        p90_vals = [p["forecast"].interval_p90 for p in eval_pairs]
        iv_methods = [p["forecast"].interval_method for p in eval_pairs]
        prob_vals = [p["forecast"].p_positive for p in eval_pairs]
        prob_srcs = [p["forecast"].prob_source for p in eval_pairs]

        if include_historical_comparator and eval_pairs:
            comp_q10, comp_q90, comp_pos, comp_status = _reconstruct_causal_comparators(
                eval_pairs, history_candidates=history_candidates,
            )
        elif eval_pairs:
            comp_q10 = comp_q90 = comp_pos = None
            comp_status = "comparator_disabled"
        else:
            comp_q10 = comp_q90 = comp_pos = None
            comp_status = "empty"

        point_eval = PM.evaluate_point_predictions(
            y=y_vals,
            pred=pt_vals,
            baseline_pred=bl_vals,
            listing_dates=ld_vals,
            is_direct_ml=ml_flags,
            baseline_ids=bl_ids,
        )
        interval_eval = PM.evaluate_intervals(
            y=y_vals,
            p10=p10_vals,
            p90=p90_vals,
            listing_dates=ld_vals,
            interval_methods=iv_methods,
            comp_p10=comp_q10,
            comp_p90=comp_q90,
            comparator_status=comp_status,
        )
        prob_eval = PM.evaluate_probabilities(
            y=y_vals,
            p_positive=prob_vals,
            listing_dates=ld_vals,
            prob_sources=prob_srcs,
            comp_p_pos=comp_pos,
            comparator_status=comp_status,
        )
        n_weeks = PM.count_independent_listing_weeks(ld_vals)
        look_progress = PM.summarize_sample_maturity(
            n_completed_pairs=len(eval_pairs),
            n_weeks=n_weeks,
            min_protocol_sample=int(exp.min_eligible_sample_size),
            min_protocol_weeks=int(exp.acceptance_criteria.get("min_independent_weeks", PM.MIN_PROTOCOL_WEEKS)),
            planned_sample_reviews=exp.planned_sample_reviews,
        )

        cells_out.append({
            "market_segment": seg,
            "stage": stg,
            "is_reused_only": False,
            "independent_eval_allowed": True,
            "denominator": final_cell_denom,
            "point_evaluation": point_eval,
            "interval_evaluation": interval_eval,
            "probability_evaluation": prob_eval,
            "protocol_look_progress": look_progress,
        })

    # Experiment-wide quarantine counts (restricted to cohort / experiment & optional segment/stage filter)
    exp_tot_q = 0
    exp_unres_q = 0
    for q in all_quarantines:
        if q.experiment_id is not None and q.experiment_id != exp.experiment_id:
            continue
        if q.experiment_id is None and q.canonical_ipo_id not in cohort_cids:
            continue
        if segment is not None and q.market_segment is not None and q.market_segment != segment:
            continue
        if stage is not None and q.requested_stage is not None and q.requested_stage != stage:
            continue
        exp_tot_q += 1
    for q in unresolved_quarantines:
        if q.experiment_id is not None and q.experiment_id != exp.experiment_id:
            continue
        if q.experiment_id is None and q.canonical_ipo_id not in cohort_cids:
            continue
        if segment is not None and q.market_segment is not None and q.market_segment != segment:
            continue
        if stage is not None and q.requested_stage is not None and q.requested_stage != stage:
            continue
        exp_unres_q += 1
    exp_denom["total_quarantine_records"] = exp_tot_q
    exp_denom["unresolved_quarantine_records"] = exp_unres_q

    created_after_as_of = as_of_dt is not None and cutoffs.normalize_utc(exp.created_at_utc) > as_of_dt

    cell_comp_statuses = [
        c["interval_evaluation"]["comparator_status"]
        for c in cells_out
        if not c.get("is_reused_only") and c["denominator"]["completed_evaluation_pairs"] > 0
    ]
    exp_bh_status = _summarize_baseline_history_status(cell_comp_statuses)

    return {
        "experiment_id": exp.experiment_id,
        "name": exp.name,
        "status": exp.status,
        "protocol_version": exp.protocol_version,
        "bundle_version": exp.bundle_version,
        "source_hashes": {
            "bundle_version": exp.bundle_version,
            "bundle_sha256": exp.bundle_sha256,
            "dataset_sha256": exp.dataset_sha256,
            "source_fingerprint": exp.source_fingerprint,
            "feature_schema_version": exp.feature_schema_version,
            "feature_registry_hash": exp.feature_registry_hash,
            "preprocessing_config_hash": exp.preprocessing_config_hash,
            "calibration_config_hash": exp.calibration_config_hash,
            "ordered_feature_schema_hash": exp.ordered_feature_schema_hash,
            "baseline_policy_version": exp.baseline_policy_version,
            "fallback_policy_version": exp.fallback_policy_version,
            "protocol_checksum": exp.protocol_checksum,
        },
        "baseline_history_status": exp_bh_status,
        "primary_segment": exp.primary_segment,
        "primary_stage": exp.primary_stage,
        "planned_review_date": exp.planned_review_date,
        "planned_sample_reviews": list(exp.planned_sample_reviews),
        "min_eligible_sample_size": int(exp.min_eligible_sample_size),
        "created_at_utc": exp.created_at_utc,
        "activated_at_utc": exp.activated_at_utc,
        "created_after_as_of": created_after_as_of,
        "excluded_by_listing_date_filter": excluded_by_date,
        "denominator_summary": _finalize_denominator_summary(exp_denom),
        "reused_pre_listing_summary": exp_reused,
        "cells": cells_out,
    }


def _summarize_baseline_history_status(statuses: Sequence[str]) -> str:
    """Summarize causal baseline-history comparator availability across evaluated cells."""
    uniq = {str(s) for s in statuses if s}
    if not uniq:
        return "empty"
    if uniq == {"hash_verified_causal_history"}:
        return "hash_verified_causal_history"
    if uniq == {"unavailable_without_baseline_history"}:
        return "unavailable_without_baseline_history"
    if uniq == {"comparator_disabled"}:
        return "comparator_disabled"
    if "hash_verified_causal_history" in uniq or "partial_hash_verified_causal_history" in uniq:
        return "partial_hash_verified_causal_history"
    if "unavailable_without_baseline_history" in uniq:
        return "unavailable_without_baseline_history"
    return sorted(uniq)[0]


def build_monitoring_report(
    db_path: Path | str | None = None,
    *,
    experiment_id: str | None = None,
    segment: str | None = None,
    stage: str | None = None,
    listing_date_from: date | str | None = None,
    listing_date_to: date | str | None = None,
    outcome_revision_mode: str = "latest",
    as_of_utc: datetime | str | None = None,
    ipos_path: Path | str | None = None,
    history_df: pd.DataFrame | None = None,
    include_historical_comparator: bool = True,
) -> dict[str, Any]:
    """Generate a reproducible, aggregate-only read-only monitoring report comparing forecasts to outcomes."""
    rev_mode = _validate_revision_mode(outcome_revision_mode)
    as_of_dt = _parse_optional_utc(as_of_utc, label="as_of_utc")
    ld_from = _parse_optional_date(listing_date_from, label="listing_date_from")
    ld_to = _parse_optional_date(listing_date_to, label="listing_date_to")
    if ld_from is not None and ld_to is not None and ld_from > ld_to:
        raise ValueError(f"listing_date_from ({ld_from}) must be <= listing_date_to ({ld_to})")

    path = _resolve_db_path(db_path)
    now_iso = datetime.now(timezone.utc).isoformat()
    filters_meta = {
        "experiment_id": experiment_id,
        "segment": segment,
        "stage": stage,
        "listing_date_from": ld_from.isoformat() if ld_from else None,
        "listing_date_to": ld_to.isoformat() if ld_to else None,
        "outcome_revision_mode": rev_mode,
        "as_of_utc": as_of_dt.isoformat() if as_of_dt else None,
        "as_of_mode": "point_in_time" if as_of_dt else "unbounded_current",
    }
    governance = {
        "monitoring_only": True,
        "promotion_decision": "none",
        "experiment_activation_performed": False,
        "live_collection_performed": False,
        "network_calls": 0,
        "aggregate_only": True,
    }
    thresholds = {
        "min_descriptive_sample": PM.MIN_DESCRIPTIVE_SAMPLE,
        "min_cal_slope_sample": PM.MIN_CAL_SLOPE_SAMPLE,
        "min_ci_rows": PM.MIN_CI_ROWS,
        "min_ci_weeks": PM.MIN_CI_WEEKS,
        "min_protocol_sample": PM.MIN_PROTOCOL_SAMPLE,
        "min_protocol_weeks": PM.MIN_PROTOCOL_WEEKS,
        "nominal_interval_coverage_pct": PM.NOMINAL_INTERVAL_COVERAGE_PCT,
        "interval_target_band_pct": list(PM.INTERVAL_TARGET_BAND_PCT),
    }

    if path.is_symlink():
        return redact_mapping(PM.sanitize_json_numbers({
            "report_version": MONITORING_REPORT_VERSION,
            "generated_at_utc": now_iso,
            "exists": True,
            "integrity_verified": False,
            "status": "integrity_verification_failed",
            "cohort_empty": True,
            "insufficient_for_evaluation": True,
            "genuine_prospective_records_present": False,
            "filters": filters_meta,
            "governance": governance,
            "thresholds": thresholds,
            "errors": ["refusing_symlinked_research_db"],
            "overall_denominator_summary": _empty_denominator_summary(),
            "experiments": [],
        }))

    if not path.exists():
        return redact_mapping(PM.sanitize_json_numbers({
            "report_version": MONITORING_REPORT_VERSION,
            "generated_at_utc": now_iso,
            "exists": False,
            "integrity_verified": False,
            "status": "empty_cohort",
            "cohort_empty": True,
            "insufficient_for_evaluation": True,
            "genuine_prospective_records_present": False,
            "note": "Research ledger database does not exist yet; zero prospective records available.",
            "filters": filters_meta,
            "governance": governance,
            "thresholds": thresholds,
            "errors": [],
            "overall_denominator_summary": _empty_denominator_summary(),
            "experiments": [],
        }))

    try:
        _, conn = OC._open_readonly_conn(path)
        if conn is None:
            raise MonitoringError("research_ledger_missing")
        with closing(conn):
            ver = _verify_all_on_conn(conn, experiment_id=experiment_id)
            if not ver["verified"]:
                return redact_mapping(PM.sanitize_json_numbers({
                    "report_version": MONITORING_REPORT_VERSION,
                    "generated_at_utc": now_iso,
                    "exists": True,
                    "integrity_verified": False,
                    "status": "integrity_verification_failed",
                    "cohort_empty": True,
                    "insufficient_for_evaluation": True,
                    "genuine_prospective_records_present": False,
                    "filters": filters_meta,
                    "governance": governance,
                    "thresholds": thresholds,
                    "errors": ver["errors"],
                    "integrity": ver,
                    "overall_denominator_summary": _empty_denominator_summary(),
                    "experiments": [],
                }))
            snap = _load_snapshot_records(conn, as_of_dt=as_of_dt)
    except (sqlite3.Error, FL.LedgerError, OC.OutcomeError, PR.ExperimentError, MonitoringError, OSError, ValueError, KeyError) as exc:
        return redact_mapping(PM.sanitize_json_numbers({
            "report_version": MONITORING_REPORT_VERSION,
            "generated_at_utc": now_iso,
            "exists": True,
            "integrity_verified": False,
            "status": "integrity_verification_failed",
            "cohort_empty": True,
            "insufficient_for_evaluation": True,
            "genuine_prospective_records_present": False,
            "filters": filters_meta,
            "governance": governance,
            "thresholds": thresholds,
            "errors": [redact_diagnostic(f"monitoring_error: {type(exc).__name__}: {exc}")],
            "overall_denominator_summary": _empty_denominator_summary(),
            "experiments": [],
        }))

    target_exps: list[PR.ProspectiveExperiment] = []
    for exp in snap["experiments"]:
        if experiment_id is not None:
            if exp.experiment_id == experiment_id:
                target_exps.append(exp)
        else:
            if as_of_dt is not None and cutoffs.normalize_utc(exp.created_at_utc) > as_of_dt:
                continue
            target_exps.append(exp)

    # Load historical comparator pool only when at least one eligible primary link exists
    any_primary_links = any(
        lnk.linkage_status == "LINKED_PRIMARY"
        for lnks in snap["links_by_pid"].values()
        for lnk in lnks
    )
    if include_historical_comparator and any_primary_links:
        history_candidates = _build_readonly_merged_history(
            outcomes_by_cid=snap["outcomes_by_cid"],
            revision_mode=rev_mode,
            history_df=history_df,
            ipos_path=ipos_path,
        )
    else:
        history_candidates = ()

    exp_reports = [
        _evaluate_experiment(
            exp,
            snap=snap,
            segment=segment,
            stage=stage,
            listing_from=ld_from,
            listing_to=ld_to,
            revision_mode=rev_mode,
            as_of_dt=as_of_dt,
            history_candidates=history_candidates,
            include_historical_comparator=include_historical_comparator,
        )
        for exp in target_exps
    ]

    overall_raw = _empty_denominator_summary()
    overall_reused = _empty_reused_summary()
    has_any_sufficient_cell = False

    for er in exp_reports:
        ds = er["denominator_summary"]
        for k in (
            "eligible_windows", "committed_forecast_rows", "without_committed_forecast",
            "generated_forecasts", "direct_model_forecasts", "baseline_fallbacks",
            "abstentions", "abstentions_including_missed", "missed_windows",
            "pending_outcomes", "quarantined_outcomes", "unresolved_quarantine_records",
            "total_quarantine_records", "unavailable_or_cancelled_outcomes",
            "verified_outcomes", "verified_outcomes_unlinked", "linked_ineligible_pairs",
            "completed_evaluation_pairs", "direct_ml_evaluation_pairs", "fallback_inclusive_evaluation_pairs",
        ):
            overall_raw[k] += int(ds[k])
        for st_k, st_v in ds["eligibility_status_breakdown"].items():
            overall_raw["eligibility_status_breakdown"][st_k] = overall_raw["eligibility_status_breakdown"].get(st_k, 0) + st_v
        rs = er["reused_pre_listing_summary"]
        for k in (
            "reused_pre_listing_records",
            "reused_pre_listing_linked",
            "reused_pre_listing_missed_close",
            "reused_parity_verified",
            "reused_parity_mismatches",
        ):
            overall_reused[k] += int(rs[k])
        for cell in er["cells"]:
            if not cell.get("is_reused_only") and cell["point_evaluation"]["fallback_inclusive"]["sufficient_for_descriptive"]:
                has_any_sufficient_cell = True

    overall_denom = _finalize_denominator_summary(overall_raw)
    cohort_empty = (overall_denom["eligible_windows"] == 0 and overall_reused["reused_pre_listing_records"] == 0)
    insufficient_for_eval = cohort_empty or not has_any_sufficient_cell

    if cohort_empty:
        status = "empty_cohort"
    elif not has_any_sufficient_cell:
        status = "insufficient_evidence"
    else:
        status = "monitoring_active"

    has_records = bool(snap["forecasts"] or snap["eligibility_rows"] or snap["outcomes_by_id"])
    overall_bh_status = _summarize_baseline_history_status(
        [er["baseline_history_status"] for er in exp_reports if er.get("baseline_history_status") and er["baseline_history_status"] != "empty"]
    )

    return redact_mapping(PM.sanitize_json_numbers({
        "report_version": MONITORING_REPORT_VERSION,
        "generated_at_utc": now_iso,
        "exists": True,
        "integrity_verified": True,
        "status": status,
        "cohort_empty": cohort_empty,
        "insufficient_for_evaluation": insufficient_for_eval,
        "genuine_prospective_records_present": has_records,
        "experiment_found": (True if experiment_id is None else len(target_exps) > 0),
        "baseline_history_status": overall_bh_status,
        "filters": filters_meta,
        "governance": governance,
        "thresholds": thresholds,
        "integrity": ver,
        "overall_denominator_summary": overall_denom,
        "overall_reused_pre_listing_summary": overall_reused,
        "experiments": exp_reports,
    }))


def build_monitoring_status(
    db_path: Path | str | None = None,
    *,
    experiment_id: str | None = None,
    segment: str | None = None,
    stage: str | None = None,
    listing_date_from: date | str | None = None,
    listing_date_to: date | str | None = None,
    outcome_revision_mode: str = "latest",
    as_of_utc: datetime | str | None = None,
) -> dict[str, Any]:
    """Return compact, aggregate-only read-only prospective monitoring status without heavy comparator loading."""
    report = build_monitoring_report(
        db_path,
        experiment_id=experiment_id,
        segment=segment,
        stage=stage,
        listing_date_from=listing_date_from,
        listing_date_to=listing_date_to,
        outcome_revision_mode=outcome_revision_mode,
        as_of_utc=as_of_utc,
        include_historical_comparator=False,
    )
    exp_summaries = [
        {
            "experiment_id": er["experiment_id"],
            "status": er["status"],
            "primary_segment": er["primary_segment"],
            "primary_stage": er["primary_stage"],
            "planned_review_date": er["planned_review_date"],
            "eligible_windows": er["denominator_summary"]["eligible_windows"],
            "generated_forecasts": er["denominator_summary"]["generated_forecasts"],
            "pending_outcomes": er["denominator_summary"]["pending_outcomes"],
            "quarantined_outcomes": er["denominator_summary"]["quarantined_outcomes"],
            "completed_evaluation_pairs": er["denominator_summary"]["completed_evaluation_pairs"],
            "reused_pre_listing_records": er["reused_pre_listing_summary"]["reused_pre_listing_records"],
            "cells_count": len(er["cells"]),
        }
        for er in report.get("experiments", [])
    ]
    return redact_mapping(PM.sanitize_json_numbers({
        "report_version": report["report_version"],
        "generated_at_utc": report["generated_at_utc"],
        "read_only": True,
        "network_calls": 0,
        "exists": report["exists"],
        "integrity_verified": report["integrity_verified"],
        "status": report["status"],
        "cohort_empty": report["cohort_empty"],
        "insufficient_for_evaluation": report["insufficient_for_evaluation"],
        "genuine_prospective_records_present": report["genuine_prospective_records_present"],
        "filters": report["filters"],
        "governance": report["governance"],
        "errors": report.get("errors") or report.get("integrity", {}).get("errors", []),
        "overall_denominator_summary": report["overall_denominator_summary"],
        "overall_reused_pre_listing_summary": report.get("overall_reused_pre_listing_summary", _empty_reused_summary()),
        "experiments": exp_summaries,
    }))
