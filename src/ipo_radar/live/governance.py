"""Task 08E — Governance disposition storage, checkpoint review orchestration, and audit trail.

Builds strictly on top of Task 08D `build_monitoring_report()`, Task 08A `forecast_ledger.py`,
and Task 08C `outcomes.py`. Adds an additive, versioned, trigger-protected governance schema to
`research_ledger.sqlite` ONLY when recording a disposition against an already-initialized ledger.

Never initializes absent storage on read or failed preflight, never activates experiments,
never modifies model weights or forecasts/outcomes, and never makes network calls.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import sqlite3
import uuid
from collections.abc import Callable, Mapping
from contextlib import closing
from dataclasses import asdict, dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from ipo_radar import config
from ipo_radar.live import forecast_ledger as FL, monitoring as MON, outcomes as OC
from ipo_radar.model import (
    prospective as PR,
    prospective_governance as PG,
    prospective_metrics as PM,
)
from ipo_radar.redact import redact_diagnostic, redact_mapping

GOVERNANCE_SCHEMA_VERSION = 1
GOVERNANCE_MIGRATIONS_TABLE = "governance_migrations"
GOVERNANCE_DISPOSITIONS_TABLE = "governance_dispositions"
GOVERNANCE_AUDIT_TABLE = "governance_audit_events"
GOVERNANCE_ALL_TABLES: tuple[str, ...] = (
    GOVERNANCE_MIGRATIONS_TABLE,
    GOVERNANCE_DISPOSITIONS_TABLE,
    GOVERNANCE_AUDIT_TABLE,
)


@dataclass(frozen=True)
class GovernanceDispositionRecord:
    """Immutable operator governance disposition tied to a deterministic checkpoint review."""

    disposition_id: str
    experiment_id: str
    disposition_seq: int
    disposition: str
    reviewer: str
    reason: str
    notes: str
    checkpoint_digest: str
    payload_fingerprint: str
    idempotency_key: str
    review_state: str
    report_status: str
    as_of_utc: str | None
    outcome_revision_mode: str
    filters: dict[str, Any]
    eligible_windows: int
    completed_evaluation_pairs: int
    baseline_history_status: str
    promotion_decision: str
    recorded_at_utc: str
    record_checksum: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _disposition_payload(rec: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "disposition_id": str(rec["disposition_id"]),
        "experiment_id": str(rec["experiment_id"]),
        "disposition_seq": int(rec["disposition_seq"]),
        "disposition": str(rec["disposition"]),
        "reviewer": str(rec["reviewer"]),
        "reason": str(rec.get("reason") or ""),
        "notes": str(rec.get("notes") or ""),
        "checkpoint_digest": str(rec["checkpoint_digest"]),
        "payload_fingerprint": str(rec["payload_fingerprint"]),
        "idempotency_key": str(rec["idempotency_key"]),
        "review_state": str(rec["review_state"]),
        "report_status": str(rec["report_status"]),
        "as_of_utc": rec.get("as_of_utc"),
        "outcome_revision_mode": str(rec["outcome_revision_mode"]),
        "filters": dict(rec.get("filters") or {}),
        "eligible_windows": int(rec["eligible_windows"]),
        "completed_evaluation_pairs": int(rec["completed_evaluation_pairs"]),
        "baseline_history_status": str(rec["baseline_history_status"]),
        "promotion_decision": str(rec["promotion_decision"]),
        "recorded_at_utc": str(rec["recorded_at_utc"]),
    }


def verify_disposition_record_integrity(
    raw: GovernanceDispositionRecord | Mapping[str, Any],
) -> GovernanceDispositionRecord:
    """Verify required fields, disposition rules, non-promotion invariant, and SHA-256 checksum."""
    data = asdict(raw) if isinstance(raw, GovernanceDispositionRecord) else dict(raw)
    payload = _disposition_payload(data)
    if payload["disposition"] not in PG.GOVERNANCE_DISPOSITIONS:
        raise PG.GovernanceError(f"corrupt_governance_disposition: invalid disposition {payload['disposition']!r}")
    if payload["promotion_decision"] != "none":
        raise PG.GovernanceError("corrupt_governance_disposition: promotion_decision must be 'none'")
    if payload["disposition_seq"] < 1:
        raise PG.GovernanceError("corrupt_governance_disposition: disposition_seq must be >= 1")
    expected = FL._canon_checksum(payload)
    got = str(data.get("record_checksum") or "")
    if not got or not hmac.compare_digest(expected, got):
        raise PG.GovernanceError("corrupt_governance_disposition: record_checksum mismatch")
    return GovernanceDispositionRecord(**payload, record_checksum=got)


def _has_governance_schema(conn: sqlite3.Connection) -> bool:
    return FL._table_exists(conn, GOVERNANCE_MIGRATIONS_TABLE) and all(
        FL._table_exists(conn, tbl) for tbl in GOVERNANCE_ALL_TABLES
    )


def _ensure_governance_tables(conn: sqlite3.Connection) -> None:
    conn.execute("PRAGMA foreign_keys=ON")
    if _has_governance_schema(conn):
        row = conn.execute(f"SELECT COALESCE(MAX(version), 0) FROM {GOVERNANCE_MIGRATIONS_TABLE}").fetchone()
        if row and int(row[0]) >= GOVERNANCE_SCHEMA_VERSION:
            return
    now_iso = FL._utc_now_iso()
    conn.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {GOVERNANCE_MIGRATIONS_TABLE} (
            version INTEGER PRIMARY KEY,
            applied_at_utc TEXT NOT NULL,
            description TEXT NOT NULL
        )
        """
    )
    conn.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {GOVERNANCE_DISPOSITIONS_TABLE} (
            disposition_id TEXT PRIMARY KEY,
            experiment_id TEXT NOT NULL,
            disposition_seq INTEGER NOT NULL,
            disposition TEXT NOT NULL,
            reviewer TEXT NOT NULL,
            reason TEXT NOT NULL,
            notes TEXT NOT NULL,
            checkpoint_digest TEXT NOT NULL,
            payload_fingerprint TEXT NOT NULL,
            idempotency_key TEXT NOT NULL,
            review_state TEXT NOT NULL,
            report_status TEXT NOT NULL,
            as_of_utc TEXT,
            outcome_revision_mode TEXT NOT NULL,
            filters_json TEXT NOT NULL,
            eligible_windows INTEGER NOT NULL,
            completed_evaluation_pairs INTEGER NOT NULL,
            baseline_history_status TEXT NOT NULL,
            promotion_decision TEXT NOT NULL,
            recorded_at_utc TEXT NOT NULL,
            payload_json TEXT NOT NULL,
            record_checksum TEXT NOT NULL,
            UNIQUE (experiment_id, disposition_seq),
            UNIQUE (experiment_id, idempotency_key),
            FOREIGN KEY (experiment_id) REFERENCES {FL.EXPERIMENTS_TABLE}(experiment_id)
        )
        """
    )
    conn.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {GOVERNANCE_AUDIT_TABLE} (
            event_id INTEGER PRIMARY KEY AUTOINCREMENT,
            event_time_utc TEXT NOT NULL,
            event_type TEXT NOT NULL,
            experiment_id TEXT,
            disposition_id TEXT,
            details_json TEXT NOT NULL,
            event_checksum TEXT NOT NULL
        )
        """
    )
    for tbl in (GOVERNANCE_DISPOSITIONS_TABLE, GOVERNANCE_AUDIT_TABLE):
        conn.execute(
            f"CREATE TRIGGER IF NOT EXISTS {tbl}_no_update BEFORE UPDATE ON {tbl} "
            f"BEGIN SELECT RAISE(ABORT, '{tbl} is immutable'); END"
        )
        conn.execute(
            f"CREATE TRIGGER IF NOT EXISTS {tbl}_no_delete BEFORE DELETE ON {tbl} "
            f"BEGIN SELECT RAISE(ABORT, '{tbl} is immutable'); END"
        )
    conn.execute(
        f"INSERT OR IGNORE INTO {GOVERNANCE_MIGRATIONS_TABLE} (version, applied_at_utc, description) VALUES (?, ?, ?)",
        (GOVERNANCE_SCHEMA_VERSION, now_iso, "Task 08E immutable governance dispositions and audit trail"),
    )


def _append_governance_audit(
    conn: sqlite3.Connection,
    *,
    event_type: str,
    experiment_id: str | None = None,
    disposition_id: str | None = None,
    details: Mapping[str, Any] | None = None,
    now_iso: str,
) -> None:
    clean = redact_mapping(dict(details or {}))
    djson = json.dumps(clean, sort_keys=True, separators=(",", ":"), default=str)
    ev_p = {
        "event_time_utc": str(now_iso),
        "event_type": str(event_type),
        "experiment_id": experiment_id,
        "disposition_id": disposition_id,
        "details_json": djson,
    }
    csum = FL._canon_checksum(ev_p)
    conn.execute(
        f"""
        INSERT INTO {GOVERNANCE_AUDIT_TABLE} (
            event_time_utc, event_type, experiment_id, disposition_id, details_json, event_checksum
        ) VALUES (?, ?, ?, ?, ?, ?)
        """,
        (str(now_iso), str(event_type), experiment_id, disposition_id, djson, csum),
    )


def _verify_governance_tables_only_on_conn(
    conn: sqlite3.Connection,
    *,
    require_tables: bool = False,
) -> dict[str, Any]:
    """Verify additive governance schema tables, immutability triggers, sequences, and checksums."""
    errors: list[str] = []
    counts = {
        "governance_dispositions": 0,
        "governance_audit_events": 0,
    }
    missing_tbls = [t for t in GOVERNANCE_ALL_TABLES if not FL._table_exists(conn, t)]
    if missing_tbls:
        if not require_tables and len(missing_tbls) == len(GOVERNANCE_ALL_TABLES):
            return {
                "governance_schema_version": 0,
                "governance_checksums_ok": True,
                "counts": counts,
                "errors": errors,
            }
        errors.extend(f"missing_governance_table:{t}" for t in missing_tbls)
        return {
            "governance_schema_version": 0,
            "governance_checksums_ok": False,
            "counts": counts,
            "errors": errors,
        }

    for tbl in (GOVERNANCE_DISPOSITIONS_TABLE, GOVERNANCE_AUDIT_TABLE):
        for op in ("update", "delete"):
            trig = conn.execute(
                "SELECT sql FROM sqlite_master WHERE type='trigger' AND name=?",
                (f"{tbl}_no_{op}",),
            ).fetchone()
            if trig is None:
                errors.append(f"{tbl}:missing_immutability_trigger:{op}")
            elif "RAISE(ABORT" not in str(trig[0]).upper() or f"BEFORE {op.upper()}" not in str(trig[0]).upper():
                errors.append(f"{tbl}:invalid_immutability_trigger:{op}")

    seq_chains: dict[str, list[int]] = {}
    cursor = conn.execute(
        f"SELECT * FROM {GOVERNANCE_DISPOSITIONS_TABLE} ORDER BY experiment_id ASC, disposition_seq ASC"
    )
    cols = [c[0] for c in cursor.description]
    for row in cursor.fetchall():
        counts["governance_dispositions"] += 1
        sql_row = dict(zip(cols, row))
        did = str(sql_row.get("disposition_id") or "?")
        try:
            rec = verify_disposition_record_integrity(json.loads(str(sql_row["payload_json"])))
            if not hmac.compare_digest(rec.record_checksum, str(sql_row["record_checksum"])):
                errors.append(f"governance_disposition:{did}:column_checksum_mismatch")
            rec_dict = rec.to_dict()
            for col_name, col_val in sql_row.items():
                if col_name in ("payload_json", "record_checksum"):
                    continue
                if col_name == "filters_json":
                    if json.loads(str(col_val)) != rec_dict["filters"]:
                        errors.append(f"governance_disposition:{did}:filters_column_mismatch")
                elif col_name in rec_dict and col_val != rec_dict[col_name]:
                    errors.append(f"governance_disposition:{did}:column_payload_mismatch:{col_name}")
            seq_chains.setdefault(rec.experiment_id, []).append(rec.disposition_seq)
        except Exception as exc:
            errors.append(f"governance_disposition:{did}:{type(exc).__name__}")

    for eid, seqs in seq_chains.items():
        if seqs != list(range(1, len(seqs) + 1)):
            errors.append(f"governance_disposition_chain:{eid}:non_contiguous_seq")

    for ev_id, ts, etype, eid, did, dj, csum in conn.execute(
        f"SELECT event_id, event_time_utc, event_type, experiment_id, disposition_id, details_json, event_checksum FROM {GOVERNANCE_AUDIT_TABLE}"
    ).fetchall():
        counts["governance_audit_events"] += 1
        ev_p = {
            "event_time_utc": ts,
            "event_type": etype,
            "experiment_id": eid,
            "disposition_id": did,
            "details_json": dj,
        }
        if not hmac.compare_digest(FL._canon_checksum(ev_p), str(csum)):
            errors.append(f"governance_audit:{ev_id}:checksum_mismatch")

    return {
        "governance_schema_version": GOVERNANCE_SCHEMA_VERSION,
        "governance_checksums_ok": len(errors) == 0,
        "counts": counts,
        "errors": errors,
    }


def _query_dispositions_on_conn(
    conn: sqlite3.Connection,
    *,
    experiment_id: str | None = None,
    as_of_utc: str | None = None,
) -> list[GovernanceDispositionRecord]:
    if not _has_governance_schema(conn):
        return []
    where = "WHERE experiment_id = ?" if experiment_id is not None else ""
    params: tuple[Any, ...] = (str(experiment_id),) if experiment_id is not None else ()
    rows = conn.execute(
        f"""
        SELECT payload_json, record_checksum FROM {GOVERNANCE_DISPOSITIONS_TABLE}
        {where}
        ORDER BY experiment_id ASC, disposition_seq ASC
        """,
        params,
    ).fetchall()
    as_of_dt = MON._parse_optional_utc(as_of_utc, label="as_of_utc") if as_of_utc is not None else None
    out: list[GovernanceDispositionRecord] = []
    for pj, csum in rows:
        rec = verify_disposition_record_integrity(json.loads(str(pj)))
        if not hmac.compare_digest(rec.record_checksum, str(csum)):
            raise PG.GovernanceError(f"governance_disposition:{rec.disposition_id}:column_checksum_mismatch")
        if as_of_dt is not None and MON.cutoffs.normalize_utc(rec.recorded_at_utc) > as_of_dt:
            continue
        out.append(rec)
    return out


def list_dispositions_readonly(
    db_path: Path | str | None = None,
    *,
    experiment_id: str | None = None,
    as_of_utc: datetime | str | None = None,
) -> dict[str, Any]:
    """Strictly read-only listing of recorded governance dispositions (never initializes storage)."""
    path = Path(db_path) if db_path is not None else config.RESEARCH_DB
    as_of_dt = MON._parse_optional_utc(as_of_utc, label="as_of_utc")
    as_of_iso = as_of_dt.isoformat() if as_of_dt else None

    def _unavail(exists_v: bool, codes: list[str]) -> dict[str, Any]:
        payload = {
            "contract_version": PG.GOVERNANCE_CONTRACT_VERSION,
            "read_only": True,
            "network_calls": 0,
            "exists": exists_v,
            "integrity_verified": False,
            "status": "unavailable",
            "reason_codes": codes,
            "governance_schema_version": 0,
            "count": 0,
            "dispositions": [],
            "governance": {
                "promotion_decision": "none",
                "experiment_activation_performed": False,
            },
        }
        return redact_mapping(PM.sanitize_json_numbers(payload))

    if path.is_symlink():
        return _unavail(True, ["refusing_symlinked_research_db"])
    if not path.exists():
        return _unavail(False, ["missing_research_ledger"])

    try:
        _, conn = OC._open_readonly_conn(path)
        if conn is None:
            return _unavail(False, ["missing_research_ledger"])
        with closing(conn):
            if FL._current_schema_version(conn) < 2 or not FL._table_exists(conn, FL.EXPERIMENTS_TABLE):
                return _unavail(True, ["uninitialized_research_ledger"])
            ver = MON._verify_all_on_conn(conn, experiment_id=experiment_id)
            gov_ver = _verify_governance_tables_only_on_conn(conn, require_tables=False)
            all_errors = list(dict.fromkeys(list(ver.get("errors", [])) + list(gov_ver.get("errors", []))))
            if not ver.get("verified") or not gov_ver.get("governance_checksums_ok") or all_errors:
                return redact_mapping(PM.sanitize_json_numbers({
                    "contract_version": PG.GOVERNANCE_CONTRACT_VERSION,
                    "read_only": True,
                    "network_calls": 0,
                    "exists": True,
                    "integrity_verified": False,
                    "status": "integrity_verification_failed",
                    "reason_codes": ["integrity_verification_failed"],
                    "errors": all_errors,
                    "governance_schema_version": gov_ver.get("governance_schema_version", 0),
                    "count": 0,
                    "dispositions": [],
                    "governance": {
                        "promotion_decision": "none",
                        "experiment_activation_performed": False,
                    },
                }))
            recs = _query_dispositions_on_conn(conn, experiment_id=experiment_id, as_of_utc=as_of_iso)
            exp_found = True
            if experiment_id is not None:
                row = conn.execute(
                    f"SELECT 1 FROM {FL.EXPERIMENTS_TABLE} WHERE experiment_id = ?",
                    (str(experiment_id),),
                ).fetchone()
                exp_found = row is not None
            return redact_mapping(PM.sanitize_json_numbers({
                "contract_version": PG.GOVERNANCE_CONTRACT_VERSION,
                "read_only": True,
                "network_calls": 0,
                "exists": True,
                "integrity_verified": True,
                "experiment_found": exp_found,
                "status": "ok" if exp_found else "unavailable",
                "reason_codes": [] if exp_found else ["experiment_not_found"],
                "governance_schema_version": gov_ver.get("governance_schema_version", 0),
                "count": len(recs),
                "dispositions": [r.to_dict() for r in recs],
                "latest_disposition": recs[-1].to_dict() if recs else None,
                "governance": {
                    "promotion_decision": "none",
                    "experiment_activation_performed": False,
                },
            }))
    except (sqlite3.Error, FL.LedgerError, OC.OutcomeError, PR.ExperimentError, PG.GovernanceError, OSError, ValueError) as exc:
        return redact_mapping(PM.sanitize_json_numbers({
            "contract_version": PG.GOVERNANCE_CONTRACT_VERSION,
            "read_only": True,
            "network_calls": 0,
            "exists": True,
            "integrity_verified": False,
            "status": "integrity_verification_failed",
            "reason_codes": ["integrity_verification_failed"],
            "errors": [redact_diagnostic(f"governance_error: {type(exc).__name__}: {exc}")],
            "governance_schema_version": 0,
            "count": 0,
            "dispositions": [],
            "governance": {
                "promotion_decision": "none",
                "experiment_activation_performed": False,
            },
        }))


def build_checkpoint_review(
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
    """Build a deterministic, read-only Task 08E checkpoint review over `build_monitoring_report`."""
    path = Path(db_path) if db_path is not None else config.RESEARCH_DB
    report = MON.build_monitoring_report(
        path,
        experiment_id=experiment_id,
        segment=segment,
        stage=stage,
        listing_date_from=listing_date_from,
        listing_date_to=listing_date_to,
        outcome_revision_mode=outcome_revision_mode,
        as_of_utc=as_of_utc,
        ipos_path=ipos_path,
        history_df=history_df,
        include_historical_comparator=include_historical_comparator,
    )
    review = PG.build_checkpoint_review_from_report(report, experiment_id=experiment_id)

    # Attach read-only disposition history summary when ledger exists and is intact
    if review["exists"] and review["integrity_verified"] and review.get("experiment_found", True):
        disp_info = list_dispositions_readonly(
            path, experiment_id=experiment_id, as_of_utc=review.get("as_of_utc"),
        )
        if not disp_info.get("integrity_verified"):
            review["integrity_verified"] = False
            review["review_state"] = "unavailable"
            review["available_evidence"] = [c for c in review["available_evidence"] if c != "ledger_and_outcome_integrity_verified"]
            if "integrity_verification_failed" not in review["missing_evidence"]:
                review["missing_evidence"].append("integrity_verification_failed")
            review["errors"] = list(dict.fromkeys(list(review.get("errors", [])) + list(disp_info.get("errors", []))))
            review["cohort_claim_statement"] = (
                "Monitoring storage or governance integrity failed; no cohort evaluation or performance claims can be made."
            )
            review["checkpoint_digest"] = PG._compute_checkpoint_digest(review)
        else:
            all_disps = disp_info.get("dispositions", [])
            by_exp: dict[str, list[dict[str, Any]]] = {}
            for d in all_disps:
                by_exp.setdefault(d["experiment_id"], []).append(d)
            for er in review["experiments"]:
                ed = by_exp.get(er["experiment_id"], [])
                er["disposition_count"] = len(ed)
                er["latest_disposition"] = ed[-1] if ed else None
            review["disposition_count"] = len(all_disps)
            review["latest_disposition"] = all_disps[-1] if all_disps else None
    else:
        review["disposition_count"] = 0
        review["latest_disposition"] = None

    finalized = redact_mapping(PM.sanitize_json_numbers(review))
    PG.validate_checkpoint_review_contract(finalized)
    return finalized


def record_governance_disposition(
    db_path: Path | str | None = None,
    *,
    experiment_id: str,
    disposition: str,
    reviewer: str,
    reason: str = "",
    notes: str = "",
    segment: str | None = None,
    stage: str | None = None,
    listing_date_from: date | str | None = None,
    listing_date_to: date | str | None = None,
    outcome_revision_mode: str = "latest",
    as_of_utc: datetime | str | None = None,
    ipos_path: Path | str | None = None,
    history_df: pd.DataFrame | None = None,
    include_historical_comparator: bool = True,
    idempotency_key: str | None = None,
    dry_run: bool = False,
    now_utc: datetime | None = None,
    clock: Callable[[], datetime] | None = None,
) -> dict[str, Any]:
    """Validate and atomically record an immutable governance disposition on an existing ledger.

    Does NOT create or initialize absent storage, does NOT activate experiments, and never promotes models.
    """
    exp_id = str(experiment_id or "").strip()
    if not exp_id:
        raise PG.GovernanceValidationError("experiment_id is required")

    disp, rev_raw, rsn_raw, nts_raw = PG.validate_disposition_input(
        disposition, reviewer=reviewer, reason=reason, notes=notes,
    )
    clean_reviewer = redact_diagnostic(rev_raw)
    clean_reason = redact_diagnostic(rsn_raw)
    clean_notes = redact_diagnostic(nts_raw)

    path = Path(db_path) if db_path is not None else config.RESEARCH_DB
    if path.is_symlink():
        out = {
            "contract_version": PG.GOVERNANCE_CONTRACT_VERSION,
            "dry_run": bool(dry_run),
            "mutated": False,
            "network_calls": 0,
            "exists": True,
            "integrity_verified": False,
            "recorded": False,
            "idempotent_replay": False,
            "status": "unavailable",
            "reason_codes": ["refusing_symlinked_research_db"],
            "message": "Refusing symlinked research ledger database.",
            "disposition_record": None,
            "governance": {
                "promotion_decision": "none",
                "experiment_activation_performed": False,
                "model_weights_modified": False,
            },
        }
        PG.validate_disposition_response_contract(out)
        return redact_mapping(PM.sanitize_json_numbers(out))

    if not path.exists():
        out = {
            "contract_version": PG.GOVERNANCE_CONTRACT_VERSION,
            "dry_run": bool(dry_run),
            "mutated": False,
            "network_calls": 0,
            "exists": False,
            "integrity_verified": False,
            "recorded": False,
            "idempotent_replay": False,
            "status": "unavailable",
            "reason_codes": ["missing_research_ledger"],
            "message": "Research ledger does not exist; storage was not initialized.",
            "disposition_record": None,
            "governance": {
                "promotion_decision": "none",
                "experiment_activation_performed": False,
                "model_weights_modified": False,
            },
        }
        PG.validate_disposition_response_contract(out)
        return redact_mapping(PM.sanitize_json_numbers(out))

    # Inspect schema & integrity strictly read-only before any write
    _, ro_conn = OC._open_readonly_conn(path)
    if ro_conn is None:
        out = {
            "contract_version": PG.GOVERNANCE_CONTRACT_VERSION,
            "dry_run": bool(dry_run),
            "mutated": False,
            "network_calls": 0,
            "exists": False,
            "integrity_verified": False,
            "recorded": False,
            "idempotent_replay": False,
            "status": "unavailable",
            "reason_codes": ["missing_research_ledger"],
            "disposition_record": None,
            "governance": {
                "promotion_decision": "none",
                "experiment_activation_performed": False,
                "model_weights_modified": False,
            },
        }
        PG.validate_disposition_response_contract(out)
        return redact_mapping(PM.sanitize_json_numbers(out))

    with closing(ro_conn):
        if FL._current_schema_version(ro_conn) < 2 or not FL._table_exists(ro_conn, FL.EXPERIMENTS_TABLE):
            out = {
                "contract_version": PG.GOVERNANCE_CONTRACT_VERSION,
                "dry_run": bool(dry_run),
                "mutated": False,
                "network_calls": 0,
                "exists": True,
                "integrity_verified": False,
                "recorded": False,
                "idempotent_replay": False,
                "status": "unavailable",
                "reason_codes": ["uninitialized_research_ledger"],
                "message": "Research ledger lacks v2 experiment schema; storage was not modified.",
                "disposition_record": None,
                "governance": {
                    "promotion_decision": "none",
                    "experiment_activation_performed": False,
                    "model_weights_modified": False,
                },
            }
            PG.validate_disposition_response_contract(out)
            return redact_mapping(PM.sanitize_json_numbers(out))

    review = build_checkpoint_review(
        path,
        experiment_id=exp_id,
        segment=segment,
        stage=stage,
        listing_date_from=listing_date_from,
        listing_date_to=listing_date_to,
        outcome_revision_mode=outcome_revision_mode,
        as_of_utc=as_of_utc,
        ipos_path=ipos_path,
        history_df=history_df,
        include_historical_comparator=include_historical_comparator,
    )
    if not review["integrity_verified"]:
        raise PG.GovernanceError(
            f"cannot record governance disposition on corrupt ledger: {review.get('errors', [])}"
        )
    if not review.get("experiment_found"):
        raise PR.ExperimentError(f"experiment {exp_id!r} not found")

    exp_entry = review["experiments"][0]
    key_material = {
        "experiment_id": exp_id,
        "disposition": disp,
        "reviewer": clean_reviewer,
        "reason": clean_reason,
        "notes": clean_notes,
        "checkpoint_digest": review["checkpoint_digest"],
        "as_of_utc": review["as_of_utc"],
        "outcome_revision_mode": review["outcome_revision_mode"],
        "filters": review["filters"],
    }
    payload_fp = hashlib.sha256(
        json.dumps(key_material, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    ).hexdigest()
    eff_idem = str(idempotency_key).strip() if idempotency_key else payload_fp

    if dry_run:
        existing_list = list_dispositions_readonly(path, experiment_id=exp_id)
        matched = next((d for d in existing_list["dispositions"] if d["idempotency_key"] == eff_idem), None)
        if matched is not None and matched["payload_fingerprint"] != payload_fp:
            raise PG.GovernanceIdempotencyConflictError(
                f"idempotency_key {eff_idem!r} already used for experiment {exp_id!r} with different disposition payload"
            )
        out = {
            "contract_version": PG.GOVERNANCE_CONTRACT_VERSION,
            "dry_run": True,
            "mutated": False,
            "network_calls": 0,
            "exists": True,
            "integrity_verified": True,
            "recorded": False,
            "idempotent_replay": matched is not None,
            "status": "idempotent_replay_preview" if matched is not None else "dry_run_valid",
            "reason_codes": [],
            "checkpoint_review": review,
            "disposition_record": matched,
            "governance": {
                "promotion_decision": "none",
                "experiment_activation_performed": False,
                "model_weights_modified": False,
            },
        }
        PG.validate_disposition_response_contract(out)
        return redact_mapping(PM.sanitize_json_numbers(out))

    ts_dt = (
        MON.cutoffs.normalize_utc(clock())
        if clock is not None
        else (MON.cutoffs.normalize_utc(now_utc) if now_utc is not None else datetime.now(timezone.utc))
    )
    ts_iso = ts_dt.strftime("%Y-%m-%dT%H:%M:%S.%f+00:00")

    def _tx(conn: sqlite3.Connection) -> tuple[GovernanceDispositionRecord, bool]:
        row_exp = conn.execute(
            f"SELECT protocol_json, protocol_checksum FROM {FL.EXPERIMENTS_TABLE} WHERE experiment_id = ?",
            (exp_id,),
        ).fetchone()
        if row_exp is None:
            raise PR.ExperimentError(f"experiment {exp_id!r} not found")
        verified_exp = PR.verify_experiment_integrity(json.loads(str(row_exp[0])))
        if not hmac.compare_digest(verified_exp.protocol_checksum, str(row_exp[1])):
            raise PG.GovernanceError(f"corrupt experiment checksum for {exp_id!r}")

        _ensure_governance_tables(conn)

        existing = conn.execute(
            f"""
            SELECT payload_json, record_checksum FROM {GOVERNANCE_DISPOSITIONS_TABLE}
            WHERE experiment_id = ? AND idempotency_key = ?
            """,
            (exp_id, eff_idem),
        ).fetchone()
        if existing is not None:
            ex_rec = verify_disposition_record_integrity(json.loads(str(existing[0])))
            if not hmac.compare_digest(ex_rec.record_checksum, str(existing[1])):
                raise PG.GovernanceError("corrupt existing governance disposition checksum")
            if ex_rec.payload_fingerprint != payload_fp:
                raise PG.GovernanceIdempotencyConflictError(
                    f"idempotency_key {eff_idem!r} already committed with different disposition payload"
                )
            return ex_rec, False

        seq_row = conn.execute(
            f"SELECT COALESCE(MAX(disposition_seq), 0) FROM {GOVERNANCE_DISPOSITIONS_TABLE} WHERE experiment_id = ?",
            (exp_id,),
        ).fetchone()
        next_seq = int(seq_row[0]) + 1 if seq_row else 1

        did = str(uuid.uuid4())
        rec_payload = {
            "disposition_id": did,
            "experiment_id": exp_id,
            "disposition_seq": next_seq,
            "disposition": disp,
            "reviewer": clean_reviewer,
            "reason": clean_reason,
            "notes": clean_notes,
            "checkpoint_digest": review["checkpoint_digest"],
            "payload_fingerprint": payload_fp,
            "idempotency_key": eff_idem,
            "review_state": review["review_state"],
            "report_status": review["report_status"],
            "as_of_utc": review["as_of_utc"],
            "outcome_revision_mode": review["outcome_revision_mode"],
            "filters": dict(review["filters"]),
            "eligible_windows": int(exp_entry["eligible_windows"]),
            "completed_evaluation_pairs": int(exp_entry["completed_evaluation_pairs"]),
            "baseline_history_status": str(exp_entry["baseline_history_status"]),
            "promotion_decision": "none",
            "recorded_at_utc": ts_iso,
        }
        rec_csum = FL._canon_checksum(_disposition_payload(rec_payload))
        rec = GovernanceDispositionRecord(**rec_payload, record_checksum=rec_csum)
        pjson = json.dumps(rec.to_dict(), sort_keys=True, separators=(",", ":"), default=str)
        fjson = json.dumps(rec.filters, sort_keys=True, separators=(",", ":"), default=str)
        conn.execute(
            f"""
            INSERT INTO {GOVERNANCE_DISPOSITIONS_TABLE} (
                disposition_id, experiment_id, disposition_seq, disposition, reviewer,
                reason, notes, checkpoint_digest, payload_fingerprint, idempotency_key,
                review_state, report_status, as_of_utc, outcome_revision_mode, filters_json,
                eligible_windows, completed_evaluation_pairs, baseline_history_status,
                promotion_decision, recorded_at_utc, payload_json, record_checksum
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                rec.disposition_id, rec.experiment_id, rec.disposition_seq, rec.disposition,
                rec.reviewer, rec.reason, rec.notes, rec.checkpoint_digest,
                rec.payload_fingerprint, rec.idempotency_key, rec.review_state,
                rec.report_status, rec.as_of_utc, rec.outcome_revision_mode, fjson,
                rec.eligible_windows, rec.completed_evaluation_pairs,
                rec.baseline_history_status, rec.promotion_decision, rec.recorded_at_utc,
                pjson, rec.record_checksum,
            ),
        )
        _append_governance_audit(
            conn,
            event_type="GOVERNANCE_DISPOSITION_RECORDED",
            experiment_id=exp_id,
            disposition_id=rec.disposition_id,
            details={
                "disposition": rec.disposition,
                "disposition_seq": rec.disposition_seq,
                "review_state": rec.review_state,
                "checkpoint_digest": rec.checkpoint_digest,
                "promotion_decision": "none",
            },
            now_iso=ts_iso,
        )
        return rec, True

    rec, created = FL._run_write_tx(path, _tx, apply_migrations=False)
    out = {
        "contract_version": PG.GOVERNANCE_CONTRACT_VERSION,
        "dry_run": False,
        "mutated": bool(created),
        "network_calls": 0,
        "exists": True,
        "integrity_verified": True,
        "recorded": bool(created),
        "idempotent_replay": not created,
        "status": "recorded" if created else "idempotent_replay",
        "reason_codes": [],
        "checkpoint_review": review,
        "disposition_record": rec.to_dict(),
        "governance": {
            "promotion_decision": "none",
            "experiment_activation_performed": False,
            "model_weights_modified": False,
        },
    }
    finalized = redact_mapping(PM.sanitize_json_numbers(out))
    PG.validate_disposition_response_contract(finalized)
    return finalized
