"""Task 07D.1 & 08A — Versioned prospective experiment registry and immutable SQLite shadow prediction ledger.

Kept inside `ipo_radar.live` so `ipo_radar.model` remains pure and isolated from database state.
Preserves all Task 07D.1 `closing_forecast_ledger` rows across additive schema migration (`v1 -> v2`),
guarantees concurrent-writer single-winner consistency via SQLite `BEGIN IMMEDIATE` + bounded retries,
and maintains separate universe denominators via `forecast_eligibility_ledger` and private baseline logs.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import random
import sqlite3
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from contextlib import closing
from dataclasses import asdict, dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, TypeVar

from ipo_radar import config
from ipo_radar.model import cutoffs, features as F, prospective as PR, research_bundle_07d as RB7
from ipo_radar.redact import redact_diagnostic, redact_mapping

SCHEMA_VERSION = 2
CLOSING_TABLE = "closing_forecast_ledger"
MIGRATIONS_TABLE = "ledger_migrations"
EXPERIMENTS_TABLE = "prospective_experiments"
FORECAST_TABLE = "prospective_forecast_ledger"
ELIGIBILITY_TABLE = "forecast_eligibility_ledger"
BASELINE_LOG_TABLE = "baseline_provenance_log"
AUDIT_TABLE = "ledger_audit_events"

_T = TypeVar("_T")

# Test/debug hook invoked inside migration transactions before COMMIT.
_BEFORE_MIGRATION_COMMIT: Callable[[sqlite3.Connection, int], None] | None = None

SQLITE_INTEGRITY_LIMITATION_NOTE = (
    "SHA-256 record_checksums and SQLite PRAGMA integrity_check detect accidental corruption and partial writes, "
    "but cannot independently prove that a privileged local operator with write access did not rewrite both rows and checksums."
)


class LedgerError(RuntimeError):
    """Raised on ledger integrity, concurrency, checksum, or lifecycle violations."""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f+00:00")


def _canon_checksum(payload: Mapping[str, Any]) -> str:
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _chmod_private(path: Path) -> None:
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


def _connect(
    db_path: Path | str,
    *,
    apply_migrations: bool = True,
    busy_timeout_ms: int = 10000,
) -> sqlite3.Connection:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not path.exists()
    timeout_ms = max(1, int(busy_timeout_ms))
    conn = sqlite3.connect(path, timeout=max(0.05, timeout_ms / 1000.0 + 0.5), isolation_level=None)
    if is_new:
        _chmod_private(path)
    conn.execute(f"PRAGMA busy_timeout={timeout_ms}")
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    if apply_migrations:
        migrate_connection(conn)
    return conn


def _run_write_tx(
    db_path: Path | str,
    fn: Callable[[sqlite3.Connection], _T],
    *,
    max_retries: int = 12,
    apply_migrations: bool = True,
    sleep_fn: Callable[[float], None] | None = None,
    lock_stats: dict[str, int] | None = None,
    busy_timeout_ms: int = 10000,
) -> _T:
    """Execute `fn(conn)` inside an atomic `BEGIN IMMEDIATE` transaction with bounded lock-retry backoff."""
    delay = 0.01
    do_sleep = sleep_fn or time.sleep
    for attempt in range(max_retries):
        try:
            with closing(
                _connect(db_path, apply_migrations=apply_migrations, busy_timeout_ms=busy_timeout_ms)
            ) as conn:
                conn.execute("BEGIN IMMEDIATE")
                try:
                    res = fn(conn)
                    conn.execute("COMMIT")
                    return res
                except Exception:
                    if conn.in_transaction:
                        conn.execute("ROLLBACK")
                    raise
        except sqlite3.OperationalError as exc:
            msg = str(exc).lower()
            if ("locked" in msg or "busy" in msg) and attempt + 1 < max_retries:
                if lock_stats is not None:
                    lock_stats["retries"] = int(lock_stats.get("retries", 0)) + 1
                do_sleep(delay + random.uniform(0.0, delay))
                delay = min(0.25, delay * 1.6)
                continue
            if ("locked" in msg or "busy" in msg) and lock_stats is not None:
                lock_stats["failures"] = int(lock_stats.get("failures", 0)) + 1
            raise
    if lock_stats is not None:
        lock_stats["failures"] = int(lock_stats.get("failures", 0)) + 1
    raise LedgerError("exceeded SQLite write lock retry budget")


def _table_exists(conn: sqlite3.Connection, name: str) -> bool:
    row = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name = ?", (name,)).fetchone()
    return row is not None


def _current_schema_version(conn: sqlite3.Connection) -> int:
    if _table_exists(conn, MIGRATIONS_TABLE):
        row = conn.execute(f"SELECT COALESCE(MAX(version), 0) FROM {MIGRATIONS_TABLE}").fetchone()
        return int(row[0]) if row else 0
    if _table_exists(conn, CLOSING_TABLE):
        return 1
    return 0


def _ensure_v1_table(conn: sqlite3.Connection) -> None:
    conn.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {CLOSING_TABLE} (
            canonical_ipo_id TEXT PRIMARY KEY,
            ipo_id TEXT NOT NULL,
            market TEXT NOT NULL,
            bundle_version TEXT NOT NULL,
            bundle_hash TEXT NOT NULL,
            predicted_at_utc TEXT NOT NULL,
            prediction_cutoff_utc TEXT,
            feature_input_hash TEXT NOT NULL,
            payload_json TEXT NOT NULL,
            record_checksum TEXT NOT NULL
        )
        """
    )


def _apply_v2_migration(conn: sqlite3.Connection, *, now_utc: str) -> None:
    _ensure_v1_table(conn)
    conn.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {EXPERIMENTS_TABLE} (
            experiment_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            status TEXT NOT NULL,
            protocol_version TEXT NOT NULL,
            bundle_version TEXT NOT NULL,
            bundle_sha256 TEXT NOT NULL,
            dataset_sha256 TEXT NOT NULL,
            feature_schema_version TEXT NOT NULL,
            primary_segment TEXT NOT NULL,
            primary_stage TEXT NOT NULL,
            created_at_utc TEXT NOT NULL,
            activated_at_utc TEXT,
            planned_review_date TEXT NOT NULL,
            protocol_json TEXT NOT NULL,
            protocol_checksum TEXT NOT NULL
        )
        """
    )
    conn.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {FORECAST_TABLE} (
            prediction_id TEXT PRIMARY KEY,
            experiment_id TEXT NOT NULL,
            canonical_ipo_id TEXT NOT NULL,
            ipo_id TEXT NOT NULL,
            company_name TEXT NOT NULL,
            market_segment TEXT NOT NULL,
            requested_stage TEXT NOT NULL,
            source_stage TEXT NOT NULL,
            reused_from_prediction_id TEXT,
            is_reused_estimate INTEGER NOT NULL,
            predicted_at_utc TEXT NOT NULL,
            committed_at_utc TEXT NOT NULL,
            scheduled_cutoff_utc TEXT,
            observation_available_utc TEXT,
            outcome_available_utc TEXT,
            bundle_version TEXT NOT NULL,
            bundle_hash TEXT NOT NULL,
            source_fingerprint TEXT NOT NULL,
            ordered_feature_schema_hash TEXT NOT NULL,
            feature_input_hash TEXT NOT NULL,
            baseline_history_hash TEXT,
            data_source_provenance TEXT NOT NULL,
            data_freshness_json TEXT NOT NULL,
            subscription_availability_json TEXT NOT NULL,
            missing_feature_indicators_json TEXT NOT NULL,
            point_pred REAL,
            point_source TEXT NOT NULL,
            baseline_pred REAL,
            baseline_id TEXT NOT NULL,
            interval_p10 REAL,
            interval_p90 REAL,
            interval_method TEXT NOT NULL,
            p_positive REAL,
            prob_source TEXT NOT NULL,
            calibration_method TEXT NOT NULL,
            fallback_reasons_json TEXT NOT NULL,
            abstention_reasons_json TEXT NOT NULL,
            eligibility_status TEXT NOT NULL,
            temporal_status TEXT NOT NULL,
            primary_eval_eligible INTEGER NOT NULL,
            payload_json TEXT NOT NULL,
            record_checksum TEXT NOT NULL,
            UNIQUE (experiment_id, canonical_ipo_id, market_segment, requested_stage)
        )
        """
    )
    conn.execute(
        f"""
        CREATE INDEX IF NOT EXISTS {FORECAST_TABLE}_exp_idx
        ON {FORECAST_TABLE} (experiment_id, market_segment, requested_stage, eligibility_status)
        """
    )
    conn.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {ELIGIBILITY_TABLE} (
            experiment_id TEXT NOT NULL,
            canonical_ipo_id TEXT NOT NULL,
            company_name TEXT NOT NULL,
            market_segment TEXT NOT NULL,
            requested_stage TEXT NOT NULL,
            eligibility_status TEXT NOT NULL,
            temporal_status TEXT NOT NULL,
            prediction_id TEXT,
            scheduled_cutoff_utc TEXT,
            recorded_at_utc TEXT NOT NULL,
            counts_toward_universe INTEGER NOT NULL,
            primary_eval_eligible INTEGER NOT NULL,
            direct_ml_eligible INTEGER NOT NULL,
            fallback_inclusive_eligible INTEGER NOT NULL,
            abstained INTEGER NOT NULL,
            is_reused_pre_listing INTEGER NOT NULL,
            reasons_json TEXT NOT NULL,
            record_checksum TEXT NOT NULL,
            PRIMARY KEY (experiment_id, canonical_ipo_id, market_segment, requested_stage)
        )
        """
    )
    conn.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {BASELINE_LOG_TABLE} (
            prediction_id TEXT PRIMARY KEY,
            experiment_id TEXT NOT NULL,
            baseline_id TEXT NOT NULL,
            eligible_obs_count INTEGER NOT NULL,
            contributing_ipo_ids_json TEXT NOT NULL,
            ordered_history_hash TEXT NOT NULL,
            latest_eligible_outcome_utc TEXT,
            baseline_cutoff_utc TEXT,
            recorded_at_utc TEXT NOT NULL,
            record_checksum TEXT NOT NULL
        )
        """
    )
    conn.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {AUDIT_TABLE} (
            event_id INTEGER PRIMARY KEY AUTOINCREMENT,
            event_time_utc TEXT NOT NULL,
            event_type TEXT NOT NULL,
            experiment_id TEXT,
            canonical_ipo_id TEXT,
            details_json TEXT NOT NULL,
            event_checksum TEXT NOT NULL
        )
        """
    )
    conn.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {MIGRATIONS_TABLE} (
            version INTEGER PRIMARY KEY,
            applied_at_utc TEXT NOT NULL,
            description TEXT NOT NULL
        )
        """
    )
    conn.execute(
        f"INSERT OR IGNORE INTO {MIGRATIONS_TABLE} (version, applied_at_utc, description) VALUES (?, ?, ?)",
        (2, now_utc, "Additive Task 08A experiment registry, immutable shadow forecast ledger, eligibility ledger, private baseline log, and audit log"),
    )


def _append_audit_event(
    conn: sqlite3.Connection,
    *,
    event_type: str,
    experiment_id: str | None = None,
    canonical_ipo_id: str | None = None,
    details: Mapping[str, Any] | None = None,
    now_utc: str | None = None,
) -> None:
    ts = now_utc or _utc_now_iso()
    clean_details = redact_mapping(dict(details or {}))
    details_json = json.dumps(clean_details, sort_keys=True, separators=(",", ":"), default=str)
    ev_payload = {
        "event_time_utc": ts,
        "event_type": str(event_type),
        "experiment_id": experiment_id,
        "canonical_ipo_id": canonical_ipo_id,
        "details_json": details_json,
    }
    ev_sum = _canon_checksum(ev_payload)
    conn.execute(
        f"""
        INSERT INTO {AUDIT_TABLE} (
            event_time_utc, event_type, experiment_id, canonical_ipo_id, details_json, event_checksum
        ) VALUES (?, ?, ?, ?, ?, ?)
        """,
        (ts, str(event_type), experiment_id, canonical_ipo_id, details_json, ev_sum),
    )


def migrate_connection(conn: sqlite3.Connection) -> int:
    """Apply pending additive ledger migrations inside one atomic transaction."""
    current = _current_schema_version(conn)
    if current >= SCHEMA_VERSION:
        return current
    now_utc = _utc_now_iso()
    started_tx = False
    if not conn.in_transaction:
        conn.execute("BEGIN IMMEDIATE")
        started_tx = True
    try:
        if current < 2:
            _apply_v2_migration(conn, now_utc=now_utc)
            _append_audit_event(
                conn,
                event_type="DB_MIGRATED",
                details={"from_version": current, "to_version": SCHEMA_VERSION},
                now_utc=now_utc,
            )
        if _BEFORE_MIGRATION_COMMIT is not None:
            _BEFORE_MIGRATION_COMMIT(conn, SCHEMA_VERSION)
        if started_tx:
            conn.execute("COMMIT")
    except Exception:
        if started_tx and conn.in_transaction:
            conn.execute("ROLLBACK")
        raise
    return SCHEMA_VERSION


def migrate_ledger(db_path: Path | str | None = None) -> int:
    """Migrate the ledger SQLite database to `SCHEMA_VERSION`."""
    target = Path(db_path or config.RESEARCH_DB)
    with closing(_connect(target, apply_migrations=True)) as conn:
        return _current_schema_version(conn)


def ledger_schema_version(db_path: Path | str | None = None) -> int:
    path = Path(db_path or config.RESEARCH_DB)
    if not path.exists():
        return 0
    with closing(_connect(path, apply_migrations=False)) as conn:
        return _current_schema_version(conn)


class SQLiteClosingForecastStore(RB7.ClosingForecastStore):
    """Concurrency-safe write-once SQLite closing forecast store compatible with Task 07D.1 & Task 08A."""

    TABLE = CLOSING_TABLE

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        migrate_ledger(self.db_path)

    @staticmethod
    def _read_row(conn: sqlite3.Connection, canonical_ipo_id: str) -> RB7.ClosingForecastRecord | None:
        row = conn.execute(
            f"SELECT payload_json, record_checksum FROM {CLOSING_TABLE} WHERE canonical_ipo_id = ?",
            (str(canonical_ipo_id),),
        ).fetchone()
        if row is None:
            return None
        payload_json, col_checksum = str(row[0]), str(row[1])
        try:
            data = json.loads(payload_json)
        except Exception as exc:
            raise RB7.ResearchBundleError(f"corrupt_closing_forecast_record: invalid ledger JSON ({exc})") from exc
        verified = RB7.verify_closing_record_integrity(data)
        if not hmac.compare_digest(verified.record_checksum, col_checksum):
            raise RB7.ResearchBundleError("corrupt_closing_forecast_record: SQLite ledger checksum mismatch")
        return verified

    def get(self, canonical_ipo_id: str) -> RB7.ClosingForecastRecord | None:
        with closing(_connect(self.db_path, apply_migrations=True)) as conn:
            return self._read_row(conn, canonical_ipo_id)

    @staticmethod
    def _insert_in_tx(
        conn: sqlite3.Connection,
        record: RB7.ClosingForecastRecord,
    ) -> tuple[RB7.ClosingForecastRecord, bool]:
        verified = RB7.verify_closing_record_integrity(record)
        existing = SQLiteClosingForecastStore._read_row(conn, verified.canonical_ipo_id)
        if existing is not None:
            return existing, False
        payload_json = json.dumps(verified.to_dict(), sort_keys=True, separators=(",", ":"), default=str)
        conn.execute(
            f"""
            INSERT INTO {CLOSING_TABLE} (
                canonical_ipo_id, ipo_id, market, bundle_version, bundle_hash,
                predicted_at_utc, prediction_cutoff_utc, feature_input_hash,
                payload_json, record_checksum
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                verified.canonical_ipo_id,
                verified.ipo_id,
                verified.market,
                verified.bundle_version,
                verified.bundle_hash,
                verified.predicted_at_utc,
                verified.prediction_cutoff_utc,
                verified.feature_input_hash,
                payload_json,
                verified.record_checksum,
            ),
        )
        return verified, True

    def put_if_absent(self, record: RB7.ClosingForecastRecord) -> tuple[RB7.ClosingForecastRecord, bool]:
        return _run_write_tx(self.db_path, lambda conn: self._insert_in_tx(conn, record))


@dataclass(frozen=True)
class ProspectiveForecastRecord:
    """Immutable multi-experiment shadow prediction ledger entry with SHA-256 record checksum."""

    prediction_id: str
    experiment_id: str
    canonical_ipo_id: str
    ipo_id: str
    company_name: str
    market_segment: str
    requested_stage: str
    source_stage: str
    reused_from_prediction_id: str | None
    is_reused_estimate: bool
    predicted_at_utc: str
    committed_at_utc: str
    scheduled_cutoff_utc: str | None
    observation_available_utc: str | None
    outcome_available_utc: str | None
    bundle_version: str
    bundle_hash: str
    source_fingerprint: str
    ordered_feature_schema_hash: str
    feature_input_hash: str
    baseline_history_hash: str | None
    data_source_provenance: str
    data_freshness: dict[str, Any]
    subscription_availability: dict[str, Any]
    missing_feature_indicators: list[str]
    point_pred: float | None
    point_source: str
    baseline_pred: float | None
    baseline_id: str
    interval_p10: float | None
    interval_p90: float | None
    interval_method: str
    p_positive: float | None
    prob_source: str
    calibration_method: str
    fallback_reasons: tuple[str, ...]
    abstention_reasons: tuple[str, ...]
    eligibility_status: str
    temporal_status: str
    primary_eval_eligible: bool
    record_checksum: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _forecast_payload_for_checksum(rec: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "prediction_id": str(rec["prediction_id"]),
        "experiment_id": str(rec["experiment_id"]),
        "canonical_ipo_id": str(rec["canonical_ipo_id"]),
        "ipo_id": str(rec["ipo_id"]),
        "company_name": str(rec["company_name"]),
        "market_segment": str(rec["market_segment"]),
        "requested_stage": str(rec["requested_stage"]),
        "source_stage": str(rec["source_stage"]),
        "reused_from_prediction_id": rec.get("reused_from_prediction_id"),
        "is_reused_estimate": bool(rec["is_reused_estimate"]),
        "predicted_at_utc": str(rec["predicted_at_utc"]),
        "committed_at_utc": str(rec["committed_at_utc"]),
        "scheduled_cutoff_utc": rec.get("scheduled_cutoff_utc"),
        "observation_available_utc": rec.get("observation_available_utc"),
        "outcome_available_utc": rec.get("outcome_available_utc"),
        "bundle_version": str(rec["bundle_version"]),
        "bundle_hash": str(rec["bundle_hash"]),
        "source_fingerprint": str(rec["source_fingerprint"]),
        "ordered_feature_schema_hash": str(rec["ordered_feature_schema_hash"]),
        "feature_input_hash": str(rec["feature_input_hash"]),
        "baseline_history_hash": rec.get("baseline_history_hash"),
        "data_source_provenance": str(rec["data_source_provenance"]),
        "data_freshness": dict(rec.get("data_freshness", {})),
        "subscription_availability": dict(rec.get("subscription_availability", {})),
        "missing_feature_indicators": [str(x) for x in rec.get("missing_feature_indicators", [])],
        "point_pred": None if rec.get("point_pred") is None else float(rec["point_pred"]),
        "point_source": str(rec["point_source"]),
        "baseline_pred": None if rec.get("baseline_pred") is None else float(rec["baseline_pred"]),
        "baseline_id": str(rec["baseline_id"]),
        "interval_p10": None if rec.get("interval_p10") is None else float(rec["interval_p10"]),
        "interval_p90": None if rec.get("interval_p90") is None else float(rec["interval_p90"]),
        "interval_method": str(rec["interval_method"]),
        "p_positive": None if rec.get("p_positive") is None else float(rec["p_positive"]),
        "prob_source": str(rec["prob_source"]),
        "calibration_method": str(rec["calibration_method"]),
        "fallback_reasons": [str(x) for x in rec.get("fallback_reasons", ())],
        "abstention_reasons": [str(x) for x in rec.get("abstention_reasons", ())],
        "eligibility_status": str(rec["eligibility_status"]),
        "temporal_status": str(rec["temporal_status"]),
        "primary_eval_eligible": bool(rec["primary_eval_eligible"]),
    }


def verify_prospective_record_integrity(raw: ProspectiveForecastRecord | Mapping[str, Any]) -> ProspectiveForecastRecord:
    """Verify required fields, finite numerics, and SHA-256 `record_checksum`."""
    data = asdict(raw) if isinstance(raw, ProspectiveForecastRecord) else dict(raw)
    payload = _forecast_payload_for_checksum(data)
    for fk in ("point_pred", "baseline_pred", "interval_p10", "interval_p90", "p_positive"):
        v = payload[fk]
        if v is not None and not math.isfinite(float(v)):
            raise LedgerError(f"corrupt_prospective_forecast_record: non-finite {fk}")
    if payload["eligibility_status"] not in PR.ELIGIBILITY_STATES:
        raise LedgerError(f"corrupt_prospective_forecast_record: invalid eligibility_status {payload['eligibility_status']!r}")
    expected = _canon_checksum(payload)
    got = str(data.get("record_checksum") or "")
    if not got or not hmac.compare_digest(expected, got):
        raise LedgerError("corrupt_prospective_forecast_record: record_checksum mismatch")
    return ProspectiveForecastRecord(
        **{
            **payload,
            "fallback_reasons": tuple(payload["fallback_reasons"]),
            "abstention_reasons": tuple(payload["abstention_reasons"]),
            "record_checksum": got,
        }
    )


class ProspectiveLedgerStore:
    """Atomic multi-experiment registry and immutable shadow prediction ledger."""

    def __init__(
        self,
        db_path: Path | str | None = None,
        *,
        sleep_fn: Callable[[float], None] | None = None,
        busy_timeout_ms: int = 10000,
    ) -> None:
        self.db_path = Path(db_path or config.RESEARCH_DB)
        self._sleep = sleep_fn or time.sleep
        self._busy_timeout_ms = max(1, int(busy_timeout_ms))
        self.lock_retries_observed = 0
        self.lock_failures_observed = 0
        migrate_ledger(self.db_path)

    # ---- Experiment Registry ------------------------------------------------
    @staticmethod
    def _check_bundle_compatibility(
        exp: PR.ProspectiveExperiment,
        bundle_dir: Path | str,
    ) -> list[str]:
        """Verify frozen experiment metadata against an on-disk Task 07D.1 research bundle."""
        bundle = RB7.load_and_validate_research_bundle(Path(bundle_dir))
        schema_hash = PR.compute_ordered_feature_schema_hash(bundle.ordered_features_by_stage)
        cal_hash = PR.compute_calibration_config_hash(bundle.decision_policy)
        mismatches: list[str] = []
        if bundle.bundle_version != exp.bundle_version:
            mismatches.append(f"bundle_version:{bundle.bundle_version}!={exp.bundle_version}")
        if exp.bundle_sha256 != "unpacked" and bundle.bundle_hash != exp.bundle_sha256:
            mismatches.append("bundle_sha256_mismatch")
        if bundle.feature_schema_version != exp.feature_schema_version:
            mismatches.append("feature_schema_version_mismatch")
        if schema_hash != exp.ordered_feature_schema_hash:
            mismatches.append("ordered_feature_schema_hash_mismatch")
        if cal_hash != exp.calibration_config_hash:
            mismatches.append("calibration_config_hash_mismatch")
        if bundle.source_fingerprint != exp.source_fingerprint:
            mismatches.append("source_fingerprint_mismatch")
        return mismatches

    @staticmethod
    def _validate_experiment_fingerprints(
        exp: PR.ProspectiveExperiment,
        *,
        require_packaged_bundle: bool = False,
    ) -> None:
        """Reject experiments missing required provenance fingerprints or bundle digests."""
        missing: list[str] = []
        if not str(exp.source_fingerprint or "").strip():
            missing.append("source_fingerprint")
        if not str(exp.bundle_sha256 or "").strip():
            missing.append("bundle_sha256")
        elif require_packaged_bundle and exp.bundle_sha256 == "unpacked":
            missing.append("bundle_sha256_unpacked")
        if not str(exp.dataset_sha256 or "").strip():
            missing.append("dataset_sha256")
        if not str(exp.ordered_feature_schema_hash or "").strip():
            missing.append("ordered_feature_schema_hash")
        if not str(exp.calibration_config_hash or "").strip():
            missing.append("calibration_config_hash")
        if missing:
            raise PR.ProtocolMismatchError(
                f"experiment {exp.experiment_id!r} missing required fingerprints: {', '.join(missing)}"
            )

    def register_experiment(
        self,
        experiment: PR.ProspectiveExperiment,
        *,
        allow_existing: bool = True,
        require_fingerprints: bool = False,
        require_packaged_bundle: bool = False,
    ) -> PR.ProspectiveExperiment:
        verified = PR.verify_experiment_integrity(experiment)
        if verified.status != "DRAFT":
            raise PR.ExperimentError("new experiments must start in DRAFT status; never auto-activate")
        if require_fingerprints or require_packaged_bundle:
            self._validate_experiment_fingerprints(verified, require_packaged_bundle=require_packaged_bundle)
        proto_errors = PR.validate_experiment_protocol_config(verified)
        if require_fingerprints and proto_errors:
            raise PR.ProtocolMismatchError(
                f"experiment {verified.experiment_id!r} fails protocol validation: {', '.join(proto_errors)}"
            )

        def _tx(conn: sqlite3.Connection) -> PR.ProspectiveExperiment:
            row = conn.execute(
                f"SELECT protocol_json, protocol_checksum FROM {EXPERIMENTS_TABLE} WHERE experiment_id = ?",
                (verified.experiment_id,),
            ).fetchone()
            if row is not None:
                if not allow_existing:
                    raise PR.ExperimentFrozenError(
                        f"experiment {verified.experiment_id!r} already exists; silent replacement is prohibited"
                    )
                existing = PR.verify_experiment_integrity(json.loads(str(row[0])))
                if not hmac.compare_digest(existing.protocol_checksum, verified.protocol_checksum):
                    raise PR.ExperimentFrozenError(
                        f"experiment {verified.experiment_id!r} already exists with a different protocol; create a new experiment_id"
                    )
                return existing

            p_json = json.dumps(verified.to_dict(), sort_keys=True, separators=(",", ":"), default=str)
            conn.execute(
                f"""
                INSERT INTO {EXPERIMENTS_TABLE} (
                    experiment_id, name, status, protocol_version, bundle_version, bundle_sha256,
                    dataset_sha256, feature_schema_version, primary_segment, primary_stage,
                    created_at_utc, activated_at_utc, planned_review_date, protocol_json, protocol_checksum
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    verified.experiment_id,
                    verified.name,
                    verified.status,
                    verified.protocol_version,
                    verified.bundle_version,
                    verified.bundle_sha256,
                    verified.dataset_sha256,
                    verified.feature_schema_version,
                    verified.primary_segment,
                    verified.primary_stage,
                    verified.created_at_utc,
                    verified.activated_at_utc,
                    verified.planned_review_date,
                    p_json,
                    verified.protocol_checksum,
                ),
            )
            _append_audit_event(
                conn,
                event_type="EXPERIMENT_REGISTERED",
                experiment_id=verified.experiment_id,
                details={
                    "status": verified.status,
                    "protocol_checksum": verified.protocol_checksum,
                    "bundle_sha256": verified.bundle_sha256,
                    "source_fingerprint": verified.source_fingerprint,
                },
            )
            return verified

        return _run_write_tx(self.db_path, _tx)

    def get_experiment(self, experiment_id: str) -> PR.ProspectiveExperiment:
        with closing(_connect(self.db_path, apply_migrations=True)) as conn:
            row = conn.execute(
                f"SELECT protocol_json, protocol_checksum FROM {EXPERIMENTS_TABLE} WHERE experiment_id = ?",
                (str(experiment_id),),
            ).fetchone()
        if row is None:
            raise PR.ExperimentError(f"experiment {experiment_id!r} not found")
        verified = PR.verify_experiment_integrity(json.loads(str(row[0])))
        if not hmac.compare_digest(verified.protocol_checksum, str(row[1])):
            raise PR.ExperimentError("corrupt experiment table checksum mismatch")
        return verified

    def list_experiments(self) -> list[PR.ProspectiveExperiment]:
        with closing(_connect(self.db_path, apply_migrations=True)) as conn:
            rows = conn.execute(
                f"SELECT protocol_json, protocol_checksum FROM {EXPERIMENTS_TABLE} ORDER BY created_at_utc ASC, experiment_id ASC"
            ).fetchall()
        out: list[PR.ProspectiveExperiment] = []
        for pj, csum in rows:
            exp = PR.verify_experiment_integrity(json.loads(str(pj)))
            if not hmac.compare_digest(exp.protocol_checksum, str(csum)):
                raise PR.ExperimentError(f"corrupt protocol_checksum for experiment {exp.experiment_id!r}")
            out.append(exp)
        return out

    def update_experiment_protocol(self, experiment_id: str, **updates: Any) -> PR.ProspectiveExperiment:
        """Modify protocol fields strictly while `status == 'DRAFT'`. Frozen+ experiments raise `ExperimentFrozenError`."""
        def _tx(conn: sqlite3.Connection) -> PR.ProspectiveExperiment:
            row = conn.execute(
                f"SELECT protocol_json FROM {EXPERIMENTS_TABLE} WHERE experiment_id = ?",
                (str(experiment_id),),
            ).fetchone()
            if row is None:
                raise PR.ExperimentError(f"experiment {experiment_id!r} not found")
            cur = PR.verify_experiment_integrity(json.loads(str(row[0])))
            if cur.status != "DRAFT":
                raise PR.ExperimentFrozenError(
                    f"experiment {experiment_id!r} has status {cur.status!r}; protocol is immutable after freezing"
                )
            d = cur.to_dict()
            d.update(updates)
            d["status"] = "DRAFT"
            d["protocol_checksum"] = PR.compute_protocol_checksum(d)
            updated = PR.verify_experiment_integrity(d)
            p_json = json.dumps(updated.to_dict(), sort_keys=True, separators=(",", ":"), default=str)
            conn.execute(
                f"""
                UPDATE {EXPERIMENTS_TABLE}
                SET name=?, bundle_version=?, bundle_sha256=?, dataset_sha256=?,
                    feature_schema_version=?, primary_segment=?, primary_stage=?,
                    planned_review_date=?, protocol_json=?, protocol_checksum=?
                WHERE experiment_id=?
                """,
                (
                    updated.name, updated.bundle_version, updated.bundle_sha256, updated.dataset_sha256,
                    updated.feature_schema_version, updated.primary_segment, updated.primary_stage,
                    updated.planned_review_date, p_json, updated.protocol_checksum, updated.experiment_id,
                ),
            )
            return updated

        return _run_write_tx(self.db_path, _tx)

    @staticmethod
    def _check_lifecycle_preconditions(
        conn: sqlite3.Connection,
        *,
        experiment_id: str,
        cur: PR.ProspectiveExperiment,
        target_status: str,
        expected_from_status: str | None = None,
        bundle_dir: Path | str | None = None,
        reason: str = "",
        require_reason: bool = False,
        require_packaged_bundle: bool = False,
        allow_concurrent_active: bool = True,
    ) -> None:
        """Enforce allowed transitions, fingerprint completeness, bundle parity, reason policy, and single-ACTIVE rules."""
        if expected_from_status is not None and cur.status != expected_from_status:
            if target_status == "ACTIVE" and expected_from_status == "FROZEN" and cur.status == "ACTIVE":
                raise PR.InvalidTransitionError(
                    f"experiment {experiment_id!r} is already ACTIVE (activated_at_utc={cur.activated_at_utc}); duplicate activation is prohibited"
                )
            if target_status == "ACTIVE" and expected_from_status == "FROZEN" and cur.status == "PAUSED":
                raise PR.InvalidTransitionError(
                    f"experiment {experiment_id!r} is PAUSED; use resume rather than activate to preserve activation identity"
                )
            raise PR.InvalidTransitionError(
                f"lifecycle transition requires status {expected_from_status!r}, got {cur.status!r}"
            )

        PR.validate_status_transition(cur.status, target_status)

        if (require_reason or target_status == "INVALIDATED") and require_reason:
            if len(str(reason or "").strip()) < 3:
                raise PR.ExperimentError(
                    f"transition {cur.status!r} -> {target_status!r} requires a documented non-empty reason"
                )

        if target_status in ("FROZEN", "ACTIVE"):
            ProspectiveLedgerStore._validate_experiment_fingerprints(
                cur,
                require_packaged_bundle=require_packaged_bundle,
            )
            proto_errors = PR.validate_experiment_protocol_config(cur)
            if proto_errors:
                raise PR.ProtocolMismatchError(
                    f"experiment {experiment_id!r} protocol invalid for {target_status}: {', '.join(proto_errors)}"
                )
            if bundle_dir is not None:
                mismatches = ProspectiveLedgerStore._check_bundle_compatibility(cur, bundle_dir)
                if mismatches:
                    raise PR.ProtocolMismatchError(
                        f"bundle incompatibility for experiment {experiment_id!r}: {', '.join(mismatches)}"
                    )

        if target_status == "ACTIVE" and not allow_concurrent_active:
            other_rows = conn.execute(
                f"SELECT experiment_id FROM {EXPERIMENTS_TABLE} WHERE status = 'ACTIVE' AND experiment_id != ?",
                (str(experiment_id),),
            ).fetchall()
            if other_rows:
                others = ", ".join(str(r[0]) for r in other_rows)
                raise PR.InvalidTransitionError(
                    f"concurrent ACTIVE experiment(s) already exist ({others}); pause/complete before activating {experiment_id!r}"
                )

    def transition_experiment_status(
        self,
        experiment_id: str,
        target_status: str,
        *,
        reason: str = "",
        now_utc: datetime | None = None,
        expected_from_status: str | None = None,
        bundle_dir: Path | str | None = None,
        require_reason: bool = False,
        require_packaged_bundle: bool = False,
        allow_concurrent_active: bool = True,
        action_mode: str | None = None,
    ) -> PR.ProspectiveExperiment:
        """Apply a validated lifecycle transition (`DRAFT -> FROZEN -> ACTIVE -> ...`) without mutating protocol."""
        ts_iso = (
            cutoffs.normalize_utc(now_utc).strftime("%Y-%m-%dT%H:%M:%S.%f+00:00")
            if now_utc is not None
            else _utc_now_iso()
        )

        def _tx(conn: sqlite3.Connection) -> PR.ProspectiveExperiment:
            row = conn.execute(
                f"SELECT protocol_json FROM {EXPERIMENTS_TABLE} WHERE experiment_id = ?",
                (str(experiment_id),),
            ).fetchone()
            if row is None:
                raise PR.ExperimentError(f"experiment {experiment_id!r} not found")
            cur = PR.verify_experiment_integrity(json.loads(str(row[0])))
            self._check_lifecycle_preconditions(
                conn,
                experiment_id=str(experiment_id),
                cur=cur,
                target_status=target_status,
                expected_from_status=expected_from_status,
                bundle_dir=bundle_dir,
                reason=reason,
                require_reason=require_reason,
                require_packaged_bundle=require_packaged_bundle,
                allow_concurrent_active=allow_concurrent_active,
            )
            d = cur.to_dict()
            d["status"] = target_status
            if target_status == "ACTIVE" and d.get("activated_at_utc") is None:
                d["activated_at_utc"] = ts_iso
            updated = PR.verify_experiment_integrity(d)
            p_json = json.dumps(updated.to_dict(), sort_keys=True, separators=(",", ":"), default=str)
            conn.execute(
                f"UPDATE {EXPERIMENTS_TABLE} SET status=?, activated_at_utc=?, protocol_json=? WHERE experiment_id=?",
                (updated.status, updated.activated_at_utc, p_json, updated.experiment_id),
            )
            ev_type = (
                "EXPERIMENT_RESUMED"
                if action_mode == "resume"
                else f"EXPERIMENT_{target_status}"
            )
            _append_audit_event(
                conn,
                event_type=ev_type,
                experiment_id=updated.experiment_id,
                details={
                    "from_status": cur.status,
                    "to_status": target_status,
                    "action_mode": action_mode or target_status.lower(),
                    "reason": str(reason or "").strip(),
                    "transition_time_utc": ts_iso,
                    "activated_at_utc": updated.activated_at_utc,
                },
                now_utc=ts_iso,
            )
            return updated

        return _run_write_tx(self.db_path, _tx)

    def list_audit_events(self, *, experiment_id: str | None = None) -> list[dict[str, Any]]:
        """Read-only chronological retrieval of verified ledger audit events."""
        where = "WHERE experiment_id = ?" if experiment_id is not None else ""
        params = (str(experiment_id),) if experiment_id is not None else ()
        with closing(_connect(self.db_path, apply_migrations=True)) as conn:
            rows = conn.execute(
                f"""
                SELECT event_id, event_time_utc, event_type, experiment_id, canonical_ipo_id, details_json, event_checksum
                FROM {AUDIT_TABLE} {where}
                ORDER BY event_id ASC
                """,
                params,
            ).fetchall()
        out: list[dict[str, Any]] = []
        for ev_id, ts, etype, eid, cid, dj, csum in rows:
            ev_p = {
                "event_time_utc": ts,
                "event_type": etype,
                "experiment_id": eid,
                "canonical_ipo_id": cid,
                "details_json": dj,
            }
            if not hmac.compare_digest(_canon_checksum(ev_p), str(csum)):
                raise LedgerError(f"audit:{ev_id}:checksum_mismatch")
            out.append({
                "event_id": int(ev_id),
                "event_time_utc": str(ts),
                "event_type": str(etype),
                "experiment_id": eid,
                "canonical_ipo_id": cid,
                "details": json.loads(str(dj)),
            })
        return redact_mapping({"events": out})["events"]

    def pause_accountability_summary(self, experiment_id: str) -> dict[str, Any]:
        """Summarize pause/resume intervals and missed-window accountability for an experiment."""
        exp = self.get_experiment(experiment_id)
        events = self.list_audit_events(experiment_id=experiment_id)
        elig = self.list_eligibility_events(experiment_id=experiment_id)

        intervals: list[dict[str, Any]] = []
        open_pause: str | None = None
        total_paused_s = 0.0
        for ev in events:
            et = ev["event_type"]
            ts = str(ev["event_time_utc"])
            if et == "EXPERIMENT_PAUSED":
                if open_pause is None:
                    open_pause = ts
                    intervals.append({"paused_at_utc": ts, "resumed_at_utc": None, "reason": ev["details"].get("reason", "")})
            elif et in ("EXPERIMENT_RESUMED", "EXPERIMENT_ACTIVE") and open_pause is not None:
                dt_p = cutoffs.normalize_utc(open_pause)
                dt_r = cutoffs.normalize_utc(ts)
                dur = max(0.0, (dt_r - dt_p).total_seconds())
                total_paused_s += dur
                intervals[-1]["resumed_at_utc"] = ts
                intervals[-1]["duration_seconds"] = round(dur, 2)
                open_pause = None

        missed = [e for e in elig if e["eligibility_status"] == "missed_prediction_window"]
        missed_paused = [e for e in missed if "paused_during_prediction_window" in e.get("reasons", [])]
        universe_count = sum(1 for e in elig if e["counts_toward_universe"])
        return redact_mapping({
            "experiment_id": exp.experiment_id,
            "status": exp.status,
            "activated_at_utc": exp.activated_at_utc,
            "pause_count": len(intervals),
            "currently_paused": open_pause is not None,
            "total_completed_paused_seconds": round(total_paused_s, 2),
            "intervals": intervals,
            "universe_records": universe_count,
            "missed_windows_total": len(missed),
            "missed_while_paused_count": len(missed_paused),
        })

    @staticmethod
    def preview_create_experiment_readonly(
        db_path: Path | str | None,
        *,
        experiment: PR.ProspectiveExperiment,
        bundle_dir: Path | str | None = None,
        require_packaged_bundle: bool = True,
    ) -> dict[str, Any]:
        """Dry-run check for experiment creation without creating or mutating any SQLite database."""
        path = Path(db_path or config.RESEARCH_DB)
        errors: list[str] = []
        try:
            verified = PR.verify_experiment_integrity(experiment)
        except Exception as exc:
            return redact_mapping({
                "dry_run": True,
                "action": "create",
                "would_succeed": False,
                "database_exists": path.exists(),
                "errors": [redact_diagnostic(f"{type(exc).__name__}: {exc}")],
            })
        try:
            ProspectiveLedgerStore._validate_experiment_fingerprints(
                verified, require_packaged_bundle=require_packaged_bundle
            )
        except Exception as exc:
            errors.append(redact_diagnostic(f"{type(exc).__name__}: {exc}"))
        errors.extend(PR.validate_experiment_protocol_config(verified))
        if bundle_dir is not None:
            try:
                errors.extend(ProspectiveLedgerStore._check_bundle_compatibility(verified, bundle_dir))
            except Exception as exc:
                errors.append(redact_diagnostic(f"{type(exc).__name__}: {exc}"))

        existing_conflict = False
        if path.exists():
            try:
                with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True)) as conn:
                    if _table_exists(conn, EXPERIMENTS_TABLE):
                        row = conn.execute(
                            f"SELECT status FROM {EXPERIMENTS_TABLE} WHERE experiment_id = ?",
                            (verified.experiment_id,),
                        ).fetchone()
                        if row is not None:
                            existing_conflict = True
                            errors.append(
                                f"experiment {verified.experiment_id!r} already exists (status={row[0]}); silent replacement prohibited"
                            )
            except sqlite3.Error as exc:
                errors.append(redact_diagnostic(f"sqlite_error: {type(exc).__name__}: {exc}"))

        return redact_mapping({
            "dry_run": True,
            "action": "create",
            "would_succeed": len(errors) == 0,
            "database_exists": path.exists(),
            "existing_conflict": existing_conflict,
            "experiment": verified.to_dict(),
            "errors": errors,
        })

    @staticmethod
    def preview_lifecycle_transition_readonly(
        db_path: Path | str | None,
        *,
        experiment_id: str,
        target_status: str,
        expected_from_status: str | None = None,
        bundle_dir: Path | str | None = None,
        reason: str = "",
        require_reason: bool = False,
        require_packaged_bundle: bool = False,
        allow_concurrent_active: bool = False,
        now_utc: datetime | None = None,
    ) -> dict[str, Any]:
        """Dry-run lifecycle validation without creating or mutating any SQLite database."""
        path = Path(db_path or config.RESEARCH_DB)
        if not path.exists():
            return redact_mapping({
                "dry_run": True,
                "experiment_id": str(experiment_id),
                "target_status": target_status,
                "would_succeed": False,
                "database_exists": False,
                "errors": ["research_ledger_missing"],
            })
        errors: list[str] = []
        current_exp: dict[str, Any] | None = None
        projected_exp: dict[str, Any] | None = None
        try:
            with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True)) as conn:
                if not _table_exists(conn, EXPERIMENTS_TABLE):
                    errors.append("experiments_table_missing")
                else:
                    row = conn.execute(
                        f"SELECT protocol_json FROM {EXPERIMENTS_TABLE} WHERE experiment_id = ?",
                        (str(experiment_id),),
                    ).fetchone()
                    if row is None:
                        errors.append(f"experiment {experiment_id!r} not found")
                    else:
                        cur = PR.verify_experiment_integrity(json.loads(str(row[0])))
                        current_exp = cur.to_dict()
                        ProspectiveLedgerStore._check_lifecycle_preconditions(
                            conn,
                            experiment_id=str(experiment_id),
                            cur=cur,
                            target_status=target_status,
                            expected_from_status=expected_from_status,
                            bundle_dir=bundle_dir,
                            reason=reason,
                            require_reason=require_reason,
                            require_packaged_bundle=require_packaged_bundle,
                            allow_concurrent_active=allow_concurrent_active,
                        )
                        ts_iso = (
                            cutoffs.normalize_utc(now_utc).strftime("%Y-%m-%dT%H:%M:%S.%f+00:00")
                            if now_utc is not None
                            else _utc_now_iso()
                        )
                        d = cur.to_dict()
                        d["status"] = target_status
                        if target_status == "ACTIVE" and d.get("activated_at_utc") is None:
                            d["activated_at_utc"] = ts_iso
                        projected_exp = PR.verify_experiment_integrity(d).to_dict()
        except Exception as exc:
            errors.append(redact_diagnostic(f"{type(exc).__name__}: {exc}"))
        return redact_mapping({
            "dry_run": True,
            "experiment_id": str(experiment_id),
            "from_status": current_exp.get("status") if current_exp else None,
            "target_status": target_status,
            "would_succeed": len(errors) == 0,
            "database_exists": True,
            "current_experiment": current_exp,
            "projected_experiment": projected_exp,
            "errors": errors,
        })

    def validate_experiment(
        self,
        experiment_id: str,
        *,
        bundle_dir: Path | None = None,
    ) -> dict[str, Any]:
        """Read-only integrity & bundle-compatibility check for an experiment (never mutates state)."""
        exp = self.get_experiment(experiment_id)
        proto_errors = PR.validate_experiment_protocol_config(exp)
        if exp.status == "ACTIVE" and not exp.activated_at_utc:
            proto_errors.append("missing_activated_at_utc")
        checks: dict[str, Any] = {
            "experiment_id": exp.experiment_id,
            "status": exp.status,
            "activated_at_utc": exp.activated_at_utc,
            "protocol_checksum_ok": True,
            "protocol_config_ok": len(proto_errors) == 0,
            "min_sample_floor_ok": exp.min_eligible_sample_size >= 50,
            "bundle_checked": False,
            "bundle_compatible": None,
            "errors": list(proto_errors),
        }
        if bundle_dir is not None:
            checks["bundle_checked"] = True
            try:
                mismatches = self._check_bundle_compatibility(exp, bundle_dir)
                checks["bundle_compatible"] = len(mismatches) == 0
                checks["errors"].extend(mismatches)
            except Exception as exc:
                checks["bundle_compatible"] = False
                checks["errors"].append(redact_diagnostic(f"{type(exc).__name__}: {exc}"))
        checks["valid"] = (
            len(checks["errors"]) == 0
            and checks["protocol_checksum_ok"]
            and checks["protocol_config_ok"]
            and checks["min_sample_floor_ok"]
        )
        return redact_mapping(checks)

    # ---- Forecast & Eligibility Recording -----------------------------------
    @staticmethod
    def _read_forecast_by_key(
        conn: sqlite3.Connection,
        experiment_id: str,
        canonical_ipo_id: str,
        market_segment: str,
        requested_stage: str,
    ) -> ProspectiveForecastRecord | None:
        row = conn.execute(
            f"""
            SELECT payload_json, record_checksum FROM {FORECAST_TABLE}
            WHERE experiment_id=? AND canonical_ipo_id=? AND market_segment=? AND requested_stage=?
            """,
            (experiment_id, canonical_ipo_id, market_segment, requested_stage),
        ).fetchone()
        if row is None:
            return None
        rec = verify_prospective_record_integrity(json.loads(str(row[0])))
        if not hmac.compare_digest(rec.record_checksum, str(row[1])):
            raise LedgerError("corrupt_prospective_forecast_record: column checksum mismatch")
        return rec

    def get_forecast(
        self,
        *,
        experiment_id: str,
        canonical_ipo_id: str,
        market_segment: str,
        requested_stage: str,
    ) -> ProspectiveForecastRecord | None:
        with closing(_connect(self.db_path, apply_migrations=True)) as conn:
            return self._read_forecast_by_key(conn, experiment_id, canonical_ipo_id, market_segment, requested_stage)

    def get_closing_forecast(
        self,
        *,
        experiment_id: str,
        canonical_ipo_id: str,
        market_segment: str,
    ) -> ProspectiveForecastRecord | None:
        return self.get_forecast(
            experiment_id=experiment_id,
            canonical_ipo_id=canonical_ipo_id,
            market_segment=market_segment,
            requested_stage="close",
        )

    def record_shadow_prediction(
        self,
        *,
        experiment_id: str,
        prediction: RB7.ResearchPrediction,
        company_name: str = "",
        open_date: date | None = None,
        close_date: date | None = None,
        listing_date: date | None = None,
        scheduled_cutoff_utc: datetime | str | None = None,
        observation_available_utc: datetime | str | None = None,
        timestamp_provenance: str | None = None,
        source_fingerprint: str = "",
        ordered_feature_schema_hash: str = "",
        feature_schema_version: str = "",
        calibration_config_hash: str = "",
        baseline_policy_version: str = "",
        fallback_policy_version: str = "",
        data_source_provenance: str = "offline",
        data_freshness: Mapping[str, Any] | None = None,
        subscription_availability: Mapping[str, Any] | None = None,
        abstention_reasons: Sequence[str] = (),
        source_outage: bool = False,
        incompatible_bundle: bool = False,
        committed_at_utc: datetime | None = None,
        clock: Callable[[], datetime] | None = None,
        enforce_commit_deadline: bool = False,
        prediction_id: str | None = None,
    ) -> tuple[ProspectiveForecastRecord, bool]:
        """Atomically record a shadow prediction + eligibility entry + private baseline provenance.

        Enforces ACTIVE experiment lifecycle status, activation timestamp ordering, frozen protocol
        configuration, and bundle fingerprint matching inside the SQLite write transaction.
        When `clock` is provided, `committed_at_utc` is captured inside the `BEGIN IMMEDIATE` transaction
        immediately prior to `INSERT` (post-lock acquisition, pre-fsync commit completion).
        Guarantees at most one authoritative record per `(experiment_id, canonical_ipo_id, market_segment, stage)`.
        """
        canon_id = F.canonical_ipo_id(prediction.ipo_id) or str(prediction.ipo_id)
        seg = str(prediction.market or "OTHER")
        req_stage = str(prediction.requested_stage)
        created_iso = prediction.predicted_at_utc or _utc_now_iso()
        sched_val = scheduled_cutoff_utc if scheduled_cutoff_utc is not None else prediction.source_cutoff_utc
        lock_stats: dict[str, int] = {"retries": 0, "failures": 0}

        def _tx(conn: sqlite3.Connection) -> tuple[ProspectiveForecastRecord, bool]:
            commit_iso = (
                cutoffs.normalize_utc(clock()).isoformat()
                if clock is not None
                else (
                    cutoffs.normalize_utc(committed_at_utc).isoformat()
                    if committed_at_utc is not None
                    else _utc_now_iso()
                )
            )
            row_exp = conn.execute(
                f"SELECT protocol_json FROM {EXPERIMENTS_TABLE} WHERE experiment_id = ?",
                (str(experiment_id),),
            ).fetchone()
            if row_exp is None:
                raise PR.ExperimentError(f"experiment {experiment_id!r} not found")
            raw_exp = PR.verify_experiment_integrity(json.loads(str(row_exp[0])))

            if incompatible_bundle:
                raise PR.ProtocolMismatchError(
                    f"incompatible_bundle flagged: refusing forecast insertion for experiment {raw_exp.experiment_id!r}"
                )

            exp = PR.validate_experiment_for_forecast(
                raw_exp,
                forecast_created_at_utc=created_iso,
                bundle_version=prediction.bundle_version,
                bundle_hash=prediction.bundle_hash,
                feature_schema_version=feature_schema_version or None,
                ordered_feature_schema_hash=ordered_feature_schema_hash or None,
                calibration_config_hash=calibration_config_hash or None,
                baseline_policy_version=baseline_policy_version or None,
                fallback_policy_version=fallback_policy_version or None,
                source_fingerprint=source_fingerprint or None,
            )

            existing = self._read_forecast_by_key(conn, exp.experiment_id, canon_id, seg, req_stage)
            if existing is not None:
                _append_audit_event(
                    conn,
                    event_type="FORECAST_DUPLICATE_IGNORED",
                    experiment_id=exp.experiment_id,
                    canonical_ipo_id=canon_id,
                    details={"stage": req_stage, "authoritative_prediction_id": existing.prediction_id},
                    now_utc=commit_iso,
                )
                return existing, False

            bundle_mismatch = False

            # Pre-listing must reference original closing prediction_id if committed in this experiment
            reused_from_pid: str | None = None
            eff_pred = prediction
            if req_stage == "pre_listing":
                close_rec = self._read_forecast_by_key(conn, exp.experiment_id, canon_id, seg, "close")
                if close_rec is None or close_rec.eligibility_status == "missed_prediction_window":
                    reused_from_pid = None
                    # Never fabricate non-null replacement from pre_listing if close forecast was missed
                    if prediction.point_pred is not None or prediction.point_source != "unavailable":
                        raise LedgerError("pre_listing prediction supplied without committed closing record")
                else:
                    reused_from_pid = close_rec.prediction_id
                    if (
                        prediction.point_pred != close_rec.point_pred
                        or prediction.predicted_at_utc != close_rec.predicted_at_utc
                        or prediction.interval_p10 != close_rec.interval_p10
                        or prediction.interval_p90 != close_rec.interval_p90
                        or prediction.p_positive != close_rec.p_positive
                    ):
                        raise LedgerError("pre_listing prediction disagrees with committed closing record")

            # Refresh write-attempt timestamp immediately before temporal check & INSERT
            if clock is not None:
                commit_iso = cutoffs.normalize_utc(clock()).isoformat()

            temporal = PR.validate_forecast_temporal_integrity(
                requested_stage=req_stage,
                open_date=open_date,
                close_date=close_date,
                listing_date=listing_date,
                scheduled_cutoff_utc=sched_val,
                observation_available_utc=observation_available_utc,
                forecast_created_at_utc=created_iso,
                forecast_committed_at_utc=commit_iso,
                timestamp_provenance=timestamp_provenance,
                is_reused_pre_listing=(req_stage == "pre_listing"),
                enforce_commit_deadline=enforce_commit_deadline,
            )
            elig_status, elig_flags = PR.classify_forecast_eligibility(
                eff_pred,
                temporal,
                source_outage=source_outage,
                incompatible_bundle=bundle_mismatch,
            )

            # Enforce missing/unavailable outputs when temporally or bundle ineligible for primary eval
            abs_reasons = list(abstention_reasons)
            if bundle_mismatch and "incompatible_bundle" not in abs_reasons:
                abs_reasons.append("incompatible_bundle")
            if not temporal.primary_eval_eligible:
                abs_reasons.extend(temporal.reasons)

            pid = prediction_id or str(uuid.uuid4())
            cal_method = eff_pred.interval_method
            if eff_pred.prob_source not in ("unavailable", "historical_prevalence_only"):
                cal_method = f"{cal_method}|{eff_pred.prob_source}"

            sub_avail = dict(subscription_availability or {
                "sub_total_missing": "sub_total" in eff_pred.missing_inputs,
                "sub_qib_missing": "sub_qib" in eff_pred.missing_inputs,
                "sub_nii_missing": "sub_nii" in eff_pred.missing_inputs,
                "sub_retail_missing": "sub_retail" in eff_pred.missing_inputs,
            })
            freshness = dict(data_freshness or {
                "market_context_stale_or_missing": "market_context_stale_or_missing" in eff_pred.missing_inputs,
                "stale_subscription": "stale_subscription_observations" in eff_pred.warnings,
                "timestamp_provenance": timestamp_provenance,
            })

            payload = {
                "prediction_id": pid,
                "experiment_id": exp.experiment_id,
                "canonical_ipo_id": canon_id,
                "ipo_id": str(eff_pred.ipo_id),
                "company_name": str(company_name),
                "market_segment": seg,
                "requested_stage": req_stage,
                "source_stage": str(eff_pred.source_stage),
                "reused_from_prediction_id": reused_from_pid,
                "is_reused_estimate": bool(eff_pred.is_reused_estimate),
                "predicted_at_utc": created_iso,
                "committed_at_utc": commit_iso,
                "scheduled_cutoff_utc": temporal.scheduled_cutoff_utc,
                "observation_available_utc": temporal.observation_available_utc,
                "outcome_available_utc": temporal.outcome_available_utc,
                "bundle_version": str(eff_pred.bundle_version),
                "bundle_hash": str(eff_pred.bundle_hash),
                "source_fingerprint": str(source_fingerprint or exp.source_fingerprint),
                "ordered_feature_schema_hash": str(ordered_feature_schema_hash or exp.ordered_feature_schema_hash),
                "feature_input_hash": str(eff_pred.feature_input_hash or _canon_checksum({"ipo_id": canon_id, "stage": req_stage})[:24]),
                "baseline_history_hash": eff_pred.baseline_history_hash,
                "data_source_provenance": str(data_source_provenance),
                "data_freshness": freshness,
                "subscription_availability": sub_avail,
                "missing_feature_indicators": list(eff_pred.missing_inputs),
                "point_pred": eff_pred.point_pred,
                "point_source": str(eff_pred.point_source),
                "baseline_pred": eff_pred.baseline_pred,
                "baseline_id": str(eff_pred.baseline_id),
                "interval_p10": eff_pred.interval_p10,
                "interval_p90": eff_pred.interval_p90,
                "interval_method": str(eff_pred.interval_method),
                "p_positive": eff_pred.p_positive,
                "prob_source": str(eff_pred.prob_source),
                "calibration_method": cal_method,
                "fallback_reasons": list(eff_pred.fallback_reasons),
                "abstention_reasons": list(dict.fromkeys(abs_reasons)),
                "eligibility_status": elig_status,
                "temporal_status": temporal.temporal_status,
                "primary_eval_eligible": bool(elig_flags["primary_eval_eligible"]),
            }
            rec_csum = _canon_checksum(_forecast_payload_for_checksum(payload))
            rec = ProspectiveForecastRecord(
                **{
                    **payload,
                    "fallback_reasons": tuple(payload["fallback_reasons"]),
                    "abstention_reasons": tuple(payload["abstention_reasons"]),
                    "record_checksum": rec_csum,
                }
            )
            p_json = json.dumps(rec.to_dict(), sort_keys=True, separators=(",", ":"), default=str)
            conn.execute(
                f"""
                INSERT INTO {FORECAST_TABLE} (
                    prediction_id, experiment_id, canonical_ipo_id, ipo_id, company_name,
                    market_segment, requested_stage, source_stage, reused_from_prediction_id,
                    is_reused_estimate, predicted_at_utc, committed_at_utc,
                    scheduled_cutoff_utc, observation_available_utc, outcome_available_utc,
                    bundle_version, bundle_hash, source_fingerprint, ordered_feature_schema_hash,
                    feature_input_hash, baseline_history_hash, data_source_provenance,
                    data_freshness_json, subscription_availability_json, missing_feature_indicators_json,
                    point_pred, point_source, baseline_pred, baseline_id,
                    interval_p10, interval_p90, interval_method, p_positive, prob_source,
                    calibration_method, fallback_reasons_json, abstention_reasons_json,
                    eligibility_status, temporal_status, primary_eval_eligible,
                    payload_json, record_checksum
                ) VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                )
                """,
                (
                    rec.prediction_id, rec.experiment_id, rec.canonical_ipo_id, rec.ipo_id, rec.company_name,
                    rec.market_segment, rec.requested_stage, rec.source_stage, rec.reused_from_prediction_id,
                    int(rec.is_reused_estimate), rec.predicted_at_utc, rec.committed_at_utc,
                    rec.scheduled_cutoff_utc, rec.observation_available_utc, rec.outcome_available_utc,
                    rec.bundle_version, rec.bundle_hash, rec.source_fingerprint, rec.ordered_feature_schema_hash,
                    rec.feature_input_hash, rec.baseline_history_hash, rec.data_source_provenance,
                    json.dumps(rec.data_freshness, sort_keys=True),
                    json.dumps(rec.subscription_availability, sort_keys=True),
                    json.dumps(rec.missing_feature_indicators),
                    rec.point_pred, rec.point_source, rec.baseline_pred, rec.baseline_id,
                    rec.interval_p10, rec.interval_p90, rec.interval_method, rec.p_positive, rec.prob_source,
                    rec.calibration_method, json.dumps(list(rec.fallback_reasons)),
                    json.dumps(list(rec.abstention_reasons)),
                    rec.eligibility_status, rec.temporal_status, int(rec.primary_eval_eligible),
                    p_json, rec.record_checksum,
                ),
            )

            # Synchronize eligibility ledger atomically
            reasons_comb = list(dict.fromkeys(list(rec.fallback_reasons) + list(rec.abstention_reasons)))
            el_payload = {
                "experiment_id": rec.experiment_id,
                "canonical_ipo_id": rec.canonical_ipo_id,
                "company_name": rec.company_name,
                "market_segment": rec.market_segment,
                "requested_stage": rec.requested_stage,
                "eligibility_status": rec.eligibility_status,
                "temporal_status": rec.temporal_status,
                "prediction_id": rec.prediction_id,
                "scheduled_cutoff_utc": rec.scheduled_cutoff_utc,
                "recorded_at_utc": rec.committed_at_utc,
                "counts_toward_universe": int(elig_flags["counts_toward_universe"]),
                "primary_eval_eligible": int(elig_flags["primary_eval_eligible"]),
                "direct_ml_eligible": int(elig_flags["direct_ml_eligible"]),
                "fallback_inclusive_eligible": int(elig_flags["fallback_inclusive_eligible"]),
                "abstained": int(elig_flags["abstained"]),
                "is_reused_pre_listing": int(elig_flags["is_reused_pre_listing"]),
                "reasons_json": json.dumps(reasons_comb),
            }
            el_csum = _canon_checksum(el_payload)
            conn.execute(
                f"""
                INSERT INTO {ELIGIBILITY_TABLE} (
                    experiment_id, canonical_ipo_id, company_name, market_segment, requested_stage,
                    eligibility_status, temporal_status, prediction_id, scheduled_cutoff_utc, recorded_at_utc,
                    counts_toward_universe, primary_eval_eligible, direct_ml_eligible,
                    fallback_inclusive_eligible, abstained, is_reused_pre_listing, reasons_json, record_checksum
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    el_payload["experiment_id"], el_payload["canonical_ipo_id"], el_payload["company_name"],
                    el_payload["market_segment"], el_payload["requested_stage"], el_payload["eligibility_status"],
                    el_payload["temporal_status"], el_payload["prediction_id"], el_payload["scheduled_cutoff_utc"],
                    el_payload["recorded_at_utc"], el_payload["counts_toward_universe"],
                    el_payload["primary_eval_eligible"], el_payload["direct_ml_eligible"],
                    el_payload["fallback_inclusive_eligible"], el_payload["abstained"],
                    el_payload["is_reused_pre_listing"], el_payload["reasons_json"], el_csum,
                ),
            )

            # Record private baseline provenance log
            prov = eff_pred.private_baseline_provenance or {}
            contrib_ids = [str(x) for x in prov.get("contributing_ipo_ids", [])]
            bl_payload = {
                "prediction_id": rec.prediction_id,
                "experiment_id": rec.experiment_id,
                "baseline_id": rec.baseline_id,
                "eligible_obs_count": int(prov.get("n_segment_eligible", 0)),
                "contributing_ipo_ids_json": json.dumps(contrib_ids),
                "ordered_history_hash": str(rec.baseline_history_hash or ""),
                "latest_eligible_outcome_utc": prov.get("latest_eligible_outcome_utc"),
                "baseline_cutoff_utc": prov.get("baseline_cutoff_utc"),
                "recorded_at_utc": rec.committed_at_utc,
            }
            bl_csum = _canon_checksum(bl_payload)
            conn.execute(
                f"""
                INSERT INTO {BASELINE_LOG_TABLE} (
                    prediction_id, experiment_id, baseline_id, eligible_obs_count,
                    contributing_ipo_ids_json, ordered_history_hash, latest_eligible_outcome_utc,
                    baseline_cutoff_utc, recorded_at_utc, record_checksum
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    bl_payload["prediction_id"], bl_payload["experiment_id"], bl_payload["baseline_id"],
                    bl_payload["eligible_obs_count"], bl_payload["contributing_ipo_ids_json"],
                    bl_payload["ordered_history_hash"], bl_payload["latest_eligible_outcome_utc"],
                    bl_payload["baseline_cutoff_utc"], bl_payload["recorded_at_utc"], bl_csum,
                ),
            )

            if req_stage == "close" and eff_pred.closing_record is not None:
                SQLiteClosingForecastStore._insert_in_tx(conn, eff_pred.closing_record)

            _append_audit_event(
                conn,
                event_type=("FORECAST_COMMITTED" if elig_flags["primary_eval_eligible"] else "FORECAST_RECORDED_INELIGIBLE"),
                experiment_id=exp.experiment_id,
                canonical_ipo_id=canon_id,
                details={
                    "prediction_id": rec.prediction_id,
                    "stage": req_stage,
                    "eligibility_status": rec.eligibility_status,
                    "temporal_status": rec.temporal_status,
                    "baseline_outcome_event_ids": prov.get("outcome_event_ids", {}),
                },
                now_utc=rec.committed_at_utc,
            )
            return rec, True

        try:
            return _run_write_tx(
                self.db_path,
                _tx,
                sleep_fn=self._sleep,
                lock_stats=lock_stats,
                busy_timeout_ms=self._busy_timeout_ms,
            )
        finally:
            self.lock_retries_observed += lock_stats["retries"]
            self.lock_failures_observed += lock_stats["failures"]

    def list_forecasts(
        self,
        *,
        experiment_id: str | None = None,
        market_segment: str | None = None,
        requested_stage: str | None = None,
    ) -> list[ProspectiveForecastRecord]:
        """Read-only retrieval of committed forecast records regardless of experiment status."""
        clauses: list[str] = []
        params: list[Any] = []
        if experiment_id is not None:
            clauses.append("experiment_id = ?")
            params.append(str(experiment_id))
        if market_segment is not None:
            clauses.append("market_segment = ?")
            params.append(str(market_segment))
        if requested_stage is not None:
            clauses.append("requested_stage = ?")
            params.append(str(requested_stage))
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with closing(_connect(self.db_path, apply_migrations=True)) as conn:
            rows = conn.execute(
                f"""
                SELECT payload_json, record_checksum FROM {FORECAST_TABLE}
                {where}
                ORDER BY committed_at_utc ASC, prediction_id ASC
                """,
                params,
            ).fetchall()
        out: list[ProspectiveForecastRecord] = []
        for pj, csum in rows:
            rec = verify_prospective_record_integrity(json.loads(str(pj)))
            if not hmac.compare_digest(rec.record_checksum, str(csum)):
                raise LedgerError(f"corrupt_prospective_forecast_record: column checksum mismatch for {rec.prediction_id}")
            out.append(rec)
        return out

    def list_eligibility_events(
        self,
        *,
        experiment_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Read-only retrieval of eligibility ledger records regardless of experiment status."""
        where = "WHERE experiment_id = ?" if experiment_id is not None else ""
        params = (str(experiment_id),) if experiment_id is not None else ()
        with closing(_connect(self.db_path, apply_migrations=True)) as conn:
            rows = conn.execute(
                f"""
                SELECT experiment_id, canonical_ipo_id, company_name, market_segment, requested_stage,
                       eligibility_status, temporal_status, prediction_id, scheduled_cutoff_utc, recorded_at_utc,
                       counts_toward_universe, primary_eval_eligible, direct_ml_eligible,
                       fallback_inclusive_eligible, abstained, is_reused_pre_listing, reasons_json
                FROM {ELIGIBILITY_TABLE} {where}
                ORDER BY recorded_at_utc ASC, experiment_id ASC, canonical_ipo_id ASC, requested_stage ASC
                """,
                params,
            ).fetchall()
        return [
            {
                "experiment_id": r[0],
                "canonical_ipo_id": r[1],
                "company_name": r[2],
                "market_segment": r[3],
                "requested_stage": r[4],
                "eligibility_status": r[5],
                "temporal_status": r[6],
                "prediction_id": r[7],
                "scheduled_cutoff_utc": r[8],
                "recorded_at_utc": r[9],
                "counts_toward_universe": bool(r[10]),
                "primary_eval_eligible": bool(r[11]),
                "direct_ml_eligible": bool(r[12]),
                "fallback_inclusive_eligible": bool(r[13]),
                "abstained": bool(r[14]),
                "is_reused_pre_listing": bool(r[15]),
                "reasons": json.loads(str(r[16])),
            }
            for r in rows
        ]

    def record_eligibility_event(
        self,
        *,
        experiment_id: str,
        canonical_ipo_id: str,
        company_name: str,
        market_segment: str,
        requested_stage: str,
        eligibility_status: str,
        temporal_status: str = "valid_prospective",
        scheduled_cutoff_utc: str | None = None,
        reasons: Sequence[str] = (),
        recorded_at_utc: datetime | None = None,
    ) -> bool:
        """Record an abstention/outage/missed-window event into `forecast_eligibility_ledger` if absent."""
        if eligibility_status not in PR.ELIGIBILITY_STATES:
            raise LedgerError(f"unknown eligibility_status {eligibility_status!r}")
        canon = F.canonical_ipo_id(canonical_ipo_id) or str(canonical_ipo_id)
        now_iso = (
            cutoffs.normalize_utc(recorded_at_utc).strftime("%Y-%m-%dT%H:%M:%S.%f+00:00")
            if recorded_at_utc is not None
            else _utc_now_iso()
        )

        def _tx(conn: sqlite3.Connection) -> bool:
            exp_row = conn.execute(
                f"SELECT protocol_json FROM {EXPERIMENTS_TABLE} WHERE experiment_id=?",
                (str(experiment_id),),
            ).fetchone()
            if exp_row is None:
                raise PR.ExperimentError(f"experiment {experiment_id!r} not found")
            exp = PR.verify_experiment_integrity(json.loads(str(exp_row[0])))
            if exp.status != "ACTIVE":
                raise PR.ExperimentNotActiveError(
                    f"experiment {exp.experiment_id!r} has status {exp.status!r}; eligibility recording requires ACTIVE"
                )
            if not exp.activated_at_utc:
                raise PR.ExperimentNotActiveError(
                    f"experiment {exp.experiment_id!r} is ACTIVE without activated_at_utc"
                )
            exists = conn.execute(
                f"""
                SELECT 1 FROM {ELIGIBILITY_TABLE}
                WHERE experiment_id=? AND canonical_ipo_id=? AND market_segment=? AND requested_stage=?
                """,
                (experiment_id, canon, market_segment, requested_stage),
            ).fetchone()
            if exists is not None:
                return False
            is_reused = int(requested_stage == "pre_listing")
            el_payload = {
                "experiment_id": str(experiment_id),
                "canonical_ipo_id": canon,
                "company_name": str(company_name),
                "market_segment": str(market_segment),
                "requested_stage": str(requested_stage),
                "eligibility_status": str(eligibility_status),
                "temporal_status": str(temporal_status),
                "prediction_id": None,
                "scheduled_cutoff_utc": scheduled_cutoff_utc,
                "recorded_at_utc": now_iso,
                "counts_toward_universe": 1 - is_reused,
                "primary_eval_eligible": 0,
                "direct_ml_eligible": 0,
                "fallback_inclusive_eligible": 0,
                "abstained": 1,
                "is_reused_pre_listing": is_reused,
                "reasons_json": json.dumps([str(r) for r in reasons]),
            }
            el_csum = _canon_checksum(el_payload)
            conn.execute(
                f"""
                INSERT INTO {ELIGIBILITY_TABLE} (
                    experiment_id, canonical_ipo_id, company_name, market_segment, requested_stage,
                    eligibility_status, temporal_status, prediction_id, scheduled_cutoff_utc, recorded_at_utc,
                    counts_toward_universe, primary_eval_eligible, direct_ml_eligible,
                    fallback_inclusive_eligible, abstained, is_reused_pre_listing, reasons_json, record_checksum
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    el_payload["experiment_id"], el_payload["canonical_ipo_id"], el_payload["company_name"],
                    el_payload["market_segment"], el_payload["requested_stage"], el_payload["eligibility_status"],
                    el_payload["temporal_status"], None, el_payload["scheduled_cutoff_utc"],
                    el_payload["recorded_at_utc"], el_payload["counts_toward_universe"], 0, 0, 0, 1,
                    is_reused, el_payload["reasons_json"], el_csum,
                ),
            )
            _append_audit_event(
                conn,
                event_type="ELIGIBILITY_RECORDED",
                experiment_id=experiment_id,
                canonical_ipo_id=canon,
                details={"stage": requested_stage, "eligibility_status": eligibility_status},
                now_utc=now_iso,
            )
            return True

        return _run_write_tx(self.db_path, _tx)

    # ---- Integrity, Denominators, Export, Backup & Restore ------------------
    @staticmethod
    def _verify_integrity_on_conn(
        conn: sqlite3.Connection,
        *,
        _include_outcomes: bool = True,
    ) -> dict[str, Any]:
        """Run structural and SHA-256 checksum verification on an open SQLite connection."""
        pragma_ok = conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        schema_v = _current_schema_version(conn)
        errors: list[str] = []
        counts = {
            "closing_records": 0,
            "experiments": 0,
            "prospective_forecasts": 0,
            "eligibility_records": 0,
            "baseline_provenance_records": 0,
            "audit_events": 0,
        }
        if schema_v < SCHEMA_VERSION:
            errors.append(f"schema_version_lt_{SCHEMA_VERSION}:{schema_v}")
            return redact_mapping({
                "sqlite_integrity_ok": pragma_ok,
                "schema_version": schema_v,
                "checksums_ok": False,
                "verified": False,
                "counts": counts,
                "errors": errors,
                "integrity_limitation_note": SQLITE_INTEGRITY_LIMITATION_NOTE,
            })

        # 1. Closing ledger (07D.1 preserved)
        for cid, pj, csum, sql_mkt, sql_bv, sql_fh in conn.execute(
            f"SELECT canonical_ipo_id, payload_json, record_checksum, market, bundle_version, feature_input_hash FROM {CLOSING_TABLE}"
        ):
            counts["closing_records"] += 1
            try:
                rec = RB7.verify_closing_record_integrity(json.loads(str(pj)))
                if not hmac.compare_digest(rec.record_checksum, str(csum)):
                    errors.append(f"closing:{cid}:column_checksum_mismatch")
                elif (
                    str(sql_mkt) != rec.market
                    or str(sql_bv or "") != rec.bundle_version
                    or str(sql_fh or "") != rec.feature_input_hash
                ):
                    errors.append(f"closing:{cid}:column_payload_mismatch")
            except Exception as exc:
                errors.append(f"closing:{cid}:{type(exc).__name__}")

        # 2. Experiments
        for eid, pj, csum in conn.execute(f"SELECT experiment_id, protocol_json, protocol_checksum FROM {EXPERIMENTS_TABLE}"):
            counts["experiments"] += 1
            try:
                exp = PR.verify_experiment_integrity(json.loads(str(pj)))
                if not hmac.compare_digest(exp.protocol_checksum, str(csum)):
                    errors.append(f"experiment:{eid}:column_checksum_mismatch")
            except Exception as exc:
                errors.append(f"experiment:{eid}:{type(exc).__name__}")

        # 3. Prospective forecasts
        for (
            pid, pj, csum, sql_cid, sql_seg, sql_stg, sql_pt, sql_bl,
            sql_p10, sql_p90, sql_ppos, sql_elig, sql_temp, sql_prim, sql_bv,
        ) in conn.execute(
            f"""
            SELECT prediction_id, payload_json, record_checksum,
                   canonical_ipo_id, market_segment, requested_stage,
                   point_pred, baseline_pred, interval_p10, interval_p90, p_positive,
                   eligibility_status, temporal_status, primary_eval_eligible, bundle_version
            FROM {FORECAST_TABLE}
            """
        ):
            counts["prospective_forecasts"] += 1
            try:
                rec = verify_prospective_record_integrity(json.loads(str(pj)))
                if not hmac.compare_digest(rec.record_checksum, str(csum)):
                    errors.append(f"forecast:{pid}:column_checksum_mismatch")
                elif (
                    str(sql_cid) != rec.canonical_ipo_id
                    or str(sql_seg) != rec.market_segment
                    or str(sql_stg) != rec.requested_stage
                    or sql_pt != rec.point_pred
                    or sql_bl != rec.baseline_pred
                    or sql_p10 != rec.interval_p10
                    or sql_p90 != rec.interval_p90
                    or sql_ppos != rec.p_positive
                    or str(sql_elig) != rec.eligibility_status
                    or str(sql_temp) != rec.temporal_status
                    or int(sql_prim) != int(rec.primary_eval_eligible)
                    or str(sql_bv) != rec.bundle_version
                ):
                    errors.append(f"forecast:{pid}:column_payload_mismatch")
            except Exception as exc:
                errors.append(f"forecast:{pid}:{type(exc).__name__}")

        # 4. Eligibility ledger
        for row in conn.execute(
            f"""
            SELECT experiment_id, canonical_ipo_id, company_name, market_segment, requested_stage,
                   eligibility_status, temporal_status, prediction_id, scheduled_cutoff_utc, recorded_at_utc,
                   counts_toward_universe, primary_eval_eligible, direct_ml_eligible,
                   fallback_inclusive_eligible, abstained, is_reused_pre_listing, reasons_json, record_checksum
            FROM {ELIGIBILITY_TABLE}
            """
        ):
            counts["eligibility_records"] += 1
            el_p = {
                "experiment_id": row[0], "canonical_ipo_id": row[1], "company_name": row[2],
                "market_segment": row[3], "requested_stage": row[4], "eligibility_status": row[5],
                "temporal_status": row[6], "prediction_id": row[7], "scheduled_cutoff_utc": row[8],
                "recorded_at_utc": row[9], "counts_toward_universe": row[10], "primary_eval_eligible": row[11],
                "direct_ml_eligible": row[12], "fallback_inclusive_eligible": row[13], "abstained": row[14],
                "is_reused_pre_listing": row[15], "reasons_json": row[16],
            }
            if not hmac.compare_digest(_canon_checksum(el_p), str(row[17])):
                errors.append(f"eligibility:{row[0]}:{row[1]}:{row[4]}:checksum_mismatch")

        # 5. Private baseline log
        for row in conn.execute(
            f"""
            SELECT prediction_id, experiment_id, baseline_id, eligible_obs_count,
                   contributing_ipo_ids_json, ordered_history_hash, latest_eligible_outcome_utc,
                   baseline_cutoff_utc, recorded_at_utc, record_checksum
            FROM {BASELINE_LOG_TABLE}
            """
        ):
            counts["baseline_provenance_records"] += 1
            bl_p = {
                "prediction_id": row[0], "experiment_id": row[1], "baseline_id": row[2],
                "eligible_obs_count": row[3], "contributing_ipo_ids_json": row[4], "ordered_history_hash": row[5],
                "latest_eligible_outcome_utc": row[6], "baseline_cutoff_utc": row[7], "recorded_at_utc": row[8],
            }
            if not hmac.compare_digest(_canon_checksum(bl_p), str(row[9])):
                errors.append(f"baseline_log:{row[0]}:checksum_mismatch")

        # 6. Audit events
        for ev_id, ts, etype, eid, cid, dj, csum in conn.execute(
            f"SELECT event_id, event_time_utc, event_type, experiment_id, canonical_ipo_id, details_json, event_checksum FROM {AUDIT_TABLE}"
        ):
            counts["audit_events"] += 1
            ev_p = {
                "event_time_utc": ts, "event_type": etype,
                "experiment_id": eid, "canonical_ipo_id": cid, "details_json": dj,
            }
            if not hmac.compare_digest(_canon_checksum(ev_p), str(csum)):
                errors.append(f"audit:{ev_id}:checksum_mismatch")

        extra_outcome: dict[str, Any] = {}
        if _include_outcomes and _table_exists(conn, "outcome_migrations"):
            from ipo_radar.live import outcomes as OC

            oc_ver = OC._verify_outcome_tables_only_on_conn(conn, require_tables=True)
            counts.update(oc_ver["counts"])
            errors.extend(oc_ver["errors"])
            extra_outcome = {
                "outcome_schema_version": oc_ver["outcome_schema_version"],
                "outcome_checksums_ok": oc_ver["outcome_checksums_ok"],
            }

        extra_gov: dict[str, Any] = {}
        if any(
            _table_exists(conn, t)
            for t in ("governance_migrations", "governance_dispositions", "governance_audit_events")
        ):
            from ipo_radar.live import governance as GOV

            gov_ver = GOV._verify_governance_tables_only_on_conn(conn, require_tables=True)
            counts.update(gov_ver["counts"])
            errors.extend(gov_ver["errors"])
            extra_gov = {
                "governance_schema_version": gov_ver["governance_schema_version"],
                "governance_checksums_ok": gov_ver["governance_checksums_ok"],
            }

        return redact_mapping({
            "sqlite_integrity_ok": pragma_ok,
            "schema_version": schema_v,
            "checksums_ok": len(errors) == 0,
            "verified": pragma_ok and len(errors) == 0,
            "counts": counts,
            "errors": errors,
            "integrity_limitation_note": SQLITE_INTEGRITY_LIMITATION_NOTE,
            **extra_outcome,
            **extra_gov,
        })

    def verify_integrity(self) -> dict[str, Any]:
        """Verify SQLite structural integrity and SHA-256 checksums across every ledger table."""
        with closing(_connect(self.db_path, apply_migrations=True)) as conn:
            return self._verify_integrity_on_conn(conn)

    @staticmethod
    def inspect_readonly(db_path: Path | str | None = None) -> dict[str, Any]:
        """Strictly read-only inspection of an existing ledger DB (never creates or migrates)."""
        path = Path(db_path or config.RESEARCH_DB)
        if not path.exists():
            return redact_mapping({
                "exists": False,
                "verified": False,
                "schema_version": 0,
                "counts": {},
                "experiments": [],
                "experiments_by_status": {},
                "errors": ["research_ledger_missing"],
            })
        try:
            with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True)) as conn:
                ver = ProspectiveLedgerStore._verify_integrity_on_conn(conn)
                exps: list[PR.ProspectiveExperiment] = []
                if _table_exists(conn, EXPERIMENTS_TABLE):
                    for (pj, csum) in conn.execute(
                        f"SELECT protocol_json, protocol_checksum FROM {EXPERIMENTS_TABLE} ORDER BY created_at_utc ASC, experiment_id ASC"
                    ).fetchall():
                        try:
                            exp = PR.verify_experiment_integrity(json.loads(str(pj)))
                            if hmac.compare_digest(exp.protocol_checksum, str(csum)):
                                exps.append(exp)
                        except Exception:
                            pass
        except sqlite3.Error as exc:
            return redact_mapping({
                "exists": True,
                "verified": False,
                "sqlite_integrity_ok": False,
                "schema_version": 0,
                "counts": {},
                "experiments": [],
                "experiments_by_status": {},
                "errors": [redact_diagnostic(f"sqlite_error: {type(exc).__name__}: {exc}")],
            })
        return redact_mapping({
            "exists": True,
            **ver,
            "experiments": [e.to_dict() for e in exps],
            "experiments_by_status": {
                st: sum(1 for e in exps if e.status == st)
                for st in PR.EXPERIMENT_STATUSES
                if any(e.status == st for e in exps)
            },
        })

    def status_summary(self) -> dict[str, Any]:
        """Read-only redacted ledger overview."""
        ver = self.verify_integrity()
        exps = self.list_experiments()
        return redact_mapping({
            "schema_version": ver["schema_version"],
            "verified": ver["verified"],
            "counts": ver["counts"],
            "experiments_by_status": {
                st: sum(1 for e in exps if e.status == st)
                for st in PR.EXPERIMENT_STATUSES
                if any(e.status == st for e in exps)
            },
        })

    def aggregate_coverage(self, *, experiment_id: str | None = None) -> dict[str, Any]:
        """Compute direct ML, fallback-inclusive, and abstention rates preserving full universe denominators."""
        where = "WHERE experiment_id = ?" if experiment_id is not None else ""
        params = (str(experiment_id),) if experiment_id is not None else ()
        with closing(_connect(self.db_path, apply_migrations=True)) as conn:
            rows = conn.execute(
                f"""
                SELECT experiment_id, market_segment, requested_stage, eligibility_status,
                       counts_toward_universe, primary_eval_eligible, direct_ml_eligible,
                       fallback_inclusive_eligible, abstained, is_reused_pre_listing
                FROM {ELIGIBILITY_TABLE} {where}
                ORDER BY experiment_id, market_segment, requested_stage
                """,
                params,
            ).fetchall()

        groups: dict[tuple[str, str, str], dict[str, Any]] = {}
        for eid, seg, stg, est, c_univ, p_elig, d_ml, fb_incl, abst, is_reused in rows:
            k = (str(eid), str(seg), str(stg))
            g = groups.setdefault(k, {
                "experiment_id": str(eid),
                "market_segment": str(seg),
                "stage": str(stg),
                "total_records": 0,
                "universe_denominator": 0,
                "primary_eval_eligible": 0,
                "direct_ml_count": 0,
                "fallback_inclusive_count": 0,
                "abstention_or_ineligible_count": 0,
                "reused_pre_listing_count": 0,
                "status_breakdown": {},
            })
            g["total_records"] += 1
            g["universe_denominator"] += int(c_univ)
            g["primary_eval_eligible"] += int(p_elig)
            g["direct_ml_count"] += int(d_ml)
            g["fallback_inclusive_count"] += int(fb_incl)
            g["abstention_or_ineligible_count"] += int(abst)
            g["reused_pre_listing_count"] += int(is_reused)
            g["status_breakdown"][str(est)] = g["status_breakdown"].get(str(est), 0) + 1

        cells: list[dict[str, Any]] = []
        for g in groups.values():
            denom = g["universe_denominator"]
            cells.append({
                **g,
                "direct_ml_coverage_pct": round(100.0 * g["direct_ml_count"] / denom, 2) if denom > 0 else None,
                "fallback_inclusive_coverage_pct": round(100.0 * g["fallback_inclusive_count"] / denom, 2) if denom > 0 else None,
                "abstention_rate_pct": round(100.0 * g["abstention_or_ineligible_count"] / max(denom, g["total_records"]), 2) if max(denom, g["total_records"]) > 0 else None,
            })

        return redact_mapping({
            "aggregate_only": True,
            "note": "Contains aggregate counts and coverage percentages only; zero private IPO identifiers exported.",
            "cells": cells,
        })

    def export_aggregate_only(
        self,
        *,
        out_path: Path | None = None,
        experiment_id: str | None = None,
    ) -> dict[str, Any]:
        """Export redacted aggregate-only summary JSON (never exports row-level private IPO IDs or provenance)."""
        summary = {
            "generated_at_utc": _utc_now_iso(),
            "ledger_status": self.status_summary(),
            "coverage": self.aggregate_coverage(experiment_id=experiment_id),
        }
        if out_path is not None:
            p = Path(out_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
        return summary

    def backup_database(self, backup_dir: Path | str | None = None) -> dict[str, Any]:
        """Create a verified private SQLite online backup with `0600` permissions."""
        bdir = Path(backup_dir or (config.CONFIG_DIR / "backups"))
        bdir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        dst = bdir / f"research_ledger.sqlite.{stamp}.bak"
        if dst.exists():
            dst = bdir / f"research_ledger.sqlite.{stamp}.{uuid.uuid4().hex[:6]}.bak"

        with closing(sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True)) as src, closing(sqlite3.connect(dst)) as dconn:
            src.backup(dconn)
        _chmod_private(dst)
        with closing(sqlite3.connect(f"file:{dst}?mode=ro", uri=True)) as chk:
            if chk.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                raise LedgerError("backup failed PRAGMA integrity_check")
        sha = hashlib.sha256(dst.read_bytes()).hexdigest()
        return redact_mapping({
            "backup_file": dst.name,
            "sha256": sha,
            "bytes": dst.stat().st_size,
            "schema_version": SCHEMA_VERSION,
        })

    @staticmethod
    def restore_database(backup_path: Path | str, target_db: Path | str) -> dict[str, Any]:
        """Restore and verify ledger database atomically from a dated SQLite backup."""
        src_p = Path(backup_path)
        dst_p = Path(target_db)
        if not src_p.is_file():
            raise FileNotFoundError(f"backup file not found: {src_p}")
        with closing(sqlite3.connect(f"file:{src_p}?mode=ro", uri=True)) as chk:
            if chk.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                raise LedgerError("backup source failed PRAGMA integrity_check")
        dst_p.parent.mkdir(parents=True, exist_ok=True)
        tmp_dst = dst_p.parent / f".{dst_p.name}.{uuid.uuid4().hex[:8]}.restore_tmp"
        try:
            with closing(sqlite3.connect(f"file:{src_p}?mode=ro", uri=True)) as sconn, closing(sqlite3.connect(tmp_dst)) as dconn:
                sconn.backup(dconn)
            _chmod_private(tmp_dst)
            for suffix in ("-wal", "-shm"):
                sc = Path(str(dst_p) + suffix)
                if sc.exists():
                    sc.unlink()
            os.replace(tmp_dst, dst_p)
        finally:
            for extra in (tmp_dst, Path(str(tmp_dst) + "-wal"), Path(str(tmp_dst) + "-shm")):
                if extra.exists():
                    extra.unlink(missing_ok=True)
        _chmod_private(dst_p)
        store = ProspectiveLedgerStore(dst_p)
        ver = store.verify_integrity()
        if not ver["verified"]:
            raise LedgerError(f"restored ledger failed integrity verification: {ver['errors']}")
        return ver
