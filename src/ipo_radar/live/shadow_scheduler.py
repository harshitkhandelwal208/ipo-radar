"""Task 08B.1 — Stage-cutoff trigger engine, crash-safe lease coordination, shadow inference, and operational telemetry.

Coordinates scheduled shadow inference over `Asia/Kolkata` market calendars and UTC persistence,
enforcing exactly-once logical forecasts per `(experiment_id, canonical_ipo_id, market_segment, stage)`,
strict point-in-time snapshot isolation, crash recovery, and private redacted telemetry.
"""
from __future__ import annotations

import json
import os
import random
import sqlite3
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from ipo_radar import config
from ipo_radar.data import context as ctx_mod
from ipo_radar.live import collection as CL, forecast_ledger as FL, snapshots
from ipo_radar.model import cutoffs, features as F, prospective as PR, research_bundle_07d as RB7, scheduler as MS
from ipo_radar.redact import redact_diagnostic, redact_mapping
from ipo_radar.schema import LiveIPO

SCHEDULER_SCHEMA_VERSION = 2
LEASES_TABLE = "scheduler_window_leases"
SCHEDULES_TABLE = "scheduler_ipo_schedules"
TELEMETRY_STATE_TABLE = "scheduler_telemetry_state"
TELEMETRY_EVENTS_TABLE = "scheduler_telemetry_events"
META_TABLE = "scheduler_meta"
SOAK_RUNS_TABLE = "scheduler_soak_runs"
SOAK_HEARTBEATS_TABLE = "scheduler_soak_heartbeats"
SOAK_GAPS_TABLE = "scheduler_soak_downtime_gaps"


class SchedulerInternalError(RuntimeError):
    """Structured error raised on programming, schema, or internal API contract failures (never masked as missing data)."""

    def __init__(self, diagnostic: Mapping[str, Any]) -> None:
        self.diagnostic: dict[str, Any] = redact_mapping(dict(diagnostic))
        super().__init__(str(self.diagnostic.get("error") or self.diagnostic.get("failure_category") or "scheduler_internal_error"))


def _utc_iso(dt: datetime | None = None) -> str:
    val = cutoffs.normalize_utc(dt) if dt is not None else datetime.now(timezone.utc)
    return val.strftime("%Y-%m-%dT%H:%M:%S.%f+00:00")


def _chmod_private(path: Path) -> None:
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


class ExperimentClosingStoreAdapter(RB7.ClosingForecastStore):
    """Experiment-isolated `ClosingForecastStore` backed by `ProspectiveLedgerStore`."""

    def __init__(self, ledger_store: FL.ProspectiveLedgerStore, *, experiment_id: str, market_segment: str) -> None:
        self._store = ledger_store
        self._experiment_id = str(experiment_id)
        self._market_segment = str(market_segment)

    def get(self, canonical_ipo_id: str) -> RB7.ClosingForecastRecord | None:
        rec = self._store.get_closing_forecast(
            experiment_id=self._experiment_id,
            canonical_ipo_id=canonical_ipo_id,
            market_segment=self._market_segment,
        )
        if rec is None or rec.eligibility_status == "missed_prediction_window":
            return None
        return RB7.make_closing_forecast_record(
            canonical_ipo_id=rec.canonical_ipo_id,
            ipo_id=rec.ipo_id,
            market=rec.market_segment,
            source_stage=rec.source_stage if rec.source_stage == "close" else "close",
            predicted_at_utc=rec.predicted_at_utc,
            prediction_cutoff_utc=rec.scheduled_cutoff_utc,
            feature_input_hash=rec.feature_input_hash,
            bundle_version=rec.bundle_version,
            bundle_hash=rec.bundle_hash,
            point_pred=rec.point_pred,
            point_source=rec.point_source,
            interval_p10=rec.interval_p10,
            interval_p90=rec.interval_p90,
            interval_method=rec.interval_method,
            p_positive=rec.p_positive,
            prob_source=rec.prob_source,
            baseline_pred=rec.baseline_pred,
            baseline_id=rec.baseline_id,
            baseline_history_hash=rec.baseline_history_hash,
            fallback_reasons=list(rec.fallback_reasons),
            missing_inputs=list(rec.missing_feature_indicators),
            warnings=list(rec.data_freshness.get("live_warnings", [])),
            decision_status={
                "point": "candidate_for_prospective_validation" if rec.point_pred is not None else "unavailable",
                "interval": "candidate_for_prospective_validation" if rec.interval_p10 is not None else "unavailable",
                "probability": "candidate_for_prospective_validation" if rec.p_positive is not None else "unavailable",
            },
            data_availability=dict(rec.subscription_availability),
        )

    def put_if_absent(self, record: RB7.ClosingForecastRecord) -> tuple[RB7.ClosingForecastRecord, bool]:
        raise RuntimeError("ExperimentClosingStoreAdapter is read-only; commits flow through record_shadow_prediction")


@dataclass
class OperationalTelemetry:
    """Private redacted operational metrics for shadow scheduling and collection."""

    scheduler_heartbeat_utc: str | None = None
    last_successful_collection_utc: str | None = None
    last_provider_failure: str | None = None
    provider_response_latency_ms: dict[str, float | None] = field(default_factory=dict)
    accepted_observations: int = 0
    rejected_observations: int = 0
    forecast_generation_latency_ms: list[float] = field(default_factory=list)
    forecast_commit_latency_ms: list[float] = field(default_factory=list)
    scheduled_prediction_count: int = 0
    successful_ml_forecasts: int = 0
    baseline_fallbacks: int = 0
    abstentions: int = 0
    missed_windows: int = 0
    duplicate_trigger_count: int = 0
    database_lock_failures: int = 0
    database_lock_retries: int = 0
    internal_errors_count: int = 0
    last_internal_error: dict[str, Any] | None = None
    diagnostics: list[dict[str, Any]] = field(default_factory=list)
    last_execution_timestamps: dict[str, Any] = field(default_factory=dict)
    data_freshness: dict[str, Any] = field(default_factory=dict)
    current_experiment_status: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        gen_vals = self.forecast_generation_latency_ms[-200:]
        com_vals = self.forecast_commit_latency_ms[-200:]
        return redact_mapping({
            "scheduler_heartbeat_utc": self.scheduler_heartbeat_utc,
            "last_successful_collection_utc": self.last_successful_collection_utc,
            "last_provider_failure": self.last_provider_failure,
            "provider_response_latency_ms": dict(self.provider_response_latency_ms),
            "accepted_observations": self.accepted_observations,
            "rejected_observations": self.rejected_observations,
            "forecast_generation_latency_ms": {
                "count": len(gen_vals),
                "last": gen_vals[-1] if gen_vals else None,
                "mean": round(sum(gen_vals) / len(gen_vals), 3) if gen_vals else None,
                "max": max(gen_vals) if gen_vals else None,
            },
            "forecast_commit_latency_ms": {
                "count": len(com_vals),
                "last": com_vals[-1] if com_vals else None,
                "mean": round(sum(com_vals) / len(com_vals), 3) if com_vals else None,
                "max": max(com_vals) if com_vals else None,
            },
            "scheduled_prediction_count": self.scheduled_prediction_count,
            "successful_ml_forecasts": self.successful_ml_forecasts,
            "baseline_fallbacks": self.baseline_fallbacks,
            "abstentions": self.abstentions,
            "missed_windows": self.missed_windows,
            "duplicate_trigger_count": self.duplicate_trigger_count,
            "database_lock_failures": self.database_lock_failures,
            "database_lock_retries": self.database_lock_retries,
            "internal_errors_count": self.internal_errors_count,
            "last_internal_error": dict(self.last_internal_error) if self.last_internal_error else None,
            "diagnostics": list(self.diagnostics[-50:]),
            "last_execution_timestamps": dict(self.last_execution_timestamps),
            "data_freshness": dict(self.data_freshness),
            "current_experiment_status": dict(self.current_experiment_status),
        })

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> OperationalTelemetry:
        gen_raw = raw.get("forecast_generation_latency_ms")
        com_raw = raw.get("forecast_commit_latency_ms")
        gen_list = list(raw.get("_gen_latencies", []))
        if not gen_list and isinstance(gen_raw, Mapping) and gen_raw.get("last") is not None:
            gen_list = [float(gen_raw["last"])]
        com_list = list(raw.get("_com_latencies", []))
        if not com_list and isinstance(com_raw, Mapping) and com_raw.get("last") is not None:
            com_list = [float(com_raw["last"])]
        return cls(
            scheduler_heartbeat_utc=raw.get("scheduler_heartbeat_utc"),
            last_successful_collection_utc=raw.get("last_successful_collection_utc"),
            last_provider_failure=raw.get("last_provider_failure"),
            provider_response_latency_ms=dict(raw.get("provider_response_latency_ms", {})),
            accepted_observations=int(raw.get("accepted_observations", 0)),
            rejected_observations=int(raw.get("rejected_observations", 0)),
            forecast_generation_latency_ms=gen_list,
            forecast_commit_latency_ms=com_list,
            scheduled_prediction_count=int(raw.get("scheduled_prediction_count", 0)),
            successful_ml_forecasts=int(raw.get("successful_ml_forecasts", 0)),
            baseline_fallbacks=int(raw.get("baseline_fallbacks", 0)),
            abstentions=int(raw.get("abstentions", 0)),
            missed_windows=int(raw.get("missed_windows", 0)),
            duplicate_trigger_count=int(raw.get("duplicate_trigger_count", 0)),
            database_lock_failures=int(raw.get("database_lock_failures", 0)),
            database_lock_retries=int(raw.get("database_lock_retries", 0)),
            internal_errors_count=int(raw.get("internal_errors_count", 0)),
            last_internal_error=dict(raw["last_internal_error"]) if isinstance(raw.get("last_internal_error"), Mapping) else None,
            diagnostics=[dict(x) for x in raw.get("diagnostics", []) if isinstance(x, Mapping)],
            last_execution_timestamps=dict(raw.get("last_execution_timestamps", {})),
            data_freshness=dict(raw.get("data_freshness", {})),
            current_experiment_status=dict(raw.get("current_experiment_status", {})),
        )


class SchedulerStateStore:
    """SQLite coordination store for trigger leases, tracked schedules, and redacted telemetry."""

    def __init__(self, db_path: Path | str | None = None, *, busy_timeout_ms: int = 5000) -> None:
        self.db_path = Path(db_path or config.SCHEDULER_DB)
        self.busy_timeout_ms = int(busy_timeout_ms)
        self.lock_retries_observed = 0
        self.lock_failures_observed = 0
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        is_new = not self.db_path.exists()
        conn = sqlite3.connect(self.db_path, timeout=max(0.01, self.busy_timeout_ms / 1000.0), isolation_level=None)
        if is_new:
            _chmod_private(self.db_path)
        conn.execute(f"PRAGMA busy_timeout={self.busy_timeout_ms}")
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        return conn

    def _run_write_tx(self, fn: Callable[[sqlite3.Connection], Any], *, max_retries: int = 12) -> Any:
        delay = 0.01
        for attempt in range(max_retries):
            try:
                with closing(self._connect()) as conn:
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
                    self.lock_retries_observed += 1
                    time.sleep(delay + random.uniform(0.0, delay))
                    delay = min(0.2, delay * 1.5)
                    continue
                if "locked" in msg or "busy" in msg:
                    self.lock_failures_observed += 1
                raise
        self.lock_failures_observed += 1
        raise sqlite3.OperationalError("exceeded scheduler SQLite write lock retry budget")

    def _init_schema(self) -> None:
        def _tx(conn: sqlite3.Connection) -> None:
            conn.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {LEASES_TABLE} (
                    experiment_id TEXT NOT NULL,
                    canonical_ipo_id TEXT NOT NULL,
                    market_segment TEXT NOT NULL,
                    requested_stage TEXT NOT NULL,
                    scheduled_cutoff_utc TEXT,
                    late_deadline_utc TEXT,
                    outcome_available_utc TEXT,
                    status TEXT NOT NULL,
                    lease_owner TEXT,
                    lease_acquired_utc TEXT,
                    lease_expires_utc TEXT,
                    attempt_count INTEGER NOT NULL DEFAULT 0,
                    prediction_id TEXT,
                    last_error TEXT,
                    updated_at_utc TEXT NOT NULL,
                    PRIMARY KEY (experiment_id, canonical_ipo_id, market_segment, requested_stage)
                )
                """
            )
            conn.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {SCHEDULES_TABLE} (
                    canonical_ipo_id TEXT PRIMARY KEY,
                    ipo_id TEXT NOT NULL,
                    company_name TEXT NOT NULL,
                    market_segment TEXT NOT NULL,
                    open_date TEXT,
                    close_date TEXT,
                    listing_date TEXT,
                    issue_state TEXT NOT NULL,
                    schedule_status TEXT NOT NULL,
                    schedule_json TEXT NOT NULL,
                    updated_at_utc TEXT NOT NULL
                )
                """
            )
            conn.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {TELEMETRY_STATE_TABLE} (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    payload_json TEXT NOT NULL,
                    updated_at_utc TEXT NOT NULL
                )
                """
            )
            conn.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {TELEMETRY_EVENTS_TABLE} (
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_time_utc TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    details_json TEXT NOT NULL
                )
                """
            )
            conn.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {META_TABLE} (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                )
                """
            )
            conn.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {SOAK_RUNS_TABLE} (
                    soak_id TEXT PRIMARY KEY,
                    experiment_id TEXT,
                    status TEXT NOT NULL,
                    clock_provenance TEXT NOT NULL,
                    started_at_utc TEXT NOT NULL,
                    stopped_at_utc TEXT,
                    last_heartbeat_utc TEXT NOT NULL,
                    thresholds_json TEXT NOT NULL,
                    notes TEXT NOT NULL DEFAULT '',
                    updated_at_utc TEXT NOT NULL
                )
                """
            )
            conn.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {SOAK_HEARTBEATS_TABLE} (
                    heartbeat_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    soak_id TEXT NOT NULL,
                    recorded_at_utc TEXT NOT NULL,
                    clock_provenance TEXT NOT NULL,
                    cycle_ok INTEGER NOT NULL,
                    active_bidding_ipos INTEGER NOT NULL,
                    provider_ok INTEGER NOT NULL,
                    lock_failures INTEGER NOT NULL DEFAULT 0,
                    internal_errors INTEGER NOT NULL DEFAULT 0,
                    details_json TEXT NOT NULL
                )
                """
            )
            conn.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {SOAK_GAPS_TABLE} (
                    gap_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    soak_id TEXT NOT NULL,
                    gap_start_utc TEXT NOT NULL,
                    gap_end_utc TEXT NOT NULL,
                    duration_seconds REAL NOT NULL,
                    classification TEXT NOT NULL,
                    details_json TEXT NOT NULL
                )
                """
            )
            conn.execute(
                f"""
                INSERT INTO {META_TABLE} (key, value) VALUES (?, ?)
                ON CONFLICT(key) DO UPDATE SET value=excluded.value
                """,
                ("schema_version", str(SCHEDULER_SCHEMA_VERSION)),
            )

        self._run_write_tx(_tx)

    def upsert_schedule(self, ipo: LiveIPO, resolution: MS.IPOScheduleResolution, *, now_utc: datetime) -> None:
        now_iso = _utc_iso(now_utc)
        payload = {
            "ipo": {
                "ipo_id": ipo.ipo_id,
                "company": ipo.company,
                "market": ipo.market,
                "symbol": ipo.symbol,
                "exchange": ipo.exchange,
                "status": ipo.status,
                "open_date": ipo.open_date.isoformat() if ipo.open_date else None,
                "close_date": ipo.close_date.isoformat() if ipo.close_date else None,
                "allotment_date": ipo.allotment_date.isoformat() if ipo.allotment_date else None,
                "listing_date": ipo.listing_date.isoformat() if ipo.listing_date else None,
                "price_low": ipo.price_low,
                "price_high": ipo.price_high,
                "issue_price": ipo.issue_price,
                "lot_size": ipo.lot_size,
                "issue_size_m": ipo.issue_size_m,
                "fresh_issue_pct": ipo.fresh_issue_pct,
                "warnings": list(ipo.warnings),
            },
            "resolution": resolution.to_dict(),
        }
        s_json = json.dumps(payload, sort_keys=True, default=str)

        def _tx(conn: sqlite3.Connection) -> None:
            conn.execute(
                f"""
                INSERT INTO {SCHEDULES_TABLE} (
                    canonical_ipo_id, ipo_id, company_name, market_segment,
                    open_date, close_date, listing_date, issue_state, schedule_status,
                    schedule_json, updated_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(canonical_ipo_id) DO UPDATE SET
                    ipo_id=excluded.ipo_id,
                    company_name=excluded.company_name,
                    market_segment=excluded.market_segment,
                    open_date=excluded.open_date,
                    close_date=excluded.close_date,
                    listing_date=excluded.listing_date,
                    issue_state=excluded.issue_state,
                    schedule_status=excluded.schedule_status,
                    schedule_json=excluded.schedule_json,
                    updated_at_utc=excluded.updated_at_utc
                """,
                (
                    resolution.canonical_ipo_id,
                    resolution.ipo_id,
                    resolution.company_name,
                    resolution.market_segment,
                    resolution.open_date.isoformat() if resolution.open_date else None,
                    resolution.close_date.isoformat() if resolution.close_date else None,
                    resolution.listing_date.isoformat() if resolution.listing_date else None,
                    resolution.issue_state,
                    resolution.schedule_status,
                    s_json,
                    now_iso,
                ),
            )

        self._run_write_tx(_tx)

    def load_tracked_ipos(self) -> dict[str, tuple[LiveIPO, dict[str, Any]]]:
        with closing(self._connect()) as conn:
            rows = conn.execute(f"SELECT canonical_ipo_id, schedule_json FROM {SCHEDULES_TABLE}").fetchall()
        out: dict[str, tuple[LiveIPO, dict[str, Any]]] = {}
        for cid, s_json in rows:
            data = json.loads(str(s_json))
            ir = data["ipo"]
            ipo = LiveIPO(
                ipo_id=ir["ipo_id"],
                company=ir["company"],
                market=ir["market"],
                symbol=ir.get("symbol", ""),
                exchange=ir.get("exchange", ""),
                status=ir.get("status", "unknown"),
                open_date=cutoffs.coerce_date(ir.get("open_date")),
                close_date=cutoffs.coerce_date(ir.get("close_date")),
                allotment_date=cutoffs.coerce_date(ir.get("allotment_date")),
                listing_date=cutoffs.coerce_date(ir.get("listing_date")),
                price_low=ir.get("price_low"),
                price_high=ir.get("price_high"),
                issue_price=ir.get("issue_price"),
                lot_size=ir.get("lot_size"),
                issue_size_m=ir.get("issue_size_m"),
                fresh_issue_pct=ir.get("fresh_issue_pct"),
                warnings=list(ir.get("warnings", [])),
            )
            out[str(cid)] = (ipo, dict(data.get("resolution", {})))
        return out

    def acquire_window_lease(
        self,
        *,
        experiment_id: str,
        canonical_ipo_id: str,
        market_segment: str,
        requested_stage: str,
        scheduled_cutoff_utc: datetime | None,
        late_deadline_utc: datetime | None,
        outcome_available_utc: datetime | None,
        worker_id: str,
        now_utc: datetime,
        lease_ttl_seconds: float = 30.0,
    ) -> tuple[str, dict[str, Any]]:
        """Atomically acquire a crash-recoverable lease (`acquired | already_committed | already_abstained | already_missed | lease_held`)."""
        now_dt = cutoffs.normalize_utc(now_utc)
        now_iso = _utc_iso(now_dt)
        exp_iso = _utc_iso(now_dt + timedelta(seconds=float(lease_ttl_seconds)))
        sched_iso = _utc_iso(scheduled_cutoff_utc) if scheduled_cutoff_utc else None
        dl_iso = _utc_iso(late_deadline_utc) if late_deadline_utc else None
        out_iso = _utc_iso(outcome_available_utc) if outcome_available_utc else None

        def _tx(conn: sqlite3.Connection) -> tuple[str, dict[str, Any]]:
            row = conn.execute(
                f"""
                SELECT status, lease_owner, lease_expires_utc, attempt_count, prediction_id
                FROM {LEASES_TABLE}
                WHERE experiment_id=? AND canonical_ipo_id=? AND market_segment=? AND requested_stage=?
                """,
                (experiment_id, canonical_ipo_id, market_segment, requested_stage),
            ).fetchone()
            if row is not None:
                st, owner, lexp, attempts, pid = row
                if st == "committed":
                    return "already_committed", {"prediction_id": pid, "attempt_count": int(attempts)}
                if st == "missed":
                    return "already_missed", {"attempt_count": int(attempts)}
                if st == "abstained":
                    return "already_abstained", {"attempt_count": int(attempts)}
                if st == "claimed" and lexp is not None:
                    lexp_dt = cutoffs.normalize_utc(str(lexp))
                    if lexp_dt > now_dt and owner != worker_id:
                        return "lease_held", {"lease_owner": owner, "lease_expires_utc": lexp}
                new_attempts = int(attempts) + 1
                conn.execute(
                    f"""
                    UPDATE {LEASES_TABLE}
                    SET status='claimed', lease_owner=?, lease_acquired_utc=?, lease_expires_utc=?,
                        scheduled_cutoff_utc=?, late_deadline_utc=?, outcome_available_utc=?,
                        attempt_count=?, updated_at_utc=?
                    WHERE experiment_id=? AND canonical_ipo_id=? AND market_segment=? AND requested_stage=?
                    """,
                    (
                        worker_id, now_iso, exp_iso, sched_iso, dl_iso, out_iso,
                        new_attempts, now_iso,
                        experiment_id, canonical_ipo_id, market_segment, requested_stage,
                    ),
                )
                return "acquired", {"attempt_count": new_attempts, "reclaimed": st == "claimed"}

            conn.execute(
                f"""
                INSERT INTO {LEASES_TABLE} (
                    experiment_id, canonical_ipo_id, market_segment, requested_stage,
                    scheduled_cutoff_utc, late_deadline_utc, outcome_available_utc,
                    status, lease_owner, lease_acquired_utc, lease_expires_utc,
                    attempt_count, prediction_id, last_error, updated_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 'claimed', ?, ?, ?, 1, NULL, NULL, ?)
                """,
                (
                    experiment_id, canonical_ipo_id, market_segment, requested_stage,
                    sched_iso, dl_iso, out_iso, worker_id, now_iso, exp_iso, now_iso,
                ),
            )
            return "acquired", {"attempt_count": 1, "reclaimed": False}

        return self._run_write_tx(_tx)

    def complete_window_lease(
        self,
        *,
        experiment_id: str,
        canonical_ipo_id: str,
        market_segment: str,
        requested_stage: str,
        status: str,
        now_utc: datetime,
        prediction_id: str | None = None,
        last_error: str | None = None,
        scheduled_cutoff_utc: datetime | None = None,
        late_deadline_utc: datetime | None = None,
        outcome_available_utc: datetime | None = None,
    ) -> None:
        now_iso = _utc_iso(now_utc)
        sched_iso = _utc_iso(scheduled_cutoff_utc) if scheduled_cutoff_utc else None
        dl_iso = _utc_iso(late_deadline_utc) if late_deadline_utc else None
        out_iso = _utc_iso(outcome_available_utc) if outcome_available_utc else None
        clean_err = redact_diagnostic(last_error) if last_error else None

        def _tx(conn: sqlite3.Connection) -> None:
            conn.execute(
                f"""
                INSERT INTO {LEASES_TABLE} (
                    experiment_id, canonical_ipo_id, market_segment, requested_stage,
                    scheduled_cutoff_utc, late_deadline_utc, outcome_available_utc,
                    status, lease_owner, lease_acquired_utc, lease_expires_utc,
                    attempt_count, prediction_id, last_error, updated_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, NULL, 1, ?, ?, ?)
                ON CONFLICT(experiment_id, canonical_ipo_id, market_segment, requested_stage) DO UPDATE SET
                    scheduled_cutoff_utc=COALESCE(excluded.scheduled_cutoff_utc, {LEASES_TABLE}.scheduled_cutoff_utc),
                    late_deadline_utc=COALESCE(excluded.late_deadline_utc, {LEASES_TABLE}.late_deadline_utc),
                    outcome_available_utc=COALESCE(excluded.outcome_available_utc, {LEASES_TABLE}.outcome_available_utc),
                    status=excluded.status,
                    lease_owner=NULL,
                    lease_expires_utc=NULL,
                    prediction_id=COALESCE(excluded.prediction_id, {LEASES_TABLE}.prediction_id),
                    last_error=excluded.last_error,
                    updated_at_utc=excluded.updated_at_utc
                """,
                (
                    experiment_id, canonical_ipo_id, market_segment, requested_stage,
                    sched_iso, dl_iso, out_iso, status, prediction_id, clean_err, now_iso,
                ),
            )

        self._run_write_tx(_tx)

    def release_window_lease(
        self,
        *,
        experiment_id: str,
        canonical_ipo_id: str,
        market_segment: str,
        requested_stage: str,
        now_utc: datetime,
        last_error: str | None = None,
    ) -> None:
        self.complete_window_lease(
            experiment_id=experiment_id,
            canonical_ipo_id=canonical_ipo_id,
            market_segment=market_segment,
            requested_stage=requested_stage,
            status="pending",
            now_utc=now_utc,
            last_error=last_error,
        )

    def list_leases(self, *, experiment_id: str | None = None) -> list[dict[str, Any]]:
        where = "WHERE experiment_id = ?" if experiment_id is not None else ""
        params = (str(experiment_id),) if experiment_id is not None else ()
        with closing(self._connect()) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                f"SELECT * FROM {LEASES_TABLE} {where} ORDER BY updated_at_utc ASC",
                params,
            ).fetchall()
        return [redact_mapping(dict(r)) for r in rows]

    def load_telemetry(self) -> OperationalTelemetry:
        with closing(self._connect()) as conn:
            row = conn.execute(f"SELECT payload_json FROM {TELEMETRY_STATE_TABLE} WHERE id = 1").fetchone()
        if row is None:
            return OperationalTelemetry()
        return OperationalTelemetry.from_dict(json.loads(str(row[0])))

    def save_telemetry(self, telemetry: OperationalTelemetry, *, now_utc: datetime) -> None:
        now_iso = _utc_iso(now_utc)
        telemetry.database_lock_retries = max(telemetry.database_lock_retries, self.lock_retries_observed)
        telemetry.database_lock_failures = max(telemetry.database_lock_failures, self.lock_failures_observed)
        payload = {
            **telemetry.to_dict(),
            "_gen_latencies": telemetry.forecast_generation_latency_ms[-200:],
            "_com_latencies": telemetry.forecast_commit_latency_ms[-200:],
        }
        p_json = json.dumps(redact_mapping(payload), sort_keys=True, default=str)

        def _tx(conn: sqlite3.Connection) -> None:
            conn.execute(
                f"""
                INSERT INTO {TELEMETRY_STATE_TABLE} (id, payload_json, updated_at_utc)
                VALUES (1, ?, ?)
                ON CONFLICT(id) DO UPDATE SET payload_json=excluded.payload_json, updated_at_utc=excluded.updated_at_utc
                """,
                (p_json, now_iso),
            )

        self._run_write_tx(_tx)

    def record_telemetry_event(self, event_type: str, details: Mapping[str, Any], *, now_utc: datetime) -> None:
        now_iso = _utc_iso(now_utc)
        d_json = json.dumps(redact_mapping(dict(details)), sort_keys=True, default=str)

        def _tx(conn: sqlite3.Connection) -> None:
            conn.execute(
                f"INSERT INTO {TELEMETRY_EVENTS_TABLE} (event_time_utc, event_type, details_json) VALUES (?, ?, ?)",
                (now_iso, str(event_type), d_json),
            )

        self._run_write_tx(_tx)

    @staticmethod
    def inspect_readonly(db_path: Path | str | None = None) -> dict[str, Any]:
        """Read-only inspection of scheduler state DB (never creates or modifies DB)."""
        path = Path(db_path or config.SCHEDULER_DB)
        if not path.exists():
            return redact_mapping({
                "exists": False,
                "schema_version": 0,
                "leases_by_status": {},
                "tracked_ipos": 0,
                "telemetry": OperationalTelemetry().to_dict(),
                "recent_events": [],
            })
        try:
            with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True)) as conn:
                conn.row_factory = sqlite3.Row
                integrity = conn.execute("PRAGMA integrity_check").fetchone()[0]
                meta_rows = {
                    r["key"]: r["value"]
                    for r in conn.execute(f"SELECT key, value FROM {META_TABLE}").fetchall()
                } if conn.execute(f"SELECT 1 FROM sqlite_master WHERE type='table' AND name='{META_TABLE}'").fetchone() else {}
                leases = [dict(r) for r in conn.execute(f"SELECT status, COUNT(*) AS cnt FROM {LEASES_TABLE} GROUP BY status").fetchall()]
                tracked = conn.execute(f"SELECT COUNT(*) FROM {SCHEDULES_TABLE}").fetchone()[0]
                tel_row = conn.execute(f"SELECT payload_json FROM {TELEMETRY_STATE_TABLE} WHERE id = 1").fetchone()
                telemetry = OperationalTelemetry.from_dict(json.loads(str(tel_row[0]))) if tel_row else OperationalTelemetry()
                events = [
                    {"event_time_utc": r["event_time_utc"], "event_type": r["event_type"], "details": json.loads(str(r["details_json"]))}
                    for r in conn.execute(f"SELECT event_time_utc, event_type, details_json FROM {TELEMETRY_EVENTS_TABLE} ORDER BY event_id DESC LIMIT 20").fetchall()
                ]
                has_soak = bool(
                    conn.execute(
                        f"SELECT 1 FROM sqlite_master WHERE type='table' AND name='{SOAK_RUNS_TABLE}'"
                    ).fetchone()
                )
                soak_count = 0
                latest_soak: dict[str, Any] | None = None
                if has_soak:
                    soak_count = int(conn.execute(f"SELECT COUNT(*) FROM {SOAK_RUNS_TABLE}").fetchone()[0])
                    srow = conn.execute(
                        f"""
                        SELECT soak_id, experiment_id, status, clock_provenance, started_at_utc, stopped_at_utc, last_heartbeat_utc
                        FROM {SOAK_RUNS_TABLE}
                        ORDER BY started_at_utc DESC LIMIT 1
                        """
                    ).fetchone()
                    if srow is not None:
                        latest_soak = dict(srow)
        except sqlite3.Error as exc:
            return redact_mapping({
                "exists": True,
                "integrity_ok": False,
                "schema_version": 0,
                "leases_by_status": {},
                "tracked_ipos": 0,
                "soak_runs_count": 0,
                "latest_soak": None,
                "telemetry": OperationalTelemetry().to_dict(),
                "recent_events": [],
                "errors": [redact_diagnostic(f"sqlite_error: {type(exc).__name__}: {exc}")],
            })
        return redact_mapping({
            "exists": True,
            "integrity_ok": integrity == "ok",
            "schema_version": int(meta_rows.get("schema_version", 0)),
            "leases_by_status": {str(r["status"]): int(r["cnt"]) for r in leases},
            "tracked_ipos": int(tracked),
            "soak_runs_count": soak_count,
            "latest_soak": latest_soak,
            "telemetry": telemetry.to_dict(),
            "recent_events": events,
            "errors": [],
        })


class ShadowScheduler:
    """Deterministic stage-cutoff trigger engine with crash recovery and exactly-once forecast commits."""

    def __init__(
        self,
        *,
        ledger_store: FL.ProspectiveLedgerStore,
        scheduler_store: SchedulerStateStore,
        collection: CL.CollectionOrchestrator | None = None,
        bundle_dir: Path | None = None,
        bundle: RB7.ResearchCandidateBundle | None = None,
        history_df: pd.DataFrame | None = None,
        indices_df: pd.DataFrame | None = None,
        calendar: MS.MarketCalendar | None = None,
        clock: Callable[[], datetime] | None = None,
        stale_sub_hours: float = RB7.DEFAULT_STALE_SUBSCRIPTION_HOURS,
        lease_ttl_seconds: float = 30.0,
        worker_id: str | None = None,
    ) -> None:
        self.ledger_store = ledger_store
        self.scheduler_store = scheduler_store
        self.collection = collection
        self.bundle_dir = Path(bundle_dir) if bundle_dir is not None else None
        self._explicit_bundle = bundle
        self.history_df = history_df
        self.indices_df = indices_df
        if calendar is not None:
            self.calendar = calendar
        else:
            db_parent = Path(ledger_store.db_path).resolve().parent
            cfg_dir_res = Path(config.CONFIG_DIR).resolve()
            self.calendar = MS.load_market_calendar(
                config_dir=db_parent if db_parent != cfg_dir_res else None
            )
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self.stale_sub_hours = float(stale_sub_hours)
        self.lease_ttl_seconds = float(lease_ttl_seconds)
        self.worker_id = worker_id or f"worker-{os.getpid()}-{uuid.uuid4().hex[:8]}"

    def _now_utc(self, explicit_now: datetime | None = None) -> datetime:
        if explicit_now is not None:
            return cutoffs.normalize_utc(explicit_now)
        return cutoffs.normalize_utc(self._clock())

    def _state_db_path(self) -> Path:
        if self.collection is not None and self.collection.cfg.state_db is not None:
            return Path(self.collection.cfg.state_db)
        return Path(config.STATE_DB)

    def _load_bundle_checked(self, exp: PR.ProspectiveExperiment) -> tuple[RB7.ResearchCandidateBundle | None, str | None]:
        try:
            if self._explicit_bundle is not None:
                bundle = self._explicit_bundle
            elif self.bundle_dir is not None:
                bundle = RB7.load_and_validate_research_bundle(self.bundle_dir)
            else:
                return None, "missing_research_bundle_dir"

            if bundle.bundle_version != exp.bundle_version:
                return None, f"bundle_version_mismatch:{bundle.bundle_version}!={exp.bundle_version}"
            if exp.bundle_sha256 != "unpacked" and (
                not bundle.bundle_hash or bundle.bundle_hash != exp.bundle_sha256
            ):
                return None, "bundle_sha256_mismatch"
            if bundle.feature_schema_version != exp.feature_schema_version:
                return None, "feature_schema_version_mismatch"
            if PR.compute_ordered_feature_schema_hash(bundle.ordered_features_by_stage) != exp.ordered_feature_schema_hash:
                return None, "ordered_feature_schema_hash_mismatch"
            if PR.compute_calibration_config_hash(bundle.decision_policy) != exp.calibration_config_hash:
                return None, "calibration_config_hash_mismatch"
            return bundle, None
        except (RB7.ResearchBundleError, OSError, json.JSONDecodeError) as exc:
            return None, redact_diagnostic(f"{type(exc).__name__}: {exc}")

    def plan(self, ipos: Sequence[LiveIPO] | None = None, *, now_utc: datetime | None = None) -> dict[str, Any]:
        """Read-only schedule & trigger plan without mutating ledger or initiating network requests."""
        now_dt = self._now_utc(now_utc)
        tracked = self.scheduler_store.load_tracked_ipos() if self.scheduler_store.db_path.exists() else {}
        ipo_map: dict[str, tuple[LiveIPO, dict[str, Any] | None]] = {
            cid: (item[0], item[1]) for cid, item in tracked.items()
        }
        for ipo in ipos or ():
            cid = F.canonical_ipo_id(ipo.ipo_id) or str(ipo.ipo_id)
            prev = ipo_map.get(cid, (None, None))[1]
            ipo_map[cid] = (ipo, prev)

        resolutions = [
            MS.resolve_ipo_schedule(ipo, self.calendar, now_utc=now_dt, previous_schedule=prev)
            for ipo, prev in ipo_map.values()
        ]
        should_poll, poll_reason = MS.should_poll_providers(resolutions, self.calendar, now_utc=now_dt)
        return redact_mapping({
            "market_context": MS.evaluate_market_day_context(now_dt, self.calendar),
            "should_poll_providers": should_poll,
            "poll_reason": poll_reason,
            "tracked_count": len(resolutions),
            "schedules": [r.to_dict() for r in resolutions],
        })

    def _paused_during_cutoff(
        self,
        experiment_id: str,
        cutoff_utc: datetime | str | None,
        *,
        cache: dict[str, list[dict[str, Any]]] | None = None,
    ) -> bool:
        """Return True if `cutoff_utc` fell inside an experiment pause interval."""
        if cutoff_utc is None:
            return False
        intervals: list[dict[str, Any]]
        if cache is not None and experiment_id in cache:
            intervals = cache[experiment_id]
        else:
            try:
                intervals = list(self.ledger_store.pause_accountability_summary(experiment_id).get("intervals", []))
            except PR.ExperimentError:
                intervals = []
            if cache is not None:
                cache[experiment_id] = intervals
        if not intervals:
            return False
        c_dt = cutoffs.normalize_utc(cutoff_utc)
        for iv in intervals:
            p_raw = iv.get("paused_at_utc")
            r_raw = iv.get("resumed_at_utc")
            if not p_raw:
                continue
            p_dt = cutoffs.normalize_utc(p_raw)
            r_dt = cutoffs.normalize_utc(r_raw) if r_raw else None
            if c_dt >= p_dt and (r_dt is None or c_dt <= r_dt):
                return True
        return False

    def recover(self, *, now_utc: datetime | None = None) -> dict[str, Any]:
        """Reconcile leases, committed ledger rows, and expired windows after restart or crash."""
        now_dt = self._now_utc(now_utc)
        leases = self.scheduler_store.list_leases()
        reconciled_committed = 0
        reclaimed_expired_leases = 0
        marked_missed = 0
        resumed_pending = 0
        pause_cache: dict[str, list[dict[str, Any]]] = {}

        exps = {e.experiment_id: e for e in self.ledger_store.list_experiments()}
        for row in leases:
            eid = row["experiment_id"]
            cid = row["canonical_ipo_id"]
            seg = row["market_segment"]
            stg = row["requested_stage"]
            st = row["status"]
            if st in ("committed", "missed", "abstained", "cancelled", "withdrawn"):
                continue

            existing = self.ledger_store.get_forecast(
                experiment_id=eid,
                canonical_ipo_id=cid,
                market_segment=seg,
                requested_stage=stg,
            )
            if existing is not None:
                self.scheduler_store.complete_window_lease(
                    experiment_id=eid,
                    canonical_ipo_id=cid,
                    market_segment=seg,
                    requested_stage=stg,
                    status="committed",
                    now_utc=now_dt,
                    prediction_id=existing.prediction_id,
                )
                reconciled_committed += 1
                continue

            dl_str = row.get("late_deadline_utc")
            out_str = row.get("outcome_available_utc")
            dl_dt = cutoffs.normalize_utc(dl_str) if dl_str else None
            out_dt = cutoffs.normalize_utc(out_str) if out_str else None
            expired = (dl_dt is not None and now_dt > dl_dt) or (out_dt is not None and now_dt >= out_dt)

            if expired:
                exp = exps.get(eid)
                if exp is not None and exp.status == "ACTIVE" and exp.activated_at_utc:
                    t_stat = "post_outcome_backfill" if (out_dt is not None and now_dt >= out_dt) else "late_missed_window"
                    miss_reasons = ["recovered_expired_window_never_backfilled"]
                    if self._paused_during_cutoff(eid, row.get("scheduled_cutoff_utc"), cache=pause_cache):
                        miss_reasons.append("paused_during_prediction_window")
                    self.ledger_store.record_eligibility_event(
                        experiment_id=eid,
                        canonical_ipo_id=cid,
                        company_name=cid,
                        market_segment=seg,
                        requested_stage=stg,
                        eligibility_status="missed_prediction_window",
                        temporal_status=t_stat,
                        scheduled_cutoff_utc=row.get("scheduled_cutoff_utc"),
                        reasons=miss_reasons,
                        recorded_at_utc=now_dt,
                    )
                self.scheduler_store.complete_window_lease(
                    experiment_id=eid,
                    canonical_ipo_id=cid,
                    market_segment=seg,
                    requested_stage=stg,
                    status="missed",
                    now_utc=now_dt,
                    last_error="expired_during_recovery",
                )
                marked_missed += 1
                continue

            if st == "claimed":
                lexp = row.get("lease_expires_utc")
                if lexp is not None and cutoffs.normalize_utc(str(lexp)) <= now_dt:
                    self.scheduler_store.release_window_lease(
                        experiment_id=eid,
                        canonical_ipo_id=cid,
                        market_segment=seg,
                        requested_stage=stg,
                        now_utc=now_dt,
                        last_error="recovered_stale_worker_lease",
                    )
                    reclaimed_expired_leases += 1
                else:
                    resumed_pending += 1
            elif st == "pending":
                resumed_pending += 1

        summary = {
            "recovered_at_utc": now_dt.isoformat(),
            "reconciled_committed": reconciled_committed,
            "reclaimed_expired_leases": reclaimed_expired_leases,
            "marked_missed": marked_missed,
            "resumed_pending": resumed_pending,
        }
        self.scheduler_store.record_telemetry_event("SCHEDULER_RECOVERY", summary, now_utc=now_dt)
        return redact_mapping(summary)

    def _compute_context_detailed(
        self,
        cutoff_utc: datetime,
        *,
        open_date: date | None = None,
        market: str = "IN_MAIN",
        experiment_id: str = "",
        canonical_ipo_id: str = "",
        stage: str = "",
        now_utc: datetime | None = None,
    ) -> tuple[dict[str, float], bool, dict[str, Any]]:
        """Compute offline PIT market context via `data.context.point_in_time_context`.

        Expected data issues (missing `indices_df`, empty history, stale/insufficient history) return
        documented fallback `(vals, True, meta)`. Schema violations and programming errors raise
        `SchedulerInternalError` with a structured redacted diagnostic instead of silently masquerading
        as missing market data.
        """
        recorded_at = _utc_iso(self._now_utc(now_utc))
        if not hasattr(ctx_mod, "point_in_time_context"):
            raise SchedulerInternalError({
                "failure_category": "programming_error",
                "component": "shadow_scheduler.market_context",
                "experiment_id": experiment_id,
                "canonical_ipo_id": canonical_ipo_id,
                "stage": stage,
                "error": "AttributeError: module 'ipo_radar.data.context' has no attribute 'point_in_time_context'",
                "inference_skipped": True,
                "fallback_used": False,
                "recorded_at_utc": recorded_at,
            })

        try:
            res = ctx_mod.point_in_time_context(
                market,
                indices=self.indices_df,
                cutoff_utc=cutoff_utc,
                open_date=open_date,
                holidays=self.calendar.holidays,
                special_trading_days=self.calendar.special_trading_days,
            )
        except (AttributeError, TypeError, NameError, ImportError) as exc:
            raise SchedulerInternalError({
                "failure_category": "programming_error",
                "component": "shadow_scheduler.market_context",
                "experiment_id": experiment_id,
                "canonical_ipo_id": canonical_ipo_id,
                "stage": stage,
                "error": redact_diagnostic(f"{type(exc).__name__}: {exc}"),
                "inference_skipped": True,
                "fallback_used": False,
                "recorded_at_utc": recorded_at,
            }) from exc
        except (ValueError, KeyError) as exc:
            raise SchedulerInternalError({
                "failure_category": "invalid_input_schema",
                "component": "shadow_scheduler.market_context",
                "experiment_id": experiment_id,
                "canonical_ipo_id": canonical_ipo_id,
                "stage": stage,
                "error": redact_diagnostic(f"{type(exc).__name__}: {exc}"),
                "inference_skipped": True,
                "fallback_used": False,
                "recorded_at_utc": recorded_at,
            }) from exc
        except Exception as exc:
            raise SchedulerInternalError({
                "failure_category": "unexpected_internal_error",
                "component": "shadow_scheduler.market_context",
                "experiment_id": experiment_id,
                "canonical_ipo_id": canonical_ipo_id,
                "stage": stage,
                "error": redact_diagnostic(f"{type(exc).__name__}: {exc}"),
                "inference_skipped": True,
                "fallback_used": False,
                "recorded_at_utc": recorded_at,
            }) from exc

        ctx_vals = {
            k: float(res[k])
            for k in ctx_mod.EXTENDED_CONTEXT_COLS
            if res.get(k) is not None and pd.notna(res[k])
        }
        stale = bool(res.get("stale", True))
        detail = {
            "status": str(res.get("status", "unknown")),
            "context_as_of": res.get("context_as_of").isoformat() if res.get("context_as_of") else None,
            "context_notes": list(res.get("context_notes", [])),
            "filter_stats": dict(res.get("filter_stats", {})),
            "filtered_indices": res.get("filtered_indices"),
        }
        return ctx_vals, stale, detail

    def _compute_context(
        self,
        cutoff_utc: datetime,
        *,
        open_date: date | None = None,
        market: str = "IN_MAIN",
    ) -> tuple[dict[str, float], bool]:
        ctx_vals, stale, _ = self._compute_context_detailed(
            cutoff_utc,
            open_date=open_date,
            market=market,
        )
        return ctx_vals, stale

    def _check_observation_sources_post_cutoff(
        self,
        live: LiveIPO,
        cutoff_utc: datetime,
    ) -> tuple[bool, datetime | None]:
        newest_ts: datetime | None = None
        for reading in (live.sub or {}).values():
            if reading is None or reading.value is None:
                continue
            for ts in (reading.source_timestamp, reading.fetched_at):
                if ts is not None and ts.tzinfo is not None:
                    nt = cutoffs.normalize_utc(ts)
                    if nt > cutoff_utc:
                        return True, nt
                    if newest_ts is None or nt > newest_ts:
                        newest_ts = nt
        return False, newest_ts

    def _commit_stale_abstention(
        self,
        *,
        exp: PR.ProspectiveExperiment,
        res: MS.IPOScheduleResolution,
        window: MS.ScheduledStageWindow,
        bundle: RB7.ResearchCandidateBundle,
        now_dt: datetime,
        obs_dt: datetime | None,
        provenance: str,
        warnings: list[str],
        clock: Callable[[], datetime] | None = None,
        enforce_commit_deadline: bool = True,
    ) -> tuple[FL.ProspectiveForecastRecord, bool]:
        assert window.scheduled_cutoff_utc is not None
        gen_dt = cutoffs.normalize_utc(clock()) if clock is not None else now_dt
        pred_iso = _utc_iso(gen_dt)
        eff_stage = "close" if window.stage == "pre_listing" else window.stage
        abstained_pred = RB7.ResearchPrediction(
            ipo_id=res.ipo_id,
            market=res.market_segment,
            requested_stage=window.stage,
            source_stage=eff_stage,
            source_cutoff_utc=window.scheduled_cutoff_utc.isoformat(),
            is_reused_estimate=(window.stage == "pre_listing"),
            point_pred=None,
            point_source="unavailable",
            interval_p10=None,
            interval_p90=None,
            interval_method="unavailable",
            p_positive=None,
            prob_source="unavailable",
            fallback_reasons=["stale_subscription_observations"],
            missing_inputs=["subscription_stale"],
            warnings=list(dict.fromkeys(["stale_subscription_observations", *warnings])),
            decision_status={"point": "unavailable", "interval": "unavailable", "probability": "unavailable"},
            bundle_version=bundle.bundle_version,
            latency_ms=0.0,
            predicted_at_utc=pred_iso,
            feature_input_hash=f"stale_{res.canonical_ipo_id}_{window.stage}",
            bundle_hash=bundle.bundle_hash,
            baseline_pred=None,
            baseline_id="unavailable",
            baseline_history_hash=None,
        )
        return self.ledger_store.record_shadow_prediction(
            experiment_id=exp.experiment_id,
            prediction=abstained_pred,
            company_name=res.company_name,
            open_date=res.open_date,
            close_date=res.close_date,
            listing_date=res.listing_date,
            scheduled_cutoff_utc=window.scheduled_cutoff_utc,
            observation_available_utc=obs_dt,
            timestamp_provenance=provenance,
            source_fingerprint=bundle.source_fingerprint,
            ordered_feature_schema_hash=PR.compute_ordered_feature_schema_hash(bundle.ordered_features_by_stage),
            feature_schema_version=bundle.feature_schema_version,
            calibration_config_hash=PR.compute_calibration_config_hash(bundle.decision_policy),
            baseline_policy_version=PR.BASELINE_POLICY_VERSION,
            fallback_policy_version=PR.FALLBACK_POLICY_VERSION,
            data_source_provenance="snapshot_replay",
            committed_at_utc=None if clock is not None else gen_dt,
            clock=clock,
            enforce_commit_deadline=enforce_commit_deadline,
        )

    def run_cycle(
        self,
        *,
        experiment_ids: Sequence[str] | None = None,
        seed_ipos: Sequence[LiveIPO] = (),
        force_poll: bool = False,
        now_utc: datetime | None = None,
    ) -> dict[str, Any]:
        """Execute one full collection + cutoff trigger + shadow inference + telemetry cycle."""
        t_cycle0 = time.monotonic()
        cycle_started_dt = self._now_utc(now_utc)
        telemetry = self.scheduler_store.load_telemetry()
        telemetry.scheduler_heartbeat_utc = _utc_iso(cycle_started_dt)
        lock_retries_before = self.scheduler_store.lock_retries_observed + self.ledger_store.lock_retries_observed
        lock_failures_before = self.scheduler_store.lock_failures_observed + self.ledger_store.lock_failures_observed

        # 1. Recover any expired/crashed leases before triggering new work
        recovery_res = self.recover(now_utc=now_utc)

        # 2. Load previously tracked schedules + resolve initial candidates
        tracked = self.scheduler_store.load_tracked_ipos()
        base_map: dict[str, tuple[LiveIPO, dict[str, Any] | None]] = {
            cid: (item[0], item[1]) for cid, item in tracked.items()
        }
        for s_ipo in seed_ipos:
            cid = F.canonical_ipo_id(s_ipo.ipo_id) or str(s_ipo.ipo_id)
            prev = base_map.get(cid, (None, None))[1]
            base_map[cid] = (s_ipo, prev)

        pre_resolutions = [
            MS.resolve_ipo_schedule(ipo, self.calendar, now_utc=cycle_started_dt, previous_schedule=prev)
            for ipo, prev in base_map.values()
        ]

        # 3. Run collection orchestrator if configured
        collection_res: CL.CollectionCycleResult | None = None
        provider_req_starts: list[str] = []
        provider_resp_completes: list[str] = []
        t_col0 = time.monotonic()
        if self.collection is not None:
            collection_res = self.collection.collect(
                tracked_resolutions=pre_resolutions,
                force=force_poll,
                coalesce_key=f"sched:{cycle_started_dt.strftime('%Y%m%dT%H%M%S')}",
            )
            if not collection_res.skipped:
                if collection_res.ok:
                    telemetry.last_successful_collection_utc = collection_res.collected_at_utc
                if collection_res.failures:
                    telemetry.last_provider_failure = redact_diagnostic(
                        "; ".join(f"{k}: {v}" for k, v in sorted(collection_res.failures.items()))
                    )
                telemetry.accepted_observations += collection_res.accepted_observations
                telemetry.rejected_observations += collection_res.rejected_observations
                for pname, pmet in collection_res.provider_metrics.items():
                    telemetry.provider_response_latency_ms[pname] = pmet.get("latency_ms")
                    if pmet.get("request_started_at_utc"):
                        provider_req_starts.append(str(pmet["request_started_at_utc"]))
                    if pmet.get("response_completed_at_utc"):
                        provider_resp_completes.append(str(pmet["response_completed_at_utc"]))
                post_col_fresh_dt = self._now_utc(now_utc)
                telemetry.data_freshness = {
                    pname: self.collection.health[pname].freshness_age_seconds(post_col_fresh_dt)
                    for pname in self.collection.health
                }
                for c_ipo in collection_res.ipos:
                    cid = F.canonical_ipo_id(c_ipo.ipo_id) or str(c_ipo.ipo_id)
                    prev = base_map.get(cid, (None, None))[1]
                    base_map[cid] = (c_ipo, prev)
        collection_ms = round((time.monotonic() - t_col0) * 1000.0, 3)

        # 4. Resolve & persist updated schedules at actual post-collection time
        post_collect_dt = self._now_utc(now_utc)
        resolutions: list[MS.IPOScheduleResolution] = []
        ipo_by_cid: dict[str, LiveIPO] = {}
        for cid, (ipo, prev) in sorted(base_map.items()):
            res = MS.resolve_ipo_schedule(ipo, self.calendar, now_utc=post_collect_dt, previous_schedule=prev)
            self.scheduler_store.upsert_schedule(ipo, res, now_utc=post_collect_dt)
            resolutions.append(res)
            ipo_by_cid[cid] = ipo

        # 5. Inspect target experiments
        all_exps = self.ledger_store.list_experiments()
        if experiment_ids is not None:
            target_set = set(experiment_ids)
            target_exps = [e for e in all_exps if e.experiment_id in target_set]
        else:
            target_exps = all_exps

        telemetry.current_experiment_status = {e.experiment_id: e.status for e in all_exps}

        cycle_actions: list[dict[str, Any]] = []
        internal_diagnostics: list[dict[str, Any]] = []
        state_db = self._state_db_path()
        complete_outage = bool(collection_res is not None and not collection_res.skipped and collection_res.outage_type == "complete")
        pause_cache: dict[str, list[dict[str, Any]]] = {}

        for exp in target_exps:
            if exp.status != "ACTIVE" or not exp.activated_at_utc:
                cycle_actions.append({
                    "experiment_id": exp.experiment_id,
                    "action": "skipped_inactive_experiment",
                    "status": exp.status,
                })
                continue

            act_dt = cutoffs.normalize_utc(exp.activated_at_utc)
            exp_check_dt = self._now_utc(now_utc)
            if exp_check_dt < act_dt:
                cycle_actions.append({
                    "experiment_id": exp.experiment_id,
                    "action": "skipped_pre_activation_clock",
                    "status": exp.status,
                })
                continue

            for res in resolutions:
                ipo = ipo_by_cid[res.canonical_ipo_id]
                # Withdrawn / cancelled issues never trigger forecasts
                if res.schedule_status in ("withdrawn", "cancelled"):
                    wd_dt = self._now_utc(now_utc)
                    for st in cutoffs.CUTOFF_STAGES:
                        self.scheduler_store.complete_window_lease(
                            experiment_id=exp.experiment_id,
                            canonical_ipo_id=res.canonical_ipo_id,
                            market_segment=res.market_segment,
                            requested_stage=st,
                            status=res.schedule_status,
                            now_utc=wd_dt,
                        )
                    continue

                # Missing or conflicting schedules preserve denominator once
                if res.schedule_status in ("unavailable", "uncertain"):
                    miss_sched_dt = self._now_utc(now_utc)
                    elig_st = "missing_schedule" if res.schedule_status == "unavailable" else "invalid_data"
                    recorded = self.ledger_store.record_eligibility_event(
                        experiment_id=exp.experiment_id,
                        canonical_ipo_id=res.canonical_ipo_id,
                        company_name=res.company_name,
                        market_segment=res.market_segment,
                        requested_stage="close",
                        eligibility_status=elig_st,
                        temporal_status="missing_mandatory_schedule",
                        reasons=res.reasons,
                        recorded_at_utc=miss_sched_dt,
                    )
                    if recorded:
                        telemetry.abstentions += 1
                    continue

                for stage in cutoffs.CUTOFF_STAGES:
                    win = res.windows[stage]
                    if win.window_state in ("pending", "skipped"):
                        continue

                    if win.window_state == "expired_missed":
                        if win.scheduled_cutoff_utc is not None and win.scheduled_cutoff_utc < act_dt:
                            continue  # Window occurred before experiment activation
                        exp_now_dt = self._now_utc(now_utc)
                        existing = self.ledger_store.get_forecast(
                            experiment_id=exp.experiment_id,
                            canonical_ipo_id=res.canonical_ipo_id,
                            market_segment=res.market_segment,
                            requested_stage=stage,
                        )
                        if existing is not None:
                            self.scheduler_store.complete_window_lease(
                                experiment_id=exp.experiment_id,
                                canonical_ipo_id=res.canonical_ipo_id,
                                market_segment=res.market_segment,
                                requested_stage=stage,
                                status="committed",
                                now_utc=exp_now_dt,
                                prediction_id=existing.prediction_id,
                            )
                            continue
                        t_stat = (
                            "post_outcome_backfill"
                            if (win.outcome_available_utc is not None and exp_now_dt >= win.outcome_available_utc)
                            else "late_missed_window"
                        )
                        miss_reasons = ["missed_prediction_window_past_tolerance"]
                        if self._paused_during_cutoff(exp.experiment_id, win.scheduled_cutoff_utc, cache=pause_cache):
                            miss_reasons.append("paused_during_prediction_window")
                        rec_miss = self.ledger_store.record_eligibility_event(
                            experiment_id=exp.experiment_id,
                            canonical_ipo_id=res.canonical_ipo_id,
                            company_name=res.company_name,
                            market_segment=res.market_segment,
                            requested_stage=stage,
                            eligibility_status="missed_prediction_window",
                            temporal_status=t_stat,
                            scheduled_cutoff_utc=win.scheduled_cutoff_utc.isoformat() if win.scheduled_cutoff_utc else None,
                            reasons=miss_reasons,
                            recorded_at_utc=exp_now_dt,
                        )
                        self.scheduler_store.complete_window_lease(
                            experiment_id=exp.experiment_id,
                            canonical_ipo_id=res.canonical_ipo_id,
                            market_segment=res.market_segment,
                            requested_stage=stage,
                            status="missed",
                            now_utc=exp_now_dt,
                            scheduled_cutoff_utc=win.scheduled_cutoff_utc,
                            late_deadline_utc=win.late_deadline_utc,
                            outcome_available_utc=win.outcome_available_utc,
                        )
                        if rec_miss:
                            telemetry.missed_windows += 1
                            cycle_actions.append({
                                "experiment_id": exp.experiment_id,
                                "canonical_ipo_id": res.canonical_ipo_id,
                                "stage": stage,
                                "action": "missed_window_recorded",
                            })
                        continue

                    if win.window_state != "due" or win.scheduled_cutoff_utc is None:
                        continue

                    # Acquire crash-recoverable lease
                    lease_now_dt = self._now_utc(now_utc)
                    lease_status, lease_meta = self.scheduler_store.acquire_window_lease(
                        experiment_id=exp.experiment_id,
                        canonical_ipo_id=res.canonical_ipo_id,
                        market_segment=res.market_segment,
                        requested_stage=stage,
                        scheduled_cutoff_utc=win.scheduled_cutoff_utc,
                        late_deadline_utc=win.late_deadline_utc,
                        outcome_available_utc=win.outcome_available_utc,
                        worker_id=self.worker_id,
                        now_utc=lease_now_dt,
                        lease_ttl_seconds=self.lease_ttl_seconds,
                    )
                    if lease_status in ("already_committed", "already_missed", "already_abstained"):
                        telemetry.duplicate_trigger_count += 1
                        cycle_actions.append({
                            "experiment_id": exp.experiment_id,
                            "canonical_ipo_id": res.canonical_ipo_id,
                            "stage": stage,
                            "action": f"duplicate_ignored:{lease_status}",
                        })
                        continue
                    if lease_status == "lease_held":
                        cycle_actions.append({
                            "experiment_id": exp.experiment_id,
                            "canonical_ipo_id": res.canonical_ipo_id,
                            "stage": stage,
                            "action": "skipped_lease_held",
                        })
                        continue

                    # Double check authoritative ledger before computing
                    existing = self.ledger_store.get_forecast(
                        experiment_id=exp.experiment_id,
                        canonical_ipo_id=res.canonical_ipo_id,
                        market_segment=res.market_segment,
                        requested_stage=stage,
                    )
                    if existing is not None:
                        dup_now_dt = self._now_utc(now_utc)
                        telemetry.duplicate_trigger_count += 1
                        self.scheduler_store.complete_window_lease(
                            experiment_id=exp.experiment_id,
                            canonical_ipo_id=res.canonical_ipo_id,
                            market_segment=res.market_segment,
                            requested_stage=stage,
                            status="committed",
                            now_utc=dup_now_dt,
                            prediction_id=existing.prediction_id,
                        )
                        continue

                    try:
                        t_stage0 = time.monotonic()
                        # Load & verify bundle
                        bundle, bundle_err = self._load_bundle_checked(exp)
                        if bundle is None:
                            bun_now_dt = self._now_utc(now_utc)
                            rec_inc = self.ledger_store.record_eligibility_event(
                                experiment_id=exp.experiment_id,
                                canonical_ipo_id=res.canonical_ipo_id,
                                company_name=res.company_name,
                                market_segment=res.market_segment,
                                requested_stage=stage,
                                eligibility_status="incompatible_bundle",
                                scheduled_cutoff_utc=win.scheduled_cutoff_utc.isoformat(),
                                reasons=[bundle_err or "incompatible_bundle"],
                                recorded_at_utc=bun_now_dt,
                            )
                            self.scheduler_store.complete_window_lease(
                                experiment_id=exp.experiment_id,
                                canonical_ipo_id=res.canonical_ipo_id,
                                market_segment=res.market_segment,
                                requested_stage=stage,
                                status="abstained",
                                now_utc=bun_now_dt,
                                last_error=bundle_err,
                            )
                            if rec_inc:
                                telemetry.abstentions += 1
                            cycle_actions.append({
                                "experiment_id": exp.experiment_id,
                                "canonical_ipo_id": res.canonical_ipo_id,
                                "stage": stage,
                                "action": "incompatible_bundle_abstained",
                                "reason": bundle_err,
                            })
                            continue

                        # Retrieve eligible observations strictly <= scheduled_cutoff_utc
                        events = snapshots.read_events(
                            ipo_ids=[ipo.ipo_id],
                            as_of=win.scheduled_cutoff_utc,
                            db_path=state_db,
                        )
                        replayed_live, replay_q = cutoffs.replay_snapshots_as_of(
                            events,
                            ipo_id=ipo.ipo_id,
                            market=ipo.market,
                            company=ipo.company,
                            as_of_utc=win.scheduled_cutoff_utc,
                            symbol=ipo.symbol,
                            exchange=ipo.exchange,
                            open_date=ipo.open_date,
                            close_date=ipo.close_date,
                            allotment_date=ipo.allotment_date,
                            listing_date=ipo.listing_date,
                            price_low=ipo.price_low,
                            price_high=ipo.price_high,
                            issue_price=ipo.issue_price,
                            lot_size=ipo.lot_size,
                            issue_size_m=ipo.issue_size_m,
                            fresh_issue_pct=ipo.fresh_issue_pct,
                            holidays=self.calendar.holidays,
                            stale_after_hours=self.stale_sub_hours,
                        )
                        if ipo.warnings:
                            replayed_live.warnings.extend(w for w in ipo.warnings if w not in replayed_live.warnings)

                        post_cut_src, bad_ts = self._check_observation_sources_post_cutoff(
                            replayed_live,
                            win.scheduled_cutoff_utc,
                        )
                        if post_cut_src:
                            pc_now_dt = self._now_utc(now_utc)
                            self.ledger_store.record_eligibility_event(
                                experiment_id=exp.experiment_id,
                                canonical_ipo_id=res.canonical_ipo_id,
                                company_name=res.company_name,
                                market_segment=res.market_segment,
                                requested_stage=stage,
                                eligibility_status="ineligible_historical_observation",
                                temporal_status="post_cutoff_observation",
                                scheduled_cutoff_utc=win.scheduled_cutoff_utc.isoformat(),
                                reasons=[f"post_cutoff_source_timestamp:{bad_ts.isoformat() if bad_ts else ''}"],
                                recorded_at_utc=pc_now_dt,
                            )
                            self.scheduler_store.complete_window_lease(
                                experiment_id=exp.experiment_id,
                                canonical_ipo_id=res.canonical_ipo_id,
                                market_segment=res.market_segment,
                                requested_stage=stage,
                                status="abstained",
                                now_utc=pc_now_dt,
                                last_error="post_cutoff_observation",
                            )
                            telemetry.abstentions += 1
                            continue

                        # Handle complete provider outage when zero observations exist for bidding stages
                        if complete_outage and replay_q.obs_count == 0 and stage in ("day1", "day2", "close"):
                            out_now_dt = self._now_utc(now_utc)
                            rec_out = self.ledger_store.record_eligibility_event(
                                experiment_id=exp.experiment_id,
                                canonical_ipo_id=res.canonical_ipo_id,
                                company_name=res.company_name,
                                market_segment=res.market_segment,
                                requested_stage=stage,
                                eligibility_status="source_outage",
                                scheduled_cutoff_utc=win.scheduled_cutoff_utc.isoformat(),
                                reasons=["complete_provider_outage_no_observations"],
                                recorded_at_utc=out_now_dt,
                            )
                            self.scheduler_store.complete_window_lease(
                                experiment_id=exp.experiment_id,
                                canonical_ipo_id=res.canonical_ipo_id,
                                market_segment=res.market_segment,
                                requested_stage=stage,
                                status="abstained",
                                now_utc=out_now_dt,
                                last_error="source_outage",
                            )
                            if rec_out:
                                telemetry.abstentions += 1
                            cycle_actions.append({
                                "experiment_id": exp.experiment_id,
                                "canonical_ipo_id": res.canonical_ipo_id,
                                "stage": stage,
                                "action": "source_outage_abstained",
                            })
                            continue

                        # Stale-data abstention
                        if replay_q.is_stale is True and stage in ("day1", "day2", "close"):
                            stale_now_dt = self._now_utc(now_utc)
                            stale_clock = None if now_utc is not None else self._clock
                            t_c0 = time.perf_counter()
                            rec, created = self._commit_stale_abstention(
                                exp=exp,
                                res=res,
                                window=win,
                                bundle=bundle,
                                now_dt=stale_now_dt,
                                obs_dt=replay_q.newest_observed_utc,
                                provenance=replay_q.provenance,
                                warnings=replayed_live.warnings,
                                clock=stale_clock,
                                enforce_commit_deadline=True,
                            )
                            commit_ms = round((time.perf_counter() - t_c0) * 1000.0, 3)
                            telemetry.forecast_commit_latency_ms.append(commit_ms)
                            if created:
                                telemetry.scheduled_prediction_count += 1
                                telemetry.abstentions += 1
                            else:
                                telemetry.duplicate_trigger_count += 1
                            stale_done_dt = self._now_utc(now_utc)
                            self.scheduler_store.complete_window_lease(
                                experiment_id=exp.experiment_id,
                                canonical_ipo_id=res.canonical_ipo_id,
                                market_segment=res.market_segment,
                                requested_stage=stage,
                                status="abstained" if rec.eligibility_status != "missed_prediction_window" else "missed",
                                now_utc=stale_done_dt,
                                prediction_id=rec.prediction_id,
                                last_error="stale_subscription_observations",
                            )
                            cycle_actions.append({
                                "experiment_id": exp.experiment_id,
                                "canonical_ipo_id": res.canonical_ipo_id,
                                "stage": stage,
                                "action": "stale_data_abstained",
                                "prediction_id": rec.prediction_id,
                            })
                            continue

                        # Compute shared PIT market context & execute frozen research candidate
                        pre_ctx_dt = self._now_utc(now_utc)
                        ctx_vals, stale_ctx, ctx_detail = self._compute_context_detailed(
                            win.scheduled_cutoff_utc,
                            open_date=ipo.open_date,
                            market=res.market_segment,
                            experiment_id=exp.experiment_id,
                            canonical_ipo_id=res.canonical_ipo_id,
                            stage=stage,
                            now_utc=pre_ctx_dt,
                        )
                        filtered_indices = None if stale_ctx else ctx_detail.get("filtered_indices")
                        closing_adapter = ExperimentClosingStoreAdapter(
                            self.ledger_store,
                            experiment_id=exp.experiment_id,
                            market_segment=res.market_segment,
                        )
                        dyn_clock = None if now_utc is not None else self._clock
                        t_gen0 = time.perf_counter()
                        pred = RB7.predict_with_research_bundle(
                            bundle,
                            replayed_live,
                            requested_stage=stage,
                            context=ctx_vals,
                            history=self.history_df,
                            indices=filtered_indices,
                            stale_context=stale_ctx,
                            stale_subscription=False,
                            stale_sub_hours=self.stale_sub_hours,
                            closing_store=closing_adapter,
                            persist_close_record=False,
                            prediction_time_utc=now_utc,
                            clock=dyn_clock,
                        )
                        gen_ms = round((time.perf_counter() - t_gen0) * 1000.0, 3)
                        telemetry.forecast_generation_latency_ms.append(gen_ms)

                        feat_done_iso = pred.feature_generated_at_utc or _utc_iso(self._now_utc(now_utc))
                        forecast_gen_iso = pred.predicted_at_utc

                        pre_commit_timestamps = {
                            "cycle_started_at_utc": cycle_started_dt.isoformat(),
                            "provider_request_started_at_utc": min(provider_req_starts) if provider_req_starts else None,
                            "provider_response_completed_at_utc": max(provider_resp_completes) if provider_resp_completes else (
                                collection_res.collection_completed_at_utc if collection_res and not collection_res.skipped else None
                            ),
                            "observation_available_utc": replay_q.newest_observed_utc.isoformat() if replay_q.newest_observed_utc else None,
                            "feature_generation_completed_at_utc": feat_done_iso,
                            "forecast_generated_at_utc": forecast_gen_iso,
                            "persistence_timing_semantics": (
                                "committed_at_utc captured inside SQLite BEGIN IMMEDIATE right before INSERT; "
                                "operation_completed_at_utc recorded strictly post-COMMIT in scheduler telemetry"
                            ),
                        }

                        # Commit atomically to immutable prospective ledger; re-evaluate eligibility & capture commit ts inside _tx
                        t_com0 = time.perf_counter()
                        rec, created = self.ledger_store.record_shadow_prediction(
                            experiment_id=exp.experiment_id,
                            prediction=pred,
                            company_name=res.company_name,
                            open_date=res.open_date,
                            close_date=res.close_date,
                            listing_date=res.listing_date,
                            scheduled_cutoff_utc=win.scheduled_cutoff_utc,
                            observation_available_utc=replay_q.newest_observed_utc,
                            timestamp_provenance=replay_q.provenance,
                            source_fingerprint=bundle.source_fingerprint,
                            ordered_feature_schema_hash=PR.compute_ordered_feature_schema_hash(
                                bundle.ordered_features_by_stage
                            ),
                            feature_schema_version=bundle.feature_schema_version,
                            calibration_config_hash=PR.compute_calibration_config_hash(bundle.decision_policy),
                            baseline_policy_version=PR.BASELINE_POLICY_VERSION,
                            fallback_policy_version=PR.FALLBACK_POLICY_VERSION,
                            data_source_provenance="snapshot_replay",
                            data_freshness={
                                "market_context_stale_or_missing": stale_ctx,
                                "market_context_status": ctx_detail.get("status"),
                                "market_context_as_of": ctx_detail.get("context_as_of"),
                                "market_context_notes": list(ctx_detail.get("context_notes", [])),
                                "stale_subscription": bool(replay_q.is_stale),
                                "source_age_hours": replay_q.source_age_hours,
                                "obs_count": replay_q.obs_count,
                                "timestamp_provenance": replay_q.provenance,
                                "live_warnings": list(replayed_live.warnings),
                                "execution_timestamps": pre_commit_timestamps,
                            },
                            committed_at_utc=now_utc,
                            clock=dyn_clock,
                            enforce_commit_deadline=True,
                        )
                        op_completed_dt = self._now_utc(now_utc)
                        commit_ms = round((time.perf_counter() - t_com0) * 1000.0, 3)
                        op_total_ms = round((time.monotonic() - t_stage0) * 1000.0, 3)
                        telemetry.forecast_commit_latency_ms.append(commit_ms)

                        full_timestamps = {
                            **pre_commit_timestamps,
                            "ledger_persistence_write_attempted_at_utc": rec.committed_at_utc,
                            "operation_completed_at_utc": op_completed_dt.isoformat(),
                            "monotonic_durations_ms": {
                                "collection_ms": collection_ms,
                                "feature_generation_ms": pred.feature_generation_latency_ms,
                                "inference_ms": gen_ms,
                                "ledger_commit_ms": commit_ms,
                                "stage_operation_total_ms": op_total_ms,
                            },
                        }
                        telemetry.last_execution_timestamps = full_timestamps

                        if created:
                            telemetry.scheduled_prediction_count += 1
                            if rec.eligibility_status == "forecast_generated":
                                telemetry.successful_ml_forecasts += 1
                            elif rec.eligibility_status == "historical_baseline_fallback":
                                telemetry.baseline_fallbacks += 1
                            elif rec.eligibility_status == "missed_prediction_window":
                                telemetry.missed_windows += 1
                            else:
                                telemetry.abstentions += 1
                        else:
                            telemetry.duplicate_trigger_count += 1

                        lease_final = "committed" if rec.eligibility_status != "missed_prediction_window" else "missed"
                        self.scheduler_store.complete_window_lease(
                            experiment_id=exp.experiment_id,
                            canonical_ipo_id=res.canonical_ipo_id,
                            market_segment=res.market_segment,
                            requested_stage=stage,
                            status=lease_final,
                            now_utc=op_completed_dt,
                            prediction_id=rec.prediction_id,
                        )
                        cycle_actions.append({
                            "experiment_id": exp.experiment_id,
                            "canonical_ipo_id": res.canonical_ipo_id,
                            "stage": stage,
                            "action": "committed" if created else "duplicate_authoritative_returned",
                            "eligibility_status": rec.eligibility_status,
                            "temporal_status": rec.temporal_status,
                            "primary_eval_eligible": rec.primary_eval_eligible,
                            "prediction_id": rec.prediction_id,
                            "execution_timestamps": full_timestamps,
                        })
                    except SchedulerInternalError as exc:
                        err_dt = self._now_utc(now_utc)
                        diag = dict(exc.diagnostic)
                        diag.setdefault("experiment_id", exp.experiment_id)
                        diag.setdefault("canonical_ipo_id", res.canonical_ipo_id)
                        diag.setdefault("stage", stage)
                        diag.setdefault("recorded_at_utc", err_dt.isoformat())
                        telemetry.internal_errors_count += 1
                        telemetry.last_internal_error = diag
                        telemetry.diagnostics.append(diag)
                        internal_diagnostics.append(diag)
                        self.scheduler_store.record_telemetry_event("SCHEDULER_INTERNAL_ERROR", diag, now_utc=err_dt)
                        self.scheduler_store.release_window_lease(
                            experiment_id=exp.experiment_id,
                            canonical_ipo_id=res.canonical_ipo_id,
                            market_segment=res.market_segment,
                            requested_stage=stage,
                            now_utc=err_dt,
                            last_error=str(diag.get("error", "")),
                        )
                        cycle_actions.append({
                            "experiment_id": exp.experiment_id,
                            "canonical_ipo_id": res.canonical_ipo_id,
                            "stage": stage,
                            "action": "internal_error_aborted",
                            "diagnostic": diag,
                            "error": diag.get("error"),
                        })
                    except (AttributeError, TypeError, NameError, LookupError, ValueError) as exc:
                        err_dt = self._now_utc(now_utc)
                        cat = "invalid_input_schema" if isinstance(exc, ValueError) else "programming_error"
                        diag = redact_mapping({
                            "failure_category": cat,
                            "component": "shadow_scheduler.inference",
                            "experiment_id": exp.experiment_id,
                            "canonical_ipo_id": res.canonical_ipo_id,
                            "stage": stage,
                            "error": f"{type(exc).__name__}: {exc}",
                            "inference_skipped": True,
                            "fallback_used": False,
                            "recorded_at_utc": err_dt.isoformat(),
                        })
                        telemetry.internal_errors_count += 1
                        telemetry.last_internal_error = diag
                        telemetry.diagnostics.append(diag)
                        internal_diagnostics.append(diag)
                        self.scheduler_store.record_telemetry_event("SCHEDULER_INTERNAL_ERROR", diag, now_utc=err_dt)
                        self.scheduler_store.release_window_lease(
                            experiment_id=exp.experiment_id,
                            canonical_ipo_id=res.canonical_ipo_id,
                            market_segment=res.market_segment,
                            requested_stage=stage,
                            now_utc=err_dt,
                            last_error=str(diag.get("error", "")),
                        )
                        cycle_actions.append({
                            "experiment_id": exp.experiment_id,
                            "canonical_ipo_id": res.canonical_ipo_id,
                            "stage": stage,
                            "action": "internal_error_aborted",
                            "diagnostic": diag,
                            "error": diag.get("error"),
                        })
                    except (PR.ExperimentError, PR.ProtocolMismatchError) as exc:
                        err_dt = self._now_utc(now_utc)
                        diag = redact_mapping({
                            "failure_category": "experiment_lifecycle_or_protocol",
                            "component": "shadow_scheduler.persistence",
                            "experiment_id": exp.experiment_id,
                            "canonical_ipo_id": res.canonical_ipo_id,
                            "stage": stage,
                            "error": f"{type(exc).__name__}: {exc}",
                            "inference_skipped": False,
                            "fallback_used": False,
                            "recorded_at_utc": err_dt.isoformat(),
                        })
                        self.scheduler_store.release_window_lease(
                            experiment_id=exp.experiment_id,
                            canonical_ipo_id=res.canonical_ipo_id,
                            market_segment=res.market_segment,
                            requested_stage=stage,
                            now_utc=err_dt,
                            last_error=str(diag.get("error", "")),
                        )
                        cycle_actions.append({
                            "experiment_id": exp.experiment_id,
                            "canonical_ipo_id": res.canonical_ipo_id,
                            "stage": stage,
                            "action": "error_lease_released",
                            "diagnostic": diag,
                            "error": diag.get("error"),
                        })
                    except Exception as exc:
                        err_dt = self._now_utc(now_utc)
                        diag = redact_mapping({
                            "failure_category": "unexpected_internal_error",
                            "component": "shadow_scheduler.stage_runner",
                            "experiment_id": exp.experiment_id,
                            "canonical_ipo_id": res.canonical_ipo_id,
                            "stage": stage,
                            "error": f"{type(exc).__name__}: {exc}",
                            "inference_skipped": True,
                            "fallback_used": False,
                            "recorded_at_utc": err_dt.isoformat(),
                        })
                        telemetry.internal_errors_count += 1
                        telemetry.last_internal_error = diag
                        telemetry.diagnostics.append(diag)
                        internal_diagnostics.append(diag)
                        self.scheduler_store.record_telemetry_event("SCHEDULER_INTERNAL_ERROR", diag, now_utc=err_dt)
                        self.scheduler_store.release_window_lease(
                            experiment_id=exp.experiment_id,
                            canonical_ipo_id=res.canonical_ipo_id,
                            market_segment=res.market_segment,
                            requested_stage=stage,
                            now_utc=err_dt,
                            last_error=str(diag.get("error", "")),
                        )
                        cycle_actions.append({
                            "experiment_id": exp.experiment_id,
                            "canonical_ipo_id": res.canonical_ipo_id,
                            "stage": stage,
                            "action": "error_lease_released",
                            "diagnostic": diag,
                            "error": diag.get("error"),
                        })

        lock_retries_after = self.scheduler_store.lock_retries_observed + self.ledger_store.lock_retries_observed
        lock_failures_after = self.scheduler_store.lock_failures_observed + self.ledger_store.lock_failures_observed
        telemetry.database_lock_retries += max(0, lock_retries_after - lock_retries_before)
        telemetry.database_lock_failures += max(0, lock_failures_after - lock_failures_before)

        cycle_finished_dt = self._now_utc(now_utc)
        cycle_total_ms = round((time.monotonic() - t_cycle0) * 1000.0, 3)
        self.scheduler_store.save_telemetry(telemetry, now_utc=cycle_finished_dt)
        return redact_mapping({
            "ran_at_utc": cycle_finished_dt.isoformat(),
            "cycle_started_at_utc": cycle_started_dt.isoformat(),
            "operation_completed_at_utc": cycle_finished_dt.isoformat(),
            "cycle_total_ms": cycle_total_ms,
            "worker_id": self.worker_id,
            "recovery": recovery_res,
            "collection": collection_res.to_dict() if collection_res is not None else None,
            "observed_bidding_ipos": _observed_bidding_ipos(collection_res, self.calendar),
            "tracked_ipos": len(resolutions),
            "forecasts_committed": sum(1 for a in cycle_actions if a.get("action") == "committed"),
            "actions": cycle_actions,
            "diagnostics": internal_diagnostics,
            "telemetry": telemetry.to_dict(),
        })

def _observed_bidding_ipos(result: CL.CollectionCycleResult | None, calendar: MS.MarketCalendar) -> int:
    """Only the current successful batch can establish evidence of a bidding session."""
    if (not result or not result.ok or result.failures or result.skipped or result.coalesced
            or result.cache_stale or result.snapshots_inserted <= 0 or result.accepted_observations <= 0):
        return 0
    local = cutoffs.normalize_utc(result.collected_at_utc).astimezone(cutoffs.IST)
    if not calendar.is_trading_day(local.date()) or not 10 <= local.hour < 17:
        return 0
    return sum(
        1 for ipo in result.ipos
        if ipo.status == "open" and ipo.open_date and ipo.close_date
        and ipo.open_date <= local.date() <= ipo.close_date
        and any(r is not None and r.value is not None for r in (ipo.sub or {}).values())
    )
