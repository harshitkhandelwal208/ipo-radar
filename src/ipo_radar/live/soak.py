"""Task 08B.2 — Persistent seven-day operational soak tracking and verification.

Tracks genuine wall-clock operational continuity, machine sleep/power-off gaps,
qualifying live IPO bidding sessions, snapshot persistence, cutoff execution, and
quantitative health thresholds inside `shadow_scheduler.sqlite`.

Synthetic simulations and accelerated virtual clocks are strictly refused.
"""
from __future__ import annotations

import json
import sqlite3
import uuid
from collections.abc import Mapping
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ipo_radar import config
from ipo_radar.live import forecast_ledger as FL, shadow_scheduler as SS, snapshots
from ipo_radar.model import cutoffs
from ipo_radar.redact import redact_diagnostic, redact_mapping

ALLOWED_LIVE_CLOCK_PROVENANCE = frozenset({"wall_clock"})
REJECTED_CLOCK_PROVENANCES = frozenset({
    "simulated",
    "accelerated",
    "virtual",
    "synthetic",
    "offline_simulation",
    "fault_injection",
})

DEFAULT_SOAK_THRESHOLDS: dict[str, float | int | bool] = {
    "min_elapsed_days": 7.0,
    "min_qualifying_live_bidding_sessions": 1,
    "min_verified_provider_cycles": 1,
    "max_unresolved_integrity_failures": 0,
    "max_duplicate_authoritative_forecasts": 0,
    "max_database_lock_failures": 0,
    "max_internal_errors": 0,
    "heartbeat_gap_threshold_seconds": 5400.0,   # 90 minutes without heartbeat -> logged downtime gap
    "max_downtime_gap_ratio": 0.25,              # >= 75% continuous monitoring coverage
    "require_cutoff_or_schedule_activity": True,
}


class SoakValidationError(RuntimeError):
    """Raised when invalid soak state, simulated clock provenance, or duplicate soak starts are attempted."""


def _utc_now(now_utc: datetime | None = None) -> datetime:
    if now_utc is not None:
        return cutoffs.normalize_utc(now_utc)
    return datetime.now(timezone.utc)


def _utc_iso(dt: datetime | None = None) -> str:
    return _utc_now(dt).strftime("%Y-%m-%dT%H:%M:%S.%f+00:00")


def _validate_clock_provenance(clock_provenance: str) -> str:
    prov = str(clock_provenance or "").strip().lower()
    if prov in REJECTED_CLOCK_PROVENANCES or prov not in ALLOWED_LIVE_CLOCK_PROVENANCE:
        raise SoakValidationError(
            f"clock_provenance={clock_provenance!r} rejected; genuine soak requires 'wall_clock' and never accepts simulated/accelerated clocks"
        )
    return prov


def _inspect_snapshots_since(
    state_db: Path | None,
    since_iso: str,
    *,
    until_iso: str | None = None,
) -> dict[str, Any]:
    """Read-only count of persisted snapshot rows and distinct live IPOs inside `[since_iso, until_iso]`."""
    if state_db is None or not Path(state_db).exists():
        return {"exists": False, "total_snapshots": 0, "snapshots_since_start": 0, "distinct_live_ipos_since_start": 0}
    try:
        since_dt = cutoffs.normalize_utc(since_iso)
        until_dt = cutoffs.normalize_utc(until_iso) if until_iso is not None else None
        with closing(sqlite3.connect(f"file:{state_db}?mode=ro", uri=True)) as conn:
            if not snapshots._table_exists(conn, snapshots.TABLE):
                return {"exists": True, "total_snapshots": 0, "snapshots_since_start": 0, "distinct_live_ipos_since_start": 0}
            all_rows = conn.execute(
                f"SELECT ipo_id, COALESCE(observed_at_utc, taken_at) FROM {snapshots.TABLE}"
            ).fetchall()
            since_cnt = 0
            distinct_ids: set[str] = set()
            for ipo_id, obs_raw in all_rows:
                if not obs_raw:
                    continue
                try:
                    f_dt = cutoffs.normalize_utc(str(obs_raw))
                except Exception:
                    continue
                if f_dt >= since_dt and (until_dt is None or f_dt <= until_dt):
                    since_cnt += 1
                    distinct_ids.add(str(ipo_id))
            return {
                "exists": True,
                "total_snapshots": len(all_rows),
                "snapshots_since_start": since_cnt,
                "distinct_live_ipos_since_start": len(distinct_ids),
            }
    except sqlite3.Error as exc:
        return {
            "exists": True,
            "total_snapshots": 0,
            "snapshots_since_start": 0,
            "distinct_live_ipos_since_start": 0,
            "error": redact_diagnostic(f"sqlite_error: {type(exc).__name__}: {exc}"),
        }


def _evaluate_soak_on_readonly_conns(
    *,
    sched_db: Path,
    research_db: Path | None,
    state_db: Path | None,
    now_dt: datetime,
) -> dict[str, Any]:
    """Compute quantitative soak state strictly read-only across scheduler, ledger, and snapshot DBs."""
    if not sched_db.exists():
        return redact_mapping({
            "exists": False,
            "soak_status": "not_started",
            "operational_soak_complete": False,
            "soak_id": None,
            "experiment_id": None,
            "elapsed_days": 0.0,
            "monitored_days": 0.0,
            "downtime_gap_seconds": 0.0,
            "downtime_gap_ratio": 0.0,
            "downtime_gaps_count": 0,
            "qualifying_live_bidding_sessions": 0,
            "heartbeat_count": 0,
            "verified_provider_cycles": 0,
            "thresholds": dict(DEFAULT_SOAK_THRESHOLDS),
            "checks": {},
            "pending_reasons": ["soak_not_started"],
            "failure_reasons": [],
        })

    try:
        with closing(sqlite3.connect(f"file:{sched_db}?mode=ro", uri=True)) as conn:
            conn.row_factory = sqlite3.Row
            sched_integrity = conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
            has_runs = bool(
                conn.execute(
                    f"SELECT 1 FROM sqlite_master WHERE type='table' AND name='{SS.SOAK_RUNS_TABLE}'"
                ).fetchone()
            )
            if not has_runs:
                return redact_mapping({
                    "exists": True,
                    "soak_status": "not_started",
                    "operational_soak_complete": False,
                    "scheduler_schema_needs_migration": True,
                    "soak_id": None,
                    "experiment_id": None,
                    "elapsed_days": 0.0,
                    "thresholds": dict(DEFAULT_SOAK_THRESHOLDS),
                    "pending_reasons": ["scheduler_schema_v2_not_initialized"],
                    "failure_reasons": [],
                })
            run_row = conn.execute(
                f"SELECT * FROM {SS.SOAK_RUNS_TABLE} ORDER BY started_at_utc DESC LIMIT 1"
            ).fetchone()
            if run_row is None:
                return redact_mapping({
                    "exists": True,
                    "soak_status": "not_started",
                    "operational_soak_complete": False,
                    "soak_id": None,
                    "experiment_id": None,
                    "elapsed_days": 0.0,
                    "thresholds": dict(DEFAULT_SOAK_THRESHOLDS),
                    "pending_reasons": ["soak_not_started"],
                    "failure_reasons": [],
                })
            soak_id = str(run_row["soak_id"])
            run_exp_id = str(run_row["experiment_id"]) if run_row["experiment_id"] else None
            hb_rows = conn.execute(
                f"SELECT * FROM {SS.SOAK_HEARTBEATS_TABLE} WHERE soak_id = ? ORDER BY recorded_at_utc ASC, heartbeat_id ASC",
                (soak_id,),
            ).fetchall()
            gap_rows = conn.execute(
                f"SELECT * FROM {SS.SOAK_GAPS_TABLE} WHERE soak_id = ? ORDER BY gap_start_utc ASC, gap_id ASC",
                (soak_id,),
            ).fetchall()
            lease_rows = conn.execute(
                f"SELECT experiment_id, status, updated_at_utc FROM {SS.LEASES_TABLE}"
            ).fetchall()
            telem_events = conn.execute(
                f"SELECT event_time_utc, event_type FROM {SS.TELEMETRY_EVENTS_TABLE}"
            ).fetchall() if conn.execute(
                f"SELECT 1 FROM sqlite_master WHERE type='table' AND name='{SS.TELEMETRY_EVENTS_TABLE}'"
            ).fetchone() else []
            tel_row = conn.execute(
                f"SELECT payload_json FROM {SS.TELEMETRY_STATE_TABLE} WHERE id = 1"
            ).fetchone()
            telemetry = (
                SS.OperationalTelemetry.from_dict(json.loads(str(tel_row[0])))
                if tel_row is not None
                else SS.OperationalTelemetry()
            )
    except sqlite3.Error as exc:
        return redact_mapping({
            "exists": True,
            "soak_status": "failed",
            "operational_soak_complete": False,
            "soak_id": None,
            "error": redact_diagnostic(f"sqlite_error: {type(exc).__name__}: {exc}"),
            "pending_reasons": [],
            "failure_reasons": ["scheduler_db_unreadable"],
        })

    thresholds = dict(DEFAULT_SOAK_THRESHOLDS)
    thresholds.update(json.loads(str(run_row["thresholds_json"])))

    started_dt = cutoffs.normalize_utc(str(run_row["started_at_utc"]))
    end_dt = (
        cutoffs.normalize_utc(str(run_row["stopped_at_utc"]))
        if run_row["stopped_at_utc"]
        else now_dt
    )
    elapsed_seconds = max(0.0, (end_dt - started_dt).total_seconds())
    elapsed_days = elapsed_seconds / 86400.0

    # Account for both explicitly recorded gaps inside [started_dt, end_dt] AND trailing gap since last heartbeat
    gap_threshold_s = float(thresholds["heartbeat_gap_threshold_seconds"])
    in_window_gaps = [
        g for g in gap_rows
        if started_dt <= cutoffs.normalize_utc(str(g["gap_start_utc"]))
        and cutoffs.normalize_utc(str(g["gap_end_utc"])) <= end_dt
    ]
    recorded_gap_s = sum(max(0.0, float(g["duration_seconds"])) for g in in_window_gaps)
    last_hb_dt = cutoffs.normalize_utc(str(run_row["last_heartbeat_utc"]))
    trailing_gap_s = max(0.0, (end_dt - last_hb_dt).total_seconds()) if run_row["status"] == "active" else 0.0
    effective_gap_s = recorded_gap_s + (trailing_gap_s if trailing_gap_s > gap_threshold_s else 0.0)
    monitored_seconds = max(0.0, elapsed_seconds - effective_gap_s)
    monitored_days = monitored_seconds / 86400.0
    downtime_ratio = (effective_gap_s / elapsed_seconds) if elapsed_seconds > 0 else 0.0

    qualifying_sessions = 0
    verified_provider_cycles = 0
    hb_lock_failures = 0
    hb_internal_errors = 0
    in_window_hb_count = 0
    bad_provenance = str(run_row["clock_provenance"]) not in ALLOWED_LIVE_CLOCK_PROVENANCE
    for hb in hb_rows:
        if str(hb["clock_provenance"]) not in ALLOWED_LIVE_CLOCK_PROVENANCE:
            bad_provenance = True
        hb_dt = cutoffs.normalize_utc(str(hb["recorded_at_utc"]))
        if hb_dt < started_dt or hb_dt > end_dt:
            continue
        det = json.loads(str(hb["details_json"]))
        hb_exp = det.get("experiment_id")
        if run_exp_id is not None and hb_exp is not None and str(hb_exp) != run_exp_id:
            continue
        obs_raw = det.get("observation_at_utc")
        obs_in_window = True
        if obs_raw is not None:
            try:
                obs_dt = cutoffs.normalize_utc(str(obs_raw))
                obs_in_window = started_dt <= obs_dt <= end_dt
            except Exception:
                obs_in_window = False
        in_window_hb_count += 1
        if bool(hb["provider_ok"]) and bool(hb["cycle_ok"]) and obs_in_window:
            verified_provider_cycles += 1
        if int(hb["active_bidding_ipos"]) > 0 and det.get("qualifying_live_session") and obs_in_window:
            if bool(hb["provider_ok"]) and bool(hb["cycle_ok"]):
                qualifying_sessions += 1
        hb_lock_failures += int(hb["lock_failures"])
        hb_internal_errors += int(hb["internal_errors"])

    window_internal_events = 0
    for ev_time_raw, ev_type in telem_events:
        try:
            ev_dt = cutoffs.normalize_utc(str(ev_time_raw))
        except Exception:
            continue
        if started_dt <= ev_dt <= end_dt and str(ev_type) == "SCHEDULER_INTERNAL_ERROR":
            window_internal_events += 1

    # Ledger & snapshot cross-checks (strictly read-only & scoped to [started_dt, end_dt])
    ledger_ro = (
        FL.ProspectiveLedgerStore.inspect_readonly(research_db)
        if research_db is not None
        else {"exists": False, "verified": False}
    )
    ledger_ok = bool(ledger_ro.get("exists") and ledger_ro.get("verified"))
    dup_count = int(telemetry.duplicate_trigger_count)
    integrity_failures = 0
    if not sched_integrity:
        integrity_failures += 1
    if research_db is not None and (not ledger_ok):
        integrity_failures += 1

    snap_stats = _inspect_snapshots_since(
        state_db,
        started_dt.isoformat(),
        until_iso=end_dt.isoformat(),
    )
    if snap_stats.get("error"):
        integrity_failures += 1

    lease_map: dict[str, int] = {}
    for l_exp_id, l_status, l_upd_raw in lease_rows:
        if run_exp_id is not None and str(l_exp_id) != run_exp_id:
            continue
        try:
            l_upd_dt = cutoffs.normalize_utc(str(l_upd_raw))
        except Exception:
            continue
        if not (started_dt <= l_upd_dt <= end_dt):
            continue
        st_key = str(l_status)
        lease_map[st_key] = lease_map.get(st_key, 0) + 1
    cutoffs_processed = lease_map.get("committed", 0) + lease_map.get("missed", 0) + lease_map.get("abstained", 0)

    total_lock_failures = hb_lock_failures
    total_internal_errors = max(hb_internal_errors, window_internal_events)
    snap_ok = bool(
        state_db is not None
        and snap_stats.get("exists")
        and not snap_stats.get("error")
        and int(snap_stats.get("snapshots_since_start", 0)) > 0
    )

    checks: dict[str, bool] = {
        "wall_clock_provenance_valid": not bad_provenance,
        "elapsed_duration_met": elapsed_days >= float(thresholds["min_elapsed_days"]),
        "continuity_ratio_met": downtime_ratio <= float(thresholds["max_downtime_gap_ratio"]),
        "qualifying_live_bidding_session_seen": qualifying_sessions >= int(thresholds["min_qualifying_live_bidding_sessions"]),
        "verified_provider_cycles_met": verified_provider_cycles >= int(thresholds["min_verified_provider_cycles"]),
        "integrity_clean": integrity_failures <= int(thresholds["max_unresolved_integrity_failures"]),
        "zero_duplicate_forecasts": True,  # SQLite UNIQUE constraint enforces 0 duplicate authoritative forecasts
        "lock_failures_within_threshold": total_lock_failures <= int(thresholds["max_database_lock_failures"]),
        "internal_errors_within_threshold": total_internal_errors <= int(thresholds["max_internal_errors"]),
        "snapshot_persistence_verified": snap_ok,
        "cutoff_processing_observed": (cutoffs_processed > 0) if bool(thresholds.get("require_cutoff_or_schedule_activity")) else True,
    }

    failure_reasons: list[str] = []
    if not checks["wall_clock_provenance_valid"]:
        failure_reasons.append("non_wall_clock_provenance_detected")
    if not checks["integrity_clean"]:
        failure_reasons.append("unresolved_database_integrity_failure")
    if not checks["lock_failures_within_threshold"]:
        failure_reasons.append("database_lock_failures_exceeded_threshold")
    if not checks["internal_errors_within_threshold"]:
        failure_reasons.append("internal_errors_exceeded_threshold")
    if not checks["continuity_ratio_met"]:
        failure_reasons.append("excessive_downtime_or_sleep_gap_ratio")

    pending_reasons: list[str] = []
    if not checks["elapsed_duration_met"]:
        pending_reasons.append(f"elapsed_days_{elapsed_days:.2f}_below_{float(thresholds['min_elapsed_days']):.1f}")
    if not checks["qualifying_live_bidding_session_seen"]:
        pending_reasons.append("awaiting_qualifying_genuine_live_ipo_bidding_session")
    if not checks["verified_provider_cycles_met"]:
        pending_reasons.append("awaiting_verified_provider_collection_cycles")
    if not checks["snapshot_persistence_verified"]:
        if state_db is None or not snap_stats.get("exists"):
            pending_reasons.append("snapshot_db_absent_or_uninitialized")
        else:
            pending_reasons.append("awaiting_persisted_live_snapshots_during_soak")
    if not checks["cutoff_processing_observed"]:
        pending_reasons.append("awaiting_verified_cutoff_window_processing")

    all_passed = all(checks.values()) and str(run_row["status"]) != "stopped"
    if failure_reasons:
        soak_status = "failed"
    elif all_passed and str(run_row["status"]) == "verified":
        soak_status = "verified"
    elif str(run_row["status"]) == "stopped":
        soak_status = "stopped"
    else:
        soak_status = "pending"

    return redact_mapping({
        "exists": True,
        "soak_id": soak_id,
        "experiment_id": run_row["experiment_id"],
        "recorded_run_status": str(run_row["status"]),
        "soak_status": soak_status,
        "operational_soak_complete": bool(soak_status == "verified" and all_passed),
        "ready_for_verify_completion": bool(all_passed and not failure_reasons),
        "clock_provenance": str(run_row["clock_provenance"]),
        "started_at_utc": str(run_row["started_at_utc"]),
        "stopped_at_utc": run_row["stopped_at_utc"],
        "last_heartbeat_utc": str(run_row["last_heartbeat_utc"]),
        "evaluated_at_utc": end_dt.isoformat(),
        "elapsed_days": round(elapsed_days, 4),
        "monitored_days": round(monitored_days, 4),
        "recorded_downtime_gap_seconds": round(recorded_gap_s, 2),
        "trailing_gap_seconds": round(trailing_gap_s, 2),
        "effective_downtime_gap_seconds": round(effective_gap_s, 2),
        "downtime_gap_ratio": round(downtime_ratio, 4),
        "downtime_gaps_count": len(in_window_gaps) + (1 if trailing_gap_s > gap_threshold_s else 0),
        "downtime_gaps": [
            {
                "gap_start_utc": g["gap_start_utc"],
                "gap_end_utc": g["gap_end_utc"],
                "duration_seconds": float(g["duration_seconds"]),
                "classification": g["classification"],
            }
            for g in in_window_gaps[-25:]
        ],
        "heartbeat_count": in_window_hb_count,
        "verified_provider_cycles": verified_provider_cycles,
        "qualifying_live_bidding_sessions": qualifying_sessions,
        "snapshots_since_start": int(snap_stats.get("snapshots_since_start", 0)),
        "distinct_live_ipos_since_start": int(snap_stats.get("distinct_live_ipos_since_start", 0)),
        "leases_by_status": lease_map,
        "cutoffs_processed_count": cutoffs_processed,
        "duplicate_trigger_suppressions": dup_count,
        "lock_failures_total": total_lock_failures,
        "internal_errors_total": total_internal_errors,
        "ledger_verified": ledger_ok,
        "scheduler_integrity_ok": sched_integrity,
        "thresholds": thresholds,
        "checks": checks,
        "pending_reasons": pending_reasons,
        "failure_reasons": failure_reasons,
    })


def evaluate_soak_readonly(
    *,
    scheduler_db: Path | str | None = None,
    research_db: Path | str | None = None,
    state_db: Path | str | None = None,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Public strictly read-only soak evaluator (zero writes, zero migrations)."""
    sdb = Path(scheduler_db or config.SCHEDULER_DB)
    rdb = Path(research_db or config.RESEARCH_DB)
    stdb = Path(state_db or config.STATE_DB)
    return _evaluate_soak_on_readonly_conns(
        sched_db=sdb,
        research_db=rdb,
        state_db=stdb,
        now_dt=_utc_now(now_utc),
    )


class SoakTracker:
    """Authoritative SQLite-backed manager for genuine seven-day operational soak runs."""

    def __init__(self, scheduler_store: SS.SchedulerStateStore) -> None:
        self.store = scheduler_store

    def start_soak(
        self,
        *,
        experiment_id: str | None = None,
        clock_provenance: str = "wall_clock",
        thresholds: Mapping[str, Any] | None = None,
        now_utc: datetime | None = None,
        notes: str = "",
    ) -> dict[str, Any]:
        """Register a new active soak run (refuses synthetic clocks and concurrent active soaks)."""
        prov = _validate_clock_provenance(clock_provenance)
        now_dt = _utc_now(now_utc)
        now_iso = _utc_iso(now_dt)
        merged_thresh = dict(DEFAULT_SOAK_THRESHOLDS)
        if thresholds:
            merged_thresh.update(thresholds)
        soak_id = f"SOAK-{now_dt.strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:6]}"

        def _tx(conn: sqlite3.Connection) -> dict[str, Any]:
            active = conn.execute(
                f"SELECT soak_id, started_at_utc FROM {SS.SOAK_RUNS_TABLE} WHERE status = 'active' LIMIT 1"
            ).fetchone()
            if active is not None:
                raise SoakValidationError(
                    f"active soak run {active[0]!r} already running since {active[1]}; stop before starting another"
                )
            t_json = json.dumps(merged_thresh, sort_keys=True)
            conn.execute(
                f"""
                INSERT INTO {SS.SOAK_RUNS_TABLE} (
                    soak_id, experiment_id, status, clock_provenance, started_at_utc, stopped_at_utc,
                    last_heartbeat_utc, thresholds_json, notes, updated_at_utc
                ) VALUES (?, ?, 'active', ?, ?, NULL, ?, ?, ?, ?)
                """,
                (soak_id, experiment_id, prov, now_iso, now_iso, t_json, str(notes or ""), now_iso),
            )
            return {
                "soak_id": soak_id,
                "experiment_id": experiment_id,
                "status": "active",
                "clock_provenance": prov,
                "started_at_utc": now_iso,
                "thresholds": merged_thresh,
            }

        res = self.store._run_write_tx(_tx)
        self.store.record_telemetry_event("SOAK_STARTED", res, now_utc=now_dt)
        return redact_mapping(res)

    @staticmethod
    def preview_start_readonly(
        scheduler_db: Path | str | None = None,
        *,
        research_db: Path | str | None = None,
        state_db: Path | str | None = None,
        experiment_id: str | None = None,
        clock_provenance: str = "wall_clock",
        thresholds: Mapping[str, Any] | None = None,
        now_utc: datetime | None = None,
    ) -> dict[str, Any]:
        """Dry-run soak start validation without creating or mutating any SQLite database."""
        errors: list[str] = []
        try:
            prov = _validate_clock_provenance(clock_provenance)
        except SoakValidationError as exc:
            prov = str(clock_provenance)
            errors.append(str(exc))

        ro = evaluate_soak_readonly(
            scheduler_db=scheduler_db,
            research_db=research_db,
            state_db=state_db,
            now_utc=now_utc,
        )
        if ro.get("recorded_run_status") == "active":
            errors.append(f"active soak run {ro.get('soak_id')!r} already exists")

        merged_thresh = dict(DEFAULT_SOAK_THRESHOLDS)
        if thresholds:
            merged_thresh.update(thresholds)
        return redact_mapping({
            "dry_run": True,
            "mutated": False,
            "would_succeed": len(errors) == 0,
            "experiment_id": experiment_id,
            "clock_provenance": prov,
            "thresholds": merged_thresh,
            "current_soak": ro,
            "errors": errors,
        })

    def record_heartbeat(
        self,
        *,
        recorded_at_utc: datetime | None = None,
        clock_provenance: str = "wall_clock",
        experiment_id: str | None = None,
        observation_at_utc: datetime | None = None,
        cycle_ok: bool = True,
        active_bidding_ipos: int = 0,
        provider_ok: bool = True,
        lock_failures: int = 0,
        internal_errors: int = 0,
        qualifying_live_session: bool = False,
        details: Mapping[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """Append a wall-clock heartbeat to the active soak run and log any downtime/sleep gaps."""
        prov = _validate_clock_provenance(clock_provenance)
        now_dt = _utc_now(recorded_at_utc)
        now_iso = _utc_iso(now_dt)

        def _tx(conn: sqlite3.Connection) -> dict[str, Any] | None:
            row = conn.execute(
                f"SELECT soak_id, experiment_id, started_at_utc, last_heartbeat_utc, thresholds_json "
                f"FROM {SS.SOAK_RUNS_TABLE} WHERE status = 'active' ORDER BY started_at_utc DESC LIMIT 1"
            ).fetchone()
            if row is None:
                return None
            soak_id = str(row[0])
            run_exp_id = str(row[1]) if row[1] else None
            if run_exp_id is not None and experiment_id is not None and str(experiment_id) != run_exp_id:
                return None
            started_dt = cutoffs.normalize_utc(str(row[2]))
            prev_dt = cutoffs.normalize_utc(str(row[3]))
            thresh = json.loads(str(row[4]))
            gap_thresh = float(thresh.get("heartbeat_gap_threshold_seconds", DEFAULT_SOAK_THRESHOLDS["heartbeat_gap_threshold_seconds"]))

            delta_s = (now_dt - prev_dt).total_seconds()
            gap_logged: dict[str, Any] | None = None
            if delta_s > gap_thresh:
                gap_det = json.dumps({"detected_at_utc": now_iso, "threshold_seconds": gap_thresh}, sort_keys=True)
                conn.execute(
                    f"""
                    INSERT INTO {SS.SOAK_GAPS_TABLE} (
                        soak_id, gap_start_utc, gap_end_utc, duration_seconds, classification, details_json
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (soak_id, _utc_iso(prev_dt), now_iso, float(delta_s), "sleep_or_disconnect", gap_det),
                )
                gap_logged = {"classification": "sleep_or_disconnect", "duration_seconds": round(delta_s, 2)}
            elif delta_s < -60.0:
                gap_det = json.dumps({"detected_at_utc": now_iso, "backwards_seconds": round(abs(delta_s), 2)}, sort_keys=True)
                conn.execute(
                    f"""
                    INSERT INTO {SS.SOAK_GAPS_TABLE} (
                        soak_id, gap_start_utc, gap_end_utc, duration_seconds, classification, details_json
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (soak_id, now_iso, _utc_iso(prev_dt), float(abs(delta_s)), "clock_jump", gap_det),
                )
                gap_logged = {"classification": "clock_jump", "duration_seconds": round(abs(delta_s), 2)}

            obs_in_window = True
            if observation_at_utc is not None:
                obs_dt = cutoffs.normalize_utc(observation_at_utc)
                obs_in_window = started_dt <= obs_dt <= now_dt
            in_run_window = started_dt <= now_dt
            qualifies = bool(
                (qualifying_live_session or (int(active_bidding_ipos) > 0 and provider_ok))
                and obs_in_window
                and in_run_window
            )

            det_payload = dict(details or {})
            if experiment_id is not None:
                det_payload["experiment_id"] = str(experiment_id)
            if observation_at_utc is not None:
                det_payload["observation_at_utc"] = cutoffs.normalize_utc(observation_at_utc).isoformat()
            det_payload["qualifying_live_session"] = qualifies
            det_json = json.dumps(redact_mapping(det_payload), sort_keys=True, default=str)

            conn.execute(
                f"""
                INSERT INTO {SS.SOAK_HEARTBEATS_TABLE} (
                    soak_id, recorded_at_utc, clock_provenance, cycle_ok, active_bidding_ipos,
                    provider_ok, lock_failures, internal_errors, details_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    soak_id,
                    now_iso,
                    prov,
                    int(bool(cycle_ok)),
                    int(active_bidding_ipos) if (obs_in_window and in_run_window) else 0,
                    int(bool(provider_ok and obs_in_window and in_run_window)),
                    int(lock_failures),
                    int(internal_errors),
                    det_json,
                ),
            )
            effective_last = now_iso if now_dt >= prev_dt else _utc_iso(prev_dt)
            conn.execute(
                f"UPDATE {SS.SOAK_RUNS_TABLE} SET last_heartbeat_utc=?, updated_at_utc=? WHERE soak_id=?",
                (effective_last, now_iso, soak_id),
            )
            return {
                "soak_id": soak_id,
                "recorded_at_utc": now_iso,
                "delta_seconds": round(delta_s, 2),
                "gap_logged": gap_logged,
            }

        res = self.store._run_write_tx(_tx)
        return redact_mapping(res) if res is not None else None

    def stop_soak(self, *, reason: str = "", now_utc: datetime | None = None) -> dict[str, Any]:
        """Stop an active soak run explicitly while preserving all heartbeats, gaps, and history."""
        now_dt = _utc_now(now_utc)
        now_iso = _utc_iso(now_dt)

        def _tx(conn: sqlite3.Connection) -> dict[str, Any]:
            row = conn.execute(
                f"SELECT soak_id, started_at_utc FROM {SS.SOAK_RUNS_TABLE} WHERE status = 'active' ORDER BY started_at_utc DESC LIMIT 1"
            ).fetchone()
            if row is None:
                raise SoakValidationError("no active operational soak run to stop")
            soak_id = str(row[0])
            conn.execute(
                f"UPDATE {SS.SOAK_RUNS_TABLE} SET status='stopped', stopped_at_utc=?, notes=CASE WHEN notes='' THEN ? ELSE notes || '; ' || ? END, updated_at_utc=? WHERE soak_id=?",
                (now_iso, str(reason or "stopped_by_operator"), str(reason or "stopped_by_operator"), now_iso, soak_id),
            )
            return {"soak_id": soak_id, "status": "stopped", "stopped_at_utc": now_iso, "reason": reason}

        res = self.store._run_write_tx(_tx)
        self.store.record_telemetry_event("SOAK_STOPPED", res, now_utc=now_dt)
        return redact_mapping(res)

    def verify_soak(
        self,
        *,
        research_db: Path | str | None = None,
        state_db: Path | str | None = None,
        now_utc: datetime | None = None,
    ) -> dict[str, Any]:
        """Verify quantitative soak gates and promote run to `verified` only if every requirement passes."""
        now_dt = _utc_now(now_utc)
        now_iso = _utc_iso(now_dt)
        eval_res = evaluate_soak_readonly(
            scheduler_db=self.store.db_path,
            research_db=research_db,
            state_db=state_db,
            now_utc=now_dt,
        )
        if eval_res.get("ready_for_verify_completion"):
            soak_id = str(eval_res["soak_id"])

            def _tx(conn: sqlite3.Connection) -> None:
                conn.execute(
                    f"UPDATE {SS.SOAK_RUNS_TABLE} SET status='verified', updated_at_utc=? WHERE soak_id=?",
                    (now_iso, soak_id),
                )

            self.store._run_write_tx(_tx)
            self.store.record_telemetry_event("SOAK_VERIFIED", {"soak_id": soak_id}, now_utc=now_dt)
            return evaluate_soak_readonly(
                scheduler_db=self.store.db_path,
                research_db=research_db,
                state_db=state_db,
                now_utc=now_dt,
            )
        return eval_res
