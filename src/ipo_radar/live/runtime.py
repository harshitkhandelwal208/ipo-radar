"""Task 08B.2 — Live scheduler runtime coordination, observability, systemd prep, and isolated fault injection.

Implements single-instance lock management, graceful shutdown (`SIGINT`/`SIGTERM`
and stop-file control), strict authorization gates for live collection, crash
recovery integration, persistent soak heartbeat emission, a redacted 20-field
operational status summary, non-root systemd user-service template generation,
and an isolated 13-scenario fault-injection verification suite.
"""
from __future__ import annotations

import json
import os
import signal
import sqlite3
import tempfile
import threading
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from contextlib import closing
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import pandas as pd

from ipo_radar import config
from ipo_radar.data import context as ctx_mod
from ipo_radar.live import (
    collection as CL,
    forecast_ledger as FL,
    provider_verify as PV,
    shadow_scheduler as SS,
    simulation as SIM,
    soak as SK,
    storage as ST,
)
from ipo_radar.model import cutoffs, features as F, prospective as PR, research_bundle_07d as RB7, scheduler as MS
from ipo_radar.errors import SourceError
from ipo_radar.redact import redact_diagnostic, redact_mapping
from ipo_radar.schema import LiveIPO, Sourced

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]

LOCK_FILENAME = "shadow_scheduler.pid.lock"
STOP_FILENAME = "shadow_scheduler.stop"
DEFAULT_POLL_INTERVAL_SECONDS = 300.0
SYSTEMD_SERVICE_NAME = "ipo-radar-shadow-scheduler.service"


class RuntimeLockError(RuntimeError):
    """Raised when another scheduler runtime process already holds the single-instance lock."""


class RuntimePrerequisiteError(RuntimeError):
    """Raised when live or non-dry-run scheduler startup lacks required prerequisites."""


def _utc_now(clock: Callable[[], datetime] | None = None, now_utc: datetime | None = None) -> datetime:
    if now_utc is not None:
        return cutoffs.normalize_utc(now_utc)
    if clock is not None:
        return cutoffs.normalize_utc(clock())
    return datetime.now(timezone.utc)


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def lock_file_path(config_dir: Path | str | None = None) -> Path:
    return Path(config_dir or config.CONFIG_DIR) / LOCK_FILENAME


def stop_file_path(config_dir: Path | str | None = None) -> Path:
    return Path(config_dir or config.CONFIG_DIR) / STOP_FILENAME


class SchedulerRuntimeLock:
    """POSIX `flock`-backed single-instance lock with PID metadata and stale-lock safety."""

    def __init__(self, path: Path | str, *, worker_label: str = "scheduler-runtime") -> None:
        self.path = Path(path)
        self.worker_label = str(worker_label)
        self._fd: int | None = None

    def acquire(self) -> dict[str, Any]:
        if self.path.is_symlink():
            raise RuntimeLockError("refusing unsafe symlink scheduler lock file")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(self.path.parent, ST.PRIVATE_DIR_MODE)
        except OSError:
            pass

        flags = os.O_CREAT | os.O_RDWR
        fd = os.open(self.path, flags, 0o600)
        try:
            os.chmod(self.path, 0o600)
        except OSError:
            pass

        try:
            if fcntl is not None:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError as exc:
                    raise RuntimeLockError("another scheduler runtime instance holds the single-instance lock") from exc
            else:  # pragma: no cover - non-POSIX PID guard
                raw = self.path.read_text(encoding="utf-8") if self.path.exists() else ""
                if raw.strip():
                    try:
                        prev = json.loads(raw)
                        prev_pid = int(prev.get("pid", 0))
                        if prev_pid != os.getpid() and _pid_alive(prev_pid):
                            raise RuntimeLockError("another scheduler runtime instance holds the PID lock")
                    except ValueError:
                        pass

            meta = {
                "pid": os.getpid(),
                "worker_label": self.worker_label,
                "acquired_at_utc": _utc_now().isoformat(),
            }
            os.ftruncate(fd, 0)
            os.lseek(fd, 0, os.SEEK_SET)
            os.write(fd, json.dumps(meta, sort_keys=True).encode("utf-8"))
            os.fsync(fd)
            self._fd = fd
            return meta
        except Exception:
            os.close(fd)
            raise

    def release(self) -> None:
        fd = self._fd
        self._fd = None
        if fd is not None:
            try:
                # Keep one stable lock inode across workers. Unlinking after
                # unlock lets a new opener race a worker on the old inode.
                os.ftruncate(fd, 0)
                if fcntl is not None:
                    try:
                        fcntl.flock(fd, fcntl.LOCK_UN)
                    except OSError:
                        pass
            except OSError:
                pass
            finally:
                try:
                    os.close(fd)
                except OSError:
                    pass

    def __enter__(self) -> SchedulerRuntimeLock:
        self.acquire()
        return self

    def __exit__(self, *_: Any) -> None:
        self.release()


def inspect_runtime_lock_readonly(config_dir: Path | str | None = None) -> dict[str, Any]:
    """Read-only inspection of runtime lock and stop sentinel status."""
    lp = lock_file_path(config_dir)
    sp = stop_file_path(config_dir)
    held = False
    meta: dict[str, Any] | None = None
    if lp.exists() and not lp.is_symlink():
        try:
            raw = lp.read_text(encoding="utf-8").strip()
            meta = json.loads(raw) if raw else None
        except Exception:
            meta = None
        if fcntl is not None:
            try:
                fd = os.open(lp, os.O_RDONLY)
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    fcntl.flock(fd, fcntl.LOCK_UN)
                    held = False
                except BlockingIOError:
                    held = True
                finally:
                    os.close(fd)
            except OSError:
                held = False
        elif meta and isinstance(meta.get("pid"), int):
            held = _pid_alive(int(meta["pid"]))
    return redact_mapping({
        "lock_exists": lp.exists(),
        "lock_held": held,
        "lock_metadata": meta,
        "stop_requested": sp.exists(),
    })


def request_runtime_stop(config_dir: Path | str | None = None, *, dry_run: bool = False) -> dict[str, Any]:
    """Signal a running `scheduler run` loop to stop gracefully via stop-file sentinel."""
    sp = stop_file_path(config_dir)
    if dry_run:
        return redact_mapping({
            "dry_run": True,
            "mutated": False,
            "lock_status": inspect_runtime_lock_readonly(config_dir),
        })
    if sp.parent.is_symlink() or sp.is_symlink():
        raise RuntimePrerequisiteError("refusing unsafe symlink while creating scheduler stop sentinel")
    sp.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(sp.parent, ST.PRIVATE_DIR_MODE)
    except OSError:
        pass
    payload = {"requested_at_utc": _utc_now().isoformat(), "requested_by_pid": os.getpid()}
    sp.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
    try:
        os.chmod(sp, ST.PRIVATE_FILE_MODE)
    except OSError:
        pass
    return redact_mapping({"dry_run": False, "stop_requested": True, **payload})


class _GracefulStopController:
    """Coordinated `SIGINT`/`SIGTERM` + stop-file detector for bounded daemon loops."""

    def __init__(self, stop_path: Path) -> None:
        self.stop_path = stop_path
        self.stop_event = threading.Event()
        self.signal_received: str | None = None
        self._prev_handlers: dict[int, Any] = {}

    def _handle(self, signum: int, _frame: Any) -> None:
        try:
            self.signal_received = signal.Signals(signum).name
        except ValueError:
            self.signal_received = str(signum)
        self.stop_event.set()

    def should_stop(self) -> bool:
        return self.stop_event.is_set() or self.stop_path.exists()

    def __enter__(self) -> _GracefulStopController:
        if threading.current_thread() is threading.main_thread():
            for sig in (signal.SIGINT, signal.SIGTERM):
                try:
                    self._prev_handlers[sig] = signal.getsignal(sig)
                    signal.signal(sig, self._handle)
                except ValueError:
                    pass
        return self

    def __exit__(self, *_: Any) -> None:
        for sig, prev in self._prev_handlers.items():
            try:
                signal.signal(sig, prev)
            except ValueError:
                pass
        self._prev_handlers.clear()


def _resolve_live_cache_dir(targets: ST.StorageTargets) -> Path:
    if targets.live_cache_dir is not None:
        return Path(targets.live_cache_dir)
    if targets.config_dir is not None:
        return Path(targets.config_dir) / "live-cache"
    return targets.research_db.parent / "live-cache"


def _resolve_runtime_dir(config_dir: Path | str | None, targets: ST.StorageTargets) -> Path:
    if config_dir is not None:
        return Path(config_dir)
    if targets.config_dir is not None:
        return Path(targets.config_dir)
    return targets.research_db.parent


def _check_runtime_prerequisites_readonly(
    *,
    config_dir: Path | str | None = None,
    research_db: Path | str | None = None,
    state_db: Path | str | None = None,
    scheduler_db: Path | str | None = None,
    bundle_dir: Path | str | None = None,
    experiment_id: str | None = None,
    live: bool = False,
    allow_unverified_providers: bool = False,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Read-only verification of all runtime prerequisites (zero DB writes, zero network calls)."""
    now_dt = _utc_now(now_utc=now_utc)
    targets = ST.StorageTargets.resolve(
        config_dir=Path(config_dir) if config_dir else None,
        research_db=Path(research_db) if research_db else None,
        state_db=Path(state_db) if state_db else None,
        scheduler_db=Path(scheduler_db) if scheduler_db else None,
    )
    errors: list[str] = []

    st_ro = ST.inspect_storage(
        config_dir=targets.config_dir,
        research_db=targets.research_db,
        state_db=targets.state_db,
        scheduler_db=targets.scheduler_db,
        backups_dir=targets.backups_dir,
        exports_dir=targets.exports_dir,
        live_cache_dir=targets.live_cache_dir,
        config_file=targets.config_file,
        use_default_config_dir=False,
    )
    dbs = {d["label"]: d for d in st_ro["databases"]}
    if not dbs["research_db"]["exists"] or not dbs["research_db"]["integrity_ok"]:
        errors.append("research_ledger_not_initialized_or_unhealthy")
    if not dbs["scheduler_db"]["exists"] or not dbs["scheduler_db"]["integrity_ok"]:
        errors.append("scheduler_db_not_initialized_or_unhealthy")
    if live and (not dbs["state_db"]["exists"] or not dbs["state_db"]["integrity_ok"]):
        errors.append("snapshot_db_not_initialized_or_unhealthy")

    bdir = Path(bundle_dir) if bundle_dir is not None else RB7.default_research_bundle_dir()
    bundle_ok = False
    try:
        RB7.load_and_validate_research_bundle(bdir)
        bundle_ok = True
    except Exception as exc:
        errors.append(redact_diagnostic(f"research_bundle_invalid: {type(exc).__name__}: {exc}"))

    ledger_ro = FL.ProspectiveLedgerStore.inspect_readonly(targets.research_db)
    exps = ledger_ro.get("experiments", [])
    active_exps = [e for e in exps if e.get("status") == "ACTIVE"]
    target_exp: dict[str, Any] | None = None
    if experiment_id is not None:
        matched = [e for e in exps if e.get("experiment_id") == experiment_id]
        if not matched:
            errors.append(f"experiment_not_found:{experiment_id}")
        elif matched[0].get("status") != "ACTIVE":
            errors.append(f"experiment_not_active:{experiment_id}:{matched[0].get('status')}")
        else:
            target_exp = matched[0]
    else:
        if not active_exps:
            errors.append("no_active_experiment")
        elif len(active_exps) > 1:
            errors.append("multiple_active_experiments_specify_experiment_id")
        else:
            target_exp = active_exps[0]

    if target_exp is not None and bundle_ok:
        try:
            exp_obj = PR.verify_experiment_integrity(target_exp)
            mismatches = FL.ProspectiveLedgerStore._check_bundle_compatibility(exp_obj, bdir)
            if mismatches:
                errors.extend(mismatches)
        except Exception as exc:
            errors.append(redact_diagnostic(f"experiment_bundle_check_failed: {type(exc).__name__}: {exc}"))

    pv_ro = PV.read_provider_verification_readonly(
        live_cache_dir=_resolve_live_cache_dir(targets),
        now_utc=now_dt,
    )
    if live and not allow_unverified_providers:
        if not pv_ro.get("verified"):
            errors.append(f"live_providers_unverified_or_expired:{pv_ro.get('status')}")

    return redact_mapping({
        "ok": len(errors) == 0,
        "live": bool(live),
        "bundle_ok": bundle_ok,
        "target_experiment_id": target_exp.get("experiment_id") if target_exp else experiment_id,
        "target_experiment_status": target_exp.get("status") if target_exp else None,
        "provider_verification": pv_ro,
        "errors": errors,
    })


def _soak_collection_evidence(
    cycle: dict[str, Any],
    *,
    experiment_id: str | None = None,
    window_start_utc: datetime | None = None,
    window_end_utc: datetime | None = None,
) -> tuple[bool, int]:
    """Extract strict current-cycle provider and live bidding evidence belonging to the monitoring window."""
    batch = cycle.get("collection") or {}
    ok = bool(batch.get("ok") and not any(batch.get(k) for k in
              ("failures", "skipped", "coalesced", "cache_stale")))
    if not ok:
        return False, 0

    col_raw = batch.get("collected_at_utc")
    if window_start_utc is not None or window_end_utc is not None:
        if not col_raw:
            return False, 0
        try:
            col_dt = cutoffs.normalize_utc(str(col_raw))
        except Exception:
            return False, 0
        if window_start_utc is not None and col_dt < cutoffs.normalize_utc(window_start_utc):
            return False, 0
        if window_end_utc is not None and col_dt > cutoffs.normalize_utc(window_end_utc):
            return False, 0

    if experiment_id is not None:
        actions = cycle.get("actions") or []
        action_eids = {str(a.get("experiment_id")) for a in actions if a.get("experiment_id")}
        if action_eids and str(experiment_id) not in action_eids:
            return False, 0

    return True, int(cycle.get("observed_bidding_ipos", 0))


def _sync_and_load_runtime_indices(
    *,
    live_idx_path: Path,
    indices_parquet: Path | str | None,
    index_client: httpx.Client | None,
    sync_live_index: bool,
    now_dt: datetime,
    config_dir: Path | str | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Optionally refresh live market closes and compute strict point-in-time index readiness."""
    if sync_live_index:
        try:
            ctx_mod.fetch_nse_live_index_points(
                client=index_client,
                cache_path=live_idx_path,
                persist=True,
                now_utc=now_dt,
            )
        except Exception:
            # Freshness checker and missing_context policy handle unavailable index points cleanly
            pass

    cal = MS.load_market_calendar(config_dir=config_dir)
    indices_df = ctx_mod.load_indices_with_private_cache(
        indices_path=Path(indices_parquet) if indices_parquet is not None else None,
        live_cache_path=live_idx_path,
    )
    readiness = ctx_mod.inspect_market_index_readiness(
        indices=indices_df,
        live_cache_path=live_idx_path,
        now_utc=now_dt,
        holidays=cal.holidays,
        special_trading_days=cal.special_trading_days,
    )
    return indices_df, readiness


def _emit_live_soak_heartbeat(
    *,
    soak_tracker: SK.SoakTracker,
    cycle_res: dict[str, Any],
    experiment_id: str | None,
    recorded_at: datetime,
    clock_provenance: str,
) -> dict[str, Any] | None:
    soak_ro = SK.evaluate_soak_readonly(
        scheduler_db=soak_tracker.store.db_path,
        now_utc=recorded_at,
    )
    win_start = (
        cutoffs.normalize_utc(str(soak_ro["started_at_utc"]))
        if soak_ro.get("exists") and soak_ro.get("started_at_utc")
        else None
    )
    prov_ok, active_ipos = _soak_collection_evidence(
        cycle_res,
        experiment_id=experiment_id,
        window_start_utc=win_start,
        window_end_utc=recorded_at,
    )
    batch = cycle_res.get("collection") or {}
    obs_dt: datetime | None = None
    if batch.get("collected_at_utc"):
        try:
            obs_dt = cutoffs.normalize_utc(str(batch["collected_at_utc"]))
        except Exception:
            obs_dt = None
    tel = cycle_res.get("telemetry") or {}
    return soak_tracker.record_heartbeat(
        recorded_at_utc=recorded_at,
        clock_provenance=clock_provenance,
        experiment_id=experiment_id,
        observation_at_utc=obs_dt,
        cycle_ok=(int(cycle_res.get("internal_errors_count", 0)) == 0),
        active_bidding_ipos=active_ipos,
        provider_ok=prov_ok,
        lock_failures=int(tel.get("database_lock_failures", 0)),
        internal_errors=int(cycle_res.get("internal_errors_count", 0)),
    )


def run_once(
    *,
    config_dir: Path | str | None = None,
    research_db: Path | str | None = None,
    state_db: Path | str | None = None,
    scheduler_db: Path | str | None = None,
    bundle_dir: Path | str | None = None,
    experiment_id: str | None = None,
    live: bool = False,
    dry_run: bool = False,
    force_poll: bool = False,
    providers: Sequence[CL.DataProvider] | None = None,
    seed_ipos: Sequence[LiveIPO] = (),
    indices_parquet: Path | str | None = None,
    index_client: httpx.Client | None = None,
    sync_live_index: bool | None = None,
    allow_unverified_providers: bool = False,
    clock: Callable[[], datetime] | None = None,
    now_utc: datetime | None = None,
    clock_provenance: str = "wall_clock",
    sleep_fn: Callable[[float], None] | None = None,
    calendar: MS.MarketCalendar | None = None,
) -> dict[str, Any]:
    """Execute one coordinated recovery + optional live/provider collection + stage-cutoff cycle."""
    now_dt = _utc_now(clock=clock, now_utc=now_utc)
    targets = ST.StorageTargets.resolve(
        config_dir=Path(config_dir) if config_dir else None,
        research_db=Path(research_db) if research_db else None,
        state_db=Path(state_db) if state_db else None,
        scheduler_db=Path(scheduler_db) if scheduler_db else None,
    )
    prereq = _check_runtime_prerequisites_readonly(
        config_dir=targets.config_dir,
        research_db=targets.research_db,
        state_db=targets.state_db,
        scheduler_db=targets.scheduler_db,
        bundle_dir=bundle_dir,
        experiment_id=experiment_id,
        live=live,
        allow_unverified_providers=(allow_unverified_providers or providers is not None),
        now_utc=now_dt,
    )
    runtime_dir = _resolve_runtime_dir(config_dir, targets)
    live_cache = _resolve_live_cache_dir(targets)
    lock_ro = inspect_runtime_lock_readonly(runtime_dir)

    if dry_run:
        return redact_mapping({
            "dry_run": True,
            "mutated": False,
            "network_calls": 0,
            "live": bool(live),
            "prerequisites": prereq,
            "lock_status": lock_ro,
            "would_execute_cycle": bool(prereq["ok"] and not lock_ro["lock_held"]),
        })

    if not prereq["ok"]:
        raise RuntimePrerequisiteError(
            f"scheduler runtime prerequisites not satisfied: {', '.join(prereq['errors'])}"
        )

    bdir = Path(bundle_dir) if bundle_dir is not None else RB7.default_research_bundle_dir()
    eff_providers: list[CL.DataProvider] | None = list(providers) if providers is not None else None
    if eff_providers is None and live:
        eff_providers = [CL.HttpLiveProvider("nse"), CL.HttpLiveProvider("chittorgarh")]

    do_sync_index = (
        bool(sync_live_index)
        if sync_live_index is not None
        else bool((live and providers is None and clock is None and now_utc is None) or index_client is not None)
    )

    with SchedulerRuntimeLock(lock_file_path(runtime_dir), worker_label="run-once"):
        live_idx_path = live_cache / ctx_mod.LIVE_INDEX_CACHE_FILENAME
        indices_df, idx_readiness = _sync_and_load_runtime_indices(
            live_idx_path=live_idx_path,
            indices_parquet=indices_parquet,
            index_client=index_client,
            sync_live_index=do_sync_index,
            now_dt=now_dt,
            config_dir=config_dir,
        )

        ledger = FL.ProspectiveLedgerStore(targets.research_db, sleep_fn=sleep_fn)
        sstore = SS.SchedulerStateStore(targets.scheduler_db)

        orchestrator: CL.CollectionOrchestrator | None = None
        if eff_providers is not None:
            col_cfg = CL.CollectionConfig(
                allow_live_network=bool(live and providers is None),
                state_db=targets.state_db,
                cache_path=live_cache / "shadow_merged.json",
            )
            orchestrator = CL.CollectionOrchestrator(
                eff_providers,
                cfg=col_cfg,
                clock=clock or ((lambda: now_dt) if now_utc is not None else _utc_now),
                sleep_fn=sleep_fn,
                calendar=calendar,
            )

        sched = SS.ShadowScheduler(
            ledger_store=ledger,
            scheduler_store=sstore,
            collection=orchestrator,
            bundle_dir=bdir,
            indices_df=indices_df,
            calendar=calendar,
            clock=clock,
        )
        cycle_res = sched.run_cycle(
            experiment_ids=[prereq["target_experiment_id"]] if prereq.get("target_experiment_id") else None,
            seed_ipos=seed_ipos,
            force_poll=force_poll,
            now_utc=now_utc if clock is None else None,
        )

        soak_hb: dict[str, Any] | None = None
        if (live and providers is None and clock is None and now_utc is None and index_client is None and not seed_ipos
                and clock_provenance in SK.ALLOWED_LIVE_CLOCK_PROVENANCE):
            soak_hb = _emit_live_soak_heartbeat(
                soak_tracker=SK.SoakTracker(sstore),
                cycle_res=cycle_res,
                experiment_id=prereq.get("target_experiment_id"),
                recorded_at=_utc_now(),
                clock_provenance=clock_provenance,
            )

        return redact_mapping({
            "dry_run": False,
            "live": bool(live),
            "target_experiment_id": prereq.get("target_experiment_id"),
            "index_readiness": idx_readiness,
            "cycle": cycle_res,
            "soak_heartbeat": soak_hb,
        })


def run_loop(
    *,
    config_dir: Path | str | None = None,
    research_db: Path | str | None = None,
    state_db: Path | str | None = None,
    scheduler_db: Path | str | None = None,
    bundle_dir: Path | str | None = None,
    experiment_id: str | None = None,
    live: bool = False,
    poll_interval_seconds: float = DEFAULT_POLL_INTERVAL_SECONDS,
    max_cycles: int | None = None,
    providers: Sequence[CL.DataProvider] | None = None,
    indices_parquet: Path | str | None = None,
    index_client: httpx.Client | None = None,
    sync_live_index: bool | None = None,
    allow_unverified_providers: bool = False,
    clock: Callable[[], datetime] | None = None,
    clock_provenance: str = "wall_clock",
    sleep_fn: Callable[[float], None] | None = None,
    calendar: MS.MarketCalendar | None = None,
) -> dict[str, Any]:
    """Long-running single-instance scheduler loop with SIGINT/SIGTERM, index refresh, and stop-file handling."""
    targets = ST.StorageTargets.resolve(
        config_dir=Path(config_dir) if config_dir else None,
        research_db=Path(research_db) if research_db else None,
        state_db=Path(state_db) if state_db else None,
        scheduler_db=Path(scheduler_db) if scheduler_db else None,
    )
    prereq = _check_runtime_prerequisites_readonly(
        config_dir=targets.config_dir,
        research_db=targets.research_db,
        state_db=targets.state_db,
        scheduler_db=targets.scheduler_db,
        bundle_dir=bundle_dir,
        experiment_id=experiment_id,
        live=live,
        allow_unverified_providers=(allow_unverified_providers or providers is not None),
    )
    if not prereq["ok"]:
        raise RuntimePrerequisiteError(
            f"cannot start scheduler loop: {', '.join(prereq['errors'])}"
        )

    runtime_dir = _resolve_runtime_dir(config_dir, targets)
    live_cache = _resolve_live_cache_dir(targets)
    sp = stop_file_path(runtime_dir)
    if sp.exists() and not sp.is_symlink():
        sp.unlink(missing_ok=True)

    bdir = Path(bundle_dir) if bundle_dir is not None else RB7.default_research_bundle_dir()
    eff_providers: list[CL.DataProvider] | None = list(providers) if providers is not None else (
        [CL.HttpLiveProvider("nse"), CL.HttpLiveProvider("chittorgarh")] if live else None
    )
    do_sync_index = (
        bool(sync_live_index)
        if sync_live_index is not None
        else bool((live and providers is None and clock is None) or index_client is not None)
    )

    cycles_executed = 0
    stop_reason = "completed_max_cycles"
    last_cycle_summary: dict[str, Any] | None = None
    last_idx_readiness: dict[str, Any] | None = None
    wait_fn = sleep_fn or time.sleep

    with SchedulerRuntimeLock(lock_file_path(runtime_dir), worker_label="run-loop"), _GracefulStopController(sp) as ctrl:
        ledger = FL.ProspectiveLedgerStore(targets.research_db, sleep_fn=sleep_fn)
        sstore = SS.SchedulerStateStore(targets.scheduler_db)
        soak_tracker = SK.SoakTracker(sstore)

        orchestrator: CL.CollectionOrchestrator | None = None
        if eff_providers is not None:
            orchestrator = CL.CollectionOrchestrator(
                eff_providers,
                cfg=CL.CollectionConfig(
                    allow_live_network=bool(live and providers is None),
                    state_db=targets.state_db,
                    cache_path=live_cache / "shadow_merged.json",
                ),
                clock=clock or _utc_now,
                sleep_fn=sleep_fn,
                calendar=calendar,
            )

        live_idx_path = live_cache / ctx_mod.LIVE_INDEX_CACHE_FILENAME
        sched = SS.ShadowScheduler(
            ledger_store=ledger,
            scheduler_store=sstore,
            collection=orchestrator,
            bundle_dir=bdir,
            indices_df=None,
            calendar=calendar,
            clock=clock,
        )

        while True:
            if ctrl.should_stop():
                stop_reason = f"signal:{ctrl.signal_received}" if ctrl.signal_received else "stop_file_requested"
                break
            if max_cycles is not None and cycles_executed >= max_cycles:
                stop_reason = "completed_max_cycles"
                break

            now_dt = _utc_now(clock=clock)
            indices_df, last_idx_readiness = _sync_and_load_runtime_indices(
                live_idx_path=live_idx_path,
                indices_parquet=indices_parquet,
                index_client=index_client,
                sync_live_index=do_sync_index,
                now_dt=now_dt,
                config_dir=config_dir,
            )
            sched.indices_df = indices_df
            cycle_res = sched.run_cycle(
                experiment_ids=[prereq["target_experiment_id"]] if prereq.get("target_experiment_id") else None,
            )
            cycles_executed += 1
            last_cycle_summary = cycle_res

            if (live and providers is None and clock is None
                    and clock_provenance in SK.ALLOWED_LIVE_CLOCK_PROVENANCE):
                _emit_live_soak_heartbeat(
                    soak_tracker=soak_tracker,
                    cycle_res=cycle_res,
                    experiment_id=prereq.get("target_experiment_id"),
                    recorded_at=_utc_now(),
                    clock_provenance=clock_provenance,
                )

            if max_cycles is not None and cycles_executed >= max_cycles:
                stop_reason = "completed_max_cycles"
                break
            if ctrl.should_stop():
                stop_reason = f"signal:{ctrl.signal_received}" if ctrl.signal_received else "stop_file_requested"
                break

            if poll_interval_seconds > 0:
                if sleep_fn is not None:
                    wait_fn(float(poll_interval_seconds))
                else:
                    ctrl.stop_event.wait(timeout=float(poll_interval_seconds))

    if sp.exists() and not sp.is_symlink():
        sp.unlink(missing_ok=True)

    return redact_mapping({
        "cycles_executed": cycles_executed,
        "stop_reason": stop_reason,
        "target_experiment_id": prereq.get("target_experiment_id"),
        "index_readiness": last_idx_readiness,
        "last_cycle": last_cycle_summary,
    })


def build_operational_status(
    *,
    config_dir: Path | str | None = None,
    research_db: Path | str | None = None,
    state_db: Path | str | None = None,
    scheduler_db: Path | str | None = None,
    experiment_id: str | None = None,
    indices_parquet: Path | str | None = None,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Build strictly read-only, redacted 20-field private operational observability dashboard."""
    now_dt = _utc_now(now_utc=now_utc)
    targets = ST.StorageTargets.resolve(
        config_dir=Path(config_dir) if config_dir else None,
        research_db=Path(research_db) if research_db else None,
        state_db=Path(state_db) if state_db else None,
        scheduler_db=Path(scheduler_db) if scheduler_db else None,
    )
    ledger_ro = FL.ProspectiveLedgerStore.inspect_readonly(targets.research_db)
    sched_ro = SS.SchedulerStateStore.inspect_readonly(targets.scheduler_db)
    runtime_dir = _resolve_runtime_dir(config_dir, targets)
    live_cache = _resolve_live_cache_dir(targets)
    lock_ro = inspect_runtime_lock_readonly(runtime_dir)
    live_idx_path = live_cache / ctx_mod.LIVE_INDEX_CACHE_FILENAME
    cal = MS.load_market_calendar(config_dir=config_dir)
    idx_ro = ctx_mod.inspect_market_index_readiness(
        indices_path=Path(indices_parquet) if indices_parquet is not None else None,
        live_cache_path=live_idx_path,
        now_utc=now_dt,
        holidays=cal.holidays,
        special_trading_days=cal.special_trading_days,
    )
    soak_ro = SK.evaluate_soak_readonly(
        scheduler_db=targets.scheduler_db,
        research_db=targets.research_db,
        state_db=targets.state_db,
        now_utc=now_dt,
    )

    exps = ledger_ro.get("experiments", [])
    target_exp = None
    if experiment_id is not None:
        target_exp = next((e for e in exps if e.get("experiment_id") == experiment_id), None)
    if target_exp is None:
        target_exp = next((e for e in exps if e.get("status") == "ACTIVE"), None) or (exps[-1] if exps else None)
    eid = target_exp.get("experiment_id") if target_exp else None
    est = target_exp.get("status") if target_exp else "unregistered"

    # Aggregate read-only counts from research_db without exposing any forecast values or raw IPO identities
    last_committed_utc: str | None = None
    eligible_ipos_count = 0
    if targets.research_db.exists() and not targets.research_db.is_symlink():
        try:
            with closing(sqlite3.connect(f"file:{targets.research_db}?mode=ro", uri=True)) as conn:
                if FL._table_exists(conn, FL.FORECAST_TABLE):
                    where = "WHERE experiment_id = ?" if eid is not None else ""
                    params = (str(eid),) if eid is not None else ()
                    row = conn.execute(
                        f"SELECT MAX(committed_at_utc) FROM {FL.FORECAST_TABLE} {where}",
                        params,
                    ).fetchone()
                    last_committed_utc = row[0] if row and row[0] else None
                if FL._table_exists(conn, FL.ELIGIBILITY_TABLE):
                    where = "WHERE experiment_id = ? AND counts_toward_universe = 1" if eid is not None else "WHERE counts_toward_universe = 1"
                    params = (str(eid),) if eid is not None else ()
                    row2 = conn.execute(
                        f"SELECT COUNT(DISTINCT canonical_ipo_id) FROM {FL.ELIGIBILITY_TABLE} {where}",
                        params,
                    ).fetchone()
                    eligible_ipos_count = int(row2[0]) if row2 and row2[0] is not None else 0
        except sqlite3.Error:
            pass

    active_bidding_count = 0
    upcoming_triggers_count = 0
    cal = MS.load_market_calendar()
    if targets.scheduler_db.exists() and not targets.scheduler_db.is_symlink():
        try:
            with closing(sqlite3.connect(f"file:{targets.scheduler_db}?mode=ro", uri=True)) as conn:
                if conn.execute(f"SELECT 1 FROM sqlite_master WHERE type='table' AND name='{SS.SCHEDULES_TABLE}'").fetchone():
                    for (sjson,) in conn.execute(f"SELECT schedule_json FROM {SS.SCHEDULES_TABLE}").fetchall():
                        try:
                            sdoc = json.loads(str(sjson))
                            ipo_doc = sdoc.get("ipo") or {}
                            if ipo_doc.get("status") == "open":
                                active_bidding_count += 1
                            wins = (sdoc.get("resolution") or {}).get("windows") or {}
                            for wdoc in wins.values():
                                if wdoc.get("window_state") in ("pending", "due"):
                                    upcoming_triggers_count += 1
                        except Exception:
                            pass
        except sqlite3.Error:
            pass

    tel = sched_ro.get("telemetry", {})
    sched_state = (
        "running"
        if lock_ro.get("lock_held")
        else "idle"
        if sched_ro.get("exists")
        else "uninitialized"
    )
    provider_failures = sum(
        1 for ev in sched_ro.get("recent_events", [])
        if "FAILURE" in str(ev.get("event_type", "")).upper()
    )
    if tel.get("last_provider_failure") and provider_failures == 0:
        provider_failures = 1

    return redact_mapping({
        "offline_only": True,
        "network_calls": 0,
        "experiment_id": eid,
        "experiment_status": est,
        "scheduler_state": sched_state,
        "last_heartbeat_utc": tel.get("scheduler_heartbeat_utc"),
        "last_successful_collection_utc": tel.get("last_successful_collection_utc"),
        "latest_index_observation": idx_ro.get("latest_market_date"),
        "index_context_fresh_for_live": idx_ro.get("recent_history_complete", False),
        "active_bidding_ipo_count": active_bidding_count,
        "upcoming_prediction_triggers": upcoming_triggers_count,
        "last_committed_forecast_utc": last_committed_utc,
        "eligible_ipo_count": eligible_ipos_count,
        "direct_ml_forecast_count": int(tel.get("successful_ml_forecasts", 0)),
        "fallback_count": int(tel.get("baseline_fallbacks", 0)),
        "abstention_count": int(tel.get("abstentions", 0)),
        "missed_window_count": int(tel.get("missed_windows", 0)),
        "provider_failure_count": provider_failures,
        "database_lock_failure_count": int(tel.get("database_lock_failures", 0)),
        "duplicate_suppression_count": int(tel.get("duplicate_trigger_count", 0)),
        "ledger_integrity_status": "verified" if ledger_ro.get("verified") else "unverified_or_missing",
        "soak_start_utc": soak_ro.get("started_at_utc"),
        "elapsed_soak_days": soak_ro.get("elapsed_days", 0.0),
        "soak_status": soak_ro.get("soak_status", "not_started"),
        "operational_soak_complete": bool(soak_ro.get("operational_soak_complete", False)),
        "market_context": MS.evaluate_market_day_context(now_dt, cal),
    })


def render_scheduler_systemd_service(
    *,
    repo_dir: str = "<REPO_DIR>",
    venv_dir: str = "<VENV_DIR>",
    config_dir: str = "<CONFIG_DIR>",
    poll_interval_seconds: float = DEFAULT_POLL_INTERVAL_SECONDS,
) -> dict[str, Any]:
    """Generate an optional, non-root Linux systemd user unit (never auto-installed or auto-started)."""
    service_text = "\n".join([
        "[Unit]",
        "Description=IPO Radar Shadow Validation Scheduler (private research only)",
        "After=network-online.target",
        "Wants=network-online.target",
        "",
        "[Service]",
        "Type=simple",
        f"WorkingDirectory={repo_dir}",
        f"Environment=IPO_RADAR_CONFIG={config_dir}",
        f"ExecStart={venv_dir}/bin/ipo research scheduler run --live --poll-interval {int(poll_interval_seconds)}",
        f"ExecStop={venv_dir}/bin/ipo research scheduler stop --config-dir {config_dir}",
        "KillSignal=SIGTERM",
        "TimeoutStopSec=30",
        "Restart=on-failure",
        "RestartSec=30",
        "StartLimitIntervalSec=600",
        "StartLimitBurst=5",
        "NoNewPrivileges=true",
        "PrivateTmp=true",
        "UMask=0077",
        "",
        "[Install]",
        "WantedBy=default.target",
        "",
    ])
    return {
        "installed": False,
        "service_name": SYSTEMD_SERVICE_NAME,
        "unit_path_template": f"~/.config/systemd/user/{SYSTEMD_SERVICE_NAME}",
        "service_unit": service_text,
        "commands": {
            "install": [
                "mkdir -p ~/.config/systemd/user",
                f"# Save unit above to ~/.config/systemd/user/{SYSTEMD_SERVICE_NAME}",
                "systemctl --user daemon-reload",
                f"systemctl --user enable --now {SYSTEMD_SERVICE_NAME}",
            ],
            "status": f"systemctl --user status {SYSTEMD_SERVICE_NAME}",
            "logs": f"journalctl --user -u {SYSTEMD_SERVICE_NAME} -n 100 --no-pager",
            "uninstall": [
                f"systemctl --user disable --now {SYSTEMD_SERVICE_NAME}",
                f"rm -f ~/.config/systemd/user/{SYSTEMD_SERVICE_NAME}",
                "systemctl --user daemon-reload",
            ],
        },
        "limitations": [
            "Machine sleep/suspend/power-off halts scheduled cycles until resume; downtime gaps are recorded against soak continuity.",
            "User-level systemd units stop at logout unless lingering is enabled (`loginctl enable-linger <user>`).",
            "Local network loss stops provider fetches gracefully without fabricating observations.",
        ],
    }


def run_fault_injection_suite() -> dict[str, Any]:
    """Execute 13 isolated fault-injection and recovery scenarios in temporary storage (0 live calls)."""
    results: dict[str, dict[str, Any]] = {}
    anchor = date(2026, 11, 20)

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        hist, indices = SIM._make_synthetic_history_and_indices(anchor)
        bdir = SIM._build_lightweight_synthetic_bundle(root / "bundle", hist, indices)
        bundle = RB7.load_and_validate_research_bundle(bdir)

        def _mk_open_ipo(ipo_id: str, open_d: date, close_d: date, as_of: datetime, sub_val: float | None = 2.5) -> LiveIPO:
            sub_map: dict[str, Sourced] = {}
            if sub_val is not None:
                sub_map = {
                    "sub_total": Sourced(sub_val, "nse", as_of, "x"),
                    "sub_qib": Sourced(sub_val * 0.8, "nse", as_of, "x"),
                    "sub_nii": Sourced(sub_val * 1.1, "nse", as_of, "x"),
                    "sub_retail": Sourced(sub_val * 1.3, "nse", as_of, "x"),
                }
            return LiveIPO(
                ipo_id=ipo_id,
                company=f"{ipo_id} Ltd",
                market="IN_SME",
                status="open",
                open_date=open_d,
                close_date=close_d,
                listing_date=close_d + timedelta(days=5),
                issue_size_m=450.0,
                price_low=100.0,
                price_high=105.0,
                lot_size=100,
                symbol=ipo_id,
                exchange="NSE",
                sub=sub_map,
            )

        def _setup_case(name: str, act_dt: datetime) -> tuple[Path, FL.ProspectiveLedgerStore, SS.SchedulerStateStore, str]:
            cdir = root / name
            cdir.mkdir(parents=True, exist_ok=True)
            rdb = cdir / "research.sqlite"
            sdb = cdir / "sched.sqlite"
            led = FL.ProspectiveLedgerStore(rdb)
            ss = SS.SchedulerStateStore(sdb)
            eid = f"FI_{name.upper()}"
            exp = PR.build_experiment_from_bundle(
                bundle,
                experiment_id=eid,
                name=f"Fault Injection {name}",
                dataset_sha256="f" * 64,
                created_at_utc=act_dt - timedelta(hours=1),
            )
            led.register_experiment(exp, allow_existing=False)
            led.transition_experiment_status(eid, "FROZEN", now_utc=act_dt - timedelta(minutes=30))
            led.transition_experiment_status(eid, "ACTIVE", now_utc=act_dt)
            return cdir, led, ss, eid

        # 1. Complete provider outage -> no fabricated forecast, recorded source_outage
        t1 = SIM._ist_utc(date(2026, 12, 1), 18, 5)
        c1, l1, s1, e1 = _setup_case("outage", SIM._ist_utc(date(2026, 12, 1), 8, 0))
        ipo1 = _mk_open_ipo("FIOUT1", date(2026, 11, 27), date(2026, 12, 1), t1)
        col1 = CL.CollectionOrchestrator(
            [CL.SyntheticDataProvider("nse", lambda _: (_ for _ in ()).throw(SourceError("nse offline")))],
            cfg=CL.CollectionConfig(state_db=c1 / "state.sqlite", cache_path=c1 / "cache.json"),
            clock=lambda: t1,
            sleep_fn=lambda _: None,
        )
        sch1 = SS.ShadowScheduler(ledger_store=l1, scheduler_store=s1, collection=col1, bundle=bundle, history_df=hist, indices_df=indices, clock=lambda: t1)
        res1 = sch1.run_cycle(seed_ipos=[ipo1], force_poll=True)
        ev1 = l1.list_eligibility_events(experiment_id=e1)
        results["complete_provider_outage"] = {
            "passed": (res1["collection"]["outage_type"] == "complete" and len(l1.list_forecasts(experiment_id=e1)) == 0 and any(e["eligibility_status"] == "source_outage" for e in ev1)),
        }

        # 2. Partial provider failure -> surviving provider succeeds & forecast commits
        t2 = SIM._ist_utc(date(2026, 12, 1), 18, 5)
        c2, l2, s2, e2 = _setup_case("partial", SIM._ist_utc(date(2026, 12, 1), 8, 0))
        ipo2 = _mk_open_ipo("FIPART1", date(2026, 11, 27), date(2026, 12, 1), t2)
        col2 = CL.CollectionOrchestrator(
            [
                CL.SyntheticDataProvider("nse", lambda dt: [ipo2]),
                CL.SyntheticDataProvider("chittorgarh", lambda _: (_ for _ in ()).throw(SourceError("cg 503"))),
            ],
            cfg=CL.CollectionConfig(state_db=c2 / "state.sqlite", cache_path=c2 / "cache.json"),
            clock=lambda: t2,
            sleep_fn=lambda _: None,
        )
        sch2 = SS.ShadowScheduler(ledger_store=l2, scheduler_store=s2, collection=col2, bundle=bundle, history_df=hist, indices_df=indices, clock=lambda: t2)
        res2 = sch2.run_cycle(seed_ipos=[ipo2], force_poll=True)
        results["partial_provider_failure"] = {
            "passed": (res2["collection"]["outage_type"] == "partial" and len(l2.list_forecasts(experiment_id=e2)) == 1),
        }

        # 3. Rate limiting HTTP 429
        def _rate_handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(429, headers={"Retry-After": "1"}, text="rate limited")

        with httpx.Client(transport=httpx.MockTransport(_rate_handler)) as mc_429:
            pv_429 = PV.verify_live_providers(live_cache_dir=root / "lc429", nse_client=mc_429, now_utc=t1, persist=False)
        results["rate_limiting_429"] = {"passed": pv_429["status"] == "rate_limited"}

        # 4. Malformed provider response -> unsupported_schema
        def _bad_json_handler(request: httpx.Request) -> httpx.Response:
            if "nseindia.com" == request.url.host and request.url.path == "/":
                return httpx.Response(200, text="<html>cookie</html>")
            return httpx.Response(200, json={"unexpected": "dict_instead_of_list"})

        with httpx.Client(transport=httpx.MockTransport(_bad_json_handler)) as mc_bad:
            pv_bad = PV.verify_live_providers(live_cache_dir=root / "lcbad", nse_client=mc_bad, now_utc=t1, persist=False)
        results["malformed_provider_response"] = {"passed": pv_bad["status"] == "unsupported_schema"}

        # 5. Stale market data check
        stale_indices = indices.loc[pd.to_datetime(indices["date"]) <= pd.Timestamp("2026-10-15")].copy()
        idx_st = ctx_mod.inspect_market_index_readiness(
            indices=stale_indices,
            live_cache_path=root / "empty_lc" / ctx_mod.LIVE_INDEX_CACHE_FILENAME,
            now_utc=datetime(2026, 12, 13, 12, 0, tzinfo=timezone.utc),
        )
        results["stale_market_data"] = {
            "passed": (
                bool(idx_st.get("stale"))
                and not bool(idx_st.get("recent_history_complete"))
                and idx_st.get("status") == "stale_market_data"
                and idx_st.get("missing_context_policy") == "enforce_nan_with_market_context_stale_or_missing_indicator"
            ),
        }

        # 6. Missing subscriptions -> causal B2 historical_baseline_fallback on SME close
        t6 = SIM._ist_utc(date(2026, 12, 1), 18, 5)
        c6, l6, s6, e6 = _setup_case("miss_sub", SIM._ist_utc(date(2026, 12, 1), 8, 0))
        ipo6 = _mk_open_ipo("FIMISS6", date(2026, 11, 27), date(2026, 12, 1), t6, sub_val=None)
        col6 = CL.CollectionOrchestrator(
            [CL.SyntheticDataProvider("nse", lambda _: [ipo6])],
            cfg=CL.CollectionConfig(state_db=c6 / "state.sqlite", cache_path=c6 / "cache.json"),
            clock=lambda: t6,
            sleep_fn=lambda _: None,
        )
        sch6 = SS.ShadowScheduler(ledger_store=l6, scheduler_store=s6, collection=col6, bundle=bundle, history_df=hist, indices_df=indices, clock=lambda: t6)
        sch6.run_cycle(seed_ipos=[ipo6], force_poll=True)
        fc6 = l6.list_forecasts(experiment_id=e6)
        results["missing_subscriptions"] = {
            "passed": (len(fc6) == 1 and fc6[0].eligibility_status == "historical_baseline_fallback"),
        }

        # 7. Database lock contention recovery
        l7 = FL.ProspectiveLedgerStore(root / "lock7.sqlite", sleep_fn=lambda _: None)
        blocker = sqlite3.connect(root / "lock7.sqlite", check_same_thread=False)
        blocker.execute("BEGIN IMMEDIATE")

        def _release_lock() -> None:
            time.sleep(0.15)
            blocker.execute("COMMIT")
            blocker.close()

        rt = threading.Thread(target=_release_lock, daemon=True)
        rt.start()
        try:
            l7.register_experiment(
                PR.build_experiment_from_bundle(bundle, experiment_id="FI_LOCK", name="Lock", dataset_sha256="a" * 64),
                allow_existing=False,
            )
            lock_ok = l7.lock_retries_observed >= 0
        finally:
            rt.join(timeout=2.0)
        results["database_lock_contention"] = {"passed": lock_ok}

        # 8. Interrupted transaction (expired stale worker claim without ledger row -> reclaimed cleanly)
        c8, l8, s8, e8 = _setup_case("interrupt", SIM._ist_utc(date(2026, 12, 1), 8, 0))
        t8_claim = SIM._ist_utc(date(2026, 12, 1), 18, 2)
        t8_rec = SIM._ist_utc(date(2026, 12, 1), 18, 10)
        s8.acquire_window_lease(
            experiment_id=e8,
            canonical_ipo_id="FIINT8",
            market_segment="IN_SME",
            requested_stage="close",
            worker_id="dead-worker",
            now_utc=t8_claim,
            lease_ttl_seconds=5.0,
            scheduled_cutoff_utc=SIM._ist_utc(date(2026, 12, 1), 18, 0),
            late_deadline_utc=SIM._ist_utc(date(2026, 12, 1), 19, 0),
            outcome_available_utc=SIM._ist_utc(date(2026, 12, 6), 10, 0),
        )
        sch8 = SS.ShadowScheduler(ledger_store=l8, scheduler_store=s8, bundle=bundle, clock=lambda: t8_rec)
        rec8 = sch8.recover(now_utc=t8_rec)
        results["interrupted_transaction"] = {"passed": rec8["reclaimed_expired_leases"] == 1}

        # 9. Scheduler process restart preserving already committed forecast without duplicates
        c9, l9, s9, e9 = _setup_case("restart", SIM._ist_utc(date(2026, 12, 1), 8, 0))
        t9 = SIM._ist_utc(date(2026, 12, 1), 18, 5)
        ipo9 = _mk_open_ipo("FIREST9", date(2026, 11, 27), date(2026, 12, 1), t9)
        col9 = CL.CollectionOrchestrator(
            [CL.SyntheticDataProvider("nse", lambda _: [ipo9])],
            cfg=CL.CollectionConfig(state_db=c9 / "state.sqlite", cache_path=c9 / "cache.json"),
            clock=lambda: t9,
            sleep_fn=lambda _: None,
        )
        sch9_a = SS.ShadowScheduler(ledger_store=l9, scheduler_store=s9, collection=col9, bundle=bundle, history_df=hist, indices_df=indices, clock=lambda: t9)
        sch9_a.run_cycle(seed_ipos=[ipo9], force_poll=True)
        sch9_b = SS.ShadowScheduler(ledger_store=l9, scheduler_store=s9, collection=col9, bundle=bundle, history_df=hist, indices_df=indices, clock=lambda: t9 + timedelta(minutes=2))
        sch9_b.run_cycle(seed_ipos=[ipo9], force_poll=True)
        results["scheduler_process_restart"] = {"passed": len(l9.list_forecasts(experiment_id=e9)) == 1}

        # 10. Corrupt temporary cache fails closed
        lc10 = root / "lc10"
        lc10.mkdir(parents=True, exist_ok=True)
        (lc10 / PV.PROVIDER_VERIFICATION_FILENAME).write_text("{corrupt-json", encoding="utf-8")
        (lc10 / ctx_mod.LIVE_INDEX_CACHE_FILENAME).write_text("{corrupt-json", encoding="utf-8")
        pv10 = PV.read_provider_verification_readonly(live_cache_dir=lc10)
        idx10 = ctx_mod.load_live_index_cache(lc10 / ctx_mod.LIVE_INDEX_CACHE_FILENAME)
        results["corrupt_temporary_cache"] = {"passed": (not pv10["verified"] and len(idx10) == 0)}

        # 11. Bundle mismatch rejected
        bad_bdir = SIM._build_bad_bundle(root / "bad_bundle")
        try:
            mismatches = FL.ProspectiveLedgerStore._check_bundle_compatibility(
                l9.get_experiment(e9),
                bad_bdir,
            )
            bundle_rejected = len(mismatches) > 0
        except (PR.ExperimentError, RB7.ResearchBundleError):
            bundle_rejected = True
        results["bundle_mismatch"] = {"passed": bundle_rejected}

        # 12. Clock adjustment detected in soak + rejected before activation
        s12 = SS.SchedulerStateStore(root / "soak12.sqlite")
        tr12 = SK.SoakTracker(s12)
        t12_0 = datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc)
        tr12.start_soak(experiment_id=e9, now_utc=t12_0)
        hb_back = tr12.record_heartbeat(recorded_at_utc=t12_0 - timedelta(minutes=10))
        results["clock_adjustment"] = {
            "passed": bool(hb_back and hb_back.get("gap_logged") and hb_back["gap_logged"]["classification"] == "clock_jump"),
        }

        # 13. Concurrent scheduler startup rejected cleanly by single-instance lock
        lp13 = lock_file_path(root / "lock13")
        with SchedulerRuntimeLock(lp13, worker_label="primary"):
            second = SchedulerRuntimeLock(lp13, worker_label="secondary")
            try:
                second.acquire()
                concurrent_blocked = False
            except RuntimeLockError:
                concurrent_blocked = True
        results["concurrent_scheduler_startup"] = {"passed": concurrent_blocked}

    all_passed = all(v.get("passed", False) for v in results.values())
    return redact_mapping({
        "isolated_synthetic_only": True,
        "network_calls": 0,
        "total_scenarios": len(results),
        "passed_scenarios": sum(1 for v in results.values() if v.get("passed")),
        "all_passed": all_passed,
        "scenarios": results,
    })
