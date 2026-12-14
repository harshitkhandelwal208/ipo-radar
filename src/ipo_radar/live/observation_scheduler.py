"""Private observation polling only; no experiment, forecast, alert or promotion paths."""
from __future__ import annotations

try:
    import fcntl
except ImportError:  # Windows: read-only commands and imports remain available.
    fcntl = None
import json
import itertools
import math
import os
import signal
import threading
from dataclasses import replace
from datetime import datetime, time, timezone
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo

from ipo_radar import config
from ipo_radar.model.scheduler import MarketCalendar, NSE_2026_HOLIDAYS, load_market_calendar

LOCK_NAME = "observation_scheduler.lock"
STOP_NAME = "observation_scheduler.stop"


def _root(config_dir: Path | None) -> Path:
    return Path(config_dir) if config_dir is not None else config.CONFIG_DIR


def _require_posix_locking() -> None:
    if fcntl is None:
        raise RuntimeError("Observation scheduler locking requires POSIX flock; unavailable on this platform")


def _open(path: Path, flags: int) -> int:
    _require_posix_locking()
    return os.open(path, flags | os.O_NOFOLLOW, 0o600)


def scheduler_status(*, config_dir: Path | None = None) -> dict[str, Any]:
    """Inspect existing files without creating storage or changing lock metadata."""
    root = _root(config_dir)
    held, metadata = False, None
    path = root / LOCK_NAME
    if path.is_symlink():
        raise ValueError("unsafe observation scheduler lock symlink")
    if path.exists():
        fd = _open(path, os.O_RDONLY)
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                fcntl.flock(fd, fcntl.LOCK_UN)
            except BlockingIOError:
                held = True
            try:
                metadata = json.loads(os.read(fd, 65536))
            except (ValueError, UnicodeError):
                pass
        finally:
            os.close(fd)
    return {"running": held, "lock_held": held, "metadata": metadata,
            "stop_requested": (root / STOP_NAME).exists(), "read_only": True,
            "mutated": False, "network_calls": 0, "collection_mode": "MODE_C_OBSERVATION_ONLY",
            "forecasts_generated": 0, "promotion_decision": "none"}


def request_stop(*, config_dir: Path | None = None) -> dict[str, Any]:
    status = scheduler_status(config_dir=config_dir)
    if status["running"]:
        fd = _open(_root(config_dir) / STOP_NAME, os.O_WRONLY | os.O_CREAT | os.O_TRUNC)
        os.close(fd)
    return {**status, "read_only": False, "mutated": status["running"],
            "stop_requested": status["running"]}


def polling_window(now: datetime, calendar: MarketCalendar) -> bool:
    local = now.astimezone(ZoneInfo("Asia/Kolkata"))
    return calendar.is_trading_day(local.date()) and time(9) <= local.time() < time(17)


def run_scheduler(*, live: bool = False, provider: str = "all", config_dir: Path | None = None,
                  db_path: Path | None = None, poll_interval: float = 300,
                  max_cycles: int | None = 1, clock: Callable[[], datetime] | None = None,
                  wait: Callable[[float], Any] | None = None,
                  collect: Callable[..., dict] | None = None,
                  calendar: MarketCalendar | None = None) -> dict[str, Any]:
    """Run a foreground loop with an optional iteration bound and graceful shutdown.

    The persistent flock inode is deliberately never unlinked, preventing restart
    races. Each collection additionally acquires the shared primary runtime lock.
    """
    _require_posix_locking()
    if not live:
        raise ValueError("observation polling requires explicit --live")
    if provider not in {"nse", "chittorgarh", "all"}:
        raise ValueError("provider must be nse, chittorgarh or all")
    if not math.isfinite(poll_interval) or poll_interval < 300:
        raise ValueError("poll interval must be finite and at least 300 seconds")
    if max_cycles is not None and not 1 <= max_cycles <= 10000:
        raise ValueError("max cycles must be between 1 and 10000")
    if collect is None:
        from ipo_radar.live.observations import collect_observations
        collect = collect_observations
    root = _root(config_dir)
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd = _open(root / LOCK_NAME, os.O_RDWR | os.O_CREAT)
    event = threading.Event()
    previous = {}
    stopped = False
    results, skipped, iterations = [], 0, 0
    completed = 0
    network_total: int | None = 0
    counters = {key: 0 for key in ("attempted_requests", "successful_requests", "failed_requests",
                "observations_received", "observations_inserted", "observations_deduplicated",
                "observations_revised", "observations_rejected", "stale_observations",
                "missing_timestamp_count", "coverage_records_written")}
    errors, warnings = [], []
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("observation scheduler already running") from exc
        os.fchmod(fd, 0o600)
        stop_path = root / STOP_NAME
        if stop_path.is_symlink():
            raise ValueError("unsafe observation stop symlink")
        stop_path.unlink(missing_ok=True)
        os.ftruncate(fd, 0)
        os.write(fd, json.dumps({"pid": os.getpid(), "provider": provider,
                               "started_at_utc": datetime.now(timezone.utc).isoformat()}).encode())
        if threading.current_thread() is threading.main_thread():
            for sig in (signal.SIGINT, signal.SIGTERM):
                previous[sig] = signal.signal(sig, lambda *_: event.set())
        if calendar is None:
            configured = load_market_calendar(config_dir=root)
            calendar = replace(configured, holidays=configured.holidays | NSE_2026_HOLIDAYS)
        clock = clock or (lambda: datetime.now(timezone.utc))
        for iteration in itertools.count():
            if max_cycles is not None and iteration >= max_cycles:
                break
            if event.is_set() or stop_path.exists():
                stopped = True
                break
            iterations += 1
            if polling_window(clock(), calendar):
                result = collect(live=True, provider=provider, config_dir=root, db_path=db_path)
                completed += 1
                results.append(result)
                del results[:-10]
                calls = result.get("network_calls")
                network_total = (network_total + calls) if isinstance(calls, int) and network_total is not None else None
                for key in counters:
                    counters[key] += result.get(key, 0)
                errors.extend(result.get("errors", []))
                warnings.extend(result.get("warnings", []))
                del errors[:-20]
                del warnings[:-20]
            else:
                skipped += 1
            if max_cycles is None or iteration + 1 < max_cycles:
                # One-second slices make a separate `stop` promptly observable.
                remaining = poll_interval
                while remaining > 0 and not event.is_set() and not stop_path.exists():
                    duration = min(1.0, remaining)
                    (wait or event.wait)(duration)
                    remaining -= duration
        stopped = stopped or event.is_set() or stop_path.exists()
        return {"collection_mode": "MODE_C_OBSERVATION_ONLY", "provider": provider,
                "iterations": iterations, "cycles_completed": completed, **counters,
                "skipped_outside_session": skipped, "stopped": stopped, "recent_cycles": results,
                "cycles_retained": len(results), "max_cycles": max_cycles,
                "network_calls": network_total,
                "research_experiment_active": "unknown", "forecasts_generated": 0,
                "promotion_decision": "none", "errors": errors, "warnings": warnings}
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
        os.close(fd)
