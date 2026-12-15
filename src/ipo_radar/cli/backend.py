"""The only module that reads the network, the live cache, the history file, the alert state or the optional
model package. Commands reach it through `service`; tests replace these functions with fakes.

A failure becomes a value (an error string, a status, a ModelUnavailable message) rather than a crash, so the
terminal always has something honest to show.
"""
from __future__ import annotations

import importlib
import re
import sqlite3
import subprocess
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from ipo_radar import config
from ipo_radar.alerts import daemon, notify
from ipo_radar.alerts.notify import Alert, Notifier
from ipo_radar.cli.analysis import SourceStatus
from ipo_radar.cli.model_rules import unused_stages
from ipo_radar.errors import SourceError
from ipo_radar.live import health as live_health
from ipo_radar.live import merge, snapshots
from ipo_radar.redact import redact_diagnostic
from ipo_radar.schema import AliasQuarantine, CacheStatus, LiveIPO, ModelStatus, Prediction

LIVE_MAX_AGE_S = 300   # `ipo live` and `ipo show` reuse the merged cache up to this age, then fetch again
NOT_TRAINED = "model not trained yet: run `ipo train`"
SOURCES = ("nse", "chittorgarh")
TIMER_NAME = f"{daemon.SERVICE_NAME}.timer"
_UNAVAILABLE = re.compile(r"^(nse|chittorgarh) unavailable: (.*)$")


class ModelUnavailable(Exception):
    """The model cannot predict: not trained yet, or it failed to load. The message is shown as is."""


class HistoryMissing(Exception):
    """data/processed/ipos.parquet has not been built yet."""


@dataclass
class LiveResult:
    ipos: list[LiveIPO]
    health: list[SourceStatus]
    error: str | None = None   # set only when no IPO data could be fetched at all
    cache: CacheStatus = field(default_factory=CacheStatus)
    quarantined_aliases: list[AliasQuarantine] = field(default_factory=list)
    source_metrics: dict[str, dict[str, Any]] = field(default_factory=dict)


@dataclass
class Predictor:
    predict: Callable[[LiveIPO], Prediction]
    version: str | None
    trained_at: str | None = None   # ISO timestamp from the bundle
    n_rows: int | None = None       # IPOs the bundle was trained on
    not_used: dict[str, str] = field(default_factory=dict)  # stage -> 'worse than the median' caveat reason


def health_from(ipos: list[LiveIPO], metrics: dict[str, dict[str, Any]] | None = None) -> list[SourceStatus]:
    """Source status from warnings + source fetch metrics. A source is down when any IPO says so.

    With an empty list there is nothing to check against, so the status is 'unknown', not 'ok'.
    """
    down: dict[str, str] = {}
    for ipo in ipos:
        for warning in ipo.warnings:
            match = _UNAVAILABLE.match(warning)
            if match:
                down.setdefault(match.group(1), redact_diagnostic(match.group(2)))
    out = []
    for name in SOURCES:
        m = (metrics or {}).get(name, {})
        latency = m.get("latency_ms")
        rows = m.get("row_count")
        parser_failures = int(m.get("parser_failures", 0) or 0)
        if name in down:
            out.append(SourceStatus(name, "down", down[name], latency_ms=latency, row_count=rows,
                                    parser_failures=parser_failures))
        elif ipos:
            out.append(SourceStatus(name, "ok", latency_ms=latency, row_count=rows,
                                    parser_failures=parser_failures))
        else:
            out.append(SourceStatus(name, "unknown", "no IPOs listed to check against",
                                    latency_ms=latency, row_count=rows, parser_failures=parser_failures))
    return out


def load_live(refresh: bool) -> LiveResult:
    """refresh=True goes to the network. refresh=False reuses the merged cache while it is fresh, with stale fallback."""
    try:
        state = merge.fetch_state(use_cache=not refresh, ttl_seconds=LIVE_MAX_AGE_S, allow_stale_fallback=True)
    except SourceError as exc:
        err = redact_diagnostic(str(exc))
        return LiveResult(
            [], [], err,
            cache=CacheStatus(state="unavailable", mode="error", stale=True, stale_reason=err),
        )
    return LiveResult(
        state.ipos,
        health_from(state.ipos, state.source_metrics),
        error=None,
        cache=state.cache_status,
        quarantined_aliases=state.quarantined_aliases,
        source_metrics=state.source_metrics,
    )


_MODEL_FAIL_CACHE: dict[tuple[str, int, int, int], str] = {}
_HISTORY_CACHE: dict[tuple[str, int, int], pd.DataFrame] = {}


def predictor() -> Predictor:
    """The model's predict function, or ModelUnavailable. The model package is written separately, so its
    absence is normal and reported as 'not trained yet'; any other import or load error is reported as such."""
    try:  # import_module, not `from ... import`: the latter reports a missing submodule with the parent's name
        model_predict = importlib.import_module("ipo_radar.model.predict")
    except ImportError as exc:
        missing = isinstance(exc, ModuleNotFoundError) and exc.name == "ipo_radar.model.predict"
        message = NOT_TRAINED if missing else f"model failed to load: {type(exc).__name__}"
        raise ModelUnavailable(message) from exc

    bundle_file = Path(config.MODELS) / "bundle.joblib"
    cache_key: tuple[str, int, int, int] | None = None
    if bundle_file.exists():
        try:
            st = bundle_file.stat()
            cache_key = (str(bundle_file), st.st_mtime_ns, st.st_size, id(model_predict.load_model))
            cached_err = _MODEL_FAIL_CACHE.get(cache_key)
            if cached_err is not None:
                raise ModelUnavailable(cached_err)
        except OSError:
            cache_key = None

    try:
        loaded = model_predict.load_model()
    except FileNotFoundError as exc:
        detail = redact_diagnostic(str(exc))
        lower = detail.lower()
        if not bundle_file.exists() or detail.startswith("no trained model at"):
            raise ModelUnavailable(NOT_TRAINED) from exc
        if any(k in lower for k in ("retired", "incompatible", "contract version", "another feature set", "not a model bundle")):
            if cache_key is not None:
                _MODEL_FAIL_CACHE[cache_key] = detail
            raise ModelUnavailable(detail) from exc
        raise ModelUnavailable(NOT_TRAINED) from exc
    except Exception as exc:
        err = redact_diagnostic(f"model failed to load: {type(exc).__name__}: {exc}")
        if cache_key is not None:
            _MODEL_FAIL_CACHE[cache_key] = err
        raise ModelUnavailable(err) from exc
    if loaded is None:
        raise ModelUnavailable(NOT_TRAINED)
    version = getattr(loaded, "version", None)
    trained_at = getattr(loaded, "trained_at", None)
    n_rows = getattr(loaded, "n_rows", None)
    return Predictor(model_predict.predict, version if isinstance(version, str) else None,
                     trained_at if isinstance(trained_at, str) else None,
                     n_rows if isinstance(n_rows, int) else None, unused_stages(loaded))


def model_status(*, predict: bool = True) -> tuple[Predictor | None, ModelStatus]:
    """Return `(predictor, structured ModelStatus)` honoring patched `backend.predictor()`."""
    if not predict:
        msg = "predictions skipped (--no-predict)"
        return None, ModelStatus(available=False, status="skipped", reason=msg, message=msg)
    try:
        pred = predictor()
    except ModelUnavailable as exc:
        msg = redact_diagnostic(str(exc))
        lower = msg.lower()
        if msg == NOT_TRAINED or "no trained model" in lower:
            st = "missing"
        elif any(k in lower for k in ("incompatible", "retired", "gmp", "schema", "contract version", "feature set", "not a model bundle")):
            st = "incompatible"
        elif "not trained" in lower:
            st = "missing"
        else:
            st = "error"
        return None, ModelStatus(available=False, status=st, reason=msg, message=msg)
    status = "partial" if pred.not_used else "ready"
    return pred, ModelStatus(
        available=True,
        status=status,
        version=pred.version,
        trained_at=pred.trained_at,
        n_rows=pred.n_rows,
        reason=None,
        message=None,
        unused_stages=dict(pred.not_used),
    )


def snapshot_events(ipo_id: str, *, as_of: datetime | None = None) -> list[dict[str, Any]]:
    """Chronological snapshot readings for `ipo_id` from SQLite."""
    return snapshots.read_events(ipo_ids=[ipo_id], as_of=as_of)


def snapshot_coverage_gaps(ipo_id: str | None = None) -> list[dict[str, Any]]:
    """Explicit snapshot coverage gaps from SQLite, optionally filtered to one IPO."""
    gaps = snapshots.detect_coverage_gaps()
    if ipo_id is None:
        return gaps
    return [g for g in gaps if g.get("ipo_id") == ipo_id]


def snapshot_stats() -> dict[str, Any]:
    """Lightweight read-only snapshot row and gap counts for local diagnostics."""
    path = Path(config.STATE_DB)
    if not path.exists():
        return {"rows": 0, "issues": 0, "coverage_gaps": 0}
    try:
        with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True)) as conn:
            row = conn.execute(f"SELECT COUNT(*), COUNT(DISTINCT ipo_id) FROM {snapshots.TABLE}").fetchone()
            rows = int(row[0]) if row else 0
            issues = int(row[1]) if row else 0
    except sqlite3.Error:
        return {"rows": 0, "issues": 0, "coverage_gaps": 0}
    try:
        gap_count = len(snapshots.detect_coverage_gaps(db_path=path))
    except sqlite3.Error:
        gap_count = 0
    return {"rows": rows, "issues": issues, "coverage_gaps": gap_count}


def model_files() -> list[Path]:
    return sorted(config.MODELS.glob("*.joblib")) if config.MODELS.exists() else []


def history_mtime() -> float | None:
    path = config.IPOS_PARQUET
    return path.stat().st_mtime if path.exists() else None


def load_history() -> pd.DataFrame:
    path = config.IPOS_PARQUET
    if not path.exists():
        raise HistoryMissing(str(path))
    st = path.stat()
    key = (str(path), st.st_mtime_ns, st.st_size)
    cached = _HISTORY_CACHE.get(key)
    if cached is not None:
        return cached
    df = pd.read_parquet(path)
    if len(_HISTORY_CACHE) >= 4:
        _HISTORY_CACHE.clear()
    _HISTORY_CACHE[key] = df
    return df


_DEFAULT_LOAD_HISTORY = load_history


def load_training_history() -> pd.DataFrame:
    """Load and validate the configured training dataset; respects test monkeypatches of `load_history`."""
    if load_history is not _DEFAULT_LOAD_HISTORY:
        return load_history()
    path = config.IPOS_PARQUET
    if not path.exists():
        raise HistoryMissing(str(path))
    from ipo_radar.data.label_audit import load_training_parquet

    return load_training_parquet(path)


def notifiers() -> list[Notifier]:
    return notify.build_notifiers()


def alert_cycle(ipos: list[LiveIPO], predict_fn: Callable[[LiveIPO], Prediction | None],
                channels: list[Notifier]) -> daemon.RunResult:
    """One alert cycle over data already fetched: evaluate, send, record. Same rules as `ipo alerts run-once`."""
    return daemon.run_once(lambda: ipos, predict_fn, notifiers=channels)  # type: ignore[arg-type]


def send_test(channels: list[Notifier], alert: Alert) -> list[notify.DispatchResult]:
    return notify.dispatch([alert], channels)


def save_alerts(*, topic: str | None, ntfy_server: str | None, telegram_bot_token: str | None,
                telegram_chat_id: str | int | None) -> str | None:
    """Write the alert settings to the user config (mode 600). Returns the ntfy topic in effect."""
    return notify.save_alert_config(topic, ntfy_server=ntfy_server, telegram_bot_token=telegram_bot_token,
                                    telegram_chat_id=telegram_chat_id)


def recent_alerts(limit: int = 10) -> list[tuple[str, str]] | None:
    """Last alerts marked sent, newest first. None when the state file cannot be read."""
    if not config.STATE_DB.exists():
        return []
    try:
        with closing(sqlite3.connect(f"file:{config.STATE_DB}?mode=ro", uri=True)) as conn:
            rows = conn.execute(
                "SELECT sent_at, title FROM sent_alerts ORDER BY sent_at DESC LIMIT ?", (limit,)
            ).fetchall()
    except sqlite3.OperationalError as exc:
        # The alert tables are created on the first alert run; the file may exist earlier (live snapshots).
        return [] if "no such table" in str(exc) else None
    except sqlite3.Error:
        return None
    return [(str(sent), str(title)) for sent, title in rows]


def check_sources() -> list[live_health.SourceHealth]:
    return live_health.check_sources()


def systemd_dir() -> Path:
    return Path.home() / ".config" / "systemd" / "user"


def systemctl(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["systemctl", "--user", *args], capture_output=True, text=True, timeout=60, check=False)
