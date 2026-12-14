"""Use-cases that several commands share: build the dashboard view, and run one alert cycle.

No terminal output happens here. Commands decide how to show what these return.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import pandas as pd

from ipo_radar.alerts import daemon
from ipo_radar.alerts.engine import IST
from ipo_radar.cli import backend, match
from ipo_radar.cli.analysis import Analysis, build_analysis, newest_reading, predict_all
from ipo_radar.schema import (
    CONTRACT_VERSION,
    AliasQuarantine,
    CacheStatus,
    ModelStatus,
    Prediction,
    TimelineContract,
)


STATUS_ORDER = {"open": 0, "upcoming": 1, "allotment": 2, "closed": 2, "listing_today": 3, "listed": 4}


@dataclass
class View:
    now: datetime
    live: backend.LiveResult
    analyses: list[Analysis]
    preds: dict[str, Prediction]
    model_message: str | None         # why there are no predictions; None when predictions exist
    model_version: str | None
    prediction_errors: list[str] = field(default_factory=list)
    data_as_of: datetime | None = None
    history_note: str | None = None
    model_status: ModelStatus | None = None
    cache_status: CacheStatus = field(default_factory=CacheStatus)
    quarantined_aliases: list[AliasQuarantine] = field(default_factory=list)
    snapshot_diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass
class AlertOutcome:
    status: str                       # ran | no_notifier | skipped
    note: str = ""
    run: daemon.RunResult | None = None


def load_history_or_note() -> tuple[pd.DataFrame | None, str | None]:
    """The past-IPO table, or None plus the line that says why it is missing. Never raises."""
    try:
        return backend.load_history(), None
    except backend.HistoryMissing:
        return None, "no history yet: percentiles need `ipo data build`"
    except Exception as exc:  # a corrupt file must not stop the live dashboard
        return None, f"history unreadable ({type(exc).__name__}): rebuild it with `ipo data build`"


def build_view(*, refresh: bool, predict: bool = True) -> View:
    """Live data, predictions and analyses for every IPO, in one place so every command agrees."""
    now = datetime.now(IST)
    live = backend.load_live(refresh=refresh)
    history, history_note = load_history_or_note()
    preds: dict[str, Prediction] = {}
    errors: list[str] = []
    predictor, m_status = backend.model_status(predict=predict)
    model_message = m_status.message
    version = m_status.version
    unused: dict[str, str] = dict(m_status.unused_stages)
    if predictor is not None:
        preds, errors = predict_all(predictor.predict, live.ipos)
    analyses = [build_analysis(ipo, preds.get(ipo.ipo_id), now=now, history=history, unused=unused)
                for ipo in live.ipos]
    analyses.sort(key=lambda a: (STATUS_ORDER.get(a.status, 9), a.company))
    snap_diag = backend.snapshot_stats()
    return View(
        now=now, live=live, analyses=analyses, preds=preds, model_message=model_message,
        model_version=version, prediction_errors=errors, data_as_of=newest_reading(live.ipos),
        history_note=history_note, model_status=m_status, cache_status=live.cache,
        quarantined_aliases=list(live.quarantined_aliases), snapshot_diagnostics=snap_diag,
    )


def build_timeline(query: str, *, view: View | None = None) -> tuple[View, match.Resolution, TimelineContract | None]:
    """Resolve `query` cleanly from cached/live state (no network force, no alerts) and return snapshot timeline."""
    resolved_view = view if view is not None else build_view(refresh=False, predict=False)
    if resolved_view.live.error and not resolved_view.live.ipos:
        return resolved_view, match.Resolution(None, False, []), None
    res = match.resolve(query, resolved_view.live.ipos)
    if res.match is None or res.ambiguous:
        return resolved_view, res, None
    ipo = res.match
    from ipo_radar.cli.workflows import disclose_readings
    events = disclose_readings(backend.snapshot_events(ipo.ipo_id), resolved_view.now)
    gaps = backend.snapshot_coverage_gaps(ipo.ipo_id)
    now = datetime.now(IST)
    contract = TimelineContract(
        contract_version=CONTRACT_VERSION,
        schema_version=CONTRACT_VERSION,
        ipo_id=ipo.ipo_id,
        company=ipo.company,
        symbol=ipo.symbol,
        market=ipo.market,
        status=ipo.status,
        reading_count=len(events),
        readings=events,
        coverage_gaps=gaps,
        stale=resolved_view.cache_status.stale,
        age_seconds=resolved_view.cache_status.age_seconds,
        source="sqlite_snapshots",
        generated_at=now.isoformat(),
    )
    return resolved_view, res, contract


def send_alerts(view: View) -> AlertOutcome:
    """Evaluate and deliver alerts for the view. With no notifier configured nothing is evaluated or recorded."""
    channels = backend.notifiers()
    if not channels:
        return AlertOutcome("no_notifier", "no notifier configured: run `ipo alerts setup` to get phone alerts")
    run = backend.alert_cycle(view.live.ipos, lambda ipo: view.preds.get(ipo.ipo_id), channels)
    return AlertOutcome("ran", run=run)
