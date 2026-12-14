"""Observation CLI and scheduler checks confined to temporary storage and injected fakes."""
from __future__ import annotations

import json
import os
from datetime import date, datetime, timezone
from pathlib import Path

import pytest
from typer.testing import CliRunner

from ipo_radar.cli.app import app
from ipo_radar.live import observation_scheduler as sch
from ipo_radar.model.scheduler import MarketCalendar

runner = CliRunner()
MONDAY = datetime(2026, 12, 14, 6, 30, tzinfo=timezone.utc)


def invoke(*args):
    result = runner.invoke(app, ["research", "observations", *map(str, args)])
    assert result.exit_code == 0, result.output
    return json.loads(result.output)


@pytest.mark.parametrize("command", ["status", "health", "coverage", "verify", "history", "scheduler-status", "stop"])
def test_missing_store_reads_and_idle_stop_create_nothing(tmp_path, monkeypatch, command):
    from ipo_radar.live import observations
    def forbidden(*args, **kwargs):
        raise AssertionError("offline command must not fetch")
    monkeypatch.setattr(observations.nse, "fetch", forbidden)
    monkeypatch.setattr(observations.chittorgarh, "fetch", forbidden)
    config_dir = tmp_path / "missing"
    extra = ["--ipo-id", "example"] if command == "history" else []
    result = runner.invoke(app, ["research", "observations", command, "--config-dir", str(config_dir), "--json", *extra])
    assert result.exit_code == (1 if command == "verify" else 0), result.output
    payload = json.loads(result.output)
    assert payload["network_calls"] == 0
    assert payload["forecasts_generated"] == 0
    assert payload["promotion_decision"] == "none"
    assert not config_dir.exists()


@pytest.mark.parametrize("command", ["collect", "run-once", "run"])
def test_live_authorization_required_before_writes(tmp_path, command):
    path = tmp_path / "missing"
    result = runner.invoke(app, ["research", "observations", command, "--config-dir", str(path), "--json"])
    assert result.exit_code == 1
    assert "--live" in json.loads(result.output)["errors"][0]
    assert not path.exists()


def test_collect_forwards_selection_and_json(tmp_path, monkeypatch):
    from ipo_radar.live import observations
    seen = []
    def fake(**kwargs):
        seen.append(kwargs)
        return {"collection_mode": "observation_only", "provider": kwargs["provider"], "forecasts_generated": 0}
    monkeypatch.setattr(observations, "collect_observations", fake)
    result = invoke("collect", "--provider", "nse", "--live", "--config-dir", tmp_path, "--json")
    assert result["provider"] == "nse"
    assert seen == [{"provider": "nse", "live": True, "config_dir": tmp_path,
                     "db_path": tmp_path / "observation_store.sqlite"}]


@pytest.mark.parametrize("interval", [0, 299, float("nan"), float("inf")])
def test_invalid_intervals_do_not_create_state(tmp_path, interval):
    path = tmp_path / "missing"
    with pytest.raises(ValueError, match="interval"):
        sch.run_scheduler(live=True, config_dir=path, poll_interval=interval, collect=lambda **_: {})
    assert not path.exists()


def test_scheduler_calendar_poll_bounds_and_restart(tmp_path):
    seen, waits = [], []
    def collect(**kwargs):
        seen.append(kwargs)
        return {"network_calls": 1}
    args = dict(live=True, config_dir=tmp_path, clock=lambda: MONDAY,
                collect=collect, wait=waits.append, max_cycles=2)
    result = sch.run_scheduler(**args)
    assert result["cycles_completed"] == 2
    assert result["network_calls"] == 2
    assert sum(waits) == 300
    assert not sch.scheduler_status(config_dir=tmp_path)["running"]
    assert (tmp_path / sch.LOCK_NAME).stat().st_mode & 0o777 == 0o600
    inode = (tmp_path / sch.LOCK_NAME).stat().st_ino
    sch.run_scheduler(**{**args, "max_cycles": 1})
    assert (tmp_path / sch.LOCK_NAME).stat().st_ino == inode
    holiday = MarketCalendar(holidays=frozenset({date(2026, 12, 14)}))
    result = sch.run_scheduler(**{**args, "max_cycles": 1, "calendar": holiday})
    assert result["cycles_completed"] == 0
    assert result["skipped_outside_session"] == 1
    assert len(seen) == 3


def test_scheduler_stop_is_prompt_and_primary_untouched(tmp_path):
    primary_stop = tmp_path / "shadow_scheduler.stop"
    primary_stop.write_text("primary")
    calls, waits = [], []
    def collect(**kwargs):
        calls.append(kwargs)
        assert sch.scheduler_status(config_dir=tmp_path)["running"]
        return {}
    def wait(seconds):
        waits.append(seconds)
        assert sch.request_stop(config_dir=tmp_path)["stop_requested"]
    result = sch.run_scheduler(live=True, config_dir=tmp_path, clock=lambda: MONDAY,
                               collect=collect, wait=wait, max_cycles=10)
    assert result["stopped"]
    assert len(calls) == len(waits) == 1
    assert primary_stop.read_text() == "primary"
    # Restart clears only its own old stop request under the acquired lock.
    result = sch.run_scheduler(live=True, config_dir=tmp_path, clock=lambda: MONDAY,
                               collect=collect, max_cycles=1)
    assert result["cycles_completed"] == 1
    assert primary_stop.read_text() == "primary"


def test_scheduler_lock_rejects_nested_worker(tmp_path):
    def collect(**kwargs):
        with pytest.raises(RuntimeError, match="already running"):
            sch.run_scheduler(live=True, config_dir=tmp_path, collect=lambda **_: {})
        assert sch.scheduler_status(config_dir=tmp_path)["running"]
        return {}
    sch.run_scheduler(live=True, config_dir=tmp_path, clock=lambda: MONDAY, collect=collect)


def test_symlink_lock_refused_without_touching_target(tmp_path):
    target = tmp_path / "target"
    target.write_text("untouched")
    (tmp_path / sch.LOCK_NAME).symlink_to(target)
    with pytest.raises((ValueError, OSError)):
        sch.run_scheduler(live=True, config_dir=tmp_path, collect=lambda **_: {})
    assert target.read_text() == "untouched"


@pytest.mark.parametrize("now", [datetime(2026, 12, 13, 6, tzinfo=timezone.utc),
                                datetime(2026, 12, 14, 1, tzinfo=timezone.utc),
                                datetime(2026, 12, 25, 6, tzinfo=timezone.utc)])
def test_no_fetch_weekend_outside_hours_or_exchange_holiday(tmp_path, now):
    def forbidden(**kwargs):
        raise AssertionError("no fetch outside session")
    result = sch.run_scheduler(live=True, config_dir=tmp_path, clock=lambda: now, collect=forbidden)
    assert result["cycles_completed"] == 0


def test_persisted_failure_is_visible_without_fetch_or_mutation(tmp_path, monkeypatch):
    from ipo_radar.live import observation_store as store, observations
    db = tmp_path / "observation_store.sqlite"
    store.record_provider_cycle(provider="nse", fetch_id="failure", observed_at=MONDAY, rows=[],
                                provider_state="UNAVAILABLE", failure_reason="test_timeout", db_path=db)
    before = {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in tmp_path.iterdir() if p.is_file()}
    def forbidden(*args, **kwargs):
        raise AssertionError("health must not fetch")
    monkeypatch.setattr(observations, "collect_observations", forbidden)
    for command in ("health", "status", "scheduler-status"):
        result = invoke(command, "--config-dir", tmp_path, "--json")
        health = result.get(command, result)["provider_health"]["nse"]
        assert health["provider_state"] == "UNAVAILABLE"
        assert health["failure_reason"] == "test_timeout"
    assert {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in tmp_path.iterdir() if p.is_file()} == before


def test_export_validation_and_filtered_parquet(tmp_path):
    from ipo_radar.live import observation_store as store
    db = tmp_path / "observation_store.sqlite"
    store.record_provider_cycle(provider="nse", fetch_id="empty", observed_at=MONDAY, rows=[], db_path=db)
    output = tmp_path / "export"
    result = invoke("export", "--db", db, "--output", output, "--provider", "nse", "--format", "parquet",
                    "--start-date", "2026-12-14", "--end-date", "2026-12-14", "--json")
    assert Path(result["export"]["parquet_path"]).is_file()
    assert Path(result["export"]["manifest_path"]).is_file()
    invalid = tmp_path / "invalid"
    result = runner.invoke(app, ["research", "observations", "export", "--db", str(db), "--output", str(invalid),
                                 "--format", "csv", "--json"])
    assert result.exit_code == 1
    assert not invalid.exists()


def test_scheduler_retains_bounded_recent_results_and_unknown_network_counts(tmp_path):
    result = sch.run_scheduler(live=True, config_dir=tmp_path, max_cycles=12, clock=lambda: MONDAY,
                               collect=lambda **_: {"failed_requests": 1, "errors": ["timeout"]}, wait=lambda _: None)
    assert result["cycles_completed"] == 12
    assert result["cycles_retained"] == len(result["recent_cycles"]) == 10
    assert result["network_calls"] is None
    assert result["failed_requests"] == 12
    assert result["errors"] == ["timeout"] * 12


def test_all_provider_failure_exits_nonzero_with_single_json(tmp_path, monkeypatch):
    from ipo_radar.live import observations
    monkeypatch.setattr(observations, "collect_observations", lambda **_: {
        "failed_requests": 2, "successful_requests": 0, "network_calls": 2, "errors": ["unavailable"]})
    for command in ("collect", "run-once"):
        result = runner.invoke(app, ["research", "observations", command, "--live", "--config-dir", str(tmp_path), "--json"])
        assert result.exit_code == 1
        assert json.loads(result.output)["failed_requests"] == 2


def test_cli_run_defaults_continuous_with_explicit_bound_option(tmp_path, monkeypatch):
    seen = []
    def fake(**kwargs):
        seen.append(kwargs)
        return {"failed_requests": 0, "successful_requests": 0}
    monkeypatch.setattr(sch, "run_scheduler", fake)
    invoke("run", "--live", "--config-dir", tmp_path, "--json")
    invoke("run", "--live", "--max-cycles", 2, "--config-dir", tmp_path, "--json")
    assert [r["max_cycles"] for r in seen] == [None, 2]


def test_unbounded_scheduler_stops_gracefully(tmp_path):
    def collect(**kwargs):
        sch.request_stop(config_dir=tmp_path)
        return {"network_calls": 0}
    result = sch.run_scheduler(live=True, max_cycles=None, config_dir=tmp_path, clock=lambda: MONDAY, collect=collect)
    assert result["stopped"]
    assert result["cycles_completed"] == 1


@pytest.mark.parametrize("signal_name", ["SIGTERM", "SIGINT"])
def test_signal_shutdown_restores_handler_and_releases_lock(tmp_path, signal_name):
    import signal
    sig = getattr(signal, signal_name)
    original = signal.getsignal(sig)
    def collect(**kwargs):
        os.kill(os.getpid(), sig)
        return {"network_calls": 0}
    result = sch.run_scheduler(live=True, config_dir=tmp_path, max_cycles=None,
                               clock=lambda: MONDAY, collect=collect)
    assert result["stopped"]
    assert result["cycles_completed"] == 1
    assert signal.getsignal(sig) == original
    assert not sch.scheduler_status(config_dir=tmp_path)["running"]


def test_collection_exception_releases_scheduler_lock(tmp_path):
    def fail(**kwargs):
        raise RuntimeError("fixture failure")
    with pytest.raises(RuntimeError, match="fixture failure"):
        sch.run_scheduler(live=True, config_dir=tmp_path, clock=lambda: MONDAY, collect=fail)
    assert not sch.scheduler_status(config_dir=tmp_path)["running"]
