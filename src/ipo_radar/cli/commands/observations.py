"""Private observation-only commands, with lazy imports and offline read defaults."""
from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path
from typing import Any

import typer

from ipo_radar import config
from ipo_radar.cli.ui import PlainOption
from ipo_radar.redact import redact_diagnostic, redact_mapping

observations_app = typer.Typer(help="Private observation-only research collection; no predictions or activation.", no_args_is_help=True)


def _db(db: Path | None, config_dir: Path | None) -> Path:
    return db if db is not None else Path(config_dir or config.CONFIG_DIR) / "observation_store.sqlite"


def _provider(value: str, *, offline: bool = False) -> str:
    allowed = {"all", "nse", "chittorgarh"} | ({"bse"} if offline else set())
    if value not in allowed:
        raise ValueError("provider must be " + ", ".join(sorted(allowed)))
    return value


def _emit(payload: dict, as_json: bool = True) -> None:
    # typer.echo does not wrap long JSON string values at terminal width.
    typer.echo(json.dumps(redact_mapping(payload), default=str, indent=2))


def _error(exc: Exception, as_json: bool, *, network_calls: int | None = 0) -> None:
    payload = {"collection_mode": "MODE_C_OBSERVATION_ONLY", "network_calls": network_calls,
               "forecasts_generated": 0, "promotion_decision": "none",
               "research_experiment_active": "unknown", "errors": [redact_diagnostic(str(exc))]}
    if as_json:
        _emit(payload)
    else:
        typer.echo("error: " + payload["errors"][0], err=True)
    raise typer.Exit(1)


def _read(action: str, *, db: Path | None, config_dir: Path | None,
          provider: str = "all", ipo_id: str | None = None,
          as_of: str | None = None, as_json: bool = False) -> None:
    try:
        from ipo_radar.live import observation_store as store
        _provider(provider, offline=action in {"history", "coverage"})
        kwargs: dict[str, Any] = {"db_path": _db(db, config_dir)}
        if action in {"history", "coverage"}:
            kwargs["provider"] = None if provider == "all" else provider
            kwargs["as_of"] = datetime.fromisoformat(as_of.replace("Z", "+00:00")) if as_of else None
        if action == "history":
            kwargs["ipo_id"] = ipo_id
        result = getattr(store, "status" if action == "health" else action)(**kwargs)
        if action in {"status", "health"}:
            latest = {}
            for cycle in store.coverage(db_path=_db(db, config_dir)):
                latest[cycle["provider"]] = cycle
            result["provider_health"] = {
                name: {"provider_state": cycle.get("provider_state", "UNKNOWN"),
                       "failure_reason": cycle.get("failure_reason"),
                       "observed_at_utc": cycle.get("observed_at_utc"),
                       "coverage_details": cycle.get("coverage_details", {})}
                for name, cycle in latest.items()
            }
        payload = {"collection_mode": "MODE_C_OBSERVATION_ONLY", "read_only": True,
                   "mutated": False, "network_calls": 0, "forecasts_generated": 0,
                   "promotion_decision": "none", "research_experiment_active": "unknown",
                   "provider": provider, action: result}
        _emit(payload, as_json)
        if action == "verify" and isinstance(result, dict) and result.get("valid", result.get("verified", result.get("ok", True))) is False:
            raise typer.Exit(1)
    except typer.Exit:
        raise
    except Exception as exc:
        _error(exc, as_json)


@observations_app.command("status")
def status(db: Path | None = typer.Option(None, "--db"), config_dir: Path | None = typer.Option(None, "--config-dir"),
           as_json: bool = typer.Option(False, "--json"), plain: PlainOption = False) -> None:
    """Inspect the private store offline without creating it."""
    _read("status", db=db, config_dir=config_dir, as_json=as_json)


@observations_app.command("coverage")
def coverage(db: Path | None = typer.Option(None, "--db"), config_dir: Path | None = typer.Option(None, "--config-dir"),
             provider: str = typer.Option("all", "--provider"), as_of: str | None = typer.Option(None, "--as-of"),
             as_json: bool = typer.Option(False, "--json"), plain: PlainOption = False) -> None:
    """Read provider-specific coverage, retaining missing or stale states."""
    _read("coverage", db=db, config_dir=config_dir, provider=provider, as_of=as_of, as_json=as_json)


@observations_app.command("history")
def history(ipo_id: str = typer.Option(..., "--ipo-id"), db: Path | None = typer.Option(None, "--db"),
            config_dir: Path | None = typer.Option(None, "--config-dir"), provider: str = typer.Option("all", "--provider"),
            as_of: str | None = typer.Option(None, "--as-of"), as_json: bool = typer.Option(False, "--json"),
            plain: PlainOption = False) -> None:
    """Read immutable observation history for an IPO."""
    _read("history", db=db, config_dir=config_dir, provider=provider, ipo_id=ipo_id, as_of=as_of, as_json=as_json)


@observations_app.command("verify")
def verify(db: Path | None = typer.Option(None, "--db"), config_dir: Path | None = typer.Option(None, "--config-dir"),
           as_json: bool = typer.Option(False, "--json"), plain: PlainOption = False) -> None:
    """Verify store integrity offline."""
    _read("verify", db=db, config_dir=config_dir, as_json=as_json)


@observations_app.command("health")
def health(db: Path | None = typer.Option(None, "--db"), config_dir: Path | None = typer.Option(None, "--config-dir"),
           as_json: bool = typer.Option(False, "--json"), plain: PlainOption = False) -> None:
    """Inspect persisted provider health offline."""
    _read("health", db=db, config_dir=config_dir, as_json=as_json)


@observations_app.command("export")
def export(output: Path = typer.Option(..., "--output", "--out-dir"),
           format: str = typer.Option("parquet", "--format"), provider: str = typer.Option("all", "--provider"),
           start_date: str | None = typer.Option(None, "--start-date", "--from-date"),
           end_date: str | None = typer.Option(None, "--end-date", "--to-date"),
           as_of: str | None = typer.Option(None, "--as-of"),
           db: Path | None = typer.Option(None, "--db"), config_dir: Path | None = typer.Option(None, "--config-dir"),
           as_json: bool = typer.Option(False, "--json"), plain: PlainOption = False) -> None:
    """Export a deterministic private Parquet artifact and checksum manifest."""
    try:
        from ipo_radar.live.observation_store import export_parquet
        _provider(provider, offline=True)
        if format != "parquet":
            raise ValueError("only parquet export is supported")
        start = date.fromisoformat(start_date) if start_date else None
        end = date.fromisoformat(end_date) if end_date else None
        if start and end and start > end:
            raise ValueError("start date must not follow end date")
        result = export_parquet(output, db_path=_db(db, config_dir),
                                as_of=datetime.fromisoformat(as_of.replace("Z", "+00:00")) if as_of else None,
                                provider=None if provider == "all" else provider,
                                start_date=start, end_date=end)
        _emit({"collection_mode": "MODE_C_OBSERVATION_ONLY", "network_calls": 0,
               "forecasts_generated": 0, "promotion_decision": "none", "export": result}, as_json)
    except Exception as exc:
        _error(exc, as_json)


@observations_app.command("collect")
@observations_app.command("run-once")
def collect(provider: str = typer.Option("all", "--provider"), live: bool = typer.Option(False, "--live"),
            db: Path | None = typer.Option(None, "--db"), config_dir: Path | None = typer.Option(None, "--config-dir"),
            as_json: bool = typer.Option(False, "--json"), plain: PlainOption = False) -> None:
    """Collect once only with explicit live authorization; never generate forecasts."""
    started = False
    try:
        _provider(provider)
        if not live:
            raise ValueError("collection requires explicit --live")
        from ipo_radar.live.observations import collect_observations
        started = True
        result = collect_observations(live=True, provider=provider, db_path=_db(db, config_dir), config_dir=config_dir)
        _emit(result, as_json)
        if result.get("failed_requests", 0) and not result.get("successful_requests", 0):
            raise typer.Exit(1)
    except typer.Exit:
        raise
    except Exception as exc:
        _error(exc, as_json, network_calls=None if started else 0)


@observations_app.command("run")
def run(provider: str = typer.Option("all", "--provider"), live: bool = typer.Option(False, "--live"),
        poll_interval: float = typer.Option(300, "--poll-interval"), max_cycles: int | None = typer.Option(None, "--max-cycles", help="Optional finite polling iterations; default runs until stopped."),
        db: Path | None = typer.Option(None, "--db"), config_dir: Path | None = typer.Option(None, "--config-dir"),
        as_json: bool = typer.Option(False, "--json"), plain: PlainOption = False) -> None:
    """Run foreground observation polling until stopped, or for --max-cycles iterations."""
    try:
        from ipo_radar.live.observation_scheduler import run_scheduler
        result = run_scheduler(live=live, provider=provider, config_dir=config_dir, db_path=_db(db, config_dir),
                               poll_interval=poll_interval, max_cycles=max_cycles)
        _emit(result, as_json)
        if result.get("failed_requests", 0) and not result.get("successful_requests", 0):
            raise typer.Exit(1)
    except typer.Exit:
        raise
    except Exception as exc:
        _error(exc, as_json, network_calls=None if live else 0)


@observations_app.command("scheduler-status")
def scheduler_status(config_dir: Path | None = typer.Option(None, "--config-dir"),
                     db: Path | None = typer.Option(None, "--db"),
                     as_json: bool = typer.Option(False, "--json"), plain: PlainOption = False) -> None:
    """Inspect the separate observation scheduler without writes."""
    try:
        from ipo_radar.live.observation_scheduler import scheduler_status as inspect
        from ipo_radar.live.observation_store import coverage
        payload = inspect(config_dir=config_dir)
        latest = {}
        for cycle in coverage(db_path=_db(db, config_dir)):
            latest[cycle["provider"]] = {"provider_state": cycle.get("provider_state", "UNKNOWN"),
                                         "failure_reason": cycle.get("failure_reason"),
                                         "observed_at_utc": cycle.get("observed_at_utc")}
        payload["provider_health"] = latest
        _emit(payload, as_json)
    except Exception as exc:
        _error(exc, as_json)


@observations_app.command("stop")
def stop(config_dir: Path | None = typer.Option(None, "--config-dir"),
         as_json: bool = typer.Option(False, "--json"), plain: PlainOption = False) -> None:
    """Request graceful observation scheduler shutdown; never stop primary runtime."""
    try:
        from ipo_radar.live.observation_scheduler import request_stop
        _emit(request_stop(config_dir=config_dir), as_json)
    except Exception as exc:
        _error(exc, as_json)
