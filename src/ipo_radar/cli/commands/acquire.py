"""Private, offline acquisition of operator-supplied exchange and filing evidence."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import typer

from ipo_radar import config
from ipo_radar.cli.ui import PlainOption
from ipo_radar.redact import redact_diagnostic, redact_mapping

acquire_app = typer.Typer(
    help="Import local research evidence offline; imports preview by default and require --apply to write.",
    no_args_is_help=True,
)


def _run(operation: Callable[[], dict], *, as_json: bool) -> None:
    try:
        payload = operation()
    except Exception as exc:
        message = redact_diagnostic(f"{type(exc).__name__}: {exc}")
        if as_json:
            typer.echo(json.dumps({"errors": [message], "network_calls": 0,
                                   "forecasts_generated": 0, "promotion_decision": "none"}))
        else:
            typer.echo(f"error: {message}", err=True)
        raise typer.Exit(1)
    # Plain JSON is also useful for human inspection, and avoids Rich wrapping
    # long evidence values or interpreting source text as terminal markup.
    typer.echo(json.dumps(redact_mapping(payload), indent=2, default=str))
    if payload.get("errors") or any(payload.get(key) is False for key in ("valid", "ok", "success", "would_succeed")):
        raise typer.Exit(1)


@acquire_app.command("bse")
def bse(
    path: Path = typer.Argument(..., help="Local normalized BSE CSV path."),
    apply: bool = typer.Option(False, "--apply", help="Persist validated evidence; default previews without writes."),
    config_dir: Path | None = typer.Option(None, "--config-dir", help="Private research storage directory."),
    as_json: bool = typer.Option(False, "--json"),
    plain: PlainOption = False,
) -> None:
    """Validate a local BSE capture, or explicitly apply it to private observations."""
    from ipo_radar.live.bse_import import import_bse

    _run(lambda: import_bse(path, config_dir=Path(config_dir or config.CONFIG_DIR), apply=apply), as_json=as_json)


@acquire_app.command("filing")
def filing(
    path: Path = typer.Argument(..., help="Local statutory filing manifest path."),
    apply: bool = typer.Option(False, "--apply", help="Persist validated evidence; default previews without writes."),
    config_dir: Path | None = typer.Option(None, "--config-dir", help="Private research storage directory."),
    as_json: bool = typer.Option(False, "--json"),
    plain: PlainOption = False,
) -> None:
    """Validate local filing evidence, or explicitly persist an immutable filing revision."""
    from ipo_radar.live.filing_import import import_filing

    _run(lambda: import_filing(path, config_dir=Path(config_dir or config.CONFIG_DIR), apply=apply), as_json=as_json)


@acquire_app.command("filing-history")
def filing_history(
    ipo_id: str = typer.Option(..., "--ipo-id", help="Research IPO identifier."),
    config_dir: Path | None = typer.Option(None, "--config-dir", help="Private research storage directory."),
    as_json: bool = typer.Option(False, "--json"),
    plain: PlainOption = False,
) -> None:
    """Read private filing revisions offline without creating storage."""
    from ipo_radar.live.filing_import import filing_history as inspect

    _run(lambda: inspect(config_dir=Path(config_dir or config.CONFIG_DIR), ipo_id=ipo_id), as_json=as_json)
