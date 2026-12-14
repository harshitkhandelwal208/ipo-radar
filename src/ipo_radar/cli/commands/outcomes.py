"""Private, offline listing outcome commands for ``ipo research outcomes``."""
from __future__ import annotations

import inspect
import json
from pathlib import Path
from typing import Any

import typer
from rich.text import Text

from ipo_radar import config
from ipo_radar.cli.render import DIM
from ipo_radar.cli.ui import EXIT_ERROR, PlainOption, Ui, fail, ui_from
from ipo_radar.redact import redact_diagnostic, redact_mapping

outcomes_app = typer.Typer(help="Inspect, verify, reconcile offline fixtures, aggregate-export, and demo the immutable outcome ledger.", no_args_is_help=True)


def _resolve_research_db(db: Path | None = None, config_dir: Path | None = None) -> Path:
    return Path(db) if db is not None else Path(config_dir) / "research_ledger.sqlite" if config_dir is not None else config.RESEARCH_DB


def _emit_json(ui: Ui, payload: Any) -> None:
    ui.console().print(Text(json.dumps(redact_mapping(payload), indent=2, default=str)), soft_wrap=True)


# ---------------------------------------------------------------------------
# Task 08C: Listing Outcome Reconciliation CLI (`ipo research outcomes ...`)
# ---------------------------------------------------------------------------
def _load_outcome_submissions_from_fixture(fixture: Path) -> list[Any]:
    from ipo_radar.live import outcome_sources as OS, outcomes as OC

    fpath = Path(fixture)
    if not fpath.exists():
        raise FileNotFoundError(f"outcome fixture not found: {fpath}")
    suffix = fpath.suffix.lower()
    if suffix == ".json":
        raw_obj = json.loads(fpath.read_text(encoding="utf-8"))
        items = raw_obj if isinstance(raw_obj, list) else raw_obj.get("observations") if isinstance(raw_obj, dict) else None
        if not isinstance(items, list) or not items:
            raise ValueError("fixture must contain a nonempty observation list")
        obs_list = []
        aliases = {"opening_price": "px_open", "source_publication_utc": "source_published_utc", "actual_observation_utc": "observed_at_utc", "issue_price": "final_issue_price", "px_exchange": "exchange"}
        fields = inspect.signature(OS.normalize_outcome_observation).parameters
        for index, item in enumerate(items):
            if not isinstance(item, dict):
                raise ValueError("each fixture observation must be an object")
            if any(str(key).strip().lower() in OS._FORBIDDEN_GMP_KEYS for key in item):
                raise ValueError("unofficial GMP fields are prohibited in outcome fixtures")
            row = dict(item)
            for alias, canonical in aliases.items():
                if alias in row and canonical not in row:
                    row[canonical] = row[alias]
            row.setdefault("provider", "local_fixture")
            row.setdefault("provider_record_id", f"{fpath.name}:{index}")
            obs_list.append(OS.normalize_outcome_observation(**{key: value for key, value in row.items() if key in fields}))
    elif suffix in (".csv", ".parquet"):
        obs_list = OS.LocalFileOutcomeProvider(fpath, source_name="local_fixture").fetch_outcomes()
    else:
        raise ValueError(f"unsupported fixture format {suffix!r}; expected .json, .csv, or .parquet")

    grouped: dict[str, list[OS.NormalizedOutcomeObservation]] = {}
    for ob in obs_list:
        grp_key = (
            ob.canonical_ipo_id
            or ob.isin
            or (f"{ob.exchange}:{ob.symbol}" if ob.exchange and ob.symbol else "")
            or f"{ob.market_segment}:{ob.company_name}:{ob.listing_date or ''}"
        )
        grouped.setdefault(grp_key, []).append(ob)

    submissions: list[OC.OutcomeSubmission] = []
    for grp in grouped.values():
        first = grp[0]
        submissions.append(
            OC.OutcomeSubmission(
                quotes=tuple(grp),
                canonical_ipo_id=first.canonical_ipo_id,
                ipo_id=first.ipo_id,
                company_name=first.company_name,
                market_segment=first.market_segment,
                symbol=first.symbol,
                isin=first.isin,
                listing_date=first.listing_date,
                issue_exchange=first.issue_exchange,
                observed_at_utc=first.observed_at_utc,
            )
        )
    return submissions


@outcomes_app.command("status")
def outcomes_status(
    ctx: typer.Context,
    experiment_id: str | None = typer.Option(None, "--experiment-id", help="Optional experiment ID filter."),
    db: Path | None = typer.Option(None, "--db", help="Optional path to research ledger SQLite DB."),
    config_dir: Path | None = typer.Option(None, "--config-dir", help="Optional private config directory."),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
    plain: PlainOption = False,
) -> None:
    """Show read-only Task 08C outcome reconciliation status and aggregate diagnostics."""
    ui = ui_from(ctx, plain)
    from ipo_radar.live import outcomes as OC

    res = OC.summarize_reconciliation_readonly(_resolve_research_db(db, config_dir), experiment_id=experiment_id)
    if as_json:
        _emit_json(ui, res)
        return
    ui.console().print(
        Text(
            f"verified={res.get('verified', False)} registered={res.get('total_registered_ipos', 0)} "
            f"outcomes={res.get('outcomes_verified_ipos', 0)} quarantined={res.get('outcomes_quarantined', 0)} "
            f"linked={res.get('outcomes_successfully_linked', 0)}"
        )
    )


@outcomes_app.command("pending")
def outcomes_pending(
    ctx: typer.Context,
    db: Path | None = typer.Option(None, "--db", help="Optional path to research ledger SQLite DB."),
    config_dir: Path | None = typer.Option(None, "--config-dir", help="Optional private config directory."),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
    plain: PlainOption = False,
) -> None:
    """List registered IPOs currently awaiting verified listing outcomes (read-only)."""
    ui = ui_from(ctx, plain)
    from ipo_radar.live import outcomes as OC

    res = OC.list_pending_readonly(_resolve_research_db(db, config_dir))
    if as_json:
        _emit_json(ui, res)
        return
    pending = res.get("pending", [])
    if not pending:
        ui.console().print(Text("No pending IPO listings in outcome registry.", style=DIM))
        return
    for row in pending:
        ui.console().print(
            Text(f"{row['canonical_ipo_id']}  [{row['reconciliation_state']}]  sched={row.get('scheduled_listing_date') or '-'}")
        )


@outcomes_app.command("verify")
def outcomes_verify(
    ctx: typer.Context,
    db: Path | None = typer.Option(None, "--db", help="Optional path to research ledger SQLite DB."),
    config_dir: Path | None = typer.Option(None, "--config-dir", help="Optional private config directory."),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
    plain: PlainOption = False,
) -> None:
    """Verify SHA-256 checksums, revision chains, and linkage integrity of the outcome ledger (read-only)."""
    ui = ui_from(ctx, plain)
    from ipo_radar.live import outcomes as OC

    res = OC.OutcomeStore.inspect_readonly(_resolve_research_db(db, config_dir))
    if as_json:
        _emit_json(ui, res)
    else:
        ui.console().print(
            Text(
                f"exists={res.get('exists')} verified={res.get('verified')} "
                f"outcome_schema_v={res.get('outcome_schema_version', 0)} errors={res.get('errors', [])}"
            )
        )
    if not res.get("verified"):
        raise typer.Exit(EXIT_ERROR)


@outcomes_app.command("quarantine")
def outcomes_quarantine(
    ctx: typer.Context,
    ipo_id: str | None = typer.Option(None, "--ipo-id", help="Optional canonical IPO ID filter."),
    experiment_id: str | None = typer.Option(None, "--experiment-id", help="Optional experiment ID filter."),
    unresolved_only: bool = typer.Option(False, "--unresolved-only", help="Show only unresolved quarantine entries."),
    db: Path | None = typer.Option(None, "--db", help="Optional path to research ledger SQLite DB."),
    config_dir: Path | None = typer.Option(None, "--config-dir", help="Optional private config directory."),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
    plain: PlainOption = False,
) -> None:
    """List quarantined outcome submissions with reason codes and resolution status (read-only)."""
    ui = ui_from(ctx, plain)
    from ipo_radar.live import outcomes as OC

    res = OC.list_quarantined_readonly(
        _resolve_research_db(db, config_dir),
        canonical_ipo_id=ipo_id,
        experiment_id=experiment_id,
        unresolved_only=unresolved_only,
    )
    if as_json:
        _emit_json(ui, res)
        return
    rows = res.get("quarantined", [])
    if not rows:
        ui.console().print(Text("No quarantined outcome submissions recorded.", style=DIM))
        return
    for q in rows:
        ui.console().print(
            Text(f"{q['quarantine_id']}  [{q['quarantine_code']}]  {q.get('canonical_ipo_id') or '-'}  {q['quarantine_reason']}")
        )


@outcomes_app.command("history")
def outcomes_history(
    ctx: typer.Context,
    ipo_id: str = typer.Argument(..., help="Canonical IPO ID (e.g. IN_MAIN:EXAMPLE_IPO)."),
    as_of_utc: str | None = typer.Option(None, "--as-of-utc", help="Optional point-in-time UTC review timestamp (ISO-8601)."),
    db: Path | None = typer.Option(None, "--db", help="Optional path to research ledger SQLite DB."),
    config_dir: Path | None = typer.Option(None, "--config-dir", help="Optional private config directory."),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
    plain: PlainOption = False,
) -> None:
    """Inspect immutable outcome revisions, links, and quarantine history for one IPO (read-only)."""
    ui = ui_from(ctx, plain)
    from ipo_radar.live import outcomes as OC

    try:
        res = OC.list_outcome_history_readonly(_resolve_research_db(db, config_dir), ipo_id, as_of_utc=as_of_utc)
    except Exception as exc:
        fail(ui, redact_diagnostic(f"{type(exc).__name__}: {exc}"))
    if as_json:
        _emit_json(ui, res)
        return
    ui.console().print(
        Text(
            f"{res['canonical_ipo_id']} state={res.get('reconciliation_state')} "
            f"revisions={len(res.get('events', []))} links={len(res.get('links', []))}"
        )
    )


@outcomes_app.command("show")
def outcomes_show(
    ctx: typer.Context,
    outcome_id: str = typer.Argument(..., help="Outcome event ID, canonical IPO ID, or quarantine ID."),
    resolution_mode: str = typer.Option("latest", "--resolution-mode", help="Resolution mode: latest or as_originally_observed."),
    as_of_utc: str | None = typer.Option(None, "--as-of-utc", help="Optional point-in-time UTC review cutoff."),
    db: Path | None = typer.Option(None, "--db", help="Optional path to research ledger SQLite DB."),
    config_dir: Path | None = typer.Option(None, "--config-dir", help="Optional private config directory."),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
    plain: PlainOption = False,
) -> None:
    """Show full provenance, timestamps, and linkage details for one outcome or quarantine record (read-only)."""
    ui = ui_from(ctx, plain)
    from ipo_radar.live import outcomes as OC

    try:
        res = OC.get_outcome_readonly(
            _resolve_research_db(db, config_dir),
            outcome_id,
            resolution_mode=resolution_mode,
            as_of_utc=as_of_utc,
        )
    except Exception as exc:
        fail(ui, redact_diagnostic(f"{type(exc).__name__}: {exc}"))
    if res is None:
        fail(ui, redact_diagnostic(f"outcome record not found: {outcome_id}"))
    if as_json:
        _emit_json(ui, res)
        return
    if res.get("kind") == "quarantine_record":
        q = res["quarantine"]
        ui.console().print(Text(f"Quarantine {q['quarantine_id']} [{q['quarantine_code']}] {q['quarantine_reason']}"))
        return
    ev = res["event"]
    ui.console().print(
        Text(
            f"{ev['outcome_id']} rev={ev['revision_seq']} {ev['canonical_ipo_id']} "
            f"exchange={ev['selected_exchange']} open_gain={ev['open_gain_pct']:.4f}% status={ev['label_status']}"
        )
    )


@outcomes_app.command("reconcile")
def outcomes_reconcile(
    ctx: typer.Context,
    fixture: Path | None = typer.Option(None, "--fixture", help="Offline JSON/CSV/Parquet outcome observation fixture."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Preview deterministic reconciliation without mutating SQLite."),
    db: Path | None = typer.Option(None, "--db", help="Optional path to research ledger SQLite DB."),
    config_dir: Path | None = typer.Option(None, "--config-dir", help="Optional private config directory."),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
    plain: PlainOption = False,
) -> None:
    """Reconcile deterministic offline fixture observations against registered IPOs and forecasts."""
    ui = ui_from(ctx, plain)
    from ipo_radar.live import outcomes as OC

    rdb = _resolve_research_db(db, config_dir)
    if fixture is None:
        if dry_run:
            res = redact_mapping({
                "dry_run": True,
                "mutated": False,
                "network_calls": 0,
                "db_exists": rdb.exists(),
                "fixture": None,
                "previews": [],
                "note": "pass --fixture <path.json|csv|parquet> to preview local observations offline",
            })
            if as_json:
                _emit_json(ui, res)
            else:
                ui.console().print(Text("dry_run=True mutated=False network_calls=0 (no fixture supplied)"))
            return
        fail(ui, "pass --fixture <path> with offline observations or pass --dry-run (live network collection disabled)")

    try:
        if not dry_run and (rdb.resolve() == config.RESEARCH_DB.resolve() or
                            (rdb.exists() and config.RESEARCH_DB.exists() and rdb.samefile(config.RESEARCH_DB))):
            raise ValueError("Fixture writes require an isolated --db distinct from the configured research ledger")
        submissions = _load_outcome_submissions_from_fixture(fixture)
        if dry_run:
            res = OC.preview_reconcile_readonly(rdb, submissions)
        else:
            store = OC.OutcomeStore(rdb)
            results = [store.reconcile_outcome(sub) for sub in submissions]
            res = redact_mapping({
                "dry_run": False,
                "mutated": True,
                "network_calls": 0,
                "processed": len(results),
                "results": [
                    {
                        "action": {"accepted": "commit_initial", "revised": "commit_revision", "idempotent": "idempotent_noop"}.get(r.status, r.status),
                        "status": r.status,
                        "created": r.created,
                        "reconciliation_state": r.reconciliation_state,
                        "canonical_ipo_id": r.canonical_ipo_id,
                        "outcome_id": r.event.outcome_id if r.event else None,
                        "quarantine_id": r.quarantine.quarantine_id if r.quarantine else None,
                        "links_count": len(r.links),
                        "duplicates_suppressed": r.duplicates_suppressed,
                    }
                    for r in results
                ],
            })
    except Exception as exc:
        fail(ui, redact_diagnostic(f"{type(exc).__name__}: {exc}"))
    if as_json:
        _emit_json(ui, res)
    else:
        ui.console().print(
            Text(f"dry_run={res['dry_run']} mutated={res['mutated']} network_calls=0 count={len(res.get('previews', res.get('results', [])))}")
        )


@outcomes_app.command("export")
def outcomes_export(
    ctx: typer.Context,
    aggregate_only: bool = typer.Option(False, "--aggregate-only", help="Required flag restricting export to strictly aggregate redacted counts."),
    experiment_id: str | None = typer.Option(None, "--experiment-id", help="Optional experiment ID filter."),
    out: Path | None = typer.Option(None, "--out", help="Optional destination JSON file written with 0600 permissions."),
    db: Path | None = typer.Option(None, "--db", help="Optional path to research ledger SQLite DB."),
    config_dir: Path | None = typer.Option(None, "--config-dir", help="Optional private config directory."),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
    plain: PlainOption = False,
) -> None:
    """Export strictly redacted aggregate outcome reconciliation metrics (row exports blocked)."""
    ui = ui_from(ctx, plain)
    import os
    from ipo_radar.live import outcomes as OC

    if not aggregate_only:
        fail(ui, "refusing non-aggregate export: pass --aggregate-only to protect private prediction and outcome records")
    try:
        payload = OC.export_reconciliation_aggregate_readonly(
            _resolve_research_db(db, config_dir),
            experiment_id=experiment_id,
            aggregate_only=True,
        )
    except Exception as exc:
        fail(ui, redact_diagnostic(f"{type(exc).__name__}: {exc}"))
    if out is not None:
        try:
            if out.resolve() == _resolve_research_db(db, config_dir).resolve():
                raise ValueError("export destination must differ from the research database")
            out.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                os.fchmod(stream.fileno(), 0o600)
                json.dump(payload, stream, indent=2, sort_keys=True, default=str)
        except Exception as exc:
            fail(ui, redact_diagnostic(f"{type(exc).__name__}: {exc}"))
    if as_json or out is None:
        _emit_json(ui, payload)
    else:
        ui.console().print(Text(redact_diagnostic(f"wrote aggregate outcome export to {out}")))


@outcomes_app.command("demo")
def outcomes_demo(
    ctx: typer.Context,
    scenario: str = typer.Argument("all", help="Synthetic lifecycle scenario (all)."),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
    plain: PlainOption = False,
) -> None:
    """Run an isolated end-to-end synthetic Task 08C outcome lifecycle demonstration (zero real mutation)."""
    ui = ui_from(ctx, plain)
    from ipo_radar.live import outcomes as OC

    try:
        if scenario != "all":
            raise ValueError("only the all scenario is supported")
        res = OC.run_outcomes_demo()
    except Exception as exc:
        fail(ui, redact_diagnostic(f"{type(exc).__name__}: {exc}"))
    if as_json:
        _emit_json(ui, res)
        return
    ui.console().print(
        Text(
            f"synthetic_demo_only=True integrity_verified={res['integrity_verified']} "
            f"initial_gain={res['initial_gain_pct']:.4f}% revised_gain={res['revised_gain_pct']:.4f}% "
            f"history_events={res['history_events']}"
        )
    )
