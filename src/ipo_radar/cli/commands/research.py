"""Private research CLI (`ipo research ...`) for prospective experiments, ledger verification, and offline demo.

Preserves backward compatibility for bare `ipo research` (legacy `docs/RESEARCH.md` runner in `ops.research`),
keeps all read-only operations strictly offline and free of alerts/model training/activation side effects,
and keeps private research predictions out of public live CLI and GUI surfaces.
"""
from __future__ import annotations

import json
import tempfile
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import typer
from rich.text import Text

from ipo_radar import config
from ipo_radar.cli.commands import ops
from ipo_radar.cli.commands.acquire import acquire_app
from ipo_radar.cli.commands.dataset import dataset_app
from ipo_radar.cli.commands.monitor import monitor_app
from ipo_radar.cli.commands.observations import observations_app
from ipo_radar.cli.commands.outcomes import outcomes_app
from ipo_radar.cli.render import DIM
from ipo_radar.cli.ui import EXIT_ERROR, EXIT_NOT_AVAILABLE, PlainOption, Ui, fail, ui_from
from ipo_radar.redact import redact_diagnostic, redact_mapping

research_app = typer.Typer(
    help="Private prospective experiment registry and shadow prediction ledger (or bare `ipo research` report).",
    invoke_without_command=True,
    no_args_is_help=False,
)
experiments_app = typer.Typer(help="Create, freeze, activate, pause, resume, invalidate, complete, archive, inspect, and validate prospective experiments.", no_args_is_help=True)
ledger_app = typer.Typer(help="Inspect, verify, and aggregate-export the immutable shadow prediction ledger.", no_args_is_help=True)
scheduler_app = typer.Typer(help="Plan, run, stop, simulate, fault-inject, and verify the private market session scheduler.", no_args_is_help=True)
collection_app = typer.Typer(help="Inspect collection orchestration health and perform authorized live provider verification.", no_args_is_help=True)
shadow_app = typer.Typer(help="Inspect and verify private shadow inference status and isolation.", no_args_is_help=True)
storage_app = typer.Typer(help="Inspect, initialize, repair permissions, back up, and verify restore of private storage.", no_args_is_help=True)
soak_app = typer.Typer(help="Start, monitor, verify, report, and stop the seven-day operational soak.", no_args_is_help=True)
providers_app = typer.Typer(help="Inspect offline provider capability, semantic equivalence, and feature coverage.", no_args_is_help=True)

research_app.add_typer(experiments_app, name="experiments")
research_app.add_typer(ledger_app, name="ledger")
research_app.add_typer(scheduler_app, name="scheduler")
research_app.add_typer(collection_app, name="collection")
research_app.add_typer(shadow_app, name="shadow")
research_app.add_typer(storage_app, name="storage")
research_app.add_typer(soak_app, name="soak")
research_app.add_typer(outcomes_app, name="outcomes")
research_app.add_typer(monitor_app, name="monitor")
research_app.add_typer(providers_app, name="providers")
research_app.add_typer(observations_app, name="observations")
research_app.add_typer(acquire_app, name="acquire")
research_app.add_typer(dataset_app, name="dataset")

DEFAULT_RESEARCH_BUNDLE_DIR = config.CONFIG_DIR / "experiments" / "task07d" / "research_bundle"


def _emit_json(ui: Ui, payload: Any) -> None:
    ui.console().print(Text(json.dumps(redact_mapping(payload), indent=2, default=str)), soft_wrap=True)


def _resolve_research_db(db: Path | None = None, config_dir: Path | None = None) -> Path:
    if db is not None:
        return Path(db)
    if config_dir is not None:
        return Path(config_dir) / "research_ledger.sqlite"
    return config.RESEARCH_DB


def _resolve_scheduler_db(scheduler_db: Path | None = None, config_dir: Path | None = None) -> Path:
    if scheduler_db is not None:
        return Path(scheduler_db)
    if config_dir is not None:
        return Path(config_dir) / "shadow_scheduler.sqlite"
    return config.SCHEDULER_DB


def _resolve_state_db(state_db: Path | None = None, config_dir: Path | None = None) -> Path:
    if state_db is not None:
        return Path(state_db)
    if config_dir is not None:
        return Path(config_dir) / "state.sqlite"
    return config.STATE_DB


def _store(db_path: Path | None, config_dir: Path | None = None):
    from ipo_radar.live.forecast_ledger import ProspectiveLedgerStore

    return ProspectiveLedgerStore(_resolve_research_db(db_path, config_dir))


@research_app.callback(invoke_without_command=True)
def research_root(ctx: typer.Context, plain: PlainOption = False) -> None:
    """Run legacy `ipo research` when invoked without a subcommand, otherwise dispatch cleanly."""
    if ctx.invoked_subcommand is None:
        ops.research(ctx, plain=plain)


@experiments_app.command("list")
def experiments_list(
    ctx: typer.Context,
    db: Path | None = typer.Option(None, "--db", help="Optional path to research ledger SQLite DB."),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
    plain: PlainOption = False,
) -> None:
    """List registered prospective experiments (read-only)."""
    ui = ui_from(ctx, plain)
    try:
        exps = _store(db).list_experiments()
    except Exception as exc:
        fail(ui, redact_diagnostic(f"failed to list experiments: {type(exc).__name__}: {exc}"))
    payload = [
        {
            "experiment_id": e.experiment_id,
            "name": e.name,
            "status": e.status,
            "protocol_version": e.protocol_version,
            "bundle_version": e.bundle_version,
            "primary_segment": e.primary_segment,
            "primary_stage": e.primary_stage,
            "min_eligible_sample_size": e.min_eligible_sample_size,
            "planned_review_date": e.planned_review_date,
        }
        for e in exps
    ]
    if as_json:
        _emit_json(ui, {"experiments": payload})
        return
    if not payload:
        ui.console().print(Text("No prospective experiments registered.", style=DIM))
        return
    for e in payload:
        ui.console().print(Text(f"{e['experiment_id']}  [{e['status']}]  {e['primary_segment']}/{e['primary_stage']}  {e['name']}"))


@experiments_app.command("show")
def experiments_show(
    ctx: typer.Context,
    experiment_id: str = typer.Argument(..., help="Registered experiment ID."),
    db: Path | None = typer.Option(None, "--db", help="Optional path to research ledger SQLite DB."),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
    plain: PlainOption = False,
) -> None:
    """Show the complete immutable protocol specification of an experiment (read-only)."""
    ui = ui_from(ctx, plain)
    try:
        exp = _store(db).get_experiment(experiment_id)
    except Exception as exc:
        fail(ui, redact_diagnostic(f"{type(exc).__name__}: {exc}"))
    if as_json:
        _emit_json(ui, exp.to_dict())
        return
    ui.console().print(Text(f"Experiment {exp.experiment_id} ({exp.status})"))
    ui.console().print(Text(f"  Protocol:  {exp.protocol_version} | checksum={exp.protocol_checksum[:16]}..."))
    ui.console().print(Text(f"  Bundle:    {exp.bundle_version} ({exp.bundle_sha256[:16]}...)"))
    ui.console().print(Text(f"  Primary:   {exp.primary_segment} / {exp.primary_stage} | review={exp.planned_review_date}"))


@experiments_app.command("validate")
def experiments_validate(
    ctx: typer.Context,
    experiment_id: str = typer.Argument(..., help="Registered experiment ID."),
    bundle_dir: Path | None = typer.Option(None, "--bundle-dir", help="Research bundle directory to cross-check."),
    db: Path | None = typer.Option(None, "--db", help="Optional path to research ledger SQLite DB."),
    config_dir: Path | None = typer.Option(None, "--config-dir", help="Optional private config directory."),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
    plain: PlainOption = False,
) -> None:
    """Validate an experiment's protocol checksum and optional bundle compatibility (read-only)."""
    ui = ui_from(ctx, plain)
    try:
        res = _store(db, config_dir).validate_experiment(experiment_id, bundle_dir=bundle_dir)
    except Exception as exc:
        fail(ui, redact_diagnostic(f"{type(exc).__name__}: {exc}"))
    if as_json:
        _emit_json(ui, res)
    else:
        ui.console().print(Text(f"valid={res['valid']} status={res['status']} errors={res['errors']}"))
    if not res["valid"]:
        raise typer.Exit(EXIT_ERROR)


def _effective_bundle_dir(bundle_dir: Path | None, db: Path | None, config_dir: Path | None) -> Path | None:
    if bundle_dir is not None:
        return Path(bundle_dir)
    if db is None and config_dir is None and DEFAULT_RESEARCH_BUNDLE_DIR.exists():
        return DEFAULT_RESEARCH_BUNDLE_DIR
    return None


@experiments_app.command("create")
def experiments_create(
    ctx: typer.Context,
    experiment_id: str | None = typer.Option(None, "--experiment-id", "--id", help="Unique experiment ID (default auto-generated)."),
    name: str = typer.Option("Primary Prospective Shadow Validation", "--name", help="Human-readable experiment name."),
    bundle_dir: Path | None = typer.Option(None, "--bundle-dir", help="Validated Task 07D.1 research bundle directory."),
    ipos_path: Path | None = typer.Option(None, "--ipos-path", help="Audited historical Parquet path for dataset SHA-256 verification."),
    planned_review_date: str = typer.Option("2027-06-30", "--planned-review-date", help="Pre-registered review date (YYYY-MM-DD)."),
    min_sample_size: int = typer.Option(50, "--min-sample-size", help="Minimum eligible closing sample floor (>=50)."),
    db: Path | None = typer.Option(None, "--db", help="Optional path to research ledger SQLite DB."),
    config_dir: Path | None = typer.Option(None, "--config-dir", help="Optional private config directory."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Validate creation plan without mutating SQLite storage."),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
    plain: PlainOption = False,
) -> None:
    """Register a new DRAFT prospective experiment anchored to a verified research bundle and audited dataset."""
    ui = ui_from(ctx, plain)
    from ipo_radar.data import label_audit as LA
    from ipo_radar.live.forecast_ledger import ProspectiveLedgerStore
    from ipo_radar.model import prospective as PR, research_bundle_07d as RB7

    bdir = Path(bundle_dir or DEFAULT_RESEARCH_BUNDLE_DIR)
    hpath = Path(ipos_path or config.IPOS_PARQUET)
    rdb = _resolve_research_db(db, config_dir)

    try:
        bundle = RB7.load_and_validate_research_bundle(bdir)
        ds_meta = LA.validate_training_parquet(hpath)
        now_dt = datetime.now(timezone.utc)
        eid = experiment_id or f"EXP_08B2_{now_dt.strftime('%Y%m%d')}"
        exp = PR.build_experiment_from_bundle(
            bundle,
            experiment_id=eid,
            name=name,
            dataset_sha256=str(ds_meta["parquet_sha256"]),
            planned_review_date=planned_review_date,
            min_eligible_sample_size=int(min_sample_size),
            created_at_utc=now_dt,
        )
        if dry_run:
            preview = ProspectiveLedgerStore.preview_create_experiment_readonly(
                rdb,
                experiment=exp,
                bundle_dir=bdir,
                require_packaged_bundle=True,
            )
            if as_json:
                _emit_json(ui, preview)
            else:
                ui.console().print(
                    Text(f"dry_run=True action=create experiment_id={exp.experiment_id} would_succeed={preview['would_succeed']} errors={preview['errors']}")
                )
            if not preview["would_succeed"]:
                raise typer.Exit(EXIT_ERROR)
            return

        created = ProspectiveLedgerStore(rdb).register_experiment(
            exp,
            allow_existing=False,
            require_fingerprints=True,
            require_packaged_bundle=True,
        )
        out_payload = {"dry_run": False, "created": True, "experiment": created.to_dict()}
        if as_json:
            _emit_json(ui, out_payload)
        else:
            ui.console().print(Text(f"Created experiment {created.experiment_id} status={created.status}"))
    except typer.Exit:
        raise
    except Exception as exc:
        fail(ui, redact_diagnostic(f"{type(exc).__name__}: {exc}"))


def _run_lifecycle_transition(
    ctx: typer.Context,
    *,
    experiment_id: str,
    target_status: str,
    action_mode: str,
    expected_from_status: str | None = None,
    require_reason: bool = False,
    allow_concurrent_active: bool = True,
    reason: str = "",
    bundle_dir: Path | None = None,
    db: Path | None = None,
    config_dir: Path | None = None,
    dry_run: bool = False,
    as_json: bool = False,
    plain: bool = False,
) -> None:
    ui = ui_from(ctx, plain)
    from ipo_radar.live.forecast_ledger import ProspectiveLedgerStore

    rdb = _resolve_research_db(db, config_dir)
    eff_bdir = _effective_bundle_dir(bundle_dir, db, config_dir)
    try:
        if dry_run:
            res = ProspectiveLedgerStore.preview_lifecycle_transition_readonly(
                rdb,
                experiment_id=experiment_id,
                target_status=target_status,
                expected_from_status=expected_from_status,
                bundle_dir=eff_bdir,
                reason=reason,
                require_reason=require_reason,
                require_packaged_bundle=False,
                allow_concurrent_active=allow_concurrent_active,
            )
            if as_json:
                _emit_json(ui, res)
            else:
                ui.console().print(
                    Text(f"dry_run=True action={action_mode} id={experiment_id} would_succeed={res['would_succeed']} errors={res['errors']}")
                )
            if not res["would_succeed"]:
                raise typer.Exit(EXIT_ERROR)
            return

        updated = ProspectiveLedgerStore(rdb).transition_experiment_status(
            experiment_id,
            target_status,
            reason=reason,
            expected_from_status=expected_from_status,
            bundle_dir=eff_bdir,
            require_reason=require_reason,
            require_packaged_bundle=False,
            allow_concurrent_active=allow_concurrent_active,
            action_mode=action_mode,
        )
        out = {"dry_run": False, "action": action_mode, "experiment": updated.to_dict()}
        if as_json:
            _emit_json(ui, out)
        else:
            ui.console().print(Text(f"{action_mode}: {updated.experiment_id} status={updated.status}"))
    except typer.Exit:
        raise
    except Exception as exc:
        fail(ui, redact_diagnostic(f"{type(exc).__name__}: {exc}"))


@experiments_app.command("freeze")
def experiments_freeze(
    ctx: typer.Context,
    experiment_id: str = typer.Argument(..., help="Registered DRAFT experiment ID."),
    reason: str = typer.Option("", "--reason", help="Optional note recorded in ledger audit history."),
    bundle_dir: Path | None = typer.Option(None, "--bundle-dir", help="Research bundle directory to verify before freezing."),
    db: Path | None = typer.Option(None, "--db", help="Optional path to research ledger SQLite DB."),
    config_dir: Path | None = typer.Option(None, "--config-dir", help="Optional private config directory."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Preview freeze validation without mutating storage."),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
    plain: PlainOption = False,
) -> None:
    """Freeze a DRAFT experiment protocol prior to authorized activation."""
    _run_lifecycle_transition(
        ctx, experiment_id=experiment_id, target_status="FROZEN", action_mode="freeze",
        expected_from_status="DRAFT", reason=reason, bundle_dir=bundle_dir, db=db,
        config_dir=config_dir, dry_run=dry_run, as_json=as_json, plain=plain,
    )


@experiments_app.command("activate")
def experiments_activate(
    ctx: typer.Context,
    experiment_id: str = typer.Argument(..., help="Registered FROZEN experiment ID."),
    reason: str = typer.Option("", "--reason", help="Optional authorization note."),
    bundle_dir: Path | None = typer.Option(None, "--bundle-dir", help="Research bundle directory to verify prior to activation."),
    allow_concurrent_active: bool = typer.Option(False, "--allow-concurrent-active", help="Explicitly permit activating alongside another ACTIVE experiment."),
    db: Path | None = typer.Option(None, "--db", help="Optional path to research ledger SQLite DB."),
    config_dir: Path | None = typer.Option(None, "--config-dir", help="Optional private config directory."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Preview activation preconditions without activating."),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
    plain: PlainOption = False,
) -> None:
    """Activate a FROZEN experiment (refuses invalid, changed-bundle, PAUSED, or already-ACTIVE states)."""
    _run_lifecycle_transition(
        ctx, experiment_id=experiment_id, target_status="ACTIVE", action_mode="activate",
        expected_from_status="FROZEN", allow_concurrent_active=allow_concurrent_active,
        reason=reason, bundle_dir=bundle_dir, db=db, config_dir=config_dir,
        dry_run=dry_run, as_json=as_json, plain=plain,
    )


@experiments_app.command("pause")
def experiments_pause(
    ctx: typer.Context,
    experiment_id: str = typer.Argument(..., help="ACTIVE experiment ID to pause."),
    reason: str = typer.Option("", "--reason", help="Operational reason for pausing."),
    db: Path | None = typer.Option(None, "--db", help="Optional path to research ledger SQLite DB."),
    config_dir: Path | None = typer.Option(None, "--config-dir", help="Optional private config directory."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Preview pause transition without mutating storage."),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
    plain: PlainOption = False,
) -> None:
    """Temporarily pause an ACTIVE experiment while preserving original activation identity and missed-window denominators."""
    _run_lifecycle_transition(
        ctx, experiment_id=experiment_id, target_status="PAUSED", action_mode="pause",
        expected_from_status="ACTIVE", reason=reason, db=db, config_dir=config_dir,
        dry_run=dry_run, as_json=as_json, plain=plain,
    )


@experiments_app.command("resume")
def experiments_resume(
    ctx: typer.Context,
    experiment_id: str = typer.Argument(..., help="PAUSED experiment ID to resume."),
    reason: str = typer.Option("", "--reason", help="Operational reason for resuming."),
    bundle_dir: Path | None = typer.Option(None, "--bundle-dir", help="Research bundle directory to re-verify on resume."),
    db: Path | None = typer.Option(None, "--db", help="Optional path to research ledger SQLite DB."),
    config_dir: Path | None = typer.Option(None, "--config-dir", help="Optional private config directory."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Preview resume validation without mutating storage."),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
    plain: PlainOption = False,
) -> None:
    """Resume a PAUSED experiment preserving its original activated_at_utc and denominator accountability."""
    _run_lifecycle_transition(
        ctx, experiment_id=experiment_id, target_status="ACTIVE", action_mode="resume",
        expected_from_status="PAUSED", reason=reason, bundle_dir=bundle_dir, db=db,
        config_dir=config_dir, dry_run=dry_run, as_json=as_json, plain=plain,
    )


@experiments_app.command("invalidate")
def experiments_invalidate(
    ctx: typer.Context,
    experiment_id: str = typer.Argument(..., help="Experiment ID to invalidate."),
    reason: str = typer.Option(..., "--reason", help="Mandatory documented reason for invalidation."),
    db: Path | None = typer.Option(None, "--db", help="Optional path to research ledger SQLite DB."),
    config_dir: Path | None = typer.Option(None, "--config-dir", help="Optional private config directory."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Preview invalidation transition without mutating storage."),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
    plain: PlainOption = False,
) -> None:
    """Permanently invalidate an experiment (requires explicit `--reason`; preserves immutable records)."""
    _run_lifecycle_transition(
        ctx, experiment_id=experiment_id, target_status="INVALIDATED", action_mode="invalidate",
        require_reason=True, reason=reason, db=db, config_dir=config_dir,
        dry_run=dry_run, as_json=as_json, plain=plain,
    )


@experiments_app.command("complete")
def experiments_complete(
    ctx: typer.Context,
    experiment_id: str = typer.Argument(..., help="ACTIVE or PAUSED experiment ID to mark completed."),
    reason: str = typer.Option("", "--reason", help="Completion summary note."),
    db: Path | None = typer.Option(None, "--db", help="Optional path to research ledger SQLite DB."),
    config_dir: Path | None = typer.Option(None, "--config-dir", help="Optional private config directory."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Preview completion transition without mutating storage."),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
    plain: PlainOption = False,
) -> None:
    """Mark an ACTIVE or PAUSED prospective validation experiment as COMPLETED."""
    _run_lifecycle_transition(
        ctx, experiment_id=experiment_id, target_status="COMPLETED", action_mode="complete",
        reason=reason, db=db, config_dir=config_dir,
        dry_run=dry_run, as_json=as_json, plain=plain,
    )


@experiments_app.command("archive")
def experiments_archive(
    ctx: typer.Context,
    experiment_id: str = typer.Argument(..., help="Experiment ID to archive."),
    reason: str = typer.Option("", "--reason", help="Archival note."),
    db: Path | None = typer.Option(None, "--db", help="Optional path to research ledger SQLite DB."),
    config_dir: Path | None = typer.Option(None, "--config-dir", help="Optional private config directory."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Preview archive transition without mutating storage."),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
    plain: PlainOption = False,
) -> None:
    """Archive an eligible experiment after completion or invalidation."""
    _run_lifecycle_transition(
        ctx, experiment_id=experiment_id, target_status="ARCHIVED", action_mode="archive",
        reason=reason, db=db, config_dir=config_dir,
        dry_run=dry_run, as_json=as_json, plain=plain,
    )


@ledger_app.command("status")
def ledger_status(
    ctx: typer.Context,
    db: Path | None = typer.Option(None, "--db", help="Optional path to research ledger SQLite DB."),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
    plain: PlainOption = False,
) -> None:
    """Show read-only summary counts and integrity status of the prospective prediction ledger."""
    ui = ui_from(ctx, plain)
    try:
        summary = _store(db).status_summary()
    except Exception as exc:
        fail(ui, redact_diagnostic(f"{type(exc).__name__}: {exc}"))
    if as_json:
        _emit_json(ui, summary)
        return
    c = summary["counts"]
    ui.console().print(Text(f"schema_v={summary['schema_version']} verified={summary['verified']}"))
    ui.console().print(Text(f"  experiments={c['experiments']} forecasts={c['prospective_forecasts']} eligibility={c['eligibility_records']} audit_events={c['audit_events']}"))


@ledger_app.command("verify")
def ledger_verify(
    ctx: typer.Context,
    db: Path | None = typer.Option(None, "--db", help="Optional path to research ledger SQLite DB."),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
    plain: PlainOption = False,
) -> None:
    """Verify SQLite PRAGMA integrity_check and SHA-256 checksums across every ledger table (read-only)."""
    ui = ui_from(ctx, plain)
    try:
        res = _store(db).verify_integrity()
    except Exception as exc:
        fail(ui, redact_diagnostic(f"{type(exc).__name__}: {exc}"))
    if as_json:
        _emit_json(ui, res)
    else:
        ui.console().print(Text(f"verified={res['verified']} schema_v={res['schema_version']} errors={res['errors']}"))
    if not res["verified"]:
        raise typer.Exit(EXIT_ERROR)


@ledger_app.command("export")
def ledger_export(
    ctx: typer.Context,
    aggregate_only: bool = typer.Option(False, "--aggregate-only", help="Required safety flag allowing aggregate counts/coverage export without private row IDs."),
    db: Path | None = typer.Option(None, "--db", help="Optional path to research ledger SQLite DB."),
    out: Path | None = typer.Option(None, "--out", help="Optional destination JSON path."),
    experiment_id: str | None = typer.Option(None, "--experiment-id", help="Optional filter for one experiment."),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
    plain: PlainOption = False,
) -> None:
    """Export strictly aggregate-only ledger coverage statistics (row-level exports blocked)."""
    ui = ui_from(ctx, plain)
    if not aggregate_only:
        fail(ui, "refusing non-aggregate export: pass --aggregate-only to keep row-level IPO records private")
    try:
        payload = _store(db).export_aggregate_only(out_path=out, experiment_id=experiment_id)
    except Exception as exc:
        fail(ui, redact_diagnostic(f"{type(exc).__name__}: {exc}"))
    if as_json or out is None:
        _emit_json(ui, payload)
    else:
        ui.console().print(Text(redact_diagnostic(f"wrote aggregate-only summary to {out}")))


@research_app.command("readiness")
def research_readiness(
    ctx: typer.Context,
    db: Path | None = typer.Option(None, "--db", help="Optional path to research ledger SQLite DB."),
    bundle_dir: Path | None = typer.Option(None, "--bundle-dir", help="Optional research bundle directory."),
    state_db: Path | None = typer.Option(None, "--state-db", help="Optional path to snapshot SQLite DB."),
    scheduler_db: Path | None = typer.Option(None, "--scheduler-db", help="Optional path to scheduler state SQLite DB."),
    ipos_path: Path | None = typer.Option(None, "--ipos-path", help="Optional path to audited historical Parquet."),
    backups_dir: Path | None = typer.Option(None, "--backups-dir", help="Optional private backups root directory."),
    config_dir: Path | None = typer.Option(None, "--config-dir", help="Optional private config directory."),
    experiment_id: str | None = typer.Option(None, "--experiment-id", help="Optional target experiment ID to evaluate."),
    strict: bool = typer.Option(False, "--strict", help="Exit with code 2 unless `preflight.ready_for_operator_activation` is true."),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
    plain: PlainOption = False,
) -> None:
    """Offline structured operational readiness and activation preflight (zero network calls or writes)."""
    ui = ui_from(ctx, plain)
    from ipo_radar.live.readiness import evaluate_readiness

    report = evaluate_readiness(
        research_db=db,
        bundle_dir=bundle_dir,
        state_db=state_db,
        scheduler_db=scheduler_db,
        ipos_path=ipos_path,
        backups_dir=backups_dir,
        config_dir=config_dir,
        experiment_id=experiment_id,
    )
    if as_json:
        _emit_json(ui, report)
    else:
        pf = report.get("preflight", {})
        nxt = pf.get("next_operator_action") or {}
        mg = report.get("monitoring_governance") or {}
        ui.console().print(
            Text(
                f"preflight={pf.get('preflight_status')} "
                f"ready_activation={pf.get('ready_for_operator_activation')} "
                f"offline_sim={report['ready_for_offline_simulation']} "
                f"exp_reg={report['ready_for_experiment_registration']} "
                f"shadow={report['ready_for_shadow_logging']} "
                f"live={report['ready_for_live_collection']} "
                f"soak={report['operational_soak_complete']}"
            )
        )
        ui.console().print(
            Text(
                f"  blockers={pf.get('blocker_reason_codes', [])} "
                f"advisories={pf.get('advisory_codes', [])}"
            )
        )
        ui.console().print(
            Text(
                f"  monitor_review={mg.get('review_state')} "
                f"promotion_decision={mg.get('promotion_decision')} "
                f"next_action={nxt.get('command')}"
            )
        )
        for chk in report["checks"]:
            ui.console().print(Text(f"  [{chk['status']}] {chk['name']}: {chk['detail']}"))
    if strict and not (report.get("preflight") or {}).get("ready_for_operator_activation"):
        raise typer.Exit(EXIT_NOT_AVAILABLE)


@research_app.command("demo")
def research_demo(
    ctx: typer.Context,
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
    plain: PlainOption = False,
) -> None:
    """Run an isolated synthetic offline demonstration in a temporary directory (zero live DB or network calls)."""
    ui = ui_from(ctx, plain)
    from ipo_radar.live.forecast_ledger import ProspectiveLedgerStore
    from ipo_radar.model import cutoffs, features as F, prospective as PR, research_bundle_07d as RB7

    with tempfile.TemporaryDirectory() as td:
        tmp_db = Path(td) / "demo_research_ledger.sqlite"
        backup_dir = Path(td) / "backups"
        store = ProspectiveLedgerStore(tmp_db)

        sched_close = cutoffs.ist_to_utc(date(2026, 12, 10), cutoffs.FINAL_CLOSE_TIME_IST)[1]
        exp_payload = dict(
            experiment_id="DEMO_SYNTHETIC_08A",
            name="Synthetic Offline Task 08A Demo",
            protocol_version=PR.PROTOCOL_VERSION_08A,
            bundle_version="demo-07d.1",
            bundle_sha256="0" * 64,
            dataset_sha256="demo-dataset",
            feature_schema_version=F.FEATURE_SCHEMA_VERSION,
            feature_registry_hash=PR.compute_feature_registry_hash(),
            preprocessing_config_hash=PR.compute_preprocessing_config_hash(),
            calibration_config_hash=PR.compute_calibration_config_hash(None),
            ordered_feature_schema_hash=PR.compute_ordered_feature_schema_hash({st: F.stage_features(st) for st in F.STAGES}),
            baseline_policy_version=PR.BASELINE_POLICY_VERSION,
            fallback_policy_version=PR.FALLBACK_POLICY_VERSION,
            source_fingerprint="demo-src",
            created_at_utc="2026-12-10T00:00:00Z",
            activated_at_utc=None,
            planned_review_date="2027-06-30",
            planned_sample_reviews=(50, 82, 166),
            min_eligible_sample_size=50,
            primary_segment="IN_MAIN",
            primary_stage="close",
            secondary_hypotheses=PR.DEFAULT_SECONDARY_HYPOTHESES,
            acceptance_criteria=dict(PR.DEFAULT_ACCEPTANCE_CRITERIA),
            power_analysis=PR.compute_prospective_power_analysis(),
            status="DRAFT",
        )
        exp_spec = PR.ProspectiveExperiment(**exp_payload, protocol_checksum=PR.compute_protocol_checksum(exp_payload))
        store.register_experiment(exp_spec)
        store.transition_experiment_status("DEMO_SYNTHETIC_08A", "FROZEN", reason="synthetic demo freeze")
        store.transition_experiment_status(
            "DEMO_SYNTHETIC_08A",
            "ACTIVE",
            reason="synthetic isolated demo activation",
            now_utc=datetime(2026, 12, 10, 0, 1, tzinfo=timezone.utc),
        )

        crec = RB7.make_closing_forecast_record(
            canonical_ipo_id="IN_MAIN:SYNTH_DEMO_1",
            ipo_id="IN_MAIN:SYNTH_DEMO_1",
            market="IN_MAIN",
            source_stage="close",
            predicted_at_utc="2026-12-10T12:31:00Z",
            prediction_cutoff_utc=sched_close.isoformat(),
            feature_input_hash="demo_feat_hash_1",
            bundle_version="demo-07d.1",
            bundle_hash="0" * 64,
            point_pred=14.5,
            point_source="ml_candidate",
            interval_p10=-2.0,
            interval_p90=34.0,
            interval_method="rolling_cqr",
            p_positive=0.81,
            prob_source="ml_uncalibrated",
            baseline_pred=11.0,
            baseline_id="B1",
            baseline_history_hash="demo_hist_hash",
            fallback_reasons=[],
            missing_inputs=[],
            warnings=[],
            decision_status={"point": "candidate_for_prospective_validation", "interval": "candidate_for_prospective_validation", "probability": "candidate_for_prospective_validation"},
            data_availability={"has_issue_schedule": True, "has_any_sub": True},
        )
        pred_close = RB7.ResearchPrediction(
            ipo_id="IN_MAIN:SYNTH_DEMO_1",
            market="IN_MAIN",
            requested_stage="close",
            source_stage="close",
            source_cutoff_utc=sched_close.isoformat(),
            is_reused_estimate=False,
            point_pred=14.5,
            point_source="ml_candidate",
            interval_p10=-2.0,
            interval_p90=34.0,
            interval_method="rolling_cqr",
            p_positive=0.81,
            prob_source="ml_uncalibrated",
            fallback_reasons=[],
            missing_inputs=[],
            warnings=[],
            decision_status={"point": "candidate_for_prospective_validation", "interval": "candidate_for_prospective_validation", "probability": "candidate_for_prospective_validation"},
            bundle_version="demo-07d.1",
            latency_ms=1.0,
            predicted_at_utc="2026-12-10T12:31:00Z",
            feature_input_hash="demo_feat_hash_1",
            bundle_hash="0" * 64,
            baseline_pred=11.0,
            baseline_id="B1",
            baseline_history_hash="demo_hist_hash",
            closing_record=crec,
            private_baseline_provenance={"n_segment_eligible": 25, "contributing_ipo_ids": ["IN_MAIN:PRIOR1"], "latest_eligible_outcome_utc": "2026-12-05T04:30:00+00:00", "baseline_cutoff_utc": sched_close.isoformat()},
        )
        rec_c, created_c = store.record_shadow_prediction(
            experiment_id="DEMO_SYNTHETIC_08A",
            prediction=pred_close,
            company_name="Synthetic Demo IPO",
            open_date=date(2026, 12, 8),
            close_date=date(2026, 12, 10),
            listing_date=date(2026, 12, 15),
            scheduled_cutoff_utc=sched_close,
            observation_available_utc=datetime(2026, 12, 10, 12, 20, tzinfo=timezone.utc),
            timestamp_provenance="source_and_observed",
        )
        pred_prelist = RB7.ResearchPrediction(
            **{
                **pred_close.__dict__,
                "requested_stage": "pre_listing",
                "is_reused_estimate": True,
                "point_source": "reused_close",
                "closing_record": crec,
            }
        )
        rec_p, _ = store.record_shadow_prediction(
            experiment_id="DEMO_SYNTHETIC_08A",
            prediction=pred_prelist,
            company_name="Synthetic Demo IPO",
            open_date=date(2026, 12, 8),
            close_date=date(2026, 12, 10),
            listing_date=date(2026, 12, 15),
            scheduled_cutoff_utc=sched_close,
            observation_available_utc=datetime(2026, 12, 10, 12, 20, tzinfo=timezone.utc),
            timestamp_provenance="source_and_observed",
        )
        store.record_eligibility_event(
            experiment_id="DEMO_SYNTHETIC_08A",
            canonical_ipo_id="IN_MAIN:SYNTH_ABSENT",
            company_name="Missed Window IPO",
            market_segment="IN_MAIN",
            requested_stage="close",
            eligibility_status="missing_schedule",
            reasons=["missing_issue_schedule"],
        )
        integrity = store.verify_integrity()
        backup_meta = store.backup_database(backup_dir)
        export_agg = store.export_aggregate_only(experiment_id="DEMO_SYNTHETIC_08A")
        summary = redact_mapping({
            "synthetic_demo_only": True,
            "closing_committed": created_c,
            "pre_listing_reused_from_prediction_id": rec_p.reused_from_prediction_id == rec_c.prediction_id,
            "integrity_verified": integrity["verified"],
            "backup_bytes": backup_meta["bytes"],
            "coverage": export_agg["coverage"],
        })
    if as_json:
        _emit_json(ui, summary)
        return
    ui.console().print(Text(f"Synthetic Task 08A demo passed: verified={summary['integrity_verified']}, close_link={summary['pre_listing_reused_from_prediction_id']}"))


# ---- Scheduler Subcommands (Read-Only, Isolated Simulation, or Gated Live) ---
@scheduler_app.command("status")
def scheduler_status(
    ctx: typer.Context,
    config_dir: Path | None = typer.Option(None, "--config-dir", help="Optional private config directory."),
    scheduler_db: Path | None = typer.Option(None, "--scheduler-db", help="Optional scheduler SQLite DB path."),
    db: Path | None = typer.Option(None, "--db", help="Optional research ledger SQLite DB path."),
    state_db: Path | None = typer.Option(None, "--state-db", help="Optional snapshot SQLite DB path."),
    experiment_id: str | None = typer.Option(None, "--experiment-id", help="Optional experiment ID focus."),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
    plain: PlainOption = False,
) -> None:
    """Show read-only scheduler state, leases, calendar config, and 20-field operational observability summary."""
    ui = ui_from(ctx, plain)
    from ipo_radar.live import forecast_ledger as FL, runtime as RT, shadow_scheduler as SS
    from ipo_radar.model import scheduler as MS

    rdb = _resolve_research_db(db, config_dir)
    sch_db = _resolve_scheduler_db(scheduler_db, config_dir)
    sdb = _resolve_state_db(state_db, config_dir)

    cal = MS.load_market_calendar()
    now_dt = datetime.now(timezone.utc)
    sch_ro = SS.SchedulerStateStore.inspect_readonly(sch_db)
    led_ro = FL.ProspectiveLedgerStore.inspect_readonly(rdb)
    dashboard = RT.build_operational_status(
        config_dir=config_dir,
        research_db=rdb,
        state_db=sdb,
        scheduler_db=sch_db,
        experiment_id=experiment_id,
        now_utc=now_dt,
    )
    lock_ro = RT.inspect_runtime_lock_readonly(config_dir)
    payload = redact_mapping({
        "offline_only": True,
        "network_calls": 0,
        "service_installed": False,
        "market_context": MS.evaluate_market_day_context(now_dt, cal),
        "scheduler_state": sch_ro,
        "experiments_by_status": led_ro.get("experiments_by_status", {}),
        "runtime_lock": lock_ro,
        "operational_dashboard": dashboard,
    })
    if as_json:
        _emit_json(ui, payload)
        return
    ui.console().print(
        Text(
            f"scheduler_db_exists={sch_ro['exists']} state={dashboard['scheduler_state']} "
            f"tracked_ipos={sch_ro['tracked_ipos']} soak={dashboard['soak_status']} "
            f"tz={cal.timezone_name} trading_day={payload['market_context']['is_trading_day']}"
        )
    )


@scheduler_app.command("plan")
def scheduler_plan(
    ctx: typer.Context,
    config_dir: Path | None = typer.Option(None, "--config-dir", help="Optional private config directory."),
    scheduler_db: Path | None = typer.Option(None, "--scheduler-db", help="Optional scheduler SQLite DB path."),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
    plain: PlainOption = False,
) -> None:
    """Show read-only IST/UTC schedule plan and due/pending windows without mutating state."""
    ui = ui_from(ctx, plain)
    import sqlite3
    from contextlib import closing
    from ipo_radar.live import merge as _merge_mod, shadow_scheduler as SS
    from ipo_radar.model import scheduler as MS

    cal = MS.load_market_calendar()
    now_dt = datetime.now(timezone.utc)
    sch_path = _resolve_scheduler_db(scheduler_db, config_dir)
    schedules_out: list[dict[str, Any]] = []
    resolutions: list[MS.IPOScheduleResolution] = []
    if sch_path.exists() and not sch_path.is_symlink():
        with closing(sqlite3.connect(f"file:{sch_path}?mode=ro", uri=True)) as conn:
            if conn.execute(f"SELECT 1 FROM sqlite_master WHERE type='table' AND name='{SS.SCHEDULES_TABLE}'").fetchone():
                for (sjson,) in conn.execute(
                    f"SELECT schedule_json FROM {SS.SCHEDULES_TABLE} ORDER BY canonical_ipo_id ASC"
                ).fetchall():
                    doc = json.loads(str(sjson))
                    raw_ipo = doc.get("ipo") or {}
                    ipo = _merge_mod._decode({
                        **raw_ipo,
                        "open_date": date.fromisoformat(raw_ipo["open_date"]) if raw_ipo.get("open_date") else None,
                        "close_date": date.fromisoformat(raw_ipo["close_date"]) if raw_ipo.get("close_date") else None,
                        "listing_date": date.fromisoformat(raw_ipo["listing_date"]) if raw_ipo.get("listing_date") else None,
                    }) if isinstance(raw_ipo, dict) and raw_ipo.get("sub") else None
                    if ipo is None:
                        from ipo_radar.schema import LiveIPO
                        ipo = LiveIPO(
                            ipo_id=str(raw_ipo.get("ipo_id", "")),
                            company=str(raw_ipo.get("company", "")),
                            market=str(raw_ipo.get("market", "OTHER")),
                            symbol=str(raw_ipo.get("symbol", "")),
                            exchange=str(raw_ipo.get("exchange", "")),
                            status=str(raw_ipo.get("status", "")),
                            open_date=date.fromisoformat(raw_ipo["open_date"]) if raw_ipo.get("open_date") else None,
                            close_date=date.fromisoformat(raw_ipo["close_date"]) if raw_ipo.get("close_date") else None,
                            listing_date=date.fromisoformat(raw_ipo["listing_date"]) if raw_ipo.get("listing_date") else None,
                        )
                    prev = (doc.get("resolution") or {}).get("windows")
                    res = MS.resolve_ipo_schedule(ipo, cal, now_utc=now_dt, previous_schedule=prev)
                    resolutions.append(res)
                    schedules_out.append(res.to_dict())
    need_poll, poll_reason = MS.should_poll_providers(resolutions, cal, now_utc=now_dt)
    payload = redact_mapping({
        "offline_only": True,
        "network_calls": 0,
        "market_context": MS.evaluate_market_day_context(now_dt, cal),
        "should_poll_providers": need_poll,
        "poll_reason": poll_reason,
        "tracked_count": len(schedules_out),
        "schedules": schedules_out,
    })
    if as_json:
        _emit_json(ui, payload)
        return
    ui.console().print(Text(f"tracked={len(schedules_out)} should_poll={need_poll} ({poll_reason})"))


@scheduler_app.command("run-once")
def scheduler_run_once(
    ctx: typer.Context,
    live: bool = typer.Option(False, "--live/--offline", help="Enable authorized live NSE/Chittorgarh HTTP collection."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Inspect prerequisites and execution plan without writes or network calls."),
    force_poll: bool = typer.Option(False, "--force-poll", help="Force provider poll even outside active windows."),
    sync_live_index: bool = typer.Option(True, "--sync-live-index/--no-sync-live-index", help="Sync live NSE index close into private cache when --live."),
    config_dir: Path | None = typer.Option(None, "--config-dir", help="Optional private config directory."),
    db: Path | None = typer.Option(None, "--db", help="Optional research ledger SQLite DB path."),
    state_db: Path | None = typer.Option(None, "--state-db", help="Optional snapshot SQLite DB path."),
    scheduler_db: Path | None = typer.Option(None, "--scheduler-db", help="Optional scheduler SQLite DB path."),
    bundle_dir: Path | None = typer.Option(None, "--bundle-dir", help="Optional research bundle directory."),
    experiment_id: str | None = typer.Option(None, "--experiment-id", help="Optional ACTIVE experiment ID."),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
    plain: PlainOption = False,
) -> None:
    """Execute one coordinated recovery + scheduled inference cycle (offline by default; `--live` gated)."""
    ui = ui_from(ctx, plain)
    from ipo_radar.live import runtime as RT

    try:
        res = RT.run_once(
            config_dir=config_dir,
            research_db=db,
            state_db=state_db,
            scheduler_db=scheduler_db,
            bundle_dir=bundle_dir,
            experiment_id=experiment_id,
            live=live,
            dry_run=dry_run,
            force_poll=force_poll,
            sync_live_index=sync_live_index,
        )
    except Exception as exc:
        fail(ui, redact_diagnostic(f"{type(exc).__name__}: {exc}"))
    if as_json:
        _emit_json(ui, res)
    else:
        ui.console().print(
            Text(
                f"dry_run={res['dry_run']} live={res['live']} "
                + (
                    f"would_execute={res['would_execute_cycle']} errors={res['prerequisites']['errors']}"
                    if res["dry_run"]
                    else f"experiment={res.get('target_experiment_id')} forecasts={res['cycle'].get('forecasts_committed', 0)}"
                )
            )
        )
    if res.get("dry_run") and not res.get("would_execute_cycle"):
        raise typer.Exit(EXIT_ERROR)


@scheduler_app.command("run")
def scheduler_run(
    ctx: typer.Context,
    live: bool = typer.Option(False, "--live/--offline", help="Enable authorized live NSE/Chittorgarh HTTP collection."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Inspect loop startup prerequisites without entering the runtime loop."),
    poll_interval: float = typer.Option(300.0, "--poll-interval", help="Seconds between polling/trigger cycles."),
    max_cycles: int | None = typer.Option(None, "--max-cycles", help="Optional upper limit on cycles before clean exit."),
    config_dir: Path | None = typer.Option(None, "--config-dir", help="Optional private config directory."),
    db: Path | None = typer.Option(None, "--db", help="Optional research ledger SQLite DB path."),
    state_db: Path | None = typer.Option(None, "--state-db", help="Optional snapshot SQLite DB path."),
    scheduler_db: Path | None = typer.Option(None, "--scheduler-db", help="Optional scheduler SQLite DB path."),
    bundle_dir: Path | None = typer.Option(None, "--bundle-dir", help="Optional research bundle directory."),
    experiment_id: str | None = typer.Option(None, "--experiment-id", help="Optional ACTIVE experiment ID."),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
    plain: PlainOption = False,
) -> None:
    """Run the single-instance scheduler loop with SIGINT/SIGTERM and stop-file graceful shutdown."""
    ui = ui_from(ctx, plain)
    from ipo_radar.live import runtime as RT

    try:
        if dry_run:
            res = RT.run_once(
                config_dir=config_dir,
                research_db=db,
                state_db=state_db,
                scheduler_db=scheduler_db,
                bundle_dir=bundle_dir,
                experiment_id=experiment_id,
                live=live,
                dry_run=True,
            )
            res["mode"] = "run_loop"
            res["poll_interval_seconds"] = float(poll_interval)
            res["max_cycles"] = max_cycles
        else:
            res = RT.run_loop(
                config_dir=config_dir,
                research_db=db,
                state_db=state_db,
                scheduler_db=scheduler_db,
                bundle_dir=bundle_dir,
                experiment_id=experiment_id,
                live=live,
                poll_interval_seconds=poll_interval,
                max_cycles=max_cycles,
            )
    except Exception as exc:
        fail(ui, redact_diagnostic(f"{type(exc).__name__}: {exc}"))
    if as_json:
        _emit_json(ui, res)
    else:
        if dry_run:
            ui.console().print(Text(f"dry_run=True would_execute={res['would_execute_cycle']} errors={res['prerequisites']['errors']}"))
        else:
            ui.console().print(Text(f"scheduler_run stopped: cycles={res['cycles_executed']} reason={res['stop_reason']}"))
    if dry_run and not res.get("would_execute_cycle"):
        raise typer.Exit(EXIT_ERROR)


@scheduler_app.command("stop")
def scheduler_stop(
    ctx: typer.Context,
    dry_run: bool = typer.Option(False, "--dry-run", help="Inspect runtime lock status without creating stop sentinel."),
    config_dir: Path | None = typer.Option(None, "--config-dir", help="Optional private config directory."),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
    plain: PlainOption = False,
) -> None:
    """Request graceful stop of an active scheduler runtime via private stop-file sentinel."""
    ui = ui_from(ctx, plain)
    from ipo_radar.live import runtime as RT

    try:
        res = RT.request_runtime_stop(config_dir=config_dir, dry_run=dry_run)
    except Exception as exc:
        fail(ui, redact_diagnostic(f"{type(exc).__name__}: {exc}"))
    if as_json:
        _emit_json(ui, res)
        return
    ui.console().print(Text(f"dry_run={res['dry_run']} stop_requested={res.get('stop_requested', False)}"))


@scheduler_app.command("fault-inject")
def scheduler_fault_inject(
    ctx: typer.Context,
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
    plain: PlainOption = False,
) -> None:
    """Run all 13 isolated fault-injection and recovery checks in temporary storage (0 live calls)."""
    ui = ui_from(ctx, plain)
    from ipo_radar.live.runtime import run_fault_injection_suite

    res = run_fault_injection_suite()
    if as_json:
        _emit_json(ui, res)
    else:
        ui.console().print(Text(f"fault_injection passed={res['passed_scenarios']}/{res['total_scenarios']} all_passed={res['all_passed']}"))
    if not res["all_passed"]:
        raise typer.Exit(EXIT_ERROR)


@scheduler_app.command("service-template")
def scheduler_service_template(
    ctx: typer.Context,
    repo_dir: str = typer.Option("<REPO_DIR>", "--repo-dir", help="Placeholder or deployment repository directory."),
    venv_dir: str = typer.Option("<VENV_DIR>", "--venv-dir", help="Placeholder or deployment virtualenv directory."),
    config_dir: str = typer.Option("<CONFIG_DIR>", "--config-dir", help="Placeholder or private config directory."),
    poll_interval: float = typer.Option(300.0, "--poll-interval", help="Configured polling cadence in seconds."),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
    plain: PlainOption = False,
) -> None:
    """Generate optional non-root systemd user-service template and commands (never auto-installs)."""
    ui = ui_from(ctx, plain)
    from ipo_radar.live.runtime import render_scheduler_systemd_service

    res = render_scheduler_systemd_service(
        repo_dir=repo_dir,
        venv_dir=venv_dir,
        config_dir=config_dir,
        poll_interval_seconds=poll_interval,
    )
    if as_json:
        _emit_json(ui, res)
        return
    ui.console().print(Text(res["service_unit"]))


@scheduler_app.command("simulate")
def scheduler_simulate(
    ctx: typer.Context,
    days: int = typer.Option(10, "--days", help="Minimum virtual market days to simulate (>=10)."),
    bundle_dir: Path | None = typer.Option(None, "--bundle-dir", help="Optional research bundle directory."),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
    plain: PlainOption = False,
) -> None:
    """Run an accelerated synthetic market simulation in an isolated temporary directory."""
    ui = ui_from(ctx, plain)
    from ipo_radar.live.simulation import run_offline_simulation

    res = run_offline_simulation(days=days, bundle_dir=bundle_dir, verify=True)
    if as_json:
        _emit_json(ui, res)
    else:
        ver = res["verification"]
        ui.console().print(
            Text(
                f"simulation_days={res['virtual_days_simulated']} "
                f"verified={ver['all_passed']} ({ver['passed_count']}/{ver['total_count']}) "
                f"live_soak_complete={res['live_soak_complete']}"
            )
        )
    if not res["verification"]["all_passed"]:
        raise typer.Exit(EXIT_ERROR)


@scheduler_app.command("verify")
def scheduler_verify(
    ctx: typer.Context,
    days: int = typer.Option(10, "--days", help="Minimum virtual market days to verify (>=10)."),
    bundle_dir: Path | None = typer.Option(None, "--bundle-dir", help="Optional research bundle directory."),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
    plain: PlainOption = False,
) -> None:
    """Verify scheduler invariants via isolated offline simulation and assert all checks pass."""
    ui = ui_from(ctx, plain)
    from ipo_radar.live.simulation import run_offline_simulation

    res = run_offline_simulation(days=days, bundle_dir=bundle_dir, verify=True)
    ver = res["verification"]
    payload = redact_mapping({
        "synthetic_simulation_only": True,
        "live_soak_complete": False,
        "network_calls": 0,
        "virtual_days_simulated": res["virtual_days_simulated"],
        "bundle_mode": res["bundle_mode"],
        "verification": ver,
        "integrity": res["integrity"],
        "telemetry": res["telemetry"],
    })
    if as_json:
        _emit_json(ui, payload)
    else:
        ui.console().print(Text(f"scheduler_verify passed={ver['all_passed']} ({ver['passed_count']}/{ver['total_count']})"))
    if not ver["all_passed"]:
        raise typer.Exit(EXIT_ERROR)


# ---- Collection Subcommands --------------------------------------------------
@collection_app.command("health")
def collection_health(
    ctx: typer.Context,
    offline: bool = typer.Option(True, "--offline/--live", help="Read-only offline health & cached verification inspection."),
    config_dir: Path | None = typer.Option(None, "--config-dir", help="Optional private config directory."),
    state_db: Path | None = typer.Option(None, "--state-db", help="Optional snapshot SQLite DB path."),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
    plain: PlainOption = False,
) -> None:
    """Inspect collection orchestrator configuration, rate limits, cache state, and verification record offline."""
    ui = ui_from(ctx, plain)
    if not offline:
        fail(ui, "live probes via collection health are disabled (offline only); use `ipo research collection verify-live --json`")
    from ipo_radar.live import collection as CL, provider_verify as PV

    sdb = _resolve_state_db(state_db, config_dir)
    cfg = CL.CollectionConfig(state_db=sdb, allow_live_network=False)
    orch = CL.CollectionOrchestrator(
        [CL.HttpLiveProvider("nse"), CL.HttpLiveProvider("chittorgarh")],
        cfg=cfg,
    )
    report = orch.health_report()
    pv = PV.read_provider_verification_readonly(config_dir=config_dir)
    report["provider_verification"] = pv
    report["provider_readiness"] = (
        "pending_live_verification"
        if not pv.get("exists")
        else ("expired" if pv.get("expired") else str(pv.get("status")))
    )
    if as_json:
        _emit_json(ui, report)
        return
    ui.console().print(
        Text(
            f"offline_only={report['offline_only']} providers={len(report['providers'])} "
            f"snapshot_db_exists={report['snapshot_db']['exists']} "
            f"provider_readiness={report['provider_readiness']}"
        )
    )


@collection_app.command("verify-live")
def collection_verify_live(
    ctx: typer.Context,
    dry_run: bool = typer.Option(False, "--dry-run", help="Inspect endpoints, policies, and index coverage without making HTTP requests."),
    config_dir: Path | None = typer.Option(None, "--config-dir", help="Optional private config directory."),
    ttl_hours: float = typer.Option(24.0, "--ttl-hours", help="Verification record validity window in hours."),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
    plain: PlainOption = False,
) -> None:
    """Verify live NSE, Chittorgarh, and market index endpoints and save expiring private verification evidence."""
    ui = ui_from(ctx, plain)
    from ipo_radar.live.provider_verify import verify_live_providers

    try:
        res = verify_live_providers(
            config_dir=config_dir,
            allow_live_network=(not dry_run),
            dry_run=dry_run,
            ttl_hours=ttl_hours,
            persist=(not dry_run),
        )
    except Exception as exc:
        fail(ui, redact_diagnostic(f"{type(exc).__name__}: {exc}"))
    if as_json:
        _emit_json(ui, res)
    else:
        ui.console().print(
            Text(
                f"dry_run={res['dry_run']} status={res['status']} verified={res.get('verified', False)} "
                f"network_calls={res['network_calls']}"
            )
        )
    if (not dry_run) and not res.get("verified"):
        raise typer.Exit(EXIT_ERROR)


# ---- Provider Capability Subcommands (Read-Only, Offline) --------------------
@providers_app.command("capabilities")
def providers_capabilities(
    ctx: typer.Context,
    config_dir: Path | None = typer.Option(None, "--config-dir", help="Optional private config directory."),
    live_cache_dir: Path | None = typer.Option(None, "--live-cache-dir", help="Optional live-cache directory."),
    state_db: Path | None = typer.Option(None, "--state-db", help="Optional snapshot SQLite DB path."),
    indices_parquet: Path | None = typer.Option(None, "--indices-parquet", help="Optional market indices Parquet path."),
    bundle_dir: Path | None = typer.Option(None, "--bundle-dir", help="Optional research bundle directory."),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
    plain: PlainOption = False,
) -> None:
    """Inspect provider health, feature coverage, semantic equivalence, and abstention policy offline."""
    ui = ui_from(ctx, plain)
    from ipo_radar.live.provider_resilience import evaluate_provider_capabilities

    try:
        report = evaluate_provider_capabilities(
            config_dir=config_dir,
            live_cache_dir=live_cache_dir,
            state_db=state_db,
            indices_parquet=indices_parquet,
            bundle_dir=bundle_dir,
        )
    except Exception as exc:
        fail(ui, redact_diagnostic(f"{type(exc).__name__}: {exc}"))
    if as_json:
        _emit_json(ui, report)
        return
    ph = report["provider_health"]
    ui.console().print(
        Text(
            f"mode={report['operational_mode']} nse={ph['nse']['state']} "
            f"chittorgarh={ph['chittorgarh']['state']} indices={ph['market_indices']['state']} "
            f"eligible_ipos={report['current_policy_eligibility']['eligible_ipo_count']} "
            f"network_calls={report['network_calls']}"
        )
    )


# ---- Shadow Pipeline Subcommands (Read-Only) ---------------------------------
@shadow_app.command("status")
def shadow_status(
    ctx: typer.Context,
    config_dir: Path | None = typer.Option(None, "--config-dir", help="Optional private config directory."),
    db: Path | None = typer.Option(None, "--db", help="Optional research ledger SQLite DB path."),
    scheduler_db: Path | None = typer.Option(None, "--scheduler-db", help="Optional scheduler SQLite DB path."),
    state_db: Path | None = typer.Option(None, "--state-db", help="Optional snapshot SQLite DB path."),
    bundle_dir: Path | None = typer.Option(None, "--bundle-dir", help="Optional research bundle directory."),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
    plain: PlainOption = False,
) -> None:
    """Read-only private shadow inference pipeline status and operational observability dashboard."""
    ui = ui_from(ctx, plain)
    from ipo_radar.live.readiness import evaluate_readiness
    from ipo_radar.live.runtime import build_operational_status

    rdb = _resolve_research_db(db, config_dir)
    sch_db = _resolve_scheduler_db(scheduler_db, config_dir)
    sdb = _resolve_state_db(state_db, config_dir)
    readiness = evaluate_readiness(research_db=rdb, bundle_dir=bundle_dir, scheduler_db=sch_db, state_db=sdb, config_dir=config_dir)
    dash = build_operational_status(config_dir=config_dir, research_db=rdb, scheduler_db=sch_db, state_db=sdb)
    payload = redact_mapping({
        "private_only": True,
        "public_cli_gui_exposure": False,
        "offline_only": True,
        "network_calls": 0,
        "ready_for_shadow_logging": readiness["ready_for_shadow_logging"],
        "ready_for_live_collection": readiness["ready_for_live_collection"],
        "operational_soak_complete": readiness["operational_soak_complete"],
        "research_bundle": readiness["research_bundle"],
        "research_ledger": readiness["research_ledger"],
        "scheduler_state": readiness["scheduler_state"],
        "operational_dashboard": dash,
    })
    if as_json:
        _emit_json(ui, payload)
        return
    ui.console().print(
        Text(
            f"ready_for_shadow_logging={payload['ready_for_shadow_logging']} "
            f"ready_for_live_collection={payload['ready_for_live_collection']} "
            f"soak={dash['soak_status']} public_exposure={payload['public_cli_gui_exposure']}"
        )
    )


@shadow_app.command("verify")
def shadow_verify(
    ctx: typer.Context,
    config_dir: Path | None = typer.Option(None, "--config-dir", help="Optional private config directory."),
    db: Path | None = typer.Option(None, "--db", help="Optional research ledger SQLite DB path."),
    scheduler_db: Path | None = typer.Option(None, "--scheduler-db", help="Optional scheduler SQLite DB path."),
    state_db: Path | None = typer.Option(None, "--state-db", help="Optional snapshot SQLite DB path."),
    bundle_dir: Path | None = typer.Option(None, "--bundle-dir", help="Optional research bundle directory."),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
    plain: PlainOption = False,
) -> None:
    """Read-only verification of shadow inference isolation, bundle contract, and ledger integrity."""
    ui = ui_from(ctx, plain)
    from ipo_radar.live.readiness import evaluate_readiness

    rdb = _resolve_research_db(db, config_dir)
    sch_db = _resolve_scheduler_db(scheduler_db, config_dir)
    sdb = _resolve_state_db(state_db, config_dir)
    readiness = evaluate_readiness(research_db=rdb, bundle_dir=bundle_dir, scheduler_db=sch_db, state_db=sdb, config_dir=config_dir)
    checks_by_id = {c["id"]: c for c in readiness["checks"]}
    isolation_ok = (sdb != rdb) and (rdb != sch_db)
    bundle_ok = all(
        checks_by_id[k]["ok"]
        for k in ("research_bundle_exists", "bundle_manifest_verified", "bundle_checksum_verified", "supported_contract_version", "feature_schema_compatible")
    )
    ledger_ok = (not readiness["research_ledger"].get("exists")) or bool(readiness["research_ledger"].get("verified"))
    verified = bool(isolation_ok and bundle_ok and ledger_ok and checks_by_id["timezone_configuration"]["ok"])
    payload = redact_mapping({
        "verified": verified,
        "offline_only": True,
        "network_calls": 0,
        "storage_isolation_ok": isolation_ok,
        "bundle_contract_ok": bundle_ok,
        "ledger_integrity_ok": ledger_ok,
        "ready_for_shadow_logging": readiness["ready_for_shadow_logging"],
        "ready_for_live_collection": readiness["ready_for_live_collection"],
    })
    if as_json:
        _emit_json(ui, payload)
    else:
        ui.console().print(Text(f"shadow_verify verified={verified} isolation={isolation_ok} bundle={bundle_ok} ledger={ledger_ok}"))
    if not verified:
        raise typer.Exit(EXIT_ERROR)


# ---- Private Storage Subcommands ---------------------------------------------
@storage_app.command("inspect")
def storage_inspect(
    ctx: typer.Context,
    config_dir: Path | None = typer.Option(None, "--config-dir", help="Optional private config directory."),
    db: Path | None = typer.Option(None, "--db", help="Optional path to research ledger SQLite DB."),
    state_db: Path | None = typer.Option(None, "--state-db", help="Optional path to snapshot SQLite DB."),
    scheduler_db: Path | None = typer.Option(None, "--scheduler-db", help="Optional path to scheduler state SQLite DB."),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
    plain: PlainOption = False,
) -> None:
    """Inspect private research storage paths, POSIX modes, sidecars, and SQLite health (read-only)."""
    ui = ui_from(ctx, plain)
    from ipo_radar.live.storage import inspect_storage

    report = inspect_storage(
        config_dir=config_dir,
        research_db=db,
        state_db=state_db,
        scheduler_db=scheduler_db,
    )
    if as_json:
        _emit_json(ui, report)
        return
    ui.console().print(
        Text(
            f"initialized={report['storage_initialized']} permissions_ok={report['permissions_ok']} "
            f"symlinks_safe={report['symlinks_safe']} platform={report['platform']}"
        )
    )


@storage_app.command("init")
def storage_init(
    ctx: typer.Context,
    dry_run: bool = typer.Option(False, "--dry-run", help="Preview initialization plan without writing or mutating files."),
    config_dir: Path | None = typer.Option(None, "--config-dir", help="Optional private config directory."),
    db: Path | None = typer.Option(None, "--db", help="Optional path to research ledger SQLite DB."),
    state_db: Path | None = typer.Option(None, "--state-db", help="Optional path to snapshot SQLite DB."),
    scheduler_db: Path | None = typer.Option(None, "--scheduler-db", help="Optional path to scheduler state SQLite DB."),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
    plain: PlainOption = False,
) -> None:
    """Safely initialize missing private research storage via additive migrations without overwrites."""
    ui = ui_from(ctx, plain)
    from ipo_radar.live.storage import StorageSafetyError, init_storage

    try:
        report = init_storage(
            dry_run=dry_run,
            config_dir=config_dir,
            research_db=db,
            state_db=state_db,
            scheduler_db=scheduler_db,
        )
    except StorageSafetyError as exc:
        fail(ui, redact_diagnostic(f"{type(exc).__name__}: {exc}"))
    if as_json:
        _emit_json(ui, report)
        return
    ui.console().print(
        Text(
            f"dry_run={report['dry_run']} mutated={report['mutated']} "
            f"initialized={report['after']['storage_initialized']} "
            f"backup_restore_verified={report['backup_restore_verified']}"
        )
    )


@storage_app.command("repair-permissions")
def storage_repair_permissions(
    ctx: typer.Context,
    dry_run: bool = typer.Option(False, "--dry-run", help="Preview POSIX 0700/0600 repairs without modifying permissions."),
    config_dir: Path | None = typer.Option(None, "--config-dir", help="Optional private config directory."),
    db: Path | None = typer.Option(None, "--db", help="Optional path to research ledger SQLite DB."),
    state_db: Path | None = typer.Option(None, "--state-db", help="Optional path to snapshot SQLite DB."),
    scheduler_db: Path | None = typer.Option(None, "--scheduler-db", help="Optional path to scheduler state SQLite DB."),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
    plain: PlainOption = False,
) -> None:
    """Safely repair POSIX 0700/0600 modes on explicit private storage items (refusing symlinks & foreign UIDs)."""
    ui = ui_from(ctx, plain)
    from ipo_radar.live.storage import StorageSafetyError, repair_permissions

    try:
        report = repair_permissions(
            dry_run=dry_run,
            config_dir=config_dir,
            research_db=db,
            state_db=state_db,
            scheduler_db=scheduler_db,
        )
    except StorageSafetyError as exc:
        fail(ui, redact_diagnostic(f"{type(exc).__name__}: {exc}"))
    if as_json:
        _emit_json(ui, report)
        return
    ui.console().print(
        Text(
            f"dry_run={report['dry_run']} mutated={report['mutated']} "
            f"changes={len(report.get('changes', []))} permissions_ok={report['after']['permissions_ok']}"
        )
    )


@storage_app.command("backup")
def storage_backup(
    ctx: typer.Context,
    dry_run: bool = typer.Option(False, "--dry-run", help="Preview backup bundle plan without creating backup files."),
    config_dir: Path | None = typer.Option(None, "--config-dir", help="Optional private config directory."),
    db: Path | None = typer.Option(None, "--db", help="Optional path to research ledger SQLite DB."),
    state_db: Path | None = typer.Option(None, "--state-db", help="Optional path to snapshot SQLite DB."),
    scheduler_db: Path | None = typer.Option(None, "--scheduler-db", help="Optional path to scheduler state SQLite DB."),
    backups_dir: Path | None = typer.Option(None, "--backups-dir", help="Optional backups root directory."),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
    plain: PlainOption = False,
) -> None:
    """Create a WAL-consistent online SQLite backup bundle across snapshot, research ledger, and scheduler DBs."""
    ui = ui_from(ctx, plain)
    from ipo_radar.live.backup import BackupError, create_private_backup

    try:
        res = create_private_backup(
            config_dir=config_dir,
            research_db=db,
            state_db=state_db,
            scheduler_db=scheduler_db,
            backups_dir=backups_dir,
            dry_run=dry_run,
        )
    except (BackupError, Exception) as exc:
        fail(ui, redact_diagnostic(f"{type(exc).__name__}: {exc}"))
    if as_json:
        _emit_json(ui, res)
        return
    ui.console().print(
        Text(
            f"dry_run={res['dry_run']} bundle={res['bundle_name']} "
            + (f"databases={list(res.get('databases', {}).keys())}" if not res["dry_run"] else f"planned={len(res['planned_databases'])}")
        )
    )


@storage_app.command("verify-restore")
def storage_verify_restore(
    ctx: typer.Context,
    backup_bundle: Path | None = typer.Option(None, "--backup-bundle", help="Specific backup bundle folder to verify."),
    backups_dir: Path | None = typer.Option(None, "--backups-dir", help="Optional backups root directory."),
    config_dir: Path | None = typer.Option(None, "--config-dir", help="Optional private config directory."),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
    plain: PlainOption = False,
) -> None:
    """Restore a private backup bundle into an isolated temporary directory and verify integrity, checksums, and counts."""
    ui = ui_from(ctx, plain)
    from ipo_radar.live.backup import BackupError, verify_backup_restore

    try:
        res = verify_backup_restore(
            backup_bundle=backup_bundle,
            backups_dir=backups_dir,
            config_dir=config_dir,
        )
    except (BackupError, Exception) as exc:
        fail(ui, redact_diagnostic(f"{type(exc).__name__}: {exc}"))
    if as_json:
        _emit_json(ui, res)
    else:
        ui.console().print(
            Text(f"verified={res['verified']} bundle={res['bundle_name']} errors={res['errors']}")
        )
    if not res["verified"]:
        raise typer.Exit(EXIT_ERROR)


# ---- Seven-Day Operational Soak Subcommands ----------------------------------
@soak_app.command("start")
def soak_start(
    ctx: typer.Context,
    dry_run: bool = typer.Option(False, "--dry-run", help="Preview soak thresholds and prerequisites without mutating storage."),
    experiment_id: str | None = typer.Option(None, "--experiment-id", help="Optional ACTIVE experiment ID to associate with this soak."),
    min_days: float = typer.Option(7.0, "--min-days", help="Minimum genuine elapsed operational soak days (>=7.0)."),
    clock_provenance: str = typer.Option("wall_clock", "--clock-provenance", help="Clock source (`wall_clock` only; simulated clocks rejected)."),
    notes: str = typer.Option("", "--notes", help="Optional operator note stored in soak metadata."),
    config_dir: Path | None = typer.Option(None, "--config-dir", help="Optional private config directory."),
    db: Path | None = typer.Option(None, "--db", help="Optional path to research ledger SQLite DB."),
    state_db: Path | None = typer.Option(None, "--state-db", help="Optional path to snapshot SQLite DB."),
    scheduler_db: Path | None = typer.Option(None, "--scheduler-db", help="Optional path to scheduler state SQLite DB."),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
    plain: PlainOption = False,
) -> None:
    """Start tracking a persistent seven-day real-clock operational soak."""
    ui = ui_from(ctx, plain)
    from ipo_radar.live import shadow_scheduler as SS, soak as SK

    if min_days < 7.0:
        fail(ui, f"min_days={min_days} rejected: seven-day operational soak requires at least 7.0 genuine days")

    sch_db = _resolve_scheduler_db(scheduler_db, config_dir)
    rdb = _resolve_research_db(db, config_dir)
    sdb = _resolve_state_db(state_db, config_dir)
    thresholds = {"min_elapsed_days": float(min_days)}

    try:
        if dry_run:
            res = SK.SoakTracker.preview_start_readonly(
                sch_db,
                research_db=rdb,
                state_db=sdb,
                experiment_id=experiment_id,
                clock_provenance=clock_provenance,
                thresholds=thresholds,
            )
            if as_json:
                _emit_json(ui, res)
            else:
                ui.console().print(Text(f"dry_run=True would_succeed={res['would_succeed']} errors={res['errors']}"))
            if not res["would_succeed"]:
                raise typer.Exit(EXIT_ERROR)
            return

        store = SS.SchedulerStateStore(sch_db)
        tracker = SK.SoakTracker(store)
        res = tracker.start_soak(
            experiment_id=experiment_id,
            clock_provenance=clock_provenance,
            thresholds=thresholds,
            notes=notes,
        )
    except typer.Exit:
        raise
    except Exception as exc:
        fail(ui, redact_diagnostic(f"{type(exc).__name__}: {exc}"))
    if as_json:
        _emit_json(ui, res)
        return
    ui.console().print(Text(f"Started operational soak {res['soak_id']} at {res['started_at_utc']}"))


@soak_app.command("status")
def soak_status(
    ctx: typer.Context,
    config_dir: Path | None = typer.Option(None, "--config-dir", help="Optional private config directory."),
    db: Path | None = typer.Option(None, "--db", help="Optional path to research ledger SQLite DB."),
    state_db: Path | None = typer.Option(None, "--state-db", help="Optional path to snapshot SQLite DB."),
    scheduler_db: Path | None = typer.Option(None, "--scheduler-db", help="Optional path to scheduler state SQLite DB."),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
    plain: PlainOption = False,
) -> None:
    """Show read-only quantitative seven-day soak progress, continuity gaps, and pending reasons."""
    ui = ui_from(ctx, plain)
    from ipo_radar.live.soak import evaluate_soak_readonly

    res = evaluate_soak_readonly(
        scheduler_db=_resolve_scheduler_db(scheduler_db, config_dir),
        research_db=_resolve_research_db(db, config_dir),
        state_db=_resolve_state_db(state_db, config_dir),
    )
    if as_json:
        _emit_json(ui, res)
        return
    ui.console().print(
        Text(
            f"soak_status={res['soak_status']} complete={res['operational_soak_complete']} "
            f"elapsed_days={res.get('elapsed_days', 0.0)} sessions={res.get('qualifying_live_bidding_sessions', 0)} "
            f"pending={res.get('pending_reasons', [])}"
        )
    )


@soak_app.command("verify")
def soak_verify(
    ctx: typer.Context,
    dry_run: bool = typer.Option(False, "--dry-run", help="Evaluate soak gates read-only without promoting run status."),
    config_dir: Path | None = typer.Option(None, "--config-dir", help="Optional private config directory."),
    db: Path | None = typer.Option(None, "--db", help="Optional path to research ledger SQLite DB."),
    state_db: Path | None = typer.Option(None, "--state-db", help="Optional path to snapshot SQLite DB."),
    scheduler_db: Path | None = typer.Option(None, "--scheduler-db", help="Optional path to scheduler state SQLite DB."),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
    plain: PlainOption = False,
) -> None:
    """Verify quantitative seven-day operational soak completion gates (never satisfied by simulation)."""
    ui = ui_from(ctx, plain)
    from ipo_radar.live import shadow_scheduler as SS, soak as SK

    sch_db = _resolve_scheduler_db(scheduler_db, config_dir)
    rdb = _resolve_research_db(db, config_dir)
    sdb = _resolve_state_db(state_db, config_dir)
    if dry_run:
        res = SK.evaluate_soak_readonly(scheduler_db=sch_db, research_db=rdb, state_db=sdb)
    elif not sch_db.exists():
        res = SK.evaluate_soak_readonly(scheduler_db=sch_db, research_db=rdb, state_db=sdb)
    else:
        res = SK.SoakTracker(SS.SchedulerStateStore(sch_db)).verify_soak(research_db=rdb, state_db=sdb)
    if as_json:
        _emit_json(ui, res)
    else:
        ui.console().print(
            Text(
                f"operational_soak_complete={res['operational_soak_complete']} status={res['soak_status']} "
                f"pending={res.get('pending_reasons', [])} failures={res.get('failure_reasons', [])}"
            )
        )
    if not dry_run and not res.get("operational_soak_complete"):
        raise typer.Exit(EXIT_ERROR)


@soak_app.command("report")
def soak_report(
    ctx: typer.Context,
    out: Path | None = typer.Option(None, "--out", help="Optional private output JSON path written with 0600 permissions."),
    config_dir: Path | None = typer.Option(None, "--config-dir", help="Optional private config directory."),
    db: Path | None = typer.Option(None, "--db", help="Optional path to research ledger SQLite DB."),
    state_db: Path | None = typer.Option(None, "--state-db", help="Optional path to snapshot SQLite DB."),
    scheduler_db: Path | None = typer.Option(None, "--scheduler-db", help="Optional path to scheduler state SQLite DB."),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
    plain: PlainOption = False,
) -> None:
    """Generate a redacted private aggregate operational soak & observability report."""
    ui = ui_from(ctx, plain)
    import os
    from ipo_radar.live import runtime as RT, soak as SK

    sch_db = _resolve_scheduler_db(scheduler_db, config_dir)
    rdb = _resolve_research_db(db, config_dir)
    sdb = _resolve_state_db(state_db, config_dir)
    soak_res = SK.evaluate_soak_readonly(scheduler_db=sch_db, research_db=rdb, state_db=sdb)
    dash = RT.build_operational_status(config_dir=config_dir, research_db=rdb, state_db=sdb, scheduler_db=sch_db)
    payload = redact_mapping({
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "aggregate_only": True,
        "soak": soak_res,
        "operational_dashboard": dash,
    })
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str), encoding="utf-8")
        try:
            os.chmod(out, 0o600)
        except OSError:
            pass
    if as_json or out is None:
        _emit_json(ui, payload)
    else:
        ui.console().print(Text(redact_diagnostic(f"wrote private soak report to {out}")))


@soak_app.command("stop")
def soak_stop(
    ctx: typer.Context,
    dry_run: bool = typer.Option(False, "--dry-run", help="Preview current active soak status without stopping."),
    reason: str = typer.Option("stopped_by_operator", "--reason", help="Reason recorded in soak history."),
    config_dir: Path | None = typer.Option(None, "--config-dir", help="Optional private config directory."),
    scheduler_db: Path | None = typer.Option(None, "--scheduler-db", help="Optional path to scheduler state SQLite DB."),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
    plain: PlainOption = False,
) -> None:
    """Stop an active operational soak run explicitly while preserving all recorded evidence."""
    ui = ui_from(ctx, plain)
    from ipo_radar.live import shadow_scheduler as SS, soak as SK

    sch_db = _resolve_scheduler_db(scheduler_db, config_dir)
    try:
        if dry_run:
            ro = SK.evaluate_soak_readonly(scheduler_db=sch_db)
            res = {"dry_run": True, "mutated": False, "would_stop": ro.get("recorded_run_status") == "active", "current_soak": ro}
        else:
            res = SK.SoakTracker(SS.SchedulerStateStore(sch_db)).stop_soak(reason=reason)
    except Exception as exc:
        fail(ui, redact_diagnostic(f"{type(exc).__name__}: {exc}"))
    if as_json:
        _emit_json(ui, res)
        return
    ui.console().print(Text(f"dry_run={res.get('dry_run', False)} status={res.get('status', res.get('current_soak', {}).get('soak_status'))}"))
