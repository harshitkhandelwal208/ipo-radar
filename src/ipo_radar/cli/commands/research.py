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
from ipo_radar.cli.render import DIM
from ipo_radar.cli.ui import EXIT_ERROR, PlainOption, Ui, fail, ui_from
from ipo_radar.redact import redact_diagnostic, redact_mapping

research_app = typer.Typer(
    help="Private prospective experiment registry and shadow prediction ledger (or bare `ipo research` report).",
    invoke_without_command=True,
    no_args_is_help=False,
)
experiments_app = typer.Typer(help="Inspect and validate pre-registered prospective experiments.", no_args_is_help=True)
ledger_app = typer.Typer(help="Inspect, verify, and aggregate-export the immutable shadow prediction ledger.", no_args_is_help=True)
scheduler_app = typer.Typer(help="Inspect, plan, simulate, and verify the private market session scheduler.", no_args_is_help=True)
collection_app = typer.Typer(help="Inspect offline data collection orchestration health and rate limits.", no_args_is_help=True)
shadow_app = typer.Typer(help="Inspect and verify private shadow inference status and isolation.", no_args_is_help=True)
storage_app = typer.Typer(help="Inspect, initialize, and safely repair private storage permissions.", no_args_is_help=True)

research_app.add_typer(experiments_app, name="experiments")
research_app.add_typer(ledger_app, name="ledger")
research_app.add_typer(scheduler_app, name="scheduler")
research_app.add_typer(collection_app, name="collection")
research_app.add_typer(shadow_app, name="shadow")
research_app.add_typer(storage_app, name="storage")

DEFAULT_RESEARCH_BUNDLE_DIR = config.CONFIG_DIR / "experiments" / "task07d" / "research_bundle"


def _emit_json(ui: Ui, payload: Any) -> None:
    ui.console().print(Text(json.dumps(redact_mapping(payload), indent=2, default=str)), soft_wrap=True)


def _store(db_path: Path | None):
    from ipo_radar.live.forecast_ledger import ProspectiveLedgerStore

    return ProspectiveLedgerStore(db_path or config.RESEARCH_DB)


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
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
    plain: PlainOption = False,
) -> None:
    """Validate an experiment's protocol checksum and optional bundle compatibility (read-only)."""
    ui = ui_from(ctx, plain)
    try:
        res = _store(db).validate_experiment(experiment_id, bundle_dir=bundle_dir)
    except Exception as exc:
        fail(ui, redact_diagnostic(f"{type(exc).__name__}: {exc}"))
    if as_json:
        _emit_json(ui, res)
    else:
        ui.console().print(Text(f"valid={res['valid']} status={res['status']} errors={res['errors']}"))
    if not res["valid"]:
        raise typer.Exit(EXIT_ERROR)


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
    config_dir: Path | None = typer.Option(None, "--config-dir", help="Optional private config directory."),
    experiment_id: str | None = typer.Option(None, "--experiment-id", help="Optional target experiment ID to evaluate."),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
    plain: PlainOption = False,
) -> None:
    """Offline structured operational readiness check (never makes network calls or activates experiments)."""
    ui = ui_from(ctx, plain)
    from ipo_radar.live.readiness import evaluate_readiness

    report = evaluate_readiness(
        research_db=db,
        bundle_dir=bundle_dir,
        state_db=state_db,
        scheduler_db=scheduler_db,
        ipos_path=ipos_path,
        config_dir=config_dir,
        experiment_id=experiment_id,
    )
    if as_json:
        _emit_json(ui, report)
        return
    ui.console().print(
        Text(
            f"offline_sim={report['ready_for_offline_simulation']} "
            f"exp_reg={report['ready_for_experiment_registration']} "
            f"shadow={report['ready_for_shadow_logging']} "
            f"live={report['ready_for_live_collection']} "
            f"soak={report['operational_soak_complete']}"
        )
    )
    for chk in report["checks"]:
        ui.console().print(Text(f"  [{chk['status']}] {chk['name']}: {chk['detail']}"))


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


# ---- Scheduler Subcommands (Read-Only or Isolated Simulation) ----------------
@scheduler_app.command("status")
def scheduler_status(
    ctx: typer.Context,
    scheduler_db: Path | None = typer.Option(None, "--scheduler-db", help="Optional scheduler SQLite DB path."),
    db: Path | None = typer.Option(None, "--db", help="Optional research ledger SQLite DB path."),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
    plain: PlainOption = False,
) -> None:
    """Show read-only scheduler state, leases, calendar config, and operational telemetry."""
    ui = ui_from(ctx, plain)
    from ipo_radar.live import forecast_ledger as FL, shadow_scheduler as SS
    from ipo_radar.model import scheduler as MS

    cal = MS.load_market_calendar()
    now_dt = datetime.now(timezone.utc)
    sch_ro = SS.SchedulerStateStore.inspect_readonly(scheduler_db)
    led_ro = FL.ProspectiveLedgerStore.inspect_readonly(db)
    payload = redact_mapping({
        "offline_only": True,
        "network_calls": 0,
        "service_installed": False,
        "market_context": MS.evaluate_market_day_context(now_dt, cal),
        "scheduler_state": sch_ro,
        "experiments_by_status": led_ro.get("experiments_by_status", {}),
    })
    if as_json:
        _emit_json(ui, payload)
        return
    ui.console().print(
        Text(
            f"scheduler_db_exists={sch_ro['exists']} tracked_ipos={sch_ro['tracked_ipos']} "
            f"tz={cal.timezone_name} trading_day={payload['market_context']['is_trading_day']}"
        )
    )


@scheduler_app.command("plan")
def scheduler_plan(
    ctx: typer.Context,
    scheduler_db: Path | None = typer.Option(None, "--scheduler-db", help="Optional scheduler SQLite DB path."),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
    plain: PlainOption = False,
) -> None:
    """Show read-only IST/UTC schedule plan and due/pending windows without mutating state."""
    ui = ui_from(ctx, plain)
    from ipo_radar.live import shadow_scheduler as SS
    from ipo_radar.model import scheduler as MS

    cal = MS.load_market_calendar()
    now_dt = datetime.now(timezone.utc)
    sch_path = Path(scheduler_db or config.SCHEDULER_DB)
    schedules_out: list[dict[str, Any]] = []
    resolutions: list[MS.IPOScheduleResolution] = []
    if sch_path.exists():
        store = SS.SchedulerStateStore(sch_path)
        for _, (ipo, prev) in store.load_tracked_ipos().items():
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


# ---- Collection Subcommands (Offline Health Only in 08B.1) -------------------
@collection_app.command("health")
def collection_health(
    ctx: typer.Context,
    offline: bool = typer.Option(True, "--offline/--live", help="Offline mode only in Task 08B.1 (never performs network calls)."),
    state_db: Path | None = typer.Option(None, "--state-db", help="Optional snapshot SQLite DB path."),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
    plain: PlainOption = False,
) -> None:
    """Inspect collection orchestrator configuration, rate limits, cache state, and snapshot DB health offline."""
    ui = ui_from(ctx, plain)
    if not offline:
        fail(ui, "live network collection health probes are disabled in Task 08B.1; pass --offline")
    from ipo_radar.live import collection as CL

    cfg = CL.CollectionConfig(state_db=state_db, allow_live_network=False)
    orch = CL.CollectionOrchestrator(
        [CL.HttpLiveProvider("nse"), CL.HttpLiveProvider("chittorgarh")],
        cfg=cfg,
    )
    report = orch.health_report()
    report["provider_readiness"] = "pending_live_verification"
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


# ---- Shadow Pipeline Subcommands (Read-Only) ---------------------------------
@shadow_app.command("status")
def shadow_status(
    ctx: typer.Context,
    db: Path | None = typer.Option(None, "--db", help="Optional research ledger SQLite DB path."),
    scheduler_db: Path | None = typer.Option(None, "--scheduler-db", help="Optional scheduler SQLite DB path."),
    bundle_dir: Path | None = typer.Option(None, "--bundle-dir", help="Optional research bundle directory."),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
    plain: PlainOption = False,
) -> None:
    """Read-only private shadow inference pipeline status (never exposes predictions in public CLI/GUI)."""
    ui = ui_from(ctx, plain)
    from ipo_radar.live.readiness import evaluate_readiness

    readiness = evaluate_readiness(research_db=db, bundle_dir=bundle_dir, scheduler_db=scheduler_db)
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
    })
    if as_json:
        _emit_json(ui, payload)
        return
    ui.console().print(
        Text(
            f"ready_for_shadow_logging={payload['ready_for_shadow_logging']} "
            f"ledger_exists={payload['research_ledger'].get('exists', False)} "
            f"public_exposure={payload['public_cli_gui_exposure']}"
        )
    )


@shadow_app.command("verify")
def shadow_verify(
    ctx: typer.Context,
    db: Path | None = typer.Option(None, "--db", help="Optional research ledger SQLite DB path."),
    scheduler_db: Path | None = typer.Option(None, "--scheduler-db", help="Optional scheduler SQLite DB path."),
    bundle_dir: Path | None = typer.Option(None, "--bundle-dir", help="Optional research bundle directory."),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
    plain: PlainOption = False,
) -> None:
    """Read-only verification of shadow inference isolation, bundle contract, and ledger integrity."""
    ui = ui_from(ctx, plain)
    from ipo_radar.live.readiness import evaluate_readiness

    readiness = evaluate_readiness(research_db=db, bundle_dir=bundle_dir, scheduler_db=scheduler_db)
    checks_by_id = {c["id"]: c for c in readiness["checks"]}
    isolation_ok = (config.STATE_DB != config.RESEARCH_DB) and (config.RESEARCH_DB != config.SCHEDULER_DB)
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

