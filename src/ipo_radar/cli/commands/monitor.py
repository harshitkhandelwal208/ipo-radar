"""Private, read-only prospective performance monitoring commands for ``ipo research monitor``."""
from __future__ import annotations

import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import typer
from rich.text import Text

from ipo_radar import config
from ipo_radar.cli.render import DIM
from ipo_radar.cli.ui import EXIT_ERROR, EXIT_NOT_AVAILABLE, PlainOption, Ui, fail, ui_from
from ipo_radar.redact import redact_diagnostic, redact_mapping

monitor_app = typer.Typer(
    help="Read-only prospective performance monitoring, checkpoint governance reviews, and ledger-outcome integrity checks.",
    no_args_is_help=True,
)
disposition_app = typer.Typer(
    help="Inspect and record immutable checkpoint governance dispositions (never promotes models or activates experiments).",
    no_args_is_help=True,
)
monitor_app.add_typer(disposition_app, name="disposition")


def _resolve_research_db(db: Path | None = None, config_dir: Path | None = None) -> Path:
    if db is not None:
        return Path(db)
    if config_dir is not None:
        return Path(config_dir) / "research_ledger.sqlite"
    return config.RESEARCH_DB


def _emit_json(ui: Ui, payload: Any) -> None:
    ui.console().print(Text(json.dumps(redact_mapping(payload), indent=2, default=str)), soft_wrap=True)


def _write_private_json_excl(out: Path, rdb: Path, payload: Mapping[str, Any]) -> None:
    if out.resolve() == rdb.resolve():
        raise ValueError("output destination must differ from the research database")
    out.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        os.fchmod(stream.fileno(), 0o600)
        json.dump(payload, stream, indent=2, sort_keys=True, default=str)


@monitor_app.command("status")
def monitor_status(
    ctx: typer.Context,
    experiment_id: str | None = typer.Option(None, "--experiment-id", help="Optional experiment ID filter."),
    segment: str | None = typer.Option(None, "--segment", help="Optional market segment filter (e.g. IN_MAIN, IN_SME)."),
    stage: str | None = typer.Option(None, "--stage", help="Optional stage filter (e.g. close, day1, day2, pre_open, pre_listing)."),
    listing_from: str | None = typer.Option(None, "--listing-from", help="Optional inclusive start listing date (YYYY-MM-DD)."),
    listing_to: str | None = typer.Option(None, "--listing-to", help="Optional inclusive end listing date (YYYY-MM-DD)."),
    revision_mode: str = typer.Option("latest", "--revision-mode", help="Outcome revision mode: latest or as_originally_observed."),
    as_of_utc: str | None = typer.Option(None, "--as-of-utc", help="Optional reproducible UTC cutoff timestamp (ISO-8601)."),
    db: Path | None = typer.Option(None, "--db", help="Optional path to research ledger SQLite DB."),
    config_dir: Path | None = typer.Option(None, "--config-dir", help="Optional private config directory."),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
    plain: PlainOption = False,
) -> None:
    """Show read-only prospective monitoring status and denominator counts (zero network/writes)."""
    ui = ui_from(ctx, plain)
    from ipo_radar.live import monitoring as MON

    try:
        res = MON.build_monitoring_status(
            _resolve_research_db(db, config_dir),
            experiment_id=experiment_id,
            segment=segment,
            stage=stage,
            listing_date_from=listing_from,
            listing_date_to=listing_to,
            outcome_revision_mode=revision_mode,
            as_of_utc=as_of_utc,
        )
    except Exception as exc:
        fail(ui, redact_diagnostic(f"{type(exc).__name__}: {exc}"))
    if as_json:
        _emit_json(ui, res)
        return
    ds = res["overall_denominator_summary"]
    ui.console().print(
        Text(
            f"status={res['status']} exists={res['exists']} integrity_verified={res['integrity_verified']} "
            f"eligible_windows={ds['eligible_windows']} generated={ds['generated_forecasts']} "
            f"pending={ds['pending_outcomes']} quarantined={ds['quarantined_outcomes']} "
            f"completed_pairs={ds['completed_evaluation_pairs']}"
        )
    )


@monitor_app.command("report")
def monitor_report(
    ctx: typer.Context,
    experiment_id: str | None = typer.Option(None, "--experiment-id", help="Optional experiment ID filter."),
    segment: str | None = typer.Option(None, "--segment", help="Optional market segment filter (e.g. IN_MAIN, IN_SME)."),
    stage: str | None = typer.Option(None, "--stage", help="Optional stage filter (e.g. close, day1, day2, pre_open, pre_listing)."),
    listing_from: str | None = typer.Option(None, "--listing-from", help="Optional inclusive start listing date (YYYY-MM-DD)."),
    listing_to: str | None = typer.Option(None, "--listing-to", help="Optional inclusive end listing date (YYYY-MM-DD)."),
    revision_mode: str = typer.Option("latest", "--revision-mode", help="Outcome revision mode: latest or as_originally_observed."),
    as_of_utc: str | None = typer.Option(None, "--as-of-utc", help="Optional reproducible UTC cutoff timestamp (ISO-8601)."),
    ipos_path: Path | None = typer.Option(None, "--ipos-path", help="Optional audited Parquet path for causal comparator reconstruction."),
    out: Path | None = typer.Option(None, "--out", help="Optional new JSON export path written with 0600 permissions."),
    db: Path | None = typer.Option(None, "--db", help="Optional path to research ledger SQLite DB."),
    config_dir: Path | None = typer.Option(None, "--config-dir", help="Optional private config directory."),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
    plain: PlainOption = False,
) -> None:
    """Produce a reproducible, aggregate-only prospective monitoring report (zero network/writes)."""
    ui = ui_from(ctx, plain)
    from ipo_radar.live import monitoring as MON

    rdb = _resolve_research_db(db, config_dir)
    try:
        res = MON.build_monitoring_report(
            rdb,
            experiment_id=experiment_id,
            segment=segment,
            stage=stage,
            listing_date_from=listing_from,
            listing_date_to=listing_to,
            outcome_revision_mode=revision_mode,
            as_of_utc=as_of_utc,
            ipos_path=ipos_path,
        )
    except Exception as exc:
        fail(ui, redact_diagnostic(f"{type(exc).__name__}: {exc}"))

    if res.get("exists") and not res.get("integrity_verified"):
        if as_json:
            _emit_json(ui, res)
        else:
            ui.console().print(Text(f"integrity_verified=False errors={res.get('errors', [])}"))
        raise typer.Exit(EXIT_ERROR)

    if out is not None:
        try:
            _write_private_json_excl(out, rdb, res)
        except Exception as exc:
            fail(ui, redact_diagnostic(f"{type(exc).__name__}: {exc}"))

    if as_json or out is None:
        if as_json:
            _emit_json(ui, res)
        else:
            ds = res["overall_denominator_summary"]
            if res["cohort_empty"]:
                ui.console().print(
                    Text(
                        f"Cohort empty (exists={res['exists']} status={res['status']} revision_mode={res['filters']['outcome_revision_mode']}).",
                        style=DIM,
                    )
                )
            else:
                ui.console().print(
                    Text(
                        f"status={res['status']} experiments={len(res['experiments'])} "
                        f"eligible={ds['eligible_windows']} generated={ds['generated_forecasts']} "
                        f"completed_pairs={ds['completed_evaluation_pairs']} pending={ds['pending_outcomes']} "
                        f"quarantined={ds['quarantined_outcomes']} revision_mode={res['filters']['outcome_revision_mode']}"
                    )
                )
    else:
        ui.console().print(Text(redact_diagnostic(f"wrote aggregate monitoring report to {out}")))


@monitor_app.command("verify")
def monitor_verify(
    ctx: typer.Context,
    experiment_id: str | None = typer.Option(None, "--experiment-id", help="Optional experiment ID filter."),
    db: Path | None = typer.Option(None, "--db", help="Optional path to research ledger SQLite DB."),
    config_dir: Path | None = typer.Option(None, "--config-dir", help="Optional private config directory."),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
    plain: PlainOption = False,
) -> None:
    """Verify ledger, outcome, link checksums, and reuse/eligibility cross-table integrity (read-only)."""
    ui = ui_from(ctx, plain)
    from ipo_radar.live import monitoring as MON

    res = MON.verify_monitoring_integrity(_resolve_research_db(db, config_dir), experiment_id=experiment_id)
    if as_json:
        _emit_json(ui, res)
    else:
        ui.console().print(
            Text(
                f"exists={res.get('exists')} verified={res.get('verified')} "
                f"ledger_verified={res.get('ledger_verified')} outcome_ok={res.get('outcome_checksums_ok')} "
                f"cross_ok={res.get('monitoring_cross_checks_ok')} errors={res.get('errors', [])}"
            )
        )
    if not res.get("verified"):
        raise typer.Exit(EXIT_ERROR)


@monitor_app.command("review")
def monitor_review(
    ctx: typer.Context,
    experiment_id: str | None = typer.Option(None, "--experiment-id", help="Optional experiment ID filter."),
    segment: str | None = typer.Option(None, "--segment", help="Optional market segment filter (e.g. IN_MAIN, IN_SME)."),
    stage: str | None = typer.Option(None, "--stage", help="Optional stage filter (e.g. close, day1, day2, pre_open, pre_listing)."),
    listing_from: str | None = typer.Option(None, "--listing-from", help="Optional inclusive start listing date (YYYY-MM-DD)."),
    listing_to: str | None = typer.Option(None, "--listing-to", help="Optional inclusive end listing date (YYYY-MM-DD)."),
    revision_mode: str = typer.Option("latest", "--revision-mode", help="Outcome revision mode: latest or as_originally_observed."),
    as_of_utc: str | None = typer.Option(None, "--as-of-utc", help="Optional reproducible UTC cutoff timestamp (ISO-8601)."),
    ipos_path: Path | None = typer.Option(None, "--ipos-path", help="Optional audited Parquet path for causal comparator reconstruction."),
    out: Path | None = typer.Option(None, "--out", help="Optional new JSON export path written with 0600 permissions."),
    strict: bool = typer.Option(False, "--strict", help="Exit with code 2 unless review_state == 'reviewable'."),
    db: Path | None = typer.Option(None, "--db", help="Optional path to research ledger SQLite DB."),
    config_dir: Path | None = typer.Option(None, "--config-dir", help="Optional private config directory."),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
    plain: PlainOption = False,
) -> None:
    """Produce a deterministic, read-only Task 08E checkpoint governance review (zero network/writes)."""
    ui = ui_from(ctx, plain)
    from ipo_radar.live import governance as GOV

    rdb = _resolve_research_db(db, config_dir)
    try:
        res = GOV.build_checkpoint_review(
            rdb,
            experiment_id=experiment_id,
            segment=segment,
            stage=stage,
            listing_date_from=listing_from,
            listing_date_to=listing_to,
            outcome_revision_mode=revision_mode,
            as_of_utc=as_of_utc,
            ipos_path=ipos_path,
        )
    except Exception as exc:
        fail(ui, redact_diagnostic(f"{type(exc).__name__}: {exc}"))

    if out is not None and res.get("integrity_verified"):
        try:
            _write_private_json_excl(out, rdb, res)
        except Exception as exc:
            fail(ui, redact_diagnostic(f"{type(exc).__name__}: {exc}"))

    if as_json or out is None:
        if as_json:
            _emit_json(ui, res)
        else:
            cc = res["cohort_counts"]
            ui.console().print(
                Text(
                    f"review_state={res['review_state']} promotion_decision={res['promotion_decision']} "
                    f"eligible={cc['eligible_windows']} completed_pairs={cc['completed_evaluation_pairs']} "
                    f"baseline_history={res['baseline_history_status']} missing={res['missing_evidence']}"
                )
            )
    else:
        ui.console().print(Text(redact_diagnostic(f"wrote checkpoint governance review to {out}")))

    if res.get("exists") and not res.get("integrity_verified"):
        raise typer.Exit(EXIT_ERROR)
    if res["review_state"] == "unavailable":
        if not res.get("exists"):
            raise typer.Exit(EXIT_NOT_AVAILABLE)
        raise typer.Exit(EXIT_ERROR)
    if strict and res["review_state"] != "reviewable":
        raise typer.Exit(EXIT_NOT_AVAILABLE)


@disposition_app.command("list")
def disposition_list(
    ctx: typer.Context,
    experiment_id: str | None = typer.Option(None, "--experiment-id", help="Optional experiment ID filter."),
    as_of_utc: str | None = typer.Option(None, "--as-of-utc", help="Optional reproducible UTC cutoff timestamp (ISO-8601)."),
    db: Path | None = typer.Option(None, "--db", help="Optional path to research ledger SQLite DB."),
    config_dir: Path | None = typer.Option(None, "--config-dir", help="Optional private config directory."),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
    plain: PlainOption = False,
) -> None:
    """List recorded immutable checkpoint governance dispositions (read-only)."""
    ui = ui_from(ctx, plain)
    from ipo_radar.live import governance as GOV

    try:
        res = GOV.list_dispositions_readonly(
            _resolve_research_db(db, config_dir),
            experiment_id=experiment_id,
            as_of_utc=as_of_utc,
        )
    except Exception as exc:
        fail(ui, redact_diagnostic(f"{type(exc).__name__}: {exc}"))

    if as_json:
        _emit_json(ui, res)
    else:
        if res["status"] == "unavailable":
            ui.console().print(Text(f"status=unavailable reason={res.get('reason_codes', [])}", style=DIM))
        elif res["count"] == 0:
            ui.console().print(Text("No governance dispositions recorded.", style=DIM))
        else:
            for d in res["dispositions"]:
                ui.console().print(
                    Text(
                        f"#{d['disposition_seq']} {d['experiment_id']} [{d['disposition']}] "
                        f"reviewer={d['reviewer']} state={d['review_state']} promo={d['promotion_decision']}"
                    )
                )

    if res["status"] == "integrity_verification_failed":
        raise typer.Exit(EXIT_ERROR)
    if res["status"] == "unavailable":
        if not res.get("exists") or "uninitialized_research_ledger" in res.get("reason_codes", []):
            raise typer.Exit(EXIT_NOT_AVAILABLE)
        raise typer.Exit(EXIT_ERROR)


@disposition_app.command("record")
def disposition_record(
    ctx: typer.Context,
    experiment_id: str = typer.Option(..., "--experiment-id", help="Target registered experiment ID."),
    disposition: str = typer.Option(
        ...,
        "--disposition",
        help="Disposition: accepted_for_continued_observation | blocked_pending_evidence | rejected | override_for_continued_observation.",
    ),
    reviewer: str = typer.Option(..., "--reviewer", help="Reviewer identity."),
    reason: str = typer.Option("", "--reason", help="Documented reason (required for rejected or override_for_continued_observation)."),
    notes: str = typer.Option("", "--notes", help="Optional reviewer notes (redacted before storage and output)."),
    segment: str | None = typer.Option(None, "--segment", help="Optional market segment filter."),
    stage: str | None = typer.Option(None, "--stage", help="Optional stage filter."),
    listing_from: str | None = typer.Option(None, "--listing-from", help="Optional inclusive start listing date (YYYY-MM-DD)."),
    listing_to: str | None = typer.Option(None, "--listing-to", help="Optional inclusive end listing date (YYYY-MM-DD)."),
    revision_mode: str = typer.Option("latest", "--revision-mode", help="Outcome revision mode: latest or as_originally_observed."),
    as_of_utc: str | None = typer.Option(None, "--as-of-utc", help="Optional reproducible UTC cutoff timestamp (ISO-8601)."),
    ipos_path: Path | None = typer.Option(None, "--ipos-path", help="Optional audited Parquet path for causal comparator reconstruction."),
    idempotency_key: str | None = typer.Option(None, "--idempotency-key", help="Optional explicit idempotency key."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Validate disposition and review without mutating SQLite."),
    db: Path | None = typer.Option(None, "--db", help="Optional path to research ledger SQLite DB."),
    config_dir: Path | None = typer.Option(None, "--config-dir", help="Optional private config directory."),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
    plain: PlainOption = False,
) -> None:
    """Record an immutable governance disposition against an initialized ledger (never activates or promotes)."""
    ui = ui_from(ctx, plain)
    from ipo_radar.live import governance as GOV

    try:
        res = GOV.record_governance_disposition(
            _resolve_research_db(db, config_dir),
            experiment_id=experiment_id,
            disposition=disposition,
            reviewer=reviewer,
            reason=reason,
            notes=notes,
            segment=segment,
            stage=stage,
            listing_date_from=listing_from,
            listing_date_to=listing_to,
            outcome_revision_mode=revision_mode,
            as_of_utc=as_of_utc,
            ipos_path=ipos_path,
            idempotency_key=idempotency_key,
            dry_run=dry_run,
        )
    except Exception as exc:
        fail(ui, redact_diagnostic(f"{type(exc).__name__}: {exc}"))

    if as_json:
        _emit_json(ui, res)
    else:
        rec = res.get("disposition_record") or {}
        ui.console().print(
            Text(
                f"status={res['status']} recorded={res['recorded']} replay={res['idempotent_replay']} "
                f"disposition={rec.get('disposition', '-')} promotion_decision={res['governance']['promotion_decision']}"
            )
        )

    if res["status"] == "unavailable":
        raise typer.Exit(EXIT_NOT_AVAILABLE)

