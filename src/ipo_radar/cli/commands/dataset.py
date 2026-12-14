"""Private offline CLI subcommands (`ipo research dataset ...`) for Task 09A exchange-native research datasets."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import typer

from ipo_radar import config
from ipo_radar.cli.ui import PlainOption
from ipo_radar.redact import redact_diagnostic, redact_mapping

dataset_app = typer.Typer(
    help="Inspect, audit, reconstruct, evaluate readiness, and materialize private exchange-native research datasets.",
    no_args_is_help=True,
)


def _base_envelope(
    *,
    variant: str = "A_STRUCTURAL_BASELINE",
    status: str = "ok",
    source_counts: dict[str, Any] | None = None,
    eligible_unique_ipos: int = 0,
    rejected_unique_ipos: int = 0,
    quarantine_counts: dict[str, int] | None = None,
    label_counts: dict[str, int] | None = None,
    feature_counts: dict[str, Any] | None = None,
    leakage_status: str = "NOT_EVALUATED",
    training_readiness: Any = "UNAVAILABLE",
    blocker_reason_codes: list[str] | None = None,
    mutated: bool = False,
    protected_artifacts_modified: bool = False,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    from ipo_radar.data.exchange_native.contracts import DATASET_VERSION, SCHEMA_VERSION

    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "dataset_version": DATASET_VERSION,
        "dataset_variant": variant,
        "status": status,
        "source_counts": source_counts or {},
        "eligible_unique_ipos": int(eligible_unique_ipos),
        "rejected_unique_ipos": int(rejected_unique_ipos),
        "quarantine_counts": quarantine_counts or {},
        "label_counts": label_counts or {},
        "feature_counts": feature_counts or {},
        "leakage_status": leakage_status,
        "training_readiness": training_readiness,
        "blocker_reason_codes": list(blocker_reason_codes or []),
        "network_calls": 0,
        "mutated": bool(mutated),
        "protected_artifacts_modified": bool(protected_artifacts_modified),
        "promotion_decision": "none",
    }
    if extra:
        payload.update(extra)
    return payload


def _emit(payload: dict[str, Any], as_json: bool) -> None:
    if as_json:
        typer.echo(json.dumps(redact_mapping(payload), indent=2, sort_keys=True, default=str))
        return
    typer.echo(
        f"variant={payload.get('dataset_variant')} status={payload.get('status')} "
        f"eligible={payload.get('eligible_unique_ipos')} readiness={payload.get('training_readiness')} "
        f"leakage={payload.get('leakage_status')} mutated={payload.get('mutated')} network_calls=0"
    )


def _run_cli(fn: Callable[[], dict[str, Any]], *, as_json: bool, fail_on_false: tuple[str, ...] = ()) -> None:
    try:
        payload = fn()
    except Exception as exc:
        msg = redact_diagnostic(f"{type(exc).__name__}: {exc}")
        if as_json:
            _emit(_base_envelope(status="error", blocker_reason_codes=[msg], extra={"errors": [msg]}), True)
        else:
            typer.echo(f"error: {msg}", err=True)
        raise typer.Exit(1)
    _emit(payload, as_json)
    if payload.get("errors") or any(payload.get(k) is False for k in fail_on_false):
        raise typer.Exit(1)


def _latest_run_dir(config_dir: Path | None) -> Path | None:
    from ipo_radar.data.exchange_native.contracts import default_task09a_root

    runs = default_task09a_root(config_dir) / "runs"
    if not runs.is_dir():
        return None
    dirs = sorted((p for p in runs.iterdir() if p.is_dir() and not p.name.startswith(".")), key=lambda p: p.stat().st_mtime, reverse=True)
    return dirs[0] if dirs else None


@dataset_app.command("inventory")
def cmd_inventory(
    config_dir: Path | None = typer.Option(None, "--config-dir", help="Private config directory."),
    as_json: bool = typer.Option(False, "--json"),
    plain: PlainOption = False,
) -> None:
    """Inspect all legitimate local historical archives and SQLite evidence stores read-only."""
    def _op() -> dict[str, Any]:
        from ipo_radar.data.exchange_native.inventory import inventory_historical_sources
        from ipo_radar.data.exchange_native.manifest import protected_artifact_hashes

        cfg = Path(config_dir) if config_dir is not None else config.CONFIG_DIR
        before = protected_artifact_hashes(config_dir=cfg)
        inv = inventory_historical_sources(config_dir=cfg)
        after = protected_artifact_hashes(config_dir=cfg)
        return _base_envelope(
            variant="ALL_VARIANTS",
            status="ok",
            source_counts={
                "processed_files": len(inv.get("processed", [])),
                "raw_sources": len(inv.get("raw", [])),
                "sqlite_stores": len(inv.get("sqlite_stores", [])),
            },
            protected_artifacts_modified=(before != after),
            extra={"inventory": inv},
        )

    _run_cli(_op, as_json=as_json)


@dataset_app.command("reconstruct")
def cmd_reconstruct(
    config_dir: Path | None = typer.Option(None, "--config-dir"),
    as_of: str | None = typer.Option(None, "--as-of"),
    as_json: bool = typer.Option(False, "--json"),
    plain: PlainOption = False,
) -> None:
    """Reconstruct historical India IPO records, audited outcomes, and evidence classes read-only."""
    def _op() -> dict[str, Any]:
        from ipo_radar.data.exchange_native.manifest import protected_artifact_hashes
        from ipo_radar.data.exchange_native.reconstruct import reconstruct_historical_evidence

        cfg = Path(config_dir) if config_dir is not None else config.CONFIG_DIR
        before = protected_artifact_hashes(config_dir=cfg)
        rec = reconstruct_historical_evidence(config_dir=cfg, as_of_utc=as_of)
        after = protected_artifact_hashes(config_dir=cfg)
        summary = rec["reconciliation"]
        return _base_envelope(
            variant="ALL_VARIANTS",
            status="ok",
            source_counts={
                "total_global_rows": summary["total_global_rows"],
                "india_rows": summary["india_rows"],
                "india_mainboard_rows": summary["india_mainboard_rows"],
                "india_sme_rows": summary["india_sme_rows"],
            },
            eligible_unique_ipos=summary["india_unique_ipos"],
            rejected_unique_ipos=summary["india_quarantined_rows"],
            quarantine_counts=summary.get("india_quarantined_by_status", {}),
            label_counts={
                "global_clean_open": summary["global_clean_open_labels"],
                "india_clean_open": summary["india_clean_open_labels"],
                "india_clean_close": summary["india_clean_close_labels"],
            },
            protected_artifacts_modified=(before != after),
            extra={"reconciliation": summary, "source_fingerprints": rec.get("source_fingerprints", {})},
        )

    _run_cli(_op, as_json=as_json)


@dataset_app.command("identity")
def cmd_identity(
    market: str | None = typer.Option(None, "--market", help="IN_MAIN, IN_SME, or ALL."),
    as_of: str | None = typer.Option(None, "--as-of"),
    config_dir: Path | None = typer.Option(None, "--config-dir"),
    as_json: bool = typer.Option(False, "--json"),
    plain: PlainOption = False,
) -> None:
    """Reconcile canonical IPO identities across reconstructed local evidence read-only."""
    def _op() -> dict[str, Any]:
        from ipo_radar.data.exchange_native.identity import reconcile_identities
        from ipo_radar.data.exchange_native.manifest import protected_artifact_hashes
        from ipo_radar.data.exchange_native.materialize import _historical_to_identity_input, _norm_market_filter
        from ipo_radar.data.exchange_native.reconstruct import reconstruct_historical_evidence

        cfg = Path(config_dir) if config_dir is not None else config.CONFIG_DIR
        mkts = _norm_market_filter(market)
        before = protected_artifact_hashes(config_dir=cfg)
        rec = reconstruct_historical_evidence(config_dir=cfg, as_of_utc=as_of)
        rows = [_historical_to_identity_input(h) for h in rec["historical_records"] if h.market in mkts]
        idents, quarantines, id_sum = reconcile_identities(rows, as_of_utc=as_of)
        after = protected_artifact_hashes(config_dir=cfg)
        return _base_envelope(
            variant="ALL_VARIANTS",
            status="ok",
            source_counts={"input_records": len(rows), "resolved_identities": len(idents)},
            eligible_unique_ipos=len(idents),
            quarantine_counts={"identity_quarantines": len(quarantines)},
            protected_artifacts_modified=(before != after),
            extra={"identity_summary": id_sum},
        )

    _run_cli(_op, as_json=as_json)


def _eval_pipeline(
    *,
    variant: str,
    market: str | None,
    window: str,
    as_of: str | None,
    config_dir: Path | None,
    write: bool = False,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    from ipo_radar.data.exchange_native.materialize import build_candidate_dataset

    return build_candidate_dataset(
        variant=variant,
        market=market,
        window=window,
        as_of_utc=as_of,
        config_dir=config_dir,
        write=write,
        output_dir=output_dir,
        progress=True,
    )


@dataset_app.command("features")
def cmd_features(
    variant: str = typer.Option("A_STRUCTURAL_BASELINE", "--variant"),
    market: str | None = typer.Option(None, "--market"),
    window: str = typer.Option("pre_open", "--window"),
    as_of: str | None = typer.Option(None, "--as-of"),
    config_dir: Path | None = typer.Option(None, "--config-dir"),
    as_json: bool = typer.Option(False, "--json"),
    plain: PlainOption = False,
) -> None:
    """Compute feature availability and provenance diagnostics without writing artifacts."""
    _run_cli(lambda: _eval_pipeline(variant=variant, market=market, window=window, as_of=as_of, config_dir=config_dir), as_json=as_json)


@dataset_app.command("quality")
def cmd_quality(
    variant: str = typer.Option("A_STRUCTURAL_BASELINE", "--variant"),
    market: str | None = typer.Option(None, "--market"),
    window: str = typer.Option("pre_open", "--window"),
    as_of: str | None = typer.Option(None, "--as-of"),
    config_dir: Path | None = typer.Option(None, "--config-dir"),
    as_json: bool = typer.Option(False, "--json"),
    plain: PlainOption = False,
) -> None:
    """Run fail-closed population integrity and missingness audit read-only."""
    def _op() -> dict[str, Any]:
        res = _eval_pipeline(variant=variant, market=market, window=window, as_of=as_of, config_dir=config_dir)
        res["status"] = "passed" if res["quality_report"].get("eligible") else "quality_warnings_or_failures"
        return res

    _run_cli(_op, as_json=as_json)


@dataset_app.command("leakage")
def cmd_leakage(
    variant: str = typer.Option("A_STRUCTURAL_BASELINE", "--variant"),
    market: str | None = typer.Option(None, "--market"),
    window: str = typer.Option("pre_open", "--window"),
    as_of: str | None = typer.Option(None, "--as-of"),
    config_dir: Path | None = typer.Option(None, "--config-dir"),
    as_json: bool = typer.Option(False, "--json"),
    plain: PlainOption = False,
) -> None:
    """Run fail-closed temporal, target, lineage, and cross-fold leakage audit read-only."""
    _run_cli(lambda: _eval_pipeline(variant=variant, market=market, window=window, as_of=as_of, config_dir=config_dir), as_json=as_json)


@dataset_app.command("coverage")
def cmd_coverage(
    variant: str = typer.Option("A_STRUCTURAL_BASELINE", "--variant"),
    market: str | None = typer.Option(None, "--market"),
    window: str = typer.Option("pre_open", "--window"),
    as_of: str | None = typer.Option(None, "--as-of"),
    config_dir: Path | None = typer.Option(None, "--config-dir"),
    as_json: bool = typer.Option(False, "--json"),
    plain: PlainOption = False,
) -> None:
    """Evaluate unique-IPO coverage across candidate datasets A through G read-only."""
    _run_cli(lambda: _eval_pipeline(variant=variant, market=market, window=window, as_of=as_of, config_dir=config_dir), as_json=as_json)


@dataset_app.command("readiness")
def cmd_readiness(
    variant: str = typer.Option("A_STRUCTURAL_BASELINE", "--variant"),
    market: str | None = typer.Option(None, "--market"),
    window: str = typer.Option("pre_open", "--window"),
    as_of: str | None = typer.Option(None, "--as-of"),
    config_dir: Path | None = typer.Option(None, "--config-dir"),
    as_json: bool = typer.Option(False, "--json"),
    plain: PlainOption = False,
) -> None:
    """Evaluate strict training readiness across candidate variants A through G read-only."""
    _run_cli(lambda: _eval_pipeline(variant=variant, market=market, window=window, as_of=as_of, config_dir=config_dir), as_json=as_json)


@dataset_app.command("build")
def cmd_build(
    variant: str = typer.Option("A_STRUCTURAL_BASELINE", "--variant"),
    market: str | None = typer.Option(None, "--market"),
    window: str = typer.Option("pre_open", "--window"),
    as_of: str | None = typer.Option(None, "--as-of"),
    config_dir: Path | None = typer.Option(None, "--config-dir"),
    output_dir: Path | None = typer.Option(None, "--output-dir"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Evaluate cleanly without writing artifacts."),
    as_json: bool = typer.Option(False, "--json"),
    plain: PlainOption = False,
) -> None:
    """Atomically materialize an isolated versioned candidate dataset run into private Task 09A storage."""
    _run_cli(
        lambda: _eval_pipeline(
            variant=variant,
            market=market,
            window=window,
            as_of=as_of,
            config_dir=config_dir,
            write=(not dry_run),
            output_dir=output_dir,
        ),
        as_json=as_json,
    )


@dataset_app.command("verify")
def cmd_verify(
    run_dir: Path | None = typer.Option(None, "--run-dir", help="Materialized Task 09A run directory."),
    config_dir: Path | None = typer.Option(None, "--config-dir"),
    as_json: bool = typer.Option(False, "--json"),
    plain: PlainOption = False,
) -> None:
    """Verify artifact presence, SHA-256 checksums, schema contract, and feature layer isolation read-only."""
    def _op() -> dict[str, Any]:
        from ipo_radar.data.exchange_native.manifest import protected_artifact_hashes, verify_run_artifacts

        cfg = Path(config_dir) if config_dir is not None else config.CONFIG_DIR
        target = Path(run_dir) if run_dir is not None else _latest_run_dir(cfg)
        before = protected_artifact_hashes(config_dir=cfg)
        if target is None:
            return _base_envelope(status="missing_run", blocker_reason_codes=["no_materialized_run_found"], extra={"verified": False})
        vres = verify_run_artifacts(target)
        after = protected_artifact_hashes(config_dir=cfg)
        man = vres.get("manifest") or {}
        return _base_envelope(
            variant=str(man.get("dataset_variant") or "UNKNOWN"),
            status="verified" if vres["verified"] else "verification_failed",
            eligible_unique_ipos=int((man.get("output_row_counts") or {}).get("eligible_unique_ipos", 0)),
            blocker_reason_codes=list(vres.get("issues") or []),
            protected_artifacts_modified=(before != after),
            extra={"verified": vres["verified"], "verification": vres},
        )

    _run_cli(_op, as_json=as_json, fail_on_false=("verified",))


@dataset_app.command("manifest")
def cmd_manifest(
    run_dir: Path | None = typer.Option(None, "--run-dir"),
    config_dir: Path | None = typer.Option(None, "--config-dir"),
    as_json: bool = typer.Option(False, "--json"),
    plain: PlainOption = False,
) -> None:
    """Inspect a materialized Task 09A `dataset_manifest.json` read-only."""
    def _op() -> dict[str, Any]:
        from ipo_radar.data.exchange_native.manifest import protected_artifact_hashes, read_run_manifest

        cfg = Path(config_dir) if config_dir is not None else config.CONFIG_DIR
        target = Path(run_dir) if run_dir is not None else _latest_run_dir(cfg)
        before = protected_artifact_hashes(config_dir=cfg)
        if target is None:
            return _base_envelope(status="missing_run", blocker_reason_codes=["no_materialized_run_found"])
        res = read_run_manifest(target)
        after = protected_artifact_hashes(config_dir=cfg)
        man = res.get("manifest") or {}
        return _base_envelope(
            variant=str(man.get("dataset_variant") or "UNKNOWN"),
            status="ok" if res.get("exists") else "missing_manifest",
            eligible_unique_ipos=int((man.get("output_row_counts") or {}).get("eligible_unique_ipos", 0)),
            training_readiness=man.get("training_readiness_by_variant", {}),
            protected_artifacts_modified=(before != after),
            extra=res,
        )

    _run_cli(_op, as_json=as_json)
