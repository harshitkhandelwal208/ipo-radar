"""Task 08B.1 — Structured offline operational readiness assessment.

Evaluates 19 machine-readable checks across the research bundle, audited dataset, snapshot DB,
research ledger DB, experiment freeze/activation status, candidate fingerprint, timezone/calendar,
scheduler configuration, and private storage permissions.

Strictly read-only and offline:
- Never executes network requests.
- Never creates or mutates `research_ledger.sqlite`, `state.sqlite`, or `shadow_scheduler.sqlite`.
- Never activates experiments or marks `operational_soak_complete` from synthetic simulation.
"""
from __future__ import annotations

import hashlib
import hmac
import inspect
import json
import sqlite3
from collections.abc import Mapping
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ipo_radar import config
from ipo_radar.data import context as ctx_mod, label_audit as LA
from ipo_radar.live import _http, collection as CL, forecast_ledger as FL, shadow_scheduler as SS, snapshots, storage as ST
from ipo_radar.model import (
    cutoffs,
    feature_groups as FG,
    prospective as PR,
    registry,
    research_bundle_07d as RB7,
    scheduler as MS,
)
from ipo_radar.redact import redact_diagnostic, redact_mapping

DEFAULT_RESEARCH_BUNDLE_DIR = config.CONFIG_DIR / "experiments" / "task07d" / "research_bundle"


def _check_entry(
    check_id: str,
    name: str,
    ok: bool,
    *,
    status: str | None = None,
    detail: str = "",
    failure_reason: str | None = None,
    action: str | None = None,
) -> dict[str, Any]:
    eff_status = status or ("pass" if ok else "fail")
    return {
        "id": check_id,
        "name": name,
        "status": eff_status,
        "ok": bool(ok),
        "detail": redact_diagnostic(detail),
        "failure_reason": redact_diagnostic(failure_reason) if failure_reason else None,
        "action": redact_diagnostic(action) if action else None,
    }


def _select_target_experiment(
    exps: list[dict[str, Any]],
    *,
    experiment_id: str | None,
) -> dict[str, Any] | None:
    if not exps:
        return None
    if experiment_id is not None:
        for e in exps:
            if e.get("experiment_id") == experiment_id:
                return e
        return None
    # Prefer ACTIVE, then FROZEN, then PAUSED, then most recently registered
    for st in ("ACTIVE", "FROZEN", "PAUSED", "DRAFT"):
        for e in reversed(exps):
            if e.get("status") == st:
                return e
    return exps[-1]


def _inspect_snapshot_db_readonly(db_path: Path) -> dict[str, Any]:
    if not db_path.exists():
        return {"exists": False, "integrity_ok": False, "schema_version": 0, "live_collection_started": False}
    try:
        with closing(sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)) as conn:
            integrity = conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
            ver = snapshots._current_version(conn)
            has_cov = snapshots._table_exists(conn, snapshots.COVERAGE_TABLE)
            has_mig = snapshots._table_exists(conn, snapshots.MIGRATIONS_TABLE)
            has_tbl = snapshots._table_exists(conn, snapshots.TABLE)
            prov_counts = (
                dict(
                    conn.execute(
                        f"SELECT timestamp_provenance, COUNT(*) FROM {snapshots.TABLE} GROUP BY timestamp_provenance"
                    ).fetchall()
                )
                if ver >= 2 and has_tbl
                else {}
            )
            cov_rows = (
                int(conn.execute(f"SELECT COUNT(*) FROM {snapshots.COVERAGE_TABLE}").fetchone()[0])
                if has_cov
                else 0
            )
            v2_live_rows = sum(v for k, v in prov_counts.items() if k != "legacy_unknown")
            distinct_live_dates = 0
            if ver >= 2 and has_tbl:
                distinct_live_dates = int(
                    conn.execute(
                        f"SELECT COUNT(DISTINCT session_date_ist) FROM {snapshots.TABLE} WHERE timestamp_provenance != 'legacy_unknown'"
                    ).fetchone()[0]
                )
        return {
            "exists": True,
            "integrity_ok": integrity,
            "schema_version": ver,
            "has_coverage_table": has_cov,
            "has_migrations_table": has_mig,
            "coverage_rows": cov_rows,
            "v2_live_rows": v2_live_rows,
            "distinct_v2_dates": distinct_live_dates,
            "live_collection_started": v2_live_rows > 0 or cov_rows > 0,
        }
    except sqlite3.Error as exc:
        return {
            "exists": True,
            "integrity_ok": False,
            "schema_version": 0,
            "live_collection_started": False,
            "error": redact_diagnostic(f"{type(exc).__name__}: {exc}"),
        }


def evaluate_readiness(
    *,
    research_db: Path | None = None,
    bundle_dir: Path | None = None,
    state_db: Path | None = None,
    scheduler_db: Path | None = None,
    ipos_path: Path | None = None,
    config_file: Path | None = None,
    config_dir: Path | None = None,
    experiment_id: str | None = None,
) -> dict[str, Any]:
    """Compute structured offline readiness across all operational prerequisites (zero network/writes)."""
    use_default_dir = all(x is None for x in (config_dir, research_db, state_db, scheduler_db, config_file))
    bdir = Path(bundle_dir or DEFAULT_RESEARCH_BUNDLE_DIR)
    rdb = Path(research_db or (Path(config_dir) / "research_ledger.sqlite" if config_dir is not None else config.RESEARCH_DB))
    sdb = Path(state_db or (Path(config_dir) / "state.sqlite" if config_dir is not None else config.STATE_DB))
    sch_db = Path(scheduler_db or (Path(config_dir) / "shadow_scheduler.sqlite" if config_dir is not None else config.SCHEDULER_DB))
    hist_path = Path(ipos_path or config.IPOS_PARQUET)
    cfg_file = Path(config_file) if config_file is not None else (
        Path(config_dir) / "alerts.toml" if config_dir is not None else Path(config.CONFIG_FILE)
    )

    checks: list[dict[str, Any]] = []

    # 1-5. Research bundle checks
    manifest_path = bdir / "bundle_manifest.json"
    joblib_path = bdir / "research_bundle.joblib"
    bundle_exists = bdir.is_dir() and manifest_path.is_file() and joblib_path.is_file()
    checks.append(_check_entry(
        "research_bundle_exists",
        "Research bundle existence",
        bundle_exists,
        detail="bundle directory and artifacts found" if bundle_exists else "research bundle artifacts missing",
        failure_reason=None if bundle_exists else "missing research_bundle.joblib or bundle_manifest.json",
        action=None if bundle_exists else "Run Task 07D/07D.1 bundle packaging (`python -m ipo_radar.model.benchmark_07d`)",
    ))

    manifest_data: dict[str, Any] | None = None
    manifest_ok = False
    manifest_err: str | None = None
    if manifest_path.is_file():
        try:
            manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
            req_keys = {"bundle_version", "contract_version", "feature_schema_version", "artifact_checksums"}
            missing_k = sorted(req_keys - set((manifest_data or {}).keys()))
            if missing_k:
                manifest_err = f"missing manifest keys: {missing_k}"
            else:
                manifest_ok = True
        except Exception as exc:
            manifest_err = f"corrupt bundle_manifest.json: {type(exc).__name__}"
    else:
        manifest_err = "bundle_manifest.json not found"
    checks.append(_check_entry(
        "bundle_manifest_verified",
        "Bundle manifest verification",
        manifest_ok,
        detail=f"bundle_version={manifest_data.get('bundle_version')}" if manifest_ok and manifest_data else "manifest invalid or missing",
        failure_reason=None if manifest_ok else manifest_err,
        action=None if manifest_ok else "Regenerate research bundle manifest",
    ))

    checksum_ok = False
    checksum_err: str | None = None
    actual_sha: str | None = None
    if joblib_path.is_file() and manifest_ok and manifest_data is not None:
        expected_sha = str((manifest_data.get("artifact_checksums") or {}).get("research_bundle.joblib") or "")
        h = hashlib.sha256()
        with joblib_path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(65536), b""):
                h.update(chunk)
        actual_sha = h.hexdigest()
        if expected_sha and hmac.compare_digest(actual_sha, expected_sha):
            checksum_ok = True
        else:
            checksum_err = "research_bundle.joblib SHA-256 mismatch vs bundle_manifest.json"
    else:
        checksum_err = "cannot verify checksum without manifest and research_bundle.joblib"
    checks.append(_check_entry(
        "bundle_checksum_verified",
        "Bundle checksum",
        checksum_ok,
        detail=f"sha256={actual_sha[:16]}..." if checksum_ok and actual_sha else "checksum unverified",
        failure_reason=None if checksum_ok else checksum_err,
        action=None if checksum_ok else "Verify bundle integrity or rebuild research bundle",
    ))

    loaded_bundle: RB7.ResearchCandidateBundle | None = None
    bundle_load_err: str | None = None
    if bundle_exists and manifest_ok and checksum_ok:
        try:
            loaded_bundle = RB7.load_and_validate_research_bundle(bdir)
        except Exception as exc:
            bundle_load_err = redact_diagnostic(f"{type(exc).__name__}: {exc}")

    contract_ok = loaded_bundle is not None and loaded_bundle.contract_version == RB7.RESEARCH_BUNDLE_CONTRACT_VERSION
    contract_err = (
        None
        if contract_ok
        else (
            bundle_load_err
            or f"expected contract {RB7.RESEARCH_BUNDLE_CONTRACT_VERSION}, got {manifest_data.get('contract_version') if manifest_data else None}"
        )
    )
    checks.append(_check_entry(
        "supported_contract_version",
        "Supported contract version",
        contract_ok,
        detail=f"contract={loaded_bundle.contract_version}" if loaded_bundle else f"expected={RB7.RESEARCH_BUNDLE_CONTRACT_VERSION}",
        failure_reason=contract_err,
        action=None if contract_ok else f"Use a {RB7.RESEARCH_BUNDLE_CONTRACT_VERSION} bundle",
    ))

    schema_ok = (
        loaded_bundle is not None
        and loaded_bundle.feature_schema_version == registry.FEATURE_SCHEMA_VERSION
        and loaded_bundle.feature_group_version == FG.FEATURE_GROUP_SCHEMA_VERSION
    )
    checks.append(_check_entry(
        "feature_schema_compatible",
        "Feature schema compatibility",
        schema_ok,
        detail=f"schema={loaded_bundle.feature_schema_version}" if loaded_bundle else "schema unverified",
        failure_reason=None if schema_ok else (bundle_load_err or "feature schema or ordered feature list mismatch"),
        action=None if schema_ok else "Align research bundle feature schema with active registry",
    ))

    bundle_info: dict[str, Any] = {
        "present": bdir.is_dir(),
        "valid": bool(loaded_bundle is not None),
        "error": bundle_load_err or manifest_err or checksum_err,
    }
    if loaded_bundle is not None:
        bundle_info.update({
            "bundle_version": loaded_bundle.bundle_version,
            "contract_version": loaded_bundle.contract_version,
            "bundle_hash": loaded_bundle.bundle_hash,
            "feature_schema_version": loaded_bundle.feature_schema_version,
            "source_fingerprint": loaded_bundle.source_fingerprint,
        })

    # 6-7. Audited historical dataset checks
    hist_exists = hist_path.is_file()
    checks.append(_check_entry(
        "historical_dataset_available",
        "Audited historical data availability",
        hist_exists,
        detail=f"found {hist_path.name}" if hist_exists else f"missing {hist_path.name}",
        failure_reason=None if hist_exists else "audited historical parquet missing",
        action=None if hist_exists else "Build or restore data/processed/ipos.audited-v2.parquet",
    ))

    hist_ok = False
    hist_meta: dict[str, Any] = {}
    hist_err: str | None = None
    if hist_exists:
        try:
            hist_meta = LA.validate_training_parquet(hist_path)
            hist_ok = True
        except Exception as exc:
            hist_err = redact_diagnostic(f"{type(exc).__name__}: {exc}")
    else:
        hist_err = "historical dataset file absent"
    checks.append(_check_entry(
        "historical_dataset_integrity",
        "Historical dataset integrity",
        hist_ok,
        detail=f"policy={hist_meta.get('audit_policy_version')} sha256={str(hist_meta.get('parquet_sha256', ''))[:12]}" if hist_ok else "unverified",
        failure_reason=None if hist_ok else hist_err,
        action=None if hist_ok else "Re-audit historical parquet with `ipo data build`",
    ))

    # 8-9. Snapshot DB checks
    snap_info = _inspect_snapshot_db_readonly(sdb)
    snap_avail_ok = bool(snap_info.get("exists") and snap_info.get("integrity_ok"))
    checks.append(_check_entry(
        "snapshot_db_available",
        "Snapshot database availability",
        snap_avail_ok,
        status="pass" if snap_avail_ok else "pending",
        detail="state.sqlite exists and passed integrity_check" if snap_avail_ok else "state.sqlite missing or failed integrity_check",
        failure_reason=None if snap_avail_ok else snap_info.get("error", "state.sqlite not initialized"),
        action=None if snap_avail_ok else "Initialize/migrate snapshot DB via `ipo_radar.live.snapshots.migrate()`",
    ))

    snap_schema_ok = bool(
        snap_avail_ok
        and snap_info.get("schema_version") == snapshots.SCHEMA_VERSION
        and snap_info.get("has_coverage_table")
        and snap_info.get("has_migrations_table")
    )
    checks.append(_check_entry(
        "snapshot_db_schema_version",
        "Database schema version",
        snap_schema_ok,
        status="pass" if snap_schema_ok else "pending",
        detail=f"snapshot schema v{snap_info.get('schema_version', 0)} (expected v{snapshots.SCHEMA_VERSION})",
        failure_reason=None if snap_schema_ok else f"expected snapshot schema v{snapshots.SCHEMA_VERSION}",
        action=None if snap_schema_ok else "Run snapshot store additive v2 migration",
    ))

    # 10-15. Research DB & experiment checks (strictly read-only!)
    ledger_info = FL.ProspectiveLedgerStore.inspect_readonly(rdb)
    rdb_exists = bool(ledger_info.get("exists"))
    checks.append(_check_entry(
        "research_db_available",
        "Research database availability",
        rdb_exists,
        status="pass" if rdb_exists else "pending",
        detail="research_ledger.sqlite present" if rdb_exists else "research_ledger.sqlite not initialized",
        failure_reason=None if rdb_exists else "research_ledger.sqlite does not exist yet",
        action=None if rdb_exists else "Run `ipo research storage init --json` to initialize private research storage",
    ))

    rdb_integrity_ok = bool(rdb_exists and ledger_info.get("verified") and ledger_info.get("schema_version") == FL.SCHEMA_VERSION)
    checks.append(_check_entry(
        "research_db_integrity",
        "Research database integrity",
        rdb_integrity_ok,
        status="pass" if rdb_integrity_ok else "pending",
        detail=f"schema v{ledger_info.get('schema_version', 0)}, verified={ledger_info.get('verified', False)}",
        failure_reason=None if rdb_integrity_ok else (", ".join(ledger_info.get("errors", [])) or "research DB not initialized"),
        action=None if rdb_integrity_ok else "Initialize and verify research_ledger.sqlite checksums",
    ))

    exps = list(ledger_info.get("experiments", []))
    target_exp = _select_target_experiment(exps, experiment_id=experiment_id)
    exp_reg_ok = target_exp is not None
    checks.append(_check_entry(
        "experiment_registered",
        "Experiment registration",
        exp_reg_ok,
        status="pass" if exp_reg_ok else "pending",
        detail=f"experiment={target_exp['experiment_id']} status={target_exp['status']}" if target_exp else "no matching experiment registered",
        failure_reason=None if exp_reg_ok else "no prospective experiment registered",
        action=None if exp_reg_ok else "Register a DRAFT prospective experiment from the frozen 07D.1 bundle",
    ))

    exp_frozen_ok = bool(target_exp is not None and target_exp.get("status") in ("FROZEN", "ACTIVE", "PAUSED", "COMPLETED"))
    checks.append(_check_entry(
        "experiment_frozen",
        "Experiment freeze status",
        exp_frozen_ok,
        status="pass" if exp_frozen_ok else "pending",
        detail=f"status={target_exp['status']}" if target_exp else "no experiment",
        failure_reason=None if exp_frozen_ok else (
            f"experiment status is {target_exp['status']!r}; must be FROZEN before activation"
            if target_exp
            else "no registered experiment to freeze"
        ),
        action=None if exp_frozen_ok else "Freeze registered experiment protocol explicitly before activation",
    ))

    exp_active_ok = bool(
        target_exp is not None
        and target_exp.get("status") == "ACTIVE"
        and bool(target_exp.get("activated_at_utc"))
    )
    checks.append(_check_entry(
        "experiment_activated",
        "Experiment activation status",
        exp_active_ok,
        status="pass" if exp_active_ok else "pending",
        detail=f"status={target_exp['status']} activated_at={target_exp.get('activated_at_utc')}" if target_exp else "not activated",
        failure_reason=None if exp_active_ok else (
            f"experiment status is {target_exp['status']!r}; explicit human activation required"
            if target_exp
            else "no active experiment"
        ),
        action=None if exp_active_ok else "Await explicit operator activation in Task 08B.2",
    ))

    fp_ok = False
    fp_reason: str | None = None
    if target_exp is not None and loaded_bundle is not None:
        exp_obj = PR.verify_experiment_integrity(target_exp)
        proto_errs = PR.validate_experiment_protocol_config(exp_obj)
        mismatches = list(proto_errs)
        if exp_obj.bundle_version != loaded_bundle.bundle_version:
            mismatches.append("bundle_version_mismatch")
        if exp_obj.bundle_sha256 != "unpacked" and exp_obj.bundle_sha256 != loaded_bundle.bundle_hash:
            mismatches.append("bundle_sha256_mismatch")
        if exp_obj.ordered_feature_schema_hash != PR.compute_ordered_feature_schema_hash(loaded_bundle.ordered_features_by_stage):
            mismatches.append("ordered_feature_schema_hash_mismatch")
        if exp_obj.calibration_config_hash != PR.compute_calibration_config_hash(loaded_bundle.decision_policy):
            mismatches.append("calibration_config_hash_mismatch")
        if exp_obj.source_fingerprint != loaded_bundle.source_fingerprint:
            mismatches.append("source_fingerprint_mismatch")
        fp_ok = len(mismatches) == 0
        fp_reason = ", ".join(mismatches) if mismatches else None
    else:
        fp_reason = "requires both valid research bundle and registered experiment"
    checks.append(_check_entry(
        "candidate_fingerprint_match",
        "Matching candidate fingerprint",
        fp_ok,
        status="pass" if fp_ok else "pending",
        detail="bundle version, SHA-256, feature schema, calibration, and source fingerprint match" if fp_ok else "fingerprint unverified",
        failure_reason=None if fp_ok else fp_reason,
        action=None if fp_ok else "Register experiment directly from validated 07D.1 bundle",
    ))

    # 16-18. Timezone, market calendar, scheduler & market-context contract checks
    tz_ok = False
    try:
        tz_ok = cutoffs.IST.key == "Asia/Kolkata" and cutoffs.UTC == timezone.utc
    except (AttributeError, KeyError, ImportError, OSError):
        tz_ok = False
    checks.append(_check_entry(
        "timezone_configuration",
        "Timezone configuration",
        tz_ok,
        detail="calendar=Asia/Kolkata persistence=UTC" if tz_ok else "timezone configuration error",
        failure_reason=None if tz_ok else "ZoneInfo('Asia/Kolkata') or UTC unavailable",
        action=None if tz_ok else "Verify tzdata / Python zoneinfo installation",
    ))

    cal_ok = False
    cal_meta: dict[str, Any] = {}
    try:
        cal = MS.load_market_calendar()
        cal_meta = cal.metadata()
        cal_ok = cal.timezone_name == "Asia/Kolkata" and bool(cal.version)
    except (OSError, ValueError) as exc:
        cal_meta = {"error": redact_diagnostic(str(exc))}
    checks.append(_check_entry(
        "market_calendar_available",
        "Market calendar availability",
        cal_ok,
        detail=f"version={cal_meta.get('calendar_version')} holidays={cal_meta.get('holidays_configured', 0)}" if cal_ok else "calendar unavailable",
        failure_reason=None if cal_ok else "failed to load market calendar config",
        action=None if cal_ok else "Check scheduler calendar configuration",
    ))

    # Verify PIT market context helper contract & signature (prevents silent AttributeError masking)
    ctx_api_ok = False
    ctx_api_err: str | None = None
    pit_fn = getattr(ctx_mod, "point_in_time_context", None)
    if not callable(pit_fn):
        ctx_api_err = "data.context.point_in_time_context missing or non-callable"
    else:
        try:
            sig = inspect.signature(pit_fn)
            req_params = {"indices", "cutoff_utc", "open_date", "holidays"}
            if req_params <= set(sig.parameters):
                ctx_api_ok = True
            else:
                ctx_api_err = f"point_in_time_context missing parameters: {sorted(req_params - set(sig.parameters))}"
        except (TypeError, ValueError) as exc:
            ctx_api_err = f"context API inspection failed: {type(exc).__name__}"

    sch_info = SS.SchedulerStateStore.inspect_readonly(sch_db)
    tel_dict = sch_info.get("telemetry", {}) if isinstance(sch_info, Mapping) else {}
    internal_err_count = int(tel_dict.get("internal_errors_count", 0)) if isinstance(tel_dict, Mapping) else 0
    last_int_err = tel_dict.get("last_internal_error") if isinstance(tel_dict, Mapping) else None

    col_cfg = CL.CollectionConfig(state_db=sdb, allow_live_network=False)
    sch_ok = (
        tz_ok
        and cal_ok
        and ctx_api_ok
        and internal_err_count == 0
        and (_http.MIN_INTERVAL_S >= 1.0)
        and (not col_cfg.allow_live_network)
        and (not sch_info["exists"] or bool(sch_info.get("integrity_ok")))
    )
    sch_fail_reasons: list[str] = []
    if not ctx_api_ok and ctx_api_err:
        sch_fail_reasons.append(ctx_api_err)
    if internal_err_count > 0:
        err_detail = last_int_err.get("error") if isinstance(last_int_err, Mapping) else "recorded internal error"
        sch_fail_reasons.append(f"scheduler recorded {internal_err_count} internal error(s): {err_detail}")
    if sch_info["exists"] and not sch_info.get("integrity_ok"):
        sch_fail_reasons.append("existing scheduler DB integrity failed")

    checks.append(_check_entry(
        "scheduler_configured",
        "Scheduler configuration",
        sch_ok,
        detail=(
            f"offline_guard=enabled min_interval={_http.MIN_INTERVAL_S}s "
            f"context_api_ok={ctx_api_ok} internal_errors={internal_err_count} scheduler_db_exists={sch_info['exists']}"
        ),
        failure_reason=None if sch_ok else ("; ".join(sch_fail_reasons) or "scheduler config check failed"),
        action=None if sch_ok else "Inspect scheduler internal error diagnostics and shadow_scheduler.sqlite integrity",
    ))

    # 19. Private storage permissions (POSIX dirs 0700 / DBs & sidecars 0600, symlink/ownership verification)
    storage_info = ST.inspect_storage(
        config_dir=config_dir,
        research_db=rdb,
        state_db=sdb,
        scheduler_db=sch_db,
        config_file=cfg_file,
        use_default_config_dir=use_default_dir,
    )
    perm_issues = list(storage_info.get("issues", []))
    perm_ok = bool(storage_info.get("permissions_ok") and storage_info.get("symlinks_safe") and storage_info.get("ownership_ok"))
    checks.append(_check_entry(
        "private_storage_permissions",
        "Private storage permissions",
        perm_ok,
        detail=(
            f"platform={storage_info.get('platform')} private permissions verified"
            if perm_ok
            else f"issues: {perm_issues}"
        ),
        failure_reason=None if perm_ok else (", ".join(perm_issues) or "private storage permission/ownership violation"),
        action=None if perm_ok else "Run `ipo research storage repair-permissions --json`",
    ))

    by_id = {c["id"]: c for c in checks}
    bundle_ok = all(
        by_id[k]["ok"]
        for k in (
            "research_bundle_exists",
            "bundle_manifest_verified",
            "bundle_checksum_verified",
            "supported_contract_version",
            "feature_schema_compatible",
        )
    )
    dataset_ok = by_id["historical_dataset_available"]["ok"] and by_id["historical_dataset_integrity"]["ok"]
    snapshot_ok = by_id["snapshot_db_available"]["ok"] and by_id["snapshot_db_schema_version"]["ok"]
    research_db_ok = by_id["research_db_available"]["ok"] and by_id["research_db_integrity"]["ok"]

    ready_for_offline_simulation = bool(
        by_id["timezone_configuration"]["ok"]
        and by_id["market_calendar_available"]["ok"]
        and by_id["scheduler_configured"]["ok"]
    )
    ready_for_experiment_registration = bool(
        bundle_ok
        and dataset_ok
        and research_db_ok
        and by_id["timezone_configuration"]["ok"]
        and by_id["market_calendar_available"]["ok"]
        and by_id["scheduler_configured"]["ok"]
        and perm_ok
    )
    ready_for_shadow_logging = bool(
        ready_for_experiment_registration
        and snapshot_ok
        and by_id["experiment_registered"]["ok"]
        and by_id["experiment_frozen"]["ok"]
        and by_id["experiment_activated"]["ok"]
        and by_id["candidate_fingerprint_match"]["ok"]
        and by_id["scheduler_configured"]["ok"]
    )
    # Offline readiness never verifies live providers or sets ready_for_live_collection=True
    ready_for_live_collection = False
    operational_soak_complete = False

    return redact_mapping({
        "offline_only": True,
        "network_calls": 0,
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "live_collection_started": bool(snap_info.get("live_collection_started", False)),
        "provider_readiness": "pending_live_verification",
        "ready_for_offline_simulation": ready_for_offline_simulation,
        "ready_for_experiment_registration": ready_for_experiment_registration,
        "ready_for_shadow_logging": ready_for_shadow_logging,
        "ready_for_live_collection": ready_for_live_collection,
        "operational_soak_complete": operational_soak_complete,
        "checks": checks,
        "research_bundle": bundle_info,
        "research_ledger": ledger_info,
        "snapshot_db": snap_info,
        "scheduler_state": sch_info,
        "storage": storage_info,
        "calendar": cal_meta,
    })
