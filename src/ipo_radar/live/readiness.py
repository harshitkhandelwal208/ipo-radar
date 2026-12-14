"""Task 08B.1 / 08F — Structured offline operational readiness and activation preflight.

Evaluates 23 machine-readable checks across the research bundle, audited dataset, snapshot DB,
research ledger DB, experiment freeze/activation status, candidate fingerprint, timezone/calendar,
scheduler configuration, private storage permissions, persisted live provider verification, market
index freshness, seven-day operational soak, and private backup metadata, plus Task 08D/08E
monitoring & governance status and precise blocker/next-action reporting.

Strictly read-only and offline:
- Never executes network requests (`network_calls: 0`).
- Never creates or mutates `research_ledger.sqlite`, `state.sqlite`, or `shadow_scheduler.sqlite`.
- Never activates experiments or marks `operational_soak_complete` from synthetic simulation.
- Never infers prior provider or restore verification is still valid without sufficient recorded evidence.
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
from ipo_radar.live import (
    _http,
    collection as CL,
    forecast_ledger as FL,
    provider_verify as PV,
    shadow_scheduler as SS,
    snapshots,
    soak as SK,
    storage as ST,
)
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
    from ipo_radar.live import outcomes as OC

    try:
        _, conn = OC._open_readonly_conn(db_path)
        if conn is None:
            return {"exists": False, "integrity_ok": False, "schema_version": 0, "live_collection_started": False}
        with closing(conn):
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
    except (sqlite3.Error, OC.OutcomeError) as exc:
        return {
            "exists": True,
            "integrity_ok": False,
            "schema_version": 0,
            "live_collection_started": False,
            "error": redact_diagnostic(f"{type(exc).__name__}: {exc}"),
        }


def _sha256_file_readonly(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _inspect_backup_metadata_readonly(
    backups_dir: Path,
    db_targets: Mapping[str, Path],
) -> dict[str, Any]:
    """Read-only inspection of multi-DB backup bundles and persisted restore-verification metadata."""
    from ipo_radar.live import backup as BK

    initialized_dbs = [lbl for lbl, p in db_targets.items() if p.exists() and not p.is_symlink()]
    if backups_dir.is_symlink():
        return redact_mapping({
            "backups_dir_exists": True,
            "symlinks_safe": False,
            "backup_bundle_present": False,
            "bundle_count": 0,
            "legacy_backup_files_count": 0,
            "latest_bundle_name": None,
            "latest_bundle_created_at_utc": None,
            "manifest_valid": False,
            "manifest_integrity_ok": False,
            "covered_databases": [],
            "missing_from_latest_backup": initialized_dbs,
            "stale_relative_to_live_dbs": [],
            "backup_covers_current_dbs": False,
            "restore_verified_in_metadata": False,
            "restore_verification_status": "unavailable_unsafe_backups_dir",
            "status": "unsafe_symlink",
            "errors": ["unsafe_symlink:backups_dir"],
        })

    if not backups_dir.exists() or not backups_dir.is_dir():
        return redact_mapping({
            "backups_dir_exists": False,
            "symlinks_safe": True,
            "backup_bundle_present": False,
            "bundle_count": 0,
            "legacy_backup_files_count": 0,
            "latest_bundle_name": None,
            "latest_bundle_created_at_utc": None,
            "manifest_valid": False,
            "manifest_integrity_ok": False,
            "covered_databases": [],
            "missing_from_latest_backup": initialized_dbs,
            "stale_relative_to_live_dbs": [],
            "backup_covers_current_dbs": False,
            "restore_verified_in_metadata": False,
            "restore_verification_status": "unavailable_no_backup_bundle",
            "status": "no_multi_db_backup_bundle",
            "errors": [],
        })

    legacy_bak_count = sum(
        1 for p in backups_dir.iterdir()
        if not p.is_symlink() and p.is_file() and ".bak" in p.name
    )
    bundle_dirs = sorted(
        (p for p in backups_dir.iterdir() if p.is_dir() and not p.is_symlink() and p.name.startswith(BK.BACKUP_BUNDLE_PREFIX)),
        key=lambda p: p.name,
        reverse=True,
    )
    if not bundle_dirs:
        return redact_mapping({
            "backups_dir_exists": True,
            "symlinks_safe": True,
            "backup_bundle_present": False,
            "bundle_count": 0,
            "legacy_backup_files_count": legacy_bak_count,
            "latest_bundle_name": None,
            "latest_bundle_created_at_utc": None,
            "manifest_valid": False,
            "manifest_integrity_ok": False,
            "covered_databases": [],
            "missing_from_latest_backup": initialized_dbs,
            "stale_relative_to_live_dbs": [],
            "backup_covers_current_dbs": False,
            "restore_verified_in_metadata": False,
            "restore_verification_status": "unavailable_no_backup_bundle",
            "status": "no_multi_db_backup_bundle",
            "errors": [],
        })

    latest = bundle_dirs[0]
    manifest_path = latest / BK.BACKUP_MANIFEST_NAME
    errors: list[str] = []
    manifest: dict[str, Any] | None = None
    manifest_valid = False
    if manifest_path.is_symlink():
        errors.append("unsafe_symlink:backup_manifest.json")
    elif not manifest_path.is_file():
        errors.append("missing_backup_manifest")
    else:
        try:
            loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
            if not isinstance(loaded, dict) or not isinstance(loaded.get("databases"), dict):
                errors.append("invalid_backup_manifest_structure")
            else:
                manifest = loaded
                manifest_valid = True
        except Exception as exc:
            errors.append(redact_diagnostic(f"corrupt_backup_manifest:{type(exc).__name__}"))

    covered_dbs: list[str] = []
    if manifest_valid and manifest is not None:
        manifest_mtime_ns = manifest_path.stat().st_mtime_ns
        db_specs = manifest.get("databases", {})
        for lbl, spec in db_specs.items():
            covered_dbs.append(str(lbl))
            if not isinstance(spec, Mapping) or not spec.get("backup_filename"):
                errors.append(f"invalid_backup_spec:{lbl}")
                continue
            bfile = latest / str(spec["backup_filename"])
            if bfile.is_symlink():
                errors.append(f"unsafe_symlink:backup_file:{lbl}")
            elif not bfile.is_file():
                errors.append(f"missing_backup_file:{lbl}")
            else:
                exp_bytes = spec.get("bytes")
                if exp_bytes is not None and int(bfile.stat().st_size) != int(exp_bytes):
                    errors.append(f"backup_size_mismatch:{lbl}")
                exp_sha = str(spec.get("sha256") or "")
                if not exp_sha or not hmac.compare_digest(_sha256_file_readonly(bfile), exp_sha):
                    errors.append(f"backup_sha256_mismatch:{lbl}")
        stale_dbs = [
            lbl for lbl in initialized_dbs
            if lbl in covered_dbs and db_targets[lbl].stat().st_mtime_ns > manifest_mtime_ns
        ]
    else:
        manifest_mtime_ns = 0
        stale_dbs = []

    missing_dbs = [lbl for lbl in initialized_dbs if lbl not in covered_dbs]
    manifest_integrity_ok = bool(manifest_valid and len(errors) == 0 and len(covered_dbs) > 0)
    covers_current = bool(manifest_integrity_ok and not missing_dbs and not stale_dbs)

    # Restore verification is ephemeral (`TemporaryDirectory`); do not infer it passed unless explicitly persisted
    rv_meta = manifest.get("restore_verification") if (manifest_valid and manifest is not None) else None
    restore_verified_in_metadata = bool(
        manifest_integrity_ok
        and covers_current
        and isinstance(rv_meta, Mapping)
        and rv_meta.get("verified") is True
        and bool(rv_meta.get("verified_at_utc"))
    )
    if not manifest_valid:
        rv_status = "unavailable_corrupt_backup_manifest"
        b_status = "corrupt_backup_manifest"
    elif errors:
        rv_status = "unavailable_backup_integrity_error"
        b_status = "backup_integrity_failed"
    elif restore_verified_in_metadata:
        rv_status = "verified_in_metadata"
        b_status = "verified_current" if covers_current else "verified_stale"
    else:
        rv_status = "not_recorded_in_metadata"
        b_status = "manifest_verified_current" if covers_current else "manifest_verified_needs_refresh"

    return redact_mapping({
        "backups_dir_exists": True,
        "symlinks_safe": not any(e.startswith("unsafe_symlink") for e in errors),
        "backup_bundle_present": True,
        "bundle_count": len(bundle_dirs),
        "legacy_backup_files_count": legacy_bak_count,
        "latest_bundle_name": str(manifest.get("bundle_name") or latest.name) if manifest else latest.name,
        "latest_bundle_created_at_utc": manifest.get("created_at_utc") if manifest else None,
        "manifest_valid": manifest_valid,
        "manifest_integrity_ok": manifest_integrity_ok,
        "covered_databases": sorted(covered_dbs),
        "missing_from_latest_backup": missing_dbs,
        "stale_relative_to_live_dbs": stale_dbs,
        "backup_covers_current_dbs": covers_current,
        "restore_verified_in_metadata": restore_verified_in_metadata,
        "restore_verification_status": rv_status,
        "status": b_status,
        "errors": errors,
    })


def _build_experiment_summary(
    exps: Sequence[Mapping[str, Any]],
    target_exp: Mapping[str, Any] | None,
    *,
    fp_ok: bool,
) -> dict[str, Any]:
    active_exps = [e for e in exps if e.get("status") == "ACTIVE"]
    base: dict[str, Any] = {
        "present": target_exp is not None,
        "registered_count": len(exps),
        "active_experiments_count": len(active_exps),
        "active_experiment_present": len(active_exps) > 0,
        "target_matches_validated_bundle": bool(fp_ok),
    }
    if target_exp is None:
        base.update({
            "experiment_id": None,
            "name": None,
            "status": None,
            "protocol_version": None,
            "bundle_version": None,
            "bundle_sha256": None,
            "dataset_sha256": None,
            "source_fingerprint": None,
            "primary_segment": None,
            "primary_stage": None,
            "planned_review_date": None,
            "created_at_utc": None,
            "activated_at_utc": None,
            "protocol_checksum": None,
        })
        return base
    base.update({
        "experiment_id": target_exp.get("experiment_id"),
        "name": target_exp.get("name"),
        "status": target_exp.get("status"),
        "protocol_version": target_exp.get("protocol_version"),
        "bundle_version": target_exp.get("bundle_version"),
        "bundle_sha256": target_exp.get("bundle_sha256"),
        "dataset_sha256": target_exp.get("dataset_sha256"),
        "source_fingerprint": target_exp.get("source_fingerprint"),
        "primary_segment": target_exp.get("primary_segment"),
        "primary_stage": target_exp.get("primary_stage"),
        "planned_review_date": target_exp.get("planned_review_date"),
        "created_at_utc": target_exp.get("created_at_utc"),
        "activated_at_utc": target_exp.get("activated_at_utc"),
        "protocol_checksum": target_exp.get("protocol_checksum"),
    })
    return base


def _build_preflight_summary(
    *,
    by_id: Mapping[str, Mapping[str, Any]],
    bundle_ok: bool,
    dataset_ok: bool,
    storage_info: Mapping[str, Any],
    perm_ok: bool,
    rdb_exists: bool,
    rdb_integrity_ok: bool,
    snap_avail_ok: bool,
    snap_schema_ok: bool,
    sch_info: Mapping[str, Any],
    backup_status: Mapping[str, Any],
    pv_info: Mapping[str, Any],
    pv_ok: bool,
    idx_fresh_ok: bool,
    exps: Sequence[Mapping[str, Any]],
    target_exp: Mapping[str, Any] | None,
    exp_frozen_ok: bool,
    exp_active_ok: bool,
    fp_ok: bool,
    experiment_id: str | None,
    sch_ok: bool,
    runtime_lock: Mapping[str, Any],
    soak_info: Mapping[str, Any],
    mon_gov: Mapping[str, Any],
    ready_for_live_collection: bool,
) -> dict[str, Any]:
    blockers: list[dict[str, str]] = []

    def _add_blocker(code: str, stage: str, detail: str, next_action: str) -> None:
        blockers.append({"code": code, "stage": stage, "detail": detail, "next_action": next_action})

    # 0. Static artifacts
    if not bundle_ok:
        _add_blocker(
            "missing_or_invalid_research_bundle",
            "artifacts",
            str(by_id["research_bundle_exists"].get("failure_reason") or by_id["bundle_checksum_verified"].get("failure_reason") or "research bundle validation failed"),
            "Verify Task 07D.1 research bundle and manifest before operator activation.",
        )
    if not dataset_ok:
        _add_blocker(
            "missing_or_invalid_historical_dataset",
            "artifacts",
            str(by_id["historical_dataset_integrity"].get("failure_reason") or "audited dataset missing or invalid"),
            "Restore or rebuild `data/processed/ipos.audited-v2.parquet` and re-verify checksums.",
        )

    # 1. Storage, integrity, and permissions
    if not storage_info.get("symlinks_safe"):
        _add_blocker(
            "unsafe_private_storage_symlink",
            "storage",
            f"Symlink policy violation: {storage_info.get('issues', [])}",
            "Stop; inspect `$IPO_RADAR_CONFIG` and remove unexpected symlinks before touching storage.",
        )
    if not storage_info.get("ownership_ok"):
        _add_blocker(
            "private_storage_ownership_mismatch",
            "storage",
            f"UID ownership mismatch: {storage_info.get('issues', [])}",
            "Stop; verify OS user ownership of `$IPO_RADAR_CONFIG` files before running repair.",
        )
    if not rdb_exists:
        _add_blocker(
            "missing_research_ledger",
            "storage",
            "`research_ledger.sqlite` does not exist yet.",
            "Run `ipo research storage init --json` to initialize private storage additively.",
        )
    elif not rdb_integrity_ok:
        _add_blocker(
            "corrupt_or_unmigrated_research_ledger",
            "storage",
            str(by_id["research_db_integrity"].get("failure_reason") or "research ledger verification failed"),
            "Stop; quarantine damaged DB and verify restore from a known-good backup bundle.",
        )
    if not sch_info.get("exists"):
        _add_blocker(
            "missing_scheduler_db",
            "storage",
            "`shadow_scheduler.sqlite` does not exist yet.",
            "Run `ipo research storage init --json` to initialize private scheduler storage.",
        )
    elif not sch_info.get("integrity_ok"):
        _add_blocker(
            "corrupt_scheduler_db",
            "storage",
            "Existing `shadow_scheduler.sqlite` failed integrity check.",
            "Stop; quarantine damaged scheduler DB and inspect backup bundles (`DISASTER_RECOVERY.md`).",
        )
    if not snap_avail_ok:
        _add_blocker(
            "missing_or_corrupt_snapshot_db",
            "storage",
            str(by_id["snapshot_db_available"].get("failure_reason") or "snapshot DB missing or corrupt"),
            "Verify `state.sqlite` integrity or run additive `ipo research storage init --json` if absent.",
        )
    elif not snap_schema_ok:
        _add_blocker(
            "snapshot_db_unmigrated",
            "storage",
            str(by_id["snapshot_db_schema_version"].get("failure_reason") or "snapshot DB needs v2 migration"),
            "Run `ipo research storage init --json` to apply additive v2 snapshot migration.",
        )
    if storage_info.get("symlinks_safe") and storage_info.get("ownership_ok") and not perm_ok:
        _add_blocker(
            "private_storage_permissions_noncompliant",
            "storage",
            f"Non-compliant POSIX modes: {storage_info.get('issues', [])}",
            "Run `ipo research storage repair-permissions --json` to enforce `0700`/`0600` modes.",
        )
    if backup_status.get("errors"):
        _add_blocker(
            "corrupt_backup_bundle",
            "backup",
            f"Backup verification error(s): {backup_status.get('errors', [])}",
            "Inspect backup bundle integrity and create a fresh verified backup before live activation.",
        )

    # 2. Provider verification (offline cache check only)
    if not pv_info.get("exists"):
        _add_blocker(
            "missing_provider_verification",
            "providers",
            "`live-cache/provider_verification.json` is absent.",
            "Run `ipo research collection verify-live --json` after storage prep.",
        )
    elif pv_info.get("reason") in ("missing_or_invalid_verification_timestamps", "future_verification_timestamp", "insufficient_provider_verification_evidence") or str(pv_info.get("reason") or "").startswith("corrupt_verification_record"):
        _add_blocker(
            "insufficient_provider_verification_evidence",
            "providers",
            f"Persisted provider evidence cannot establish current validity ({pv_info.get('reason')}).",
            "Re-run `ipo research collection verify-live --json` and confirm `verified: true`.",
        )
    elif pv_info.get("expired"):
        _add_blocker(
            "expired_provider_verification",
            "providers",
            f"Provider verification expired at {pv_info.get('expires_at_utc')}.",
            "Re-run `ipo research collection verify-live --json` before starting live cycles.",
        )
    elif not pv_ok:
        _add_blocker(
            "unhealthy_provider_verification",
            "providers",
            f"Cached provider verification status is {pv_info.get('status')!r}.",
            "Diagnose provider health (`LIVE_PROVIDER_VERIFICATION.md`) and re-run `verify-live --json`.",
        )

    # 3. Experiment lifecycle
    active_exps = [e for e in exps if e.get("status") == "ACTIVE"]
    sel_exp_id = str(target_exp.get("experiment_id")) if target_exp else (experiment_id or "EXP_08B2_PRIMARY")
    if target_exp is None:
        _add_blocker(
            "no_registered_experiment",
            "experiment",
            "No matching prospective experiment registered in `research_ledger.sqlite`.",
            f"Run `ipo research experiments create --experiment-id {sel_exp_id} --json`.",
        )
    else:
        if not exp_frozen_ok:
            _add_blocker(
                "experiment_not_frozen",
                "experiment",
                f"Experiment `{sel_exp_id}` is `{target_exp.get('status')}` (must be FROZEN before activation).",
                f"Run `ipo research experiments freeze {sel_exp_id} --json`.",
            )
        elif not exp_active_ok:
            _add_blocker(
                "experiment_not_activated",
                "experiment",
                f"Experiment `{sel_exp_id}` is `{target_exp.get('status')}` (requires explicit activation).",
                f"Run `ipo research experiments activate {sel_exp_id} --reason \"Authorized operator start\" --json`.",
            )
        if not fp_ok:
            _add_blocker(
                "candidate_fingerprint_mismatch",
                "experiment",
                str(by_id["candidate_fingerprint_match"].get("failure_reason") or "bundle fingerprint mismatch"),
                "Do not force activation; register an experiment directly from the validated `07d.1` bundle.",
            )
        if experiment_id is None and len(active_exps) > 1:
            _add_blocker(
                "multiple_active_experiments_ambiguous",
                "experiment",
                f"Multiple ACTIVE experiments found ({[e.get('experiment_id') for e in active_exps]}).",
                "Pass explicit `--experiment-id <ID>` to target one ACTIVE experiment cleanly.",
            )

    # 4. Scheduler health & runtime lock
    if not sch_ok:
        _add_blocker(
            "scheduler_configuration_or_internal_error",
            "scheduler",
            str(by_id["scheduler_configured"].get("failure_reason") or "scheduler check failed"),
            "Inspect `ipo research scheduler status --json` diagnostics before starting live runs.",
        )
    if runtime_lock.get("lock_held"):
        _add_blocker(
            "scheduler_runtime_lock_held",
            "scheduler",
            f"Single-instance `shadow_scheduler.pid.lock` is held ({runtime_lock.get('lock_metadata')}).",
            "Do not launch a duplicate worker; inspect `ipo research scheduler status --json`.",
        )
    if runtime_lock.get("stop_requested"):
        _add_blocker(
            "scheduler_stop_sentinel_present",
            "scheduler",
            "Graceful stop sentinel `shadow_scheduler.stop` is present.",
            "Confirm no active scheduler is stopping before removing stale sentinel.",
        )

    # Advisories & evidence limitations (never mask missing genuine evidence)
    advisories: list[str] = []
    if not backup_status.get("backup_bundle_present"):
        advisories.append("no_multi_db_backup_bundle")
    elif not backup_status.get("backup_covers_current_dbs"):
        advisories.append("backup_may_be_stale_for_current_dbs")
    if not backup_status.get("restore_verified_in_metadata"):
        advisories.append("restore_verification_not_recorded_in_metadata")
    if pv_info.get("exists") and pv_info.get("verified") and pv_info.get("missing_providers"):
        advisories.append("partial_provider_verification_coverage")
    if not idx_fresh_ok:
        advisories.append("market_index_history_stale")
    soak_status = str(soak_info.get("soak_status") or "not_started")
    if soak_status == "not_started":
        advisories.append("operational_soak_not_started")
    elif not soak_info.get("operational_soak_complete"):
        advisories.append("operational_soak_incomplete")
    if not mon_gov.get("genuine_prospective_records_present"):
        advisories.append("no_genuine_prospective_records")
    if mon_gov.get("review_state") != "reviewable":
        advisories.append("insufficient_evaluation_evidence")

    blocker_codes = list(dict.fromkeys(b["code"] for b in blockers))
    ready_for_activation = bool(ready_for_live_collection and len(blockers) == 0)

    # Next concrete operator action in documented Mode B order
    if blockers:
        first_b = blockers[0]
        if first_b["code"] in (
            "unsafe_private_storage_symlink",
            "private_storage_ownership_mismatch",
            "corrupt_or_unmigrated_research_ledger",
            "corrupt_scheduler_db",
            "corrupt_backup_bundle",
        ):
            next_action = {
                "step": "stop_and_recover",
                "summary": first_b["detail"],
                "command": "ipo research storage inspect --json",
                "mutates_storage": False,
                "makes_network_calls": False,
            }
        elif first_b["code"] in ("missing_research_ledger", "missing_scheduler_db", "missing_or_corrupt_snapshot_db", "snapshot_db_unmigrated"):
            next_action = {
                "step": "step_1_storage_init",
                "summary": "Initialize missing private research storage additively and preserve existing snapshots.",
                "command": "ipo research storage init --json",
                "mutates_storage": True,
                "makes_network_calls": False,
            }
        elif first_b["code"] == "private_storage_permissions_noncompliant":
            next_action = {
                "step": "step_1_repair_permissions",
                "summary": "Tighten private directory (0700) and SQLite/sidecar file (0600) permissions.",
                "command": "ipo research storage repair-permissions --json",
                "mutates_storage": True,
                "makes_network_calls": False,
            }
        elif first_b["stage"] == "providers" and not backup_status.get("backup_covers_current_dbs"):
            next_action = {
                "step": "step_1_backup_and_verify_restore",
                "summary": "Create a WAL-safe multi-DB backup and verify restore in isolation before live network verification.",
                "command": "ipo research storage backup --json && ipo research storage verify-restore --json",
                "mutates_storage": True,
                "makes_network_calls": False,
            }
        elif first_b["stage"] == "providers":
            next_action = {
                "step": "step_2_verify_live_providers",
                "summary": "Verify authorized NSE, Chittorgarh, and NSE index endpoints with live requests.",
                "command": "ipo research collection verify-live --json",
                "mutates_storage": True,
                "makes_network_calls": True,
            }
        elif first_b["code"] == "no_registered_experiment":
            next_action = {
                "step": "step_3_create_experiment",
                "summary": "Register an immutable DRAFT prospective experiment anchored to the validated 07d.1 bundle.",
                "command": f"ipo research experiments create --experiment-id {sel_exp_id} --json",
                "mutates_storage": True,
                "makes_network_calls": False,
            }
        elif first_b["code"] == "experiment_not_frozen":
            next_action = {
                "step": "step_3_freeze_experiment",
                "summary": "Validate and freeze the registered experiment protocol.",
                "command": f"ipo research experiments validate {sel_exp_id} --json && ipo research experiments freeze {sel_exp_id} --json",
                "mutates_storage": True,
                "makes_network_calls": False,
            }
        elif first_b["code"] == "experiment_not_activated":
            next_action = {
                "step": "step_3_activate_experiment",
                "summary": "Explicitly activate the FROZEN experiment for shadow logging.",
                "command": f"ipo research experiments activate {sel_exp_id} --reason \"Authorized operator prospective collection start\" --json",
                "mutates_storage": True,
                "makes_network_calls": False,
            }
        else:
            next_action = {
                "step": f"resolve_{first_b['stage']}",
                "summary": first_b["detail"],
                "command": first_b["next_action"],
                "mutates_storage": False,
                "makes_network_calls": False,
            }
    elif not backup_status.get("backup_covers_current_dbs"):
        next_action = {
            "step": "step_1_backup_recommended_before_live",
            "summary": "Activation prerequisites are met; create a fresh multi-DB backup and verify restore before starting the soak.",
            "command": "ipo research storage backup --json && ipo research storage verify-restore --json",
            "mutates_storage": True,
            "makes_network_calls": False,
        }
    elif soak_status in ("not_started", "stopped"):
        next_action = {
            "step": "step_5_start_soak_and_first_cycle",
            "summary": "Start the persistent 7-day real-clock operational soak and run the first live scheduler cycle.",
            "command": (
                f"ipo research soak start --experiment-id {sel_exp_id} --notes \"Initial 7-day operational soak\" --json "
                f"&& ipo research scheduler run-once --live --force-poll --experiment-id {sel_exp_id} --json"
            ),
            "mutates_storage": True,
            "makes_network_calls": True,
        }
    elif not soak_info.get("operational_soak_complete"):
        next_action = {
            "step": "step_5_continue_soak",
            "summary": "Continue live scheduler polling until >= 7.0 real days and >= 1 live IPO bidding session complete.",
            "command": f"ipo research scheduler run --live --experiment-id {sel_exp_id} --poll-interval 300 --json",
            "mutates_storage": True,
            "makes_network_calls": True,
        }
    else:
        next_action = {
            "step": "step_6_soak_verified_review_monitoring",
            "summary": "Operational soak verified; inspect monitoring report and checkpoint governance review.",
            "command": f"ipo research monitor review --experiment-id {sel_exp_id} --json",
            "mutates_storage": False,
            "makes_network_calls": False,
        }

    limitations = [
        "Operational readiness and seven-day soak completion do not establish predictive accuracy or authorize model promotion (`promotion_decision: \"none\"`).",
        "Isolated `storage verify-restore` checks are ephemeral and are not inferred as valid unless recorded in backup metadata.",
    ]
    if not idx_fresh_ok:
        limitations.append(
            "Historical index Parquet is stale relative to current trading dates; live inference operates under the bundle's `missing_context_policy` (`NaN` + `market_context_stale_or_missing`) until daily live closes accumulate."
        )
    if not mon_gov.get("genuine_prospective_records_present"):
        limitations.append("Zero genuine prospective forecast or outcome records exist; empirical evaluation remains blocked.")

    return {
        "preflight_version": "08f-activation-preflight-v1",
        "offline_only": True,
        "network_calls": 0,
        "mutated": False,
        "preflight_status": "ready_for_live_activation_cycle" if ready_for_activation else "blocked",
        "ready_for_operator_activation": ready_for_activation,
        "blocker_reason_codes": blocker_codes,
        "blockers": blockers,
        "advisory_codes": advisories,
        "evidence_limitations": limitations,
        "next_operator_action": next_action,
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
    live_cache_dir: Path | None = None,
    backups_dir: Path | None = None,
    indices_parquet: Path | None = None,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Compute structured offline readiness and Task 08F activation preflight (zero network/writes)."""
    use_default_dir = all(
        x is None for x in (config_dir, research_db, state_db, scheduler_db, config_file, live_cache_dir, backups_dir)
    )
    bdir = Path(bundle_dir or DEFAULT_RESEARCH_BUNDLE_DIR)
    rdb = Path(research_db or (Path(config_dir) / "research_ledger.sqlite" if config_dir is not None else config.RESEARCH_DB))
    sdb = Path(state_db or (Path(config_dir) / "state.sqlite" if config_dir is not None else config.STATE_DB))
    sch_db = Path(scheduler_db or (Path(config_dir) / "shadow_scheduler.sqlite" if config_dir is not None else config.SCHEDULER_DB))
    hist_path = Path(ipos_path or config.IPOS_PARQUET)
    cfg_file = Path(config_file) if config_file is not None else (
        Path(config_dir) / "alerts.toml" if config_dir is not None else Path(config.CONFIG_FILE)
    )
    lc_dir = (
        Path(live_cache_dir)
        if live_cache_dir is not None
        else (Path(config_dir) / "live-cache" if config_dir is not None else (rdb.parent / "live-cache" if not use_default_dir else config.LIVE_CACHE))
    )
    bak_dir = (
        Path(backups_dir)
        if backups_dir is not None
        else (Path(config_dir) / "backups" if config_dir is not None else (rdb.parent / "backups" if not use_default_dir else (config.CONFIG_DIR / "backups")))
    )
    rt_dir = Path(config_dir) if config_dir is not None else (config.CONFIG_DIR if use_default_dir else rdb.parent)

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
    cal = MS.MarketCalendar()
    try:
        cal = MS.load_market_calendar(config_dir=config_dir if not use_default_dir else None)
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

    # 20-22. Persisted live provider verification, market index freshness, and operational soak (strictly read-only)
    eval_dt = cutoffs.normalize_utc(now_utc) if now_utc is not None else datetime.now(timezone.utc)
    pv_info = PV.read_provider_verification_readonly(live_cache_dir=lc_dir, now_utc=eval_dt)
    pv_ok = bool(pv_info.get("verified"))
    if not pv_info.get("exists"):
        provider_readiness = "pending_live_verification"
    elif pv_info.get("expired"):
        provider_readiness = "expired"
    else:
        provider_readiness = str(pv_info.get("status") or "verification_pending")

    checks.append(_check_entry(
        "live_provider_verified",
        "Authorized live provider verification",
        pv_ok,
        status="pass" if pv_ok else "pending",
        detail=(
            f"status={pv_info.get('status')} verified_at={pv_info.get('verified_at_utc')}"
            if pv_ok
            else f"status={provider_readiness}"
        ),
        failure_reason=None if pv_ok else (pv_info.get("reason") or f"provider_verification:{provider_readiness}"),
        action=None if pv_ok else "Run `ipo research collection verify-live --json` after explicit activation approval",
    ))

    idx_info = ctx_mod.inspect_market_index_readiness(
        indices_path=indices_parquet,
        live_cache_path=lc_dir / ctx_mod.LIVE_INDEX_CACHE_FILENAME,
        now_utc=eval_dt,
        holidays=cal.holidays,
        special_trading_days=cal.special_trading_days,
    )
    idx_fresh_ok = bool(idx_info.get("recent_history_complete"))
    checks.append(_check_entry(
        "market_index_freshness",
        "Point-in-time market index freshness",
        idx_fresh_ok,
        status="pass" if idx_fresh_ok else "pending",
        detail=(
            f"status={idx_info.get('status')} latest={idx_info.get('latest_market_date')} fresh={idx_info.get('fresh')}"
        ),
        failure_reason=None if idx_fresh_ok else (
            f"index history {idx_info.get('status')} ({idx_info.get('missing_context_policy')}); "
            "live model operates under explicit missing-context policy"
        ),
        action=None if idx_fresh_ok else "Populate daily completed index sessions or keep missing-context policy active",
    ))

    soak_info = SK.evaluate_soak_readonly(
        scheduler_db=sch_db,
        research_db=rdb,
        state_db=sdb,
        now_utc=eval_dt,
    )
    soak_ok = bool(soak_info.get("operational_soak_complete"))
    checks.append(_check_entry(
        "operational_soak_verified",
        "Seven-day operational soak completion",
        soak_ok,
        status="pass" if soak_ok else ("fail" if soak_info.get("soak_status") == "failed" else "pending"),
        detail=(
            f"soak_status={soak_info.get('soak_status')} elapsed_days={soak_info.get('elapsed_days', 0.0)}"
        ),
        failure_reason=None if soak_ok else (
            ", ".join(soak_info.get("failure_reasons") or soak_info.get("pending_reasons") or ["soak_not_completed"])
        ),
        action=None if soak_ok else "Maintain continuous real-time shadow collection for >=7 days across >=1 live IPO session",
    ))

    backup_status = _inspect_backup_metadata_readonly(
        bak_dir,
        {"research_db": rdb, "state_db": sdb, "scheduler_db": sch_db},
    )
    bak_ok = bool(backup_status.get("backup_covers_current_dbs"))
    checks.append(_check_entry(
        "private_backup_metadata",
        "Private backup & restore metadata",
        bak_ok,
        status="fail" if backup_status.get("errors") else ("pass" if bak_ok else "pending"),
        detail=(
            f"status={backup_status.get('status')} restore={backup_status.get('restore_verification_status')} "
            f"bundles={backup_status.get('bundle_count', 0)} legacy_bak={backup_status.get('legacy_backup_files_count', 0)}"
        ),
        failure_reason=None if bak_ok else (
            ", ".join(backup_status.get("errors") or [])
            or str(backup_status.get("status") or "no_multi_db_backup_bundle")
        ),
        action=None if (bak_ok and backup_status.get("restore_verified_in_metadata")) else "Run `ipo research storage backup --json && ipo research storage verify-restore --json`",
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
    sch_db_ready = bool(sch_info.get("exists") and sch_info.get("integrity_ok"))
    ready_for_live_collection = bool(ready_for_shadow_logging and sch_db_ready and pv_ok)
    operational_soak_complete = soak_ok

    from ipo_radar.live import governance as GOV, monitoring as MON, outcomes as OC, runtime as RT

    oc_info = OC.summarize_reconciliation_readonly(rdb)
    sel_exp_id = str(target_exp.get("experiment_id")) if target_exp is not None else experiment_id
    runtime_lock = RT.inspect_runtime_lock_readonly(rt_dir)
    exp_summary = _build_experiment_summary(exps, target_exp, fp_ok=fp_ok)

    mon_status = MON.build_monitoring_status(rdb, experiment_id=sel_exp_id)
    gov_review = GOV.build_checkpoint_review(
        rdb,
        experiment_id=sel_exp_id,
        ipos_path=hist_path,
        include_historical_comparator=False,
    )
    gov_counts = gov_review.get("cohort_counts") or {}
    mon_gov = {
        "contract_version": gov_review.get("contract_version"),
        "exists": bool(gov_review.get("exists")),
        "integrity_verified": bool(gov_review.get("integrity_verified")),
        "review_state": gov_review.get("review_state"),
        "report_status": gov_review.get("report_status"),
        "genuine_prospective_records_present": bool(mon_status.get("genuine_prospective_records_present", False)),
        "eligible_windows": int(gov_counts.get("eligible_windows", 0)),
        "completed_evaluation_pairs": int(gov_counts.get("completed_evaluation_pairs", 0)),
        "disposition_count": int(gov_review.get("disposition_count", 0)),
        "latest_disposition": gov_review.get("latest_disposition"),
        "promotion_decision": gov_review.get("promotion_decision", "none"),
        "evidence_sufficient_for_performance_claims": bool(
            gov_review.get("evidence_sufficient_for_performance_claims", False)
        ),
        "available_evidence": list(gov_review.get("available_evidence") or []),
        "missing_evidence": list(gov_review.get("missing_evidence") or []),
        "cohort_claim_statement": gov_review.get("cohort_claim_statement"),
    }

    preflight = _build_preflight_summary(
        by_id=by_id,
        bundle_ok=bundle_ok,
        dataset_ok=dataset_ok,
        storage_info=storage_info,
        perm_ok=perm_ok,
        rdb_exists=rdb_exists,
        rdb_integrity_ok=rdb_integrity_ok,
        snap_avail_ok=snap_avail_ok,
        snap_schema_ok=snap_schema_ok,
        sch_info=sch_info,
        backup_status=backup_status,
        pv_info=pv_info,
        pv_ok=pv_ok,
        idx_fresh_ok=idx_fresh_ok,
        exps=exps,
        target_exp=target_exp,
        exp_frozen_ok=exp_frozen_ok,
        exp_active_ok=exp_active_ok,
        fp_ok=fp_ok,
        experiment_id=experiment_id,
        sch_ok=sch_ok,
        runtime_lock=runtime_lock,
        soak_info=soak_info,
        mon_gov=mon_gov,
        ready_for_live_collection=ready_for_live_collection,
    )

    return redact_mapping({
        "offline_only": True,
        "network_calls": 0,
        "checked_at_utc": eval_dt.isoformat(),
        "live_collection_started": bool(snap_info.get("live_collection_started", False)),
        "provider_readiness": provider_readiness,
        "ready_for_offline_simulation": ready_for_offline_simulation,
        "ready_for_experiment_registration": ready_for_experiment_registration,
        "ready_for_shadow_logging": ready_for_shadow_logging,
        "ready_for_live_collection": ready_for_live_collection,
        "operational_soak_complete": operational_soak_complete,
        "preflight": preflight,
        "checks": checks,
        "research_bundle": bundle_info,
        "experiment": exp_summary,
        "research_ledger": ledger_info,
        "snapshot_db": snap_info,
        "scheduler_state": sch_info,
        "runtime_lock": runtime_lock,
        "storage": storage_info,
        "backup_status": backup_status,
        "calendar": cal_meta,
        "provider_verification": pv_info,
        "index_readiness": idx_info,
        "operational_soak": soak_info,
        "outcome_reconciliation": oc_info,
        "monitoring_governance": mon_gov,
    })
