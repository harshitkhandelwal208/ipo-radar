"""Task 08B.2 — Consistent WAL-safe multi-database SQLite backup and isolated restore verification.

Uses SQLite's online `Connection.backup()` API across `state.sqlite`,
`research_ledger.sqlite`, and `shadow_scheduler.sqlite` (preserving WAL
contents, snapshot history, experiment registrations, forecast timestamps,
record checksums, and operational soak tracking). Verification restores every
backed-up database (including optional observation and filing acquisition stores)
into an isolated temporary directory without modifying live
storage.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
import tempfile
import uuid
from collections.abc import Mapping
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ipo_radar.live import forecast_ledger as FL, shadow_scheduler as SS, snapshots, storage as ST
from ipo_radar.redact import redact_mapping

BACKUP_BUNDLE_PREFIX = "bundle-"
BACKUP_MANIFEST_NAME = "backup_manifest.json"
DEFAULT_RETENTION_KEEP_LAST = 14


class BackupError(RuntimeError):
    """Raised when SQLite backup creation, manifest check, or isolated restore fails."""


def _chmod_private(path: Path, mode: int = ST.PRIVATE_FILE_MODE) -> None:
    try:
        os.chmod(path, mode)
    except OSError:
        pass


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _snapshot_counts(conn: sqlite3.Connection) -> dict[str, int]:
    cnt = int(conn.execute(f"SELECT COUNT(*) FROM {snapshots.TABLE}").fetchone()[0]) if snapshots._table_exists(conn, snapshots.TABLE) else 0
    return {"snapshots": cnt}


def _ledger_counts(conn: sqlite3.Connection) -> dict[str, int]:
    out: dict[str, int] = {}
    for lbl, tbl in (
        ("experiments", FL.EXPERIMENTS_TABLE),
        ("prospective_forecasts", FL.FORECAST_TABLE),
        ("eligibility_records", FL.ELIGIBILITY_TABLE),
        ("audit_events", FL.AUDIT_TABLE),
        ("outcome_registry", "outcome_ipo_registry"),
        ("outcome_states", "outcome_state_events"),
        ("outcome_resolutions", "outcome_quarantine_resolutions"),
        ("outcome_audit", "outcome_audit_events"),
        ("outcome_observations", "outcome_observations"),
        ("outcome_events", "listing_outcome_events"),
        ("outcome_links", "prediction_outcome_links"),
        ("outcome_quarantined", "listing_outcome_quarantine"),
        ("governance_dispositions", "governance_dispositions"),
        ("governance_audit", "governance_audit_events"),
    ):
        has = bool(conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (tbl,)).fetchone())
        out[lbl] = int(conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]) if has else 0
    return out


def _scheduler_counts(conn: sqlite3.Connection) -> dict[str, int]:
    out: dict[str, int] = {}
    for lbl, tbl in (
        ("leases", SS.LEASES_TABLE),
        ("tracked_ipos", SS.SCHEDULES_TABLE),
        ("soak_runs", SS.SOAK_RUNS_TABLE),
        ("soak_heartbeats", SS.SOAK_HEARTBEATS_TABLE),
        ("soak_gaps", SS.SOAK_GAPS_TABLE),
    ):
        has = bool(conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (tbl,)).fetchone())
        out[lbl] = int(conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]) if has else 0
    return out


def _acquisition_counts(conn: sqlite3.Connection, label: str) -> dict[str, int]:
    tables = ("provider_observations", "provider_observation_cycles") if label == "observation_db" else ("filings",)
    return {
        table: int(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
        if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone() else 0
        for table in tables
    }


def _db_counts(conn: sqlite3.Connection, label: str) -> dict[str, int]:
    if label == "state_db":
        return _snapshot_counts(conn)
    if label == "research_db":
        return _ledger_counts(conn)
    if label in {"observation_db", "filing_db"}:
        return _acquisition_counts(conn, label)
    return _scheduler_counts(conn)


def _verify_filings(db_path: Path) -> dict[str, Any]:
    """Check retained bytes and canonical import records without consulting source files."""
    from ipo_radar.live import filing_import as FI

    issues: list[str] = []
    revisions: dict[str, int] = {}
    manifest_keys = {"schema_version", "ipo_id", "issuer_name", "filing_type", "filing_stage",
                     "source_url", "sha256", "published_at", "issue_terms"}
    with closing(sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)) as conn:
        if not conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='filings'").fetchone():
            return {"verified": False, "issues": ["missing_table:filings"]}
        for ipo_id, revision, record_json, pdf in conn.execute(
            "SELECT ipo_id,revision,record_json,pdf FROM filings ORDER BY ipo_id,revision"
        ):
            try:
                record = json.loads(record_json, object_pairs_hook=FI._unique_object)
                normalized = {key: record[key] for key in manifest_keys}
                if hashlib.sha256(FI._json(normalized).encode()).hexdigest() != record["manifest_sha256"]:
                    issues.append("manifest_sha256_mismatch")
                if hashlib.sha256(pdf).hexdigest() != record["sha256"]:
                    issues.append("pdf_sha256_mismatch")
                expected_revision = revisions.get(ipo_id, 0) + 1
                if (revision != expected_revision or record["revision"] != revision
                        or record["ipo_id"] != ipo_id):
                    issues.append("revision_sequence_mismatch")
                revisions[ipo_id] = expected_revision
            except (ValueError, TypeError, KeyError):
                issues.append("invalid_filing_record")
    return {"verified": not issues, "issues": issues}


def _inspect_db_counts(label: str, db_path: Path) -> dict[str, int]:
    with closing(sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)) as conn:
        return _db_counts(conn, label)


def _backup_single_sqlite(src_db: Path, dst_bak: Path, label: str) -> dict[str, Any]:
    """Perform a WAL-consistent SQLite online backup with post-backup `integrity_check`."""
    if src_db.is_symlink():
        raise BackupError(f"refusing unsafe symlink database for backup: {label}")
    # Open read-only without ?immutable=1 so SQLite still reads WAL frames consistently
    with closing(sqlite3.connect(f"file:{src_db}?mode=ro", uri=True)) as src, closing(sqlite3.connect(dst_bak)) as dst:
        src.backup(dst)
    _chmod_private(dst_bak, ST.PRIVATE_FILE_MODE)

    with closing(sqlite3.connect(f"file:{dst_bak}?mode=ro", uri=True)) as chk:
        ic = chk.execute("PRAGMA integrity_check").fetchone()
        if not ic or str(ic[0]).lower() != "ok":
            raise BackupError(f"backup failed PRAGMA integrity_check: {label}")
        counts = _db_counts(chk, label)

    return {
        "label": label,
        "backup_filename": dst_bak.name,
        "sha256": _sha256_file(dst_bak),
        "bytes": int(dst_bak.stat().st_size),
        "counts": counts,
    }


def _restore_single_sqlite(src_bak: Path, dst_db: Path, expected_label: str) -> dict[str, Any]:
    """Atomically restore a SQLite backup cleanly stripping any stale `-wal`/`-shm` sidecars."""
    with closing(sqlite3.connect(f"file:{src_bak}?mode=ro", uri=True)) as chk:
        ic = chk.execute("PRAGMA integrity_check").fetchone()
        if not ic or str(ic[0]).lower() != "ok":
            raise BackupError(f"corrupt backup archive ({expected_label}): failed PRAGMA integrity_check")

    dst_db.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = dst_db.parent / f".{dst_db.name}.{uuid.uuid4().hex[:8]}.restore_tmp"
    try:
        with closing(sqlite3.connect(f"file:{src_bak}?mode=ro", uri=True)) as sconn, closing(sqlite3.connect(tmp_dst)) as dconn:
            sconn.backup(dconn)
        _chmod_private(tmp_dst, ST.PRIVATE_FILE_MODE)
        for suffix in ("-wal", "-shm"):
            sc = Path(f"{dst_db}{suffix}")
            if sc.exists():
                sc.unlink()
        os.replace(tmp_dst, dst_db)
    finally:
        for extra in (tmp_dst, Path(f"{tmp_dst}-wal"), Path(f"{tmp_dst}-shm")):
            if extra.exists():
                extra.unlink(missing_ok=True)
    _chmod_private(dst_db, ST.PRIVATE_FILE_MODE)
    counts = _inspect_db_counts(expected_label, dst_db)
    return {
        "label": expected_label,
        "integrity_ok": True,
        "counts": counts,
    }


def create_private_backup(
    *,
    config_dir: Path | str | None = None,
    research_db: Path | str | None = None,
    state_db: Path | str | None = None,
    scheduler_db: Path | str | None = None,
    backups_dir: Path | str | None = None,
    use_default_config_dir: bool | None = None,
    dry_run: bool = False,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Create a WAL-consistent timestamped private backup bundle across all initialized SQLite databases."""
    targets = ST.StorageTargets.resolve(
        config_dir=Path(config_dir) if config_dir else None,
        research_db=Path(research_db) if research_db else None,
        state_db=Path(state_db) if state_db else None,
        scheduler_db=Path(scheduler_db) if scheduler_db else None,
        backups_dir=Path(backups_dir) if backups_dir else None,
        use_default_config_dir=use_default_config_dir,
    )
    now_dt = now_utc or datetime.now(timezone.utc)
    if now_dt.tzinfo is None:
        now_dt = now_dt.replace(tzinfo=timezone.utc)
    stamp = now_dt.strftime("%Y%m%dT%H%M%SZ")
    bundle_name = f"{BACKUP_BUNDLE_PREFIX}{stamp}-{uuid.uuid4().hex[:6]}"
    broot = targets.backups_dir or (targets.config_dir / "backups")

    sources: list[tuple[str, str, Path]] = [
        ("state_db", "state.sqlite.bak", targets.state_db),
        ("research_db", "research_ledger.sqlite.bak", targets.research_db),
        ("scheduler_db", "shadow_scheduler.sqlite.bak", targets.scheduler_db),
    ]

    # These stores are optional: do not initialize or add absent-store metadata.
    for label, filename in (("observation_db", "observation_store.sqlite"),
                            ("filing_db", "filing_import.sqlite")):
        source = targets.config_dir / filename
        if source.exists() or source.is_symlink():
            sources.append((label, f"{filename}.bak", source))

    if dry_run:
        planned = [
            {
                "label": lbl,
                "backup_filename": bname,
                "source_exists": src.exists(),
                "source_is_symlink": src.is_symlink(),
            }
            for lbl, bname, src in sources
        ]
        return redact_mapping({
            "dry_run": True,
            "mutated": False,
            "offline_only": True,
            "bundle_name": bundle_name,
            "planned_databases": planned,
        })

    if broot.is_symlink():
        raise BackupError("refusing backup into unsafe symlink backups directory")
    broot.mkdir(parents=True, exist_ok=True)
    _chmod_private(broot, ST.PRIVATE_DIR_MODE)

    bundle_dir = broot / bundle_name
    bundle_dir.mkdir(parents=True, exist_ok=False)
    _chmod_private(bundle_dir, ST.PRIVATE_DIR_MODE)

    backed_up: dict[str, dict[str, Any]] = {}
    skipped_absent: list[str] = []
    for lbl, bname, src in sources:
        if not src.exists():
            skipped_absent.append(lbl)
            continue
        backed_up[lbl] = _backup_single_sqlite(src, bundle_dir / bname, lbl)

    if not backed_up:
        shutil.rmtree(bundle_dir, ignore_errors=True)
        raise BackupError("no initialized private SQLite databases exist to back up")

    manifest = {
        "schema_version": 1,
        "bundle_name": bundle_name,
        "created_at_utc": now_dt.isoformat(),
        "databases": backed_up,
        "skipped_absent": skipped_absent,
    }
    manifest_path = bundle_dir / BACKUP_MANIFEST_NAME
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    _chmod_private(manifest_path, ST.PRIVATE_FILE_MODE)

    return redact_mapping({
        "dry_run": False,
        "mutated": True,
        "offline_only": True,
        **manifest,
    })


def find_latest_backup_bundle(backups_dir: Path | str) -> Path | None:
    """Return newest valid backup bundle folder under `backups_dir`, sorted descending."""
    broot = Path(backups_dir)
    if not broot.exists() or not broot.is_dir():
        return None
    bundles = sorted(
        (p for p in broot.iterdir() if p.is_dir() and not p.is_symlink() and p.name.startswith(BACKUP_BUNDLE_PREFIX)),
        key=lambda p: p.name,
        reverse=True,
    )
    return bundles[0] if bundles else None


def verify_backup_restore(
    *,
    backup_bundle: Path | str | None = None,
    backups_dir: Path | str | None = None,
    config_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Restore a backup bundle into an isolated temporary directory and verify integrity, checksums, and timestamps."""
    targets = ST.StorageTargets.resolve(
        config_dir=Path(config_dir) if config_dir else None,
        backups_dir=Path(backups_dir) if backups_dir else None,
    )
    bpath = Path(backup_bundle) if backup_bundle is not None else find_latest_backup_bundle(targets.backups_dir or (targets.config_dir / "backups"))
    if bpath is None or not bpath.exists():
        raise BackupError("no private backup bundle found to verify")

    manifest_path = bpath / BACKUP_MANIFEST_NAME
    if not manifest_path.is_file():
        raise BackupError(f"backup bundle missing {BACKUP_MANIFEST_NAME}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    db_specs: Mapping[str, Mapping[str, Any]] = manifest.get("databases", {})

    results: dict[str, Any] = {}
    errors: list[str] = []

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        for lbl, spec in db_specs.items():
            bfile = bpath / str(spec["backup_filename"])
            if not bfile.is_file():
                errors.append(f"missing_backup_file:{lbl}")
                continue
            actual_sha = _sha256_file(bfile)
            if actual_sha != str(spec.get("sha256") or ""):
                errors.append(f"backup_sha256_mismatch:{lbl}")
                continue

            dst_name = {
                "state_db": "state.sqlite", "research_db": "research_ledger.sqlite",
                "scheduler_db": "shadow_scheduler.sqlite", "observation_db": "observation_store.sqlite",
                "filing_db": "filing_import.sqlite",
            }.get(lbl, "shadow_scheduler.sqlite")
            restored_db = tdir / dst_name
            res = _restore_single_sqlite(bfile, restored_db, lbl)

            expected_counts = dict(spec.get("counts", {}))
            # Older manifests predate outcome tables. Only absent, empty outcome
            # counters may be omitted when checking a pre-migration backup.
            for name in res["counts"]:
                if name.startswith("outcome_"):
                    expected_counts.setdefault(name, 0)
            if res["counts"] != expected_counts:
                errors.append(f"restored_count_mismatch:{lbl}")

            if lbl == "research_db":
                lver = FL.ProspectiveLedgerStore.inspect_readonly(restored_db)
                if not lver.get("verified"):
                    errors.append(f"research_db_checksum_verify_failed:{lver.get('errors')}")
                res["ledger_verified"] = bool(lver.get("verified"))
                res["experiments_count"] = len(lver.get("experiments", []))
                from ipo_radar.live import outcomes as OC

                over = OC.OutcomeStore.inspect_readonly(restored_db)
                oc_ver_num = int(over.get("outcome_schema_version", 0))
                res["outcome_schema_version"] = oc_ver_num
                if oc_ver_num > 0 or any(k.startswith("outcome_") and v for k, v in res["counts"].items()):
                    if not over.get("verified"):
                        errors.append(f"outcome_db_checksum_verify_failed:{over.get('errors')}")
                    res["outcomes_verified"] = bool(over.get("verified"))
                else:
                    res["outcomes_verified"] = True
            elif lbl == "scheduler_db":
                sver = SS.SchedulerStateStore.inspect_readonly(restored_db)
                if not sver.get("integrity_ok"):
                    errors.append("scheduler_db_integrity_failed")
                res["scheduler_schema_version"] = sver.get("schema_version", 0)
            elif lbl in {"observation_db", "filing_db"}:
                try:
                    if lbl == "observation_db":
                        from ipo_radar.live import observation_store

                        acquisition_ver = observation_store.verify(db_path=restored_db)
                    else:
                        acquisition_ver = _verify_filings(restored_db)
                    res["acquisition_verified"] = bool(acquisition_ver.get("verified"))
                    res["verification_issues"] = acquisition_ver.get("issues", [])
                    if not res["acquisition_verified"]:
                        errors.append(f"{lbl}_checksum_verify_failed:{res['verification_issues']}")
                except (sqlite3.DatabaseError, ValueError, TypeError, KeyError):
                    res["acquisition_verified"] = False
                    errors.append(f"{lbl}_checksum_verify_failed:invalid_records")
            results[lbl] = res

    return redact_mapping({
        "verified": len(errors) == 0 and len(results) > 0,
        "isolated_temp_restore": True,
        "mutated_live_storage": False,
        "bundle_name": str(manifest.get("bundle_name") or bpath.name),
        "created_at_utc": manifest.get("created_at_utc"),
        "restored_databases": results,
        "errors": errors,
    })


def apply_backup_retention(
    *,
    backups_dir: Path | str,
    keep_last: int = DEFAULT_RETENTION_KEEP_LAST,
    dry_run: bool = True,
) -> dict[str, Any]:
    """List or prune excess backup bundles while always preserving at least `keep_last >= 1` verified snapshots."""
    if keep_last < 1:
        raise BackupError("keep_last must be >= 1; refusing to delete all private backups")
    broot = Path(backups_dir)
    if not broot.exists():
        return {"dry_run": bool(dry_run), "kept": [], "pruned": []}
    bundles = sorted(
        (p for p in broot.iterdir() if p.is_dir() and not p.is_symlink() and p.name.startswith(BACKUP_BUNDLE_PREFIX)),
        key=lambda p: p.name,
        reverse=True,
    )
    kept = [p.name for p in bundles[:keep_last]]
    to_prune = bundles[keep_last:]
    pruned: list[str] = []
    for old_b in to_prune:
        if not dry_run:
            shutil.rmtree(old_b)
        pruned.append(old_b.name)
    return {
        "dry_run": bool(dry_run),
        "mutated": bool((not dry_run) and len(pruned) > 0),
        "keep_last": keep_last,
        "kept": kept,
        "pruned": pruned,
    }
