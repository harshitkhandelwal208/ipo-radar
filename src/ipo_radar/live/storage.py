"""Private storage inspection, safe additive initialization, and POSIX permission repair.

Prepares `~/.config/ipo-radar` private databases (`research_ledger.sqlite`, `state.sqlite`,
`shadow_scheduler.sqlite`), SQLite WAL/SHM sidecars, backups, exports, and cache paths cleanly:
- Read-only inspection performs zero filesystem or database mutations.
- Dry-run init and repair-permissions perform zero mutations.
- Never follows symbolic links or recursively chmods unrelated directories.
- Verifies POSIX UID ownership before applying `0700`/`0600` modes.
- Documents advisory ACL semantics cleanly when running on non-POSIX systems.
"""
from __future__ import annotations

import os
import sqlite3
import stat
import tempfile
from collections.abc import Callable, Mapping
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ipo_radar import config
from ipo_radar.live import forecast_ledger as FL, shadow_scheduler as SS, snapshots
from ipo_radar.redact import redact_diagnostic, redact_mapping

PRIVATE_DIR_MODE = 0o700
PRIVATE_FILE_MODE = 0o600
SQLITE_SIDECAR_SUFFIXES = ("-wal", "-shm", "-journal")


class StorageSafetyError(RuntimeError):
    """Raised when unsafe symlinks, ownership conflicts, or corrupt databases block storage operations."""


@dataclass(frozen=True)
class StorageTargets:
    """Explicitly bounded private storage paths (never traversed outside declared roots)."""

    research_db: Path
    state_db: Path
    scheduler_db: Path
    config_dir: Path | None = None
    backups_dir: Path | None = None
    exports_dir: Path | None = None
    live_cache_dir: Path | None = None
    config_file: Path | None = None

    @classmethod
    def resolve(
        cls,
        *,
        config_dir: Path | None = None,
        research_db: Path | None = None,
        state_db: Path | None = None,
        scheduler_db: Path | None = None,
        backups_dir: Path | None = None,
        exports_dir: Path | None = None,
        live_cache_dir: Path | None = None,
        config_file: Path | None = None,
        use_default_config_dir: bool | None = None,
    ) -> StorageTargets:
        default_dir_requested = (
            use_default_config_dir
            if use_default_config_dir is not None
            else (
                config_dir is not None
                or (research_db is None and state_db is None and scheduler_db is None and config_file is None)
            )
        )
        eff_dir = Path(config_dir) if config_dir is not None else (Path(config.CONFIG_DIR) if default_dir_requested else None)
        eff_rdb = Path(research_db) if research_db is not None else (eff_dir / "research_ledger.sqlite" if config_dir is not None else Path(config.RESEARCH_DB))
        eff_sdb = Path(state_db) if state_db is not None else (eff_dir / "state.sqlite" if config_dir is not None else Path(config.STATE_DB))
        eff_sch = Path(scheduler_db) if scheduler_db is not None else (eff_dir / "shadow_scheduler.sqlite" if config_dir is not None else Path(config.SCHEDULER_DB))
        eff_bak = Path(backups_dir) if backups_dir is not None else (eff_dir / "backups" if eff_dir is not None else None)
        eff_exp = Path(exports_dir) if exports_dir is not None else (eff_dir / "exports" if eff_dir is not None else None)
        eff_cache = (
            Path(live_cache_dir)
            if live_cache_dir is not None
            else (eff_dir / "live-cache" if config_dir is not None else (Path(config.LIVE_CACHE) if default_dir_requested else None))
        )
        eff_cfg = Path(config_file) if config_file is not None else (eff_dir / "alerts.toml" if config_dir is not None else (Path(config.CONFIG_FILE) if default_dir_requested else None))
        return cls(
            research_db=eff_rdb,
            state_db=eff_sdb,
            scheduler_db=eff_sch,
            config_dir=eff_dir,
            backups_dir=eff_bak,
            exports_dir=eff_exp,
            live_cache_dir=eff_cache,
            config_file=eff_cfg,
        )


def _is_posix(platform_name: str | None = None) -> bool:
    return (platform_name if platform_name is not None else os.name) == "posix"


def _stat_path_entry(
    label: str,
    path: Path,
    *,
    expected_mode: int,
    expect_dir: bool,
    posix_enabled: bool,
    uid: int | None,
) -> dict[str, Any]:
    try:
        st = os.lstat(path)
        exists = True
        is_symlink = stat.S_ISLNK(st.st_mode)
    except FileNotFoundError:
        return {
            "label": label,
            "name": path.name,
            "exists": False,
            "is_symlink": False,
            "kind_ok": True,
            "owner_ok": True,
            "mode": None,
            "expected_mode": oct(expected_mode),
            "compliant": True,
            "needs_repair": False,
            "reason": None,
        }
    except OSError as exc:
        return {
            "label": label,
            "name": path.name,
            "exists": False,
            "is_symlink": False,
            "kind_ok": False,
            "owner_ok": False,
            "mode": None,
            "expected_mode": oct(expected_mode),
            "compliant": False,
            "needs_repair": False,
            "reason": redact_diagnostic(f"stat_failed:{type(exc).__name__}"),
        }

    if is_symlink:
        return {
            "label": label,
            "name": path.name,
            "exists": True,
            "is_symlink": True,
            "kind_ok": False,
            "owner_ok": (st.st_uid == uid) if (posix_enabled and uid is not None) else True,
            "mode": oct(stat.S_IMODE(st.st_mode)) if posix_enabled else None,
            "expected_mode": oct(expected_mode),
            "compliant": False,
            "needs_repair": False,
            "reason": "unsafe_symlink_refused",
        }

    kind_ok = stat.S_ISDIR(st.st_mode) if expect_dir else stat.S_ISREG(st.st_mode)
    if not posix_enabled:
        return {
            "label": label,
            "name": path.name,
            "exists": True,
            "is_symlink": False,
            "kind_ok": kind_ok,
            "owner_ok": True,
            "mode": None,
            "expected_mode": oct(expected_mode),
            "compliant": kind_ok,
            "needs_repair": False,
            "reason": None if kind_ok else ("expected_directory" if expect_dir else "expected_regular_file"),
        }

    mode = stat.S_IMODE(st.st_mode)
    owner_ok = True if uid is None else (st.st_uid == uid)
    mode_ok = (mode & 0o077) == 0 and ((not expect_dir) or (mode == expected_mode))
    if expect_dir:
        mode_ok = mode == expected_mode
    else:
        mode_ok = (mode & 0o077) == 0 and (mode & 0o111) == 0
    compliant = bool(kind_ok and owner_ok and mode_ok)
    reason = None
    if not kind_ok:
        reason = "expected_directory" if expect_dir else "expected_regular_file"
    elif not owner_ok:
        reason = f"ownership_mismatch:uid={st.st_uid}"
    elif not mode_ok:
        reason = f"mode={oct(mode)}!=expected={oct(expected_mode)}"

    return {
        "label": label,
        "name": path.name,
        "exists": exists,
        "is_symlink": False,
        "kind_ok": kind_ok,
        "owner_ok": owner_ok,
        "mode": oct(mode),
        "expected_mode": oct(expected_mode),
        "compliant": compliant,
        "needs_repair": bool(kind_ok and owner_ok and not mode_ok),
        "reason": reason,
    }


def _check_parent_chain_safe(path: Path, managed_roots: set[Path]) -> str | None:
    """Refuse if target itself or any managed directory ancestor is a symbolic link."""
    if path.is_symlink():
        return f"unsafe_symlink:{path.name}"
    for anc in path.parents:
        if anc in managed_roots and anc.is_symlink():
            return f"unsafe_symlink_parent:{anc.name}"
    return None


def _inspect_snapshot_readonly(sdb: Path) -> dict[str, Any]:
    if not sdb.exists() or sdb.is_symlink():
        return {"exists": False, "integrity_ok": False, "schema_version": 0, "snapshot_count": 0}
    from ipo_radar.live import outcomes as OC

    try:
        _, conn = OC._open_readonly_conn(sdb)
        if conn is None:
            return {"exists": False, "integrity_ok": False, "schema_version": 0, "snapshot_count": 0}
        with closing(conn):
            ic = conn.execute("PRAGMA integrity_check").fetchone()
            integrity_ok = bool(ic and str(ic[0]).lower() == "ok")
            ver = snapshots._current_version(conn)
            has_tbl = snapshots._table_exists(conn, snapshots.TABLE)
            cnt = int(conn.execute(f"SELECT COUNT(*) FROM {snapshots.TABLE}").fetchone()[0]) if has_tbl else 0
            return {
                "exists": True,
                "integrity_ok": integrity_ok,
                "schema_version": ver,
                "snapshot_count": cnt,
            }
    except (sqlite3.Error, OC.OutcomeError) as exc:
        return {
            "exists": True,
            "integrity_ok": False,
            "schema_version": 0,
            "snapshot_count": 0,
            "error": redact_diagnostic(f"{type(exc).__name__}: {exc}"),
        }


def inspect_storage(
    *,
    config_dir: Path | None = None,
    research_db: Path | None = None,
    state_db: Path | None = None,
    scheduler_db: Path | None = None,
    backups_dir: Path | None = None,
    exports_dir: Path | None = None,
    live_cache_dir: Path | None = None,
    config_file: Path | None = None,
    use_default_config_dir: bool | None = None,
    _platform_name: str | None = None,
    _getuid: Callable[[], int] | None = None,
) -> dict[str, Any]:
    """Read-only inspection of private storage paths, permissions, sidecars, and SQLite health."""
    posix_enabled = _is_posix(_platform_name)
    uid = (_getuid or os.getuid)() if (posix_enabled and (_getuid is not None or hasattr(os, "getuid"))) else None

    targets = StorageTargets.resolve(
        config_dir=config_dir,
        research_db=research_db,
        state_db=state_db,
        scheduler_db=scheduler_db,
        backups_dir=backups_dir,
        exports_dir=exports_dir,
        live_cache_dir=live_cache_dir,
        config_file=config_file,
        use_default_config_dir=use_default_config_dir,
    )

    dir_specs: list[tuple[str, Path]] = []
    for lbl, dp in (
        ("config_dir", targets.config_dir),
        ("backups_dir", targets.backups_dir),
        ("exports_dir", targets.exports_dir),
        ("live_cache_dir", targets.live_cache_dir),
    ):
        if dp is not None:
            dir_specs.append((lbl, dp))

    directories = [
        _stat_path_entry(lbl, dp, expected_mode=PRIVATE_DIR_MODE, expect_dir=True, posix_enabled=posix_enabled, uid=uid)
        for lbl, dp in dir_specs
    ]

    db_entries: list[dict[str, Any]] = []
    sidecars: list[dict[str, Any]] = []
    for lbl, dbp in (
        ("research_db", targets.research_db),
        ("state_db", targets.state_db),
        ("scheduler_db", targets.scheduler_db),
    ):
        entry = _stat_path_entry(
            lbl, dbp, expected_mode=PRIVATE_FILE_MODE, expect_dir=False, posix_enabled=posix_enabled, uid=uid
        )
        if entry["exists"] and not entry["is_symlink"]:
            if lbl == "research_db":
                ro = FL.ProspectiveLedgerStore.inspect_readonly(dbp)
                entry.update({
                    "integrity_ok": bool(ro.get("sqlite_integrity_ok") and ro.get("verified")),
                    "schema_version": ro.get("schema_version", 0),
                    "counts": ro.get("counts", {}),
                    "errors": ro.get("errors", []),
                })
            elif lbl == "state_db":
                ro = _inspect_snapshot_readonly(dbp)
                entry.update({
                    "integrity_ok": ro.get("integrity_ok", False),
                    "schema_version": ro.get("schema_version", 0),
                    "counts": {"snapshots": ro.get("snapshot_count", 0)},
                    "errors": [ro["error"]] if ro.get("error") else [],
                })
            else:
                ro = SS.SchedulerStateStore.inspect_readonly(dbp)
                entry.update({
                    "integrity_ok": bool(ro.get("integrity_ok", False)),
                    "schema_version": ro.get("schema_version", 0),
                    "counts": {"tracked_ipos": ro.get("tracked_ipos", 0)},
                    "errors": ro.get("errors", []),
                })
        else:
            entry.update({"integrity_ok": False, "schema_version": 0, "counts": {}, "errors": []})
        db_entries.append(entry)

        for suf in SQLITE_SIDECAR_SUFFIXES:
            sc_path = Path(f"{dbp}{suf}")
            sc_entry = _stat_path_entry(
                f"{lbl}{suf}",
                sc_path,
                expected_mode=PRIVATE_FILE_MODE,
                expect_dir=False,
                posix_enabled=posix_enabled,
                uid=uid,
            )
            if sc_entry["exists"]:
                sidecars.append(sc_entry)

    extra_files: list[dict[str, Any]] = []
    if targets.config_file is not None:
        cfg_entry = _stat_path_entry(
            "config_file",
            targets.config_file,
            expected_mode=PRIVATE_FILE_MODE,
            expect_dir=False,
            posix_enabled=posix_enabled,
            uid=uid,
        )
        if cfg_entry["exists"]:
            extra_files.append(cfg_entry)

    # Single-level bounded inspection inside explicit backups_dir / exports_dir / live_cache_dir (never recursive!)
    for dlabel, dpath in (
        ("backup_file", targets.backups_dir),
        ("export_file", targets.exports_dir),
        ("cache_file", targets.live_cache_dir),
    ):
        if dpath is None or not dpath.exists() or dpath.is_symlink() or not dpath.is_dir():
            continue
        for child in sorted(dpath.iterdir(), key=lambda p: p.name):
            if child.is_dir() and not child.is_symlink():
                continue
            extra_files.append(
                _stat_path_entry(
                    f"{dlabel}:{child.name}",
                    child,
                    expected_mode=PRIVATE_FILE_MODE,
                    expect_dir=False,
                    posix_enabled=posix_enabled,
                    uid=uid,
                )
            )

    all_items = [*directories, *db_entries, *sidecars, *extra_files]
    symlinks_safe = not any(it["is_symlink"] for it in all_items)
    ownership_ok = all(it["owner_ok"] for it in all_items if it["exists"])
    permissions_ok = all(it["compliant"] for it in all_items if it["exists"])

    issues: list[str] = []
    repair_plan: list[dict[str, str]] = []
    for it in all_items:
        if it["exists"] and it["reason"]:
            issues.append(f"{it['label']}:{it['reason']}")
        if it["exists"] and it["needs_repair"]:
            repair_plan.append({
                "label": it["label"],
                "from_mode": str(it["mode"]),
                "to_mode": str(it["expected_mode"]),
            })

    rdb_entry = next(d for d in db_entries if d["label"] == "research_db")
    sch_entry = next(d for d in db_entries if d["label"] == "scheduler_db")
    storage_initialized = bool(rdb_entry["exists"] and rdb_entry["integrity_ok"])

    return redact_mapping({
        "offline_only": True,
        "read_only": True,
        "network_calls": 0,
        "platform": "posix" if posix_enabled else "non_posix_advisory",
        "posix_permissions_supported": posix_enabled,
        "platform_note": (
            "POSIX 0700 (private dirs) and 0600 (private SQLite DBs, sidecars, backups, exports) enforced."
            if posix_enabled
            else "Non-POSIX platform detected (`non_posix_acl_verification_required`): POSIX chmod bits do not govern Windows ACLs; ensure the user config directory restricts access to the current account."
        ),
        "storage_initialized": storage_initialized,
        "symlinks_safe": symlinks_safe,
        "ownership_ok": ownership_ok,
        "permissions_ok": permissions_ok,
        "issues": issues,
        "repair_actions_needed": repair_plan,
        "directories": directories,
        "databases": db_entries,
        "sidecars": sidecars,
        "private_files": extra_files,
        "scheduler_db_initialized": bool(sch_entry["exists"] and sch_entry["integrity_ok"]),
    })


def _collect_repair_targets(
    targets: StorageTargets,
) -> tuple[list[tuple[str, Path]], list[tuple[str, Path]]]:
    """Return `(dir_targets_0700, file_targets_0600)` covering strictly explicit private paths (non-recursive)."""
    dirs: list[tuple[str, Path]] = []
    files: list[tuple[str, Path]] = []

    for lbl, dp in (
        ("config_dir", targets.config_dir),
        ("backups_dir", targets.backups_dir),
        ("exports_dir", targets.exports_dir),
        ("live_cache_dir", targets.live_cache_dir),
    ):
        if dp is not None and (dp.exists() or dp.is_symlink()):
            dirs.append((lbl, dp))

    for lbl, dbp in (
        ("research_db", targets.research_db),
        ("state_db", targets.state_db),
        ("scheduler_db", targets.scheduler_db),
    ):
        if dbp.exists() or dbp.is_symlink():
            files.append((lbl, dbp))
        for suf in SQLITE_SIDECAR_SUFFIXES:
            sc = Path(f"{dbp}{suf}")
            if sc.exists() or sc.is_symlink():
                files.append((f"{lbl}{suf}", sc))

    if targets.config_file is not None and (targets.config_file.exists() or targets.config_file.is_symlink()):
        files.append(("config_file", targets.config_file))

    for dlabel, dpath in (
        ("backup_file", targets.backups_dir),
        ("export_file", targets.exports_dir),
        ("cache_file", targets.live_cache_dir),
    ):
        if dpath is not None and dpath.exists() and not dpath.is_symlink() and dpath.is_dir():
            for child in sorted(dpath.iterdir(), key=lambda p: p.name):
                if child.is_dir() and not child.is_symlink():
                    continue
                files.append((f"{dlabel}:{child.name}", child))

    return dirs, files


def repair_permissions(
    *,
    dry_run: bool = False,
    config_dir: Path | None = None,
    research_db: Path | None = None,
    state_db: Path | None = None,
    scheduler_db: Path | None = None,
    backups_dir: Path | None = None,
    exports_dir: Path | None = None,
    live_cache_dir: Path | None = None,
    config_file: Path | None = None,
    use_default_config_dir: bool | None = None,
    _platform_name: str | None = None,
    _getuid: Callable[[], int] | None = None,
) -> dict[str, Any]:
    """Repair POSIX `0700` / `0600` modes on explicit private storage items (refusing symlinks & foreign UIDs)."""
    posix_enabled = _is_posix(_platform_name)
    uid = (_getuid or os.getuid)() if (posix_enabled and (_getuid is not None or hasattr(os, "getuid"))) else None

    targets = StorageTargets.resolve(
        config_dir=config_dir,
        research_db=research_db,
        state_db=state_db,
        scheduler_db=scheduler_db,
        backups_dir=backups_dir,
        exports_dir=exports_dir,
        live_cache_dir=live_cache_dir,
        config_file=config_file,
        use_default_config_dir=use_default_config_dir,
    )

    before = inspect_storage(
        config_dir=targets.config_dir,
        research_db=targets.research_db,
        state_db=targets.state_db,
        scheduler_db=targets.scheduler_db,
        backups_dir=targets.backups_dir,
        exports_dir=targets.exports_dir,
        live_cache_dir=targets.live_cache_dir,
        config_file=targets.config_file,
        use_default_config_dir=False,
        _platform_name=_platform_name,
        _getuid=_getuid,
    )

    if not before["symlinks_safe"]:
        raise StorageSafetyError(f"refusing permission repair due to unsafe symlink(s): {before['issues']}")
    if not before["ownership_ok"]:
        raise StorageSafetyError(f"refusing permission repair due to ownership conflict: {before['issues']}")

    if not posix_enabled:
        return redact_mapping({
            "dry_run": bool(dry_run),
            "mutated": False,
            "platform": "non_posix_advisory",
            "posix_permissions_supported": False,
            "advisory": "non_posix_acl_verification_required",
            "changes": [],
            "before": before,
            "after": before,
        })

    dir_targets, file_targets = _collect_repair_targets(targets)
    managed_roots = {p for _, p in dir_targets}
    planned_changes: list[dict[str, Any]] = []
    applied_changes: list[dict[str, Any]] = []

    work_items = [
        *((lbl, p, PRIVATE_DIR_MODE, True) for lbl, p in dir_targets),
        *((lbl, p, PRIVATE_FILE_MODE, False) for lbl, p in file_targets),
    ]
    for lbl, p, desired, expect_dir in work_items:
        anc_err = _check_parent_chain_safe(p, managed_roots)
        if anc_err is not None:
            raise StorageSafetyError(anc_err)
        try:
            st = os.lstat(p)
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(st.st_mode):
            raise StorageSafetyError(f"unsafe_symlink:{lbl}")
        if uid is not None and st.st_uid != uid:
            raise StorageSafetyError(f"ownership_mismatch:{lbl}:uid={st.st_uid}!=uid={uid}")
        if expect_dir and not stat.S_ISDIR(st.st_mode):
            raise StorageSafetyError(f"expected_directory:{lbl}")
        if not expect_dir and not stat.S_ISREG(st.st_mode):
            raise StorageSafetyError(f"expected_regular_file:{lbl}")
        cur_mode = stat.S_IMODE(st.st_mode)
        needs_change = (cur_mode != desired) if expect_dir else ((cur_mode & 0o077) != 0 or (cur_mode & 0o111) != 0 or cur_mode != desired)
        if needs_change:
            rec = {"label": lbl, "from_mode": oct(cur_mode), "to_mode": oct(desired)}
            planned_changes.append(rec)
            if not dry_run:
                try:
                    os.chmod(p, desired)
                except FileNotFoundError:
                    continue
                applied_changes.append(rec)

    after = before if dry_run else inspect_storage(
        config_dir=targets.config_dir,
        research_db=targets.research_db,
        state_db=targets.state_db,
        scheduler_db=targets.scheduler_db,
        backups_dir=targets.backups_dir,
        exports_dir=targets.exports_dir,
        live_cache_dir=targets.live_cache_dir,
        config_file=targets.config_file,
        use_default_config_dir=False,
        _platform_name=_platform_name,
        _getuid=_getuid,
    )

    return redact_mapping({
        "dry_run": bool(dry_run),
        "mutated": bool((not dry_run) and len(applied_changes) > 0),
        "platform": "posix",
        "posix_permissions_supported": True,
        "planned_changes": planned_changes,
        "changes": applied_changes if not dry_run else planned_changes,
        "before": before,
        "after": after,
    })


def init_storage(
    *,
    dry_run: bool = False,
    include_state_db: bool = True,
    verify_backup_restore: bool = True,
    config_dir: Path | None = None,
    research_db: Path | None = None,
    state_db: Path | None = None,
    scheduler_db: Path | None = None,
    backups_dir: Path | None = None,
    exports_dir: Path | None = None,
    live_cache_dir: Path | None = None,
    config_file: Path | None = None,
    use_default_config_dir: bool | None = None,
    _platform_name: str | None = None,
    _getuid: Callable[[], int] | None = None,
) -> dict[str, Any]:
    """Initialize missing private research storage safely via additive migrations without overwrites."""
    posix_enabled = _is_posix(_platform_name)
    targets = StorageTargets.resolve(
        config_dir=config_dir,
        research_db=research_db,
        state_db=state_db,
        scheduler_db=scheduler_db,
        backups_dir=backups_dir,
        exports_dir=exports_dir,
        live_cache_dir=live_cache_dir,
        config_file=config_file,
        use_default_config_dir=use_default_config_dir,
    )

    before = inspect_storage(
        config_dir=targets.config_dir,
        research_db=targets.research_db,
        state_db=targets.state_db,
        scheduler_db=targets.scheduler_db,
        backups_dir=targets.backups_dir,
        exports_dir=targets.exports_dir,
        live_cache_dir=targets.live_cache_dir,
        config_file=targets.config_file,
        use_default_config_dir=False,
        _platform_name=_platform_name,
        _getuid=_getuid,
    )

    if not before["symlinks_safe"]:
        raise StorageSafetyError(f"refusing storage init due to unsafe symlink(s): {before['issues']}")
    if not before["ownership_ok"]:
        raise StorageSafetyError(f"refusing storage init due to ownership conflict: {before['issues']}")

    # Never overwrite or silently touch existing corrupt/non-SQLite files
    before_dbs = {d["label"]: d for d in before["databases"]}
    for lbl, dinfo in before_dbs.items():
        if dinfo["exists"] and not dinfo["integrity_ok"]:
            raise StorageSafetyError(f"refusing to overwrite or migrate existing non-intact database {lbl}")

    managed_dirs = [
        (lbl, dp)
        for lbl, dp in (
            ("config_dir", targets.config_dir),
            ("backups_dir", targets.backups_dir),
            ("exports_dir", targets.exports_dir),
            ("live_cache_dir", targets.live_cache_dir),
        )
        if dp is not None
    ]
    managed_roots = {dp for _, dp in managed_dirs}

    planned_dirs = [lbl for lbl, dp in managed_dirs if not dp.exists()]
    for _, dp in managed_dirs:
        err = _check_parent_chain_safe(dp, managed_roots)
        if err is not None:
            raise StorageSafetyError(err)

    db_plan: list[dict[str, str]] = []
    rdb_info = before_dbs["research_db"]
    if not rdb_info["exists"]:
        db_plan.append({"label": "research_db", "action": "create_and_migrate_v2"})
    elif rdb_info["schema_version"] < FL.SCHEMA_VERSION:
        db_plan.append({"label": "research_db", "action": f"additive_migrate_v{rdb_info['schema_version']}_to_v{FL.SCHEMA_VERSION}"})
    else:
        db_plan.append({"label": "research_db", "action": "preserve_existing"})

    sch_info = before_dbs["scheduler_db"]
    if not sch_info["exists"]:
        db_plan.append({"label": "scheduler_db", "action": "create_and_migrate_v1"})
    else:
        db_plan.append({"label": "scheduler_db", "action": "preserve_existing"})

    sdb_info = before_dbs["state_db"]
    if include_state_db:
        if not sdb_info["exists"]:
            db_plan.append({"label": "state_db", "action": "create_and_migrate_v2"})
        elif sdb_info["schema_version"] < snapshots.SCHEMA_VERSION:
            db_plan.append({"label": "state_db", "action": f"additive_migrate_v{sdb_info['schema_version']}_to_v{snapshots.SCHEMA_VERSION}"})
        else:
            db_plan.append({"label": "state_db", "action": "preserve_existing"})

    if dry_run:
        return redact_mapping({
            "dry_run": True,
            "mutated": False,
            "offline_only": True,
            "network_calls": 0,
            "planned_directories": planned_dirs,
            "planned_databases": db_plan,
            "backup_restore_verified": None,
            "before": before,
            "after": before,
        })

    # Execute safe initialization & additive migrations
    for _, dp in managed_dirs:
        err = _check_parent_chain_safe(dp, managed_roots)
        if err is not None:
            raise StorageSafetyError(err)
        if not dp.exists():
            dp.mkdir(parents=True, exist_ok=True)
            if posix_enabled:
                os.chmod(dp, PRIVATE_DIR_MODE)

    for lbl, dbp in (
        ("research_db", targets.research_db),
        ("state_db", targets.state_db),
        ("scheduler_db", targets.scheduler_db),
    ):
        err = _check_parent_chain_safe(dbp, managed_roots)
        if err is not None:
            raise StorageSafetyError(err)
        if dbp.parent != targets.config_dir and not dbp.parent.exists():
            dbp.parent.mkdir(parents=True, exist_ok=True)

    was_new_rdb = not targets.research_db.exists()
    was_new_sch = not targets.scheduler_db.exists()
    was_new_sdb = not targets.state_db.exists()

    FL.migrate_ledger(targets.research_db)
    SS.SchedulerStateStore(targets.scheduler_db)
    if include_state_db and (
        not sdb_info["exists"] or int(sdb_info.get("schema_version") or 0) < snapshots.SCHEMA_VERSION
    ):
        snapshots.migrate(targets.state_db)

    # Set 0o600 cleanly on newly created DB files & existing sidecars
    if posix_enabled:
        for was_new, dbp in (
            (was_new_rdb, targets.research_db),
            (was_new_sch, targets.scheduler_db),
            (include_state_db and was_new_sdb, targets.state_db),
        ):
            if was_new and dbp.exists() and not dbp.is_symlink():
                os.chmod(dbp, PRIVATE_FILE_MODE)
                for suf in SQLITE_SIDECAR_SUFFIXES:
                    sc = Path(f"{dbp}{suf}")
                    if sc.exists() and not sc.is_symlink():
                        os.chmod(sc, PRIVATE_FILE_MODE)

    after = inspect_storage(
        config_dir=targets.config_dir,
        research_db=targets.research_db,
        state_db=targets.state_db,
        scheduler_db=targets.scheduler_db,
        backups_dir=targets.backups_dir,
        exports_dir=targets.exports_dir,
        live_cache_dir=targets.live_cache_dir,
        config_file=targets.config_file,
        use_default_config_dir=False,
        _platform_name=_platform_name,
        _getuid=_getuid,
    )
    after_dbs = {d["label"]: d for d in after["databases"]}

    # Verify record preservation & SQLite integrity
    if not after_dbs["research_db"]["integrity_ok"] or not after_dbs["scheduler_db"]["integrity_ok"]:
        raise StorageSafetyError("post-initialization SQLite integrity verification failed")
    if before_dbs["state_db"]["exists"]:
        b_snaps = int(before_dbs["state_db"].get("counts", {}).get("snapshots", 0))
        a_snaps = int(after_dbs["state_db"].get("counts", {}).get("snapshots", 0))
        if a_snaps < b_snaps:
            raise StorageSafetyError("snapshot record count decreased across additive storage init")
    if before_dbs["research_db"]["exists"]:
        b_exp = int(before_dbs["research_db"].get("counts", {}).get("experiments", 0))
        a_exp = int(after_dbs["research_db"].get("counts", {}).get("experiments", 0))
        b_fc = int(before_dbs["research_db"].get("counts", {}).get("prospective_forecasts", 0))
        a_fc = int(after_dbs["research_db"].get("counts", {}).get("prospective_forecasts", 0))
        if a_exp < b_exp or a_fc < b_fc:
            raise StorageSafetyError("research record count decreased across additive storage init")

    backup_restore_ok: bool | None = None
    if verify_backup_restore:
        with tempfile.TemporaryDirectory() as td:
            bak_dir = Path(td) / "verify_baks"
            restore_db = Path(td) / "restored.sqlite"
            bak_meta = FL.ProspectiveLedgerStore(targets.research_db).backup_database(bak_dir)
            bak_path = bak_dir / bak_meta["backup_file"]
            restored = FL.ProspectiveLedgerStore.restore_database(bak_path, restore_db)
            backup_restore_ok = bool(restored.get("verified"))
            if not backup_restore_ok:
                raise StorageSafetyError("post-initialization ledger backup/restore verification failed")

    return redact_mapping({
        "dry_run": False,
        "mutated": True,
        "offline_only": True,
        "network_calls": 0,
        "planned_directories": planned_dirs,
        "planned_databases": db_plan,
        "backup_restore_verified": backup_restore_ok,
        "before": before,
        "after": after,
    })
