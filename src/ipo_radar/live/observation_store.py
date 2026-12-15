"""Independent append-only raw observations. Never feeds frozen forecast/snapshot stores.

Only explicit writes initialize this private database. Inspection uses read-only SQLite
snapshots, never migrates, and never creates a missing file or WAL sidecar.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sqlite3
import uuid
from contextlib import closing
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence
from zoneinfo import ZoneInfo

from ipo_radar import config

SCHEMA_VERSION = 1
TABLE = "provider_observations"
COVERAGE_TABLE = "provider_observation_cycles"
MODE = "MODE_C_OBSERVATION_ONLY"
IST = ZoneInfo("Asia/Kolkata")


def default_db_path() -> Path:
    return config.CONFIG_DIR / "observation_store.sqlite"


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _serializable(value: Any) -> Any:
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Mapping):
        return {str(k): _serializable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_serializable(v) for v in value]
    return value


def _request_hash(value: Any) -> str:
    # Nonfinite source numbers must reach rejection coverage, not break the cycle.
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    ensure_ascii=False, allow_nan=True).encode()).hexdigest()


def _hash(value: Any) -> str:
    return hashlib.sha256(_json(value).encode()).hexdigest()


def _utc(value: datetime | str, name: str = "timestamp") -> str:
    stamp = datetime.fromisoformat(value.replace("Z", "+00:00")) if isinstance(value, str) else value
    if not isinstance(stamp, datetime) or stamp.tzinfo is None:
        raise ValueError(f"{name} must be timezone-aware")
    return stamp.astimezone(timezone.utc).isoformat(timespec="microseconds")


def _safe_path(path: Path) -> None:
    for item in (path, *path.parents):
        if item.is_symlink():
            raise ValueError("observation storage refuses symlink paths")
    if path.exists() and hasattr(os, "getuid") and path.stat().st_uid != os.getuid():
        raise ValueError("observation storage ownership mismatch")


def _connect(path: Path) -> sqlite3.Connection:
    _safe_path(path)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if not path.exists():
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        os.close(fd)
    conn = sqlite3.connect(path, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    # DELETE journaling avoids leaving writable sidecars after a completed cycle.
    return conn


def _schema(conn: sqlite3.Connection) -> None:
    conn.execute(f"""CREATE TABLE IF NOT EXISTS {COVERAGE_TABLE} (
        provider TEXT NOT NULL, fetch_id TEXT NOT NULL, observed_at_utc TEXT NOT NULL,
        record_json TEXT NOT NULL, checksum TEXT NOT NULL, PRIMARY KEY(provider, fetch_id))""")
    conn.execute(f"""CREATE TABLE IF NOT EXISTS {TABLE} (
        fingerprint TEXT PRIMARY KEY, provider TEXT NOT NULL, ipo_id TEXT NOT NULL,
        category TEXT NOT NULL, semantic_scope TEXT NOT NULL, source_time TEXT NOT NULL,
        observed_at_utc TEXT NOT NULL, value REAL NOT NULL, record_json TEXT NOT NULL,
        checksum TEXT NOT NULL)""")
    conn.execute(f"CREATE INDEX IF NOT EXISTS observation_asof ON {TABLE}(observed_at_utc,provider,ipo_id)")
    conn.execute(f"CREATE INDEX IF NOT EXISTS observation_source ON {TABLE}(provider,ipo_id,category,semantic_scope,source_time)")
    for table in (TABLE, COVERAGE_TABLE):
        for action in ("UPDATE", "DELETE"):
            conn.execute(f"CREATE TRIGGER IF NOT EXISTS {table}_no_{action.lower()} BEFORE {action} ON {table} "
                         "BEGIN SELECT RAISE(ABORT, 'immutable observation ledger'); END")


def _open_ro(path: Path) -> sqlite3.Connection | None:
    _safe_path(path)
    if not path.exists():
        return None
    # Reuse the established WAL-aware immutable inspection primitive.
    from ipo_radar.live.outcomes import _open_readonly_conn
    _, conn = _open_readonly_conn(path)
    if conn is not None:
        conn.row_factory = sqlite3.Row
    return conn


def _records(conn: sqlite3.Connection, table: str, *, provider: str | None = None,
             ipo_id: str | None = None, as_of: datetime | None = None) -> list[dict[str, Any]]:
    if not conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone():
        return []
    clauses, params = [], []
    for key, value in (("provider", provider), ("ipo_id", ipo_id)):
        if value is not None:
            clauses.append(f"{key}=?")
            params.append(value)
    if as_of is not None:
        clauses.append("observed_at_utc<=?")
        params.append(_utc(as_of))
    where = " WHERE " + " AND ".join(clauses) if clauses else ""
    return [json.loads(r[0]) for r in conn.execute(
        f"SELECT record_json FROM {table}{where} ORDER BY observed_at_utc,rowid", params)]


def _date_filter(rows: list[dict[str, Any]], start_date: date | str | None,
                 end_date: date | str | None) -> list[dict[str, Any]]:
    start = date.fromisoformat(str(start_date)).isoformat() if start_date is not None else None
    end = date.fromisoformat(str(end_date)).isoformat() if end_date is not None else None
    if start and end and start > end:
        raise ValueError("start_date must not exceed end_date")
    return [r for r in rows if (start is None or r["session_date_ist"] >= start)
            and (end is None or r["session_date_ist"] <= end)]


def history(*, db_path: Path | None = None, ipo_id: str | None = None,
            provider: str | None = None, as_of: datetime | None = None,
            start_date: date | str | None = None, end_date: date | str | None = None) -> list[dict[str, Any]]:
    conn = _open_ro(Path(db_path or default_db_path()))
    if conn is None:
        return []
    with closing(conn):
        return _date_filter(_records(conn, TABLE, provider=provider, ipo_id=ipo_id, as_of=as_of), start_date, end_date)


def coverage(*, db_path: Path | None = None, provider: str | None = None,
             as_of: datetime | None = None, start_date: date | str | None = None,
             end_date: date | str | None = None) -> list[dict[str, Any]]:
    conn = _open_ro(Path(db_path or default_db_path()))
    if conn is None:
        return []
    with closing(conn):
        return _date_filter(_records(conn, COVERAGE_TABLE, provider=provider, as_of=as_of), start_date, end_date)


def record_provider_cycle(*, provider: str, fetch_id: str, observed_at: datetime,
                          rows: Sequence[Mapping[str, Any]], provider_state: str = "HEALTHY",
                          failure_reason: str = "", db_path: Path | None = None,
                          session_date: date | None = None,
                          coverage_details: Mapping[str, Any] | None = None,
                          semantic_scope: str | None = None) -> dict[str, Any]:
    """Atomically append valid readings and coverage for one independent provider fetch.

    Exact source observations deduplicate across fetches. Conflicting retry IDs raise,
    never overwrite. Unknown, nonfinite, untimestamped or future readings are rejected.
    Revisions and late arrivals append and retain their first availability timestamp.
    """
    if not provider.strip() or not fetch_id.strip():
        raise ValueError("provider and fetch_id are required")
    observed = _utc(observed_at, "observed_at")
    session = (session_date or observed_at.astimezone(IST).date()).isoformat()
    # Stable input checksum detects changed retry payloads before any mutation.
    serializable = [_serializable(dict(row)) for row in rows]
    # Local BSE file replay uses its immutable byte identity, not a new receipt
    # clock. The transaction below still verifies all normalized content/scopes.
    file_hash = (coverage_details or {}).get("source_file_sha256")
    local_bse_replay = (provider == "bse" and
                        (coverage_details or {}).get("acquisition_mode") == "local_import" and
                        isinstance(file_hash, str) and len(file_hash) == 64 and
                        fetch_id == "local_import:" + file_hash)
    request_observed = None if local_bse_replay else observed
    request_hash = _request_hash({"rows": serializable, "provider_state": provider_state,
                          "failure_reason": failure_reason, "observed_at": request_observed,
                          "session_date": session, "semantic_scope": semantic_scope,
                          "coverage_details": dict(coverage_details or {})})
    path = Path(db_path or default_db_path())
    with closing(_connect(path)) as conn:
        conn.execute("BEGIN IMMEDIATE")
        try:
            _schema(conn)
            previous = conn.execute(f"SELECT record_json FROM {COVERAGE_TABLE} WHERE provider=? AND fetch_id=?", (provider, fetch_id)).fetchone()
            if previous:
                cycle = json.loads(previous[0])
                if cycle["request_checksum"] != request_hash:
                    raise ValueError("conflicting immutable provider fetch_id")
                conn.rollback()
                return {"inserted_rows": 0, "deduplicated": True, "coverage": cycle}
            if local_bse_replay:
                # Identity conflicts must reject the whole file under the same
                # lock as insertion, including concurrent operator imports.
                identities: dict[str, tuple[Any, Any]] = {}
                for raw in serializable:
                    ipo_id = str(raw.get("ipo_id", ""))
                    identity = (raw.get("exchange_id"), raw.get("segment"))
                    if ipo_id in identities and identities[ipo_id] != identity:
                        raise ValueError("inconsistent BSE exchange_id or segment for ipo_id")
                    identities[ipo_id] = identity
                for ipo_id, identity in identities.items():
                    prior_identities = conn.execute(
                        f"SELECT DISTINCT json_extract(record_json,'$.exchange_id'),json_extract(record_json,'$.segment') "
                        f"FROM {TABLE} WHERE provider='bse' AND ipo_id=? "
                        "AND json_extract(record_json,'$.acquisition_mode')='local_import'", (ipo_id,))
                    if any(tuple(row) != identity for row in prior_identities):
                        raise ValueError("BSE issue identity conflicts with stored exchange_id or segment")
            counts = {"inserted_rows": 0, "duplicate_rows": 0, "revision_rows": 0,
                      "late_arrival_rows": 0, "rejected_rows": 0, "unknown_rows": 0}
            reasons: dict[str, int] = {}
            source_times = []
            for raw in serializable:
                reason = ""
                value = raw.get("value")
                if value is None:
                    counts["unknown_rows"] += 1
                    reason = "unknown_value"
                elif isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                    reason = "invalid_value"
                try:
                    source_time = _utc(raw.get("source_time") or raw.get("source_timestamp"), "source_time")
                    if source_time > observed:
                        reason = "future_source_timestamp"
                except (ValueError, TypeError, AttributeError):
                    source_time = ""
                    reason = reason or "missing_or_invalid_source_timestamp"
                scope = raw.get("semantic_scope") or semantic_scope
                if not raw.get("ipo_id") or not raw.get("category") or not scope:
                    reason = reason or "missing_identity_or_semantic_scope"
                if reason:
                    counts["rejected_rows"] += 1
                    reasons[reason] = reasons.get(reason, 0) + 1
                    continue
                identity = [provider, raw["ipo_id"], raw["category"], scope]
                acquisition_mode = raw.get("acquisition_mode") or (coverage_details or {}).get("acquisition_mode") or "unknown"
                # Deduplicate only against the most recent revision of this source
                # timestamp. A -> B -> A is an appended correction, never discarded.
                fingerprint_fields = [*identity, acquisition_mode, source_time, float(value), raw.get("unit") or "x",
                                      raw.get("denominator_scope"), raw.get("anchor_scope"), raw.get("consolidation_scope")]
                if provider == "bse" and acquisition_mode == "local_import":
                    fingerprint_fields.append({key: raw.get(key) for key in
                                               ("quantity_bid", "quantity_offered", "exchange_id", "segment")})
                content_fingerprint = _hash(fingerprint_fields)
                source_times.append(source_time)
                mode_filter = " AND COALESCE(json_extract(record_json,'$.acquisition_mode'),'unknown')=?"
                same_time = conn.execute(f"SELECT fingerprint,record_json FROM {TABLE} WHERE provider=? AND ipo_id=? AND category=? AND semantic_scope=? AND source_time=?" + mode_filter + " ORDER BY rowid DESC LIMIT 1",
                                         [*identity, source_time, acquisition_mode]).fetchone()
                if same_time and json.loads(same_time["record_json"]).get("content_fingerprint", same_time["fingerprint"]) == content_fingerprint:
                    counts["duplicate_rows"] += 1
                    continue
                fingerprint = _hash([content_fingerprint, same_time["fingerprint"]]) if same_time else content_fingerprint
                prior = conn.execute(f"SELECT source_time FROM {TABLE} WHERE provider=? AND ipo_id=? AND category=? AND semantic_scope=?" + mode_filter + " ORDER BY source_time DESC,rowid DESC LIMIT 1", [*identity, acquisition_mode]).fetchone()
                kind = raw.get("event_kind")
                if kind is None:
                    kind = "late_arrival" if prior and source_time < prior[0] else "correction" if prior and source_time == prior[0] else "observation"
                if kind not in {"observation", "correction", "late_arrival"}:
                    raise ValueError("invalid event_kind")
                payload = dict(raw)
                record = {
                    **payload, "provider": provider, "source": raw.get("source") or provider,
                    "ipo_id": str(raw["ipo_id"]), "category": str(raw["category"]),
                    "provider_ipo_id": raw.get("provider_ipo_id") or raw.get("exchange_id") or "",
                    "stable_identity": raw.get("stable_identity"),
                    "exchange": raw.get("exchange", ""), "segment": raw.get("segment", raw.get("market", "")),
                    "exchange_id": raw.get("exchange_id", ""),
                    "semantic_scope": scope, "value": float(value), "unit": raw.get("unit") or "x",
                    "source_time": source_time, "original_source_timestamp": raw.get("original_source_timestamp") or raw.get("source_time") or raw.get("source_timestamp"),
                    "observed_at_utc": observed, "available_at_utc": observed,
                    "session_date_ist": session, "fetch_id": fetch_id,
                    "revision_id": raw.get("revision_id") or fingerprint,
                    "event_kind": kind, "timestamp_provenance": raw.get("timestamp_provenance") or "source_and_observed",
                    "denominator_scope": raw.get("denominator_scope", "unknown"),
                    "anchor_scope": raw.get("anchor_scope", "unknown"),
                    "consolidation_scope": raw.get("consolidation_scope") or scope,
                    "parser_version": raw.get("parser_version", "unknown"),
                    "schema_version": SCHEMA_VERSION, "source_fingerprint": raw.get("source_fingerprint") or fingerprint,
                    "observation_mode": MODE, "acquisition_mode": acquisition_mode,
                    "fingerprint": fingerprint, "content_fingerprint": content_fingerprint,
                    "payload": raw.get("payload", {}), "provenance": raw.get("provenance", {}),
                }
                checksum = _hash(record)
                conn.execute(f"INSERT INTO {TABLE} VALUES(?,?,?,?,?,?,?,?,?,?)",
                             (fingerprint, *identity, source_time, observed, value, _json(record), checksum))
                counts["inserted_rows"] += 1
                counts["revision_rows"] += kind == "correction"
                counts["late_arrival_rows"] += kind == "late_arrival"
            cycle = {"provider": provider, "fetch_id": fetch_id, "observed_at_utc": observed,
                     "session_date_ist": session, "provider_state": provider_state,
                     "failure_reason": failure_reason, "provider_failed": bool(failure_reason),
                     "semantic_scope": semantic_scope, "observation_mode": MODE,
                     "acquisition_mode": (coverage_details or {}).get("acquisition_mode", "unknown"),
                     "attempted_rows": len(rows), **counts, "rejection_reasons": reasons,
                     "earliest_source_time": min(source_times) if source_times else None,
                     "latest_source_time": max(source_times) if source_times else None,
                     "coverage_details": dict(coverage_details or {}), "request_checksum": request_hash}
            conn.execute(f"INSERT INTO {COVERAGE_TABLE} VALUES(?,?,?,?,?)", (provider, fetch_id, observed, _json(cycle), _hash(cycle)))
            conn.commit()
        except Exception:
            conn.rollback()
            raise
    return {"inserted_rows": counts["inserted_rows"], "deduplicated": False, "coverage": cycle}


def status(*, db_path: Path | None = None) -> dict[str, Any]:
    """Aggregate in SQLite; memory usage depends on providers, never history size."""
    path = Path(db_path or default_db_path())
    result = {"exists": path.exists(), "initialized": False, "read_only": True,
              "network_calls": 0, "schema_version": 0, "observation_mode": MODE,
              "row_count": 0, "cycle_count": 0, "providers": [], "provider_overview": {},
              "last_observed_at": None, "last_cycle": None, "duplicate_rows": 0,
              "revision_rows": 0, "rejected_rows": 0, "provider_failures": 0,
              "earliest_source_time": None, "latest_source_time": None}
    conn = _open_ro(path)
    if conn is None:
        return result
    with closing(conn):
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if not {TABLE, COVERAGE_TABLE} <= tables:
            return result
        cycle_counts = """count(*) AS cycle_count,
            COALESCE(sum(json_extract(record_json,'$.duplicate_rows')),0) AS duplicate_rows,
            COALESCE(sum(json_extract(record_json,'$.revision_rows')),0) AS revision_rows,
            COALESCE(sum(COALESCE(json_extract(record_json,'$.rejected_rows'),0) +
                         COALESCE(json_extract(record_json,'$.coverage_details.rejected_rows'),0)),0) AS rejected_rows,
            COALESCE(sum(json_extract(record_json,'$.provider_failed')),0) AS provider_failures"""
        result.update(dict(conn.execute(f"SELECT {cycle_counts} FROM {COVERAGE_TABLE}").fetchone()))
        result["initialized"] = bool(result["cycle_count"])
        result["schema_version"] = SCHEMA_VERSION if result["initialized"] else 0
        last = conn.execute(f"SELECT record_json FROM {COVERAGE_TABLE} ORDER BY observed_at_utc DESC,rowid DESC LIMIT 1").fetchone()
        result["last_cycle"] = json.loads(last[0]) if last else None
        result.update(dict(conn.execute(f"SELECT count(*) AS row_count, max(observed_at_utc) AS last_observed_at, min(source_time) AS earliest_source_time, max(source_time) AS latest_source_time FROM {TABLE}").fetchone()))
        overview = {}
        for row in conn.execute(f"SELECT provider,{cycle_counts} FROM {COVERAGE_TABLE} GROUP BY provider ORDER BY provider"):
            overview[row["provider"]] = {k: row[k] for k in row.keys() if k != "provider"}
        for row in conn.execute(f"""SELECT provider,count(*) AS row_count,count(DISTINCT ipo_id) AS unique_ipos,
                min(source_time) AS earliest_source_time,max(source_time) AS latest_source_time,
                min(observed_at_utc) AS earliest_available_at,max(observed_at_utc) AS latest_available_at,
                group_concat(DISTINCT json_extract(record_json,'$.segment')) AS segments,
                group_concat(DISTINCT semantic_scope) AS semantic_scopes,
                group_concat(DISTINCT COALESCE(json_extract(record_json,'$.acquisition_mode'),'unknown')) AS acquisition_modes
                FROM {TABLE} GROUP BY provider"""):
            values = dict(row)
            provider = values.pop("provider")
            for key in ("segments", "semantic_scopes", "acquisition_modes"):
                values[key] = sorted(filter(None, (values[key] or "").split(",")))
            overview.setdefault(provider, {}).update(values)
        for row in conn.execute(f"""SELECT provider,COALESCE(json_extract(record_json,'$.segment'),'unknown') AS segment,
                count(*) AS row_count,count(DISTINCT ipo_id) AS unique_ipos FROM {TABLE}
                GROUP BY provider,segment"""):
            overview[row["provider"]].setdefault("segment_counts", {})[row["segment"]] = {
                "row_count": row["row_count"], "unique_ipos": row["unique_ipos"]}
        for item in overview.values():
            item.setdefault("row_count", 0)
            item.setdefault("unique_ipos", 0)
            item.setdefault("segments", [])
        result["providers"] = sorted(overview)
        result["provider_overview"] = overview
    return result


def verify(*, db_path: Path | None = None) -> dict[str, Any]:
    path = Path(db_path or default_db_path())
    conn = _open_ro(path)
    if conn is None:
        return {"exists": False, "verified": False, "read_only": True, "issues": ["store_missing"], "row_count": 0}
    issues = []
    count = 0
    with closing(conn):
        if conn.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            issues.append("sqlite_integrity_failed")
        for table in (TABLE, COVERAGE_TABLE):
            if not conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone():
                issues.append(f"missing_table:{table}")
                continue
            for row in conn.execute(f"SELECT * FROM {table}"):
                count += table == TABLE
                record = json.loads(row["record_json"])
                if _hash(record) != row["checksum"]:
                    issues.append(f"checksum_mismatch:{table}")
                keys = ("fingerprint", "provider", "ipo_id", "category", "semantic_scope", "source_time", "observed_at_utc", "value") if table == TABLE else ("provider", "fetch_id", "observed_at_utc")
                if any(record.get(key) != row[key] for key in keys):
                    issues.append(f"indexed_record_mismatch:{table}")
                if table == TABLE and (record["source_time"] > record["observed_at_utc"] or record["observation_mode"] != MODE):
                    issues.append("invalid_provenance")
    return {"exists": True, "verified": not issues, "read_only": True, "network_calls": 0, "issues": issues, "row_count": count}


def export_parquet(out_dir: Path, *, db_path: Path | None = None,
                   as_of: datetime | None = None, tag: str | None = None,
                   provider: str | None = None, start_date: date | str | None = None,
                   end_date: date | str | None = None) -> dict[str, Any]:
    """Export observations and cycle coverage from one read snapshot with a checksum manifest."""
    import pandas as pd
    if tag is not None and (not tag or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in tag)):
        raise ValueError("invalid export tag")
    path = Path(db_path or default_db_path())
    conn = _open_ro(path)
    if conn is None:
        rows, cycles = [], []
    else:
        with closing(conn):
            rows = _date_filter(_records(conn, TABLE, provider=provider, as_of=as_of), start_date, end_date)
            cycles = _date_filter(_records(conn, COVERAGE_TABLE, provider=provider, as_of=as_of), start_date, end_date)
    out_dir = Path(out_dir)
    _safe_path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    stamp = tag or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    parquet_path = out_dir / f"observations-{stamp}.parquet"
    manifest_path = out_dir / f"observations-{stamp}.manifest.json"
    if parquet_path.exists() or manifest_path.exists():
        raise FileExistsError("immutable observation export already exists")
    frame_rows = [{k: _json(v) if isinstance(v, (dict, list)) else v for k, v in row.items()} for row in rows]
    frame = pd.DataFrame(frame_rows) if rows else pd.DataFrame({"ipo_id": pd.Series(dtype="string"), "value": pd.Series(dtype="float64")})
    temp = out_dir / f".observations-{uuid.uuid4().hex}.tmp"
    published = False
    try:
        frame.to_parquet(temp, index=False)
        os.chmod(temp, 0o600)
        manifest = {"manifest_version": 1, "schema_version": SCHEMA_VERSION,
                    "observation_mode": MODE, "as_of_utc": _utc(as_of) if as_of else None,
                    "provider": provider, "start_date": str(start_date) if start_date else None,
                    "end_date": str(end_date) if end_date else None,
                    "row_count": len(rows), "cycle_count": len(cycles), "coverage": cycles,
                    "rows_sha256": _hash(rows), "coverage_sha256": _hash(cycles),
                    "parquet_file": parquet_path.name, "parquet_sha256": hashlib.sha256(temp.read_bytes()).hexdigest()}
        os.link(temp, parquet_path)
        published = True
        with manifest_path.open("x", encoding="utf-8") as handle:
            os.chmod(manifest_path, 0o600)
            handle.write(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    except Exception:
        if published:
            parquet_path.unlink(missing_ok=True)
        raise
    finally:
        temp.unlink(missing_ok=True)
    return {"parquet_path": parquet_path, "manifest_path": manifest_path, "manifest": manifest,
            "row_count": len(rows), "parquet_sha256": manifest["parquet_sha256"]}
