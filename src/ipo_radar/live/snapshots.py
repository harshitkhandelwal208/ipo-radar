"""Reproducible subscription snapshot store in SQLite with additive migrations, as-of reads, and Parquet export.

Why: Chittorgarh publishes no full intraday/day-wise history, and NSE returns only current figures. Recording
every fetch as an append-only event in SQLite preserves intraday revisions, late arrivals, and corrections
without rewriting earlier observations.

Rules:
- Unknown values (`None`) are never stored (never turned into 0). True zeros (`0.0`) are stored and kept.
- Retries of the same `(fetch_id, revision_id)` are deduplicated via a unique index, while distinct fetches
  with unchanged values remain distinct events.
- As-of reads filter strictly by `observed_at_utc <= as_of`, so earlier queries never see later corrections.
- Parquet exports are immutable dated files paired with a SHA-256 manifest and coverage-gap report.
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from collections.abc import Callable, Collection, Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from ipo_radar import config
from ipo_radar.live._util import issue_day_index
from ipo_radar.schema import LiveIPO

TABLE = "live_subscription_snapshots"
MIGRATIONS_TABLE = "live_snapshot_migrations"
COVERAGE_TABLE = "live_snapshot_coverage"
OWN_SOURCE = "own snapshot"
SCHEMA_VERSION = 2
IST = ZoneInfo("Asia/Kolkata")
VALID_EVENT_KINDS = frozenset({"observation", "correction", "late_arrival"})
VALID_COVERAGE_STATUSES = frozenset({"captured", "missed", "holiday", "extended", "partial", "failed"})

EXPORT_COLS = (
    "ipo_id",
    "exchange",
    "exchange_id",
    "category",
    "value",
    "unit",
    "provider",
    "source",
    "source_time",
    "observed_at_utc",
    "session_ist",
    "session_date_ist",
    "session_day",
    "fetch_id",
    "revision_id",
    "timestamp_provenance",
    "event_kind",
)

_V1_SCHEMA = f"""
CREATE TABLE IF NOT EXISTS {TABLE} (
    ipo_id TEXT NOT NULL,
    day TEXT NOT NULL,
    taken_at TEXT NOT NULL,
    category TEXT NOT NULL,
    value REAL NOT NULL,
    source TEXT NOT NULL
)
"""

_V2_COLUMNS: tuple[tuple[str, str], ...] = (
    ("exchange", "TEXT NOT NULL DEFAULT ''"),
    ("exchange_id", "TEXT NOT NULL DEFAULT ''"),
    ("unit", "TEXT NOT NULL DEFAULT 'x'"),
    ("provider", "TEXT NOT NULL DEFAULT ''"),
    ("source_time", "TEXT"),
    ("observed_at_utc", "TEXT"),
    ("session_ist", "TEXT NOT NULL DEFAULT 'legacy_unknown'"),
    ("session_date_ist", "TEXT"),
    ("session_day", "INTEGER"),
    ("fetch_id", "TEXT NOT NULL DEFAULT ''"),
    ("revision_id", "TEXT NOT NULL DEFAULT ''"),
    ("timestamp_provenance", "TEXT NOT NULL DEFAULT 'legacy_unknown'"),
    ("event_kind", "TEXT NOT NULL DEFAULT 'observation'"),
)

_ORDER_EXPR = (
    "COALESCE(observed_at_utc, taken_at) ASC, "
    "CASE event_kind WHEN 'legacy' THEN 0 WHEN 'observation' THEN 1 WHEN 'late_arrival' THEN 2 "
    "WHEN 'correction' THEN 3 ELSE 4 END ASC, "
    "revision_id ASC, rowid ASC"
)

# Test/debug hook: invoked inside the migration transaction before COMMIT.
_BEFORE_MIGRATION_COMMIT: Callable[[sqlite3.Connection, int], None] | None = None


@dataclass(frozen=True)
class ExportResult:
    parquet_path: Path
    manifest_path: Path
    parquet_sha256: str
    rows_sha256: str
    row_count: int
    manifest: dict[str, Any]


def _utc_iso(stamp: datetime, *, name: str = "timestamp") -> str:
    if stamp.tzinfo is None:
        raise ValueError(f"{name} must be timezone-aware")
    return stamp.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f+00:00")


def _canonical_utc_from_text(raw: str) -> str:
    dt = datetime.fromisoformat(raw)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return _utc_iso(dt)


def _table_exists(conn: sqlite3.Connection, name: str) -> bool:
    row = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name = ?", (name,)).fetchone()
    return row is not None


def _table_columns(conn: sqlite3.Connection, name: str) -> set[str]:
    return {str(row[1]) for row in conn.execute(f"PRAGMA table_info({name})").fetchall()}


def _current_version(conn: sqlite3.Connection) -> int:
    if _table_exists(conn, MIGRATIONS_TABLE):
        row = conn.execute(f"SELECT COALESCE(MAX(version), 0) FROM {MIGRATIONS_TABLE}").fetchone()
        return int(row[0]) if row else 0
    if _table_exists(conn, TABLE):
        cols = _table_columns(conn, TABLE)
        return 2 if "observed_at_utc" in cols and "timestamp_provenance" in cols else 1
    return 0


def _apply_v2_migration(conn: sqlite3.Connection, *, now_utc: str) -> None:
    if not _table_exists(conn, TABLE):
        conn.execute(_V1_SCHEMA)
    existing = _table_columns(conn, TABLE)
    for col, ddl in _V2_COLUMNS:
        if col not in existing:
            conn.execute(f"ALTER TABLE {TABLE} ADD COLUMN {col} {ddl}")

    legacy_rows = conn.execute(
        f"SELECT rowid, day, taken_at, source FROM {TABLE} "
        "WHERE observed_at_utc IS NULL OR fetch_id = '' OR revision_id = ''"
    ).fetchall()
    if legacy_rows:
        updates = []
        for rowid, day_text, taken_at_text, source in legacy_rows:
            obs_utc = _canonical_utc_from_text(str(taken_at_text))
            updates.append(
                (
                    str(source),
                    obs_utc,
                    str(day_text),
                    f"legacy:{rowid}",
                    f"legacy:{rowid}",
                    int(rowid),
                )
            )
        conn.executemany(
            f"UPDATE {TABLE} SET "
            "provider = CASE WHEN provider = '' THEN ? ELSE provider END, "
            "unit = CASE WHEN unit = '' THEN 'x' ELSE unit END, "
            "source_time = NULL, "
            "observed_at_utc = ?, "
            "session_ist = 'legacy_unknown', "
            "session_date_ist = COALESCE(session_date_ist, ?), "
            "session_day = NULL, "
            "fetch_id = ?, "
            "revision_id = ?, "
            "timestamp_provenance = 'legacy_unknown', "
            "event_kind = 'legacy' "
            "WHERE rowid = ?",
            updates,
        )

    conn.execute(f"CREATE INDEX IF NOT EXISTS {TABLE}_by_ipo ON {TABLE} (ipo_id, day, category, taken_at)")
    conn.execute(
        f"CREATE INDEX IF NOT EXISTS {TABLE}_asof ON {TABLE} (observed_at_utc, ipo_id, session_date_ist, category)"
    )
    conn.execute(
        f"CREATE UNIQUE INDEX IF NOT EXISTS {TABLE}_dedupe ON {TABLE} "
        "(ipo_id, session_date_ist, category, provider, fetch_id, revision_id)"
    )
    conn.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {COVERAGE_TABLE} (
            session_date TEXT NOT NULL,
            ipo_id TEXT NOT NULL,
            session_ist TEXT NOT NULL,
            status TEXT NOT NULL,
            source TEXT NOT NULL DEFAULT '',
            reason TEXT NOT NULL DEFAULT '',
            recorded_at_utc TEXT NOT NULL,
            fetch_id TEXT NOT NULL DEFAULT '',
            UNIQUE (session_date, ipo_id, session_ist, source, fetch_id)
        )
        """
    )
    conn.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {MIGRATIONS_TABLE} (
            version INTEGER PRIMARY KEY,
            applied_at TEXT NOT NULL,
            description TEXT NOT NULL
        )
        """
    )
    conn.execute(
        f"INSERT OR IGNORE INTO {MIGRATIONS_TABLE} (version, applied_at, description) VALUES (?, ?, ?)",
        (2, now_utc, "Additive v2 snapshot schema with provenance, exchange IDs, IST session, dedupe, coverage"),
    )


def migrate_connection(conn: sqlite3.Connection) -> int:
    """Apply pending additive migrations inside an atomic transaction. Rolls back cleanly on error."""
    current = _current_version(conn)
    if current >= SCHEMA_VERSION:
        return current
    now_utc = _utc_iso(datetime.now(timezone.utc))
    conn.execute("BEGIN IMMEDIATE")
    try:
        if current < 2:
            _apply_v2_migration(conn, now_utc=now_utc)
        if _BEFORE_MIGRATION_COMMIT is not None:
            _BEFORE_MIGRATION_COMMIT(conn, SCHEMA_VERSION)
        conn.execute("COMMIT")
    except Exception:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise
    return SCHEMA_VERSION


def _connect(db_path: Path, *, apply_migrations: bool = True) -> sqlite3.Connection:
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not db_path.exists()
    conn = sqlite3.connect(db_path, timeout=10, isolation_level=None)
    if is_new and os.name == "posix":
        try:
            os.chmod(db_path, 0o600)
        except OSError:
            pass
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=5000")
    if apply_migrations:
        migrate_connection(conn)
    return conn


def migrate(db_path: Path | None = None) -> int:
    """Ensure the snapshot store is migrated to SCHEMA_VERSION. Safe to call repeatedly."""
    with closing(_connect(db_path or config.STATE_DB, apply_migrations=True)) as conn:
        return _current_version(conn)


def schema_version(db_path: Path | None = None) -> int:
    """Return the current snapshot schema version (0 if DB/table missing, 1 for legacy, 2 for current)."""
    path = Path(db_path or config.STATE_DB)
    if not path.exists():
        return 0
    with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True)) as conn:
        return _current_version(conn)


def classify_ist_session(
    observed_at: datetime,
    *,
    session_date: date,
    open_date: date | None = None,
    close_date: date | None = None,
    event_kind: str = "observation",
    holidays: Collection[date] = (),
) -> tuple[str, int | None]:
    """Return `(ist_session_label, 1_based_trading_day_or_None)`."""
    if observed_at.tzinfo is None:
        raise ValueError("observed_at must be timezone-aware")
    obs_ist = observed_at.astimezone(IST)
    obs_date = obs_ist.date()
    holiday_set = frozenset(holidays)
    sess_day = issue_day_index(open_date, session_date, holidays=holiday_set) if open_date is not None else None

    if event_kind == "late_arrival" or obs_date > session_date:
        return (f"day{sess_day}_late_arrival" if sess_day is not None else "late_arrival", sess_day)
    if session_date.weekday() >= 5 or session_date in holiday_set:
        return ("non_trading", sess_day)
    if open_date is None:
        return ("unknown_issue_window", None)
    if session_date < open_date:
        return ("pre_open", None)
    if close_date is not None and session_date > close_date:
        return (f"day{sess_day}_post_close" if sess_day is not None else "post_close", sess_day)

    t = obs_ist.time()
    if t < time(10, 0):
        slot = "pre_market"
    elif t < time(17, 0):
        slot = "intraday"
    elif t <= time(17, 30):
        slot = "close"
    else:
        slot = "extended_hours"
    prefix = f"day{sess_day}_extended" if (sess_day is not None and sess_day > 3) else f"day{sess_day}"
    return (f"{prefix}_{slot}", sess_day)


def _exchange_for(ipo: LiveIPO, provider: str) -> str:
    explicit = getattr(ipo, "exchange", "") or ""
    if explicit:
        return explicit
    if provider == "nse" or "nse" in ipo.sources:
        return "NSE"
    return ""


def _exchange_id_for(ipo: LiveIPO) -> str:
    return (getattr(ipo, "exchange_id", "") or ipo.symbol or "").strip()


def record(
    ipos: list[LiveIPO],
    *,
    day: date,
    taken_at: datetime,
    db_path: Path | None = None,
    fetch_id: str | None = None,
    revision_id: str | None = None,
    event_kind: str = "observation",
    holidays: Collection[date] = (),
    source_times: Mapping[tuple[str, str], datetime] | None = None,
) -> int:
    """Append known subscription readings with provenance. Retries of the same fetch_id/revision_id deduplicate.

    Returns the number of newly inserted rows.
    """
    if taken_at.tzinfo is None:
        raise ValueError("taken_at must be timezone-aware")
    if event_kind not in VALID_EVENT_KINDS:
        raise ValueError(f"invalid event_kind {event_kind!r}; expected one of {sorted(VALID_EVENT_KINDS)}")

    taken_iso = taken_at.astimezone(timezone.utc).isoformat()
    obs_utc = _utc_iso(taken_at, name="taken_at")
    session_date_text = day.isoformat()
    eff_fetch_id = fetch_id if fetch_id is not None else f"auto:{session_date_text}:{obs_utc}"
    eff_revision_id = revision_id if revision_id is not None else f"rev:{event_kind}"

    rows: list[tuple[Any, ...]] = []
    for ipo in ipos:
        sess_label, sess_day = classify_ist_session(
            taken_at,
            session_date=day,
            open_date=ipo.open_date,
            close_date=ipo.close_date,
            event_kind=event_kind,
            holidays=holidays,
        )
        ex_id = _exchange_id_for(ipo)
        for key, reading in ipo.sub.items():
            if reading.value is None:
                continue
            provider = reading.source or ""
            unit = getattr(reading, "unit", "") or "x"
            src_dt = source_times.get((ipo.ipo_id, key)) if source_times else None
            if src_dt is None:
                src_dt = getattr(reading, "source_timestamp", None)
            if src_dt is not None:
                src_time_str: str | None = _utc_iso(src_dt, name="source_timestamp")
                provenance = "source_and_observed"
            else:
                src_time_str = None
                provenance = "observed_only"
            rows.append(
                (
                    ipo.ipo_id,
                    session_date_text,
                    taken_iso,
                    key,
                    float(reading.value),
                    provider,
                    _exchange_for(ipo, provider),
                    ex_id,
                    unit,
                    provider,
                    src_time_str,
                    obs_utc,
                    sess_label,
                    session_date_text,
                    sess_day,
                    eff_fetch_id,
                    eff_revision_id,
                    provenance,
                    event_kind,
                )
            )
    if not rows:
        return 0

    with closing(_connect(db_path or config.STATE_DB)) as conn:
        conn.execute("BEGIN IMMEDIATE")
        try:
            before = conn.total_changes
            conn.executemany(
                f"INSERT OR IGNORE INTO {TABLE} ("
                "ipo_id, day, taken_at, category, value, source, "
                "exchange, exchange_id, unit, provider, source_time, observed_at_utc, "
                "session_ist, session_date_ist, session_day, fetch_id, revision_id, "
                "timestamp_provenance, event_kind"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                rows,
            )
            inserted = conn.total_changes - before
            conn.execute("COMMIT")
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
    return inserted


def read_events(
    *,
    ipo_ids: Collection[str] | None = None,
    as_of: datetime | None = None,
    db_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Return raw snapshot events visible at `as_of` in deterministic chronological order."""
    path = Path(db_path or config.STATE_DB)
    if not path.exists():
        return []
    as_of_utc = _utc_iso(as_of, name="as_of") if as_of is not None else None

    clauses: list[str] = []
    params: list[Any] = []
    if as_of_utc is not None:
        clauses.append("COALESCE(observed_at_utc, taken_at) <= ?")
        params.append(as_of_utc)
    if ipo_ids is not None:
        ids = sorted(set(ipo_ids))
        if not ids:
            return []
        placeholders = ",".join("?" for _ in ids)
        clauses.append(f"ipo_id IN ({placeholders})")
        params.extend(ids)

    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    sql = (
        f"SELECT ipo_id, exchange, exchange_id, category, value, unit, provider, source, "
        f"source_time, COALESCE(observed_at_utc, taken_at) AS observed_at_utc, "
        f"session_ist, COALESCE(session_date_ist, day) AS session_date_ist, session_day, "
        f"fetch_id, revision_id, timestamp_provenance, event_kind "
        f"FROM {TABLE} {where} "
        f"ORDER BY {_ORDER_EXPR}, ipo_id ASC, session_date_ist ASC, category ASC, provider ASC"
    )
    from ipo_radar.live import outcomes as OC

    _, ro_conn = OC._open_readonly_conn(path)
    if ro_conn is not None:
        with closing(ro_conn):
            if _current_version(ro_conn) >= SCHEMA_VERSION:
                ro_conn.row_factory = sqlite3.Row
                rows = ro_conn.execute(sql, params).fetchall()
                return [dict(r) for r in rows]
    with closing(_connect(path)) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(sql, params).fetchall()
    return [dict(r) for r in rows]


def latest_as_of(
    *,
    ipo_ids: Collection[str] | None = None,
    as_of: datetime,
    db_path: Path | None = None,
) -> dict[tuple[str, str, str], dict[str, Any]]:
    """Latest visible observation per `(ipo_id, session_date_ist, category)` as of `as_of`."""
    latest: dict[tuple[str, str, str], dict[str, Any]] = {}
    for row in read_events(ipo_ids=ipo_ids, as_of=as_of, db_path=db_path):
        key = (row["ipo_id"], row["session_date_ist"], row["category"])
        latest[key] = row
    return latest


def day_figures(
    ipos: list[LiveIPO],
    *,
    db_path: Path | None = None,
    as_of: datetime | None = None,
    holidays: Collection[date] = (),
) -> dict[str, dict[int, dict[str, float]]]:
    """`ipo_id -> {trading day number: {category: value}}`, latest visible reading per day/category.

    Only days from the opening day on are kept. An IPO with no recorded rows is absent from the result.
    """
    out: dict[str, dict[int, dict[str, float]]] = {}
    path = Path(db_path or config.STATE_DB)
    if not path.exists():
        return out
    as_of_utc = _utc_iso(as_of, name="as_of") if as_of is not None else None
    holiday_set = frozenset(holidays)

    with closing(_connect(path)) as conn:
        for ipo in ipos:
            if ipo.open_date is None:
                continue
            sql = (
                f"SELECT COALESCE(session_date_ist, day), category, value "
                f"FROM {TABLE} WHERE ipo_id = ?"
            )
            params: list[Any] = [ipo.ipo_id]
            if as_of_utc is not None:
                sql += " AND COALESCE(observed_at_utc, taken_at) <= ?"
                params.append(as_of_utc)
            sql += f" ORDER BY {_ORDER_EXPR}"
            rows = conn.execute(sql, params).fetchall()
            per_day: dict[int, dict[str, float]] = {}
            for day_text, category, value in rows:
                number = issue_day_index(ipo.open_date, date.fromisoformat(day_text), holidays=holiday_set)
                if number is not None:
                    per_day.setdefault(number, {})[category] = float(value)
            if per_day:
                out[ipo.ipo_id] = per_day
    return out


def record_coverage(
    entries: Sequence[Mapping[str, Any]],
    *,
    db_path: Path | None = None,
) -> int:
    """Record daily session coverage statuses (`captured`, `missed`, `holiday`, `extended`, `partial`, `failed`)."""
    if not entries:
        return 0
    rows: list[tuple[str, str, str, str, str, str, str, str]] = []
    for entry in entries:
        status = str(entry["status"])
        if status not in VALID_COVERAGE_STATUSES:
            raise ValueError(f"invalid coverage status {status!r}")
        sess_date = entry["session_date"]
        sess_str = sess_date.isoformat() if isinstance(sess_date, date) else str(sess_date)
        rec_at = entry["recorded_at"]
        rec_utc = _utc_iso(rec_at, name="recorded_at") if isinstance(rec_at, datetime) else _canonical_utc_from_text(str(rec_at))
        rows.append(
            (
                sess_str,
                str(entry["ipo_id"]),
                str(entry["session_ist"]),
                status,
                str(entry.get("source", "")),
                str(entry.get("reason", "")),
                rec_utc,
                str(entry.get("fetch_id", "")),
            )
        )
    with closing(_connect(db_path or config.STATE_DB)) as conn:
        conn.execute("BEGIN IMMEDIATE")
        try:
            before = conn.total_changes
            conn.executemany(
                f"INSERT OR IGNORE INTO {COVERAGE_TABLE} ("
                "session_date, ipo_id, session_ist, status, source, reason, recorded_at_utc, fetch_id"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                rows,
            )
            inserted = conn.total_changes - before
            conn.execute("COMMIT")
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
    return inserted


def record_fetch_coverage(
    ipos: Sequence[LiveIPO],
    *,
    day: date,
    taken_at: datetime,
    failures: Mapping[str, str],
    fetch_id: str,
    db_path: Path | None = None,
    holidays: Collection[date] = (),
) -> int:
    """Record daily feed/issue coverage from a fetch run (captured, extended, holiday, or failed)."""
    entries: list[dict[str, Any]] = []
    holiday_set = frozenset(holidays)
    for source, reason in sorted(failures.items()):
        entries.append(
            {
                "session_date": day,
                "ipo_id": "__feed__",
                "session_ist": "feed_fetch",
                "status": "failed",
                "source": source,
                "reason": reason,
                "recorded_at": taken_at,
                "fetch_id": fetch_id,
            }
        )
    for ipo in ipos:
        if ipo.open_date is None or day < ipo.open_date:
            continue
        if ipo.close_date is not None and day > ipo.close_date and ipo.status != "open":
            continue
        sess_label, sess_day = classify_ist_session(
            taken_at, session_date=day, open_date=ipo.open_date, close_date=ipo.close_date, holidays=holiday_set
        )
        if day.weekday() >= 5 or day in holiday_set:
            status = "holiday"
        elif sess_day is not None and sess_day > 3:
            status = "extended"
        elif ipo.sub:
            status = "captured"
        else:
            status = "partial"
        entries.append(
            {
                "session_date": day,
                "ipo_id": ipo.ipo_id,
                "session_ist": sess_label,
                "status": status,
                "source": ",".join(sorted(set(ipo.sources))),
                "reason": "",
                "recorded_at": taken_at,
                "fetch_id": fetch_id,
            }
        )
    return record_coverage(entries, db_path=db_path)


def read_coverage(
    *,
    as_of: datetime | None = None,
    db_path: Path | None = None,
) -> list[dict[str, Any]]:
    path = Path(db_path or config.STATE_DB)
    if not path.exists():
        return []
    as_of_utc = _utc_iso(as_of, name="as_of") if as_of is not None else None
    where = "WHERE recorded_at_utc <= ?" if as_of_utc is not None else ""
    params = (as_of_utc,) if as_of_utc is not None else ()
    sql = (
        f"SELECT session_date, ipo_id, session_ist, status, source, reason, recorded_at_utc, fetch_id "
        f"FROM {COVERAGE_TABLE} {where} "
        "ORDER BY session_date ASC, ipo_id ASC, session_ist ASC, source ASC, fetch_id ASC"
    )
    with closing(_connect(path)) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(r) for r in conn.execute(sql, params).fetchall()]


def detect_coverage_gaps(
    *,
    expected_sessions: Sequence[tuple[str, date, date]] | None = None,
    snapshot_date: date | None = None,
    holidays: Collection[date] = (),
    as_of: datetime | None = None,
    db_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Return explicit coverage gaps from coverage records and missing expected trading days."""
    events = read_events(as_of=as_of, db_path=db_path)
    coverage_rows = read_coverage(as_of=as_of, db_path=db_path)
    observed_days = {(r["ipo_id"], r["session_date_ist"]) for r in events}
    covered_days = {(r["ipo_id"], r["session_date"]): r for r in coverage_rows}
    holiday_set = frozenset(holidays)

    gaps: list[dict[str, Any]] = []
    for cov in coverage_rows:
        if cov["status"] != "captured":
            gaps.append(dict(cov))

    if expected_sessions:
        cutoff = snapshot_date or (as_of.astimezone(IST).date() if as_of is not None else date.max)
        for ipo_id, open_d, close_d in expected_sessions:
            cur = open_d
            end = min(close_d, cutoff)
            while cur <= end:
                cur_str = cur.isoformat()
                if cur.weekday() < 5:
                    if cur in holiday_set:
                        if (ipo_id, cur_str) not in covered_days:
                            gaps.append(
                                {
                                    "session_date": cur_str,
                                    "ipo_id": ipo_id,
                                    "session_ist": "holiday",
                                    "status": "holiday",
                                    "source": "",
                                    "reason": "market holiday",
                                }
                            )
                    elif (ipo_id, cur_str) not in observed_days and (ipo_id, cur_str) not in covered_days:
                        gaps.append(
                            {
                                "session_date": cur_str,
                                "ipo_id": ipo_id,
                                "session_ist": "trading_day",
                                "status": "missed",
                                "source": "",
                                "reason": "no snapshot or coverage entry recorded for trading session",
                            }
                        )
                cur += timedelta(days=1)
    gaps.sort(key=lambda g: (g["session_date"], g["ipo_id"], g["session_ist"], g["status"]))
    return gaps


def _link_no_overwrite(tmp_path: Path, final_path: Path) -> None:
    """Atomically place `tmp_path` at `final_path`, refusing to overwrite an existing artifact."""
    try:
        os.link(tmp_path, final_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def export_parquet(
    out_dir: Path,
    *,
    snapshot_date: date | None = None,
    as_of: datetime | None = None,
    db_path: Path | None = None,
    tag: str | None = None,
    holidays: Collection[date] = (),
    expected_sessions: Sequence[tuple[str, date, date]] | None = None,
) -> ExportResult:
    """Write an immutable dated Parquet snapshot and SHA-256 manifest with coverage gaps.

    Refuses with `FileExistsError` if the target snapshot or manifest path already exists.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    exported_dt = datetime.now(timezone.utc)
    if snapshot_date is None:
        snapshot_date = (as_of.astimezone(IST) if as_of is not None else exported_dt.astimezone(IST)).date()

    suffix = f"{snapshot_date.isoformat()}-{tag}" if tag else snapshot_date.isoformat()
    parquet_path = out_dir / f"snapshots-{suffix}.parquet"
    manifest_path = out_dir / f"manifest-{suffix}.json"
    if parquet_path.exists() or manifest_path.exists():
        raise FileExistsError(f"immutable snapshot export already exists for {suffix}")

    events = read_events(as_of=as_of, db_path=db_path)
    events.sort(
        key=lambda r: (
            r["observed_at_utc"],
            r["ipo_id"],
            r["session_date_ist"],
            r["category"],
            r["provider"],
            r["fetch_id"],
            r["revision_id"],
        )
    )
    frame = pd.DataFrame(events, columns=list(EXPORT_COLS))
    for col in EXPORT_COLS:
        if col == "value":
            frame[col] = pd.to_numeric(frame[col], errors="coerce").astype("float64")
        elif col == "session_day":
            frame[col] = pd.to_numeric(frame[col], errors="coerce").astype("Int64")
        else:
            frame[col] = frame[col].astype("string")

    tmp_pq = out_dir / f".tmp-{os.getpid()}-{parquet_path.name}"
    frame.to_parquet(tmp_pq, index=False)
    pq_bytes = tmp_pq.read_bytes()
    parquet_sha256 = hashlib.sha256(pq_bytes).hexdigest()
    rows_payload = json.dumps(events, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    rows_sha256 = hashlib.sha256(rows_payload).hexdigest()

    coverage_rows = read_coverage(as_of=as_of, db_path=db_path)
    coverage_summary: dict[str, int] = {}
    for row in coverage_rows:
        coverage_summary[row["status"]] = coverage_summary.get(row["status"], 0) + 1
    gaps = detect_coverage_gaps(
        expected_sessions=expected_sessions,
        snapshot_date=snapshot_date,
        holidays=holidays,
        as_of=as_of,
        db_path=db_path,
    )

    provenance_counts: dict[str, int] = {}
    event_kind_counts: dict[str, int] = {}
    for row in events:
        p = row["timestamp_provenance"]
        k = row["event_kind"]
        provenance_counts[p] = provenance_counts.get(p, 0) + 1
        event_kind_counts[k] = event_kind_counts.get(k, 0) + 1

    manifest: dict[str, Any] = {
        "manifest_version": 1,
        "snapshot_schema_version": SCHEMA_VERSION,
        "snapshot_date": snapshot_date.isoformat(),
        "as_of_utc": _utc_iso(as_of, name="as_of") if as_of is not None else None,
        "exported_at_utc": _utc_iso(exported_dt),
        "parquet_file": parquet_path.name,
        "parquet_bytes": len(pq_bytes),
        "parquet_sha256": parquet_sha256,
        "rows_sha256": rows_sha256,
        "row_count": len(events),
        "distinct_ipos": len({r["ipo_id"] for r in events}),
        "sources": sorted({r["source"] for r in events if r["source"]}),
        "provenance_counts": dict(sorted(provenance_counts.items())),
        "event_kind_counts": dict(sorted(event_kind_counts.items())),
        "coverage_summary": dict(sorted(coverage_summary.items())),
        "coverage_gaps": gaps,
    }

    tmp_mf = out_dir / f".tmp-{os.getpid()}-{manifest_path.name}"
    tmp_mf.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    try:
        _link_no_overwrite(tmp_pq, parquet_path)
        try:
            _link_no_overwrite(tmp_mf, manifest_path)
        except Exception:
            if parquet_path.exists():
                parquet_path.unlink()
            raise
    except Exception:
        if tmp_pq.exists():
            tmp_pq.unlink()
        if tmp_mf.exists():
            tmp_mf.unlink()
        raise

    return ExportResult(
        parquet_path=parquet_path,
        manifest_path=manifest_path,
        parquet_sha256=parquet_sha256,
        rows_sha256=rows_sha256,
        row_count=len(events),
        manifest=manifest,
    )


def check_collection_readiness(
    *,
    db_path: Path | None = None,
    backup_dir: Path | None = None,
    ipos_path: Path | None = None,
) -> dict[str, Any]:
    """Offline dry-run readiness check for prospective v2 snapshot collection.

    Makes zero network requests, writes no observations to the live DB, and verifies DB schema/integrity,
    backup restore/migration in a temporary DB, permitted rate-limit settings, and audited training inputs.
    """
    import tempfile

    from ipo_radar.data import label_audit as LA
    from ipo_radar.live import _http

    target_db = Path(db_path or config.STATE_DB)
    bak_root = Path(backup_dir or (config.CONFIG_DIR / "backups"))
    training_path = Path(ipos_path or config.IPOS_PARQUET)
    checks: list[dict[str, Any]] = []
    snapshot_stats: dict[str, Any] = {}
    training_meta: dict[str, Any] = {}

    # 1. Live snapshot DB state
    if not target_db.exists():
        checks.append({"name": "snapshot_db", "ok": False, "detail": "state.sqlite does not exist yet"})
    else:
        try:
            with closing(sqlite3.connect(f"file:{target_db}?mode=ro", uri=True)) as conn:
                integrity = conn.execute("PRAGMA integrity_check").fetchone()[0]
                ver = _current_version(conn)
                has_cov = _table_exists(conn, COVERAGE_TABLE)
                has_mig = _table_exists(conn, MIGRATIONS_TABLE)
                total_rows = conn.execute(f"SELECT COUNT(*) FROM {TABLE}").fetchone()[0] if _table_exists(conn, TABLE) else 0
                prov_counts = (
                    dict(conn.execute(f"SELECT timestamp_provenance, COUNT(*) FROM {TABLE} GROUP BY timestamp_provenance").fetchall())
                    if ver >= 2 and _table_exists(conn, TABLE)
                    else {}
                )
                cov_rows = conn.execute(f"SELECT COUNT(*) FROM {COVERAGE_TABLE}").fetchone()[0] if has_cov else 0
            ok = integrity == "ok" and ver == SCHEMA_VERSION and has_cov and has_mig
            snapshot_stats = {
                "schema_version": ver,
                "integrity_check": integrity,
                "snapshot_rows": int(total_rows),
                "provenance_counts": prov_counts,
                "coverage_rows": int(cov_rows),
            }
            checks.append({
                "name": "snapshot_db",
                "ok": ok,
                "detail": f"schema v{ver}, integrity={integrity}, rows={total_rows}, coverage_rows={cov_rows}",
            })
        except sqlite3.Error as exc:
            checks.append({"name": "snapshot_db", "ok": False, "detail": f"sqlite error: {exc}"})

    # 2. Backup integrity and temporary restore + migration check
    backups = sorted(bak_root.glob("state.sqlite.*.bak")) if bak_root.is_dir() else []
    if not backups:
        checks.append({"name": "backup_restore", "ok": False, "detail": "no state.sqlite.*.bak backup found"})
    else:
        latest_bak = backups[-1]
        try:
            with tempfile.TemporaryDirectory() as tmp_dir:
                restored = Path(tmp_dir) / "restored.sqlite"
                with closing(sqlite3.connect(f"file:{latest_bak}?mode=ro", uri=True)) as src, closing(
                    sqlite3.connect(restored)
                ) as dst:
                    src.backup(dst)
                with closing(sqlite3.connect(f"file:{restored}?mode=ro", uri=True)) as chk:
                    bak_integrity = chk.execute("PRAGMA integrity_check").fetchone()[0]
                pre_ver = schema_version(restored)
                post_ver = migrate(restored)
                idem_ver = migrate(restored)
            ok = bak_integrity == "ok" and post_ver == SCHEMA_VERSION and idem_ver == SCHEMA_VERSION
            checks.append({
                "name": "backup_restore",
                "ok": ok,
                "detail": (
                    f"{latest_bak.name}: integrity={bak_integrity}, "
                    f"restored v{pre_ver} -> v{post_ver} (idempotent v{idem_ver})"
                ),
            })
        except Exception as exc:
            checks.append({"name": "backup_restore", "ok": False, "detail": f"restore check failed: {exc}"})

    # 3. Rate limit & permitted provider configuration
    rate_ok = _http.MIN_INTERVAL_S >= 1.0 and _http.TIMEOUT_S > 0
    checks.append({
        "name": "provider_throttle",
        "ok": rate_ok,
        "detail": f"MIN_INTERVAL_S={_http.MIN_INTERVAL_S}s, TIMEOUT_S={_http.TIMEOUT_S}s, providers=nse,chittorgarh",
    })

    # 4. Audited training dataset validation
    try:
        training_meta = LA.validate_training_parquet(training_path)
        checks.append({
            "name": "training_dataset",
            "ok": True,
            "detail": (
                f"{training_meta['dataset_version']} (policy={training_meta['audit_policy_version']}, "
                f"clean_open={training_meta['clean_open_count']}, sha256={training_meta['parquet_sha256'][:12]})"
            ),
        })
    except LA.TrainingInputError as exc:
        checks.append({"name": "training_dataset", "ok": False, "detail": str(exc)})

    v2_live_rows = sum(
        v for k, v in snapshot_stats.get("provenance_counts", {}).items() if k != "legacy_unknown"
    )
    return {
        "ready": all(c["ok"] for c in checks),
        "dry_run": True,
        "network_calls": 0,
        "checked_at_utc": _utc_iso(datetime.now(timezone.utc)),
        "live_collection_started": v2_live_rows > 0 or snapshot_stats.get("coverage_rows", 0) > 0,
        "checks": checks,
        "snapshot_stats": snapshot_stats,
        "training_dataset": {
            k: v for k, v in training_meta.items() if k != "path"
        },
    }


def main(argv: Sequence[str] | None = None) -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Snapshot store diagnostics and readiness check")
    parser.add_argument("--check-readiness", action="store_true", help="Run offline dry-run collection readiness check")
    parser.add_argument("--json", action="store_true", help="Print readiness output as JSON")
    args = parser.parse_args(argv)

    if args.check_readiness:
        report = check_collection_readiness()
        if args.json:
            print(json.dumps(report, indent=2, sort_keys=True))
        else:
            print(f"collection readiness: {'READY' if report['ready'] else 'NOT READY'} (dry_run={report['dry_run']}, network_calls={report['network_calls']})")
            for chk in report["checks"]:
                status = "OK" if chk["ok"] else "FAIL"
                print(f"  [{status}] {chk['name']}: {chk['detail']}")
        raise SystemExit(0 if report["ready"] else 1)

    parser.print_help()


if __name__ == "__main__":
    main()
