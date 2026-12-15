"""Own subscription snapshots: the store, the day mapping, the merge fill, and a two-day fetch_all run."""
import hashlib
import json
import sqlite3
from datetime import date, datetime, timedelta, timezone

import pandas as pd
import pytest

from conftest import fixture_text
from ipo_radar import config
from ipo_radar.live import chittorgarh, merge, nse, snapshots
from ipo_radar.schema import LiveIPO, Sourced

pytestmark = pytest.mark.usefixtures("live_isolation")
OPEN = date(2026, 10, 13)  # Tuesday: day 1 = 13 Oct, day 2 = 14 Oct, day 3 = 15 Oct
NOW = datetime(2026, 10, 14, 17, 30, tzinfo=timezone.utc)


def ipo(sub=None, **kw) -> LiveIPO:
    base = dict(ipo_id="hd fire protect", market="IN_MAIN", company="HD Fire Protect", open_date=OPEN,
                close_date=date(2026, 10, 15), sources=["nse"])
    base.update(kw)
    rec = LiveIPO(**base)
    rec.sub = sub or {}
    return rec


def val(v, source="nse", at=NOW, **kw):
    return Sourced(v, source, at, **kw)


def test_day_figures_keep_the_last_reading_of_each_day_and_skip_unknowns(tmp_path):
    db = tmp_path / "s.sqlite"
    snapshots.record([ipo({"sub_total": val(3.0), "sub_retail": val(1.0)})], day=date(2026, 10, 13),
                     taken_at=NOW, db_path=db)
    snapshots.record([ipo({"sub_total": val(5.0)})], day=date(2026, 10, 13),
                     taken_at=NOW + timedelta(hours=2), db_path=db)  # later reading of day 1 wins
    snapshots.record([ipo({"sub_total": val(None)})], day=date(2026, 10, 14), taken_at=NOW, db_path=db)  # unknown: not stored
    figures = snapshots.day_figures([ipo()], db_path=db)["hd fire protect"]
    assert figures == {1: {"sub_total": 5.0, "sub_retail": 1.0}}


def test_days_are_business_days_from_the_opening_day(tmp_path):
    db = tmp_path / "s.sqlite"
    snapshots.record([ipo({"sub_total": val(2.0)})], day=date(2026, 10, 16), taken_at=NOW, db_path=db)  # Friday
    snapshots.record([ipo({"sub_total": val(4.0)})], day=date(2026, 10, 19), taken_at=NOW, db_path=db)  # Monday
    figures = snapshots.day_figures([ipo(open_date=date(2026, 10, 15))], db_path=db)["hd fire protect"]
    assert figures == {2: {"sub_total": 2.0}, 3: {"sub_total": 4.0}}  # Thu 15 Oct, Fri 16 Oct, Mon 19 Oct


def test_unknown_ipo_or_missing_database_gives_nothing(tmp_path):
    assert snapshots.day_figures([ipo()], db_path=tmp_path / "none.sqlite") == {}
    db = tmp_path / "s.sqlite"
    snapshots.record([ipo({"sub_total": val(1.0)})], day=OPEN, taken_at=NOW, db_path=db)
    assert snapshots.day_figures([ipo(ipo_id="other")], db_path=db) == {}


def test_naive_timestamp_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="timezone-aware"):
        snapshots.record([ipo({"sub_total": val(1.0)})], day=OPEN, taken_at=datetime(2026, 10, 13, 12),
                         db_path=tmp_path / "s.sqlite")


def test_store_uses_its_own_table_and_leaves_alert_state_alone(tmp_path):
    db = tmp_path / "s.sqlite"
    snapshots.record([ipo({"sub_total": val(1.0)})], day=OPEN, taken_at=NOW, db_path=db)
    with sqlite3.connect(db) as conn:
        names = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert snapshots.TABLE in names and "snapshots" not in names


def test_default_database_is_the_state_db(tmp_path, monkeypatch):
    target = tmp_path / "state-here.sqlite"
    monkeypatch.setattr(config, "STATE_DB", target)
    assert snapshots.record([ipo({"sub_total": val(1.0)})], day=OPEN, taken_at=NOW) == 1
    assert target.exists()


# ---- merge: the fill never overwrites a site's day and is marked ---------------------------------------
def test_own_snapshots_fill_only_days_the_sites_left_empty_and_are_marked():
    rec = ipo({"sub_total": val(3.0)})
    rec.sub_by_day = {3: {"sub_total": 9.0}}
    rec.sub_by_day_source = "chittorgarh"
    merge.apply_own_snapshots([rec], {"hd fire protect": {1: {"sub_total": 1.4}, 3: {"sub_total": 99.0}}})
    assert rec.sub_by_day == {1: {"sub_total": 1.4}, 3: {"sub_total": 9.0}}  # day 3 kept from the site
    assert rec.sub_by_day_source == "chittorgarh; own snapshot"


def test_no_own_rows_leaves_sub_by_day_empty_and_unmarked():
    rec = ipo({"sub_total": val(3.0)})
    merge.apply_own_snapshots([rec], {})
    assert rec.sub_by_day == {} and rec.sub_by_day_source == ""


def test_own_snapshots_are_marked_as_own_source_only():
    rec = ipo()
    merge.apply_own_snapshots([rec], {"hd fire protect": {2: {"sub_total": 4.0}}})
    assert rec.sub_by_day_source == "own snapshot"


# ---- fetch_all over two real days (sources patched, store real) ----------------------------------------
def _nse_row(total):
    rec = ipo({"sub_total": val(total, "nse", NOW)}, sources=["nse"])
    return [rec]


def test_fetch_all_on_two_days_fills_day_one_from_the_first_run(monkeypatch):
    state = {"total": 3.0, "day": date(2026, 10, 13)}
    monkeypatch.setattr(merge.nse, "fetch", lambda: _nse_row(state["total"]))
    monkeypatch.setattr(merge.chittorgarh, "fetch", lambda: [])
    monkeypatch.setattr(merge, "_today", lambda: state["day"])
    first = merge.fetch_all(use_cache=False)
    assert first[0].sub_by_day == {1: {"sub_total": 3.0}}  # run on day 1: day 1 is its own snapshot
    assert first[0].sub_by_day_source == "own snapshot"
    state.update(total=6.0, day=date(2026, 10, 14))
    second = merge.fetch_all(use_cache=False)
    assert second[0].sub_by_day == {1: {"sub_total": 3.0}, 2: {"sub_total": 6.0}}


def test_fetch_all_day_one_figure_is_the_last_run_of_that_day(monkeypatch):
    state = {"total": 1.0}
    monkeypatch.setattr(merge.nse, "fetch", lambda: _nse_row(state["total"]))
    monkeypatch.setattr(merge.chittorgarh, "fetch", lambda: [])
    monkeypatch.setattr(merge, "_today", lambda: date(2026, 10, 13))
    merge.fetch_all(use_cache=False)
    state["total"] = 2.5
    out = merge.fetch_all(use_cache=False)
    assert out[0].sub_by_day == {1: {"sub_total": 2.5}}


# ---- Task 02: additive migration, rollback, provenance, dedupe, as-of reads, export --------------------
def _create_v1_db(path):
    with sqlite3.connect(path) as conn:
        conn.executescript(
            """
            CREATE TABLE live_subscription_snapshots (
                ipo_id TEXT NOT NULL,
                day TEXT NOT NULL,
                taken_at TEXT NOT NULL,
                category TEXT NOT NULL,
                value REAL NOT NULL,
                source TEXT NOT NULL
            );
            CREATE INDEX live_subscription_snapshots_by_ipo
                ON live_subscription_snapshots (ipo_id, day, category, taken_at);
            """
        )
        conn.executemany(
            "INSERT INTO live_subscription_snapshots VALUES (?, ?, ?, ?, ?, ?)",
            [
                ("legacy co", "2026-10-13", "2026-10-13T11:30:00+00:00", "sub_qib", 0.0, "nse"),
                ("legacy co", "2026-10-13", "2026-10-13T17:00:00+05:30", "sub_total", 2.5, "chittorgarh"),
            ],
        )


def test_v1_migration_runs_twice_idempotently_and_marks_legacy_provenance(tmp_path):
    db = tmp_path / "legacy.sqlite"
    _create_v1_db(db)
    assert snapshots.schema_version(db) == 1

    assert snapshots.migrate(db) == 2
    assert snapshots.migrate(db) == 2  # second run is an idempotent no-op
    assert snapshots.schema_version(db) == 2

    events = snapshots.read_events(db_path=db)
    assert len(events) == 2
    assert all(e["timestamp_provenance"] == "legacy_unknown" for e in events)
    assert all(e["event_kind"] == "legacy" for e in events)
    assert all(e["source_time"] is None for e in events)
    assert all(e["session_ist"] == "legacy_unknown" for e in events)
    assert all(e["unit"] == "x" for e in events)
    assert [e["provider"] for e in events] == ["nse", "chittorgarh"]
    assert events[0]["value"] == 0.0
    assert events[1]["observed_at_utc"] == "2026-10-13T11:30:00.000000+00:00"

    figs = snapshots.day_figures([ipo(ipo_id="legacy co", open_date=date(2026, 10, 13))], db_path=db)
    assert figs["legacy co"] == {1: {"sub_qib": 0.0, "sub_total": 2.5}}


def test_migration_failure_rolls_back_cleanly_to_v1_and_recovers_on_retry(tmp_path, monkeypatch):
    db = tmp_path / "rollback.sqlite"
    _create_v1_db(db)

    def boom(_conn, _version):
        raise RuntimeError("injected migration failure")

    monkeypatch.setattr(snapshots, "_BEFORE_MIGRATION_COMMIT", boom)
    with pytest.raises(RuntimeError, match="injected migration failure"):
        snapshots.migrate(db)

    assert snapshots.schema_version(db) == 1
    with sqlite3.connect(db) as conn:
        cols = [r[1] for r in conn.execute(f"PRAGMA table_info({snapshots.TABLE})")]
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        rows = conn.execute(f"SELECT ipo_id, category, value FROM {snapshots.TABLE} ORDER BY rowid").fetchall()
    assert cols == ["ipo_id", "day", "taken_at", "category", "value", "source"]
    assert snapshots.MIGRATIONS_TABLE not in tables and snapshots.COVERAGE_TABLE not in tables
    assert rows == [("legacy co", "sub_qib", 0.0), ("legacy co", "sub_total", 2.5)]

    monkeypatch.setattr(snapshots, "_BEFORE_MIGRATION_COMMIT", None)
    assert snapshots.migrate(db) == 2
    assert len(snapshots.read_events(db_path=db)) == 2


def test_restore_pre_migration_backup_and_reapply_migration(tmp_path):
    live_db = tmp_path / "live.sqlite"
    backup_db = tmp_path / "backup_v1.sqlite"
    _create_v1_db(live_db)
    with sqlite3.connect(live_db) as src, sqlite3.connect(backup_db) as dst:
        src.backup(dst)

    assert snapshots.migrate(live_db) == 2
    snapshots.record([ipo({"sub_total": val(9.0)})], day=OPEN, taken_at=NOW, fetch_id="f-new", db_path=live_db)
    assert len(snapshots.read_events(db_path=live_db)) == 3

    restored_db = tmp_path / "restored.sqlite"
    with sqlite3.connect(backup_db) as src, sqlite3.connect(restored_db) as dst:
        src.backup(dst)
    assert snapshots.schema_version(restored_db) == 1
    assert snapshots.migrate(restored_db) == 2
    events = snapshots.read_events(db_path=restored_db)
    assert len(events) == 2 and {e["timestamp_provenance"] for e in events} == {"legacy_unknown"}


def test_retry_deduplicates_without_deleting_unchanged_distinct_fetches(tmp_path):
    db = tmp_path / "dedupe.sqlite"
    src_ts = datetime(2026, 10, 13, 11, 0, tzinfo=snapshots.IST)
    rec = ipo({"sub_total": val(3.0, source_timestamp=src_ts, unit="x")}, symbol="HDFIRE", exchange="NSE",
              exchange_id="HDFIRE")

    assert snapshots.record([rec], day=OPEN, taken_at=datetime(2026, 10, 13, 5, 35, tzinfo=timezone.utc),
                            fetch_id="fetch-1", db_path=db) == 1
    # Exact retry of fetch-1 even 30 seconds later deduplicates to 0 new inserts.
    assert snapshots.record([rec], day=OPEN, taken_at=datetime(2026, 10, 13, 5, 35, 30, tzinfo=timezone.utc),
                            fetch_id="fetch-1", db_path=db) == 0
    # Distinct fetch-2 with unchanged value 3.0 is preserved as a separate event.
    assert snapshots.record([rec], day=OPEN, taken_at=datetime(2026, 10, 13, 6, 0, tzinfo=timezone.utc),
                            fetch_id="fetch-2", db_path=db) == 1

    events = snapshots.read_events(db_path=db)
    assert len(events) == 2
    assert [e["fetch_id"] for e in events] == ["fetch-1", "fetch-2"]
    assert events[0]["exchange"] == "NSE" and events[0]["exchange_id"] == "HDFIRE"
    assert events[0]["timestamp_provenance"] == "source_and_observed"
    assert events[0]["source_time"] == "2026-10-13T05:30:00.000000+00:00"


def test_out_of_order_corrections_and_earlier_asof_isolation(tmp_path):
    db = tmp_path / "asof.sqlite"
    day1 = date(2026, 10, 13)
    day2 = date(2026, 10, 14)
    t_day1_eod = datetime(2026, 10, 13, 11, 35, tzinfo=timezone.utc)   # 17:05 IST Day 1
    t_day2_eod = datetime(2026, 10, 14, 11, 35, tzinfo=timezone.utc)   # 17:05 IST Day 2
    t_corr = datetime(2026, 10, 14, 13, 0, tzinfo=timezone.utc)        # 18:30 IST Day 2 correction for Day 1
    # Intentionally record Day 2 BEFORE Day 1, and then Day 1 correction carrying Day 1 source_time.
    src_d1 = datetime(2026, 10, 13, 17, 0, tzinfo=snapshots.IST)
    src_d2 = datetime(2026, 10, 14, 17, 0, tzinfo=snapshots.IST)
    assert snapshots.record([ipo({"sub_total": val(6.0, source_timestamp=src_d2)})],
                            day=day2, taken_at=t_day2_eod, fetch_id="f-d2", db_path=db) == 1
    assert snapshots.record([ipo({"sub_total": val(3.0, source_timestamp=src_d1)})],
                            day=day1, taken_at=t_day1_eod, fetch_id="f-d1", db_path=db) == 1
    assert snapshots.record([ipo({"sub_total": val(3.4, source_timestamp=src_d1)})],
                            day=day1, taken_at=t_corr, fetch_id="f-corr", revision_id="corr-1",
                            event_kind="correction", db_path=db) == 1

    base = ipo()
    # Earlier query at Day 1 EOD cannot see Day 2 or the later correction.
    assert snapshots.day_figures([base], as_of=t_day1_eod, db_path=db)["hd fire protect"] == {1: {"sub_total": 3.0}}
    # Earlier query at Day 2 EOD (before t_corr) cannot see the later Day 1 correction.
    assert snapshots.day_figures([base], as_of=t_day2_eod, db_path=db)["hd fire protect"] == {
        1: {"sub_total": 3.0}, 2: {"sub_total": 6.0},
    }
    # Query at/after t_corr sees the Day 1 correction while Day 2 stays intact.
    assert snapshots.day_figures([base], as_of=t_corr, db_path=db)["hd fire protect"] == {
        1: {"sub_total": 3.4}, 2: {"sub_total": 6.0},
    }
    latest_before = snapshots.latest_as_of(as_of=t_day2_eod, db_path=db)
    latest_after = snapshots.latest_as_of(as_of=t_corr, db_path=db)
    assert latest_before[("hd fire protect", "2026-10-13", "sub_total")]["value"] == 3.0
    assert latest_after[("hd fire protect", "2026-10-13", "sub_total")]["value"] == 3.4
    assert len(snapshots.read_events(as_of=t_corr, db_path=db)) == 3


def test_extended_sessions_holidays_and_late_arrivals(tmp_path):
    db = tmp_path / "sessions.sqlite"
    fri = date(2026, 10, 9)
    mon_holiday = date(2026, 10, 12)
    tue = date(2026, 10, 13)
    wed = date(2026, 10, 14)
    thu_ext = date(2026, 10, 15)  # extended beyond 3 days (Day 4 with Monday holiday)
    ext_issue = ipo(open_date=fri, close_date=thu_ext)

    # Day 2 evening extended hours (18:15 IST = 12:45 UTC)
    t_ext_hrs = datetime(2026, 10, 13, 12, 45, tzinfo=timezone.utc)
    # Day 3 reading arriving late on Thursday morning (09:30 IST = 04:00 UTC)
    t_late = datetime(2026, 10, 15, 4, 0, tzinfo=timezone.utc)
    # Day 4 extended session close (17:10 IST = 11:40 UTC)
    t_day4 = datetime(2026, 10, 15, 11, 40, tzinfo=timezone.utc)

    snapshots.record([ipo({"sub_total": val(2.0)}, open_date=fri, close_date=thu_ext)],
                     day=tue, taken_at=t_ext_hrs, fetch_id="f1", holidays={mon_holiday}, db_path=db)
    snapshots.record([ipo({"sub_total": val(4.5)}, open_date=fri, close_date=thu_ext)],
                     day=wed, taken_at=t_late, fetch_id="f2", event_kind="late_arrival",
                     holidays={mon_holiday}, db_path=db)
    snapshots.record([ipo({"sub_total": val(7.0)}, open_date=fri, close_date=thu_ext)],
                     day=thu_ext, taken_at=t_day4, fetch_id="f3", holidays={mon_holiday}, db_path=db)

    events = snapshots.read_events(db_path=db)
    assert [(e["session_ist"], e["session_day"]) for e in events] == [
        ("day2_extended_hours", 2),
        ("day3_late_arrival", 3),
        ("day4_extended_close", 4),
    ]
    # Before late arrival, Day 3 is invisible; after t_day4, all three days reflect the holiday shift.
    assert snapshots.day_figures([ext_issue], as_of=t_ext_hrs, holidays={mon_holiday}, db_path=db) == {
        "hd fire protect": {2: {"sub_total": 2.0}}
    }
    assert snapshots.day_figures([ext_issue], as_of=t_day4, holidays={mon_holiday}, db_path=db) == {
        "hd fire protect": {2: {"sub_total": 2.0}, 3: {"sub_total": 4.5}, 4: {"sub_total": 7.0}}
    }


def test_lifecycle_double_replay_and_immutable_parquet_export(tmp_path, lifecycle_data, lifecycle_events):
    db1, db2 = tmp_path / "r1.sqlite", tmp_path / "r2.sqlite"
    for db in (db1, db2):
        for ev, item in lifecycle_events:
            if not ev.get("record_snapshot"):
                continue
            snapshots.record(
                [item],
                day=date.fromisoformat(ev["today"]),
                taken_at=datetime.fromisoformat(ev["observed_at_utc"]),
                fetch_id=ev["event_id"],
                db_path=db,
            )

    exp1 = snapshots.export_parquet(
        tmp_path / "export1",
        snapshot_date=date(2026, 11, 12),
        as_of=datetime(2026, 11, 12, 6, 0, tzinfo=timezone.utc),
        expected_sessions=[(lifecycle_data["issue"]["ipo_id"], date(2026, 11, 9), date(2026, 11, 12))],
        holidays={date(2026, 11, 12)},
        db_path=db1,
    )
    exp2 = snapshots.export_parquet(
        tmp_path / "export2",
        snapshot_date=date(2026, 11, 12),
        as_of=datetime(2026, 11, 12, 6, 0, tzinfo=timezone.utc),
        expected_sessions=[(lifecycle_data["issue"]["ipo_id"], date(2026, 11, 9), date(2026, 11, 12))],
        holidays={date(2026, 11, 12)},
        db_path=db2,
    )

    assert exp1.rows_sha256 == exp2.rows_sha256
    assert exp1.row_count == exp2.row_count > 0
    assert exp1.parquet_sha256 == hashlib.sha256(exp1.parquet_path.read_bytes()).hexdigest()
    assert not exp1.manifest["parquet_file"].startswith("/")
    assert exp1.manifest["provenance_counts"] == {"observed_only": exp1.row_count}
    assert exp1.manifest["coverage_gaps"] == [
        {
            "session_date": "2026-11-12",
            "ipo_id": lifecycle_data["issue"]["ipo_id"],
            "session_ist": "holiday",
            "status": "holiday",
            "source": "",
            "reason": "market holiday",
        }
    ]
    df1 = pd.read_parquet(exp1.parquet_path)
    df2 = pd.read_parquet(exp2.parquet_path)
    pd.testing.assert_frame_equal(df1, df2)
    assert list(df1.columns) == list(snapshots.EXPORT_COLS)
    # True zero survived export; missing category never became 0.
    assert ((df1["category"] == "sub_qib") & (df1["session_day"] == 1) & (df1["value"] == 0.0)).any()
    assert not (df1["category"] == "sub_employee").any()

    # Immutable export refuses to overwrite existing snapshot or manifest.
    with pytest.raises(FileExistsError, match="already exists"):
        snapshots.export_parquet(tmp_path / "export1", snapshot_date=date(2026, 11, 12), db_path=db1)


def test_export_reports_missed_trading_session_gap_and_coverage_ledger(tmp_path):
    db = tmp_path / "gaps.sqlite"
    snapshots.record([ipo({"sub_total": val(1.2)})], day=date(2026, 10, 13),
                     taken_at=datetime(2026, 10, 13, 11, 35, tzinfo=timezone.utc), fetch_id="f-d1", db_path=db)
    snapshots.record_coverage(
        [{"session_date": "2026-10-13", "ipo_id": "hd fire protect", "session_ist": "day1_close",
          "status": "captured", "source": "nse", "recorded_at": datetime(2026, 10, 13, 11, 35, tzinfo=timezone.utc),
          "fetch_id": "f-d1"}],
        db_path=db,
    )
    res = snapshots.export_parquet(
        tmp_path / "exp",
        snapshot_date=date(2026, 10, 15),
        expected_sessions=[("hd fire protect", date(2026, 10, 13), date(2026, 10, 15))],
        db_path=db,
    )
    missed = [g for g in res.manifest["coverage_gaps"] if g["status"] == "missed"]
    assert [g["session_date"] for g in missed] == ["2026-10-14", "2026-10-15"]
    manifest_disk = json.loads(res.manifest_path.read_text(encoding="utf-8"))
    assert manifest_disk["parquet_sha256"] == res.parquet_sha256


def test_parsers_and_fetch_all_populate_exchange_and_source_time_provenance(monkeypatch):
    fetched_at = datetime(2026, 10, 15, 12, 0, tzinfo=timezone.utc)
    nse_subs = nse.parse_bid_details(json.loads(fixture_text("nse_bid_details_hdfire.json")), "HDFIRE", fetched_at)
    assert all(v.source_timestamp is not None and v.unit == "x" for v in nse_subs.values())
    nse_no_time = nse.parse_bid_details({"data": [{"srNo": None, "category": "Total", "noOfTime": "1.5"}]}, "X", fetched_at)
    assert nse_no_time["sub_total"].source_timestamp is None

    cg_ipo = chittorgarh.parse_detail(fixture_text("chittorgarh_tonbo_open.html"))
    assert cg_ipo.exchange == "BSE,NSE"
    assert cg_ipo.sub["sub_qib"].source_timestamp is not None

    rec = ipo({"sub_total": nse_subs["sub_total"]}, symbol="HDFIRE", exchange="NSE", exchange_id="HDFIRE")
    monkeypatch.setattr(merge.nse, "fetch", lambda: [rec])
    monkeypatch.setattr(merge.chittorgarh, "fetch", lambda: [])
    monkeypatch.setattr(merge, "_today", lambda: date(2026, 10, 15))
    merge.fetch_all(use_cache=False)

    events = snapshots.read_events()
    assert len(events) == 1
    assert events[0]["exchange"] == "NSE" and events[0]["exchange_id"] == "HDFIRE"
    assert events[0]["timestamp_provenance"] == "source_and_observed"
    assert events[0]["source_time"] is not None
    cov = snapshots.read_coverage()
    assert cov and cov[0]["ipo_id"] == "hd fire protect"


def test_collection_readiness_dry_run_verifies_db_backup_and_dataset_without_network(tmp_path, monkeypatch):
    from ipo_radar.data.label_audit import write_audited_training_parquet
    from ipo_radar.live import _http
    from model_synth import make_ipos

    monkeypatch.setattr(_http, "MIN_INTERVAL_S", 1.0)
    db = tmp_path / "state.sqlite"
    bak_dir = tmp_path / "backups"
    bak_dir.mkdir()
    _create_v1_db(db)
    bak = bak_dir / "state.sqlite.pre.bak"
    with sqlite3.connect(db) as src, sqlite3.connect(bak) as dst:
        src.backup(dst)
    assert snapshots.migrate(db) == 2

    ipos_path = tmp_path / "ipos.audited-v2.parquet"
    write_audited_training_parquet(make_ipos(n_per_year=10, years=[2024, 2025], seed=1), ipos_path)

    report = snapshots.check_collection_readiness(db_path=db, backup_dir=bak_dir, ipos_path=ipos_path)
    assert report["ready"] is True, report["checks"]
    assert report["dry_run"] is True and report["network_calls"] == 0
    assert report["live_collection_started"] is False
    assert report["snapshot_stats"]["schema_version"] == 2
    assert report["snapshot_stats"]["coverage_rows"] == 0
    assert all(c["ok"] for c in report["checks"])
