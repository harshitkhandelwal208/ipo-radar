"""Isolated checks for the independent observation-only ledger."""
from datetime import datetime, timedelta, timezone
import hashlib
import json
import sqlite3

import pandas as pd
import pytest

from ipo_radar.live import observation_store as store

NOW = datetime(2026, 12, 14, 7, tzinfo=timezone.utc)


def row(value=0.0, source_time=None, **extra):
    return dict(ipo_id="IN_MAIN:TEST", category="sub_total", value=value,
                source_time=source_time or NOW - timedelta(minutes=1),
                semantic_scope="nse_single_exchange", exchange="NSE", segment="IN_MAIN",
                denominator_scope="nse_book", anchor_scope="included", **extra)


def write(db, fetch="one", rows=None, observed=NOW, **extra):
    return store.record_provider_cycle(provider="nse", fetch_id=fetch, observed_at=observed,
                                      rows=[row()] if rows is None else rows, db_path=db, **extra)


def test_missing_reads_never_initialize(tmp_path):
    db = tmp_path / "missing" / "observations.sqlite"
    assert store.history(db_path=db) == []
    assert store.coverage(db_path=db) == []
    assert not store.status(db_path=db)["exists"]
    assert not store.verify(db_path=db)["verified"]
    assert not db.parent.exists()


def test_atomic_dedupe_revision_late_arrival_and_pit(tmp_path):
    db = tmp_path / "observations.sqlite"
    result = write(db)
    assert result["inserted_rows"] == 1
    assert write(db)["deduplicated"]
    with pytest.raises(ValueError, match="conflicting"):
        write(db, rows=[row(9)])
    assert write(db, "two", observed=NOW + timedelta(minutes=1))["coverage"]["duplicate_rows"] == 1
    assert write(db, "three", rows=[row(2)], observed=NOW + timedelta(minutes=2))["coverage"]["revision_rows"] == 1
    assert write(db, "four", rows=[row(1, NOW - timedelta(hours=1))], observed=NOW + timedelta(minutes=3))["coverage"]["late_arrival_rows"] == 1
    assert [r["value"] for r in store.history(db_path=db, as_of=NOW)] == [0.0]
    assert len(store.history(db_path=db)) == 3
    assert len(store.coverage(db_path=db)) == 4
    assert store.verify(db_path=db)["verified"]
    conn = sqlite3.connect(db)
    with pytest.raises(sqlite3.IntegrityError, match="immutable"):
        conn.execute(f"UPDATE {store.TABLE} SET value=8")
    conn.close()
    assert db.stat().st_mode & 0o777 == 0o600


def test_invalid_rejected_without_manufacturing_zero_and_failure_coverage(tmp_path):
    db = tmp_path / "observations.sqlite"
    missing = row()
    missing["source_time"] = None
    result = write(db, rows=[row(None), row(float("inf")), row(source_time=NOW + timedelta(seconds=1)), missing])
    assert result["coverage"]["rejected_rows"] == 4
    assert not store.history(db_path=db)
    failed = write(db, "outage", rows=[], provider_state="UNAVAILABLE", failure_reason="timeout")
    assert failed["coverage"]["provider_failed"]
    assert store.status(db_path=db)["provider_failures"] == 1


def test_cycle_rolls_back_all_rows_and_coverage_on_exception(tmp_path):
    db = tmp_path / "observations.sqlite"
    write(db)
    with pytest.raises(ValueError, match="event_kind"):
        write(db, "bad", rows=[row(3), row(4, event_kind="invalid")])
    assert len(store.history(db_path=db)) == 1
    assert len(store.coverage(db_path=db)) == 1


def test_provenance_export_and_readonly_bytes(tmp_path):
    db = tmp_path / "observations.sqlite"
    write(db, rows=[row(stable_identity={"verified": True, "ipo_id": "TEST"},
                        provider_ipo_id="exchange-key", original_source_timestamp="2026-12-14 12:29 IST",
                        parser_version="fixture-v1", source_fingerprint="raw-hash",
                        payload={"quantity": None}, provenance={"origin": "fixture"})])
    before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in tmp_path.iterdir()}
    assert store.status(db_path=db)["row_count"] == 1
    assert store.coverage(db_path=db, provider="other") == []
    assert store.history(db_path=db, start_date="2026-12-15") == []
    assert store.verify(db_path=db)["verified"]
    assert {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in tmp_path.iterdir()} == before
    result = store.export_parquet(tmp_path / "exports", db_path=db, tag="fixture", provider="nse")
    manifest = json.loads(result["manifest_path"].read_text())
    assert manifest["row_count"] == 1
    assert hashlib.sha256(result["parquet_path"].read_bytes()).hexdigest() == manifest["parquet_sha256"]
    exported = pd.read_parquet(result["parquet_path"])
    assert exported.iloc[0]["source_fingerprint"] == "raw-hash"
    assert json.loads(exported.iloc[0]["payload"]) == {"quantity": None}
    assert manifest["coverage"][0]["provider"] == "nse"
    with pytest.raises(FileExistsError):
        store.export_parquet(tmp_path / "exports", db_path=db, tag="fixture")


def test_tamper_detected(tmp_path):
    db = tmp_path / "observations.sqlite"
    write(db)
    with sqlite3.connect(db) as conn:
        conn.execute(f"DROP TRIGGER {store.TABLE}_no_update")
        conn.execute(f"UPDATE {store.TABLE} SET record_json=replace(record_json, 'nse_book', 'altered')")
    assert not store.verify(db_path=db)["verified"]


def test_independent_provider_cycles_and_semantics(tmp_path):
    db = tmp_path / "observations.sqlite"
    write(db)
    store.record_provider_cycle(provider="chittorgarh", fetch_id="failed", observed_at=NOW,
                                rows=[], provider_state="STALE", failure_reason="stale_data", db_path=db,
                                coverage_details={"IN_MAIN": {"missing": 4}, "BSE_only": {"missing": 1}})
    store.record_provider_cycle(provider="chittorgarh", fetch_id="fresh", observed_at=NOW,
                                rows=[{**row(5), "semantic_scope": "consolidated"}], db_path=db)
    assert store.history(db_path=db, provider="nse")[0]["semantic_scope"] == "nse_single_exchange"
    assert store.history(db_path=db, provider="chittorgarh")[0]["semantic_scope"] == "consolidated"
    assert len(store.coverage(db_path=db, provider="chittorgarh")) == 2
    assert not (tmp_path / "state.sqlite").exists()
    assert not (tmp_path / "research_ledger.sqlite").exists()


def test_return_to_prior_value_is_new_correction(tmp_path):
    db = tmp_path / "observations.sqlite"
    write(db, "a", rows=[row(1)])
    write(db, "b", rows=[row(2)], observed=NOW + timedelta(minutes=1))
    result = write(db, "a-again", rows=[row(1)], observed=NOW + timedelta(minutes=2))
    assert result["coverage"]["revision_rows"] == 1
    assert [r["value"] for r in store.history(db_path=db)] == [1.0, 2.0, 1.0]
    assert write(db, "a-retry", rows=[row(1)], observed=NOW + timedelta(minutes=3))["coverage"]["duplicate_rows"] == 1
    assert store.verify(db_path=db)["verified"]


def test_acquisition_mode_isolates_live_from_injected_and_status_aggregates(tmp_path, monkeypatch):
    db = tmp_path / "observations.sqlite"
    write(db, "injected", coverage_details={"acquisition_mode": "injected_provider", "rejected_rows": 3})
    live = write(db, "live", coverage_details={"acquisition_mode": "live_http", "rejected_rows": 2})
    assert live["inserted_rows"] == 1
    assert {r["acquisition_mode"] for r in store.history(db_path=db)} == {"injected_provider", "live_http"}
    # status must aggregate in SQLite, without loading historical records.
    monkeypatch.setattr(store, "history", lambda **_: pytest.fail("status loaded full history"))
    monkeypatch.setattr(store, "coverage", lambda **_: pytest.fail("status loaded full coverage"))
    result = store.status(db_path=db)
    assert result["rejected_rows"] == 5
    provider = result["provider_overview"]["nse"]
    assert provider["unique_ipos"] == 1
    assert provider["row_count"] == 2
    assert provider["segments"] == ["IN_MAIN"]
    assert provider["segment_counts"]["IN_MAIN"]["row_count"] == 2
    assert provider["rejected_rows"] == 5
    exported = store.export_parquet(tmp_path / "export", db_path=db)
    assert set(pd.read_parquet(exported["parquet_path"])["acquisition_mode"]) == {"injected_provider", "live_http"}
