"""No network or real-store access; manual BSE data is isolated in temporary paths."""
import csv
from datetime import datetime, timezone
import hashlib
import json
import sqlite3

import pytest

from ipo_radar.live import bse_import as bse, observation_store as store


def fixture(tmp_path, rows=None, **changes):
    row = dict(ipo_id="TEST", exchange_id="BSE123", segment="IN_MAIN", category="qib",
               source_timestamp="2026-01-01T12:30:00+05:30", session_date_ist="2026-01-01",
               semantic_scope="bse_exchange_only", quantity_bid="100", quantity_offered="100",
               denominator_scope="bse_book", anchor_scope="excluded",
               source_url="https://www.bseindia.com/ipo/test")
    row.update(changes)
    path = tmp_path / "bse.csv"
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        writer.writeheader()
        writer.writerows(rows if rows is not None else [row])
    return path


def test_preview_no_writes_and_explicit_provenance(tmp_path):
    config = tmp_path / "private"
    path = fixture(tmp_path)
    result = bse.import_bse(path, config_dir=config)
    assert result["status"] == "dry_run" and not result["mutated"]
    assert result["source_file_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert result["rows"][0]["value"] == 1.0
    assert result["rows"][0]["acquisition_mode"] == "local_import"
    assert result["rows"][0]["anchor_scope"] == "excluded"
    assert not config.exists()
    json.dumps(result, allow_nan=False)


def test_apply_immutable_file_replay_actual_availability_and_scope(tmp_path):
    config = tmp_path / "private"
    path = fixture(tmp_path)
    before = datetime.now(timezone.utc)
    result = bse.import_bse(path, config_dir=config, apply=True)
    assert result["status"] == "imported"
    assert result["collection"]["coverage"]["provider_state"] == "LOCAL_IMPORT"
    db = config / "observation_store.sqlite"
    rows = store.history(db_path=db, provider="bse")
    assert len(rows) == 1
    assert datetime.fromisoformat(rows[0]["available_at_utc"]) >= before
    assert rows[0]["session_date_ist"] == "2026-01-01"
    assert rows[0]["quantity_bid"] == 100
    assert rows[0]["quantity_unit"] == "shares"
    assert rows[0]["source_file_sha256"] == result["source_file_sha256"]
    original = db.read_bytes()
    repeated = bse.import_bse(path, config_dir=config, apply=True)
    assert repeated["status"] == "duplicate"
    assert db.read_bytes() == original
    assert len(store.coverage(db_path=db, provider="bse")) == 1
    assert store.verify(db_path=db)["verified"]
    assert set(p.name for p in config.iterdir()) == {"observation_store.sqlite"}
    assert config.stat().st_mode & 0o777 == 0o700
    assert db.stat().st_mode & 0o777 == 0o600


def test_unchanged_multiple_changed_quantities_is_revision(tmp_path):
    config = tmp_path / "private"
    bse.import_bse(fixture(tmp_path), config_dir=config, apply=True)
    bse.import_bse(fixture(tmp_path, quantity_bid="200", quantity_offered="200"), config_dir=config, apply=True)
    db = config / "observation_store.sqlite"
    records = store.history(db_path=db, provider="bse")
    assert [r["value"] for r in records] == [1.0, 1.0]
    assert [r["quantity_bid"] for r in records] == [100, 200]
    assert records[1]["event_kind"] == "correction"
    assert store.verify(db_path=db)["verified"]
    with sqlite3.connect(db) as conn:
        with pytest.raises(sqlite3.IntegrityError, match="immutable"):
            conn.execute("DELETE FROM provider_observations")


@pytest.mark.parametrize("change", [
    {"ipo_id": ""}, {"exchange_id": ""}, {"segment": "SME"}, {"category": ""},
    {"semantic_scope": "nse_single_exchange"}, {"quantity_bid": ""},
    {"quantity_bid": "1.0"}, {"quantity_bid": "-1"}, {"quantity_bid": "1,000"},
    {"quantity_offered": "0"}, {"quantity_offered": "unknown"},
    {"denominator_scope": ""}, {"anchor_scope": ""},
    {"source_timestamp": "2026-01-01T12:30:00"},
    {"source_timestamp": "2999-01-01T12:30:00+05:30"},
    {"session_date_ist": "2026-01-02"},
    {"source_url": "https://localhost/ipo/test"},
    {"subscription_multiple": "NaN"}, {"subscription_multiple": "2.0"},
])
def test_strict_atomic_validation(tmp_path, change):
    config = tmp_path / "private"
    with pytest.raises(ValueError):
        bse.import_bse(fixture(tmp_path, **change), config_dir=config, apply=True)
    assert not config.exists()


def test_invalid_second_row_rejects_entire_file(tmp_path):
    config = tmp_path / "private"
    path = fixture(tmp_path)
    row = list(csv.DictReader(path.open()))[0]
    bad = dict(row, category="rii", quantity_offered="0")
    with pytest.raises(ValueError):
        bse.import_bse(fixture(tmp_path, rows=[row, bad]), config_dir=config, apply=True)
    assert not config.exists()
    with pytest.raises(ValueError, match="duplicate"):
        bse.import_bse(fixture(tmp_path, rows=[row, row]), config_dir=config, apply=True)
    assert not config.exists()


def test_one_source_session_required_and_unknown_scope_preserved(tmp_path):
    config = tmp_path / "private"
    path = fixture(tmp_path)
    row = list(csv.DictReader(path.open()))[0]
    other = dict(row, category="rii", source_timestamp="2026-01-02T12:30:00+05:30", session_date_ist="2026-01-02")
    with pytest.raises(ValueError, match="exactly one"):
        bse.import_bse(fixture(tmp_path, rows=[row, other]), config_dir=config, apply=True)
    result = bse.import_bse(fixture(tmp_path, semantic_scope="unknown", denominator_scope="unknown", anchor_scope="unknown", quantity_bid="0"), config_dir=config, apply=True)
    assert result["rows"][0]["value"] == 0.0
    assert result["rows"][0]["semantic_scope"] == "unknown"
    assert result["rows"][0]["denominator_scope"] == "unknown"


def test_symlink_input_and_storage_refused(tmp_path):
    config = tmp_path / "private"
    path = fixture(tmp_path)
    alias = tmp_path / "alias.csv"
    alias.symlink_to(path)
    with pytest.raises(ValueError, match="symlink"):
        bse.import_bse(alias, config_dir=config, apply=True)
    config.symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        bse.import_bse(path, config_dir=config, apply=True)


def test_invalid_headers_and_excess_cells_refused(tmp_path):
    path = fixture(tmp_path)
    original = path.read_text()
    path.write_text(original.replace("ipo_id,", "ipo_id,ipo_id,", 1))
    with pytest.raises(ValueError, match="headers"):
        bse.import_bse(path, config_dir=tmp_path / "private", apply=True)
    path.write_text(original.rstrip() + ",extra\n")
    with pytest.raises(ValueError, match="excess"):
        bse.import_bse(path, config_dir=tmp_path / "private", apply=True)


def test_same_instant_different_offset_is_duplicate_key(tmp_path):
    path = fixture(tmp_path)
    row = list(csv.DictReader(path.open()))[0]
    other = dict(row, source_timestamp="2026-01-01T07:00:00Z")
    with pytest.raises(ValueError, match="duplicate"):
        bse.import_bse(fixture(tmp_path, rows=[row, other]), config_dir=tmp_path / "private", apply=True)
    assert not (tmp_path / "private").exists()


@pytest.mark.parametrize("change", [{"exchange_id": "BSE999"}, {"segment": "IN_SME"}])
def test_identity_conflict_in_file_and_against_stored_rows_atomic(tmp_path, change):
    config = tmp_path / "private"
    path = fixture(tmp_path)
    row = list(csv.DictReader(path.open()))[0]
    other = dict(row, category="rii", **change)
    with pytest.raises(ValueError, match="inconsistent"):
        bse.import_bse(fixture(tmp_path, rows=[row, other]), config_dir=config, apply=True)
    assert not config.exists()
    bse.import_bse(fixture(tmp_path), config_dir=config, apply=True)
    db = config / "observation_store.sqlite"
    before = db.read_bytes()
    with pytest.raises(ValueError, match="identity conflicts"):
        bse.import_bse(fixture(tmp_path, rows=[other]), config_dir=config, apply=True)
    assert db.read_bytes() == before
    assert len(store.coverage(db_path=db)) == len(store.history(db_path=db)) == 1
