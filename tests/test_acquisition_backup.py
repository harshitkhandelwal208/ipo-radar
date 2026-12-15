"""Offline acquisition backups use only isolated temporary SQLite databases."""
import hashlib
import json
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone

import pytest

from ipo_radar.live import backup, filing_import, observation_store, snapshots


def seed(tmp_path):
    config = tmp_path / "private"
    config.mkdir(mode=0o700)
    pdf = b"%PDF-1.4\nfixture\n%%EOF\n"
    (tmp_path / "filing.pdf").write_bytes(pdf)
    manifest = dict(schema_version=1, ipo_id="TEST", issuer_name="Test Limited",
                    filing_type="DRHP", source_url="https://www.sebi.gov.in/test.pdf",
                    pdf_path="filing.pdf", sha256=hashlib.sha256(pdf).hexdigest(),
                    published_at="2026-01-01T00:00:00Z",
                    issue_terms={"lot_size": {"value": 15, "unit": "shares", "page": 1}})
    path = tmp_path / "filing.json"
    for kind in ("DRHP", "RHP"):
        manifest["filing_type"] = kind
        path.write_text(json.dumps(manifest))
        filing_import.import_filing(path, config_dir=config, apply=True)
    now = datetime(2026, 12, 14, tzinfo=timezone.utc)
    for index, value in enumerate((1, 2)):
        observation_store.record_provider_cycle(
            provider="nse", fetch_id=str(index), observed_at=now + timedelta(minutes=index),
            rows=[dict(ipo_id="TEST", category="sub_total", value=value,
                       source_time=now - timedelta(minutes=1), semantic_scope="nse_single_exchange",
                       exchange="NSE", segment="IN_MAIN", denominator_scope="nse_book", anchor_scope="included")],
            db_path=config / "observation_store.sqlite")
    return config


def bundle(config):
    result = backup.create_private_backup(config_dir=config)
    return result, config / "backups" / result["bundle_name"]


def test_optional_missing_preserves_legacy_and_dry_run(tmp_path):
    config = tmp_path / "private"
    config.mkdir()
    snapshots.migrate(config / "state.sqlite")
    dry = backup.create_private_backup(config_dir=config, dry_run=True)
    assert [row["label"] for row in dry["planned_databases"]] == ["state_db", "research_db", "scheduler_db"]
    assert not (config / "backups").exists()
    result, path = bundle(config)
    assert set(result["databases"]) == {"state_db"}
    assert result["skipped_absent"] == ["research_db", "scheduler_db"]
    assert backup.verify_backup_restore(config_dir=config, backup_bundle=path)["verified"]
    assert not (config / "observation_store.sqlite").exists()
    assert not (config / "filing_import.sqlite").exists()


def test_optional_wal_backup_counts_metadata_and_isolated_restore(tmp_path):
    config = seed(tmp_path)
    live_paths = [config / name for name in ("observation_store.sqlite", "filing_import.sqlite")]
    # Keep WAL connections alive so both backups must consume uncheckpointed frames.
    with closing(sqlite3.connect(live_paths[0])) as obs, closing(sqlite3.connect(live_paths[1])) as filing:
        for conn in (obs, filing):
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("CREATE TABLE wal_marker(value TEXT)")
            conn.execute("INSERT INTO wal_marker VALUES('retained')")
            conn.commit()
        result, path = bundle(config)
        before = {p.name: p.read_bytes() for p in live_paths}
        verified = backup.verify_backup_restore(config_dir=config, backup_bundle=path)
        assert verified["verified"], verified
        assert verified["isolated_temp_restore"] and not verified["mutated_live_storage"]
        assert {p.name: p.read_bytes() for p in live_paths} == before
    assert set(result["databases"]) == {"observation_db", "filing_db"}
    assert result["databases"]["observation_db"]["counts"] == {
        "provider_observations": 2, "provider_observation_cycles": 2}
    assert result["databases"]["filing_db"]["counts"] == {"filings": 2}
    for label, spec in result["databases"].items():
        archive = path / spec["backup_filename"]
        assert archive.stat().st_mode & 0o777 == 0o600
        assert hashlib.sha256(archive.read_bytes()).hexdigest() == spec["sha256"]
        with closing(sqlite3.connect(archive)) as conn:
            assert conn.execute("SELECT value FROM wal_marker").fetchone()[0] == "retained"
        assert verified["restored_databases"][label]["acquisition_verified"]
    with closing(sqlite3.connect(path / "filing_import.sqlite.bak")) as conn:
        records = [json.loads(r[0]) for r in conn.execute("SELECT record_json FROM filings ORDER BY revision")]
    assert [r["revision"] for r in records] == [1, 2]
    assert all(r["received_at"] <= r["available_at"] and r["acquisition_mode"] == "local_operator_import" for r in records)


@pytest.mark.parametrize("corruption", ["pdf", "manifest", "revision", "observation", "archive", "counts"])
def test_corruption_detected_even_with_recomputed_archive_hash(tmp_path, corruption):
    config = seed(tmp_path)
    _, path = bundle(config)
    manifest_path = path / backup.BACKUP_MANIFEST_NAME
    manifest = json.loads(manifest_path.read_text())
    label = "observation_db" if corruption == "observation" else "filing_db"
    archive = path / manifest["databases"][label]["backup_filename"]
    if corruption == "archive":
        archive.write_bytes(archive.read_bytes() + b"tamper")
    elif corruption == "counts":
        manifest["databases"][label]["counts"]["filings"] = 99
    else:
        with closing(sqlite3.connect(archive)) as conn:
            if corruption == "observation":
                conn.execute("DROP TRIGGER provider_observations_no_update")
                conn.execute("UPDATE provider_observations SET checksum='bad'")
            else:
                conn.execute("DROP TRIGGER filings_no_update")
                if corruption == "pdf":
                    conn.execute("UPDATE filings SET pdf=? WHERE revision=1", (b"changed",))
                elif corruption == "manifest":
                    conn.execute("UPDATE filings SET record_json=json_set(record_json,'$.issuer_name','Changed') WHERE revision=1")
                else:
                    conn.execute("UPDATE filings SET revision=3, record_json=json_set(record_json,'$.revision',3) WHERE revision=2")
            conn.commit()
        manifest["databases"][label]["sha256"] = hashlib.sha256(archive.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest))
    result = backup.verify_backup_restore(config_dir=config, backup_bundle=path)
    assert not result["verified"]
    assert result["errors"]
