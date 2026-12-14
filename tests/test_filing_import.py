"""Isolated local evidence acquisition: never touches configured real stores."""
import hashlib
import json
import sqlite3
from datetime import datetime

import pytest

from ipo_radar.live import filing_import as filing

PDF = b"%PDF-1.4\noperator test document\n%%EOF\n"


def manifest(tmp_path, **updates):
    (tmp_path / "prospectus.pdf").write_bytes(PDF)
    value = dict(schema_version=1, ipo_id="IN_MAIN:TEST", issuer_name="Test Industries Limited",
                 filing_type="DRHP", source_url="https://www.sebi.gov.in/filings/test.pdf",
                 pdf_path="prospectus.pdf", sha256=hashlib.sha256(PDF).hexdigest(),
                 published_at="2026-01-01T10:30:00+05:30",
                 issue_terms={"issue_size": {"value": 100, "unit": "INR_crore", "page": 4},
                              "lot_size": {"value": 15, "unit": "shares", "page": 5}})
    value.update(updates)
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(value))
    return path


def test_dry_run_and_missing_history_never_write(tmp_path):
    config = tmp_path / "missing" / "config"
    path = manifest(tmp_path)
    before = sorted(p.name for p in tmp_path.iterdir())
    result = filing.import_filing(path, config_dir=config)
    assert result["status"] == "dry_run" and not result["mutated"]
    assert result["record"]["filing_stage"] == "draft"
    assert filing.filing_history(config_dir=config, ipo_id="IN_MAIN:TEST")["count"] == 0
    assert not config.exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == before
    json.dumps(result, allow_nan=False)


def test_immutable_revisions_replay_pdf_retention_and_actual_availability(tmp_path):
    config = tmp_path / "private"
    first = filing.import_filing(manifest(tmp_path), config_dir=config, apply=True)
    row = first["record"]
    assert datetime.fromisoformat(row["available_at"]) >= datetime.fromisoformat(row["received_at"])
    assert row["transcription"] == "operator_transcribed"
    assert not row["pdf_contents_independently_verified"]
    assert filing.import_filing(tmp_path / "manifest.json", config_dir=config, apply=True)["status"] == "duplicate"
    original_pdf = (tmp_path / "prospectus.pdf").read_bytes()
    revised = manifest(tmp_path, filing_type="RHP")
    assert filing.import_filing(revised, config_dir=config, apply=True)["record"]["revision"] == 2
    assert filing.import_filing(manifest(tmp_path), config_dir=config, apply=True)["record"]["revision"] == 3
    db = config / filing.DB_NAME
    before = db.read_bytes()
    history = filing.filing_history(config_dir=config, ipo_id="IN_MAIN:TEST")
    assert db.read_bytes() == before
    assert [r["filing_stage"] for r in history["records"]] == ["draft", "red_herring", "draft"]
    assert history["records"][0] == row
    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT pdf FROM filings LIMIT 1").fetchone()[0] == original_pdf
        with pytest.raises(sqlite3.IntegrityError, match="immutable"):
            conn.execute("DELETE FROM filings")
    assert db.stat().st_mode & 0o777 == 0o600
    assert config.stat().st_mode & 0o777 == 0o700
    assert not (config / "state.sqlite").exists()
    assert not (config / "research_ledger.sqlite").exists()


@pytest.mark.parametrize("change", [
    {"source_url": "file:///tmp/test.pdf"}, {"source_url": "https://bad host.example/test.pdf"},
    {"source_url": "https://bad%.example/test.pdf"}, {"source_url": "https://example.internal/test.pdf"}, {"source_url": "https://localhost/test.pdf"},
    {"source_url": "https://127.0.0.1/test.pdf"}, {"source_url": "https://host.example/a?token=secret"},
    {"source_url": "https://user:secret@host.example/test.pdf"},
    {"pdf_path": "../prospectus.pdf"}, {"pdf_path": "/tmp/prospectus.pdf"},
    {"pdf_path": "subdir/prospectus.pdf"}, {"pdf_path": "subdir\\prospectus.pdf"},
    {"sha256": "f" * 64}, {"issuer_name": ""}, {"ipo_id": "../TEST"},
    {"filing_type": "UNKNOWN"}, {"published_at": "2026-01-01T00:00:00"},
    {"published_at": "2999-01-01T00:00:00+00:00"},
    {"issue_terms": {}},
    {"issue_terms": {"issue_size": {"value": 100, "page": 1}}},
    {"issue_terms": {"lot_size": {"value": 15.5, "unit": "shares", "page": 1}}},
    {"issue_terms": {"issue_size": {"value": 100, "unit": "INR", "page": 0}}},
    {"issue_terms": {"issue_size": {"value": 100, "unit": "INR", "page": True}}},
    {"issue_terms": {"issue_size": {"value": float("nan"), "unit": "INR", "page": 1}}},
    {"issue_terms": {"open_date": {"value": "2026-99-99", "unit": "date", "page": 1}}},
])
def test_invalid_manifests_write_nothing(tmp_path, change):
    config = tmp_path / "private"
    with pytest.raises(filing.FilingImportError):
        filing.import_filing(manifest(tmp_path, **change), config_dir=config, apply=True)
    assert not config.exists()


def test_page_evidence_separate_and_pdf_symlink_refusal(tmp_path):
    config = tmp_path / "private"
    path = manifest(tmp_path, issue_terms={"face_value": {"value": 10, "unit": "INR"}}, page_evidence={"face_value": 1})
    assert filing.import_filing(path, config_dir=config)["record"]["issue_terms"]["face_value"]["page"] == 1
    pdf = tmp_path / "prospectus.pdf"
    pdf.rename(tmp_path / "other.pdf")
    pdf.symlink_to(tmp_path / "other.pdf")
    with pytest.raises(filing.FilingImportError, match="symlink"):
        filing.import_filing(path, config_dir=config, apply=True)
    assert not config.exists()


def test_identity_conflict_and_unsafe_storage_refused(tmp_path):
    config = tmp_path / "private"
    filing.import_filing(manifest(tmp_path), config_dir=config, apply=True)
    db = config / filing.DB_NAME
    before = db.read_bytes()
    with pytest.raises(filing.FilingImportError, match="identity"):
        filing.import_filing(manifest(tmp_path, issuer_name="Different Limited"), config_dir=config, apply=True)
    assert db.read_bytes() == before
    alias = tmp_path / "alias"
    alias.symlink_to(config, target_is_directory=True)
    with pytest.raises(filing.FilingImportError, match="symlink"):
        filing.filing_history(config_dir=alias, ipo_id="IN_MAIN:TEST")
    with pytest.raises(filing.FilingImportError, match="symlink"):
        filing.import_filing(tmp_path / "manifest.json", config_dir=alias)


def test_non_pdf_and_wrong_hash_refused(tmp_path):
    path = manifest(tmp_path)
    (tmp_path / "prospectus.pdf").write_bytes(b"not a PDF")
    with pytest.raises(filing.FilingImportError, match="PDF"):
        filing.import_filing(path, config_dir=tmp_path / "private", apply=True)


def test_duplicate_keys_and_interrupted_initialization(tmp_path):
    config = tmp_path / "private"
    config.mkdir(mode=0o700)
    db = config / filing.DB_NAME
    db.touch(mode=0o600)
    path = manifest(tmp_path)
    assert filing.filing_history(config_dir=config, ipo_id="IN_MAIN:TEST")["count"] == 0
    assert filing.import_filing(path, config_dir=config, apply=True)["status"] == "imported"
    path.write_text(path.read_text().replace('"schema_version": 1', '"schema_version": 2, "schema_version": 1'))
    with pytest.raises(filing.FilingImportError):
        filing.import_filing(path, config_dir=config, apply=True)
    assert filing.filing_history(config_dir=config, ipo_id="IN_MAIN:TEST")["count"] == 1
