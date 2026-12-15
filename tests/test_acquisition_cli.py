"""Offline acquisition CLI integration using only temporary operator evidence."""
from __future__ import annotations

import hashlib
import csv
import json
from datetime import datetime, timezone

import pytest
from typer.testing import CliRunner

from ipo_radar import config
from ipo_radar.cli.app import app

runner = CliRunner()


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CONFIG_DIR", tmp_path / "private")
    monkeypatch.setattr(config, "CONFIG_FILE", tmp_path / "private" / "config.toml")
    from ipo_radar.live import observations, forecast_ledger, snapshots, storage

    def forbidden(*args, **kwargs):
        raise AssertionError("offline acquisition must not collect live data")

    monkeypatch.setattr(observations.nse, "fetch", forbidden)
    monkeypatch.setattr(observations.chittorgarh, "fetch", forbidden)
    monkeypatch.setattr(forecast_ledger, "_connect", forbidden)
    monkeypatch.setattr(snapshots, "_connect", forbidden)
    monkeypatch.setattr(storage, "init_storage", forbidden)


def invoke(*args, code=0):
    result = runner.invoke(app, ["research", *map(str, args), "--json"])
    assert result.exit_code == code, result.output + repr(result.exception)
    return json.loads(result.output)


def filing_fixture(tmp_path):
    pdf = tmp_path / "evidence.pdf"
    pdf.write_bytes(b"%PDF-1.4\nlocal operator evidence\n%%EOF\n")
    manifest = tmp_path / "filing.json"
    manifest.write_text(json.dumps({
        "schema_version": 1, "ipo_id": "example", "issuer_name": "Example Limited",
        "filing_type": "RHP", "source_url": "https://www.sebi.gov.in/example.pdf",
        "pdf_path": pdf.name, "sha256": hashlib.sha256(pdf.read_bytes()).hexdigest(),
        "published_at": "2026-12-14T05:00:00Z",
        "issue_terms": {"issue_price": {"value": 100, "unit": "INR", "page": 1}},
    }))
    return manifest


def test_filing_preview_apply_duplicate_and_history(tmp_path):
    path = filing_fixture(tmp_path)
    private = tmp_path / "private"
    result = invoke("acquire", "filing", path, "--config-dir", private)
    assert result["status"] == "dry_run"
    assert not private.exists()
    assert invoke("acquire", "filing-history", "--ipo-id", "example", "--config-dir", private)["count"] == 0
    assert not private.exists()
    result = invoke("acquire", "filing", path, "--config-dir", private, "--apply")
    assert result["status"] == "imported"
    before = {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in private.iterdir() if p.is_file()}
    history = invoke("acquire", "filing-history", "--ipo-id", "example", "--config-dir", private)
    assert history["count"] == 1
    assert history["records"][0]["transcription"] == "operator_transcribed"
    assert history["read_only"] is True
    assert {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in private.iterdir() if p.is_file()} == before
    assert invoke("acquire", "filing", path, "--config-dir", private, "--apply")["status"] == "duplicate"
    assert {p.name for p in private.iterdir()} == {"filing_import.sqlite"}


@pytest.mark.parametrize("command", ["bse", "filing"])
def test_missing_input_exits_with_redacted_diagnostic_without_writes(tmp_path, command):
    private = tmp_path / "private"
    result = invoke("acquire", command, "/home/private-user/missing.json", "--config-dir", private, code=1)
    assert result["errors"]
    assert "/home/private-user" not in json.dumps(result)
    assert result["network_calls"] == result["forecasts_generated"] == 0
    assert not private.exists()


@pytest.mark.parametrize("command", ["collect", "run-once", "run"])
def test_bse_remains_unavailable_to_live_collection(tmp_path, command):
    private = tmp_path / "private"
    result = invoke("observations", command, "--provider", "bse", "--live", "--config-dir", private, code=1)
    assert result["errors"]
    assert not private.exists()


def test_bse_history_coverage_and_mixed_payload_export(tmp_path):
    from ipo_radar.live import observation_store as store
    private = tmp_path / "private"
    row = {"ipo_id": "example", "exchange_id": "BSE123", "segment": "IN_MAIN",
           "category": "qib", "source_timestamp": "2026-01-01T12:30:00+05:30",
           "session_date_ist": "2026-01-01", "semantic_scope": "bse_exchange_only",
           "quantity_bid": "100", "quantity_offered": "100", "denominator_scope": "bse_book",
           "anchor_scope": "excluded", "source_url": "https://www.bseindia.com/ipo/example"}
    path = tmp_path / "bse.csv"
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        writer.writeheader()
        writer.writerows([row, dict(row, category="rii", quantity_bid="200")])
    preview = invoke("acquire", "bse", path, "--config-dir", private)
    assert preview["status"] == "dry_run"
    assert preview["row_count"] == 2
    assert not private.exists()
    imported = invoke("acquire", "bse", path, "--config-dir", private, "--apply")
    assert imported["status"] == "imported"
    assert imported["collection"]["coverage"]["provider_state"] == "LOCAL_IMPORT"
    before = {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in private.iterdir() if p.is_file()}
    history = invoke("observations", "history", "--ipo-id", "example", "--provider", "bse", "--config-dir", private)
    assert len(history["history"]) == 2
    assert all(r["semantic_scope"] == "bse_exchange_only" and r["acquisition_mode"] == "local_import"
               for r in history["history"])
    coverage = invoke("observations", "coverage", "--provider", "bse", "--config-dir", private)
    assert coverage["coverage"][0]["provider"] == "bse"
    assert {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in private.iterdir() if p.is_file()} == before
    assert invoke("acquire", "bse", path, "--config-dir", private, "--apply")["status"] == "duplicate"
    now = datetime(2026, 1, 1, 8, tzinfo=timezone.utc)
    store.record_provider_cycle(provider="nse", fetch_id="local", observed_at=now,
                                rows=[{"ipo_id": "example", "category": "qib", "value": 1,
                                       "source_time": now.isoformat(), "semantic_scope": "nse_single_exchange",
                                       "payload": {"metadata": {"lot_size": None}, "quantity_bid": None}}],
                                db_path=private / "observation_store.sqlite")
    output = tmp_path / "export"
    result = invoke("observations", "export", "--provider", "bse", "--config-dir", private, "--output", output)
    assert result["export"]["row_count"] == 2
    import pandas as pd
    frame = pd.read_parquet(result["export"]["parquet_path"])
    assert frame["provider"].tolist() == ["bse", "bse"]
    mixed = invoke("observations", "export", "--provider", "all", "--config-dir", private, "--output", output)
    assert mixed["export"]["row_count"] == 3
    assert {p.name for p in private.iterdir()} == {"observation_store.sqlite"}
