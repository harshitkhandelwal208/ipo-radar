"""Offline private outcome CLI contract and storage isolation."""
from __future__ import annotations

import json
import socket
from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from ipo_radar import config
from ipo_radar.cli.app import app
from ipo_radar.live import outcomes as OC

runner = CliRunner()
CID = "IN_MAIN:CLI_SYNTH"


def invoke(*args):
    return runner.invoke(app, ["research", "outcomes", *args])


def payload(*args):
    result = invoke(*args, "--json")
    assert result.exit_code == 0, result.output or repr(result.exception)
    return json.loads(result.output)


def snapshot(root):
    return {str(p.relative_to(root)): (p.read_bytes(), p.stat().st_mtime_ns, p.stat().st_mode) for p in root.rglob("*") if p.is_file()}


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    def forbidden(*args, **kwargs):
        raise AssertionError("network forbidden")
    monkeypatch.setattr(socket, "create_connection", forbidden)
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(config, "RESEARCH_DB", tmp_path / "real-private" / "research_ledger.sqlite")
    monkeypatch.setattr(config, "CONFIG_DIR", tmp_path / "real-private")


@pytest.fixture
def database(tmp_path):
    db = tmp_path / "fixture" / "research.sqlite"
    OC.OutcomeStore(db).register_ipo(canonical_ipo_id=CID, company_name="CLI Synthetic Ltd", market_segment="IN_MAIN", issue_exchange="NSE", symbol="CLISYN", scheduled_listing_date="2026-12-08")
    return db


def observation():
    return {"provider": "nse", "canonical_ipo_id": CID, "company_name": "CLI Synthetic Ltd", "market_segment": "IN_MAIN", "exchange": "NSE", "issue_exchange": "NSE", "symbol": "CLISYN", "listing_date": "2026-12-08", "final_issue_price": 100, "px_open": 125, "source_published_utc": "2026-12-08T04:30:00+00:00", "observed_at_utc": "2026-12-08T04:35:00+00:00"}


@pytest.mark.parametrize("existing", [False, True])
def test_inspections_do_not_write(tmp_path, database, existing):
    db = database if existing else tmp_path / "missing" / "research.sqlite"
    before = snapshot(tmp_path)
    for args in [("status",), ("pending",), ("quarantine",), ("history", CID), ("reconcile", "--dry-run"), ("export", "--aggregate-only")]:
        payload(*args, "--db", str(db))
    result = invoke("verify", "--db", str(db), "--json")
    assert result.exit_code == (0 if existing else 1), result.output
    assert invoke("show", "missing", "--db", str(db)).exit_code == 1
    assert snapshot(tmp_path) == before


@pytest.mark.parametrize("suffix", ["json", "csv", "parquet"])
def test_fixture_preview_commit_idempotency_and_inspection(tmp_path, database, suffix):
    fixture = tmp_path / f"observation.{suffix}"
    if suffix == "json":
        fixture.write_text(json.dumps({"observations": [observation()]}))
    elif suffix == "csv":
        pd.DataFrame([observation()]).to_csv(fixture, index=False)
    else:
        pd.DataFrame([observation()]).to_parquet(fixture, index=False)
    before = snapshot(tmp_path)
    preview = payload("reconcile", "--fixture", str(fixture), "--dry-run", "--db", str(database))
    assert preview["mutated"] is False and preview["network_calls"] == 0
    assert preview["previews"][0]["would_action"] == "commit_initial"
    assert snapshot(tmp_path) == before
    result = payload("reconcile", "--fixture", str(fixture), "--db", str(database))
    assert result["results"][0]["status"] == "accepted"
    event_id = result["results"][0]["outcome_id"]
    duplicate = payload("reconcile", "--fixture", str(fixture), "--db", str(database))
    assert duplicate["results"][0]["status"] == "idempotent"
    before = snapshot(tmp_path)
    assert payload("show", event_id, "--db", str(database))["event"]["open_gain_pct"] == 25
    assert len(payload("history", CID, "--db", str(database))["events"]) == 1
    assert payload("pending", "--db", str(database))["pending"] == []
    assert payload("verify", "--db", str(database))["verified"]
    exported = payload("export", "--aggregate-only", "--db", str(database))
    assert exported["aggregate_only"] and CID not in json.dumps(exported)
    assert snapshot(tmp_path) == before


def test_fixture_errors_and_export_guards(tmp_path, database):
    fixture = tmp_path / "invalid.json"
    for raw in [[], {}, {"observations": "invalid"}, [{"gmp": 10}]]:
        fixture.write_text(json.dumps(raw))
        before = snapshot(tmp_path)
        assert invoke("reconcile", "--fixture", str(fixture), "--db", str(database)).exit_code == 1
        assert snapshot(tmp_path) == before
    assert invoke("reconcile", "--db", str(database)).exit_code == 1
    assert invoke("export", "--db", str(database)).exit_code == 1
    before = database.read_bytes()
    assert invoke("export", "--aggregate-only", "--out", str(database), "--db", str(database)).exit_code == 1
    assert database.read_bytes() == before
    destination = tmp_path / "aggregate.json"
    assert invoke("export", "--aggregate-only", "--out", str(destination), "--db", str(database)).exit_code == 0
    assert destination.stat().st_mode & 0o777 == 0o600
    assert json.loads(destination.read_text())["aggregate_only"]


def test_demo_all_isolated_prediction_outcome_correction_backup_restore(tmp_path):
    before = snapshot(tmp_path)
    result = payload("demo", "all")
    assert result["synthetic_demo_only"] and result["integrity_verified"]
    assert result["network_calls"] == 0 and result["history_events"] == 2
    assert result["initial_gain_pct"] == 22 and result["revised_gain_pct"] == 23
    assert result["diagnostics"]["outcomes_successfully_linked"] == 2
    assert snapshot(tmp_path) == before
    assert invoke("demo", "unknown").exit_code == 1


def test_quarantine_details_and_legacy_json_aliases(tmp_path, database):
    fixture = tmp_path / "candidate.json"
    row = observation()
    row["opening_price"] = row.pop("px_open")
    row["source_publication_utc"] = row.pop("source_published_utc")
    row["actual_observation_utc"] = row.pop("observed_at_utc")
    fixture.write_text(json.dumps([row]))
    accepted = payload("reconcile", "--fixture", str(fixture), "--db", str(database))
    assert accepted["results"][0]["action"] == "commit_initial"
    row["opening_price"] = -2
    fixture.write_text(json.dumps([row]))
    rejected = payload("reconcile", "--fixture", str(fixture), "--db", str(database))
    assert rejected["results"][0]["status"] == "quarantined"
    qid = rejected["results"][0]["quarantine_id"]
    before = snapshot(tmp_path)
    quarantine = payload("quarantine", "--ipo-id", CID, "--unresolved-only", "--db", str(database))
    assert quarantine["quarantined"][0]["quarantine_id"] == qid
    assert payload("show", qid, "--db", str(database))["kind"] == "quarantine_record"
    for args in [("quarantine",), ("pending",), ("show", qid), ("history", CID), ("status",)]:
        result = invoke(*args, "--db", str(database), "--plain")
        assert result.exit_code == 0, result.output
    assert snapshot(tmp_path) == before


def test_fixture_cannot_write_to_configured_ledger(tmp_path, database, monkeypatch):
    monkeypatch.setattr(config, "RESEARCH_DB", database)
    fixture = tmp_path / "demo.json"
    fixture.write_text(json.dumps([observation()]))
    before = snapshot(database.parent)
    for opts in ([], ["--db", str(database)]):
        result = invoke("reconcile", "--fixture", str(fixture), *opts)
        assert result.exit_code == 1 and "isolated" in result.output
    assert before == snapshot(database.parent)
