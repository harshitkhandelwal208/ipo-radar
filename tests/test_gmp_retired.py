"""Task 03 regression tests: GMP retired end-to-end across HTTP, caches, bundles, CLI, alerts, and imports."""
from __future__ import annotations

import dataclasses
import importlib
import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import httpx
import joblib
import pandas as pd
import pytest
from typer.testing import CliRunner

from conftest import fixture_bytes, fixture_text
from ipo_radar import config, research
from ipo_radar.alerts import daemon
from ipo_radar.alerts.notify import Alert
from ipo_radar.alerts.state import State
from ipo_radar.cli.app import app
from ipo_radar.data import build as data_build
from ipo_radar.live import _http, health, merge
from ipo_radar.model import ModelNotTrained, kaggle_job
from ipo_radar.model import predict as P
from ipo_radar.model.bundle import Bundle, StageModels
from ipo_radar.model.features import Vocab, stage_features
from ipo_radar.schema import ALL_COLS, LiveIPO, Prediction, Sourced

REPO_ROOT = Path(__file__).resolve().parents[1]
RETIRED_GMP_HOSTS = frozenset({
    "investorgain.com", "www.investorgain.com", "webnodejs.investorgain.com",
    "ipowatch.in", "www.ipowatch.in",
    "ipopremium.in", "www.ipopremium.in",
    "ipocentral.in", "www.ipocentral.in",
})


class _DummyModel:
    def predict(self, X, pred_contrib: bool = False):
        raise AssertionError("legacy bundle inference must be refused before predict() runs")


def _install_mock_http(monkeypatch):
    seen_hosts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        host = request.url.host or ""
        seen_hosts.append(host)
        if host in RETIRED_GMP_HOSTS or any(h in host for h in ("investorgain", "ipowatch", "ipopremium", "ipocentral")):
            raise AssertionError(f"forbidden request to retired GMP host: {request.url}")
        if host == "www.nseindia.com":
            if request.url.path.startswith("/market-data/"):
                return httpx.Response(200, text="<html></html>")
            if "ipo-detail" in request.url.path or "bid" in request.url.path:
                return httpx.Response(200, json={"data": []})
            return httpx.Response(200, content=fixture_bytes("nse_ipo_current_issue.json"))
        if host == "www.chittorgarh.com":
            if request.url.path == "/robots.txt":
                return httpx.Response(200, text="User-agent: *\nAllow: /\n")
            if "report" in request.url.path:
                return httpx.Response(200, text=fixture_text("chittorgarh_list.html"))
            return httpx.Response(200, text=fixture_text("chittorgarh_tonbo_open.html"))
        if host == "ntfy.sh":
            return httpx.Response(200, text='{"healthy":true}')
        return httpx.Response(404)

    real = _http.make_client
    monkeypatch.setattr(
        _http,
        "make_client",
        lambda transport=None, user_agent=_http.BROWSER_UA: real(
            transport=httpx.MockTransport(handler), user_agent=user_agent
        ),
    )
    return seen_hosts


def _legacy_bundle(repo_bundle_like: bool = True) -> Bundle:
    st = StageModels(
        stage="pre_open",
        features=[*stage_features("pre_open"), "gmp_pct_last"] if repo_bundle_like else stage_features("pre_open"),
        q10=_DummyModel(),
        q50=_DummyModel(),
        q90=_DummyModel(),
        close_q50=None,
        clf=None,
        iso=None,
        n_open=100,
        n_close=0,
        n_by_market={"IN_MAIN": 100},
        core={},
        ranges={},
        conf={},
    )
    return Bundle(
        version="20261018-legacy",
        trained_at="2026-10-18T13:53:00+00:00",
        n_rows=100,
        stages={"pre_open": st, "pre_listing": dataclasses.replace(st, stage="pre_listing")},
        vocab=Vocab(sectors=(), exchanges=()),
        seed=7,
        design={"conformal": True, "monotone": True, "gmp_model": "blend"},
        contract_version=1,
    )


def test_gmp_module_is_retired_and_mocked_http_never_contacts_gmp_endpoints(monkeypatch, live_isolation):
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("ipo_radar.live.gmp")

    seen_hosts = _install_mock_http(monkeypatch)
    monkeypatch.setattr(merge.chittorgarh, "fetch", lambda: [])
    monkeypatch.setattr(merge, "_today", lambda: date(2026, 10, 15))

    rows = merge.fetch_all(use_cache=False)
    health_rows = health.check_sources()

    assert rows
    assert all(not hasattr(r, "gmp") and not hasattr(r, "gmp_history") for r in rows)
    assert [h.name for h in health_rows] == ["nse", "chittorgarh", "ntfy"]
    assert seen_hosts and not (set(seen_hosts) & RETIRED_GMP_HOSTS)


def test_legacy_caches_are_invalidated_and_old_fields_ignored_on_import(monkeypatch, live_isolation):
    seen_hosts = _install_mock_http(monkeypatch)
    monkeypatch.setattr(merge.chittorgarh, "fetch", lambda: [])
    monkeypatch.setattr(merge, "_today", lambda: date(2026, 10, 15))

    config.LIVE_CACHE.mkdir(parents=True, exist_ok=True)
    legacy_cache = config.LIVE_CACHE / "merged.json"
    legacy_list = [
        {
            "ipo_id": "stale-legacy",
            "market": "IN_MAIN",
            "company": "Stale Legacy IPO",
            "gmp": {"gmp": {"value": 99.0, "source": "investorgain", "fetched_at": None, "note": ""}},
            "gmp_history": [["2026-10-15T05:00:00+00:00", 99.0, "investorgain"]],
            "sub": {},
            "sub_by_day": {},
            "listing": {},
            "warnings": [],
            "sources": ["nse"],
        }
    ]
    legacy_cache.write_text(json.dumps(legacy_list), encoding="utf-8")

    # Legacy cache must be invalidated (not returned), forcing a fresh active fetch.
    fresh = merge.fetch_all(use_cache=True, ttl_seconds=600)
    assert seen_hosts
    assert all(r.ipo_id != "stale-legacy" for r in fresh)

    written = json.loads(legacy_cache.read_text(encoding="utf-8"))
    assert written["schema_version"] == merge.CACHE_SCHEMA_VERSION
    assert "gmp" not in json.dumps(written).lower()

    # Importing a legacy bare list or v1 dict payload strips old GMP fields safely.
    imported_list = merge.from_json(json.dumps(legacy_list))
    imported_dict = merge.from_json(json.dumps({"schema_version": 1, "ipos": legacy_list}))
    for obj in imported_list + imported_dict:
        assert obj.ipo_id == "stale-legacy"
        assert not hasattr(obj, "gmp") and not hasattr(obj, "gmp_history")


def test_refuses_legacy_and_real_repo_gmp_bundles_before_inference(tmp_path, monkeypatch, live_isolation):
    bad_dir = tmp_path / "bad_models"
    bad_dir.mkdir(parents=True)
    bad = _legacy_bundle()
    joblib.dump(bad, bad_dir / "bundle.joblib")

    with pytest.raises(ModelNotTrained):
        P.load_model(bad_dir)
    with pytest.raises(ModelNotTrained):
        P.predict(LiveIPO(ipo_id="x", market="IN_MAIN", company="X Ltd", status="upcoming"), bundle=bad)

    # Check Kaggle verification also refuses legacy bundles before promotion.
    ipos_path = tmp_path / "ipos.parquet"
    sample = pd.DataFrame([{c: None for c in ALL_COLS} | {"ipo_id": "x", "market": "IN_MAIN", "company": "X"}])
    sample.to_parquet(ipos_path, index=False)
    digest = kaggle_job.sha256_file(bad_dir / "bundle.joblib")
    for fn, content in (
        ("metrics.json", json.dumps({"status": "ok", "run_id": "r1", "bundle_sha256": digest, "best_score": 1.0})),
        ("tune_trials.csv", "number,value,score\n0,1.0,1.0\n"),
        ("log.txt", "ok\n"),
    ):
        (bad_dir / fn).write_text(content, encoding="utf-8")
    ver = kaggle_job.verify_outputs(
        bad_dir,
        run_id="r1",
        ipos_path=ipos_path,
        uploaded_ipos_sha256=kaggle_job.sha256_file(ipos_path),
    )
    assert ver.ok is False
    assert any("bundle check failed" in e for e in ver.errors)
    with pytest.raises(ModelNotTrained):
        kaggle_job.bundle_predictions(bad, sample)

    # Check unmodified tracked release bundle on disk is refused safely before inference.
    repo_bundle = REPO_ROOT / "models" / "bundle.joblib"
    if repo_bundle.is_file():
        with pytest.raises(ModelNotTrained):
            P.load_model(REPO_ROOT / "models")


def test_cli_surfaces_fallback_on_legacy_bundle_and_emits_no_gmp(tmp_path, monkeypatch, live_isolation):
    seen_hosts = _install_mock_http(monkeypatch)
    monkeypatch.setattr(merge.chittorgarh, "fetch", lambda: [])
    monkeypatch.setattr(merge, "_today", lambda: date(2026, 10, 15))
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    joblib.dump(_legacy_bundle(), models_dir / "bundle.joblib")
    monkeypatch.setattr(config, "MODELS", models_dir)

    # Legacy parquet with retired gmp_* columns must be sanitized in history/research paths.
    processed = tmp_path / "processed"
    processed.mkdir()
    legacy_df = pd.DataFrame([{
        "ipo_id": "hist-1", "market": "IN_MAIN", "country": "IN", "exchange": "NSE",
        "company": "Past Co Ltd", "symbol": "PASTCO", "sector": "IT",
        "open_date": pd.Timestamp("2025-01-01"), "close_date": pd.Timestamp("2025-01-03"),
        "listing_date": pd.Timestamp("2025-01-08"), "currency": "INR",
        "price_low": 100.0, "price_high": 100.0, "issue_price": 100.0, "lot_size": 10,
        "issue_size_m": 1000.0, "fresh_issue_pct": 100.0, "ofs_pct": 0.0,
        "sub_total": 5.0, "list_open_gain_pct": 12.0, "list_close_gain_pct": 10.0,
        "gmp_last": 88.0, "gmp_pct_last": 88.0,
    }])
    parquet_path = processed / "ipos.parquet"
    legacy_df.to_parquet(parquet_path, index=False)
    monkeypatch.setattr(config, "PROCESSED", processed)
    monkeypatch.setattr(config, "IPOS_PARQUET", parquet_path)

    runner = CliRunner()
    for args in (["fetch", "--no-alerts", "--json"], ["live", "--json"], ["history", "--json"]):
        res = runner.invoke(app, args)
        assert res.exit_code == 0, (args, res.output)
        assert "gmp" not in res.output.lower(), (args, res.output)

    doc = runner.invoke(app, ["doctor", "--json"])
    doc_payload = json.loads(doc.output)
    assert doc_payload["ok"] is False
    model_chk = next(c for c in doc_payload["checks"] if c["name"] == "model")
    assert model_chk["result"] == "fail"
    assert not any("gmp" in c["name"].lower() for c in doc_payload["checks"])

    live_data = json.loads(runner.invoke(app, ["live", "--json"]).output)
    assert live_data["schema_version"] == 2
    assert live_data["model"]["version"] is None
    assert live_data["model"]["message"]
    assert "incompatible" in live_data["model"]["message"].lower() or "gmp" not in live_data["model"]["message"].lower()

    first_id = live_data["ipos"][0]["ipo_id"]
    show_json = runner.invoke(app, ["show", first_id, "--json"])
    assert show_json.exit_code == 0
    assert "gmp" not in show_json.output.lower()

    # Conformed build drops legacy gmp columns explicitly.
    built, _ = data_build.build_frame({"india": legacy_df, "global": legacy_df.iloc[0:0]})
    assert list(built.columns) == ALL_COLS
    assert "gmp_last" not in built.columns and "gmp_pct_last" not in built.columns

    # Research on legacy frame produces zero GMP output.
    rep = research.run(out=tmp_path / "RESEARCH.md", frame=legacy_df)
    assert "gmp" not in rep.read_text(encoding="utf-8").lower()
    assert seen_hosts and not (set(seen_hosts) & RETIRED_GMP_HOSTS)


def test_legacy_sqlite_state_emits_zero_gmp_alerts_and_clean_payloads(tmp_path):
    class _Recorder:
        name = "rec"

        def __init__(self) -> None:
            self.sent: list[Alert] = []

        def send(self, alert: Alert) -> None:
            self.sent.append(alert)

    db = tmp_path / "state.sqlite"
    with State(db) as st:
        st.save_snapshot("ipo1", {"status": "open", "gmp": 100.0, "sub": {"sub_total": 0.5}})
        ipo = LiveIPO(
            ipo_id="ipo1",
            market="IN_MAIN",
            company="Acme Ltd",
            status="open",
            open_date=date(2026, 10, 14),
            close_date=date(2026, 10, 16),
            sub={"sub_total": Sourced(6.0, "nse", datetime(2026, 10, 15, 6, 0, tzinfo=timezone.utc))},
        )
        rec = _Recorder()
        res = daemon.run_once(
            lambda: [ipo],
            lambda _i: None,
            notifiers=[rec],
            state=st,
            cfg={},
            now=datetime(2026, 10, 15, 11, 30, tzinfo=daemon.IST),
        )
        assert [a.key for a in res.alerts] == ["ipo1:milestone:sub_total:5x"]
        assert all("gmp" not in (a.key + a.title + a.body).lower() for a in rec.sent)
        assert "gmp" not in (st.last_snapshot("ipo1") or {})
