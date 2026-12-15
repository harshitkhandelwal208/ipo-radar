"""Task 08B.2 regression tests: experiment lifecycle CLI, storage backup/restore,
authorized provider verification contracts (all 9 states), market index freshness &
special trading days, single-instance runtime coordination, operational soak gates,
downtime/pause accountability, 13-scenario fault injection, and public isolation.

100% offline: zero genuine HTTP requests, zero real systemd mutations, zero changes
to genuine user storage under ~/.config/ipo-radar/.
"""
from __future__ import annotations

import json
import os
import socket
import sqlite3
import stat
from contextlib import closing
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import pytest
from typer.testing import CliRunner

from ipo_radar import config
from ipo_radar.cli.app import app
from ipo_radar.data import context as ctx_mod, label_audit as LA
from ipo_radar.live import (
    backup as BK,
    collection as CL,
    forecast_ledger as FL,
    provider_verify as PV,
    readiness as RD,
    runtime as RT,
    shadow_scheduler as SS,
    simulation as SIM,
    snapshots,
    soak as SK,
    storage as ST,
)
from ipo_radar.model import (
    cutoffs,
    prospective as PR,
    research_bundle_07d as RB7,
    scheduler as MS,
)
from ipo_radar.schema import LiveIPO, Sourced
from model_synth import make_ipos

runner = CliRunner()


def _make_audited_parquet(path: Path) -> Path:
    df = make_ipos(n_per_year=6, years=[2024, 2025], seed=7)
    LA.write_audited_training_parquet(df, path)
    return path


def _setup_private_workspace(tmp_path: Path, anchor: date = date(2026, 12, 1)) -> dict[str, Any]:
    priv = tmp_path / "private_cfg"
    priv.mkdir(parents=True, exist_ok=True)
    os.chmod(priv, 0o700)
    rdb = priv / "research_ledger.sqlite"
    sdb = priv / "state.sqlite"
    sch_db = priv / "shadow_scheduler.sqlite"
    snapshots.migrate(sdb)
    os.chmod(sdb, 0o600)
    hist, indices = SIM._make_synthetic_history_and_indices(anchor)
    bdir = SIM._build_lightweight_synthetic_bundle(tmp_path / "bundle", hist, indices)
    audit_pq = _make_audited_parquet(tmp_path / "audited.parquet")
    idx_pq = tmp_path / "indices.parquet"
    indices.to_parquet(idx_pq, index=False)
    return {
        "priv": priv,
        "rdb": rdb,
        "sdb": sdb,
        "sch_db": sch_db,
        "bdir": bdir,
        "audit_pq": audit_pq,
        "idx_pq": idx_pq,
        "hist": hist,
        "indices": indices,
    }


def test_experiment_lifecycle_cli_transitions_dry_run_and_guards(tmp_path: Path):
    ws = _setup_private_workspace(tmp_path)
    priv = ws["priv"]
    rdb = ws["rdb"]
    bdir = ws["bdir"]
    pq = ws["audit_pq"]

    # 1. Dry-run create works BEFORE research_ledger.sqlite exists and creates ZERO DBs
    r_cdry = runner.invoke(
        app,
        [
            "research", "experiments", "create",
            "--experiment-id", "EXP_CLI_08B2",
            "--name", "Task 08B2 Test",
            "--bundle-dir", str(bdir),
            "--ipos-path", str(pq),
            "--config-dir", str(priv),
            "--dry-run", "--json",
        ],
    )
    assert r_cdry.exit_code == 0, r_cdry.output
    cdry = json.loads(r_cdry.output)
    assert cdry["dry_run"] is True and cdry["would_succeed"] is True and cdry["database_exists"] is False
    assert not rdb.exists()

    # 2. Freeze dry-run before DB init fails safely without creating DB
    r_fdry_missing = runner.invoke(
        app,
        ["research", "experiments", "freeze", "EXP_CLI_08B2", "--config-dir", str(priv), "--dry-run", "--json"],
    )
    assert r_fdry_missing.exit_code != 0
    assert json.loads(r_fdry_missing.output)["errors"] == ["research_ledger_missing"]
    assert not rdb.exists()

    # 3. Create registers strictly in DRAFT
    r_c = runner.invoke(
        app,
        [
            "research", "experiments", "create",
            "--experiment-id", "EXP_CLI_08B2",
            "--name", "Task 08B2 Test",
            "--bundle-dir", str(bdir),
            "--ipos-path", str(pq),
            "--config-dir", str(priv),
            "--json",
        ],
    )
    assert r_c.exit_code == 0, r_c.output
    c_out = json.loads(r_c.output)
    assert c_out["created"] is True and c_out["experiment"]["status"] == "DRAFT"

    # 4. Duplicate create cannot silently overwrite or replace
    r_c_dup = runner.invoke(
        app,
        [
            "research", "experiments", "create",
            "--experiment-id", "EXP_CLI_08B2",
            "--bundle-dir", str(bdir),
            "--ipos-path", str(pq),
            "--config-dir", str(priv),
            "--json",
        ],
    )
    assert r_c_dup.exit_code != 0 and "already exists" in r_c_dup.output

    # 5. Cannot activate directly from DRAFT, cannot resume from DRAFT
    r_act_draft = runner.invoke(
        app,
        ["research", "experiments", "activate", "EXP_CLI_08B2", "--bundle-dir", str(bdir), "--config-dir", str(priv), "--json"],
    )
    assert r_act_draft.exit_code != 0
    r_res_draft = runner.invoke(
        app,
        ["research", "experiments", "resume", "EXP_CLI_08B2", "--bundle-dir", str(bdir), "--config-dir", str(priv), "--json"],
    )
    assert r_res_draft.exit_code != 0

    # 6. Freeze -> changed/tampered bundle refuses activation!
    r_frz = runner.invoke(
        app,
        ["research", "experiments", "freeze", "EXP_CLI_08B2", "--bundle-dir", str(bdir), "--config-dir", str(priv), "--json"],
    )
    assert r_frz.exit_code == 0, r_frz.output
    assert json.loads(r_frz.output)["experiment"]["status"] == "FROZEN"

    bad_bdir = SIM._build_bad_bundle(tmp_path / "bad_bundle")
    r_act_bad = runner.invoke(
        app,
        ["research", "experiments", "activate", "EXP_CLI_08B2", "--bundle-dir", str(bad_bdir), "--config-dir", str(priv), "--json"],
    )
    assert r_act_bad.exit_code != 0

    # Frozen criteria cannot be mutated
    store = FL.ProspectiveLedgerStore(rdb)
    with pytest.raises(PR.ExperimentFrozenError):
        store.update_experiment_protocol("EXP_CLI_08B2", planned_review_date="2029-01-01")

    # 7. Valid activate succeeds and preserves activated_at_utc; duplicate activate fails
    r_act = runner.invoke(
        app,
        ["research", "experiments", "activate", "EXP_CLI_08B2", "--bundle-dir", str(bdir), "--config-dir", str(priv), "--json"],
    )
    assert r_act.exit_code == 0, r_act.output
    act_exp = json.loads(r_act.output)["experiment"]
    assert act_exp["status"] == "ACTIVE" and act_exp["activated_at_utc"]

    r_act_dup = runner.invoke(
        app,
        ["research", "experiments", "activate", "EXP_CLI_08B2", "--bundle-dir", str(bdir), "--config-dir", str(priv), "--json"],
    )
    assert r_act_dup.exit_code != 0 and "duplicate activation" in r_act_dup.output

    # 8. Concurrent second experiment blocked unless --allow-concurrent-active
    r_c2 = runner.invoke(
        app,
        [
            "research", "experiments", "create",
            "--experiment-id", "EXP_CLI_SECOND",
            "--bundle-dir", str(bdir),
            "--ipos-path", str(pq),
            "--config-dir", str(priv),
            "--json",
        ],
    )
    assert r_c2.exit_code == 0
    assert runner.invoke(app, ["research", "experiments", "freeze", "EXP_CLI_SECOND", "--bundle-dir", str(bdir), "--config-dir", str(priv)]).exit_code == 0
    r_act2 = runner.invoke(
        app,
        ["research", "experiments", "activate", "EXP_CLI_SECOND", "--bundle-dir", str(bdir), "--config-dir", str(priv)],
    )
    assert r_act2.exit_code != 0 and "concurrent ACTIVE" in r_act2.output

    # 9. Pause -> cannot activate while paused (must use resume) -> resume preserves original identity & activated_at_utc
    r_pause = runner.invoke(
        app,
        ["research", "experiments", "pause", "EXP_CLI_08B2", "--reason", "maintenance", "--config-dir", str(priv), "--json"],
    )
    assert r_pause.exit_code == 0 and json.loads(r_pause.output)["experiment"]["status"] == "PAUSED"

    r_act_paused = runner.invoke(
        app,
        ["research", "experiments", "activate", "EXP_CLI_08B2", "--bundle-dir", str(bdir), "--config-dir", str(priv)],
    )
    assert r_act_paused.exit_code != 0 and "resume" in r_act_paused.output

    r_resume = runner.invoke(
        app,
        ["research", "experiments", "resume", "EXP_CLI_08B2", "--reason", "resumed", "--bundle-dir", str(bdir), "--config-dir", str(priv), "--json"],
    )
    assert r_resume.exit_code == 0
    resumed_exp = json.loads(r_resume.output)["experiment"]
    assert resumed_exp["status"] == "ACTIVE"
    assert resumed_exp["activated_at_utc"] == act_exp["activated_at_utc"]

    # 10. Invalidate requires non-empty reason; complete -> archive transitions work cleanly
    r_inv_empty = runner.invoke(
        app,
        ["research", "experiments", "invalidate", "EXP_CLI_SECOND", "--reason", " ", "--config-dir", str(priv)],
    )
    assert r_inv_empty.exit_code != 0
    r_inv_ok = runner.invoke(
        app,
        ["research", "experiments", "invalidate", "EXP_CLI_SECOND", "--reason", "superseded before activation", "--config-dir", str(priv), "--json"],
    )
    assert r_inv_ok.exit_code == 0 and json.loads(r_inv_ok.output)["experiment"]["status"] == "INVALIDATED"
    assert runner.invoke(app, ["research", "experiments", "archive", "EXP_CLI_SECOND", "--config-dir", str(priv), "--json"]).exit_code == 0
    assert runner.invoke(app, ["research", "experiments", "complete", "EXP_CLI_08B2", "--config-dir", str(priv), "--json"]).exit_code == 0
    assert runner.invoke(app, ["research", "experiments", "archive", "EXP_CLI_08B2", "--config-dir", str(priv), "--json"]).exit_code == 0


def test_registration_missing_fingerprints_and_pause_resume_denominator_accountability(tmp_path: Path):
    ws = _setup_private_workspace(tmp_path, anchor=date(2026, 11, 20))
    bundle = RB7.load_and_validate_research_bundle(ws["bdir"])
    store = FL.ProspectiveLedgerStore(ws["rdb"])

    bad_exp_payload = PR.build_experiment_from_bundle(
        bundle,
        experiment_id="EXP_NO_FP",
        name="Missing FP",
        dataset_sha256="",
    ).to_dict()
    bad_exp_payload.pop("protocol_checksum", None)
    bad_exp_payload["protocol_checksum"] = PR.compute_protocol_checksum(bad_exp_payload)
    with pytest.raises(PR.ProtocolMismatchError, match="dataset_sha256"):
        store.register_experiment(PR.ProspectiveExperiment(**bad_exp_payload), require_fingerprints=True)

    # Pause/resume missed-window denominator accountability: pausing cannot erase windows due while paused
    t_act = SIM._ist_utc(date(2026, 12, 1), 8, 0)
    t_pause = SIM._ist_utc(date(2026, 12, 1), 17, 45)
    t_res = SIM._ist_utc(date(2026, 12, 1), 19, 15)  # Past 18:00 close cutoff + 60m late tolerance!
    exp = PR.build_experiment_from_bundle(bundle, experiment_id="EXP_PAUSE_ACCT", name="Pause Acct", dataset_sha256="a" * 64, created_at_utc=t_act - timedelta(hours=1))
    store.register_experiment(exp, allow_existing=False)
    store.transition_experiment_status("EXP_PAUSE_ACCT", "FROZEN", now_utc=t_act - timedelta(minutes=15))
    store.transition_experiment_status("EXP_PAUSE_ACCT", "ACTIVE", now_utc=t_act)
    store.transition_experiment_status("EXP_PAUSE_ACCT", "PAUSED", reason="pause test", now_utc=t_pause)
    store.transition_experiment_status("EXP_PAUSE_ACCT", "ACTIVE", reason="resume test", now_utc=t_res, action_mode="resume")

    ipo = LiveIPO(
        ipo_id="IN_SME:PAUSE_SME",
        company="Pause Accountability Ltd",
        market="IN_SME",
        status="open",
        open_date=date(2026, 11, 27),
        close_date=date(2026, 12, 1),
        listing_date=date(2026, 12, 6),
        symbol="PAUSESME",
    )
    sstore = SS.SchedulerStateStore(ws["sch_db"])
    sched = SS.ShadowScheduler(
        ledger_store=store,
        scheduler_store=sstore,
        bundle=bundle,
        history_df=ws["hist"],
        indices_df=ws["indices"],
        clock=lambda: t_res,
    )
    sched.run_cycle(seed_ipos=[ipo])

    acct = store.pause_accountability_summary("EXP_PAUSE_ACCT")
    assert acct["pause_count"] == 1
    assert acct["missed_while_paused_count"] >= 1
    assert acct["universe_records"] >= 1


def test_live_provider_verification_all_9_states_and_offline_readiness(tmp_path: Path, monkeypatch):
    # Ensure zero real sockets can even be opened if accidental fallback tried
    def _deny_socket(*_a, **_kw):
        raise AssertionError("network socket attempted in offline test")

    monkeypatch.setattr(socket, "create_connection", _deny_socket)

    now_dt = datetime.now(timezone.utc).replace(microsecond=0)
    today_ist = now_dt.astimezone(cutoffs.IST).date()
    d_open = today_ist - timedelta(days=1)
    d_close = today_ist + timedelta(days=2)
    d_idx = today_ist
    while d_idx.weekday() >= 5:
        d_idx -= timedelta(days=1)
    ws = _setup_private_workspace(tmp_path, anchor=today_ist)
    priv = ws["priv"]

    # Dry run -> verification_pending, zero network calls, zero files written
    dry = PV.verify_live_providers(config_dir=priv, dry_run=True, now_utc=now_dt, indices_parquet=ws["idx_pq"])
    assert dry["dry_run"] is True and dry["network_calls"] == 0 and dry["status"] == "verification_pending"
    assert not PV.verification_file_path(config_dir=priv).exists()

    # Read-only when unverified -> pending_live_verification & ready_for_live_collection is False
    ST.init_storage(config_dir=priv)
    ST.repair_permissions(config_dir=priv)
    bundle = RB7.load_and_validate_research_bundle(ws["bdir"])
    led = FL.ProspectiveLedgerStore(ws["rdb"])
    exp = PR.build_experiment_from_bundle(bundle, experiment_id="EXP_PV", name="PV", dataset_sha256="b" * 64, created_at_utc=now_dt - timedelta(days=1))
    led.register_experiment(exp, allow_existing=False)
    led.transition_experiment_status("EXP_PV", "FROZEN", now_utc=now_dt - timedelta(hours=2))
    led.transition_experiment_status("EXP_PV", "ACTIVE", now_utc=now_dt - timedelta(hours=1))

    rd0 = RD.evaluate_readiness(
        config_dir=priv, bundle_dir=ws["bdir"], ipos_path=ws["audit_pq"], indices_parquet=ws["idx_pq"], now_utc=now_dt,
    )
    assert rd0["ready_for_shadow_logging"] is True
    assert rd0["ready_for_live_collection"] is False
    assert rd0["provider_readiness"] == "pending_live_verification"

    obs_ist_str = (now_dt.astimezone(cutoffs.IST) - timedelta(minutes=5)).strftime("%d-%b-%Y %H:%M:%S")
    idx_day_str = d_idx.strftime("%d-%b-%Y")
    open_nse = d_open.strftime("%d-%b-%Y")
    close_nse = d_close.strftime("%d-%b-%Y")
    cg_dates = f"{d_open.strftime('%d %b')} to {d_close.strftime('%d %b, %Y')}"

    # Helper to construct NSE & Chittorgarh MockTransports
    def _nse_handler_factory(mode: str):
        def _handler(request: httpx.Request) -> httpx.Response:
            path = request.url.path
            if path in ("/", "/market-data/all-upcoming-issues-ipo"):
                return httpx.Response(200, text="<html>warm</html>")
            if mode == "401":
                return httpx.Response(401, text="unauthorized")
            if mode == "429":
                return httpx.Response(429, headers={"Retry-After": "1"}, text="limit")
            if mode == "503":
                return httpx.Response(503, text="down")
            if mode == "bad_json":
                return httpx.Response(200, json={"unexpected": 123})
            if path == "/api/allIndices":
                return httpx.Response(200, json={
                    "timestamp": f"{idx_day_str} 15:30:00",
                    "data": [
                        {"index": "NIFTY 50", "previousDay": idx_day_str, "previousDayVal": 24100.5},
                        {"index": "INDIA VIX", "previousDay": idx_day_str, "previousDayVal": 14.2},
                    ],
                })
            if mode == "empty":
                return httpx.Response(200, json=[])
            if path == "/api/ipo-current-issue":
                return httpx.Response(200, json=[{
                    "symbol": "TESTPV",
                    "companyName": "Test PV Co",
                    "series": "EQ",
                    "issueStartDate": open_nse,
                    "issueEndDate": close_nse if mode != "missing_sched" else "",
                    "issuePrice": "100-110",
                    "noOfTime": "2.40",
                }])
            if path == "/api/all-upcoming-issues":
                return httpx.Response(200, json=[])
            if path == "/api/public-past-issues":
                return httpx.Response(200, json=[])
            if path == "/api/ipo-bid-details":
                return httpx.Response(200, json={
                    "updateTime": f"Updated as on {obs_ist_str} hrs",
                    "data": [
                        {"srNo": "1", "category": "Qualified Institutional Buyers (QIBs)", "noOfTime": "3.1"},
                        {"srNo": "3", "category": "Retail Individual Investors (RIIs)", "noOfTime": "1.8"},
                    ],
                })
            return httpx.Response(404)

        return _handler

    def _cg_handler_factory(mode: str):
        def _handler(request: httpx.Request) -> httpx.Response:
            path = request.url.path
            if mode == "503":
                return httpx.Response(503, text="down")
            if path in (
                "/",
                "/report/ipo-in-india-list-main-board-sme/82/all/",
                "/report/ipo-in-india-list-main-board-sme/82/mainboard/",
            ):
                if mode == "no_links":
                    return httpx.Response(200, text="<html><body>empty layout change</body></html>")
                return httpx.Response(200, text='<html><a href="/ipo/test-pv-ipo/999/">Test PV Co</a></html>')
            if path == "/ipo/test-pv-ipo/999/":
                return httpx.Response(
                    200,
                    text=(
                        "<html><h1>Test PV Co IPO Details</h1>"
                        f"<table><tr><td>IPO Date</td><td>{cg_dates}</td></tr>"
                        "<tr><td>Listing At</td><td>BSE, NSE</td></tr>"
                        "<tr><td>Price Band</td><td>Rs 100 to Rs 110</td></tr></table></html>"
                    ),
                )
            return httpx.Response(404)

        return _handler

    # Test healthy empty IPO calendar (NOT a parser failure!)
    with httpx.Client(transport=httpx.MockTransport(_nse_handler_factory("empty"))) as nse_e:
        res_empty = PV.verify_live_providers(config_dir=priv, nse_client=nse_e, index_client=nse_e, now_utc=now_dt, persist=True, indices_parquet=ws["idx_pq"])
    assert res_empty["status"] == "healthy_no_active_ipos"
    assert res_empty["verified"] is True

    # Offline readiness now turns ready_for_live_collection=True with 0 network calls!
    rd_live = RD.evaluate_readiness(config_dir=priv, bundle_dir=ws["bdir"], ipos_path=ws["audit_pq"], indices_parquet=ws["idx_pq"], now_utc=now_dt)
    assert rd_live["network_calls"] == 0
    assert rd_live["ready_for_live_collection"] is True
    assert rd_live["provider_readiness"] == "healthy_no_active_ipos"

    # Expired verification turns readiness back to False cleanly!
    rd_exp = RD.evaluate_readiness(
        config_dir=priv, bundle_dir=ws["bdir"], ipos_path=ws["audit_pq"], indices_parquet=ws["idx_pq"], now_utc=now_dt + timedelta(hours=30),
    )
    assert rd_exp["ready_for_live_collection"] is False
    assert rd_exp["provider_readiness"] == "expired"

    # Remaining classifications: 401 -> not_authorized, 429 -> rate_limited, bad_json -> unsupported_schema, 503 -> temporarily_unavailable
    for mode, expected in (
        ("401", "not_authorized"),
        ("429", "rate_limited"),
        ("bad_json", "unsupported_schema"),
        ("503", "temporarily_unavailable"),
    ):
        with httpx.Client(transport=httpx.MockTransport(_nse_handler_factory(mode))) as c:
            out = PV.verify_live_providers(config_dir=priv, nse_client=c, now_utc=now_dt, persist=False, indices_parquet=ws["idx_pq"])
        assert out["status"] == expected

    # Incomplete response (open IPO missing close_date) & healthy active IPO
    with httpx.Client(transport=httpx.MockTransport(_nse_handler_factory("missing_sched"))) as c_inc:
        out_inc = PV.verify_live_providers(config_dir=priv, nse_client=c_inc, now_utc=now_dt, persist=False, indices_parquet=ws["idx_pq"])
    assert out_inc["status"] == "incomplete_response"

    with httpx.Client(transport=httpx.MockTransport(_nse_handler_factory("healthy"))) as nse_h, httpx.Client(
        transport=httpx.MockTransport(_cg_handler_factory("ok"))
    ) as cg_h:
        out_h = PV.verify_live_providers(
            config_dir=priv, nse_client=nse_h, chittorgarh_client=cg_h, index_client=nse_h, now_utc=now_dt, persist=True, indices_parquet=ws["idx_pq"]
        )
    assert out_h["status"] == "healthy" and out_h["verified"] is True

    # Stale data classification via old clock relative to provider observation timestamps
    stale_ts = now_dt - timedelta(hours=25)
    old_obs = [LiveIPO(ipo_id="IN_MAIN:STALE", company="Stale", market="IN_MAIN", status="open", open_date=d_open, close_date=d_close, sub={"sub_total": Sourced(1.5, "nse", stale_ts, source_timestamp=stale_ts)})]
    diag = PV._inspect_ipo_rows(old_obs, now_dt=now_dt, stale_threshold_seconds=3600.0)
    assert diag["is_stale"] is True


def test_market_index_freshness_live_cache_and_special_trading_day(tmp_path: Path):
    # 1. Special trading day support (e.g. Saturday special session 2026-02-01 / 2026-12-05)
    sat = date(2026, 12, 5)  # Saturday
    assert len(cutoffs.trading_days_between(date(2026, 12, 4), sat)) == 1
    assert len(cutoffs.trading_days_between(date(2026, 12, 4), sat, special_trading_days=(sat,))) == 2
    cal = MS.load_market_calendar(special_trading_days=(sat,))
    day_ctx = MS.evaluate_market_day_context(datetime(2026, 12, 5, 6, 0, tzinfo=timezone.utc), cal)
    assert day_ctx["is_trading_day"] is True and day_ctx["is_special_trading_day"] is True

    # 2. Outdated parquet NEVER treated as current live market data
    stale_dates = pd.date_range("2026-07-01", "2026-10-13", freq="B")
    rows = []
    for d in stale_dates:
        rows.append({"date": d, "symbol": "NIFTY50", "close": 24000.0})
        rows.append({"date": d, "symbol": "INDIAVIX", "close": 13.5})
    stale_pq = tmp_path / "indices_stale.parquet"
    pd.DataFrame(rows).to_parquet(stale_pq, index=False)

    cache_p = tmp_path / "live-cache" / ctx_mod.LIVE_INDEX_CACHE_FILENAME
    eval_dt = datetime(2026, 12, 13, 12, 0, tzinfo=timezone.utc)
    ro_stale = ctx_mod.inspect_market_index_readiness(indices_path=stale_pq, live_cache_path=cache_p, now_utc=eval_dt)
    assert ro_stale["stale"] is True and ro_stale["status"] == "stale_market_data"

    # 3. Live NSE allIndices fetch caches atomically with 0600 without overwriting parquet or fabricating history
    def _idx_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path in ("/", "/market-data/all-upcoming-issues-ipo"):
            return httpx.Response(200, text="<html>warm</html>")
        return httpx.Response(200, json={
            "timestamp": "12-Dec-2026 15:30:00",
            "data": [
                {"index": "NIFTY 50", "previousDay": "12-Dec-2026", "previousDayVal": 24250.0},
                {"index": "INDIA VIX", "previousDay": "12-Dec-2026", "previousDayVal": 13.8},
            ],
        })

    with httpx.Client(transport=httpx.MockTransport(_idx_handler)) as c_idx:
        fetched = ctx_mod.fetch_nse_live_index_points(client=c_idx, cache_path=cache_p, persist=True, now_utc=eval_dt)
    assert fetched["ok"] is True and fetched["cache"]["added"] == 2
    if os.name == "posix":
        assert stat.S_IMODE(cache_p.stat().st_mode) == 0o600

    ro_partial = ctx_mod.inspect_market_index_readiness(indices_path=stale_pq, live_cache_path=cache_p, now_utc=eval_dt)
    assert ro_partial["fresh"] is True and ro_partial["recent_history_complete"] is False
    assert ro_partial["status"] == "insufficient_market_history"


def test_operational_soak_thresholds_downtime_gaps_and_synthetic_clock_rejection(tmp_path: Path):
    ws = _setup_private_workspace(tmp_path)
    ST.init_storage(config_dir=ws["priv"])
    sstore = SS.SchedulerStateStore(ws["sch_db"])
    tracker = SK.SoakTracker(sstore)

    # Reject synthetic/accelerated clocks strictly
    for bad_prov in ("simulated", "accelerated", "virtual", "synthetic", "offline_simulation"):
        with pytest.raises(SK.SoakValidationError, match="rejected"):
            tracker.start_soak(clock_provenance=bad_prov)

    t0 = datetime(2026, 12, 1, 4, 0, tzinfo=timezone.utc)
    started = tracker.start_soak(experiment_id="EXP_SOAK", clock_provenance="wall_clock", now_utc=t0)
    assert started["status"] == "active"

    # Log heartbeats for 8 days EVERY hour, except one explicit 5h sleep gap (ratio < 25%) and 0 active IPOs first
    cur = t0 + timedelta(hours=1)
    end_8d = t0 + timedelta(days=8)
    while cur <= end_8d:
        if cur == t0 + timedelta(days=2, hours=1):
            cur += timedelta(hours=5)  # simulate machine sleep gap > 90m threshold
            continue
        tracker.record_heartbeat(
            recorded_at_utc=cur,
            clock_provenance="wall_clock",
            cycle_ok=True,
            active_bidding_ipos=0,
            provider_ok=True,
        )
        cur += timedelta(hours=1)

    # Even after 8 real days, NO qualifying live IPO bidding session -> soak MUST remain PENDING!
    eval_no_ipo = tracker.verify_soak(research_db=ws["rdb"], state_db=ws["sdb"], now_utc=end_8d)
    assert eval_no_ipo["soak_status"] == "pending"
    assert eval_no_ipo["operational_soak_complete"] is False
    assert eval_no_ipo["downtime_gaps_count"] == 1
    assert "awaiting_qualifying_genuine_live_ipo_bidding_session" in eval_no_ipo["pending_reasons"]

    # Record a genuine live IPO snapshot + monotonic heartbeat with active bidding IPO during soak
    snap_dt = end_8d + timedelta(hours=1)
    live_ipo = LiveIPO(
        ipo_id="IN_MAIN:SOAK_IPO",
        company="Soak Live IPO",
        market="IN_MAIN",
        status="open",
        open_date=snap_dt.date() - timedelta(days=1),
        close_date=snap_dt.date() + timedelta(days=1),
        sub={"sub_total": Sourced(3.2, "nse", snap_dt, source_timestamp=snap_dt)},
    )
    snapshots.record([live_ipo], day=snap_dt.date(), taken_at=snap_dt, db_path=ws["sdb"], fetch_id="soak-1")
    tracker.record_heartbeat(
        recorded_at_utc=snap_dt,
        clock_provenance="wall_clock",
        experiment_id="EXP_SOAK",
        observation_at_utc=snap_dt,
        cycle_ok=True,
        active_bidding_ipos=1,
        provider_ok=True,
        qualifying_live_session=True,
    )

    # Without any processed cutoff lease inside [t0, snap_dt], soak MUST remain pending!
    pending_no_cutoff = tracker.verify_soak(research_db=ws["rdb"], state_db=ws["sdb"], now_utc=snap_dt)
    assert pending_no_cutoff["soak_status"] == "pending"
    assert pending_no_cutoff["checks"]["cutoff_processing_observed"] is False
    assert "awaiting_verified_cutoff_window_processing" in pending_no_cutoff["pending_reasons"]

    # Record committed cutoff lease for EXP_SOAK inside the soak window
    sstore.acquire_window_lease(
        experiment_id="EXP_SOAK",
        canonical_ipo_id="IN_MAIN:SOAK_IPO",
        market_segment="IN_MAIN",
        requested_stage="close",
        scheduled_cutoff_utc=snap_dt - timedelta(minutes=10),
        late_deadline_utc=snap_dt + timedelta(minutes=50),
        outcome_available_utc=snap_dt + timedelta(days=3),
        worker_id="soak-worker",
        now_utc=snap_dt - timedelta(minutes=5),
    )
    sstore.complete_window_lease(
        experiment_id="EXP_SOAK",
        canonical_ipo_id="IN_MAIN:SOAK_IPO",
        market_segment="IN_MAIN",
        requested_stage="close",
        status="committed",
        now_utc=snap_dt,
        prediction_id="SOAK-PRED-1",
    )

    # Verify soak passes now with all thresholds met!
    verified = tracker.verify_soak(research_db=ws["rdb"], state_db=ws["sdb"], now_utc=snap_dt)
    assert verified["soak_status"] == "verified"
    assert verified["operational_soak_complete"] is True
    assert verified["snapshots_since_start"] >= 1
    assert verified["checks"]["cutoff_processing_observed"] is True


def test_runtime_single_instance_lock_restart_graceful_stop_and_observability(tmp_path: Path):
    ws = _setup_private_workspace(tmp_path, anchor=date(2026, 11, 20))
    priv = ws["priv"]
    ST.init_storage(config_dir=priv)
    ST.repair_permissions(config_dir=priv)

    act_dt = SIM._ist_utc(date(2026, 12, 1), 8, 0)
    cycle_dt = SIM._ist_utc(date(2026, 12, 1), 18, 5)
    bundle = RB7.load_and_validate_research_bundle(ws["bdir"])
    led = FL.ProspectiveLedgerStore(ws["rdb"])
    exp = PR.build_experiment_from_bundle(bundle, experiment_id="EXP_RT", name="Runtime", dataset_sha256="c" * 64, created_at_utc=act_dt - timedelta(hours=1))
    led.register_experiment(exp, allow_existing=False)
    led.transition_experiment_status("EXP_RT", "FROZEN", now_utc=act_dt - timedelta(minutes=15))
    led.transition_experiment_status("EXP_RT", "ACTIVE", now_utc=act_dt)

    # Dry-run refuses zero mutations and reports lock/prereq cleanly
    r_dry = runner.invoke(
        app,
        ["research", "scheduler", "run-once", "--config-dir", str(priv), "--bundle-dir", str(ws["bdir"]), "--dry-run", "--json"],
    )
    assert r_dry.exit_code == 0, r_dry.output
    assert json.loads(r_dry.output)["would_execute_cycle"] is True

    # Live --live without verified providers MUST refuse safely
    with pytest.raises(RT.RuntimePrerequisiteError, match="live_providers_unverified"):
        RT.run_once(config_dir=priv, bundle_dir=ws["bdir"], live=True, indices_parquet=ws["idx_pq"], now_utc=cycle_dt)

    # Single-instance lock prevents concurrent startup
    with RT.SchedulerRuntimeLock(RT.lock_file_path(priv), worker_label="owner"):
        with pytest.raises(RT.RuntimeLockError):
            RT.SchedulerRuntimeLock(RT.lock_file_path(priv), worker_label="intruder").acquire()

    # Run once with synthetic provider -> commits forecast & emits timestamp later than cycle start
    ipo_rt = LiveIPO(
        ipo_id="IN_SME:RT_IPO",
        company="Runtime IPO Ltd",
        market="IN_SME",
        status="open",
        open_date=date(2026, 11, 27),
        close_date=date(2026, 12, 1),
        listing_date=date(2026, 12, 6),
        symbol="RTIPO",
        issue_size_m=420.0,
        price_low=100.0,
        price_high=105.0,
        lot_size=100,
        sub={"sub_total": Sourced(4.0, "nse", cycle_dt, "x", source_timestamp=cycle_dt)},
    )
    t_counter = [cycle_dt]

    def _advancing_clock() -> datetime:
        t_counter[0] = t_counter[0] + timedelta(seconds=1)
        return t_counter[0]

    prov = CL.SyntheticDataProvider("nse", lambda dt: [ipo_rt])
    ro_res = RT.run_once(
        config_dir=priv,
        bundle_dir=ws["bdir"],
        experiment_id="EXP_RT",
        providers=[prov],
        seed_ipos=[ipo_rt],
        force_poll=True,
        indices_parquet=ws["idx_pq"],
        clock=_advancing_clock,
        sleep_fn=lambda _: None,
    )
    assert ro_res["cycle"]["forecasts_committed"] == 1
    fc_rec = led.list_forecasts(experiment_id="EXP_RT")[0]
    assert cutoffs.normalize_utc(fc_rec.committed_at_utc) > cutoffs.normalize_utc(fc_rec.predicted_at_utc)

    # Second run_loop bounded by graceful stop request preserves committed forecast with 0 duplicates
    def _stop_on_sleep(_s: float) -> None:
        RT.request_runtime_stop(config_dir=priv)

    loop_res = RT.run_loop(
        config_dir=priv,
        bundle_dir=ws["bdir"],
        experiment_id="EXP_RT",
        providers=[prov],
        indices_parquet=ws["idx_pq"],
        poll_interval_seconds=1.0,
        clock=_advancing_clock,
        sleep_fn=_stop_on_sleep,
    )
    assert loop_res["cycles_executed"] == 1
    assert loop_res["stop_reason"] == "stop_file_requested"
    assert len(led.list_forecasts(experiment_id="EXP_RT")) == 1

    # Observability dashboard includes all required telemetry keys with zero raw predictions exposed
    dash = RT.build_operational_status(config_dir=priv)
    for k in (
        "experiment_id", "experiment_status", "scheduler_state", "last_heartbeat_utc",
        "last_successful_collection_utc", "latest_index_observation", "active_bidding_ipo_count",
        "upcoming_prediction_triggers", "last_committed_forecast_utc", "eligible_ipo_count",
        "direct_ml_forecast_count", "fallback_count", "abstention_count", "missed_window_count",
        "provider_failure_count", "database_lock_failure_count", "duplicate_suppression_count",
        "ledger_integrity_status", "soak_start_utc", "elapsed_soak_days",
    ):
        assert k in dash
    assert "point_pred" not in json.dumps(dash)


def test_backup_restore_verification_and_fault_injection_and_systemd_template(tmp_path: Path):
    ws = _setup_private_workspace(tmp_path)
    priv = ws["priv"]
    ST.init_storage(config_dir=priv)
    snapshots.record(
        [LiveIPO(ipo_id="IN_MAIN:BAK1", company="Backup Test", market="IN_MAIN", status="open", sub={"sub_total": Sourced(2.0, "nse", datetime(2026, 12, 1, 9, 0, tzinfo=timezone.utc))})],
        day=date(2026, 12, 1),
        taken_at=datetime(2026, 12, 1, 9, 0, tzinfo=timezone.utc),
        db_path=ws["sdb"],
        fetch_id="bak-f1",
    )
    ST.repair_permissions(config_dir=priv)

    # Dry-run backup -> 0 files written
    r_bdry = runner.invoke(app, ["research", "storage", "backup", "--config-dir", str(priv), "--dry-run", "--json"])
    assert r_bdry.exit_code == 0 and json.loads(r_bdry.output)["mutated"] is False

    # Actual multi-DB backup + isolated verify-restore
    r_bak = runner.invoke(app, ["research", "storage", "backup", "--config-dir", str(priv), "--json"])
    assert r_bak.exit_code == 0, r_bak.output
    bak_info = json.loads(r_bak.output)
    assert set(bak_info["databases"].keys()) == {"state_db", "research_db", "scheduler_db"}

    r_ver = runner.invoke(app, ["research", "storage", "verify-restore", "--config-dir", str(priv), "--json"])
    assert r_ver.exit_code == 0, r_ver.output
    ver_info = json.loads(r_ver.output)
    assert ver_info["verified"] is True and ver_info["mutated_live_storage"] is False
    assert ver_info["restored_databases"]["state_db"]["counts"]["snapshots"] >= 1

    # Fault injection CLI -> all 13 isolated scenarios pass cleanly
    r_fi = runner.invoke(app, ["research", "scheduler", "fault-inject", "--json"])
    assert r_fi.exit_code == 0, r_fi.output
    fi_data = json.loads(r_fi.output)
    assert fi_data["total_scenarios"] == 13 and fi_data["passed_scenarios"] == 13 and fi_data["all_passed"] is True

    # Systemd template has placeholders only (never personal /home paths) and never auto-installs
    r_svc = runner.invoke(app, ["research", "scheduler", "service-template", "--json"])
    assert r_svc.exit_code == 0, r_svc.output
    svc = json.loads(r_svc.output)
    assert svc["installed"] is False
    assert "/home/" not in svc["service_unit"]
    assert "<REPO_DIR>" in svc["service_unit"] and "<CONFIG_DIR>" in svc["service_unit"]

    # Production serving isolation: public `ipo show` / `ipo live` help and GUI never expose research predictions
    assert runner.invoke(app, ["live", "--help"]).exit_code == 0
    gui_srv = Path(__file__).resolve().parents[1] / "gui" / "server" / "index.mjs"
    assert gui_srv.is_file()
    gui_text = gui_srv.read_text(encoding="utf-8")
    assert "research_ledger" not in gui_text and "shadow_scheduler" not in gui_text and "prospective_forecasts" not in gui_text


def test_soak_and_collection_cli_dry_run_and_report_isolation(tmp_path: Path):
    ws = _setup_private_workspace(tmp_path)
    priv = ws["priv"]
    sch_db = ws["sch_db"]

    # 1. Dry-run verify-live, soak start, and soak status BEFORE shadow_scheduler.sqlite exists (0 mutations!)
    r_vl = runner.invoke(app, ["research", "collection", "verify-live", "--dry-run", "--config-dir", str(priv), "--json"])
    assert r_vl.exit_code == 0, r_vl.output
    vl = json.loads(r_vl.output)
    assert vl["dry_run"] is True and vl["network_calls"] == 0 and vl["status"] == "verification_pending"

    r_sdry = runner.invoke(app, ["research", "soak", "start", "--dry-run", "--config-dir", str(priv), "--json"])
    assert r_sdry.exit_code == 0, r_sdry.output
    assert json.loads(r_sdry.output)["would_succeed"] is True
    assert not sch_db.exists()

    # 2. Enforce >= 7.0 min-days on soak start CLI
    r_short = runner.invoke(app, ["research", "soak", "start", "--min-days", "3.0", "--config-dir", str(priv)])
    assert r_short.exit_code != 0

    # 3. Real soak start -> status -> verify fails exit code cleanly while < 7d -> report 0600 -> stop
    ST.init_storage(config_dir=priv)
    r_st = runner.invoke(app, ["research", "soak", "start", "--experiment-id", "EXP_CLI_S", "--config-dir", str(priv), "--json"])
    assert r_st.exit_code == 0, r_st.output
    assert json.loads(r_st.output)["status"] == "active"

    r_stat = runner.invoke(app, ["research", "soak", "status", "--config-dir", str(priv), "--json"])
    assert r_stat.exit_code == 0 and json.loads(r_stat.output)["soak_status"] == "pending"

    r_ver = runner.invoke(app, ["research", "soak", "verify", "--config-dir", str(priv), "--json"])
    assert r_ver.exit_code != 0 and json.loads(r_ver.output)["operational_soak_complete"] is False

    rep_out = priv / "exports" / "soak_report.json"
    r_rep = runner.invoke(app, ["research", "soak", "report", "--out", str(rep_out), "--config-dir", str(priv), "--json"])
    assert r_rep.exit_code == 0 and rep_out.is_file()
    if os.name == "posix":
        assert stat.S_IMODE(rep_out.stat().st_mode) == 0o600

    r_stop = runner.invoke(app, ["research", "soak", "stop", "--config-dir", str(priv), "--json"])
    assert r_stop.exit_code == 0 and json.loads(r_stop.output)["status"] == "stopped"



def test_soak_requires_current_successful_bidding_observations():
    dt = datetime(2026, 12, 10, 7, tzinfo=timezone.utc)
    ipo = LiveIPO(ipo_id="IN_MAIN:LIVE", company="Demo", market="IN_MAIN", status="open",
                  open_date=dt.date(), close_date=dt.date(),
                  sub={"sub_total": Sourced(0.0, "nse", dt, source_timestamp=dt)})
    batch = CL.CollectionCycleResult(
        ok=True, skipped=False, skip_reason=None, coalesced=False, outage_type="none",
        fetch_id="fixture", collected_at_utc=dt.isoformat(), ipos=[ipo],
        snapshots_inserted=1, accepted_observations=1, rejected_observations=0,
        cache_updated=True, cache_stale=False, stale_reason=None, provider_metrics={}, failures={})
    assert SS._observed_bidding_ipos(batch, MS.MarketCalendar()) == 1
    assert SS._observed_bidding_ipos(batch, MS.MarketCalendar(holidays=frozenset({dt.date()}))) == 0
    batch.collected_at_utc = dt.replace(hour=18).isoformat()
    assert SS._observed_bidding_ipos(batch, MS.MarketCalendar()) == 0
    batch.collected_at_utc = dt.isoformat()
    batch.snapshots_inserted = 0
    assert SS._observed_bidding_ipos(batch, MS.MarketCalendar()) == 0
    for invalid in (None, {"skipped": True}, {"coalesced": True}, {"failures": {"nse": "down"}}):
        result = None if invalid is None else {"ok": True, **invalid}
        assert RT._soak_collection_evidence({"collection": result, "observed_bidding_ipos": 1}) == (False, 0)


def test_soak_isolation_missing_snapshot_db_window_bounds_and_loop_index_freshness(tmp_path: Path):
    ws = _setup_private_workspace(tmp_path, anchor=date(2026, 11, 20))
    priv = ws["priv"]
    ST.init_storage(config_dir=priv)
    sstore = SS.SchedulerStateStore(ws["sch_db"])
    tracker = SK.SoakTracker(sstore)

    t0 = datetime(2026, 12, 1, 4, 0, tzinfo=timezone.utc)
    end_8d = t0 + timedelta(days=8)
    tracker.start_soak(experiment_id="EXP_TARGET", clock_provenance="wall_clock", now_utc=t0)

    # 1. Pre-soak snapshots, pre-soak leases, and unrelated-experiment leases must NOT count
    pre_dt = t0 - timedelta(hours=2)
    snapshots.record(
        [LiveIPO(ipo_id="IN_MAIN:OLD", company="Old", market="IN_MAIN", status="open", sub={"sub_total": Sourced(1.5, "nse", pre_dt, source_timestamp=pre_dt)})],
        day=pre_dt.date(),
        taken_at=pre_dt,
        db_path=ws["sdb"],
        fetch_id="pre-soak-1",
    )
    for eid, upd in (("EXP_TARGET", pre_dt), ("UNRELATED_EXP", t0 + timedelta(days=1))):
        sstore.acquire_window_lease(
            experiment_id=eid,
            canonical_ipo_id="IN_MAIN:LEAK",
            market_segment="IN_MAIN",
            requested_stage="close",
            scheduled_cutoff_utc=upd,
            late_deadline_utc=upd + timedelta(minutes=30),
            outcome_available_utc=upd + timedelta(days=3),
            worker_id="w1",
            now_utc=upd,
        )
        sstore.complete_window_lease(
            experiment_id=eid,
            canonical_ipo_id="IN_MAIN:LEAK",
            market_segment="IN_MAIN",
            requested_stage="close",
            status="committed",
            now_utc=upd,
            prediction_id=f"PRED-{eid}",
        )

    # Unrelated-experiment heartbeat & pre-soak observation timestamp do NOT credit EXP_TARGET
    assert tracker.record_heartbeat(
        recorded_at_utc=t0 + timedelta(hours=2),
        experiment_id="UNRELATED_EXP",
        observation_at_utc=t0 + timedelta(hours=2),
        active_bidding_ipos=1,
        provider_ok=True,
    ) is None
    tracker.record_heartbeat(
        recorded_at_utc=t0 + timedelta(hours=3),
        experiment_id="EXP_TARGET",
        observation_at_utc=pre_dt,  # observation preceded soak start!
        active_bidding_ipos=1,
        provider_ok=True,
        qualifying_live_session=True,
    )

    absent_sdb = tmp_path / "missing_dir" / "absent_state.sqlite"
    ev_absent = SK.evaluate_soak_readonly(
        scheduler_db=ws["sch_db"],
        research_db=ws["rdb"],
        state_db=absent_sdb,
        now_utc=end_8d,
    )
    assert ev_absent["checks"]["snapshot_persistence_verified"] is False
    assert "snapshot_db_absent_or_uninitialized" in ev_absent["pending_reasons"]
    assert ev_absent["checks"]["cutoff_processing_observed"] is False
    assert ev_absent["checks"]["qualifying_live_bidding_session_seen"] is False

    # Windowed _soak_collection_evidence rejects stale/out-of-window collection timestamps & mismatched experiments
    stale_batch = {
        "collection": {"ok": True, "collected_at_utc": pre_dt.isoformat()},
        "observed_bidding_ipos": 1,
        "actions": [{"experiment_id": "EXP_TARGET"}],
    }
    assert RT._soak_collection_evidence(stale_batch, experiment_id="EXP_TARGET", window_start_utc=t0, window_end_utc=end_8d) == (False, 0)
    wrong_exp_batch = {
        "collection": {"ok": True, "collected_at_utc": (t0 + timedelta(hours=1)).isoformat()},
        "observed_bidding_ipos": 1,
        "actions": [{"experiment_id": "OTHER_EXP"}],
    }
    assert RT._soak_collection_evidence(wrong_exp_batch, experiment_id="EXP_TARGET", window_start_utc=t0, window_end_utc=end_8d) == (False, 0)

    # 2. Long-running `run_loop` refreshes market indices on subsequent cycles across days
    bundle = RB7.load_and_validate_research_bundle(ws["bdir"])
    led = FL.ProspectiveLedgerStore(ws["rdb"])
    act_dt = SIM._ist_utc(date(2026, 12, 1), 8, 0)
    exp = PR.build_experiment_from_bundle(bundle, experiment_id="EXP_LOOP_IDX", name="LoopIdx", dataset_sha256="d" * 64, created_at_utc=act_dt - timedelta(hours=1))
    led.register_experiment(exp, allow_existing=False)
    led.transition_experiment_status("EXP_LOOP_IDX", "FROZEN", now_utc=act_dt - timedelta(minutes=10))
    led.transition_experiment_status("EXP_LOOP_IDX", "ACTIVE", now_utc=act_dt)

    # Start with stale indices parquet (ending Oct 13) -> Day 1 cycle sees stale; Day 2 mock fetch supplies Dec 10 close -> fresh!
    stale_idx_pq = tmp_path / "stale_idx.parquet"
    stale_df = ws["indices"].loc[pd.to_datetime(ws["indices"]["date"]) <= pd.Timestamp("2026-10-13")].copy()
    stale_df.to_parquet(stale_idx_pq, index=False)

    loop_times = [datetime(2026, 12, 11, 12, 0, tzinfo=timezone.utc)]
    fetches = [0]

    def _loop_clock() -> datetime:
        return loop_times[0]

    def _loop_idx_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path in ("/", "/market-data/all-upcoming-issues-ipo"):
            return httpx.Response(200, text="warm")
        if request.url.path == "/api/allIndices":
            fetches[0] += 1
            day_str = "01-Dec-2026" if fetches[0] == 1 else "10-Dec-2026"
            return httpx.Response(200, json={
                "data": [
                    {"index": "NIFTY 50", "previousDay": day_str, "previousDayVal": 24150.0 if fetches[0] == 1 else 24320.0},
                    {"index": "INDIA VIX", "previousDay": day_str, "previousDayVal": 14.1},
                ]
            })
        return httpx.Response(404)

    prov_empty = CL.SyntheticDataProvider("nse", lambda _dt: [])
    with httpx.Client(transport=httpx.MockTransport(_loop_idx_handler)) as idx_cli:
        res_loop = RT.run_loop(
            config_dir=priv,
            bundle_dir=ws["bdir"],
            experiment_id="EXP_LOOP_IDX",
            max_cycles=2,
            providers=[prov_empty],
            indices_parquet=stale_idx_pq,
            index_client=idx_cli,
            poll_interval_seconds=0.1,
            clock=_loop_clock,
            sleep_fn=lambda _s: None,
        )
    assert res_loop["cycles_executed"] == 2
    assert fetches[0] == 2
    assert res_loop["index_readiness"]["latest_market_date"] == "2026-12-10"
    assert res_loop["index_readiness"]["fresh"] is True
