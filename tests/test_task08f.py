"""Task 08F regression tests: Offline activation preflight, backup metadata, hardened provider
evidence checks, monitor/governance readiness integration, zero-network/zero-mutation invariants,
and runbook CLI parser verification.
"""
from __future__ import annotations

import json
import os
import socket
import stat
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import pytest
from typer.testing import CliRunner

from ipo_radar import config
from ipo_radar.cli.app import app
from ipo_radar.data import label_audit as LA
from ipo_radar.live import (
    backup as BK,
    forecast_ledger as FL,
    governance as GOV,
    outcomes as OC,
    provider_verify as PV,
    readiness as RD,
    runtime as RT,
    simulation as SIM,
    snapshots,
    storage as ST,
)
from ipo_radar.model import cutoffs, prospective as PR, research_bundle_07d as RB7
from ipo_radar.schema import LiveIPO, Sourced

runner = CliRunner()


@pytest.fixture(autouse=True)
def _offline_and_isolated(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    def _deny_net(*_a: Any, **_kw: Any) -> None:
        raise AssertionError("network calls are strictly forbidden in Task 08F tests")

    monkeypatch.setattr(socket, "create_connection", _deny_net)
    monkeypatch.setattr(socket.socket, "connect", _deny_net)
    priv = tmp_path / "isolated_user_cfg"
    monkeypatch.setattr(config, "CONFIG_DIR", priv)
    monkeypatch.setattr(config, "CONFIG_FILE", priv / "config.toml")
    monkeypatch.setattr(config, "RESEARCH_DB", priv / "research_ledger.sqlite")
    monkeypatch.setattr(config, "STATE_DB", priv / "state.sqlite")
    monkeypatch.setattr(config, "SCHEDULER_DB", priv / "shadow_scheduler.sqlite")
    monkeypatch.setattr(config, "LIVE_CACHE", priv / "live-cache")


def _snapshot_tree(root: Path) -> dict[str, tuple[bytes, int, int]]:
    if not root.exists():
        return {}
    return {
        str(p.relative_to(root)): (p.read_bytes(), p.stat().st_mtime_ns, p.stat().st_mode)
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def _strict_json_loads(raw: str) -> Any:
    def _reject(tok: str) -> Any:
        raise ValueError(f"forbidden JSON constant: {tok}")

    return json.loads(raw, parse_constant=_reject)


def _build_ws(tmp_path: Path, anchor: date) -> dict[str, Any]:
    from model_synth import make_ipos

    priv = tmp_path / "priv_08f"
    priv.mkdir(parents=True, exist_ok=True)
    hist_df, idx_df = SIM._make_synthetic_history_and_indices(anchor)
    bdir = SIM._build_lightweight_synthetic_bundle(tmp_path / "bundle_07d1", hist_df, idx_df)
    idx_pq = tmp_path / "indices_synth.parquet"
    idx_df.to_parquet(idx_pq, index=False)
    audit_pq = tmp_path / "ipos_audited_v2.parquet"
    LA.write_audited_training_parquet(make_ipos(n_per_year=8, years=[2024, 2025], seed=7), audit_pq)

    # Seed pre-existing state.sqlite at permissive mode 0o644 mimicking real uninitialized machine
    sdb = priv / "state.sqlite"
    ts = SIM._ist_utc(anchor - timedelta(days=2), 11, 0)
    snapshots.record(
        [
            LiveIPO(
                ipo_id="IN_MAIN:SEED_08F",
                market="IN_MAIN",
                company="Seed 08F Co",
                open_date=anchor - timedelta(days=3),
                close_date=anchor - timedelta(days=1),
                status="open",
                sub={"sub_total": Sourced(2.0, "nse", ts, source_timestamp=ts)},
            )
        ],
        day=anchor - timedelta(days=2),
        taken_at=ts,
        db_path=sdb,
        fetch_id="seed-08f",
    )
    lc_dir = priv / "live-cache"
    lc_dir.mkdir(parents=True, exist_ok=True)
    if os.name == "posix":
        os.chmod(priv, 0o755)
        os.chmod(sdb, 0o644)
        os.chmod(lc_dir, 0o755)
    return {
        "priv": priv,
        "rdb": priv / "research_ledger.sqlite",
        "sdb": sdb,
        "sch_db": priv / "shadow_scheduler.sqlite",
        "lc_dir": lc_dir,
        "bdir": bdir,
        "idx_pq": idx_pq,
        "audit_pq": audit_pq,
    }


def _nse_mock_handler(today_ist: date, now_dt: datetime):
    open_nse = (today_ist - timedelta(days=1)).strftime("%d-%b-%Y")
    close_nse = (today_ist + timedelta(days=2)).strftime("%d-%b-%Y")
    d_idx = today_ist
    while d_idx.weekday() >= 5:
        d_idx -= timedelta(days=1)
    idx_day_str = d_idx.strftime("%d-%b-%Y")
    obs_ist = (now_dt.astimezone(cutoffs.IST) - timedelta(minutes=5)).strftime("%d-%b-%Y %H:%M:%S")

    def _handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path in ("/", "/market-data/all-upcoming-issues-ipo"):
            return httpx.Response(200, text="<html>ok</html>")
        if path == "/api/allIndices":
            return httpx.Response(
                200,
                json={
                    "timestamp": f"{idx_day_str} 15:30:00",
                    "data": [
                        {"index": "NIFTY 50", "previousDay": idx_day_str, "previousDayVal": 24100.0},
                        {"index": "INDIA VIX", "previousDay": idx_day_str, "previousDayVal": 14.0},
                    ],
                },
            )
        if path == "/api/ipo-current-issue":
            return httpx.Response(
                200,
                json=[{
                    "symbol": "TST08F",
                    "companyName": "Test 08F Co",
                    "series": "EQ",
                    "issueStartDate": open_nse,
                    "issueEndDate": close_nse,
                    "issuePrice": "100-110",
                    "noOfTime": "1.50",
                }],
            )
        if path in ("/api/all-upcoming-issues", "/api/public-past-issues"):
            return httpx.Response(200, json=[])
        if path == "/api/ipo-bid-details":
            return httpx.Response(
                200,
                json={
                    "updateTime": f"Updated as on {obs_ist} hrs",
                    "data": [{"srNo": "3", "category": "Retail Individual Investors (RIIs)", "noOfTime": "1.5"}],
                },
            )
        return httpx.Response(404)

    return _handler


def _cg_mock_handler(today_ist: date):
    d_open = today_ist - timedelta(days=1)
    d_close = today_ist + timedelta(days=2)
    cg_dates = f"{d_open.strftime('%d %b')} to {d_close.strftime('%d %b, %Y')}"

    def _handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path in ("/", "/report/ipo-in-india-list-main-board-sme/82/all/", "/report/ipo-in-india-list-main-board-sme/82/mainboard/"):
            return httpx.Response(200, text='<html><a href="/ipo/test-08f-ipo/888/">Test 08F Co</a></html>')
        if path == "/ipo/test-08f-ipo/888/":
            return httpx.Response(
                200,
                text=(
                    "<html><h1>Test 08F Co IPO Details</h1>"
                    f"<table><tr><td>IPO Date</td><td>{cg_dates}</td></tr>"
                    "<tr><td>Listing At</td><td>NSE, BSE</td></tr>"
                    "<tr><td>Price Band</td><td>Rs 100 to Rs 110</td></tr></table></html>"
                ),
            )
        return httpx.Response(404)

    return _handler


def test_preflight_blockers_progression_and_zero_mutation(tmp_path: Path) -> None:
    """Offline preflight reports exact blockers on uninitialized storage, mutates nothing, and narrows cleanly to ready."""
    now_dt = datetime.now(timezone.utc).replace(microsecond=0)
    today_ist = now_dt.astimezone(cutoffs.IST).date()
    ws = _build_ws(tmp_path, anchor=today_ist)
    priv = ws["priv"]

    before_tree = _snapshot_tree(priv)
    c_init = runner.invoke(
        app,
        [
            "research", "readiness",
            "--config-dir", str(priv),
            "--bundle-dir", str(ws["bdir"]),
            "--ipos-path", str(ws["audit_pq"]),
            "--strict", "--json",
        ],
    )
    assert c_init.exit_code == 2, c_init.output
    r0 = _strict_json_loads(c_init.output)
    assert _snapshot_tree(priv) == before_tree  # Strictly zero mutations on preflight!
    assert r0["network_calls"] == 0 and r0["offline_only"] is True
    assert r0["preflight"]["preflight_status"] == "blocked"
    assert r0["preflight"]["ready_for_operator_activation"] is False
    codes0 = r0["preflight"]["blocker_reason_codes"]
    for exp_code in (
        "missing_research_ledger",
        "missing_scheduler_db",
        "private_storage_permissions_noncompliant",
        "missing_provider_verification",
        "no_registered_experiment",
    ):
        assert exp_code in codes0
    assert r0["preflight"]["next_operator_action"]["step"] == "step_1_storage_init"
    assert r0["backup_status"]["status"] == "no_multi_db_backup_bundle"
    assert r0["backup_status"]["restore_verification_status"] == "unavailable_no_backup_bundle"
    assert r0["monitoring_governance"]["review_state"] == "unavailable"
    assert r0["monitoring_governance"]["promotion_decision"] == "none"
    assert r0["experiment"]["present"] is False

    # Step 1: init + repair-permissions (verifies live-cache is managed cleanly) + backup + verify-restore
    ST.init_storage(config_dir=priv)
    ST.repair_permissions(config_dir=priv)
    if os.name == "posix":
        assert stat.S_IMODE(ws["lc_dir"].stat().st_mode) == 0o700
    bak = BK.create_private_backup(config_dir=priv, now_utc=now_dt)
    rst = BK.verify_backup_restore(config_dir=priv)
    assert rst["verified"] is True

    r1 = RD.evaluate_readiness(
        config_dir=priv, bundle_dir=ws["bdir"], ipos_path=ws["audit_pq"], indices_parquet=ws["idx_pq"], now_utc=now_dt,
    )
    assert "missing_research_ledger" not in r1["preflight"]["blocker_reason_codes"]
    assert "private_storage_permissions_noncompliant" not in r1["preflight"]["blocker_reason_codes"]
    assert "missing_provider_verification" in r1["preflight"]["blocker_reason_codes"]
    assert r1["backup_status"]["backup_bundle_present"] is True
    assert r1["backup_status"]["backup_covers_current_dbs"] is True
    assert r1["backup_status"]["latest_bundle_name"] == bak["bundle_name"]
    # Preflight MUST NOT infer ephemeral verify-restore persisted on disk!
    assert r1["backup_status"]["restore_verified_in_metadata"] is False
    assert r1["backup_status"]["restore_verification_status"] == "not_recorded_in_metadata"
    assert "restore_verification_not_recorded_in_metadata" in r1["preflight"]["advisory_codes"]

    # Step 2: injected-client provider verification (0 real network sockets)
    with httpx.Client(transport=httpx.MockTransport(_nse_mock_handler(today_ist, now_dt))) as c_nse, httpx.Client(
        transport=httpx.MockTransport(_cg_mock_handler(today_ist))
    ) as c_cg:
        pv_res = PV.verify_live_providers(
            config_dir=priv,
            nse_client=c_nse,
            chittorgarh_client=c_cg,
            index_client=c_nse,
            now_utc=now_dt,
            persist=True,
            indices_parquet=ws["idx_pq"],
        )
    assert pv_res["verified"] is True

    r2 = RD.evaluate_readiness(
        config_dir=priv, bundle_dir=ws["bdir"], ipos_path=ws["audit_pq"], indices_parquet=ws["idx_pq"], now_utc=now_dt,
    )
    assert r2["preflight"]["blocker_reason_codes"] == ["no_registered_experiment"]
    assert r2["preflight"]["next_operator_action"]["step"] == "step_3_create_experiment"

    # Step 3: DRAFT -> FROZEN -> ACTIVE progression
    bundle = RB7.load_and_validate_research_bundle(ws["bdir"])
    led = FL.ProspectiveLedgerStore(ws["rdb"])
    ds_sha = LA.validate_training_parquet(ws["audit_pq"])["parquet_sha256"]
    exp = PR.build_experiment_from_bundle(
        bundle, experiment_id="EXP_08F_TEST", name="Task 08F Preflight Test", dataset_sha256=str(ds_sha), created_at_utc=now_dt - timedelta(minutes=10),
    )
    led.register_experiment(exp, allow_existing=False, require_fingerprints=True, require_packaged_bundle=True)

    r_draft = RD.evaluate_readiness(
        config_dir=priv, bundle_dir=ws["bdir"], ipos_path=ws["audit_pq"], indices_parquet=ws["idx_pq"], experiment_id="EXP_08F_TEST", now_utc=now_dt,
    )
    assert "experiment_not_frozen" in r_draft["preflight"]["blocker_reason_codes"]
    assert r_draft["preflight"]["next_operator_action"]["step"] == "step_3_freeze_experiment"

    led.transition_experiment_status("EXP_08F_TEST", "FROZEN", now_utc=now_dt - timedelta(minutes=5))
    r_frozen = RD.evaluate_readiness(
        config_dir=priv, bundle_dir=ws["bdir"], ipos_path=ws["audit_pq"], indices_parquet=ws["idx_pq"], experiment_id="EXP_08F_TEST", now_utc=now_dt,
    )
    assert "experiment_not_activated" in r_frozen["preflight"]["blocker_reason_codes"]
    assert r_frozen["preflight"]["next_operator_action"]["step"] == "step_3_activate_experiment"

    led.transition_experiment_status("EXP_08F_TEST", "ACTIVE", now_utc=now_dt - timedelta(minutes=1))
    # Refresh backup so backup covers registered ACTIVE experiment state cleanly
    BK.create_private_backup(config_dir=priv, now_utc=now_dt + timedelta(seconds=1))
    r_ready = RD.evaluate_readiness(
        config_dir=priv, bundle_dir=ws["bdir"], ipos_path=ws["audit_pq"], indices_parquet=ws["idx_pq"], experiment_id="EXP_08F_TEST", now_utc=now_dt,
    )
    assert r_ready["ready_for_live_collection"] is True
    assert r_ready["preflight"]["ready_for_operator_activation"] is True
    assert r_ready["preflight"]["preflight_status"] == "ready_for_live_activation_cycle"
    assert r_ready["preflight"]["blocker_reason_codes"] == []
    assert r_ready["preflight"]["next_operator_action"]["step"] == "step_5_start_soak_and_first_cycle"
    assert r_ready["experiment"]["experiment_id"] == "EXP_08F_TEST"
    assert r_ready["experiment"]["status"] == "ACTIVE"
    assert r_ready["experiment"]["target_matches_validated_bundle"] is True
    assert r_ready["research_bundle"]["bundle_version"] == bundle.bundle_version
    assert r_ready["monitoring_governance"]["review_state"] == "insufficient_evidence"
    assert r_ready["monitoring_governance"]["promotion_decision"] == "none"
    assert r_ready["monitoring_governance"]["evidence_sufficient_for_performance_claims"] is False
    assert r_ready["operational_soak_complete"] is False

    # Record a governance disposition and verify readiness surfaces it without promoting
    GOV.record_governance_disposition(
        ws["rdb"],
        experiment_id="EXP_08F_TEST",
        disposition="blocked_pending_evidence",
        reviewer="operator_08f",
        reason="Pre-soak checkpoint review before live cycles.",
        ipos_path=ws["audit_pq"],
    )
    r_with_disp = RD.evaluate_readiness(
        config_dir=priv, bundle_dir=ws["bdir"], ipos_path=ws["audit_pq"], indices_parquet=ws["idx_pq"], experiment_id="EXP_08F_TEST", now_utc=now_dt,
    )
    assert r_with_disp["monitoring_governance"]["disposition_count"] == 1
    assert r_with_disp["monitoring_governance"]["latest_disposition"]["disposition"] == "blocked_pending_evidence"
    assert r_with_disp["monitoring_governance"]["promotion_decision"] == "none"

    c_strict_ok = runner.invoke(
        app,
        [
            "research", "readiness",
            "--config-dir", str(priv),
            "--bundle-dir", str(ws["bdir"]),
            "--ipos-path", str(ws["audit_pq"]),
            "--experiment-id", "EXP_08F_TEST",
            "--strict", "--json",
        ],
    )
    assert c_strict_ok.exit_code == 0, c_strict_ok.output


def test_stale_corrupt_provider_verification_backup_tamper_and_runtime_locks(tmp_path: Path) -> None:
    """Preflight refuses stale/incomplete provider records, corrupt backup manifests, and held scheduler locks."""
    now_dt = datetime.now(timezone.utc).replace(microsecond=0)
    today_ist = now_dt.astimezone(cutoffs.IST).date()
    ws = _build_ws(tmp_path, anchor=today_ist)
    priv = ws["priv"]

    ST.init_storage(config_dir=priv)
    ST.repair_permissions(config_dir=priv)
    bundle = RB7.load_and_validate_research_bundle(ws["bdir"])
    led = FL.ProspectiveLedgerStore(ws["rdb"])
    ds_sha = LA.validate_training_parquet(ws["audit_pq"])["parquet_sha256"]
    exp = PR.build_experiment_from_bundle(
        bundle, experiment_id="EXP_08F_EDGE", name="Edge Test", dataset_sha256=str(ds_sha), created_at_utc=now_dt - timedelta(minutes=10),
    )
    led.register_experiment(exp, allow_existing=False, require_fingerprints=True, require_packaged_bundle=True)
    led.transition_experiment_status("EXP_08F_EDGE", "FROZEN", now_utc=now_dt - timedelta(minutes=5))
    led.transition_experiment_status("EXP_08F_EDGE", "ACTIVE", now_utc=now_dt - timedelta(minutes=1))

    pv_path = PV.verification_file_path(config_dir=priv)
    pv_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Incomplete provider record (top-level status=healthy, missing timestamps or empty providers) -> MUST reject
    for bad_payload, exp_reason in (
        ({"status": "healthy", "verified": True, "providers": {"nse": {"status": "healthy"}}}, "missing_or_invalid_verification_timestamps"),
        (
            {
                "status": "healthy",
                "verified": True,
                "verified_at_utc": (now_dt + timedelta(hours=2)).isoformat(),
                "expires_at_utc": (now_dt + timedelta(hours=26)).isoformat(),
                "providers": {"nse": {"status": "healthy"}},
            },
            "future_verification_timestamp",
        ),
        (
            {
                "status": "healthy",
                "verified": True,
                "verified_at_utc": (now_dt - timedelta(hours=1)).isoformat(),
                "expires_at_utc": (now_dt + timedelta(hours=23)).isoformat(),
                "providers": {},
            },
            "insufficient_provider_verification_evidence",
        ),
    ):
        pv_path.write_text(json.dumps(bad_payload), encoding="utf-8")
        if os.name == "posix":
            os.chmod(pv_path, 0o600)
        pv_ro = PV.read_provider_verification_readonly(config_dir=priv, now_utc=now_dt)
        assert pv_ro["verified"] is False
        assert pv_ro["reason"] == exp_reason
        rd_bad_pv = RD.evaluate_readiness(
            config_dir=priv, bundle_dir=ws["bdir"], ipos_path=ws["audit_pq"], indices_parquet=ws["idx_pq"], now_utc=now_dt,
        )
        assert rd_bad_pv["ready_for_live_collection"] is False
        assert "insufficient_provider_verification_evidence" in rd_bad_pv["preflight"]["blocker_reason_codes"]

    # 2. Expired verification -> expired_provider_verification blocker
    pv_path.write_text(
        json.dumps({
            "status": "healthy",
            "verified": True,
            "verified_at_utc": (now_dt - timedelta(hours=30)).isoformat(),
            "expires_at_utc": (now_dt - timedelta(hours=6)).isoformat(),
            "providers": {"nse": {"status": "healthy"}, "chittorgarh": {"status": "healthy"}},
        }),
        encoding="utf-8",
    )
    rd_exp = RD.evaluate_readiness(
        config_dir=priv, bundle_dir=ws["bdir"], ipos_path=ws["audit_pq"], indices_parquet=ws["idx_pq"], now_utc=now_dt,
    )
    assert rd_exp["ready_for_live_collection"] is False
    assert "expired_provider_verification" in rd_exp["preflight"]["blocker_reason_codes"]

    # 3. Valid provider verification, then test corrupt backup bundle + active lock/stop sentinel blockers
    with httpx.Client(transport=httpx.MockTransport(_nse_mock_handler(today_ist, now_dt))) as c_nse, httpx.Client(
        transport=httpx.MockTransport(_cg_mock_handler(today_ist))
    ) as c_cg:
        PV.verify_live_providers(
            config_dir=priv, nse_client=c_nse, chittorgarh_client=c_cg, index_client=c_nse, now_utc=now_dt, persist=True, indices_parquet=ws["idx_pq"],
        )

    bak = BK.create_private_backup(config_dir=priv, now_utc=now_dt)
    bak_rfile = priv / "backups" / bak["bundle_name"] / "research_ledger.sqlite.bak"
    bak_rfile.write_bytes(b"corrupted-backup-bytes")

    with RT.SchedulerRuntimeLock(RT.lock_file_path(priv), worker_label="test-worker"):
        RT.request_runtime_stop(priv, dry_run=False)
        rd_locked = RD.evaluate_readiness(
            config_dir=priv, bundle_dir=ws["bdir"], ipos_path=ws["audit_pq"], indices_parquet=ws["idx_pq"], now_utc=now_dt,
        )
    codes_l = rd_locked["preflight"]["blocker_reason_codes"]
    assert "corrupt_backup_bundle" in codes_l
    assert "scheduler_runtime_lock_held" in codes_l
    assert "scheduler_stop_sentinel_present" in codes_l
    assert rd_locked["preflight"]["ready_for_operator_activation"] is False


def test_documented_runbook_commands_parse_and_dry_run_cleanly(tmp_path: Path) -> None:
    """Every command documented in LIVE_ACTIVATION.md parses cleanly without unknown options or live side effects."""
    ws = _build_ws(tmp_path, anchor=date(2026, 12, 14))
    priv = ws["priv"]

    # Verify offline dry-run & read-only commands execute cleanly with isolated args
    for argv in (
        ["research", "readiness", "--config-dir", str(priv), "--bundle-dir", str(ws["bdir"]), "--ipos-path", str(ws["audit_pq"]), "--json"],
        ["research", "storage", "inspect", "--config-dir", str(priv), "--json"],
        ["research", "storage", "init", "--dry-run", "--config-dir", str(priv), "--json"],
        ["research", "storage", "repair-permissions", "--dry-run", "--config-dir", str(priv), "--json"],
        ["research", "storage", "backup", "--dry-run", "--config-dir", str(priv), "--json"],
        ["research", "collection", "verify-live", "--dry-run", "--config-dir", str(priv), "--json"],
        ["research", "collection", "health", "--offline", "--config-dir", str(priv), "--json"],
        ["research", "experiments", "create", "--experiment-id", "EXP_DRY", "--config-dir", str(priv), "--bundle-dir", str(ws["bdir"]), "--ipos-path", str(ws["audit_pq"]), "--dry-run", "--json"],
        ["research", "scheduler", "status", "--config-dir", str(priv), "--json"],
        ["research", "scheduler", "plan", "--config-dir", str(priv), "--json"],
        ["research", "scheduler", "stop", "--dry-run", "--config-dir", str(priv), "--json"],
        ["research", "soak", "status", "--config-dir", str(priv), "--json"],
        ["research", "ledger", "status", "--db", str(ws["rdb"]), "--json"],
        ["research", "monitor", "status", "--db", str(ws["rdb"]), "--json"],
    ):
        res = runner.invoke(app, argv)
        assert res.exit_code == 0, f"{argv} failed: {res.output}"
        assert _strict_json_loads(res.output) is not None

    # Verify documented subcommand help menus parse for commands requiring initialized DBs when run live
    for help_argv in (
        ["research", "storage", "verify-restore", "--help"],
        ["research", "experiments", "validate", "--help"],
        ["research", "experiments", "freeze", "--help"],
        ["research", "experiments", "activate", "--help"],
        ["research", "experiments", "pause", "--help"],
        ["research", "experiments", "resume", "--help"],
        ["research", "soak", "start", "--help"],
        ["research", "soak", "verify", "--help"],
        ["research", "soak", "report", "--help"],
        ["research", "soak", "stop", "--help"],
        ["research", "scheduler", "run-once", "--help"],
        ["research", "scheduler", "run", "--help"],
        ["research", "monitor", "verify", "--help"],
        ["research", "monitor", "review", "--help"],
        ["research", "monitor", "disposition", "record", "--help"],
    ):
        res_h = runner.invoke(app, help_argv)
        assert res_h.exit_code == 0, f"{help_argv} failed: {res_h.output}"
