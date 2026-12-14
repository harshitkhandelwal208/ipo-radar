"""Task 08B.1 regression tests: activation enforcement, operational readiness, market scheduler,
collection orchestration, shadow inference triggers, exactly-once leases, crash recovery,
telemetry redaction, accelerated offline simulation, and private CLI isolation.
"""
from __future__ import annotations

import json
import socket
import sqlite3
import threading
import time
from contextlib import closing
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import httpx
import pandas as pd
import pytest
from typer.testing import CliRunner

from ipo_radar import config
from ipo_radar.cli.app import app
from ipo_radar.live import (
    collection as CL,
    forecast_ledger as FL,
    readiness as RD,
    shadow_scheduler as SS,
    simulation as SIM,
    snapshots,
)
from ipo_radar.model import (
    cutoffs,
    features as F,
    prospective as PR,
    research_bundle_07d as RB7,
    scheduler as MS,
)
from ipo_radar.schema import LiveIPO, Sourced


def _make_exp(
    exp_id: str = "EXP_08B1",
    *,
    bundle_version: str = "b-v1",
    bundle_sha256: str = "a" * 64,
    ordered_hash: str | None = None,
    cal_hash: str | None = None,
    source_fp: str = "srcfp08b1",
) -> PR.ProspectiveExperiment:
    ohash = ordered_hash or PR.compute_ordered_feature_schema_hash({st: F.stage_features(st) for st in F.STAGES})
    chash = cal_hash or PR.compute_calibration_config_hash(None)
    payload = dict(
        experiment_id=exp_id,
        name=f"Experiment {exp_id}",
        protocol_version=PR.PROTOCOL_VERSION_08A,
        bundle_version=bundle_version,
        bundle_sha256=bundle_sha256,
        dataset_sha256="d" * 64,
        feature_schema_version=F.FEATURE_SCHEMA_VERSION,
        feature_registry_hash=PR.compute_feature_registry_hash(),
        preprocessing_config_hash=PR.compute_preprocessing_config_hash(),
        calibration_config_hash=chash,
        ordered_feature_schema_hash=ohash,
        baseline_policy_version=PR.BASELINE_POLICY_VERSION,
        fallback_policy_version=PR.FALLBACK_POLICY_VERSION,
        source_fingerprint=source_fp,
        created_at_utc="2026-12-01T00:00:00Z",
        activated_at_utc=None,
        planned_review_date="2027-06-30",
        planned_sample_reviews=(50, 82, 166),
        min_eligible_sample_size=50,
        primary_segment="IN_MAIN",
        primary_stage="close",
        secondary_hypotheses=PR.DEFAULT_SECONDARY_HYPOTHESES,
        acceptance_criteria=dict(PR.DEFAULT_ACCEPTANCE_CRITERIA),
        power_analysis=PR.compute_prospective_power_analysis(),
        status="DRAFT",
    )
    return PR.ProspectiveExperiment(**payload, protocol_checksum=PR.compute_protocol_checksum(payload))


def _make_pred(
    *,
    ipo_id: str = "IN_MAIN:IPO_ACT",
    market: str = "IN_MAIN",
    requested_stage: str = "close",
    point_pred: float | None = 14.0,
    predicted_at_utc: str = "2026-12-10T12:35:00+00:00",
    cutoff_utc: str = "2026-12-10T12:30:00+00:00",
    bundle_version: str = "b-v1",
    bundle_hash: str = "a" * 64,
) -> RB7.ResearchPrediction:
    crec = RB7.make_closing_forecast_record(
        canonical_ipo_id=F.canonical_ipo_id(ipo_id) or ipo_id,
        ipo_id=ipo_id,
        market=market,
        source_stage="close",
        predicted_at_utc=predicted_at_utc,
        prediction_cutoff_utc=cutoff_utc,
        feature_input_hash="fh_08b1",
        bundle_version=bundle_version,
        bundle_hash=bundle_hash,
        point_pred=point_pred,
        point_source="ml_candidate",
        interval_p10=2.0,
        interval_p90=28.0,
        interval_method="rolling_cqr",
        p_positive=0.77,
        prob_source="ml_uncalibrated",
        baseline_pred=11.0,
        baseline_id="B1",
        baseline_history_hash="bh_08b1",
        fallback_reasons=[],
        missing_inputs=[],
        warnings=[],
        decision_status={"point": "candidate_for_prospective_validation", "interval": "candidate_for_prospective_validation", "probability": "candidate_for_prospective_validation"},
        data_availability={"has_issue_schedule": True},
    )
    return RB7.ResearchPrediction(
        ipo_id=ipo_id,
        market=market,
        requested_stage=requested_stage,
        source_stage="close",
        source_cutoff_utc=cutoff_utc,
        is_reused_estimate=(requested_stage == "pre_listing"),
        point_pred=point_pred,
        point_source="ml_candidate" if requested_stage != "pre_listing" else "reused_close",
        interval_p10=2.0,
        interval_p90=28.0,
        interval_method="rolling_cqr",
        p_positive=0.77,
        prob_source="ml_uncalibrated",
        fallback_reasons=[],
        missing_inputs=[],
        warnings=[],
        decision_status={"point": "candidate_for_prospective_validation", "interval": "candidate_for_prospective_validation", "probability": "candidate_for_prospective_validation"},
        bundle_version=bundle_version,
        latency_ms=1.5,
        predicted_at_utc=predicted_at_utc,
        feature_input_hash="fh_08b1",
        bundle_hash=bundle_hash,
        baseline_pred=11.0,
        baseline_id="B1",
        baseline_history_hash="bh_08b1",
        closing_record=crec,
        private_baseline_provenance={"n_segment_eligible": 25, "contributing_ipo_ids": ["IN_MAIN:P1"]},
    )


def test_experiment_activation_enforcement_all_lifecycle_states_and_protocol_checks(tmp_path: Path):
    db = tmp_path / "act_ledger.sqlite"
    store = FL.ProspectiveLedgerStore(db)

    # Reject DRAFT, FROZEN, PAUSED, COMPLETED, INVALIDATED, ARCHIVED
    lifecycle_paths = [
        ("EXP_DRAFT", []),
        ("EXP_FROZEN", ["FROZEN"]),
        ("EXP_PAUSED", ["FROZEN", "ACTIVE", "PAUSED"]),
        ("EXP_COMPLETED", ["FROZEN", "ACTIVE", "COMPLETED"]),
        ("EXP_INVALIDATED", ["FROZEN", "ACTIVE", "INVALIDATED"]),
        ("EXP_ARCHIVED", ["FROZEN", "ACTIVE", "COMPLETED", "ARCHIVED"]),
    ]
    act_dt = datetime(2026, 12, 10, 0, 0, tzinfo=timezone.utc)
    for eid, transitions in lifecycle_paths:
        store.register_experiment(_make_exp(eid))
        for st in transitions:
            store.transition_experiment_status(eid, st, now_utc=act_dt)
        with pytest.raises(PR.ExperimentNotActiveError):
            store.record_shadow_prediction(
                experiment_id=eid,
                prediction=_make_pred(ipo_id=f"IN_MAIN:{eid}"),
                open_date=date(2026, 12, 8),
                close_date=date(2026, 12, 10),
                listing_date=date(2026, 12, 15),
                scheduled_cutoff_utc="2026-12-10T12:30:00+00:00",
                timestamp_provenance="source_and_observed",
            )
        with pytest.raises(PR.ExperimentNotActiveError):
            store.record_eligibility_event(
                experiment_id=eid,
                canonical_ipo_id=f"IN_MAIN:{eid}_EL",
                company_name="Inactive Co",
                market_segment="IN_MAIN",
                requested_stage="close",
                eligibility_status="missing_schedule",
            )

    # ACTIVE missing activated_at_utc rejected at validation layer
    exp_no_ts = _make_exp("EXP_NO_TS")
    d_bad = {**exp_no_ts.to_dict(), "status": "ACTIVE", "activated_at_utc": None}
    with pytest.raises(PR.ExperimentNotActiveError):
        PR.validate_experiment_for_forecast(d_bad, forecast_created_at_utc="2026-12-10T12:35:00+00:00")

    # ACTIVE experiment checks activation timestamp, protocol, schema, bundle version/hash, calibration, baseline
    store.register_experiment(_make_exp("EXP_OK"))
    store.transition_experiment_status("EXP_OK", "FROZEN")
    store.transition_experiment_status("EXP_OK", "ACTIVE", now_utc=datetime(2026, 12, 10, 12, 0, tzinfo=timezone.utc))

    # Forecast generated BEFORE activation MUST be rejected
    with pytest.raises(PR.ExperimentNotActiveError, match="precedes experiment activation"):
        store.record_shadow_prediction(
            experiment_id="EXP_OK",
            prediction=_make_pred(ipo_id="IN_MAIN:PRE_ACT", predicted_at_utc="2026-12-10T11:59:59+00:00"),
            open_date=date(2026, 12, 8),
            close_date=date(2026, 12, 10),
            listing_date=date(2026, 12, 15),
            scheduled_cutoff_utc="2026-12-10T12:30:00+00:00",
            timestamp_provenance="source_and_observed",
        )

    # Mismatched bundle_version, bundle_hash, ordered_feature_schema_hash, calibration_config_hash, baseline_policy
    for bad_kw in (
        {"prediction": _make_pred(bundle_version="wrong-v9")},
        {"prediction": _make_pred(bundle_hash="f" * 64)},
        {"prediction": _make_pred(), "ordered_feature_schema_hash": "wrong_schema_hash"},
        {"prediction": _make_pred(), "feature_schema_version": "1999.01-bad"},
        {"prediction": _make_pred(), "calibration_config_hash": "wrong_cal_hash"},
        {"prediction": _make_pred(), "baseline_policy_version": "bad-baseline-v0"},
        {"prediction": _make_pred(), "fallback_policy_version": "bad-fallback-v0"},
        {"prediction": _make_pred(), "source_fingerprint": "wrong_src_fp"},
    ):
        with pytest.raises(PR.ProtocolMismatchError):
            store.record_shadow_prediction(
                experiment_id="EXP_OK",
                open_date=date(2026, 12, 8),
                close_date=date(2026, 12, 10),
                listing_date=date(2026, 12, 15),
                scheduled_cutoff_utc="2026-12-10T12:30:00+00:00",
                timestamp_provenance="source_and_observed",
                **bad_kw,
            )

    # Valid forecast AT or AFTER activation succeeds, and remains readable even after PAUSED/COMPLETED/ARCHIVED
    rec_ok, created = store.record_shadow_prediction(
        experiment_id="EXP_OK",
        prediction=_make_pred(ipo_id="IN_MAIN:VALID_ACT", predicted_at_utc="2026-12-10T12:35:00+00:00"),
        open_date=date(2026, 12, 8),
        close_date=date(2026, 12, 10),
        listing_date=date(2026, 12, 15),
        scheduled_cutoff_utc="2026-12-10T12:30:00+00:00",
        timestamp_provenance="source_and_observed",
    )
    assert created is True
    for st in ("PAUSED", "COMPLETED", "ARCHIVED"):
        store.transition_experiment_status("EXP_OK", st)
        got = store.get_forecast(
            experiment_id="EXP_OK",
            canonical_ipo_id="IN_MAIN:VALID_ACT",
            market_segment="IN_MAIN",
            requested_stage="close",
        )
        assert got is not None and got.prediction_id == rec_ok.prediction_id


def test_concurrent_pause_and_forecast_insertion_enforces_isolation(tmp_path: Path):
    db = tmp_path / "pause_race.sqlite"
    store = FL.ProspectiveLedgerStore(db)
    store.register_experiment(_make_exp("EXP_PAUSE_RACE"))
    store.transition_experiment_status("EXP_PAUSE_RACE", "FROZEN")
    store.transition_experiment_status("EXP_PAUSE_RACE", "ACTIVE", now_utc=datetime(2026, 12, 10, 0, 0, tzinfo=timezone.utc))

    barrier = threading.Barrier(5)
    outcomes: list[str] = []
    lock = threading.Lock()

    def _pause_worker() -> None:
        barrier.wait()
        store.transition_experiment_status("EXP_PAUSE_RACE", "PAUSED", reason="concurrent pause")
        with lock:
            outcomes.append("paused")

    def _insert_worker(idx: int) -> None:
        barrier.wait()
        try:
            store.record_shadow_prediction(
                experiment_id="EXP_PAUSE_RACE",
                prediction=_make_pred(ipo_id=f"IN_MAIN:RACE_IPO_{idx}"),
                open_date=date(2026, 12, 8),
                close_date=date(2026, 12, 10),
                listing_date=date(2026, 12, 15),
                scheduled_cutoff_utc="2026-12-10T12:30:00+00:00",
                timestamp_provenance="source_and_observed",
            )
            tag = "committed"
        except PR.ExperimentNotActiveError:
            tag = "rejected_not_active"
        with lock:
            outcomes.append(tag)

    threads = [threading.Thread(target=_pause_worker)] + [
        threading.Thread(target=_insert_worker, args=(i,)) for i in range(4)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert "paused" in outcomes
    assert all(x in ("paused", "committed", "rejected_not_active") for x in outcomes)
    # After pause settled, subsequent insertion MUST be rejected 100% of the time
    with pytest.raises(PR.ExperimentNotActiveError):
        store.record_shadow_prediction(
            experiment_id="EXP_PAUSE_RACE",
            prediction=_make_pred(ipo_id="IN_MAIN:AFTER_PAUSE"),
            open_date=date(2026, 12, 8),
            close_date=date(2026, 12, 10),
            listing_date=date(2026, 12, 15),
            scheduled_cutoff_utc="2026-12-10T12:30:00+00:00",
            timestamp_provenance="source_and_observed",
        )


def test_operational_readiness_distinguishes_all_stages_without_db_mutation_or_network(tmp_path: Path, monkeypatch):
    def _deny_net(*args, **kwargs):
        raise AssertionError("network prohibited in readiness check")
    monkeypatch.setattr(socket, "create_connection", _deny_net)

    rdb = tmp_path / "missing_research.sqlite"
    sdb = tmp_path / "missing_state.sqlite"
    sch_db = tmp_path / "missing_scheduler.sqlite"
    missing_bdir = tmp_path / "no_bundle"
    missing_parquet = tmp_path / "no_ipos.parquet"

    # 1. Missing everything -> only offline simulation ready (tz/calendar/scheduler), nothing created!
    rep0 = RD.evaluate_readiness(
        research_db=rdb,
        bundle_dir=missing_bdir,
        state_db=sdb,
        scheduler_db=sch_db,
        ipos_path=missing_parquet,
    )
    assert not rdb.exists() and not sdb.exists() and not sch_db.exists()
    assert rep0["offline_only"] is True and rep0["network_calls"] == 0
    assert rep0["ready_for_offline_simulation"] is True
    assert rep0["ready_for_experiment_registration"] is False
    assert rep0["ready_for_shadow_logging"] is False
    assert rep0["ready_for_live_collection"] is False
    assert rep0["operational_soak_complete"] is False
    assert rep0["provider_readiness"] == "pending_live_verification"
    checks0 = {c["id"]: c for c in rep0["checks"]}
    assert checks0["research_bundle_exists"]["ok"] is False and checks0["research_bundle_exists"]["failure_reason"]
    assert checks0["research_db_available"]["ok"] is False and checks0["research_db_available"]["status"] == "pending"

    # 2. Valid bundle + audited parquet (if present in repo) + initialized research DB + FROZEN != shadow ready!
    hist_df, idx_df = SIM._make_synthetic_history_and_indices(date(2026, 12, 7))
    bdir = SIM._build_lightweight_synthetic_bundle(tmp_path / "valid_bundle", hist_df, idx_df)
    bundle = RB7.load_and_validate_research_bundle(bdir)
    snapshots.migrate(sdb)
    import os as _os
    _os.chmod(sdb, 0o600)
    store = FL.ProspectiveLedgerStore(rdb)
    no_cfg = tmp_path / "no_cfg.toml"

    # Check with real audited parquet if present in repo
    real_pq = config.IPOS_PARQUET
    if real_pq.is_file():
        rep_draft = RD.evaluate_readiness(
            research_db=rdb, bundle_dir=bdir, state_db=sdb, scheduler_db=sch_db, ipos_path=real_pq, config_file=no_cfg,
        )
        assert rep_draft["ready_for_experiment_registration"] is True
        assert rep_draft["ready_for_shadow_logging"] is False  # No experiment registered yet!

        exp = PR.build_experiment_from_bundle(bundle, experiment_id="RD_EXP", name="Readiness Test", dataset_sha256="x")
        store.register_experiment(exp)
        store.transition_experiment_status("RD_EXP", "FROZEN")
        rep_frozen = RD.evaluate_readiness(
            research_db=rdb, bundle_dir=bdir, state_db=sdb, scheduler_db=sch_db, ipos_path=real_pq, config_file=no_cfg,
        )
        assert rep_frozen["ready_for_shadow_logging"] is False  # FROZEN != ACTIVE!

        store.transition_experiment_status("RD_EXP", "ACTIVE")
        rep_active = RD.evaluate_readiness(
            research_db=rdb, bundle_dir=bdir, state_db=sdb, scheduler_db=sch_db, ipos_path=real_pq, config_file=no_cfg,
        )
        assert rep_active["ready_for_shadow_logging"] is True
        assert rep_active["ready_for_live_collection"] is False  # Never true offline
        assert rep_active["operational_soak_complete"] is False


def test_market_session_scheduler_calendar_holidays_extended_shortened_rescheduled_withdrawn_and_conflicting():
    hol = date(2026, 12, 9)  # Wednesday
    cal = MS.MarketCalendar(holidays=frozenset({hol}))

    # Upcoming, opening, holiday, extended (>3 days), shortened (1-day)
    ext_ipo = LiveIPO(
        ipo_id="MAIN:EXT", market="IN_MAIN", company="Extended Co",
        open_date=date(2026, 12, 7), close_date=date(2026, 12, 14), listing_date=date(2026, 12, 17),
    )
    res_up = MS.resolve_ipo_schedule(ext_ipo, cal, now_utc=SIM._ist_utc(date(2026, 12, 6), 12, 0))
    assert res_up.session_state == "upcoming"
    assert res_up.windows["pre_open"].window_state == "pending"

    res_hol = MS.resolve_ipo_schedule(ext_ipo, cal, now_utc=SIM._ist_utc(hol, 12, 0))
    assert res_hol.session_state == "non_trading_day"
    assert res_hol.bidding_days == 5  # Dec 7, 8, 10, 11, 14 (skips Dec 9 holiday + Dec 12-13 weekend)
    should_poll_hol, reason_hol = MS.should_poll_providers([res_hol], cal, now_utc=SIM._ist_utc(hol, 12, 0))
    assert should_poll_hol is False and "non_trading_day" in reason_hol

    # Shortened 1-day issue skips day2
    short_ipo = LiveIPO(
        ipo_id="SME:SHORT", market="IN_SME", company="Short Co",
        open_date=date(2026, 12, 8), close_date=date(2026, 12, 8), listing_date=date(2026, 12, 11),
    )
    res_short = MS.resolve_ipo_schedule(short_ipo, cal, now_utc=SIM._ist_utc(date(2026, 12, 8), 18, 5))
    assert res_short.windows["day2"].window_state == "skipped"
    assert res_short.windows["close"].window_state == "due"

    # Rescheduled IPO updates pending close window
    res_resched = MS.resolve_ipo_schedule(
        ext_ipo, cal, now_utc=SIM._ist_utc(date(2026, 12, 10), 12, 0),
        previous_schedule={"open_date": "2026-12-07", "close_date": "2026-12-10", "listing_date": "2026-12-15"},
    )
    assert res_resched.rescheduled is True and "schedule_rescheduled" in res_resched.reasons

    # Withdrawn and cancelled IPOs
    w_ipo = LiveIPO(ipo_id="MAIN:WDR", market="IN_MAIN", company="Withdrawn Co", status="withdrawn", open_date=date(2026, 12, 7), close_date=date(2026, 12, 10))
    res_w = MS.resolve_ipo_schedule(w_ipo, cal, now_utc=SIM._ist_utc(date(2026, 12, 8), 12, 0))
    assert res_w.schedule_status == "withdrawn"
    assert all(w.window_state == "withdrawn" for w in res_w.windows.values())

    c_ipo = LiveIPO(ipo_id="MAIN:CNC", market="IN_MAIN", company="Cancelled Co", warnings=["issue cancelled by issuer"])
    res_c = MS.resolve_ipo_schedule(c_ipo, cal, now_utc=SIM._ist_utc(date(2026, 12, 8), 12, 0))
    assert res_c.schedule_status == "cancelled"

    # Missing & conflicting schedules -> explicit unavailable / uncertain
    miss_ipo = LiveIPO(ipo_id="MAIN:MISS", market="IN_MAIN", company="Missing Sched Co")
    res_m = MS.resolve_ipo_schedule(miss_ipo, cal, now_utc=SIM._ist_utc(date(2026, 12, 8), 12, 0))
    assert res_m.schedule_status == "unavailable"

    conf_ipo = LiveIPO(
        ipo_id="MAIN:CONF", market="IN_MAIN", company="Conflicting Co",
        open_date=date(2026, 12, 7), close_date=date(2026, 12, 10),
        warnings=["close_date disagree: nse 2026-12-10 vs chittorgarh 2026-12-11"],
    )
    res_conf = MS.resolve_ipo_schedule(conf_ipo, cal, now_utc=SIM._ist_utc(date(2026, 12, 8), 12, 0))
    assert res_conf.schedule_status == "uncertain" and "conflicting_source_schedule" in res_conf.reasons


def test_collection_orchestrator_retries_429_timeout_coalescing_and_outages(tmp_path: Path):
    clock = SIM.VirtualClock(datetime(2026, 12, 10, 12, 0, tzinfo=timezone.utc))
    sleeps: list[float] = []
    nse_calls = 0

    def _nse_flaky(as_of: datetime) -> CL.ProviderFetchResult:
        nonlocal nse_calls
        nse_calls += 1
        if nse_calls == 1:
            raise CL.RateLimitedError("HTTP 429 rate limited", retry_after_s=2.0)
        if nse_calls == 2:
            raise httpx.ReadTimeout("simulated timeout")
        return CL.ProviderFetchResult(
            provider="nse",
            ipos=[LiveIPO(
                ipo_id="IN_MAIN:COL1", market="IN_MAIN", company="Col Co",
                open_date=date(2026, 12, 8), close_date=date(2026, 12, 10), listing_date=date(2026, 12, 15),
                sub={"sub_total": Sourced(12.5, "nse", as_of)}, sources=["nse"],
            )],
        )

    def _cg_down(as_of: datetime) -> CL.ProviderFetchResult:
        raise CL.SourceError("chittorgarh 503 down")

    cfg = CL.CollectionConfig(
        state_db=tmp_path / "state.sqlite",
        cache_path=tmp_path / "cache" / "shadow_merged.json",
        allow_live_network=False,
        skip_when_no_active_ipo=False,
    )
    pol = CL.ProviderPolicy(name="nse", min_interval_s=0.0, max_retries=2, base_backoff_s=0.5)
    pol_cg = CL.ProviderPolicy(name="chittorgarh", min_interval_s=0.0, max_retries=1, base_backoff_s=0.25)

    # First verify HttpLiveProvider is blocked when allow_live_network=False
    live_orch = CL.CollectionOrchestrator([CL.HttpLiveProvider("nse")], cfg=cfg, clock=clock)
    with pytest.raises(CL.LiveCollectionDisabledError):
        live_orch.collect(force=True)

    orch = CL.CollectionOrchestrator(
        [CL.SyntheticDataProvider("nse", _nse_flaky, policy=pol),
         CL.SyntheticDataProvider("chittorgarh", _cg_down, policy=pol_cg)],
        cfg=cfg,
        clock=clock,
        sleep_fn=lambda s: sleeps.append(s),
    )

    # Partial outage: NSE succeeds on 3rd attempt (after 429 + timeout), Chittorgarh fails
    res = orch.collect(force=True, coalesce_key="k1")
    assert res.ok is True and res.outage_type == "partial"
    assert res.snapshots_inserted == 1
    assert orch.health["nse"].rate_limit_hits == 1
    assert orch.health["nse"].timeout_hits == 1
    assert any(s == 2.0 for s in sleeps)

    # Concurrent duplicate request coalescing: only 1 leader executes!
    nse_calls_before = nse_calls
    barrier = threading.Barrier(4)
    coalesced_results: list[CL.CollectionCycleResult] = []
    lk = threading.Lock()

    def _slow_nse(as_of: datetime) -> CL.ProviderFetchResult:
        nonlocal nse_calls
        nse_calls += 1
        time.sleep(0.05)
        return CL.ProviderFetchResult(
            provider="nse",
            ipos=[LiveIPO(
                ipo_id="IN_MAIN:COL1", market="IN_MAIN", company="Col Co",
                open_date=date(2026, 12, 8), close_date=date(2026, 12, 10), listing_date=date(2026, 12, 15),
                sub={"sub_total": Sourced(13.0, "nse", as_of)}, sources=["nse"],
            )],
        )

    orch2 = CL.CollectionOrchestrator(
        [CL.SyntheticDataProvider("nse", _slow_nse, policy=pol)],
        cfg=cfg,
        clock=clock,
        sleep_fn=lambda s: None,
    )

    def _worker() -> None:
        barrier.wait()
        r = orch2.collect(force=True, coalesce_key="same_window")
        with lk:
            coalesced_results.append(r)

    ths = [threading.Thread(target=_worker) for _ in range(4)]
    for t in ths:
        t.start()
    for t in ths:
        t.join()

    assert nse_calls - nse_calls_before == 1  # Coalesced to 1 provider call!
    assert sum(1 for r in coalesced_results if not r.coalesced) == 1
    assert sum(1 for r in coalesced_results if r.coalesced) == 3
    assert cfg.cache_path.is_file()  # Atomic cache written on full success

    # Complete outage preserves existing cache as stale
    orch_out = CL.CollectionOrchestrator(
        [CL.SyntheticDataProvider("nse", _cg_down, policy=pol_cg)],
        cfg=cfg,
        clock=clock,
        sleep_fn=lambda s: None,
    )
    res_out = orch_out.collect(force=True, coalesce_key="outage")
    assert res_out.ok is False and res_out.outage_type == "complete" and res_out.cache_stale is True
    assert len(res_out.ipos) == 1  # Stale cache preserved!


def test_shadow_scheduler_recovery_stale_abstention_and_multi_experiment_isolation(tmp_path: Path):
    hist_df, idx_df = SIM._make_synthetic_history_and_indices(date(2026, 12, 7))
    bdir = SIM._build_lightweight_synthetic_bundle(tmp_path / "bundle", hist_df, idx_df)
    bundle = RB7.load_and_validate_research_bundle(bdir)

    ledger = FL.ProspectiveLedgerStore(tmp_path / "research.sqlite")
    sch_store = SS.SchedulerStateStore(tmp_path / "scheduler.sqlite")
    state_db = tmp_path / "state.sqlite"
    snapshots.migrate(state_db)

    t_act = datetime(2026, 12, 7, 3, 0, tzinfo=timezone.utc)
    for eid in ("EXP_ISO_1", "EXP_ISO_2"):
        exp = PR.build_experiment_from_bundle(bundle, experiment_id=eid, name=eid, dataset_sha256="ds")
        ledger.register_experiment(exp)
        ledger.transition_experiment_status(eid, "FROZEN")
        ledger.transition_experiment_status(eid, "ACTIVE", now_utc=t_act)

    # Record a stale snapshot (40 hours old at close) for STALE_IPO, and fresh snapshot for FRESH_IPO
    close_cutoff = SIM._ist_utc(date(2026, 12, 10), 18, 0)
    stale_obs = close_cutoff - timedelta(hours=40)
    fresh_obs = close_cutoff - timedelta(minutes=5)
    stale_ipo = LiveIPO(
        ipo_id="IN_MAIN:STALE_IPO", market="IN_MAIN", company="Stale Co",
        open_date=date(2026, 12, 8), close_date=date(2026, 12, 10), listing_date=date(2026, 12, 15),
        price_low=100.0, price_high=110.0, lot_size=130, issue_size_m=3000.0,
        sub={"sub_total": Sourced(5.0, "nse", stale_obs)},
    )
    fresh_ipo = LiveIPO(
        ipo_id="IN_MAIN:FRESH_IPO", market="IN_MAIN", company="Fresh Co",
        open_date=date(2026, 12, 8), close_date=date(2026, 12, 10), listing_date=date(2026, 12, 15),
        price_low=100.0, price_high=110.0, lot_size=130, issue_size_m=3000.0,
        sub={"sub_total": Sourced(15.0, "nse", fresh_obs)},
    )
    snapshots.record([stale_ipo], day=date(2026, 12, 8), taken_at=stale_obs, db_path=state_db, fetch_id="f_stale")
    snapshots.record([fresh_ipo], day=date(2026, 12, 10), taken_at=fresh_obs, db_path=state_db, fetch_id="f_fresh")

    # Simulate crashed worker holding an expired lease on EXP_ISO_1 FRESH_IPO close
    sch_store.acquire_window_lease(
        experiment_id="EXP_ISO_1",
        canonical_ipo_id="IN_MAIN:FRESH_IPO",
        market_segment="IN_MAIN",
        requested_stage="close",
        scheduled_cutoff_utc=close_cutoff,
        late_deadline_utc=close_cutoff + timedelta(hours=1),
        outcome_available_utc=SIM._ist_utc(date(2026, 12, 15), 10, 0),
        worker_id="dead-worker",
        now_utc=close_cutoff + timedelta(seconds=10),
        lease_ttl_seconds=15.0,
    )

    clock = SIM.VirtualClock(close_cutoff + timedelta(minutes=2))
    col = CL.CollectionOrchestrator(
        [CL.SyntheticDataProvider("nse", lambda _: [stale_ipo, fresh_ipo])],
        cfg=CL.CollectionConfig(state_db=state_db, cache_path=tmp_path / "cache.json", skip_when_no_active_ipo=False),
        clock=clock,
        sleep_fn=lambda _: None,
    )
    sched = SS.ShadowScheduler(
        ledger_store=ledger,
        scheduler_store=sch_store,
        collection=col,
        bundle_dir=bdir,
        history_df=hist_df,
        indices_df=idx_df,
        clock=clock,
    )

    # Run only EXP_ISO_1 at close (reclaiming dead-worker lease!)
    out1 = sched.run_cycle(experiment_ids=["EXP_ISO_1"])
    assert out1["recovery"]["reclaimed_expired_leases"] == 1

    rec_stale = ledger.get_forecast(
        experiment_id="EXP_ISO_1", canonical_ipo_id="IN_MAIN:STALE_IPO", market_segment="IN_MAIN", requested_stage="close",
    )
    assert rec_stale is not None and rec_stale.eligibility_status == "stale_input" and rec_stale.point_pred is None

    rec_fresh_1 = ledger.get_forecast(
        experiment_id="EXP_ISO_1", canonical_ipo_id="IN_MAIN:FRESH_IPO", market_segment="IN_MAIN", requested_stage="close",
    )
    assert rec_fresh_1 is not None and rec_fresh_1.eligibility_status == "forecast_generated"

    # EXP_ISO_2 did NOT run close -> EXP_ISO_2 pre_listing MUST NOT leak EXP_ISO_1's close!
    clock.set(SIM._ist_utc(date(2026, 12, 15), 9, 5))
    sched.run_cycle(experiment_ids=["EXP_ISO_1", "EXP_ISO_2"])

    pl_1 = ledger.get_forecast(
        experiment_id="EXP_ISO_1", canonical_ipo_id="IN_MAIN:FRESH_IPO", market_segment="IN_MAIN", requested_stage="pre_listing",
    )
    pl_2 = ledger.get_forecast(
        experiment_id="EXP_ISO_2", canonical_ipo_id="IN_MAIN:FRESH_IPO", market_segment="IN_MAIN", requested_stage="pre_listing",
    )
    assert pl_1 is not None and pl_1.reused_from_prediction_id == rec_fresh_1.prediction_id
    assert pl_2 is not None and pl_2.reused_from_prediction_id is None and pl_2.point_pred is None
    assert pl_2.eligibility_status == "missed_prediction_window"

    # Telemetry redacted cleanly (no /home/ paths)
    tel_json = json.dumps(out1["telemetry"])
    assert "/home/" not in tel_json


def test_accelerated_offline_simulation_and_cli_commands(tmp_path: Path, monkeypatch):
    def _deny_net(*args, **kwargs):
        raise AssertionError("network prohibited in offline simulation and CLI")
    monkeypatch.setattr(socket, "create_connection", _deny_net)

    # Redirect real config paths so CLI tests never touch ~/.config/ipo-radar
    iso_cfg = tmp_path / "cfg"
    monkeypatch.setattr(config, "CONFIG_DIR", iso_cfg)
    monkeypatch.setattr(config, "RESEARCH_DB", iso_cfg / "research_ledger.sqlite")
    monkeypatch.setattr(config, "SCHEDULER_DB", iso_cfg / "shadow_scheduler.sqlite")
    monkeypatch.setattr(config, "STATE_DB", iso_cfg / "state.sqlite")
    monkeypatch.setattr(config, "LIVE_CACHE", iso_cfg / "live-cache")

    monkeypatch.setattr(config, "IPOS_PARQUET", iso_cfg / "absent.parquet")
    sim = SIM.run_offline_simulation(days=10, bundle_dir=tmp_path / "nonexistent_fallback_synth", verify=True)
    assert sim["verification"]["all_passed"] is True, f"failed checks: {sim['verification']['failed_checks']}"
    assert sim["virtual_days_simulated"] >= 10
    assert sim["live_soak_complete"] is False
    assert sim["network_calls"] == 0
    assert not config.RESEARCH_DB.exists()
    assert not config.SCHEDULER_DB.exists()

    runner = CliRunner()
    for args in (
        ["research", "readiness", "--json"],
        ["research", "scheduler", "status", "--json"],
        ["research", "scheduler", "plan", "--json"],
        ["research", "collection", "health", "--offline", "--json"],
        ["research", "shadow", "status", "--json"],
    ):
        res = runner.invoke(app, args)
        assert res.exit_code == 0, f"{args} failed: {res.output}"
        assert "/home/" not in res.output
        data = json.loads(res.output)
        assert data["network_calls"] == 0

    # Live health probe refused cleanly in Task 08B.1
    r_live_denied = runner.invoke(app, ["research", "collection", "health", "--live"])
    assert r_live_denied.exit_code != 0 and "disabled" in r_live_denied.output

    # Read-only commands created zero DB files
    assert not config.RESEARCH_DB.exists()
    assert not config.SCHEDULER_DB.exists()
    assert not config.STATE_DB.exists()

    # CLI simulation verify command passes cleanly
    r_sim_cli = runner.invoke(app, ["research", "scheduler", "verify", "--days", "10", "--bundle-dir", str(tmp_path / "no_b"), "--json"])
    assert r_sim_cli.exit_code == 0, r_sim_cli.output
    sim_cli = json.loads(r_sim_cli.output)
    assert sim_cli["verification"]["all_passed"] is True
    assert sim_cli["live_soak_complete"] is False
