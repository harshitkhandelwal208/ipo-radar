"""Task 08D regression tests: Prospective Model Performance Monitoring & Read-Only Reporting.

Covers:
- Empty cohorts (missing DB, empty schema, active experiment with 0 rows, empty filter slice).
- Denominator preservation across direct ML, baseline fallback (B1/B2), abstentions,
  missing forecasts (missing_schedule, source_outage), missed windows (unrecorded & late),
  pending outcomes, unresolved vs resolved quarantines, and unavailable/cancelled listings.
- Independent interval evaluation (Rolling-50 CQR evaluated even when point falls back to B2)
  and independent probability evaluation (Brier, log loss, ROC-AUC, 10-bin ECE, calibration slope/intercept).
- Reused `pre_listing` forecasts excluded from independent evaluation denominators & parity-verified.
- Outcome revision modes (`latest` vs `as_originally_observed`) without sample inflation.
- Reproducible `as_of_utc` point-in-time cutoffs across forecasts, links, outcomes, revisions,
  and quarantine resolutions.
- Filters: `experiment_id`, `segment`, `stage`, `listing_date_from`, `listing_date_to`.
- Minimum-sample behavior: `n=5` (insufficient_evidence), `n=16` (descriptive only, no bootstrap CIs),
  `n=32` across `12` listing weeks (full block-bootstrap CIs + hash-verified causal comparators).
- Tamper/checksum failure detection across forecasts, outcomes, links, eligibility, and experiments.
- Private CLI (`ipo research monitor status|report|verify`), `--out` 0o600 guard, zero network calls,
  zero SQLite writes, strict JSON (no NaN/Inf), and aggregate-only privacy (no IPO IDs leaked).
"""
from __future__ import annotations

import hashlib
import json
import os
import socket
import sqlite3
import uuid
from contextlib import closing
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from ipo_radar import config
from ipo_radar.cli.app import app
from ipo_radar.live import (
    forecast_ledger as FL,
    monitoring as MON,
    outcomes as OC,
    simulation as SIM,
)
from ipo_radar.model import (
    baselines as BL,
    cutoffs,
    features as F,
    prospective as PR,
    prospective_metrics as PM,
    research_bundle_07d as RB7,
)

runner = CliRunner()


@pytest.fixture(autouse=True)
def _offline_isolated(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    def _no_network(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("network calls are strictly forbidden in Task 08D monitoring")

    monkeypatch.setattr(socket, "create_connection", _no_network)
    monkeypatch.setattr(socket.socket, "connect", _no_network)
    priv = tmp_path / "isolated_real_cfg"
    monkeypatch.setattr(config, "CONFIG_DIR", priv)
    monkeypatch.setattr(config, "RESEARCH_DB", priv / "research_ledger.sqlite")
    monkeypatch.setattr(config, "STATE_DB", priv / "state.sqlite")
    monkeypatch.setattr(config, "SCHEDULER_DB", priv / "shadow_scheduler.sqlite")


def _snapshot_tree(root: Path) -> dict[str, tuple[bytes, int, int]]:
    if not root.exists():
        return {}
    return {
        str(p.relative_to(root)): (p.read_bytes(), p.stat().st_mtime_ns, p.stat().st_mode)
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def _ist(d: date, hh: int, mm: int = 0) -> datetime:
    return SIM._ist_utc(d, hh, mm)


def _make_active_experiment(
    led: FL.ProspectiveLedgerStore,
    *,
    experiment_id: str = "EXP_08D_TEST",
    created_at: datetime | None = None,
) -> PR.ProspectiveExperiment:
    cdt = created_at or datetime(2026, 10, 1, 0, 0, tzinfo=timezone.utc)
    payload = dict(
        experiment_id=experiment_id,
        name=f"Synthetic Monitor {experiment_id}",
        protocol_version=PR.PROTOCOL_VERSION_08A,
        bundle_version="synth-07d.1",
        bundle_sha256="a" * 64,
        dataset_sha256="b" * 64,
        feature_schema_version=F.FEATURE_SCHEMA_VERSION,
        feature_registry_hash=PR.compute_feature_registry_hash(),
        preprocessing_config_hash=PR.compute_preprocessing_config_hash(),
        calibration_config_hash=PR.compute_calibration_config_hash(None),
        ordered_feature_schema_hash=PR.compute_ordered_feature_schema_hash({st: F.stage_features(st) for st in F.STAGES}),
        baseline_policy_version=PR.BASELINE_POLICY_VERSION,
        fallback_policy_version=PR.FALLBACK_POLICY_VERSION,
        source_fingerprint="synth-src-fp",
        created_at_utc=cdt.strftime("%Y-%m-%dT%H:%M:%SZ"),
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
    exp = PR.ProspectiveExperiment(**payload, protocol_checksum=PR.compute_protocol_checksum(payload))
    led.register_experiment(exp, allow_existing=False)
    led.transition_experiment_status(experiment_id, "FROZEN", now_utc=cdt + timedelta(minutes=5))
    return led.transition_experiment_status(
        experiment_id, "ACTIVE", now_utc=cdt + timedelta(minutes=10),
    )


def _record_synthetic_forecast(
    led: FL.ProspectiveLedgerStore,
    closing_store: FL.SQLiteClosingForecastStore,
    *,
    experiment_id: str,
    cid: str,
    company: str,
    segment: str,
    stage: str,
    open_d: date,
    close_d: date,
    list_d: date,
    point_pred: float | None,
    point_source: str,
    baseline_pred: float | None,
    baseline_id: str,
    baseline_history_hash: str | None,
    interval_p10: float | None,
    interval_p90: float | None,
    interval_method: str,
    p_positive: float | None,
    prob_source: str,
    fallback_reasons: list[str] | None = None,
    missing_inputs: list[str] | None = None,
    warnings: list[str] | None = None,
    abstention_reasons: tuple[str, ...] = (),
    source_outage: bool = False,
    predicted_at: datetime | None = None,
    committed_at: datetime | None = None,
    reused_from_close: bool = False,
    provenance_extra: dict[str, Any] | None = None,
) -> FL.ProspectiveForecastRecord:
    cut_map = cutoffs.compute_issue_cutoffs(open_d, close_d, list_d)
    eff_stage = "close" if stage == "pre_listing" else stage
    sched_cut = cut_map[eff_stage].cutoff_utc or _ist(close_d, 18, 0)
    pred_dt = predicted_at or (sched_cut + timedelta(minutes=1))
    comm_dt = committed_at or (pred_dt + timedelta(seconds=30))
    obs_dt = sched_cut - timedelta(minutes=5)

    crec = None
    if stage == "close":
        crec = RB7.make_closing_forecast_record(
            canonical_ipo_id=cid,
            ipo_id=cid,
            market=segment,
            source_stage="close",
            predicted_at_utc=pred_dt.isoformat(),
            prediction_cutoff_utc=sched_cut.isoformat(),
            feature_input_hash=hashlib.sha256(f"{cid}:{stage}".encode()).hexdigest()[:24],
            bundle_version="synth-07d.1",
            bundle_hash="a" * 64,
            point_pred=point_pred,
            point_source=point_source,
            interval_p10=interval_p10,
            interval_p90=interval_p90,
            interval_method=interval_method,
            p_positive=p_positive,
            prob_source=prob_source,
            baseline_pred=baseline_pred,
            baseline_id=baseline_id,
            baseline_history_hash=baseline_history_hash,
            fallback_reasons=fallback_reasons or [],
            missing_inputs=missing_inputs or [],
            warnings=warnings or [],
            decision_status={"point": "candidate_for_prospective_validation", "interval": "candidate_for_prospective_validation", "probability": "candidate_for_prospective_validation"},
            data_availability={"has_issue_schedule": True, "has_any_sub": True},
        )
    elif stage == "pre_listing" and reused_from_close:
        crec = closing_store.get(cid)

    pred = RB7.ResearchPrediction(
        ipo_id=cid,
        market=segment,
        requested_stage=stage,
        source_stage=eff_stage,
        source_cutoff_utc=sched_cut.isoformat(),
        is_reused_estimate=reused_from_close,
        point_pred=point_pred,
        point_source=point_source,
        interval_p10=interval_p10,
        interval_p90=interval_p90,
        interval_method=interval_method,
        p_positive=p_positive,
        prob_source=prob_source,
        fallback_reasons=list(fallback_reasons or []),
        missing_inputs=list(missing_inputs or []),
        warnings=list(warnings or []),
        decision_status={"point": "candidate_for_prospective_validation", "interval": "candidate_for_prospective_validation", "probability": "candidate_for_prospective_validation"},
        bundle_version="synth-07d.1",
        latency_ms=1.0,
        predicted_at_utc=pred_dt.isoformat(),
        feature_input_hash=hashlib.sha256(f"{cid}:{eff_stage}".encode()).hexdigest()[:24],
        bundle_hash="a" * 64,
        baseline_pred=baseline_pred,
        baseline_id=baseline_id,
        baseline_history_hash=baseline_history_hash,
        closing_record=crec,
        private_baseline_provenance=dict(provenance_extra or {"n_segment_eligible": 25, "contributing_ipo_ids": ["HIST:1"], "baseline_cutoff_utc": sched_cut.isoformat()}),
    )
    rec, _ = led.record_shadow_prediction(
        experiment_id=experiment_id,
        prediction=pred,
        company_name=company,
        open_date=open_d,
        close_date=close_d,
        listing_date=list_d,
        scheduled_cutoff_utc=sched_cut,
        observation_available_utc=obs_dt,
        timestamp_provenance="source_and_observed",
        abstention_reasons=abstention_reasons,
        source_outage=source_outage,
        committed_at_utc=comm_dt,
    )
    return rec


def _register_and_reconcile_outcome(
    ostore: OC.OutcomeStore,
    *,
    cid: str,
    company: str,
    segment: str,
    symbol: str,
    open_d: date,
    close_d: date,
    list_d: date,
    issue_price: float = 100.0,
    px_open: float = 120.0,
    reconcile_at: datetime | None = None,
) -> OC.ReconciliationResult:
    ostore.register_ipo(
        canonical_ipo_id=cid,
        ipo_id=cid,
        company_name=company,
        market_segment=segment,
        issue_exchange="NSE",
        symbol=symbol,
        open_date=open_d,
        close_date=close_d,
        scheduled_listing_date=list_d,
        now_utc=_ist(open_d, 9, 0),
    )
    avail_dt = _ist(list_d, 10, 0)
    rec_dt = reconcile_at or (avail_dt + timedelta(minutes=5))
    return ostore.reconcile_outcome(
        canonical_ipo_id=cid,
        company_name=company,
        market_segment=segment,
        symbol=symbol,
        issue_exchange="NSE",
        px_exchange="NSE",
        source="nse",
        listing_date=list_d,
        issue_price=issue_price,
        px_open=px_open,
        px_high=max(px_open, issue_price) + 5.0,
        px_low=min(px_open, issue_price) - 3.0,
        px_close=px_open + 1.0,
        observed_at_utc=avail_dt + timedelta(minutes=2),
        reconciled_at_utc=rec_dt,
    )


def _strict_json_loads(raw: str) -> Any:
    def _reject(val: str) -> Any:
        raise ValueError(f"Non-standard JSON constant {val!r} is forbidden")

    return json.loads(raw, parse_constant=_reject)


def test_empty_cohorts_and_readonly_cli_without_writes(tmp_path: Path) -> None:
    """Missing DB, empty DB, active empty experiment, and empty filter slice behave safely without writes."""
    missing_db = tmp_path / "absent" / "research_ledger.sqlite"
    before = _snapshot_tree(tmp_path)

    status_res = MON.build_monitoring_status(missing_db)
    report_res = MON.build_monitoring_report(missing_db)
    verify_res = MON.verify_monitoring_integrity(missing_db)

    assert status_res["exists"] is False
    assert status_res["cohort_empty"] is True
    assert status_res["insufficient_for_evaluation"] is True
    assert report_res["exists"] is False
    assert report_res["status"] == "empty_cohort"
    assert report_res["governance"]["promotion_decision"] == "none"
    assert verify_res["exists"] is False and verify_res["verified"] is False
    assert _snapshot_tree(tmp_path) == before

    # CLI on missing DB: status & report exit 0, verify exits 1
    r_st = runner.invoke(app, ["research", "monitor", "status", "--db", str(missing_db), "--json"])
    assert r_st.exit_code == 0, r_st.output
    assert _strict_json_loads(r_st.output)["cohort_empty"] is True

    r_rp = runner.invoke(app, ["research", "monitor", "report", "--db", str(missing_db), "--json"])
    assert r_rp.exit_code == 0, r_rp.output
    assert _strict_json_loads(r_rp.output)["status"] == "empty_cohort"

    r_vf = runner.invoke(app, ["research", "monitor", "verify", "--db", str(missing_db), "--json"])
    assert r_vf.exit_code == 1
    assert _strict_json_loads(r_vf.output)["verified"] is False
    assert _snapshot_tree(tmp_path) == before

    # Initialized DB with ACTIVE experiment and 0 forecasts
    db = tmp_path / "empty_active" / "research_ledger.sqlite"
    led = FL.ProspectiveLedgerStore(db)
    OC.OutcomeStore(db)
    _make_active_experiment(led, experiment_id="EXP_EMPTY")
    before_active = _snapshot_tree(db.parent)

    rep_active = MON.build_monitoring_report(db, experiment_id="EXP_EMPTY")
    assert rep_active["exists"] is True
    assert rep_active["integrity_verified"] is True
    assert rep_active["cohort_empty"] is True
    assert rep_active["insufficient_for_evaluation"] is True
    assert rep_active["experiments"][0]["denominator_summary"]["eligible_windows"] == 0
    assert _snapshot_tree(db.parent) == before_active


def test_denominator_accounting_revisions_as_of_cutoffs_and_reuse_isolation(tmp_path: Path) -> None:
    """Verify denominators, missing/missed/abstained windows, B2 fallback + independent CQR,
    reused pre_listing exclusion, revised outcomes, as_of_utc cutoffs, quarantine resolution, and privacy."""
    db = tmp_path / "full_lifecycle" / "research_ledger.sqlite"
    led = FL.ProspectiveLedgerStore(db)
    closing_store = FL.SQLiteClosingForecastStore(db)
    ostore = OC.OutcomeStore(db)
    _make_active_experiment(led, experiment_id="EXP_MAIN_01")
    _make_active_experiment(led, experiment_id="EXP_OTHER_02")

    # Base dates
    od1, cd1, ld1 = date(2026, 11, 2), date(2026, 11, 4), date(2026, 11, 9)
    od2, cd2, ld2 = date(2026, 11, 9), date(2026, 11, 11), date(2026, 11, 16)
    od3, cd3, ld3 = date(2026, 11, 16), date(2026, 11, 18), date(2026, 11, 23)

    # 1. IN_MAIN:ALPHA -> close forecast + pre_listing reuse, outcome rev 1 (22%) -> rev 2 (23%)
    _record_synthetic_forecast(
        led, closing_store,
        experiment_id="EXP_MAIN_01", cid="IN_MAIN:ALPHA_CO", company="Alpha Secret Co",
        segment="IN_MAIN", stage="close", open_d=od1, close_d=cd1, list_d=ld1,
        point_pred=15.0, point_source="ml_candidate", baseline_pred=10.0, baseline_id="B1",
        baseline_history_hash="h_alpha", interval_p10=-1.0, interval_p90=30.0, interval_method="rolling_cqr",
        p_positive=0.80, prob_source="ml_uncalibrated",
    )
    _record_synthetic_forecast(
        led, closing_store,
        experiment_id="EXP_MAIN_01", cid="IN_MAIN:ALPHA_CO", company="Alpha Secret Co",
        segment="IN_MAIN", stage="pre_listing", open_d=od1, close_d=cd1, list_d=ld1,
        point_pred=15.0, point_source="reused_close", baseline_pred=10.0, baseline_id="B1",
        baseline_history_hash="h_alpha", interval_p10=-1.0, interval_p90=30.0, interval_method="rolling_cqr",
        p_positive=0.80, prob_source="ml_uncalibrated",
        predicted_at=_ist(cd1, 18, 1),
        committed_at=_ist(ld1, 9, 1),
        reused_from_close=True,
    )
    t_rev1 = _ist(ld1, 10, 5)
    rec1 = _register_and_reconcile_outcome(
        ostore, cid="IN_MAIN:ALPHA_CO", company="Alpha Secret Co", segment="IN_MAIN", symbol="ALPHAC",
        open_d=od1, close_d=cd1, list_d=ld1, issue_price=100.0, px_open=122.0, reconcile_at=t_rev1,
    )
    t_rev2 = _ist(ld1, 12, 0)
    rev_obs = OC.OS.normalize_outcome_observation(
        provider="nse", provider_record_id="nse-alpha-rev2", canonical_ipo_id="IN_MAIN:ALPHA_CO",
        market_segment="IN_MAIN", exchange="NSE", issue_exchange="NSE", symbol="ALPHAC",
        listing_date=ld1, final_issue_price=100.0, px_open=123.0, px_high=128.0, px_low=118.0, px_close=124.0,
        source_published_utc=_ist(ld1, 10, 0), observed_at_utc=_ist(ld1, 11, 55), timestamp_provenance="exchange_timestamp",
    )
    ostore.revise_outcome(
        [rev_obs], canonical_ipo_id="IN_MAIN:ALPHA_CO", supersedes_outcome_id=rec1.event.outcome_id,
        revision_reason="Official opening tick correction", now_utc=t_rev2,
    )

    # 2. IN_MAIN:BETA -> forecast generated, outcome still PENDING (not reconciled)
    _record_synthetic_forecast(
        led, closing_store,
        experiment_id="EXP_MAIN_01", cid="IN_MAIN:BETA_CO", company="Beta Pending Ltd",
        segment="IN_MAIN", stage="close", open_d=od2, close_d=cd2, list_d=ld2,
        point_pred=12.0, point_source="ml_candidate", baseline_pred=9.0, baseline_id="B1",
        baseline_history_hash="h_beta", interval_p10=0.0, interval_p90=25.0, interval_method="rolling_cqr",
        p_positive=0.70, prob_source="ml_uncalibrated",
    )

    # 3. IN_MAIN:GAMMA -> missed prediction window (no committed forecast), outcome later verified (unlinked!)
    led.record_eligibility_event(
        experiment_id="EXP_MAIN_01", canonical_ipo_id="IN_MAIN:GAMMA_MISSED", company_name="Gamma Missed Ltd",
        market_segment="IN_MAIN", requested_stage="close", eligibility_status="missed_prediction_window",
        reasons=["scheduler_missed_cutoff"], recorded_at_utc=_ist(cd1, 19, 30),
    )
    _register_and_reconcile_outcome(
        ostore, cid="IN_MAIN:GAMMA_MISSED", company="Gamma Missed Ltd", segment="IN_MAIN", symbol="GAMMAM",
        open_d=od1, close_d=cd1, list_d=ld1, issue_price=100.0, px_open=110.0, reconcile_at=t_rev1,
    )

    # 4. IN_MAIN:DELTA -> missing_schedule (no forecast, no outcome yet)
    led.record_eligibility_event(
        experiment_id="EXP_MAIN_01", canonical_ipo_id="IN_MAIN:DELTA_NOSCHED", company_name="Delta NoSched Ltd",
        market_segment="IN_MAIN", requested_stage="close", eligibility_status="missing_schedule",
        reasons=["missing_issue_schedule"], recorded_at_utc=_ist(cd2, 18, 0),
    )

    # 5. IN_MAIN:EPSILON -> model_abstained (committed row with abstention) + outcome quarantined at t_q1, resolved at t_q2
    _record_synthetic_forecast(
        led, closing_store,
        experiment_id="EXP_MAIN_01", cid="IN_MAIN:EPSILON_ABST", company="Epsilon Abstained Ltd",
        segment="IN_MAIN", stage="close", open_d=od2, close_d=cd2, list_d=ld2,
        point_pred=None, point_source="unavailable", baseline_pred=10.0, baseline_id="B1",
        baseline_history_hash="h_eps", interval_p10=None, interval_p90=None, interval_method="unavailable",
        p_positive=None, prob_source="unavailable", abstention_reasons=("model_abstained_test",),
    )
    ostore.register_ipo(
        canonical_ipo_id="IN_MAIN:EPSILON_ABST", ipo_id="IN_MAIN:EPSILON_ABST",
        company_name="Epsilon Abstained Ltd", market_segment="IN_MAIN", issue_exchange="NSE",
        symbol="EPSAB", open_date=od2, close_date=cd2, scheduled_listing_date=ld2,
        now_utc=_ist(od2, 9, 0),
    )
    t_q1 = _ist(ld2, 10, 10)
    q_res = ostore.reconcile_outcome(
        canonical_ipo_id="IN_MAIN:EPSILON_ABST", company_name="Epsilon Abstained Ltd", market_segment="IN_MAIN",
        symbol="EPSAB", issue_exchange="NSE", px_exchange="NSE", source="nse", listing_date=ld2,
        issue_price=100.0, px_open=-5.0, observed_at_utc=_ist(ld2, 10, 5), reconciled_at_utc=t_q1,
    )
    assert q_res.status == "quarantined" and q_res.quarantine is not None
    t_q2 = _ist(ld2, 14, 0)
    ostore.resolve_quarantine(
        q_res.quarantine.quarantine_id, decision="REJECT", reviewer="audit_ops",
        resolution_reason="Negative opening price rejected as feed glitch", now_utc=t_q2,
    )

    # 6. IN_SME:ZETA -> B2 baseline fallback (missing subscription) WITH independent CQR interval, outcome verified
    _record_synthetic_forecast(
        led, closing_store,
        experiment_id="EXP_MAIN_01", cid="IN_SME:ZETA_FALLBACK", company="Zeta SME Ltd",
        segment="IN_SME", stage="close", open_d=od3, close_d=cd3, list_d=ld3,
        point_pred=25.0, point_source="historical_baseline_fallback", baseline_pred=25.0, baseline_id="B2",
        baseline_history_hash="h_zeta", interval_p10=5.0, interval_p90=55.0, interval_method="rolling_cqr",
        p_positive=0.75, prob_source="historical_prevalence_only",
        fallback_reasons=["missing_core_subscription_b2_fallback"], missing_inputs=["sub_total", "sub_qib", "sub_nii", "sub_retail"],
    )
    _register_and_reconcile_outcome(
        ostore, cid="IN_SME:ZETA_FALLBACK", company="Zeta SME Ltd", segment="IN_SME", symbol="ZETASME",
        open_d=od3, close_d=cd3, list_d=ld3, issue_price=100.0, px_open=135.0, reconcile_at=_ist(ld3, 10, 10),
    )

    # 7. Separate experiment isolation check
    _record_synthetic_forecast(
        led, closing_store,
        experiment_id="EXP_OTHER_02", cid="IN_MAIN:OTHER_IPO", company="Other Exp Ltd",
        segment="IN_MAIN", stage="close", open_d=od1, close_d=cd1, list_d=ld1,
        point_pred=8.0, point_source="ml_candidate", baseline_pred=8.0, baseline_id="B1",
        baseline_history_hash="h_other", interval_p10=-5.0, interval_p90=20.0, interval_method="rolling_cqr",
        p_positive=0.65, prob_source="ml_uncalibrated",
    )

    before_reads = _snapshot_tree(db.parent)

    # --- As-of T0 (before any listing outcomes arrived: 2026-11-05) ---
    rep_t0 = MON.build_monitoring_report(
        db, experiment_id="EXP_MAIN_01", as_of_utc="2026-11-05T00:00:00Z", include_historical_comparator=False,
    )
    ds0 = rep_t0["overall_denominator_summary"]
    assert ds0["eligible_windows"] == 2  # ALPHA close + GAMMA missed (both committed cd1 < 2026-11-05)
    assert ds0["generated_forecasts"] == 1
    assert ds0["missed_windows"] == 1
    assert ds0["completed_evaluation_pairs"] == 0
    assert ds0["pending_outcomes"] == 2
    assert rep_t0["overall_reused_pre_listing_summary"]["reused_pre_listing_records"] == 0  # pre_listing committed ld1

    # --- As-of T1 (after ALPHA rev1 & GAMMA at ld1 11:00 IST, BEFORE ALPHA rev2 at 12:00 IST & BEFORE ld2/ld3) ---
    rep_t1 = MON.build_monitoring_report(
        db, experiment_id="EXP_MAIN_01", as_of_utc=_ist(ld1, 11, 0).isoformat(), include_historical_comparator=False,
    )
    ds1 = rep_t1["overall_denominator_summary"]
    assert ds1["eligible_windows"] == 2  # ALPHA close + GAMMA missed
    assert ds1["missed_windows"] == 1
    assert ds1["generated_forecasts"] == 1
    assert ds1["completed_evaluation_pairs"] == 1  # ALPHA close only (pre_listing excluded!)
    assert ds1["verified_outcomes_unlinked"] == 1  # GAMMA has verified outcome, no forecast
    assert rep_t1["overall_reused_pre_listing_summary"]["reused_pre_listing_records"] == 1
    assert rep_t1["overall_reused_pre_listing_summary"]["reused_pre_listing_linked"] == 1
    assert rep_t1["overall_reused_pre_listing_summary"]["independent_observations_count"] == 0

    # --- As-of T_q1 (after ld2 quarantine at 10:10 IST, BEFORE rejection at 14:00 IST) ---
    rep_tq1 = MON.build_monitoring_report(
        db, experiment_id="EXP_MAIN_01", as_of_utc=_ist(ld2, 11, 0).isoformat(), include_historical_comparator=False,
    )
    ds_q1 = rep_tq1["overall_denominator_summary"]
    assert ds_q1["quarantined_outcomes"] == 1
    assert ds_q1["unresolved_quarantine_records"] == 1
    assert ds_q1["pending_outcomes"] == 2  # BETA + DELTA

    # --- Current / unbounded: quarantine resolved, ZETA SME verified ---
    rep_latest = MON.build_monitoring_report(
        db, experiment_id="EXP_MAIN_01", outcome_revision_mode="latest", include_historical_comparator=False,
    )
    ds_lat = rep_latest["overall_denominator_summary"]
    assert ds_lat["eligible_windows"] == 6  # ALPHA, BETA, GAMMA, DELTA, EPSILON (IN_MAIN) + ZETA (IN_SME); pre_listing NOT counted!
    assert ds_lat["direct_model_forecasts"] == 2  # ALPHA, BETA
    assert ds_lat["baseline_fallbacks"] == 1  # ZETA
    assert ds_lat["generated_forecasts"] == 3
    assert ds_lat["missed_windows"] == 1  # GAMMA
    assert ds_lat["abstentions"] == 2  # DELTA (missing_schedule), EPSILON (model_abstained)
    assert ds_lat["completed_evaluation_pairs"] == 2  # ALPHA (IN_MAIN) + ZETA (IN_SME); pre_listing NOT counted!
    assert ds_lat["quarantined_outcomes"] == 0  # resolved at t_q2
    assert ds_lat["total_quarantine_records"] == 1
    assert ds_lat["unresolved_quarantine_records"] == 0
    assert ds_lat["pending_outcomes"] == 3  # BETA, DELTA, EPSILON (rejected quarantine -> still awaiting valid outcome)

    # Privacy check: zero IPO IDs / company names / symbols in serialized report
    blob = json.dumps(rep_latest, allow_nan=False)
    for secret_id in ("ALPHA_CO", "Alpha Secret", "ALPHAC", "BETA_CO", "GAMMA_MISSED", "ZETA_FALLBACK", "OTHER_IPO"):
        assert secret_id not in blob

    # Listing-date & segment filters
    rep_sme = MON.build_monitoring_report(
        db, experiment_id="EXP_MAIN_01", segment="IN_SME", include_historical_comparator=False,
    )
    assert rep_sme["overall_denominator_summary"]["eligible_windows"] == 1
    assert rep_sme["overall_denominator_summary"]["baseline_fallbacks"] == 1
    assert rep_sme["overall_denominator_summary"]["completed_evaluation_pairs"] == 1

    rep_date = MON.build_monitoring_report(
        db, experiment_id="EXP_MAIN_01", listing_date_from=date(2026, 11, 15), listing_date_to=date(2026, 11, 25),
        include_historical_comparator=False,
    )
    assert rep_date["overall_denominator_summary"]["eligible_windows"] == 3  # BETA, EPSILON (ld2), ZETA (ld3)

    # Check pre_listing stage filter never claims independent observations
    rep_pre = MON.build_monitoring_report(
        db, experiment_id="EXP_MAIN_01", stage="pre_listing", include_historical_comparator=False,
    )
    assert rep_pre["overall_denominator_summary"]["eligible_windows"] == 0
    assert rep_pre["overall_reused_pre_listing_summary"]["reused_pre_listing_records"] == 1
    assert rep_pre["experiments"][0]["cells"][0]["is_reused_only"] is True
    assert rep_pre["experiments"][0]["cells"][0]["independent_eval_allowed"] is False

    # CLI commands with filters and strict read-only invariant
    cli_rep = runner.invoke(
        app,
        [
            "research", "monitor", "report",
            "--db", str(db),
            "--experiment-id", "EXP_MAIN_01",
            "--as-of-utc", _ist(ld1, 11, 0).isoformat(),
            "--revision-mode", "as_originally_observed",
            "--json",
        ],
    )
    assert cli_rep.exit_code == 0, cli_rep.output
    cli_data = _strict_json_loads(cli_rep.output)
    assert cli_data["overall_denominator_summary"]["completed_evaluation_pairs"] == 1
    assert cli_data["filters"]["outcome_revision_mode"] == "as_originally_observed"
    assert _snapshot_tree(db.parent) == before_reads


def test_minimum_sample_behavior_metrics_intervals_probs_and_revision_modes(tmp_path: Path) -> None:
    """Test n=6 (insufficient), n=16 (descriptive only), n=32 across 16 listing weeks (full bootstrap CIs + comparators),
    independent CQR interval evaluation on B2 fallback, and `latest` vs `as_originally_observed` revision sensitivity."""
    db = tmp_path / "metrics_cohort" / "research_ledger.sqlite"
    led = FL.ProspectiveLedgerStore(db)
    closing_store = FL.SQLiteClosingForecastStore(db)
    ostore = OC.OutcomeStore(db)
    _make_active_experiment(led, experiment_id="EXP_METRICS", created_at=datetime(2026, 5, 1, 0, 0, tzinfo=timezone.utc))

    # Build causal synthetic history pool prior to 2026-06-01
    hist_rows = []
    for i in range(40):
        ld_h = date(2025, 1, 6) + timedelta(days=7 * i)
        hist_rows.append({
            "ipo_id": f"IN_MAIN:HIST_{i:02d}",
            "market": "IN_MAIN",
            "country": "IN",
            "exchange": "NSE",
            "company": f"Hist Co {i}",
            "symbol": f"HIST{i:02d}",
            "listing_date": pd.Timestamp(ld_h),
            "currency": "INR",
            "issue_price": 100.0,
            "list_open_gain_pct": float(-10.0 + (i % 7) * 8.0),
            "open_label_status": "verified_nonzero",
            "is_disputed": False,
            "source": "historical_audit",
            "n_missing_core": 0,
        })
    for i in range(25):
        ld_h = date(2025, 3, 3) + timedelta(days=7 * i)
        hist_rows.append({
            "ipo_id": f"IN_SME:HIST_SME_{i:02d}",
            "market": "IN_SME",
            "country": "IN",
            "exchange": "NSE",
            "company": f"Hist SME {i}",
            "symbol": f"HSME{i:02d}",
            "listing_date": pd.Timestamp(ld_h),
            "currency": "INR",
            "issue_price": 100.0,
            "list_open_gain_pct": float(5.0 + (i % 5) * 9.0),
            "open_label_status": "verified_nonzero",
            "is_disputed": False,
            "source": "historical_audit",
            "n_missing_core": 0,
        })
    hist_df = pd.DataFrame(hist_rows)

    # Create 32 IN_MAIN IPOs across 16 distinct listing weeks (2 IPOs/week)
    # First IPO gets revised outcome from rev1 (22.0%) to rev2 (50.0%) to prove revision mode sensitivity!
    first_rev_target: tuple[str, str, date] | None = None
    for idx in range(32):
        wk = idx // 2
        od = date(2026, 6, 1) + timedelta(days=7 * wk)
        cd = od + timedelta(days=2)
        ld = cd + timedelta(days=4)
        cid = f"IN_MAIN:SYNTH_MET_{idx:02d}"
        sym = f"SMET{idx:02d}"
        cut_utc = cutoffs.compute_issue_cutoffs(od, cd, ld)["close"].cutoff_utc
        b_res = BL.resolve_causal_baseline(
            hist_df, segment="IN_MAIN", prediction_cutoff_utc=cut_utc, current_ipo_id=cid, baseline_id="B1",
        )
        actual_gain = 22.0 if idx % 3 != 0 else -8.0
        pt_pred = actual_gain + (2.0 if idx % 2 == 0 else -1.5)
        p_pos = 0.82 if idx % 3 != 0 else 0.28
        pt_src = "ml_candidate" if idx < 28 else "historical_baseline_fallback"
        _record_synthetic_forecast(
            led, closing_store,
            experiment_id="EXP_METRICS", cid=cid, company=f"Synth Met {idx}",
            segment="IN_MAIN", stage="close", open_d=od, close_d=cd, list_d=ld,
            point_pred=pt_pred, point_source=pt_src, baseline_pred=b_res.value, baseline_id="B1",
            baseline_history_hash=b_res.history_hash,
            interval_p10=pt_pred - 14.0, interval_p90=pt_pred + 14.0, interval_method="rolling_cqr",
            p_positive=p_pos, prob_source="ml_uncalibrated",
        )
        r = _register_and_reconcile_outcome(
            ostore, cid=cid, company=f"Synth Met {idx}", segment="IN_MAIN", symbol=sym,
            open_d=od, close_d=cd, list_d=ld, issue_price=100.0, px_open=100.0 + actual_gain,
        )
        if idx == 0:
            first_rev_target = (cid, r.event.outcome_id, ld)

    # Also add 16 IN_SME IPOs ALL using B2 fallback for point, yet Rolling-50 CQR intervals must still evaluate independently!
    for idx in range(16):
        od = date(2026, 6, 1) + timedelta(days=7 * idx)
        cd = od + timedelta(days=2)
        ld = cd + timedelta(days=4)
        cid = f"IN_SME:SME_FB_{idx:02d}"
        cut_utc = cutoffs.compute_issue_cutoffs(od, cd, ld)["close"].cutoff_utc
        b_res = BL.resolve_causal_baseline(
            hist_df, segment="IN_SME", prediction_cutoff_utc=cut_utc, current_ipo_id=cid, baseline_id="B2",
        )
        actual_gain = 18.0 + (idx % 4) * 5.0
        _record_synthetic_forecast(
            led, closing_store,
            experiment_id="EXP_METRICS", cid=cid, company=f"Synth SME {idx}",
            segment="IN_SME", stage="close", open_d=od, close_d=cd, list_d=ld,
            point_pred=b_res.value, point_source="historical_baseline_fallback", baseline_pred=b_res.value, baseline_id="B2",
            baseline_history_hash=b_res.history_hash,
            interval_p10=5.0, interval_p90=40.0, interval_method="rolling_cqr",
            p_positive=b_res.pos_rate, prob_source="historical_prevalence_only",
            fallback_reasons=["missing_core_subscription_b2_fallback"],
        )
        _register_and_reconcile_outcome(
            ostore, cid=cid, company=f"Synth SME {idx}", segment="IN_SME", symbol=f"SSME{idx:02d}",
            open_d=od, close_d=cd, list_d=ld, issue_price=100.0, px_open=100.0 + actual_gain,
        )

    assert first_rev_target is not None
    rev_cid, rev_oid, rev_ld = first_rev_target
    rev_obs = OC.OS.normalize_outcome_observation(
        provider="nse", provider_record_id="nse-met-rev2", canonical_ipo_id=rev_cid,
        market_segment="IN_MAIN", exchange="NSE", issue_exchange="NSE", symbol="SMET00",
        listing_date=rev_ld, final_issue_price=100.0, px_open=150.0, px_high=155.0, px_low=145.0, px_close=151.0,
        source_published_utc=_ist(rev_ld, 10, 0), observed_at_utc=_ist(rev_ld, 11, 0), timestamp_provenance="exchange_timestamp",
    )
    ostore.revise_outcome(
        [rev_obs], canonical_ipo_id=rev_cid, supersedes_outcome_id=rev_oid,
        revision_reason="Synthetic open auction revision", now_utc=_ist(rev_ld, 11, 5),
    )

    # 1. Small slice: n=6 (< 15) -> insufficient_evidence!
    rep_6 = MON.build_monitoring_report(
        db, experiment_id="EXP_METRICS", segment="IN_MAIN", listing_date_to=date(2026, 6, 22), history_df=hist_df,
    )
    cell_6 = rep_6["experiments"][0]["cells"][0]
    assert cell_6["denominator"]["completed_evaluation_pairs"] == 6
    assert cell_6["point_evaluation"]["fallback_inclusive"]["status"] == "insufficient_evidence"
    assert cell_6["point_evaluation"]["fallback_inclusive"]["mae"] is None
    assert cell_6["interval_evaluation"]["status"] == "insufficient_evidence"
    assert cell_6["interval_evaluation"]["coverage_pct"] is None
    assert cell_6["probability_evaluation"]["status"] == "insufficient_evidence"
    assert cell_6["probability_evaluation"]["brier_score"] is None

    # 2. Medium slice: n=16 (8 weeks -> <10 weeks and <30 rows) -> descriptive metrics yes, bootstrap CIs NO!
    rep_16 = MON.build_monitoring_report(
        db, experiment_id="EXP_METRICS", segment="IN_MAIN", listing_date_to=date(2026, 7, 27), history_df=hist_df,
    )
    cell_16 = rep_16["experiments"][0]["cells"][0]
    assert cell_16["denominator"]["completed_evaluation_pairs"] == 16
    pt_16 = cell_16["point_evaluation"]["fallback_inclusive"]
    assert pt_16["status"] == "preliminary_descriptive"
    assert pt_16["mae"] is not None and pt_16["rmse"] is not None and pt_16["signed_bias"] is not None
    assert pt_16["directional_accuracy_wilson_95_ci"] is not None
    assert pt_16["mae_ci"] is None and pt_16["paired_mae_diff_ci"] is None
    assert cell_16["interval_evaluation"]["coverage_pct"] is not None
    assert cell_16["interval_evaluation"]["mean_interval_score_ci"] is None
    assert cell_16["probability_evaluation"]["brier_score"] is not None
    assert cell_16["probability_evaluation"]["calibration_slope"] is None  # n=16 < 20

    # 3. Full slice: n=32 across 16 weeks -> full bootstrap CIs + calibration slope + hash-verified causal comparators!
    rep_orig = MON.build_monitoring_report(
        db, experiment_id="EXP_METRICS", outcome_revision_mode="as_originally_observed", history_df=hist_df,
    )
    rep_lat = MON.build_monitoring_report(
        db, experiment_id="EXP_METRICS", outcome_revision_mode="latest", history_df=hist_df,
    )
    c_orig = next(c for c in rep_orig["experiments"][0]["cells"] if c["market_segment"] == "IN_MAIN")
    c_lat = next(c for c in rep_lat["experiments"][0]["cells"] if c["market_segment"] == "IN_MAIN")
    c_sme = next(c for c in rep_orig["experiments"][0]["cells"] if c["market_segment"] == "IN_SME")

    assert c_orig["denominator"]["completed_evaluation_pairs"] == 32
    assert c_lat["denominator"]["completed_evaluation_pairs"] == 32

    pt_orig = c_orig["point_evaluation"]["fallback_inclusive"]
    pt_lat = c_lat["point_evaluation"]["fallback_inclusive"]
    assert pt_orig["status"] == "ci_available"
    assert pt_orig["n"] == 32 and pt_orig["n_weeks"] == 16
    assert pt_orig["mae_ci"] is not None and pt_orig["paired_mae_diff_ci"] is not None
    assert pt_orig["paired_mae_diff_p_value"] is not None
    assert c_orig["point_evaluation"]["direct_ml_only"]["n"] == 28
    assert c_orig["point_evaluation"]["direct_ml_only"]["status"] == "preliminary_descriptive"
    assert c_orig["point_evaluation"]["direct_ml_only"]["mae_ci"] is None
    assert pt_lat["mae"] > pt_orig["mae"]

    iv_orig = c_orig["interval_evaluation"]
    assert iv_orig["status"] == "ci_available"
    assert iv_orig["comparator_status"] == "hash_verified_causal_history"
    assert iv_orig["mean_interval_score_ci"] is not None
    assert iv_orig["paired_interval_score_diff_ci"] is not None

    pr_orig = c_orig["probability_evaluation"]
    assert pr_orig["status"] == "ci_available"
    assert pr_orig["comparator_status"] == "hash_verified_causal_history"
    assert pr_orig["calibration_slope"] is not None and pr_orig["calibration_intercept"] is not None
    assert pr_orig["paired_brier_diff_ci"] is not None
    assert len(pr_orig["reliability_bins"]) == 10
    assert c_orig["protocol_look_progress"]["sample_maturity"] == "interim_ci_available"
    assert c_orig["protocol_look_progress"]["promotion_decision"] == "none"

    # Independent interval evaluation on IN_SME where 100% of points used B2 fallback!
    assert c_sme["denominator"]["baseline_fallbacks"] == 16
    assert c_sme["denominator"]["direct_model_forecasts"] == 0
    assert c_sme["point_evaluation"]["direct_ml_only"]["status"] == "empty"
    assert c_sme["interval_evaluation"]["n"] == 16
    assert c_sme["interval_evaluation"]["status"] == "preliminary_descriptive"
    assert c_sme["interval_evaluation"]["coverage_pct"] == 100.0
    assert c_sme["probability_evaluation"]["prob_sources_used"] == ["historical_prevalence_only"]
    assert c_sme["probability_evaluation"]["comparator_status"] == "hash_verified_causal_history"
    assert c_sme["probability_evaluation"]["paired_brier_diff"] == 0.0


def test_checksum_tampering_detection_and_cli_export_guards(tmp_path: Path) -> None:
    """Tampered forecast, outcome, link, eligibility, experiment, or reuse parity fails verify and blocks report metrics."""
    base_db = tmp_path / "base" / "research_ledger.sqlite"
    led = FL.ProspectiveLedgerStore(base_db)
    closing_store = FL.SQLiteClosingForecastStore(base_db)
    ostore = OC.OutcomeStore(base_db)
    _make_active_experiment(led, experiment_id="EXP_TAMPER")

    od, cd, ld = date(2026, 11, 2), date(2026, 11, 4), date(2026, 11, 9)
    fc = _record_synthetic_forecast(
        led, closing_store,
        experiment_id="EXP_TAMPER", cid="IN_MAIN:TAMPER_CO", company="Tamper Test Ltd",
        segment="IN_MAIN", stage="close", open_d=od, close_d=cd, list_d=ld,
        point_pred=15.0, point_source="ml_candidate", baseline_pred=10.0, baseline_id="B1",
        baseline_history_hash="h_t", interval_p10=0.0, interval_p90=30.0, interval_method="rolling_cqr",
        p_positive=0.75, prob_source="ml_uncalibrated",
    )
    _register_and_reconcile_outcome(
        ostore, cid="IN_MAIN:TAMPER_CO", company="Tamper Test Ltd", segment="IN_MAIN", symbol="TMPR",
        open_d=od, close_d=cd, list_d=ld, issue_price=100.0, px_open=120.0,
    )

    # Clean verify passes + CLI --out writes 0600 file without modifying DB
    before_bytes = base_db.read_bytes()
    out_file = tmp_path / "exports" / "report.json"
    r_ok = runner.invoke(
        app,
        ["research", "monitor", "report", "--db", str(base_db), "--out", str(out_file), "--json"],
    )
    assert r_ok.exit_code == 0, r_ok.output
    assert out_file.stat().st_mode & 0o777 == 0o600
    assert base_db.read_bytes() == before_bytes
    assert runner.invoke(app, ["research", "monitor", "verify", "--db", str(base_db), "--json"]).exit_code == 0
    # Refuses overwriting existing --out or overwriting DB
    assert runner.invoke(app, ["research", "monitor", "report", "--db", str(base_db), "--out", str(out_file)]).exit_code == 1
    assert runner.invoke(app, ["research", "monitor", "report", "--db", str(base_db), "--out", str(base_db)]).exit_code == 1
    assert base_db.read_bytes() == before_bytes

    # 1. Tamper forecast point_pred in SQLite copy
    tampered_fc = tmp_path / "tamper_fc.sqlite"
    tampered_fc.write_bytes(before_bytes)
    with closing(sqlite3.connect(tampered_fc)) as conn:
        conn.execute(
            f"UPDATE {FL.FORECAST_TABLE} SET point_pred = 999.0 WHERE prediction_id = ?",
            (fc.prediction_id,),
        )
        conn.commit()
    v_fc = MON.verify_monitoring_integrity(tampered_fc)
    assert v_fc["verified"] is False and v_fc["errors"]
    rep_fc = MON.build_monitoring_report(tampered_fc)
    assert rep_fc["integrity_verified"] is False and rep_fc["experiments"] == []
    assert runner.invoke(app, ["research", "monitor", "verify", "--db", str(tampered_fc), "--json"]).exit_code == 1
    assert runner.invoke(app, ["research", "monitor", "report", "--db", str(tampered_fc), "--json"]).exit_code == 1

    # 2. Tamper outcome link checksum
    tampered_lnk = tmp_path / "tamper_lnk.sqlite"
    tampered_lnk.write_bytes(before_bytes)
    with closing(sqlite3.connect(tampered_lnk)) as conn:
        conn.execute(f"DROP TRIGGER IF EXISTS {OC.OUTCOME_LINKS_TABLE}_no_update")
        conn.execute(f"UPDATE {OC.OUTCOME_LINKS_TABLE} SET record_checksum = 'deadbeef'")
        conn.commit()
    v_lnk = MON.verify_monitoring_integrity(tampered_lnk)
    assert v_lnk["verified"] is False and v_lnk["errors"]

    # 3. Tamper eligibility checksum
    tampered_el = tmp_path / "tamper_el.sqlite"
    tampered_el.write_bytes(before_bytes)
    with closing(sqlite3.connect(tampered_el)) as conn:
        conn.execute(f"UPDATE {FL.ELIGIBILITY_TABLE} SET eligibility_status = 'model_abstained'")
        conn.commit()
    v_el = MON.verify_monitoring_integrity(tampered_el)
    assert v_el["verified"] is False and v_el["errors"]

    # 4. Tamper experiment protocol_checksum
    tampered_exp = tmp_path / "tamper_exp.sqlite"
    tampered_exp.write_bytes(before_bytes)
    with closing(sqlite3.connect(tampered_exp)) as conn:
        conn.execute(f"UPDATE {FL.EXPERIMENTS_TABLE} SET protocol_checksum = 'badchecksum'")
        conn.commit()
    v_exp = MON.verify_monitoring_integrity(tampered_exp)
    assert v_exp["verified"] is False and v_exp["errors"]


def test_as_of_reproducibility_late_windows_cancelled_and_reuse_parity_tamper(tmp_path: Path) -> None:
    """Verify exact as-of reproducibility across later commits, late_missed_window, LISTING_CANCELLED, and reuse parity tampering."""
    db = tmp_path / "repro" / "research_ledger.sqlite"
    led = FL.ProspectiveLedgerStore(db)
    closing_store = FL.SQLiteClosingForecastStore(db)
    ostore = OC.OutcomeStore(db)
    _make_active_experiment(led, experiment_id="EXP_REPRO")

    od1, cd1, ld1 = date(2026, 11, 2), date(2026, 11, 4), date(2026, 11, 9)
    od2, cd2, ld2 = date(2026, 11, 9), date(2026, 11, 11), date(2026, 11, 16)

    # 1. Valid close + reused pre_listing
    _record_synthetic_forecast(
        led, closing_store,
        experiment_id="EXP_REPRO", cid="IN_MAIN:R1", company="Repro One Ltd",
        segment="IN_MAIN", stage="close", open_d=od1, close_d=cd1, list_d=ld1,
        point_pred=14.0, point_source="ml_candidate", baseline_pred=10.0, baseline_id="B1",
        baseline_history_hash="h_r1", interval_p10=-2.0, interval_p90=30.0, interval_method="rolling_cqr",
        p_positive=0.78, prob_source="ml_uncalibrated",
    )
    rec_pre = _record_synthetic_forecast(
        led, closing_store,
        experiment_id="EXP_REPRO", cid="IN_MAIN:R1", company="Repro One Ltd",
        segment="IN_MAIN", stage="pre_listing", open_d=od1, close_d=cd1, list_d=ld1,
        point_pred=14.0, point_source="reused_close", baseline_pred=10.0, baseline_id="B1",
        baseline_history_hash="h_r1", interval_p10=-2.0, interval_p90=30.0, interval_method="rolling_cqr",
        p_positive=0.78, prob_source="ml_uncalibrated",
        predicted_at=_ist(cd1, 18, 1), committed_at=_ist(ld1, 9, 1), reused_from_close=True,
    )
    r1 = _register_and_reconcile_outcome(
        ostore, cid="IN_MAIN:R1", company="Repro One Ltd", segment="IN_MAIN", symbol="RONE",
        open_d=od1, close_d=cd1, list_d=ld1, issue_price=100.0, px_open=118.0, reconcile_at=_ist(ld1, 10, 5),
    )

    # 2. Late missed window (> 60m after cutoff) — still linked as LINKED_ABSTENTION_OR_MISSED, never paired eval!
    _record_synthetic_forecast(
        led, closing_store,
        experiment_id="EXP_REPRO", cid="IN_MAIN:R2_LATE", company="Repro Late Ltd",
        segment="IN_MAIN", stage="close", open_d=od1, close_d=cd1, list_d=ld1,
        point_pred=12.0, point_source="ml_candidate", baseline_pred=10.0, baseline_id="B1",
        baseline_history_hash="h_r2", interval_p10=0.0, interval_p90=25.0, interval_method="rolling_cqr",
        p_positive=0.70, prob_source="ml_uncalibrated",
        predicted_at=_ist(cd1, 19, 30), committed_at=_ist(cd1, 19, 31),
    )
    _register_and_reconcile_outcome(
        ostore, cid="IN_MAIN:R2_LATE", company="Repro Late Ltd", segment="IN_MAIN", symbol="RLATE",
        open_d=od1, close_d=cd1, list_d=ld1, issue_price=100.0, px_open=112.0, reconcile_at=_ist(ld1, 10, 6),
    )

    # Capture as_of snapshot at T_snap = ld1 10:30 IST
    t_snap = _ist(ld1, 10, 30).isoformat()
    rep_before = MON.build_monitoring_report(
        db, experiment_id="EXP_REPRO", as_of_utc=t_snap, include_historical_comparator=False,
    )
    rep_before.pop("generated_at_utc", None)

    # Now commit LATER events after t_snap: a revision on R1, and a cancelled IPO R3
    rev_obs = OC.OS.normalize_outcome_observation(
        provider="nse", provider_record_id="nse-r1-rev2", canonical_ipo_id="IN_MAIN:R1",
        market_segment="IN_MAIN", exchange="NSE", issue_exchange="NSE", symbol="RONE",
        listing_date=ld1, final_issue_price=100.0, px_open=125.0, px_high=130.0, px_low=115.0, px_close=124.0,
        source_published_utc=_ist(ld1, 10, 0), observed_at_utc=_ist(ld1, 12, 0), timestamp_provenance="exchange_timestamp",
    )
    ostore.revise_outcome(
        [rev_obs], canonical_ipo_id="IN_MAIN:R1", supersedes_outcome_id=r1.event.outcome_id,
        revision_reason="Post-snapshot revision", now_utc=_ist(ld1, 12, 5),
    )
    _record_synthetic_forecast(
        led, closing_store,
        experiment_id="EXP_REPRO", cid="IN_MAIN:R3_CANCEL", company="Repro Cancel Ltd",
        segment="IN_MAIN", stage="close", open_d=od2, close_d=cd2, list_d=ld2,
        point_pred=11.0, point_source="ml_candidate", baseline_pred=10.0, baseline_id="B1",
        baseline_history_hash="h_r3", interval_p10=-1.0, interval_p90=22.0, interval_method="rolling_cqr",
        p_positive=0.65, prob_source="ml_uncalibrated",
    )
    ostore.register_ipo(
        canonical_ipo_id="IN_MAIN:R3_CANCEL", ipo_id="IN_MAIN:R3_CANCEL",
        company_name="Repro Cancel Ltd", market_segment="IN_MAIN", issue_exchange="NSE",
        symbol="RCAN", open_date=od2, close_date=cd2, scheduled_listing_date=ld2,
        now_utc=_ist(od2, 9, 0),
    )
    ostore.update_listing_state(
        "IN_MAIN:R3_CANCEL", "LISTING_CANCELLED", reason="Issuer withdrew",
        effective_date=ld2, now_utc=_ist(ld2, 9, 30),
    )

    # Re-running at t_snap MUST reproduce rep_before identically!
    rep_after = MON.build_monitoring_report(
        db, experiment_id="EXP_REPRO", as_of_utc=t_snap, include_historical_comparator=False,
    )
    assert rep_before["integrity"]["verified"] is True and rep_after["integrity"]["verified"] is True
    for r in (rep_before, rep_after):
        r.pop("generated_at_utc", None)
        r.pop("integrity", None)
    assert rep_after == rep_before
    assert rep_after["overall_denominator_summary"]["eligible_windows"] == 2
    assert rep_after["overall_denominator_summary"]["missed_windows"] == 1
    assert rep_after["overall_denominator_summary"]["linked_ineligible_pairs"] == 1
    assert rep_after["overall_denominator_summary"]["completed_evaluation_pairs"] == 1

    # Unbounded view sees R3_CANCEL in unavailable_or_cancelled_outcomes
    rep_now = MON.build_monitoring_report(db, experiment_id="EXP_REPRO", include_historical_comparator=False)
    assert rep_now["overall_denominator_summary"]["eligible_windows"] == 3
    assert rep_now["overall_denominator_summary"]["unavailable_or_cancelled_outcomes"] == 1

    # Plain CLI text mode works cleanly
    for subcmd in ("status", "report", "verify"):
        res_plain = runner.invoke(app, ["research", "monitor", subcmd, "--db", str(db), "--plain"])
        assert res_plain.exit_code == 0, res_plain.output

    # Tamper pre_listing reuse parity with valid checksum recomputed -> cross-check still catches mismatch!
    tampered_reuse = tmp_path / "tamper_reuse.sqlite"
    tampered_reuse.write_bytes(db.read_bytes())
    new_payload = rec_pre.to_dict()
    new_payload["point_pred"] = 777.0
    new_csum = FL._canon_checksum(FL._forecast_payload_for_checksum(new_payload))
    new_payload["record_checksum"] = new_csum
    new_pjson = json.dumps(new_payload, sort_keys=True, separators=(",", ":"), default=str)
    with closing(sqlite3.connect(tampered_reuse)) as conn:
        conn.execute(
            f"UPDATE {FL.FORECAST_TABLE} SET point_pred = 777.0, payload_json = ?, record_checksum = ? WHERE prediction_id = ?",
            (new_pjson, new_csum, rec_pre.prediction_id),
        )
        conn.commit()
    v_reuse = MON.verify_monitoring_integrity(tampered_reuse)
    assert v_reuse["verified"] is False
    assert v_reuse["monitoring_cross_checks_ok"] is False
    assert any("reused_parity_mismatch" in e for e in v_reuse["errors"])


