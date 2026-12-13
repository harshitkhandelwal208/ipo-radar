"""Task 08A regression tests: experiment registry, immutable shadow ledger, concurrent writers, temporal integrity,
eligibility denominators, backup/restore, private research CLI, and zero network/production side effects.
"""
from __future__ import annotations

import json
import multiprocessing
import socket
import sqlite3
import threading
from contextlib import closing
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from ipo_radar import config
from ipo_radar.cli.app import app
from ipo_radar.live import forecast_ledger as FL
from ipo_radar.model import cutoffs, features as F, prospective as PR, research_bundle_07d as RB7
from ipo_radar.schema import LiveIPO, Sourced


def _sample_exp(
    exp_id: str = "EXP_TEST_08A",
    *,
    status: str = "DRAFT",
    bundle_version: str = "b-v1",
    bundle_sha256: str | None = None,
) -> PR.ProspectiveExperiment:
    sha = bundle_sha256 or ("a" * 64)
    payload = dict(
        experiment_id=exp_id,
        name=f"Synthetic {exp_id}",
        protocol_version=PR.PROTOCOL_VERSION_08A,
        bundle_version=bundle_version,
        bundle_sha256=sha,
        dataset_sha256="d" * 64,
        feature_schema_version=F.FEATURE_SCHEMA_VERSION,
        feature_registry_hash=PR.compute_feature_registry_hash(),
        preprocessing_config_hash=PR.compute_preprocessing_config_hash(),
        calibration_config_hash=PR.compute_calibration_config_hash(None),
        ordered_feature_schema_hash=PR.compute_ordered_feature_schema_hash({st: F.stage_features(st) for st in F.STAGES}),
        baseline_policy_version=PR.BASELINE_POLICY_VERSION,
        fallback_policy_version=PR.FALLBACK_POLICY_VERSION,
        source_fingerprint="srcfp1234",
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
        status=status,
    )
    return PR.ProspectiveExperiment(**payload, protocol_checksum=PR.compute_protocol_checksum(payload))


def _make_pred(
    *,
    ipo_id: str = "IN_MAIN:IPO1",
    market: str = "IN_MAIN",
    requested_stage: str = "close",
    source_stage: str = "close",
    point_pred: float | None = 18.5,
    point_source: str = "ml_candidate",
    predicted_at_utc: str = "2026-12-10T12:35:00+00:00",
    cutoff_utc: str | None = "2026-12-10T12:30:00+00:00",
    bundle_version: str = "b-v1",
    bundle_hash: str | None = None,
    baseline_pred: float | None = 12.0,
    baseline_id: str = "B1",
    fallback_reasons: list[str] | None = None,
    missing_inputs: list[str] | None = None,
    warnings: list[str] | None = None,
    is_reused: bool = False,
) -> RB7.ResearchPrediction:
    bhash = bundle_hash or ("a" * 64)
    p10 = (point_pred - 15.0) if point_pred is not None else None
    p90 = (point_pred + 20.0) if point_pred is not None else None
    ppos = 0.78 if point_pred is not None else 0.70
    ivm = "rolling_cqr" if point_pred is not None else "unavailable"
    psrc = "ml_uncalibrated" if market == "IN_MAIN" and point_source in ("ml_candidate", "reused_close") else "historical_prevalence_only"
    crec = None
    if source_stage == "close" and point_pred is not None:
        crec = RB7.make_closing_forecast_record(
            canonical_ipo_id=F.canonical_ipo_id(ipo_id) or ipo_id,
            ipo_id=ipo_id,
            market=market,
            source_stage="close",
            predicted_at_utc=predicted_at_utc,
            prediction_cutoff_utc=cutoff_utc,
            feature_input_hash=f"fh_{point_pred}",
            bundle_version=bundle_version,
            bundle_hash=bhash,
            point_pred=point_pred,
            point_source=point_source if not is_reused else "ml_candidate",
            interval_p10=p10,
            interval_p90=p90,
            interval_method=ivm,
            p_positive=ppos,
            prob_source=psrc,
            baseline_pred=baseline_pred,
            baseline_id=baseline_id,
            baseline_history_hash="bh_1234",
            fallback_reasons=fallback_reasons or [],
            missing_inputs=missing_inputs or [],
            warnings=warnings or [],
            decision_status={"point": "candidate_for_prospective_validation", "interval": "candidate_for_prospective_validation", "probability": "candidate_for_prospective_validation"},
            data_availability={"has_issue_schedule": cutoff_utc is not None},
        )
    return RB7.ResearchPrediction(
        ipo_id=ipo_id,
        market=market,
        requested_stage=requested_stage,
        source_stage=source_stage,
        source_cutoff_utc=cutoff_utc,
        is_reused_estimate=is_reused,
        point_pred=point_pred,
        point_source=point_source,
        interval_p10=p10,
        interval_p90=p90,
        interval_method=ivm,
        p_positive=ppos,
        prob_source=psrc,
        fallback_reasons=list(fallback_reasons or []),
        missing_inputs=list(missing_inputs or []),
        warnings=list(warnings or []),
        decision_status={"point": "candidate_for_prospective_validation", "interval": "candidate_for_prospective_validation", "probability": "candidate_for_prospective_validation"},
        bundle_version=bundle_version,
        latency_ms=2.5,
        predicted_at_utc=predicted_at_utc,
        feature_input_hash=f"fh_{point_pred}",
        bundle_hash=bhash,
        baseline_pred=baseline_pred,
        baseline_id=baseline_id,
        baseline_history_hash="bh_1234",
        closing_record=crec,
        private_baseline_provenance={
            "n_segment_eligible": 30,
            "contributing_ipo_ids": ["IN_MAIN:PRIOR_A", "IN_MAIN:PRIOR_B"],
            "latest_eligible_outcome_utc": "2026-12-08T04:30:00+00:00",
            "baseline_cutoff_utc": cutoff_utc,
        },
    )


def _mp_closing_worker(db_path_str: str, point_val: float, q: multiprocessing.Queue) -> None:
    store = FL.SQLiteClosingForecastStore(Path(db_path_str))
    rec = RB7.make_closing_forecast_record(
        canonical_ipo_id="IN_MAIN:MP_RACE",
        ipo_id="IN_MAIN:MP_RACE",
        market="IN_MAIN",
        source_stage="close",
        predicted_at_utc="2026-12-10T12:35:00+00:00",
        prediction_cutoff_utc="2026-12-10T12:30:00+00:00",
        feature_input_hash=f"mp_{point_val}",
        bundle_version="b-v1",
        bundle_hash="a" * 64,
        point_pred=point_val,
        point_source="ml_candidate",
        interval_p10=point_val - 10.0,
        interval_p90=point_val + 10.0,
        interval_method="rolling_cqr",
        p_positive=0.75,
        prob_source="ml_uncalibrated",
        baseline_pred=10.0,
        baseline_id="B1",
        baseline_history_hash="hist_mp",
        fallback_reasons=[],
        missing_inputs=[],
        warnings=[],
        decision_status={"point": "candidate_for_prospective_validation", "interval": "candidate_for_prospective_validation", "probability": "candidate_for_prospective_validation"},
        data_availability={"has_any_sub": True},
    )
    out, _ = store.put_if_absent(rec)
    q.put((out.point_pred, out.feature_input_hash, out.record_checksum))


def _mp_prospective_worker(db_path_str: str, exp_id: str, point_val: float, bver: str, q: multiprocessing.Queue) -> None:
    store = FL.ProspectiveLedgerStore(Path(db_path_str))
    pred = _make_pred(ipo_id="IN_MAIN:MP_RACE_EXP", point_pred=point_val, bundle_version=bver)
    rec, created = store.record_shadow_prediction(
        experiment_id=exp_id,
        prediction=pred,
        company_name="MP Race Co",
        open_date=date(2026, 12, 8),
        close_date=date(2026, 12, 10),
        listing_date=date(2026, 12, 15),
        scheduled_cutoff_utc="2026-12-10T12:30:00+00:00",
        observation_available_utc="2026-12-10T12:25:00+00:00",
        timestamp_provenance="source_and_observed",
    )
    q.put((rec.prediction_id, rec.point_pred, rec.bundle_version, rec.record_checksum, created))


def test_experiment_lifecycle_frozen_immutability_and_multi_experiment_isolation(tmp_path: Path):
    db = tmp_path / "ledger.sqlite"
    store = FL.ProspectiveLedgerStore(db)

    # Cannot auto-activate at registration
    with pytest.raises(PR.ExperimentError, match="DRAFT"):
        store.register_experiment(_sample_exp("EXP_BAD", status="ACTIVE"))

    exp_a = store.register_experiment(_sample_exp("EXP_A"))
    exp_b = store.register_experiment(_sample_exp("EXP_B", bundle_version="b-v2", bundle_sha256="b" * 64))
    assert exp_a.power_analysis["IN_MAIN_close_lgbm_vs_b1"]["sufficient_power_at_50"] is False

    # Illegal transition DRAFT -> ACTIVE directly rejected
    with pytest.raises(PR.InvalidTransitionError):
        store.transition_experiment_status("EXP_A", "ACTIVE")

    # Protocol updates allowed strictly in DRAFT
    exp_a2 = store.update_experiment_protocol("EXP_A", planned_review_date="2027-09-30")
    assert exp_a2.planned_review_date == "2027-09-30"

    # Lifecycle: DRAFT -> FROZEN -> ACTIVE -> PAUSED -> ACTIVE -> COMPLETED -> ARCHIVED
    store.transition_experiment_status("EXP_A", "FROZEN", reason="pre-register")
    with pytest.raises(PR.ExperimentFrozenError):
        store.update_experiment_protocol("EXP_A", bundle_version="evil-new-bundle")

    act_ts = datetime(2026, 12, 10, 0, 0, tzinfo=timezone.utc)
    act = store.transition_experiment_status("EXP_A", "ACTIVE", reason="shadow start", now_utc=act_ts)
    assert act.activated_at_utc is not None

    # Isolated recording between ACTIVE EXP_A and ACTIVE EXP_B for identical IPO/stage
    store.transition_experiment_status("EXP_B", "FROZEN")
    store.transition_experiment_status("EXP_B", "ACTIVE", reason="shadow start b", now_utc=act_ts)
    ra, ca = store.record_shadow_prediction(
        experiment_id="EXP_A", prediction=_make_pred(ipo_id="IN_MAIN:ISO1", point_pred=11.0, bundle_version="b-v1"),
        open_date=date(2026, 12, 8), close_date=date(2026, 12, 10), listing_date=date(2026, 12, 15),
        scheduled_cutoff_utc="2026-12-10T12:30:00+00:00", timestamp_provenance="source_and_observed",
    )
    rb, cb = store.record_shadow_prediction(
        experiment_id="EXP_B", prediction=_make_pred(ipo_id="IN_MAIN:ISO1", point_pred=22.0, bundle_version="b-v2", bundle_hash="b" * 64),
        open_date=date(2026, 12, 8), close_date=date(2026, 12, 10), listing_date=date(2026, 12, 15),
        scheduled_cutoff_utc="2026-12-10T12:30:00+00:00", timestamp_provenance="source_and_observed",
    )
    assert ca and cb and ra.prediction_id != rb.prediction_id
    assert ra.point_pred == 11.0 and rb.point_pred == 22.0

    store.transition_experiment_status("EXP_A", "PAUSED")
    store.transition_experiment_status("EXP_A", "ACTIVE")
    store.transition_experiment_status("EXP_A", "COMPLETED")
    store.transition_experiment_status("EXP_A", "ARCHIVED")
    with pytest.raises(PR.InvalidTransitionError):
        store.transition_experiment_status("EXP_A", "ACTIVE")
    # Read-only retrieval preserved after ARCHIVED
    got_arch = store.get_forecast(
        experiment_id="EXP_A", canonical_ipo_id="IN_MAIN:ISO1", market_segment="IN_MAIN", requested_stage="close",
    )
    assert got_arch is not None and got_arch.prediction_id == ra.prediction_id


def test_concurrent_threads_and_multiprocess_writers_converge_to_single_authoritative_record(tmp_path: Path):
    db = tmp_path / "concurrent_ledger.sqlite"
    store = FL.ProspectiveLedgerStore(db)
    store.register_experiment(_sample_exp("EXP_RACE"))
    store.transition_experiment_status("EXP_RACE", "FROZEN")
    store.transition_experiment_status("EXP_RACE", "ACTIVE", now_utc=datetime(2026, 12, 10, 0, 0, tzinfo=timezone.utc))

    # 1. Multithreaded conflicting submissions converge to one authoritative record
    results: list[tuple[str, float | None, str, str, bool]] = []
    lock = threading.Lock()
    barrier = threading.Barrier(6)

    def _th_worker(val: float, bver: str) -> None:
        barrier.wait()
        rec, created = store.record_shadow_prediction(
            experiment_id="EXP_RACE",
            prediction=_make_pred(ipo_id="IN_MAIN:THREAD_RACE", point_pred=val, bundle_version=bver),
            open_date=date(2026, 12, 8), close_date=date(2026, 12, 10), listing_date=date(2026, 12, 15),
            scheduled_cutoff_utc="2026-12-10T12:30:00+00:00", timestamp_provenance="source_and_observed",
        )
        with lock:
            results.append((rec.prediction_id, rec.point_pred, rec.bundle_version, rec.record_checksum, created))

    threads = [threading.Thread(target=_th_worker, args=(10.0 + i * 5.0, "b-v1")) for i in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert sum(1 for r in results if r[4]) == 1
    assert len({(r[0], r[1], r[2], r[3]) for r in results}) == 1  # Every caller got IDENTICAL authoritative record

    # 2. Duplicate canonical alias '#2' rejected/preserved after initial commit
    rec_alias, created_alias = store.record_shadow_prediction(
        experiment_id="EXP_RACE",
        prediction=_make_pred(ipo_id="IN_MAIN:THREAD_RACE#2", point_pred=999.0),
        open_date=date(2026, 12, 8), close_date=date(2026, 12, 10), listing_date=date(2026, 12, 15),
        scheduled_cutoff_utc="2026-12-10T12:30:00+00:00", timestamp_provenance="source_and_observed",
    )
    assert not created_alias and rec_alias.prediction_id == results[0][0] and rec_alias.point_pred == results[0][1]

    # 3. Multiprocess race on SQLiteClosingForecastStore AND ProspectiveLedgerStore
    ctx = multiprocessing.get_context("spawn")
    q1: multiprocessing.Queue = ctx.Queue()
    procs1 = [ctx.Process(target=_mp_closing_worker, args=(str(db), 12.0 + k, q1)) for k in range(4)]
    for p in procs1:
        p.start()
    for p in procs1:
        p.join(timeout=15)
        assert p.exitcode == 0
    mp_c = [q1.get(timeout=5) for _ in range(4)]
    assert len(set(mp_c)) == 1

    q2: multiprocessing.Queue = ctx.Queue()
    procs2 = [ctx.Process(target=_mp_prospective_worker, args=(str(db), "EXP_RACE", 20.0 + k * 7.0, "b-v1", q2)) for k in range(4)]
    for p in procs2:
        p.start()
    for p in procs2:
        p.join(timeout=15)
        assert p.exitcode == 0
    mp_p = [q2.get(timeout=5) for _ in range(4)]
    assert sum(1 for x in mp_p if x[4]) == 1
    assert len({(x[0], x[1], x[2], x[3]) for x in mp_p}) == 1
    assert store.verify_integrity()["verified"] is True


def test_additive_v1_to_v2_migration_atomic_rollback_and_checksum_backup_restore(tmp_path: Path, monkeypatch):
    db = tmp_path / "v1_upgrade.sqlite"
    # Create an authentic pre-08A Task 07D.1 v1 closing_forecast_ledger DB
    crec = RB7.make_closing_forecast_record(
        canonical_ipo_id="IN_MAIN:LEGACY_07D1",
        ipo_id="IN_MAIN:LEGACY_07D1",
        market="IN_MAIN",
        source_stage="close",
        predicted_at_utc="2026-12-01T12:35:00+00:00",
        prediction_cutoff_utc="2026-12-01T12:30:00+00:00",
        feature_input_hash="legacy_fh",
        bundle_version="research-07d-20261213",
        bundle_hash="c" * 64,
        point_pred=15.25,
        point_source="ml_candidate",
        interval_p10=1.0,
        interval_p90=30.0,
        interval_method="rolling_cqr",
        p_positive=0.79,
        prob_source="ml_uncalibrated",
        baseline_pred=11.0,
        baseline_id="B1",
        baseline_history_hash="bh0",
        fallback_reasons=[],
        missing_inputs=[],
        warnings=[],
        decision_status={"point": "candidate_for_prospective_validation", "interval": "candidate_for_prospective_validation", "probability": "candidate_for_prospective_validation"},
        data_availability={"has_any_sub": True},
    )
    with closing(sqlite3.connect(db)) as conn:
        conn.execute(f"""
            CREATE TABLE {FL.CLOSING_TABLE} (
                canonical_ipo_id TEXT PRIMARY KEY, ipo_id TEXT NOT NULL, market TEXT NOT NULL,
                bundle_version TEXT NOT NULL, bundle_hash TEXT NOT NULL, predicted_at_utc TEXT NOT NULL,
                prediction_cutoff_utc TEXT, feature_input_hash TEXT NOT NULL,
                payload_json TEXT NOT NULL, record_checksum TEXT NOT NULL
            )
        """)
        conn.execute(
            f"INSERT INTO {FL.CLOSING_TABLE} VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (crec.canonical_ipo_id, crec.ipo_id, crec.market, crec.bundle_version, crec.bundle_hash,
             crec.predicted_at_utc, crec.prediction_cutoff_utc, crec.feature_input_hash,
             json.dumps(crec.to_dict(), sort_keys=True), crec.record_checksum),
        )
        conn.commit()
    assert FL.ledger_schema_version(db) == 1

    # Simulated mid-migration crash MUST rollback atomically
    def _boom(conn, ver):
        raise RuntimeError("simulated crash during v2 migration")
    monkeypatch.setattr(FL, "_BEFORE_MIGRATION_COMMIT", _boom)
    with pytest.raises(RuntimeError, match="simulated crash"):
        FL.migrate_ledger(db)
    monkeypatch.setattr(FL, "_BEFORE_MIGRATION_COMMIT", None)
    assert FL.ledger_schema_version(db) == 1

    # Now migrate cleanly and assert v1 record intact + verified
    assert FL.migrate_ledger(db) == 2
    store = FL.ProspectiveLedgerStore(db)
    closing_store = FL.SQLiteClosingForecastStore(db)
    got_legacy = closing_store.get("IN_MAIN:LEGACY_07D1")
    assert got_legacy is not None and got_legacy.point_pred == 15.25

    store.register_experiment(_sample_exp("EXP_BAK"))
    store.transition_experiment_status("EXP_BAK", "FROZEN")
    store.transition_experiment_status("EXP_BAK", "ACTIVE", now_utc=datetime(2026, 12, 10, 0, 0, tzinfo=timezone.utc))
    store.record_shadow_prediction(
        experiment_id="EXP_BAK", prediction=_make_pred(ipo_id="IN_MAIN:BAK1"),
        open_date=date(2026, 12, 8), close_date=date(2026, 12, 10), listing_date=date(2026, 12, 15),
        scheduled_cutoff_utc="2026-12-10T12:30:00+00:00", timestamp_provenance="source_and_observed",
    )
    bak_info = store.backup_database(tmp_path / "baks")
    bak_file = tmp_path / "baks" / bak_info["backup_file"]

    # Tamper a checksum-protected row -> detected cleanly!
    with closing(sqlite3.connect(db)) as conn:
        conn.execute(f"UPDATE {FL.FORECAST_TABLE} SET point_pred = 9999.0")
        conn.commit()
    bad_ver = store.verify_integrity()
    assert bad_ver["verified"] is False and any("forecast:" in e for e in bad_ver["errors"])

    # Restore from verified backup -> integrity passes again
    restored = FL.ProspectiveLedgerStore.restore_database(bak_file, db)
    assert restored["verified"] is True


def test_temporal_integrity_exact_equality_prelisting_linkage_and_denominators(tmp_path: Path):
    db = tmp_path / "temporal.sqlite"
    store = FL.ProspectiveLedgerStore(db)
    store.register_experiment(_sample_exp("EXP_TEMP"))
    store.transition_experiment_status("EXP_TEMP", "FROZEN")
    store.transition_experiment_status("EXP_TEMP", "ACTIVE", now_utc=datetime(2026, 12, 10, 0, 0, tzinfo=timezone.utc))

    sched_close = "2026-12-10T12:30:00+00:00"
    out_avail = cutoffs.listing_outcome_available_utc(date(2026, 12, 15)).isoformat()

    # 1) Valid prospective forecast -> forecast_generated, counts_toward_universe=1, direct_ml=1
    rec_ok, _ = store.record_shadow_prediction(
        experiment_id="EXP_TEMP",
        prediction=_make_pred(ipo_id="IN_MAIN:OK1", predicted_at_utc="2026-12-10T12:35:00+00:00", cutoff_utc=sched_close),
        company_name="Valid Co", open_date=date(2026, 12, 8), close_date=date(2026, 12, 10), listing_date=date(2026, 12, 15),
        scheduled_cutoff_utc=sched_close, observation_available_utc=sched_close, timestamp_provenance="source_and_observed",
    )
    assert rec_ok.primary_eval_eligible is True and rec_ok.eligibility_status == "forecast_generated"

    # 2) Pre-listing reuse references closing prediction_id and does NOT count as new independent observation
    rec_pl, _ = store.record_shadow_prediction(
        experiment_id="EXP_TEMP",
        prediction=_make_pred(
            ipo_id="IN_MAIN:OK1", requested_stage="pre_listing", source_stage="close",
            predicted_at_utc="2026-12-10T12:35:00+00:00", cutoff_utc=sched_close, is_reused=True, point_source="reused_close",
        ),
        company_name="Valid Co", open_date=date(2026, 12, 8), close_date=date(2026, 12, 10), listing_date=date(2026, 12, 15),
        scheduled_cutoff_utc=sched_close, observation_available_utc=sched_close, timestamp_provenance="source_and_observed",
    )
    assert rec_pl.reused_from_prediction_id == rec_ok.prediction_id

    # 3) Exact equality created_at == outcome_available_utc -> rejected as post_outcome_backfill
    rec_eq_out, _ = store.record_shadow_prediction(
        experiment_id="EXP_TEMP",
        prediction=_make_pred(ipo_id="IN_MAIN:EQ_OUT", predicted_at_utc=out_avail, cutoff_utc=sched_close),
        open_date=date(2026, 12, 8), close_date=date(2026, 12, 10), listing_date=date(2026, 12, 15),
        scheduled_cutoff_utc=sched_close, observation_available_utc="2026-12-10T12:00:00+00:00",
        committed_at_utc="2026-12-15T04:31:00+00:00", timestamp_provenance="source_and_observed",
    )
    assert rec_eq_out.primary_eval_eligible is False and rec_eq_out.temporal_status == "post_outcome_backfill"

    # 4) Input observed strictly AFTER cutoff -> rejected as post_cutoff_observation
    rec_post_obs, _ = store.record_shadow_prediction(
        experiment_id="EXP_TEMP",
        prediction=_make_pred(ipo_id="IN_MAIN:POST_OBS", predicted_at_utc="2026-12-10T12:35:00+00:00", cutoff_utc=sched_close),
        open_date=date(2026, 12, 8), close_date=date(2026, 12, 10), listing_date=date(2026, 12, 15),
        scheduled_cutoff_utc=sched_close, observation_available_utc="2026-12-10T12:30:01+00:00", timestamp_provenance="source_and_observed",
    )
    assert rec_post_obs.primary_eval_eligible is False and rec_post_obs.temporal_status == "post_cutoff_observation"

    # 5) Late creation past operational tolerance (next day before listing) -> late_missed_window (NOT backdated!)
    rec_late, _ = store.record_shadow_prediction(
        experiment_id="EXP_TEMP",
        prediction=_make_pred(ipo_id="IN_MAIN:LATE", predicted_at_utc="2026-12-11T12:30:00+00:00", cutoff_utc=sched_close),
        open_date=date(2026, 12, 8), close_date=date(2026, 12, 10), listing_date=date(2026, 12, 15),
        scheduled_cutoff_utc=sched_close, observation_available_utc="2026-12-10T12:00:00+00:00", timestamp_provenance="source_and_observed",
    )
    assert rec_late.primary_eval_eligible is False and rec_late.temporal_status == "late_missed_window"
    assert rec_late.predicted_at_utc == "2026-12-11T12:30:00+00:00"

    # 6) Valid SME B2 fallback -> counts in fallback_inclusive_coverage (not direct_ml_coverage)
    rec_fb, _ = store.record_shadow_prediction(
        experiment_id="EXP_TEMP",
        prediction=_make_pred(
            ipo_id="IN_SME:FB1", market="IN_SME", point_pred=12.0, point_source="historical_baseline_fallback",
            predicted_at_utc="2026-12-10T12:35:00+00:00", cutoff_utc=sched_close, baseline_id="B2",
            fallback_reasons=["missing_core_subscription_b2_fallback"], missing_inputs=["sub_total"],
        ),
        open_date=date(2026, 12, 8), close_date=date(2026, 12, 10), listing_date=date(2026, 12, 15),
        scheduled_cutoff_utc=sched_close, observation_available_utc=sched_close, timestamp_provenance="source_and_observed",
    )
    assert rec_fb.primary_eval_eligible is True and rec_fb.eligibility_status == "historical_baseline_fallback"

    # 7) Missing schedule outage eligibility event preserved in denominator
    store.record_eligibility_event(
        experiment_id="EXP_TEMP", canonical_ipo_id="IN_MAIN:MISS_SCHED", company_name="NoSched",
        market_segment="IN_MAIN", requested_stage="close", eligibility_status="missing_schedule", reasons=["missing_open_date"],
    )

    cov = store.aggregate_coverage(experiment_id="EXP_TEMP")
    in_main_close = [c for c in cov["cells"] if c["market_segment"] == "IN_MAIN" and c["stage"] == "close"][0]
    assert in_main_close["universe_denominator"] == 5  # OK1 + EQ_OUT + POST_OBS + LATE + MISS_SCHED
    assert in_main_close["direct_ml_coverage_pct"] == 20.0
    assert in_main_close["fallback_inclusive_coverage_pct"] == 20.0
    in_main_prelist = [c for c in cov["cells"] if c["market_segment"] == "IN_MAIN" and c["stage"] == "pre_listing"][0]
    assert in_main_prelist["universe_denominator"] == 0 and in_main_prelist["reused_pre_listing_count"] == 1


def test_private_research_cli_isolation_zero_network_and_aggregate_only_export(tmp_path: Path, monkeypatch):
    def _deny_net(*args, **kwargs):
        raise AssertionError("network call prohibited in offline Task 08A CLI")
    monkeypatch.setattr(socket, "create_connection", _deny_net)

    db = tmp_path / "cli_research.sqlite"
    store = FL.ProspectiveLedgerStore(db)
    store.register_experiment(_sample_exp("EXP_CLI"))
    store.transition_experiment_status("EXP_CLI", "FROZEN")
    store.transition_experiment_status("EXP_CLI", "ACTIVE", now_utc=datetime(2026, 12, 10, 0, 0, tzinfo=timezone.utc))
    store.record_shadow_prediction(
        experiment_id="EXP_CLI",
        prediction=_make_pred(ipo_id="IN_MAIN:SECRET_CORP_99"),
        company_name="Top Secret Pre-IPO Corp",
        open_date=date(2026, 12, 8), close_date=date(2026, 12, 10), listing_date=date(2026, 12, 15),
        scheduled_cutoff_utc="2026-12-10T12:30:00+00:00", timestamp_provenance="source_and_observed",
    )

    runner = CliRunner()
    assert runner.invoke(app, ["research", "experiments", "list", "--db", str(db), "--json"]).exit_code == 0
    r_show = runner.invoke(app, ["research", "experiments", "show", "EXP_CLI", "--db", str(db), "--json"])
    assert r_show.exit_code == 0 and json.loads(r_show.output)["status"] == "ACTIVE"

    assert runner.invoke(app, ["research", "experiments", "validate", "EXP_CLI", "--db", str(db), "--json"]).exit_code == 0
    assert runner.invoke(app, ["research", "ledger", "status", "--db", str(db), "--json"]).exit_code == 0
    assert runner.invoke(app, ["research", "ledger", "verify", "--db", str(db), "--json"]).exit_code == 0

    # Non-aggregate export rejected cleanly
    r_bad_exp = runner.invoke(app, ["research", "ledger", "export", "--db", str(db)])
    assert r_bad_exp.exit_code != 0 and "aggregate-only" in r_bad_exp.output

    # Aggregate-only export MUST contain zero private IPO identities or company names
    out_json = tmp_path / "agg.json"
    r_ok_exp = runner.invoke(app, ["research", "ledger", "export", "--aggregate-only", "--db", str(db), "--out", str(out_json), "--json"])
    assert r_ok_exp.exit_code == 0
    txt = out_json.read_text(encoding="utf-8")
    assert "SECRET_CORP_99" not in txt and "Top Secret" not in txt and "PRIOR_A" not in txt
    assert "/home/" not in txt

    # Synthetic demo + readiness offline check
    r_demo = runner.invoke(app, ["research", "demo", "--json"])
    assert r_demo.exit_code == 0 and json.loads(r_demo.output)["integrity_verified"] is True
    r_ready = runner.invoke(app, ["research", "readiness", "--db", str(db), "--json"])
    assert r_ready.exit_code == 0 and json.loads(r_ready.output)["ready_for_live_collection"] is False


def test_missing_closing_reuse_incompatible_bundle_baseline_provenance_and_prod_isolation(tmp_path: Path, monkeypatch):
    # Production isolation: separate DB paths & read-only readiness does not mutate real config.RESEARCH_DB
    assert config.STATE_DB != config.RESEARCH_DB
    iso_research_db = tmp_path / "isolated_prod_check.sqlite"
    monkeypatch.setattr(config, "RESEARCH_DB", iso_research_db)
    runner = CliRunner()
    r_hlp = runner.invoke(app, ["model", "--help"])
    assert r_hlp.exit_code == 0
    r_read = runner.invoke(app, ["research", "readiness", "--db", str(iso_research_db), "--json"])
    assert r_read.exit_code == 0 and json.loads(r_read.output)["ready_for_shadow_logging"] is False
    assert not iso_research_db.exists()

    db = tmp_path / "edge_ledger.sqlite"
    store = FL.ProspectiveLedgerStore(db)
    store.register_experiment(_sample_exp("EXP_EDGE"))
    store.transition_experiment_status("EXP_EDGE", "FROZEN")
    store.transition_experiment_status("EXP_EDGE", "ACTIVE", now_utc=datetime(2026, 12, 10, 0, 0, tzinfo=timezone.utc))

    sched_close = "2026-12-10T12:30:00+00:00"

    # 1. Pre-listing request when NO closing record exists MUST return unavailable / abstained (never fabricate)
    miss_pl = RB7.ResearchPrediction(
        ipo_id="IN_MAIN:NO_CLOSE",
        market="IN_MAIN",
        requested_stage="pre_listing",
        source_stage="unavailable",
        source_cutoff_utc=None,
        is_reused_estimate=True,
        point_pred=None,
        point_source="unavailable",
        interval_p10=None,
        interval_p90=None,
        interval_method="unavailable",
        p_positive=None,
        prob_source="unavailable",
        fallback_reasons=["missing_closing_forecast_record"],
        missing_inputs=[],
        warnings=[],
        decision_status={"point": "unavailable", "interval": "unavailable", "probability": "unavailable"},
        bundle_version="b-v1",
        latency_ms=0.1,
        predicted_at_utc="2026-12-14T02:00:00+00:00",
        feature_input_hash="none",
        bundle_hash="a" * 64,
        baseline_pred=11.0,
        baseline_id="B1",
        baseline_history_hash="bh_orig",
    )
    rec_miss_pl, _ = store.record_shadow_prediction(
        experiment_id="EXP_EDGE",
        prediction=miss_pl,
        open_date=date(2026, 12, 8),
        close_date=date(2026, 12, 10),
        listing_date=date(2026, 12, 15),
        scheduled_cutoff_utc="2026-12-15T03:45:00+00:00",
        committed_at_utc="2026-12-14T02:01:00+00:00",
        timestamp_provenance="source_and_observed",
    )
    assert rec_miss_pl.reused_from_prediction_id is None
    assert rec_miss_pl.point_pred is None
    assert rec_miss_pl.eligibility_status == "missed_prediction_window"
    assert rec_miss_pl.primary_eval_eligible is False

    # 2. Unsupported bundle mismatch MUST be rejected at forecast insertion and logged via eligibility denominator
    with pytest.raises(PR.ProtocolMismatchError):
        store.record_shadow_prediction(
            experiment_id="EXP_EDGE",
            prediction=_make_pred(ipo_id="IN_MAIN:BAD_B", bundle_version="wrong-bundle-v9", bundle_hash="f" * 64),
            open_date=date(2026, 12, 8),
            close_date=date(2026, 12, 10),
            listing_date=date(2026, 12, 15),
            scheduled_cutoff_utc=sched_close,
            timestamp_provenance="source_and_observed",
        )
    assert store.record_eligibility_event(
        experiment_id="EXP_EDGE",
        canonical_ipo_id="IN_MAIN:BAD_B",
        company_name="Bad Bundle IPO",
        market_segment="IN_MAIN",
        requested_stage="close",
        eligibility_status="incompatible_bundle",
        scheduled_cutoff_utc=sched_close,
        reasons=["bundle_version_mismatch"],
    )

    # 3. Unknown timestamp provenance & impossible schedule ordering rejected
    rec_unk, _ = store.record_shadow_prediction(
        experiment_id="EXP_EDGE",
        prediction=_make_pred(ipo_id="IN_MAIN:UNK_TS"),
        open_date=date(2026, 12, 8),
        close_date=date(2026, 12, 10),
        listing_date=date(2026, 12, 15),
        scheduled_cutoff_utc=sched_close,
        timestamp_provenance="legacy_unknown",
    )
    assert rec_unk.temporal_status == "unknown_timestamp_provenance" and rec_unk.primary_eval_eligible is False

    rec_bad_ord, _ = store.record_shadow_prediction(
        experiment_id="EXP_EDGE",
        prediction=_make_pred(ipo_id="IN_MAIN:BAD_ORD"),
        open_date=date(2026, 12, 12),
        close_date=date(2026, 12, 10),
        listing_date=date(2026, 12, 15),
        scheduled_cutoff_utc=sched_close,
        timestamp_provenance="source_and_observed",
    )
    assert rec_bad_ord.temporal_status == "impossible_timestamp_ordering" and rec_bad_ord.primary_eval_eligible is False

    # 4. Private baseline provenance logged and immutable after commit
    rec_bl, _ = store.record_shadow_prediction(
        experiment_id="EXP_EDGE",
        prediction=_make_pred(ipo_id="IN_MAIN:BL_IMMUT", baseline_pred=14.25),
        open_date=date(2026, 12, 8),
        close_date=date(2026, 12, 10),
        listing_date=date(2026, 12, 15),
        scheduled_cutoff_utc=sched_close,
        observation_available_utc=sched_close,
        timestamp_provenance="source_and_observed",
    )
    with closing(sqlite3.connect(db)) as conn:
        bl_row = conn.execute(
            f"SELECT baseline_id, eligible_obs_count, contributing_ipo_ids_json, ordered_history_hash, latest_eligible_outcome_utc, baseline_cutoff_utc FROM {FL.BASELINE_LOG_TABLE} WHERE prediction_id = ?",
            (rec_bl.prediction_id,),
        ).fetchone()
    assert bl_row is not None
    assert bl_row[0] == "B1" and bl_row[1] == 30
    assert json.loads(bl_row[2]) == ["IN_MAIN:PRIOR_A", "IN_MAIN:PRIOR_B"]
    assert bl_row[3] == "bh_1234"
    assert bl_row[4] == "2026-12-08T04:30:00+00:00" and bl_row[5] == sched_close

    # 5. Direct predict_with_research_bundle + SQLiteClosingForecastStore concurrent parity (when 07D.1 bundle exists)
    bdir = config.CONFIG_DIR / "experiments" / "task07d" / "research_bundle"
    if bdir.is_dir():
        bundle = RB7.load_and_validate_research_bundle(bdir)
        base_sub = {
            "sub_qib": Sourced(15.0, "synthetic"),
            "sub_nii": Sourced(12.0, "synthetic"),
            "sub_retail": Sourced(8.0, "synthetic"),
            "sub_total": Sourced(11.0, "synthetic"),
        }
        cstore = FL.SQLiteClosingForecastStore(tmp_path / "parity_closing.sqlite")
        outs: list[RB7.ResearchPrediction] = []
        lk = threading.Lock()
        bar = threading.Barrier(4)

        def _pred_worker(offset: float) -> None:
            sub_k = {**base_sub, "sub_qib": Sourced(15.0 + offset, "synthetic")}
            l_mod = LiveIPO(
                ipo_id="IN_MAIN:PARITY_TEST",
                market="IN_MAIN",
                company="Parity Synthetic Ltd",
                open_date=date(2026, 12, 8),
                close_date=date(2026, 12, 10),
                listing_date=date(2026, 12, 15),
                price_low=100.0,
                price_high=110.0,
                lot_size=130,
                issue_size_m=5000.0,
                sub=sub_k,
            )
            bar.wait()
            res = RB7.predict_with_research_bundle(
                bundle,
                l_mod,
                requested_stage="close",
                closing_store=cstore,
                prediction_time_utc=datetime(2026, 12, 10, 12, 35, tzinfo=timezone.utc),
            )
            with lk:
                outs.append(res)

        ths = [threading.Thread(target=_pred_worker, args=(k * 10.0,)) for k in range(4)]
        for t in ths:
            t.start()
        for t in ths:
            t.join()
        assert len({(o.point_pred, o.feature_input_hash, o.closing_record.record_checksum) for o in outs}) == 1
        assert all(o.point_pred == outs[0].closing_record.point_pred for o in outs)

    assert store.verify_integrity()["verified"] is True

