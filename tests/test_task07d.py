"""Task 07D tests: causal ensemble weights, conformal CQR, probability calibration, bundle validator, and live stress suite."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ipo_radar import config
from ipo_radar.model import (
    benchmark_07d as B7D,
    calibration_07d as K7,
    candidates_07d as C7,
    feature_groups as FG,
    features as F,
    registry,
    reports_07d as R7D,
    research_bundle_07d as RB7,
    walkforward as W,
)
from model_synth import make_indices, make_ipos


def test_conformal_and_probability_calibration_strictly_exclude_future_outcomes():
    n = 120
    dates = pd.date_range("2020-01-05", periods=n, freq="7D")
    rng = np.random.default_rng(91)
    y = rng.normal(20.0, 25.0, size=n)
    p50 = rng.normal(18.0, 8.0, size=n)
    p10 = p50 - 20.0
    p90 = p50 + 20.0

    # Fold cutoffs advance monthly; outcome available 5 days after listing
    fcuts = [pd.Timestamp(d) - pd.Timedelta(days=5) for d in dates]
    outs = [pd.Timestamp(d) + pd.Timedelta(hours=10) for d in dates]

    qdf_a = pd.DataFrame({
        "scope": "IN_MAIN", "stage": "close", "model_id": "lgbm",
        "year": [d.year for d in dates], "ipo_id": [f"IN_MAIN:{i}" for i in range(n)],
        "listing_date": dates, "fold_cutoff_utc": fcuts, "outcome_available_utc": outs,
        "y": y, "q10_raw": p10, "q50_raw": p50, "q90_raw": p90,
        "crossed_pre_sort": False, "crossed_any_seed": False,
        "hist_q10": -5.0, "hist_q50": 15.0, "hist_q90": 45.0,
    })
    qdf_b = qdf_a.copy()
    # Mutate all outcomes in 2022+ -> predictions in 2021 must remain identical!
    qdf_b.loc[qdf_b["year"] >= 2022, "y"] = 999.0

    res_a = K7.evaluate_conformal_methods({("IN_MAIN", "close"): qdf_a}, eval_years=(2021,))
    res_b = K7.evaluate_conformal_methods({("IN_MAIN", "close"): qdf_b}, eval_years=(2021,))
    assert res_a["summary_rows"] == res_b["summary_rows"]

    # Causal inner ensemble blend weights in 2021 must ignore mutated 2022+ outcomes
    df_pair_a = qdf_a[["fold_cutoff_utc", "outcome_available_utc", "y"]].copy()
    df_pair_a["pred_prim"] = p50
    df_pair_a["pred_sec"] = p50 * 0.8
    df_pair_b = df_pair_a.copy()
    df_pair_b.loc[qdf_a["year"] >= 2022, "y"] = -999.0

    wa = C7._causal_inner_blend_weights(df_pair_a)
    wb = C7._causal_inner_blend_weights(df_pair_b)
    np.testing.assert_allclose(wa[qdf_a["year"] == 2021], wb[qdf_a["year"] == 2021])


def test_winkler_interval_score_and_wilson_ci():
    y = np.array([10.0, 25.0, -5.0])
    lo = np.array([0.0, 0.0, 0.0])
    hi = np.array([20.0, 20.0, 20.0])
    sc = K7.winkler_interval_score(y, lo, hi, alpha=0.20)
    # In-interval: width=20; above by 5: 20 + 10*5=70; below by 5: 20 + 10*5=70
    np.testing.assert_allclose(sc, np.array([20.0, 70.0, 70.0]))
    ci = K7.wilson_interval(80, 100)
    assert ci is not None and 70.0 < ci[0] < 80.0 < ci[1] < 90.0


def test_research_bundle_validator_rejects_corrupt_unexpected_and_incompatible(tmp_path: Path, monkeypatch):
    bdir = tmp_path / "rb"
    bdir.mkdir()
    with pytest.raises(RB7.ResearchBundleError, match="missing research bundle"):
        RB7.load_and_validate_research_bundle(bdir)

    # Create a minimal valid bundle via synthetic E2E or stub files
    man_base = {
        "bundle_version": "test",
        "contract_version": RB7.RESEARCH_BUNDLE_CONTRACT_VERSION,
        "feature_schema_version": registry.FEATURE_SCHEMA_VERSION,
        "feature_group_version": FG.FEATURE_GROUP_SCHEMA_VERSION,
        "artifact_checksums": {"research_bundle.joblib": "deadbeef"},
    }
    (bdir / "bundle_manifest.json").write_text(json.dumps(man_base), encoding="utf-8")
    (bdir / "research_bundle.joblib").write_bytes(b"corrupted pickle payload never deserialized")

    # Mismatched checksum must fail BEFORE joblib.load
    with pytest.raises(RB7.ResearchBundleError, match="checksum mismatch"):
        RB7.load_and_validate_research_bundle(bdir)

    # Unexpected sidecar file refused
    (bdir / "untrusted.pkl").write_bytes(b"bad")
    with pytest.raises(RB7.ResearchBundleError, match="unexpected untrusted files"):
        RB7.load_and_validate_research_bundle(bdir)
    (bdir / "untrusted.pkl").unlink()

    # Incompatible contract / schema versions refused
    for k, val, pat in [
        ("contract_version", "legacy-v0", "contract_version"),
        ("feature_schema_version", "2020.01-old", "feature_schema_version"),
        ("feature_group_version", "old-group", "feature_group_version"),
    ]:
        bad_m = {**man_base, k: val}
        (bdir / "bundle_manifest.json").write_text(json.dumps(bad_m), encoding="utf-8")
        with pytest.raises(RB7.ResearchBundleError, match=pat):
            RB7.load_and_validate_research_bundle(bdir)

    # Attempting to package into config.MODELS is forbidden
    with pytest.raises(ValueError, match="NEVER overwrite config.MODELS"):
        RB7.package_research_bundle(
            pd.DataFrame(), indices=None, bundle_dir=Path(config.MODELS),
            quant_dfs={}, clf_frames={}, decision_policy={}, evaluation_metrics={},
        )


def test_synthetic_e2e_task07d_stress_suite_reports_and_isolation(tmp_path: Path):
    df = make_ipos(n_per_year=90, years=(2019, 2020, 2021, 2022, 2023), seed=92)
    idx = make_indices("2018-01-01", "2024-06-30", seed=92)
    out_dir = tmp_path / "exp_07d"
    docs_dir = tmp_path / "docs_07d"

    res = B7D.run_task_07d(
        df,
        indices=idx,
        out_dir=out_dir,
        oof_years=(2020, 2021, 2022, 2023),
        eval_years=(2022, 2023),
        seeds=(7, 11),
        stages=("pre_open", "close"),
        scopes=("IN_MAIN", "IN_SME"),
        resume=False,
    )
    assert res["manifest"]["cpu_only"] is True
    assert res["manifest"]["use_gpu"] is False
    assert (out_dir / "research_bundle" / "bundle_manifest.json").is_file()
    assert (out_dir / "research_bundle" / "research_bundle.joblib").is_file()

    # Every one of the 13 stress scenarios must pass cleanly
    stress = res["stress_test_summary"]
    assert stress["n_scenarios_total"] == 13
    assert stress["n_scenarios_passed"] == 13, f"failed scenarios: {stress['scenario_rows']}"

    # Unsupported market abstention check
    bundle = RB7.load_and_validate_research_bundle(out_dir / "research_bundle")
    us_pred = RB7.predict_with_research_bundle(
        bundle,
        B7D.LiveIPO(ipo_id="US1", market="US", company="US Corp"),
        requested_stage="close",
        history=df,
        indices=idx,
    )
    assert us_pred.point_source == "unsupported"
    assert us_pred.point_pred is None

    # Render plots and all 6 public Markdown reports cleanly without private home paths
    paths = R7D.write_all_reports(res, docs_dir=docs_dir)
    assert len(paths) == 6
    assert (docs_dir / "assets" / "uncertainty_calibration_07d.png").is_file()
    assert (docs_dir / "assets" / "probability_reliability_07d.png").is_file()
    for p in paths:
        txt = p.read_text(encoding="utf-8")
        assert len(txt) > 200
        assert "/home/" not in txt, f"private filesystem path leaked into {p.name}"


def test_dynamic_causal_baseline_resolver_pit_disputed_sameday_and_duplicates():
    from datetime import date, datetime, timezone
    from ipo_radar.model import baselines as BL, cutoffs

    rows = []
    # 12 completed IN_SME IPOs listing before 2026-10-15 (last 10 gains = [50, 52, ..., 68])
    for k in range(12):
        d = date(2026, 9, 1 + k)
        rows.append({
            "ipo_id": f"IN_SME:202609{1+k:02d}:COMP{k}",
            "market": "IN_SME",
            "listing_date": pd.Timestamp(d),
            "list_open_gain_pct": float(10 + k * 2 if k < 2 else 50 + (k - 2) * 2),
        })
    # Duplicate canonical suffix should be excluded once primary row is kept
    rows.append({
        "ipo_id": "IN_SME:20260912:COMP11#2",
        "market": "IN_SME",
        "listing_date": pd.Timestamp(date(2026, 9, 12)),
        "list_open_gain_pct": 999.0,
    })
    # Disputed and placeholder_zero rows must NEVER enter baseline
    rows.append({
        "ipo_id": "IN_SME:20260913:DISP",
        "market": "IN_SME",
        "listing_date": pd.Timestamp(date(2026, 9, 13)),
        "list_open_gain_pct": 888.0,
        "is_disputed": True,
        "open_label_status": "disputed",
    })
    rows.append({
        "ipo_id": "IN_SME:20260914:PLACEH",
        "market": "IN_SME",
        "listing_date": pd.Timestamp(date(2026, 9, 14)),
        "list_open_gain_pct": 0.0,
        "open_label_status": "placeholder_zero",
    })
    # Wrong segment IN_MAIN outcome must NEVER contaminate IN_SME
    rows.append({
        "ipo_id": "IN_MAIN:20260915:MAIN1",
        "market": "IN_MAIN",
        "listing_date": pd.Timestamp(date(2026, 9, 15)),
        "list_open_gain_pct": -95.0,
    })
    # Same-day listing IPO on 2026-10-15 -> available at 10:00 IST (04:30 UTC)
    rows.append({
        "ipo_id": "IN_SME:20261015:SAMEDAY",
        "market": "IN_SME",
        "listing_date": pd.Timestamp(date(2026, 10, 15)),
        "list_open_gain_pct": 120.0,
    })
    hist = pd.DataFrame(rows)

    # 1) Pre-open cutoff on 2026-10-15 (09:45 IST = 04:15 UTC) MUST exclude same-day 10:00 IST listing
    c_pre = cutoffs.ist_to_utc(date(2026, 10, 15), cutoffs.PRE_OPEN_TIME_IST)[1]
    res_pre = BL.resolve_causal_baseline(hist, segment="IN_SME", prediction_cutoff_utc=c_pre, current_ipo_id="IN_SME:20261015:CURR", baseline_id="B2")
    assert res_pre.baseline_id == "B2"
    assert res_pre.value == pytest.approx(59.0)  # median([50,52,...,68]) = (58+60)/2 = 59
    assert "IN_SME:20261015:SAMEDAY" not in res_pre.contributing_ipo_ids
    assert res_pre.excluded_reasons["disputed_or_unverified"] == 2
    assert res_pre.excluded_reasons["duplicate"] == 1
    assert res_pre.excluded_reasons["wrong_segment"] == 1

    # 2) Exact equality cutoff == outcome_available_utc (10:00 IST) MUST ALSO exclude SAMEDAY
    c_eq = cutoffs.listing_outcome_available_utc(date(2026, 10, 15))
    res_eq = BL.resolve_causal_baseline(hist, segment="IN_SME", prediction_cutoff_utc=c_eq, baseline_id="B2")
    assert res_eq.value == pytest.approx(59.0)
    assert "IN_SME:20261015:SAMEDAY" not in res_eq.contributing_ipo_ids

    # 3) Same-day close cutoff (18:00 IST = 12:30 UTC) MUST include SAMEDAY (rolling-10 shifts [52..68, 120])
    c_cls = cutoffs.ist_to_utc(date(2026, 10, 15), cutoffs.FINAL_CLOSE_TIME_IST)[1]
    res_cls = BL.resolve_causal_baseline(hist, segment="IN_SME", prediction_cutoff_utc=c_cls, baseline_id="B2")
    assert res_cls.value == pytest.approx(61.0)  # median([52,54,56,58,60,62,64,66,68,120]) = (60+62)/2
    assert "IN_SME:20261015:SAMEDAY" in res_cls.contributing_ipo_ids

    # 4) Mutating SAMEDAY future outcome does not alter pre_open baseline
    hist_mut = hist.copy()
    hist_mut.loc[hist_mut["ipo_id"] == "IN_SME:20261015:SAMEDAY", "list_open_gain_pct"] = -999.0
    res_pre_mut = BL.resolve_causal_baseline(hist_mut, segment="IN_SME", prediction_cutoff_utc=c_pre, baseline_id="B2")
    assert res_pre_mut.value == res_pre.value
    assert res_pre_mut.history_hash == res_pre.history_hash

    # 5) Excluding current IPO avoids self-leakage even if present in history
    res_self = BL.resolve_causal_baseline(hist, segment="IN_SME", prediction_cutoff_utc=c_cls, current_ipo_id="IN_SME:20261015:SAMEDAY", baseline_id="B2")
    assert res_self.value == pytest.approx(59.0)
    assert res_self.excluded_reasons["current_ipo"] == 1

    # 6) Insufficient history (<10 rows -> deterministic fallback to B1; 0 rows -> unavailable; None cutoff -> unavailable)
    res_short = BL.resolve_causal_baseline(hist.iloc[:4], segment="IN_SME", prediction_cutoff_utc=c_cls, baseline_id="B2")
    assert res_short.baseline_id == "B1_fallback_from_B2"
    assert res_short.value == pytest.approx(31.0)  # [10, 12, 50, 52] -> median 31
    assert res_short.fallback_reason == "insufficient_b2_history_fallback_to_b1"

    res_none_cut = BL.resolve_causal_baseline(hist, segment="IN_SME", prediction_cutoff_utc=None, baseline_id="B2")
    assert res_none_cut.baseline_id == "unavailable" and res_none_cut.value is None


def test_task07d1_immutable_reuse_dynamic_b2_independent_gating_and_network_isolation(tmp_path: Path, monkeypatch):
    import socket
    from datetime import date, datetime, timezone
    from ipo_radar.schema import LiveIPO, Sourced

    # Block any socket connections to guarantee zero unauthorized network calls
    def _deny_net(*args, **kwargs):
        raise AssertionError("network call attempted during research bundle inference!")
    monkeypatch.setattr(socket, "create_connection", _deny_net)

    df = make_ipos(n_per_year=90, years=(2019, 2020, 2021, 2022, 2023), seed=93)
    idx = make_indices("2018-01-01", "2024-06-30", seed=93)
    bdir = tmp_path / "rb_07d1"
    quant_dfs = {}
    # Build minimal synthetic ResearchCandidateBundle reusing package_research_bundle & handcrafted policy testing all gates
    pol = {
        "IN_MAIN": {
            "pre_open": {"segment": "IN_MAIN", "stage": "pre_open", "point_status": "historical_baseline_only", "point_model": "B1", "point_baseline_anchor": "B1", "point_reason": "base", "interval_status": "historical_baseline_only", "interval_method": "historical_empirical", "interval_reason": "base", "probability_status": "historical_baseline_only", "probability_classifier": "none", "probability_calibration": "historical_prevalence_only", "probability_reason": "base", "fallback_rule": "baseline_on_failure"},
            "day1": {"segment": "IN_MAIN", "stage": "day1", "point_status": "historical_baseline_only", "point_model": "B1", "point_baseline_anchor": "B1", "point_reason": "base", "interval_status": "candidate_for_prospective_validation", "interval_method": "rolling_cqr", "interval_reason": "cqr", "probability_status": "historical_baseline_only", "probability_classifier": "none", "probability_calibration": "historical_prevalence_only", "probability_reason": "base", "fallback_rule": "baseline_on_failure"},
            "day2": {"segment": "IN_MAIN", "stage": "day2", "point_status": "historical_baseline_only", "point_model": "B1", "point_baseline_anchor": "B1", "point_reason": "base", "interval_status": "candidate_for_prospective_validation", "interval_method": "rolling_cqr", "interval_reason": "cqr", "probability_status": "historical_baseline_only", "probability_classifier": "none", "probability_calibration": "historical_prevalence_only", "probability_reason": "base", "fallback_rule": "baseline_on_failure"},
            "close": {"segment": "IN_MAIN", "stage": "close", "point_status": "candidate_for_prospective_validation", "point_model": "lgbm", "point_baseline_anchor": "B1", "point_reason": "ml", "interval_status": "candidate_for_prospective_validation", "interval_method": "rolling_cqr", "interval_reason": "cqr", "probability_status": "candidate_for_prospective_validation", "probability_classifier": "lgbm_clf", "probability_calibration": "uncalibrated", "probability_reason": "ml", "fallback_rule": "baseline_on_failure"},
        },
        "IN_SME": {
            "pre_open": {"segment": "IN_SME", "stage": "pre_open", "point_status": "historical_baseline_only", "point_model": "B2", "point_baseline_anchor": "B2", "point_reason": "base", "interval_status": "candidate_for_prospective_validation", "interval_method": "rolling_cqr", "interval_reason": "cqr", "probability_status": "historical_baseline_only", "probability_classifier": "none", "probability_calibration": "historical_prevalence_only", "probability_reason": "base", "fallback_rule": "b2_when_no_sub"},
            "day1": {"segment": "IN_SME", "stage": "day1", "point_status": "candidate_for_prospective_validation", "point_model": "catboost", "point_baseline_anchor": "B2", "point_reason": "ml", "interval_status": "candidate_for_prospective_validation", "interval_method": "rolling_cqr", "interval_reason": "cqr", "probability_status": "historical_baseline_only", "probability_classifier": "none", "probability_calibration": "historical_prevalence_only", "probability_reason": "base", "fallback_rule": "b2_when_no_sub"},
            "day2": {"segment": "IN_SME", "stage": "day2", "point_status": "candidate_for_prospective_validation", "point_model": "catboost", "point_baseline_anchor": "B2", "point_reason": "ml", "interval_status": "candidate_for_prospective_validation", "interval_method": "rolling_cqr", "interval_reason": "cqr", "probability_status": "historical_baseline_only", "probability_classifier": "none", "probability_calibration": "historical_prevalence_only", "probability_reason": "base", "fallback_rule": "b2_when_no_sub"},
            "close": {"segment": "IN_SME", "stage": "close", "point_status": "candidate_for_prospective_validation", "point_model": "catboost", "point_baseline_anchor": "B2", "point_reason": "ml", "interval_status": "candidate_for_prospective_validation", "interval_method": "rolling_cqr", "interval_reason": "cqr", "probability_status": "historical_baseline_only", "probability_classifier": "none", "probability_calibration": "historical_prevalence_only", "probability_reason": "base", "fallback_rule": "b2_when_no_sub"},
        },
        "OTHER": {},
    }
    for s in ("IN_MAIN", "IN_SME"):
        pol[s]["pre_listing"] = {**pol[s]["close"], "stage": "pre_listing", "reused_from": "close"}
    for u in ("US", "HK", "OTHER"):
        pol[u] = {st: {"segment": u, "stage": st, "point_status": "unsupported", "point_model": "none", "point_baseline_anchor": "none", "point_reason": "u", "interval_status": "unsupported", "interval_method": "unavailable", "interval_reason": "u", "probability_status": "unsupported", "probability_classifier": "none", "probability_calibration": "unavailable", "probability_reason": "u", "fallback_rule": "abstain"} for st in F.CUTOFF_STAGES}

    # Supply enough synthetic OOF residuals so CQR thresholds populate cleanly
    qdf_synth = pd.DataFrame({
        "q10_raw": np.full(40, -10.0),
        "y": np.linspace(-5.0, 25.0, 40),
        "q90_raw": np.full(40, 20.0),
    })
    for sc in ("IN_MAIN", "IN_SME"):
        for st in F.STAGES:
            quant_dfs[(sc, st)] = qdf_synth

    bundle, _ = RB7.package_research_bundle(
        df, indices=idx, bundle_dir=bdir, quant_dfs=quant_dfs, clf_frames={},
        decision_policy=pol, evaluation_metrics={}, seeds=(7,),
    )
    reloaded = RB7.load_and_validate_research_bundle(bdir)

    ts = datetime(2024, 2, 15, 11, 30, tzinfo=timezone.utc)
    ctx = {"idx_ret_5d": 1.0, "idx_ret_10d": 2.0, "idx_ret_20d": 3.0, "idx_vol_20d": 14.0, "idx_drawdown_60d": -2.0, "vix_level": 15.0}
    from ipo_radar.live.forecast_ledger import SQLiteClosingForecastStore

    sqlite_store = SQLiteClosingForecastStore(tmp_path / "ledger.sqlite")

    live_close = LiveIPO(
        ipo_id="IN_MAIN:REUSE_TEST", market="IN_MAIN", company="Reuse Corp", exchange="NSE", status="closed",
        open_date=date(2024, 2, 13), close_date=date(2024, 2, 15), listing_date=date(2024, 2, 20),
        price_low=95.0, price_high=100.0, issue_price=100.0, lot_size=150, issue_size_m=2000.0, fresh_issue_pct=80.0,
        sub={"sub_qib": Sourced(10.0, "nse", ts, source_timestamp=ts), "sub_nii": Sourced(12.0, "nse", ts, source_timestamp=ts),
             "sub_retail": Sourced(8.0, "nse", ts, source_timestamp=ts), "sub_total": Sourced(10.0, "nse", ts, source_timestamp=ts)},
        sub_by_day={1: {"sub_total": 2.0}, 2: {"sub_total": 5.0}},
    )
    # 1) Closing forecast persists immutable ledger record; duplicate close call must preserve it unchanged
    r_close = RB7.predict_with_research_bundle(
        reloaded, live_close, requested_stage="close", context=ctx, history=df, indices=idx,
        closing_store=sqlite_store, prediction_time_utc=ts,
    )
    assert r_close.closing_record is not None
    assert r_close.prob_source == "ml_uncalibrated"

    live_mut = LiveIPO(
        ipo_id="IN_MAIN:REUSE_TEST", market="IN_MAIN", company="Reuse Corp", exchange="NSE", status="listing_today",
        open_date=date(2024, 2, 13), close_date=date(2024, 2, 15), listing_date=date(2024, 2, 20),
        price_low=95.0, price_high=100.0, issue_price=100.0, lot_size=150, issue_size_m=2000.0, fresh_issue_pct=80.0,
        sub={"sub_qib": Sourced(950.0, "nse", ts, source_timestamp=ts), "sub_nii": Sourced(950.0, "nse", ts, source_timestamp=ts),
             "sub_retail": Sourced(950.0, "nse", ts, source_timestamp=ts), "sub_total": Sourced(950.0, "nse", ts, source_timestamp=ts)},
    )
    r_dup_close = RB7.predict_with_research_bundle(
        reloaded, live_mut, requested_stage="close", context={"idx_ret_5d": -30.0}, history=df, indices=idx,
        closing_store=sqlite_store,
    )
    assert r_dup_close.point_pred == r_close.point_pred
    assert r_dup_close.feature_input_hash == r_close.feature_input_hash
    assert "duplicate_close_forecast_request_preserved" in r_dup_close.warnings

    # 2) Pre-listing retrieval ignores mutated live inputs & returns exact preserved closing prediction + timestamp
    r_prelist = RB7.predict_with_research_bundle(
        reloaded, live_mut, requested_stage="pre_listing", context={"idx_ret_5d": -30.0}, history=df, indices=idx,
        closing_store=sqlite_store,
    )
    assert r_prelist.is_reused_estimate is True and r_prelist.source_stage == "close"
    assert r_prelist.point_pred == r_close.point_pred
    assert r_prelist.interval_p10 == r_close.interval_p10 and r_prelist.interval_p90 == r_close.interval_p90
    assert r_prelist.p_positive == r_close.p_positive
    assert r_prelist.predicted_at_utc == r_close.predicted_at_utc
    assert r_prelist.feature_input_hash == r_close.feature_input_hash

    # 3) Missing closing record -> pre_listing MUST return unavailable (never recomputed)
    r_missing = RB7.predict_with_research_bundle(
        reloaded, LiveIPO(ipo_id="IN_MAIN:NONE_RECORD", market="IN_MAIN", company="NoRec"),
        requested_stage="pre_listing", context=ctx, history=df, indices=idx, closing_store=sqlite_store,
    )
    assert r_missing.point_pred is None and r_missing.point_source == "unavailable"
    assert "missing_closing_forecast_record" in r_missing.fallback_reasons

    # 4) Corrupt record detected and rejected safely
    bad_rec = {**r_close.closing_record.to_dict(), "point_pred": 9999.0}
    r_corrupt = RB7.predict_with_research_bundle(
        reloaded, live_mut, requested_stage="pre_listing", closing_record=bad_rec,
    )
    assert r_corrupt.point_pred is None and "corrupt_closing_forecast_record" in r_corrupt.fallback_reasons

    # 5) Dynamic SME B2 baseline updates as NEW post-bundle listings arrive (while bundle weights remain frozen)
    sme_nosub = LiveIPO(
        ipo_id="IN_SME:NEW_POST_BUNDLE", market="IN_SME", company="New SME", exchange="NSE", status="closed",
        open_date=date(2025, 1, 10), close_date=date(2025, 1, 12), listing_date=date(2025, 1, 17),
        price_low=90.0, price_high=95.0, lot_size=1000, issue_size_m=400.0, fresh_issue_pct=100.0, sub={},
    )
    r_sme_1 = RB7.predict_with_research_bundle(reloaded, sme_nosub, requested_stage="close", context=ctx, history=df, indices=idx)
    extra_rows = pd.DataFrame([
        {"ipo_id": f"IN_SME:202501{1+k:02d}:POST{k}", "market": "IN_SME", "listing_date": pd.Timestamp(date(2025, 1, 1 + k)), "list_open_gain_pct": 140.0}
        for k in range(10)
    ])
    df_new = pd.concat([df, extra_rows], ignore_index=True)
    r_sme_2 = RB7.predict_with_research_bundle(reloaded, sme_nosub, requested_stage="close", context=ctx, history=df_new, indices=idx)
    assert r_sme_1.point_source == "historical_baseline_fallback" and r_sme_2.point_source == "historical_baseline_fallback"
    assert r_sme_2.point_pred == pytest.approx(140.0)
    assert r_sme_1.baseline_history_hash != r_sme_2.baseline_history_hash
    # Independent interval MUST still be emitted when policy qualifies even when point uses B2 fallback!
    assert r_sme_1.interval_p10 is not None and r_sme_1.interval_p90 is not None and r_sme_1.interval_method == "rolling_cqr"

    # 6) Independent interval qualification on baseline-only IN_MAIN day1 stage + historical_prevalence_only never mislabeled calibrated
    r_main_d1 = RB7.predict_with_research_bundle(reloaded, live_close, requested_stage="day1", context=ctx, history=df, indices=idx)
    assert r_main_d1.point_source == "historical_baseline_policy"
    assert r_main_d1.interval_method == "rolling_cqr" and r_main_d1.interval_p10 is not None and r_main_d1.interval_p90 is not None
    assert r_main_d1.prob_source == "historical_prevalence_only"

    # 7) Numerical point model failure falls back to dynamic B1/B2 without killing independent interval or probability
    reloaded.stage_artifacts[("IN_MAIN", "close")].point_models = [None]
    r_pt_fail = RB7.predict_with_research_bundle(reloaded, live_close, requested_stage="close", context=ctx, history=df, indices=idx)
    assert any(x.startswith("numerical_point_model_failure:") for x in r_pt_fail.fallback_reasons)
    assert r_pt_fail.point_source == "historical_baseline_fallback" and r_pt_fail.point_pred is not None
    assert r_pt_fail.interval_method == "rolling_cqr" and r_pt_fail.prob_source == "ml_uncalibrated"

    # 8) Stale subscription observation detected
    old_ts = datetime(2024, 2, 10, 8, 0, tzinfo=timezone.utc)
    live_stale_sub = LiveIPO(
        ipo_id="IN_MAIN:STALE_SUB", market="IN_MAIN", company="Stale Sub", exchange="NSE", status="closed",
        open_date=date(2024, 2, 13), close_date=date(2024, 2, 15), listing_date=date(2024, 2, 20),
        price_low=95.0, price_high=100.0, lot_size=150, issue_size_m=2000.0, fresh_issue_pct=80.0,
        sub={"sub_total": Sourced(5.0, "nse", old_ts, source_timestamp=old_ts)},
    )
    r_stale = RB7.predict_with_research_bundle(reloaded, live_stale_sub, requested_stage="close", context=ctx, history=df, indices=idx)
    assert "stale_subscription_observations" in r_stale.warnings
    assert "sub_nii" in r_stale.missing_inputs

