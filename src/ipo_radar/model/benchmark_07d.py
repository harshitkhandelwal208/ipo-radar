"""Task 07D — End-to-end orchestrator: frozen candidates, ensembles, CQR, probabilities, bundle & stress tests."""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import tempfile
import time
from collections.abc import Sequence
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ipo_radar.model.process_metrics import peak_rss_mb as measure_peak_rss_mb
from ipo_radar import config
from ipo_radar.data import label_audit as LA
from ipo_radar.model import (
    baselines as BL,
    benchmark_07b as B7,
    calibration_07d as K7,
    candidates_07d as C7,
    features as F,
    feature_groups as FG,
    registry,
    research_bundle_07d as RB7,
    walkforward as W,
)
from ipo_radar.schema import LiveIPO, Sourced


def run_inference_stress_suite(
    bundle: RB7.ResearchCandidateBundle,
    bundle_dir: Path,
    *,
    history: pd.DataFrame,
    indices: pd.DataFrame | None,
) -> dict[str, Any]:
    """Run all synthetic live-inference stress scenarios on a validated ResearchCandidateBundle."""
    reloaded = RB7.load_and_validate_research_bundle(bundle_dir)
    base_ctx = {"idx_ret_5d": 0.8, "idx_ret_10d": 1.2, "idx_ret_20d": 2.5, "idx_vol_20d": 14.0, "idx_drawdown_60d": -2.0, "vix_level": 15.0}
    ts = datetime(2026, 10, 15, 11, 25, tzinfo=timezone.utc)
    store = RB7.InMemoryClosingForecastStore()

    def _base_live(**kw: Any) -> LiveIPO:
        args: dict[str, Any] = dict(
            ipo_id="STRESS1",
            market="IN_MAIN",
            company="Stress Test Co Ltd",
            symbol="STRESS",
            exchange="NSE",
            status="closed",
            open_date=date(2026, 10, 13),
            close_date=date(2026, 10, 15),
            listing_date=date(2026, 10, 20),
            price_low=95.0,
            price_high=100.0,
            issue_price=100.0,
            lot_size=150,
            issue_size_m=2500.0,
            fresh_issue_pct=80.0,
            sub={
                "sub_qib": Sourced(12.0, "nse", ts, source_timestamp=ts),
                "sub_nii": Sourced(18.0, "nse", ts, source_timestamp=ts),
                "sub_retail": Sourced(9.0, "nse", ts, source_timestamp=ts),
                "sub_total": Sourced(12.5, "nse", ts, source_timestamp=ts),
            },
            sub_by_day={1: {"sub_total": 2.0}, 2: {"sub_total": 6.0}},
            provenance={"timestamp_provenance": "source_and_observed"},
        )
        args.update(kw)
        return LiveIPO(**args)

    # Pre-seed an immutable closing forecast for STRESS_REUSE before testing mutated pre_listing
    reuse_orig_live = _base_live(ipo_id="STRESS_REUSE")
    close_ref = RB7.predict_with_research_bundle(
        reloaded,
        reuse_orig_live,
        requested_stage="close",
        context=base_ctx,
        history=history,
        indices=indices,
        closing_store=store,
        prediction_time_utc=ts,
    )
    reuse_mutated_live = _base_live(
        ipo_id="STRESS_REUSE",
        status="listing_today",
        sub={
            "sub_qib": Sourced(999.0, "nse", ts, source_timestamp=ts),
            "sub_nii": Sourced(999.0, "nse", ts, source_timestamp=ts),
            "sub_retail": Sourced(999.0, "nse", ts, source_timestamp=ts),
            "sub_total": Sourced(999.0, "nse", ts, source_timestamp=ts),
        },
    )
    mutated_ctx = {"idx_ret_5d": -25.0, "idx_ret_10d": -30.0, "idx_ret_20d": -40.0, "idx_vol_20d": 80.0, "idx_drawdown_60d": -50.0, "vix_level": 70.0}

    sme_close_pol = reloaded.decision_policy["IN_SME"]["close"]
    sme_close_iv_ok = sme_close_pol["interval_status"] == "candidate_for_prospective_validation"
    sme_pre_pol = reloaded.decision_policy["IN_SME"]["pre_open"]

    scenarios: list[tuple[str, LiveIPO, str, dict[str, float] | None, pd.DataFrame | None, bool, Any, Any]] = [
        (
            "1. Missing QIB subscription",
            _base_live(sub={"sub_retail": Sourced(8.0, "nse", ts), "sub_total": Sourced(6.0, "nse", ts)}),
            "close",
            base_ctx,
            history,
            False,
            None,
            lambda r: "sub_qib" in r.missing_inputs and r.point_pred is not None and math.isfinite(r.point_pred),
        ),
        (
            "2. Missing retail subscription",
            _base_live(sub={"sub_qib": Sourced(15.0, "nse", ts), "sub_total": Sourced(9.0, "nse", ts)}),
            "close",
            base_ctx,
            history,
            False,
            None,
            lambda r: "sub_retail" in r.missing_inputs and r.point_pred is not None and math.isfinite(r.point_pred),
        ),
        (
            "3. IN_SME missing total/all subscription (dynamic B2 fallback + independent CQR)",
            _base_live(ipo_id="STRESS_SME_NOSUB", market="IN_SME", sub={}, sub_by_day={}),
            "close",
            base_ctx,
            history,
            False,
            None,
            lambda r: (
                r.point_source == "historical_baseline_fallback"
                and "missing_core_subscription_b2_fallback" in r.fallback_reasons
                and r.baseline_history_hash is not None
                and (not sme_close_iv_ok or (r.interval_p10 is not None and r.interval_p90 is not None and r.interval_method == sme_close_pol["interval_method"]))
            ),
        ),
        (
            "4. Partial provider outage (sparse band & exchange)",
            _base_live(exchange="", price_low=None, price_high=None, fresh_issue_pct=None),
            "close",
            base_ctx,
            history,
            False,
            None,
            lambda r: r.point_pred is not None and math.isfinite(r.point_pred),
        ),
        (
            "5. Stale / missing market context",
            _base_live(),
            "close",
            {},
            history,
            True,
            None,
            lambda r: "market_context_stale_or_missing" in r.missing_inputs and "stale_or_missing_market_context" in r.warnings,
        ),
        (
            "6. Extreme subscription spike (500x total)",
            _base_live(sub={"sub_qib": Sourced(300.0, "nse", ts), "sub_nii": Sourced(600.0, "nse", ts), "sub_retail": Sourced(400.0, "nse", ts), "sub_total": Sourced(500.0, "nse", ts)}),
            "close",
            base_ctx,
            history,
            False,
            None,
            lambda r: r.point_pred is not None and math.isfinite(r.point_pred),
        ),
        (
            "7. Genuine 0.0x subscription",
            _base_live(sub={"sub_qib": Sourced(0.0, "nse", ts), "sub_retail": Sourced(0.0, "nse", ts), "sub_total": Sourced(0.0, "nse", ts)}),
            "close",
            base_ctx,
            history,
            False,
            None,
            lambda r: "sub_total" not in r.missing_inputs and r.point_pred is not None and math.isfinite(r.point_pred),
        ),
        (
            "8. Missing issue schedule",
            _base_live(open_date=None, close_date=None, listing_date=None),
            "close",
            base_ctx,
            history,
            False,
            None,
            lambda r: "missing_issue_schedule" in r.fallback_reasons and r.point_pred is not None and math.isfinite(r.point_pred),
        ),
        (
            "9. Extreme volatility & unknown exchange/history absent",
            _base_live(exchange="UNKNOWN_EX", lot_size=200),
            "close",
            {"idx_ret_5d": -9.5, "idx_ret_20d": -18.0, "idx_vol_20d": 75.0, "vix_level": 58.0},
            None,
            False,
            None,
            lambda r: "historical_regime" in r.missing_inputs and r.point_pred is not None and math.isfinite(r.point_pred),
        ),
        (
            "10. Pre-listing immutable close retrieval (ignores post-close input mutations)",
            reuse_mutated_live,
            "pre_listing",
            mutated_ctx,
            history,
            False,
            store,
            lambda r: (
                r.is_reused_estimate
                and r.source_stage == "close"
                and r.point_pred == close_ref.point_pred
                and r.interval_p10 == close_ref.interval_p10
                and r.interval_p90 == close_ref.interval_p90
                and r.p_positive == close_ref.p_positive
                and r.feature_input_hash == close_ref.feature_input_hash
                and r.predicted_at_utc == close_ref.predicted_at_utc
                and any(x.startswith("pre_listing_reused_from_close:") for x in r.fallback_reasons)
            ),
        ),
        (
            "11. Pre-listing unavailable when closing record missing",
            _base_live(ipo_id="STRESS_MISSING_CLOSE", status="listing_today"),
            "pre_listing",
            base_ctx,
            history,
            False,
            store,
            lambda r: (
                not r.is_reused_estimate
                and r.point_pred is None
                and r.point_source == "unavailable"
                and r.interval_p10 is None
                and r.p_positive is None
                and "missing_closing_forecast_record" in r.fallback_reasons
            ),
        ),
        (
            "12. Independent interval qualification on baseline point stage (IN_SME pre_open)",
            _base_live(ipo_id="STRESS_INDEP_IV", market="IN_SME", sub={}, sub_by_day={}),
            "pre_open",
            base_ctx,
            history,
            False,
            None,
            lambda r: (
                (r.point_source == "historical_baseline_policy" or r.point_pred is None)
                and (
                    sme_pre_pol["interval_status"] != "candidate_for_prospective_validation"
                    or (r.interval_p10 is not None and r.interval_p90 is not None and r.interval_method == sme_pre_pol["interval_method"])
                )
            ),
        ),
    ]

    latencies: list[float] = []
    scenario_rows: list[dict[str, Any]] = []
    n_passed = 0

    for label, live_obj, stg, ctx_obj, hist_obj, stale_flag, cstore, check_fn in scenarios:
        res = RB7.predict_with_research_bundle(
            reloaded,
            live_obj,
            requested_stage=stg,
            context=ctx_obj,
            history=hist_obj,
            indices=indices,
            stale_context=stale_flag,
            closing_store=cstore,
        )
        res2 = RB7.predict_with_research_bundle(
            reloaded,
            live_obj,
            requested_stage=stg,
            context=ctx_obj,
            history=hist_obj,
            indices=indices,
            stale_context=stale_flag,
            closing_store=cstore,
        )
        det_ok = (res.point_pred == res2.point_pred) and (res.interval_p10 == res2.interval_p10) and (res.p_positive == res2.p_positive)
        ok = bool(check_fn(res) and det_ok)
        if ok:
            n_passed += 1
        latencies.append(res.latency_ms)
        scenario_rows.append({
            "scenario": label,
            "passed": ok,
            "outcome": f"point={res.point_pred} ({res.point_source}), interval=[{res.interval_p10}, {res.interval_p90}] ({res.interval_method}), p+={res.p_positive} ({res.prob_source})",
            "reasons": ", ".join(res.fallback_reasons + res.missing_inputs + res.warnings) or "clean",
            "latency_ms": res.latency_ms,
        })

    # Scenario 13: Corrupted / checksum-mismatched bundle rejection
    corrupt_ok = False
    with tempfile.TemporaryDirectory() as td:
        tmp_b = Path(td) / "corrupt_bundle"
        tmp_b.mkdir()
        (tmp_b / "research_bundle.joblib").write_bytes((bundle_dir / "research_bundle.joblib").read_bytes())
        man = json.loads((bundle_dir / "bundle_manifest.json").read_text(encoding="utf-8"))
        man["artifact_checksums"]["research_bundle.joblib"] = "0" * 64
        (tmp_b / "bundle_manifest.json").write_text(json.dumps(man), encoding="utf-8")
        try:
            RB7.load_and_validate_research_bundle(tmp_b)
        except RB7.ResearchBundleError:
            corrupt_ok = True
    if corrupt_ok:
        n_passed += 1
    scenario_rows.append({
        "scenario": "13. Tampered/checksum-mismatched bundle rejection",
        "passed": corrupt_ok,
        "outcome": "Rejected cleanly with ResearchBundleError before joblib deserialization" if corrupt_ok else "FAILED",
        "reasons": "artifact_checksum_mismatch",
        "latency_ms": 0.0,
    })

    peak_rss_mb = measure_peak_rss_mb()
    return {
        "n_scenarios_total": len(scenario_rows),
        "n_scenarios_passed": n_passed,
        "mean_latency_ms": round(float(np.mean(latencies)), 2) if latencies else 0.0,
        "p95_latency_ms": round(float(np.quantile(latencies, 0.95)), 2) if latencies else 0.0,
        "peak_rss_mb": peak_rss_mb,
        "scenario_rows": scenario_rows,
    }


def run_task_07d(
    df: pd.DataFrame | None = None,
    *,
    indices: pd.DataFrame | None = None,
    out_dir: Path | None = None,
    oof_years: Sequence[int] = C7.OOF_YEARS,
    eval_years: Sequence[int] = C7.EVAL_YEARS,
    seeds: Sequence[int] = C7.SEEDS_5,
    stages: Sequence[str] = F.STAGES,
    scopes: Sequence[str] = ("IN_MAIN", "IN_SME"),
    resume: bool = True,
) -> dict[str, Any]:
    """Execute complete Task 07D pipeline on local CPU with zero production weight mutation."""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")

    t_all = time.perf_counter()
    out_path = Path(out_dir or (config.CONFIG_DIR / "experiments" / "task07d"))
    if out_path.resolve() == Path(config.MODELS).resolve():
        raise ValueError("Task 07D artifacts must NEVER overwrite config.MODELS")
    out_path.mkdir(parents=True, exist_ok=True)

    raw_df = LA.load_training_parquet(config.IPOS_PARQUET) if df is None else df
    idx_df = indices if indices is not None else F._default_indices()
    src_fp_info = BL._source_fingerprint()
    src_fp = src_fp_info["src_tree_sha256"]

    splits = W.prepare_strict_pit_splits(
        raw_df,
        indices=idx_df,
        scopes=(("IN_MAIN", ("IN_MAIN",), "primary"), ("IN_SME", ("IN_SME",), "primary")),
        stages=stages,
        years=oof_years,
    )
    bl_res = BL.run_baseline_benchmark(
        raw_df,
        indices=idx_df,
        years=oof_years,
        include_challenger_pooled_india=False,
        seed=C7.DEFAULT_SEED,
        splits=splits,
    )
    bl_lookup = B7._build_baseline_lookup(bl_res)
    has_sub_map = C7.build_has_sub_map(raw_df)

    # 1. Frozen multi-stage, multi-seed point predictions + SME z_log controls
    point_res = C7.run_frozen_point_models(
        splits,
        bl_lookup,
        has_sub_map,
        seeds=seeds,
        stages=stages,
        scopes=scopes,
        checkpoint_dir=out_path,
        resume=resume,
        source_fingerprint=src_fp,
    )

    # 2. Ensembles + 5-seed SME missing-subscription fallback evaluation
    ens_res = C7.evaluate_ensembles_and_sme_fallback(
        point_res,
        seeds=seeds,
        stages=stages,
        scopes=scopes,
        eval_years=eval_years,
    )

    # 3. Quantile regression (P10, P50, P90) & Conformal interval calibration
    quant_dfs = K7.run_quantile_predictions(
        splits,
        seeds=seeds,
        stages=stages,
        scopes=scopes,
        checkpoint_dir=out_path,
        resume=resume,
        source_fingerprint=src_fp,
    )
    conf_res = K7.evaluate_conformal_methods(quant_dfs, eval_years=eval_years)

    # 4. Positive-listing classifiers & temporal probability calibration
    prob_res = K7.evaluate_probability_models(
        splits,
        seeds=seeds,
        stages=stages,
        scopes=scopes,
        eval_years=eval_years,
        checkpoint_dir=out_path,
        resume=resume,
        source_fingerprint=src_fp,
    )

    # 5. Stage x Segment Machine-Readable Qualification Decision Table
    bl_eval = [r for r in bl_res["aggregate_metrics"] if r["scope"] in scopes]
    decision_policy = RB7.build_decision_policy(
        ensemble_rows=ens_res["ensemble_rows"],
        sme_fallback_rows=ens_res["sme_fallback_5seed_rows"],
        conformal_rows=conf_res["summary_rows"],
        prob_rows=prob_res["prob_summary_rows"],
        baselines_rows=bl_eval,
    )

    # 6. Package and verify Versioned Research Candidate Bundle in isolated folder
    bundle_dir = out_path / "research_bundle"
    bundle, _ = RB7.package_research_bundle(
        raw_df,
        indices=idx_df,
        bundle_dir=bundle_dir,
        quant_dfs=quant_dfs,
        clf_frames=prob_res["clf_frames"],
        decision_policy=decision_policy,
        evaluation_metrics={
            "ensemble_rows": ens_res["ensemble_rows"],
            "sme_fallback_5seed_rows": ens_res["sme_fallback_5seed_rows"],
            "conformal_summary": conf_res["summary_rows"],
            "prob_summary_rows": prob_res["prob_summary_rows"],
        },
        seeds=seeds,
    )
    bundle_manifest = json.loads((bundle_dir / "bundle_manifest.json").read_text(encoding="utf-8"))

    # 7. Stress test loaded/validated Research Bundle
    stress_summary = run_inference_stress_suite(bundle, bundle_dir, history=splits.usable, indices=idx_df)

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "task_version": C7.TASK_VERSION_07D,
        "objective_version": C7.OBJECTIVE_VERSION_07D,
        "git_commit": BL._git_commit(),
        "source_fingerprint": src_fp_info,
        "data_hash": splits.base.attrs.get("data_hash", LA.compute_data_hash(splits.base)),
        "audit_policy_version": str(splits.base.attrs.get("audit_policy_version", LA.AUDIT_POLICY_VERSION)),
        "feature_schema_version": registry.FEATURE_SCHEMA_VERSION,
        "feature_group_version": FG.FEATURE_GROUP_SCHEMA_VERSION,
        "splits_manifest_fingerprint": B7._config_hash({"split_manifest": splits.split_manifest}),
        "oof_years": list(oof_years),
        "eval_years": list(eval_years),
        "seeds": list(seeds),
        "cpu_only": True,
        "use_gpu": False,
        "thread_cap": B7.THREAD_CAP,
        "hardware": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "logical_cpus": os.cpu_count(),
        },
        "dependencies": B7._package_versions(),
        "total_runtime_seconds": round(time.perf_counter() - t_all, 3),
    }

    (out_path / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    summary = {
        "manifest": manifest,
        "bundle_manifest": bundle_manifest,
        "per_seed_eval_rows": point_res["per_seed_eval_rows"],
        "sme_zlog_rows": point_res["sme_zlog_rows"],
        "ensemble_rows": ens_res["ensemble_rows"],
        "ensemble_yearly": ens_res["ensemble_yearly"],
        "sme_fallback_5seed_rows": ens_res["sme_fallback_5seed_rows"],
        "conformal_summary": conf_res["summary_rows"],
        "conformal_periods": conf_res["period_rows"],
        "prob_summary_rows": prob_res["prob_summary_rows"],
        "reliability_bins": prob_res["reliability_bins"],
        "decision_policy": decision_policy,
        "stress_test_summary": stress_summary,
    }
    (out_path / "task07d_metrics.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    return summary


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run Task 07D candidate selection, calibration, and research bundle packaging.")
    parser.add_argument("--out-dir", type=Path, default=config.CONFIG_DIR / "experiments" / "task07d")
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args(argv)

    from ipo_radar.model import reports_07d

    res = run_task_07d(out_dir=args.out_dir, resume=not args.no_resume)
    paths = reports_07d.write_all_reports(res)
    print(f"wrote reports: {[str(p) for p in paths]}")
    print(f"stress scenarios passed: {res['stress_test_summary']['n_scenarios_passed']}/{res['stress_test_summary']['n_scenarios_total']}")
    print(f"runtime: {res['manifest']['total_runtime_seconds']:.2f}s")


if __name__ == "__main__":
    main()
