"""Task 07B regression tests: unified strict PIT splits, feature groups, Ridge remediation, checkpoints, and reports."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ipo_radar import config
from ipo_radar.model import (
    baselines as BL,
    benchmark_07b as B7,
    design as D,
    feature_groups as FG,
    features as F,
    reports_07b as R7,
    walkforward as W,
)
from model_synth import make_indices, make_ipos


def test_unified_strict_pit_splits_match_baselines_and_vocab_parity():
    df = make_ipos(n_per_year=30, years=(2020, 2021, 2022, 2023), seed=51)
    idx = make_indices("2019-01-01", "2024-06-30", seed=51)
    # Mark two 2023 IN_MAIN rows as unknown cutoff
    m23 = (df["market"] == "IN_MAIN") & (df["listing_date"].dt.year == 2023)
    unk_ids = set(df.loc[m23, "ipo_id"].head(2))
    df.loc[df["ipo_id"].isin(unk_ids), ["open_date", "close_date"]] = pd.NaT

    splits = W.prepare_strict_pit_splits(df, indices=idx, stages=("close",), years=(2023,))
    bl = BL.run_baseline_benchmark(df, indices=idx, years=(2023,), include_challenger_pooled_india=False, splits=splits)
    bl_lookup = B7._build_baseline_lookup(bl)
    chall, _ = B7.evaluate_experiment(
        run_id="t_parity",
        phase="phase_a",
        model_id="lgbm",
        splits=splits,
        bl_lookup=bl_lookup,
        feature_spec_name="F6",
        candidate_features_fn=lambda st: FG.group_features("F6", stage=st),
        stages=("close",),
        scopes=("IN_MAIN", "IN_SME"),
        seed=11,
        use_gpu=False,
    )

    bl_close = bl["paired_predictions"][(bl["paired_predictions"]["stage"] == "close") & (bl["paired_predictions"]["baseline"] == "B1")]
    ch_close = chall[chall["stage"] == "close"]
    assert set(zip(bl_close["scope"], bl_close["ipo_id"])) == set(zip(ch_close["scope"], ch_close["ipo_id"]))
    assert unk_ids.isdisjoint(set(ch_close["ipo_id"]))

    # Verify apply_fold_vocab equals F.design bit-for-bit
    fold = splits.folds[0]
    expected_x = F.design(fold.te_grp, fold.stage, fold.vocab)
    pd.testing.assert_frame_equal(fold.X_te.reset_index(drop=True), expected_x.reset_index(drop=True))

    # Strict PIT run_walk excludes unknown-cutoff IDs too
    rec_strict, _ = W.run_walk(df[df["listing_date"].notna()].reset_index(drop=True), D.DEFAULT_DESIGN, [2023], [7], quick=True, indices=idx, strict_pit=True)
    assert unk_ids.isdisjoint(set(rec_strict["ipo_id"]))


def test_feature_groups_partition_86_features_and_filter_uses_train_only():
    counts = FG.verify_partition()
    assert counts["F6"] == 86
    assert sum(counts[k] for k in FG.BASE_GROUPS) == 86

    # Live compatibility excludes known historical-only/late columns
    f6_live = FG.live_compatible_features(FG.group_features("F6", stage="close"))
    assert "sector" not in f6_live and "idx_ret_issue_window" not in f6_live

    # Training coverage filter ignores test data completely
    X_tr = pd.DataFrame({
        "a": [1.0, 2.0, 3.0, 4.0],         # 100% non-null, non-constant
        "b": [1.0, np.nan, np.nan, 2.0],    # 50% non-null
        "c": [1.0, 1.0, 1.0, 1.0],          # constant in train -> excluded
        "d": [np.nan, np.nan, np.nan, np.nan],
    })
    assert FG.select_fold_features(X_tr, ["a", "b", "c", "d"], min_coverage=0.25) == ["a", "b"]
    assert FG.select_fold_features(X_tr, ["a", "b", "c", "d"], min_coverage=0.75) == ["a"]


def test_challenger_future_outcome_and_vocab_mutation_invariance():
    from test_model_baselines import _cross_year_fixture

    df_a, idx = _cross_year_fixture(seed=61)
    df_b = df_a.copy()
    late = df_b["ipo_id"].isin(["IN_SME:20221229:LATE_A", "IN_SME:20221230:LATE_B"])
    df_b.loc[late, "list_open_gain_pct"] = 999.0
    df_b.loc[late, "sector"] = "MutatedFutureSector999"

    sa = W.prepare_strict_pit_splits(df_a, indices=idx, scopes=(("IN_SME", ("IN_SME",), "primary"),), stages=("close",), years=(2023,))
    sb = W.prepare_strict_pit_splits(df_b, indices=idx, scopes=(("IN_SME", ("IN_SME",), "primary"),), stages=("close",), years=(2023,))
    bl_a = _lookup_empty()
    for mid in ("lgbm", "extra_trees", "ridge_robust"):
        pa, _ = B7.evaluate_experiment(
            run_id=f"mut_a_{mid}", phase="phase_a", model_id=mid, splits=sa, bl_lookup=bl_a,
            feature_spec_name="F6", candidate_features_fn=lambda st: FG.group_features("F6", stage=st),
            stages=("close",), scopes=("IN_SME",), seed=11, use_gpu=False,
        )
        pb, _ = B7.evaluate_experiment(
            run_id=f"mut_b_{mid}", phase="phase_a", model_id=mid, splits=sb, bl_lookup=bl_a,
            feature_spec_name="F6", candidate_features_fn=lambda st: FG.group_features("F6", stage=st),
            stages=("close",), scopes=("IN_SME",), seed=11, use_gpu=False,
        )
        sub_a = pa[(pa["ipo_id"] == "IN_SME:20230103:DEC_CLOSE") & (pa["stage"] == "close")]
        sub_b = pb[(pb["ipo_id"] == "IN_SME:20230103:DEC_CLOSE") & (pb["stage"] == "close")]
        np.testing.assert_allclose(sub_a["pred_inclusive"].to_numpy(), sub_b["pred_inclusive"].to_numpy())


def _lookup_empty() -> dict[tuple[str, str, int, str, str], float]:
    return {}


def test_ridge_remediation_handles_extreme_ood_ratios_and_deltas_without_blowup():
    rng = np.random.default_rng(7)
    n_tr = 80
    X_tr = pd.DataFrame({
        "log_sub_total": rng.uniform(0.5, 4.0, n_tr),
        "delta_sub_qib_d1_d2": np.array([0.1, 0.5, 1.2] + [np.nan] * (n_tr - 3)),  # 3/80 (<25% sparse)
        "delta_sub_retail_d2_close": np.where(np.arange(n_tr) < 40, rng.uniform(0.0, 5.0, n_tr), np.nan),
        "ratio_retail_qib_d2": np.where(np.arange(n_tr) < 40, rng.uniform(0.5, 3.0, n_tr), np.nan),
        "market": pd.Categorical(["IN_SME"] * n_tr),
    })
    y_tr = rng.normal(25.0, 15.0, n_tr)
    X_te = pd.DataFrame({
        "log_sub_total": [4.5],
        "delta_sub_qib_d1_d2": [25.0],
        "delta_sub_retail_d2_close": [650.0],
        "ratio_retail_qib_d2": [1500.0],
        "market": pd.Categorical(["IN_SME"]),
    })
    cols = list(X_tr.columns)
    pred_orig, _ = B7.fit_predict_fold_candidate("ridge_orig_control", X_tr, y_tr, X_te, cols, seed=11)
    pred_rob, meta_rob = B7.fit_predict_fold_candidate("ridge_robust", X_tr, y_tr, X_te, cols, seed=11)
    assert np.isfinite(pred_rob[0])
    assert abs(pred_rob[0]) < 1000.0
    assert pred_orig[0] > 1000.0 or meta_rob["n_active_cols"] < len(cols)


def test_failure_fallback_coverage_and_holm_bonferroni():
    # Verify Holm-Bonferroni monotonicity
    adj = B7.holm_bonferroni([0.005, 0.03, 0.20, float("nan")])
    assert adj[0] == pytest.approx(0.015)
    assert adj[1] == pytest.approx(0.060)
    assert adj[2] == pytest.approx(0.200)
    assert np.isnan(adj[3])

    # Failure in fold falls back to B1 in pred_inclusive and decrements coverage_pct
    df = make_ipos(n_per_year=25, years=(2021, 2022, 2023), seed=19)
    idx = make_indices("2020-01-01", "2024-01-01", seed=19)
    splits = W.prepare_strict_pit_splits(df, indices=idx, scopes=(("IN_MAIN", ("IN_MAIN",), "primary"),), stages=("close",), years=(2023,))
    bl = BL.run_baseline_benchmark(df, indices=idx, years=(2023,), include_challenger_pooled_india=False, splits=splits)
    lookup = B7._build_baseline_lookup(bl)

    with pytest.raises(ValueError, match="unknown model_id"):
        B7.fit_predict_fold_candidate("nonexistent_model", splits.folds[0].X_tr, np.ones(100), splits.folds[0].X_te, ["log_issue_size_m"])

    # In evaluate_experiment, unknown model triggers catchable per-fold failure -> fallback_inclusive = B1, coverage = 0%
    out, meta = B7.evaluate_experiment(
        run_id="fail_check", phase="phase_a", model_id="nonexistent_model",
        splits=splits, bl_lookup=lookup, feature_spec_name="F6",
        candidate_features_fn=lambda st: FG.group_features("F6", stage=st),
        stages=("close",), scopes=("IN_MAIN",),
    )
    assert meta["n_fold_failures"] > 0
    m = B7.compute_challenger_metrics(out[out["stage"] == "close"])
    assert m["prediction_coverage_pct"] == pytest.approx(0.0)
    assert m["n_failures"] == m["n_eligible"]
    np.testing.assert_allclose(out["pred_inclusive"].to_numpy(), out["b1_pred"].to_numpy())


def test_checkpoint_resume_cli_isolation_and_end_to_end_reports(tmp_path: Path):
    # CLI must never import optional research libraries xgboost or catboost
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import ipo_radar.cli.app; assert 'xgboost' not in sys.modules and 'catboost' not in sys.modules",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    # Refusal to write into config.MODELS
    df = make_ipos(n_per_year=35, years=(2020, 2021, 2022, 2023), seed=29)
    idx = make_indices("2019-01-01", "2024-06-30", seed=29)
    with pytest.raises(ValueError, match="config.MODELS"):
        B7.run_task_07b(df, indices=idx, out_dir=config.MODELS, years=(2023,))

    # Smoke-test remaining P0/P1 estimators directly on 1 fold (CatBoost, XGBoost, RF, ElasticNet, LinearQuantile)
    splits_1 = W.prepare_strict_pit_splits(df, indices=idx, scopes=(("IN_MAIN", ("IN_MAIN",), "primary"),), stages=("close",), years=(2023,))
    f0 = splits_1.folds[0]
    y0 = f0.tr_stage[F.TARGET_OPEN].to_numpy(dtype=float)
    cols0 = FG.select_fold_features(f0.X_tr, FG.group_features("F6", stage="close"), min_coverage=0.0)
    for mid in ("catboost", "xgboost", "random_forest", "elastic_net", "linear_quantile"):
        p_sm, _ = B7.fit_predict_fold_candidate(mid, f0.X_tr, y0, f0.X_te, cols0, seed=11, use_gpu=False)
        assert len(p_sm) == len(f0.X_te) and np.all(np.isfinite(p_sm))

    out_dir = tmp_path / "exp_07b"
    summary = B7.run_task_07b(
        df,
        indices=idx,
        out_dir=out_dir,
        years=(2023,),
        seeds_d=(7, 8),
        resume=False,
        use_gpu=False,
        include_compute_bench=False,
        phase_a_models=("lgbm", "extra_trees", "ridge_robust", "ridge_orig_control"),
    )
    assert (out_dir / "manifest.json").is_file()
    assert (out_dir / "splits_manifest.json").is_file()
    assert (out_dir / "task07b_metrics.json").is_file()

    # Check checkpoint resume hits saved manifest cleanly
    splits = W.prepare_strict_pit_splits(df, indices=idx, scopes=(("IN_MAIN", ("IN_MAIN",), "primary"),), stages=("close",), years=(2023,))
    _, rmeta_resumed = B7.evaluate_experiment(
        run_id="phaseA_lgbm_s11", phase="phase_a", model_id="lgbm", splits=splits, bl_lookup={},
        feature_spec_name="F6", candidate_features_fn=lambda st: FG.group_features("F6", stage=st),
        stages=("close",), scopes=("IN_MAIN",), seed=11, use_gpu=False, checkpoint_dir=out_dir, resume=True,
    )
    assert rmeta_resumed["model_id"] == "lgbm"

    # Generate all 3 Markdown reports cleanly
    rep_paths = R7.write_all_reports(summary, docs_dir=tmp_path / "docs")
    assert all(p.is_file() for p in rep_paths)
    cmp_txt = (tmp_path / "docs" / "MODEL_COMPARISON_REPORT.md").read_text(encoding="utf-8")
    assert "pre_listing (reused close)" in cmp_txt
    assert "Ridge Regression Instability Remediation" in cmp_txt
    abl_txt = (tmp_path / "docs" / "FEATURE_ABLATION_REPORT.md").read_text(encoding="utf-8")
    assert "F6_live_compatible" in abl_txt
