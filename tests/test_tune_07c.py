"""Task 07C tests: checkpoint invalidation, strict inner PIT Optuna isolation, live parity, and synthetic E2E."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from ipo_radar import config
from ipo_radar.live import chittorgarh, nse
from ipo_radar.model import (
    benchmark_07b as B7,
    baselines as BL,
    feature_groups as FG,
    features as F,
    registry,
    reports_07c as R7C,
    tune_07c as T7C,
    walkforward as W,
)
from model_synth import make_indices, make_ipos


def _small_splits(seed: int = 71):
    df = make_ipos(n_per_year=80, years=(2019, 2020, 2021, 2022, 2023), seed=seed)
    idx = make_indices("2018-01-01", "2024-06-30", seed=seed)
    splits = W.prepare_strict_pit_splits(df, indices=idx, stages=("close",), years=(2022, 2023))
    bl = BL.run_baseline_benchmark(df, indices=idx, years=(2022, 2023), include_challenger_pooled_india=False, splits=splits)
    return df, idx, splits, B7._build_baseline_lookup(bl)


def test_checkpoint_invalidation_across_all_required_provenance_keys(tmp_path: Path, monkeypatch):
    _, _, splits, bl_lookup = _small_splits(seed=72)
    f6_live = lambda st: FG.live_compatible_features(FG.group_features("F6", stage=st))

    base_kw = dict(
        run_id="ckpt_inv_test",
        phase="tuned_live",
        model_id="lgbm",
        splits=splits,
        bl_lookup=bl_lookup,
        feature_spec_name="F6_live_compatible",
        candidate_features_fn=f6_live,
        stages=("close",),
        scopes=("IN_MAIN",),
        seed=11,
        use_gpu=False,
        checkpoint_dir=tmp_path,
        resume=True,
        task_version=T7C.TASK_VERSION_07C,
        objective_version=T7C.OBJECTIVE_VERSION_07C,
        source_fingerprint="src_fp_v1",
    )
    _, m0 = B7.evaluate_experiment(**base_kw)
    for key in (
        "task_version",
        "objective_version",
        "source_fingerprint",
        "data_hash",
        "audit_policy_version",
        "feature_schema_version",
        "feature_group_version",
        "splits_manifest_fingerprint",
        "model_library_versions",
        "estimator_hyperparams",
        "requested_features",
        "actual_features_union",
        "actual_features_digest",
        "actual_features_by_fold",
        "device_mode",
        "seed",
    ):
        assert key in m0, f"missing provenance key {key}"

    # Identical call must hit cache (runtime identical to saved metadata)
    _, m_hit = B7.evaluate_experiment(**base_kw)
    assert m_hit["config_hash"] == m0["config_hash"]
    assert m_hit["runtime_seconds"] == m0["runtime_seconds"]

    # Mutate each provenance dimension independently -> must invalidate hash!
    mutations = [
        {"task_version": "task07b-v1"},
        {"objective_version": "nested-mae-direct-v2"},
        {"source_fingerprint": "src_fp_v2"},
        {"params_override": {"learning_rate": 0.07}},
        {"params_by_year": {2023: {"n_estimators": 120}}},
        {"candidate_features_fn": lambda st: f6_live(st)[:-1]},
        {"seed": 7},
        {"target_mode": "z_log"},
    ]
    for mut in mutations:
        kw2 = {**base_kw, **mut}
        _, m2 = B7.evaluate_experiment(**kw2)
        assert m2["config_hash"] != m0["config_hash"], f"mutation {mut} did not invalidate checkpoint"

    # Mutate dataset/audit attributes & feature_schema_version -> must invalidate hash!
    splits.base.attrs["data_hash"] = "mutated_hash"
    _, m_dh = B7.evaluate_experiment(**base_kw)
    assert m_dh["config_hash"] != m0["config_hash"]
    splits.base.attrs["data_hash"] = m0["data_hash"]

    splits.base.attrs["audit_policy_version"] = "mutated_policy"
    _, m_ap = B7.evaluate_experiment(**base_kw)
    assert m_ap["config_hash"] != m0["config_hash"]
    splits.base.attrs["audit_policy_version"] = m0["audit_policy_version"]

    monkeypatch.setattr(registry, "FEATURE_SCHEMA_VERSION", "2099.01-v9")
    _, m_fs = B7.evaluate_experiment(**base_kw)
    assert m_fs["config_hash"] != m0["config_hash"]


def test_nested_inner_splits_and_optuna_exclude_outer_outcomes(tmp_path: Path):
    df, idx, splits, _ = _small_splits(seed=73)
    outer_bound, inner_folds = T7C.build_inner_pit_folds(
        splits, scope="IN_MAIN", outer_year=2023, stage="close", n_folds=3
    )
    assert len(inner_folds) >= 2
    for inf in inner_folds:
        assert inf.inner_bound_utc < outer_bound
        assert inf.n_train >= B7.MIN_TRAIN_ROWS
        assert inf.n_valid >= 5
        assert set(inf.active_cols).isdisjoint(set(FG.LIVE_EXCLUDED_FEATURES))

    db_a = tmp_path / "opt_a.db"
    res_a = T7C.run_outer_optuna_study(
        scope="IN_MAIN", model_id="lgbm", outer_year=2023, splits=splits,
        storage_path=db_a, n_trials=4, seed=11, source_fingerprint="fp_fixed",
    )

    # Corrupt ALL 2023 outcomes (and late-2022 outcomes on/after outer_bound) in df
    df_mut = df.copy()
    out_ts = pd.to_datetime(df_mut["listing_date"]).map(
        lambda d: W.cutoffs.listing_outcome_available_utc(d)
    )
    future_mask = [ts is not None and ts >= outer_bound for ts in out_ts]
    assert sum(future_mask) > 0
    df_mut.loc[future_mask, "list_open_gain_pct"] = 999.0
    splits_mut = W.prepare_strict_pit_splits(df_mut, indices=idx, stages=("close",), years=(2022, 2023))

    db_b = tmp_path / "opt_b.db"
    res_b = T7C.run_outer_optuna_study(
        scope="IN_MAIN", model_id="lgbm", outer_year=2023, splits=splits_mut,
        storage_path=db_b, n_trials=4, seed=11, source_fingerprint="fp_fixed",
    )
    assert res_a["best_inner_mae"] == res_b["best_inner_mae"]
    assert res_a["best_raw_params"] == res_b["best_raw_params"]


def test_lgbm_and_catboost_constraints_cpu_and_study_resumption(tmp_path: Path):
    # Verify constraints in estimator_params
    p_lgb = B7.estimator_params(
        "lgbm", seed=11, use_gpu=False,
        params_override={"max_depth": 3, "num_leaves": 31, "min_child_samples": 100},
        n_train_rows=100,
    )
    assert p_lgb["device"] == "cpu"
    assert p_lgb["num_leaves"] <= 8  # constrained by 2**max_depth
    assert p_lgb["min_child_samples"] <= 25  # constrained by n_train_rows // 4

    p_cb = B7.estimator_params(
        "catboost", seed=11, use_gpu=False,
        params_override={"bagging_temperature": 2.5, "random_strength": 1.2, "depth": 5},
    )
    assert p_cb["task_type"] == "CPU"
    assert p_cb["loss_function"] == "MAE"
    assert p_cb["bootstrap_type"] == "Bayesian"

    # Study resumption & source fingerprint invalidation
    _, _, splits, _ = _small_splits(seed=74)
    db = tmp_path / "resume.db"
    r1 = T7C.run_outer_optuna_study(
        scope="IN_SME", model_id="catboost", outer_year=2023, splits=splits,
        storage_path=db, n_trials=3, seed=11, source_fingerprint="fp1",
    )
    assert r1["n_newly_executed"] == 3
    # Same fingerprint & same n_trials -> resumes without re-running trials
    r2 = T7C.run_outer_optuna_study(
        scope="IN_SME", model_id="catboost", outer_year=2023, splits=splits,
        storage_path=db, n_trials=3, seed=11, source_fingerprint="fp1",
    )
    assert r2["study_name"] == r1["study_name"]
    assert r2["n_newly_executed"] == 0
    assert r2["best_raw_params"] == r1["best_raw_params"]

    # Changed source fingerprint -> distinct study name, runs fresh trials
    r3 = T7C.run_outer_optuna_study(
        scope="IN_SME", model_id="catboost", outer_year=2023, splits=splits,
        storage_path=db, n_trials=3, seed=11, source_fingerprint="fp2",
    )
    assert r3["study_name"] != r1["study_name"]
    assert r3["n_newly_executed"] == 3


def test_live_compatible_features_with_nse_chittorgarh_and_replay():
    f6_live = FG.live_compatible_features(FG.group_features("F6", stage="close"))
    for col in FG.LIVE_EXCLUDED_FEATURES:
        assert col not in f6_live
    registry.validate_stage_eligibility("close", f6_live)

    html = (Path(__file__).parent / "fixtures/live/chittorgarh_tonbo_open.html").read_text(errors="replace")
    ipo = chittorgarh.parse_detail(html)
    nse_bids = nse.parse_bid_details(
        json.loads((Path(__file__).parent / "fixtures/live/nse_bid_details_tonbo.json").read_text()),
        "TONBO",
        datetime.now(timezone.utc),
    )
    ipo.sub.update(nse_bids)
    vocab = F.Vocab(("Tech",), ("NSE", "BSE"))
    ctx = {"idx_ret_5d": 0.5, "idx_ret_10d": 1.0, "idx_ret_20d": 1.5, "idx_vol_20d": 11.0, "idx_drawdown_60d": -1.0, "vix_level": 13.0}
    row = F.live_to_row(ipo, "close", vocab, context=ctx)
    # Non-daily F0/F1/F3/F5 columns in F6_live_compatible must be finite when inputs exist
    for c in ("log_issue_size_m", "log_sub_qib", "log_sub_retail", "log_sub_total", "idx_ret_5d", "has_category_sub"):
        assert c in f6_live and row[c].notna().all(), f"expected {c} finite in live fixture"


def test_run_task_07c_end_to_end_synthetic_and_reports(tmp_path: Path):
    df = make_ipos(n_per_year=80, years=(2019, 2020, 2021, 2022, 2023), seed=75)
    idx = make_indices("2018-01-01", "2024-06-30", seed=75)
    out_dir = tmp_path / "exp_07c"
    docs_dir = tmp_path / "docs_07c"

    res = T7C.run_task_07c(
        df,
        indices=idx,
        out_dir=out_dir,
        years=(2022, 2023),
        n_trials=3,
        seed=11,
        seeds_verify=(7, 11),
        resume=False,
        include_pilot=True,
    )
    assert res["manifest"]["cpu_only"] is True
    assert res["manifest"]["use_gpu"] is False
    assert len(res["study_results"]) == 4  # 2 segments x 2 outer years
    assert len(res["promotion_comparisons"]) == 8  # 2 segments x 4 comparators

    written = R7C.write_all_reports(res, docs_dir=docs_dir)
    assert len(written) == 3
    for p in written:
        assert p.is_file() and len(p.read_text(encoding="utf-8")) > 200
