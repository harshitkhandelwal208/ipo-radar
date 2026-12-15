"""Task 07C — Nested Optuna tuning, live-compatible finalist verification, and SME coverage analysis.

Strict invariants enforced throughout:
- Local CPU execution only (`use_gpu=False`, bounded threads, no remote/Kaggle execution).
- Strict causal point-in-time boundaries (`training_outcome_available_utc < prediction_cutoff_utc`)
  applied identically inside inner Optuna CV splits and outer monthly evaluation refits.
- Full checkpoint provenance (`task_version`, `objective_version`, `source_fingerprint`, `data_hash`,
  `audit_policy_version`, `feature_schema_version`, `feature_group_version`, `splits_manifest_fingerprint`,
  `model_library_versions`, `estimator_hyperparams`, `requested_features`, `actual_features`).
- Deterministic persistent Optuna TPE studies named with config signature hash so changing any
  provenance input invalidates prior studies rather than reusing stale trials.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ipo_radar import config
from ipo_radar.data import label_audit as LA
from ipo_radar.model import (
    baselines as BL,
    benchmark_07b as B7,
    cutoffs,
    feature_groups as FG,
    features as F,
    registry,
    walkforward as W,
)
from ipo_radar.schema import LiveIPO, Sourced

TASK_VERSION_07C = "task07c-v1"
OBJECTIVE_VERSION_07C = "nested-mae-direct-v1"
DEFAULT_SEED = 11
SEEDS_VERIFY: tuple[int, ...] = (7, 8, 9, 10, 11)
EVAL_YEARS: tuple[int, ...] = (2022, 2023, 2024, 2025, 2026)
MIN_INNER_TRAIN_ROWS = 40
MIN_INNER_VALID_ROWS = 12
N_INNER_FOLDS = 3
EARLY_STOPPING_ROUNDS = 40
DEFAULT_TRIALS = 40
MAX_TRIALS = 50
MIN_TRIALS = 30

LIVE_FINALISTS: dict[str, tuple[str, ...]] = {
    "IN_MAIN": ("lgbm", "catboost", "extra_trees"),
    "IN_SME": ("catboost", "lgbm", "extra_trees"),
}
PRIMARY_TUNE_TARGETS: tuple[tuple[str, str], ...] = (
    ("IN_MAIN", "lgbm"),
    ("IN_SME", "catboost"),
)

LGBM_SPACE: dict[str, tuple[Any, ...]] = {
    "n_estimators": ("int", 50, 500),
    "learning_rate": ("float_log", 0.01, 0.15),
    "num_leaves": ("int", 4, 31),
    "max_depth": ("int", 2, 7),
    "min_child_samples": ("int", 10, 100),
    "reg_alpha": ("float_log", 1e-4, 10.0),
    "reg_lambda": ("float_log", 1e-4, 20.0),
    "colsample_bytree": ("float", 0.5, 1.0),
    "subsample": ("float", 0.6, 1.0),
    "subsample_freq": ("int", 1, 5),
}

CATBOOST_SPACE: dict[str, tuple[Any, ...]] = {
    "iterations": ("int", 50, 500),
    "depth": ("int", 3, 7),
    "learning_rate": ("float_log", 0.01, 0.15),
    "l2_leaf_reg": ("float_log", 1.0, 30.0),
    "random_strength": ("float", 0.0, 5.0),
    "bagging_temperature": ("float", 0.0, 5.0),
}

SEARCH_SPACES: dict[str, dict[str, tuple[Any, ...]]] = {
    "lgbm": LGBM_SPACE,
    "catboost": CATBOOST_SPACE,
}


@dataclass(frozen=True)
class InnerPitFold:
    """Strictly causal inner chronological split built exclusively inside outer training data."""

    inner_idx: int
    inner_bound_utc: datetime
    active_cols: list[str]
    X_tr: pd.DataFrame
    y_tr: np.ndarray
    X_va: pd.DataFrame
    y_va: np.ndarray
    n_train: int
    n_valid: int


def _live_close_features(stage: str = "close") -> list[str]:
    return FG.live_compatible_features(FG.group_features("F6", stage=stage))


def _suggest_param(trial: Any, name: str, spec: tuple[Any, ...]) -> Any:
    kind = spec[0]
    if kind == "int":
        return int(trial.suggest_int(name, int(spec[1]), int(spec[2])))
    if kind == "float":
        return float(trial.suggest_float(name, float(spec[1]), float(spec[2])))
    if kind == "float_log":
        return float(trial.suggest_float(name, float(spec[1]), float(spec[2]), log=True))
    raise ValueError(f"unsupported search space kind {kind!r} for {name}")


def suggest_model_params(trial: Any, model_id: str) -> dict[str, Any]:
    """Sample raw Optuna parameters from `SEARCH_SPACES[model_id]`."""
    space = SEARCH_SPACES.get(model_id)
    if space is None:
        raise ValueError(f"no Task 07C Optuna search space defined for {model_id!r}")
    return {name: _suggest_param(trial, name, spec) for name, spec in space.items()}


def build_inner_pit_folds(
    splits: W.StrictPitSplits,
    *,
    scope: str,
    outer_year: int,
    stage: str = "close",
    n_folds: int = N_INNER_FOLDS,
    candidate_features: Sequence[str] | None = None,
) -> tuple[datetime, list[InnerPitFold]]:
    """Build strictly causal inner expanding folds strictly before `min(outer_fold_cutoff_utc)`."""
    outer_folds = [f for f in splits.folds if f.scope == scope and f.stage == stage and f.year == outer_year]
    if not outer_folds:
        raise ValueError(f"no strict PIT outer folds for scope={scope}, stage={stage}, year={outer_year}")

    outer_bound_utc = min(f.fold_cutoff_utc for f in outer_folds)
    markets = outer_folds[0].markets
    cand_feats = list(candidate_features) if candidate_features is not None else _live_close_features(stage)

    # Outer-eligible training base rows and stage rows strictly < earliest outer cutoff in outer_year
    scope_base = splits.usable[splits.usable["market"].astype(str).isin(markets)].copy()
    scope_base_out = list(scope_base["_out_utc"])
    outer_base_mask = W.strict_pit_train_mask(scope_base_out, outer_bound_utc)
    outer_base = scope_base.loc[outer_base_mask].copy()

    st_all = splits.expanded[(splits.expanded["as_of"] == stage) & (splits.expanded["market"].astype(str).isin(markets))].copy()
    st_out = list(st_all["_out_utc"])
    eligible_mask = W.strict_pit_train_mask(st_out, outer_bound_utc) & st_all[F.TARGET_OPEN].notna().to_numpy()
    outer_stage = st_all.loc[eligible_mask].copy()

    # Canonical outer test IDs excluded from inner data for belt-and-suspenders anti-leakage hygiene
    outer_te_cids = {
        F.canonical_ipo_id(x)
        for f in outer_folds
        for x in f.te_grp["ipo_id"]
        if F.canonical_ipo_id(x)
    }
    if outer_te_cids and not outer_stage.empty:
        keep_clean = [F.canonical_ipo_id(x) not in outer_te_cids for x in outer_stage["ipo_id"]]
        outer_stage = outer_stage.loc[keep_clean].copy()

    if len(outer_stage) < B7.MIN_TRAIN_ROWS + 5:
        return outer_bound_utc, []

    eff_min_tr = min(MIN_INNER_TRAIN_ROWS, max(B7.MIN_TRAIN_ROWS, int(len(outer_stage) * 0.45)))
    eff_min_va = min(MIN_INNER_VALID_ROWS, max(5, (len(outer_stage) - eff_min_tr) // max(1, n_folds)))

    # Validation windows come strictly from known-cutoff rows sorted chronologically by cutoff_utc
    outer_stage["_cutoff_utc"] = W.stage_cutoff_timestamps_utc(outer_stage, stage)
    known = outer_stage[outer_stage["_cutoff_utc"].notna()].sort_values("_cutoff_utc").copy()
    if len(known) < n_folds * eff_min_va + eff_min_tr:
        # Fallback: chronological listing_outcome_utc blocks only when known schedules are sparse
        known = outer_stage.sort_values("_out_utc").copy()
        known["_cutoff_utc"] = [
            ts - pd.Timedelta(days=1) if ts is not None else None for ts in known["_out_utc"]
        ]
        known = known[known["_cutoff_utc"].notna()].copy()

    n_k = len(known)
    # Expanding validation windows over the trailing half of chronological outer training rows
    anchors = np.linspace(0.50, 1.0, n_folds + 1)
    empty_vocab = F.Vocab((), ())
    X_all_outer = F.design(outer_stage, stage, empty_vocab)
    outer_stage_out = list(outer_stage["_out_utc"])

    inner_folds: list[InnerPitFold] = []
    for i in range(n_folds):
        lo_i = int(round(anchors[i] * n_k))
        hi_i = int(round(anchors[i + 1] * n_k))
        va_df = known.iloc[lo_i:hi_i].copy()
        if len(va_df) < eff_min_va:
            continue
        inner_bound_utc = cutoffs.normalize_utc(min(va_df["_cutoff_utc"]))
        assert inner_bound_utc < outer_bound_utc, "inner cutoff leaked past outer bound"

        tr_mask = W.strict_pit_train_mask(outer_stage_out, inner_bound_utc)
        tr_df = outer_stage.loc[tr_mask].copy()
        va_cids = {F.canonical_ipo_id(x) for x in va_df["ipo_id"] if F.canonical_ipo_id(x)}
        if va_cids and not tr_df.empty:
            tr_df = tr_df.loc[[F.canonical_ipo_id(x) not in va_cids for x in tr_df["ipo_id"]]]
        if len(tr_df) < eff_min_tr:
            continue

        base_in_mask = W.strict_pit_train_mask(list(outer_base["_out_utc"]), inner_bound_utc)
        base_in = outer_base.loc[base_in_mask]
        vocab_in = F.fit_vocab(base_in) if not base_in.empty else empty_vocab

        X_tr_in = W.apply_fold_vocab(X_all_outer.loc[tr_df.index], tr_df, vocab_in)
        X_va_in = W.apply_fold_vocab(X_all_outer.loc[va_df.index], va_df, vocab_in)
        active_cols = FG.select_fold_features(X_tr_in, cand_feats, min_coverage=0.0)
        if not active_cols:
            continue

        inner_folds.append(
            InnerPitFold(
                inner_idx=len(inner_folds),
                inner_bound_utc=inner_bound_utc,
                active_cols=active_cols,
                X_tr=X_tr_in,
                y_tr=tr_df[F.TARGET_OPEN].to_numpy(dtype=float),
                X_va=X_va_in,
                y_va=va_df[F.TARGET_OPEN].to_numpy(dtype=float),
                n_train=len(tr_df),
                n_valid=len(va_df),
            )
        )
    return outer_bound_utc, inner_folds


def _fit_eval_inner_fold(
    model_id: str,
    fold: InnerPitFold,
    raw_params: dict[str, Any],
    *,
    seed: int = DEFAULT_SEED,
) -> tuple[np.ndarray, int]:
    """Fit one inner fold strictly on CPU with early stopping and return `(preds, best_iteration)`."""
    if model_id == "lgbm":
        import lightgbm as lgb

        kw = B7.estimator_params(
            "lgbm",
            seed=seed,
            use_gpu=False,
            params_override=raw_params,
            n_train_rows=fold.n_train,
        )
        X_tr = fold.X_tr[fold.active_cols].copy()
        X_va = fold.X_va[fold.active_cols].copy()
        model = lgb.LGBMRegressor(**kw)
        model.fit(
            X_tr,
            fold.y_tr,
            eval_X=X_va,
            eval_y=fold.y_va,
            callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)],
        )
        best_it = int(getattr(model, "best_iteration_", 0) or kw["n_estimators"])
        best_it = max(25, min(best_it, int(kw["n_estimators"])))
        return np.asarray(model.predict(X_va), dtype=float), best_it

    if model_id == "catboost":
        from catboost import CatBoostRegressor

        kw = B7.estimator_params("catboost", seed=seed, use_gpu=False, params_override=raw_params)
        X_tr = fold.X_tr[fold.active_cols].copy()
        X_va = fold.X_va[fold.active_cols].copy()
        cat_cols = [c for c in F.CATEGORICAL if c in X_tr.columns]
        for c in cat_cols:
            X_tr[c] = X_tr[c].astype(object).where(X_tr[c].notna(), "__missing__").astype(str)
            X_va[c] = X_va[c].astype(object).where(X_va[c].notna(), "__missing__").astype(str)
        kw["cat_features"] = cat_cols
        kw["task_type"] = "CPU"
        model = CatBoostRegressor(**kw)
        model.fit(
            X_tr,
            fold.y_tr,
            eval_set=(X_va, fold.y_va),
            early_stopping_rounds=EARLY_STOPPING_ROUNDS,
            verbose=False,
        )
        best_it = int(model.get_best_iteration() or kw["iterations"])
        if best_it <= 0:
            best_it = int(kw["iterations"])
        best_it = max(25, min(best_it + 1, int(kw["iterations"])))
        return np.asarray(model.predict(X_va), dtype=float), best_it

    raise ValueError(f"unsupported model_id {model_id!r} in inner Optuna CV")


def _study_signature(
    *,
    scope: str,
    model_id: str,
    outer_year: int,
    seed: int,
    splits: W.StrictPitSplits,
    source_fingerprint: str,
    cand_features: Sequence[str],
) -> tuple[str, dict[str, Any]]:
    payload = {
        "task_version": TASK_VERSION_07C,
        "objective_version": OBJECTIVE_VERSION_07C,
        "scope": scope,
        "model_id": model_id,
        "outer_year": int(outer_year),
        "seed": int(seed),
        "use_gpu": False,
        "source_fingerprint": source_fingerprint,
        "data_hash": splits.base.attrs.get("data_hash", LA.compute_data_hash(splits.base)),
        "audit_policy_version": str(splits.base.attrs.get("audit_policy_version", LA.AUDIT_POLICY_VERSION)),
        "feature_schema_version": registry.FEATURE_SCHEMA_VERSION,
        "feature_group_version": FG.FEATURE_GROUP_SCHEMA_VERSION,
        "splits_manifest_fingerprint": B7._config_hash({"split_manifest": splits.split_manifest}),
        "model_library_versions": B7._package_versions(),
        "requested_features": list(cand_features),
        "search_space": SEARCH_SPACES[model_id],
        "n_inner_folds": N_INNER_FOLDS,
        "early_stopping_rounds": EARLY_STOPPING_ROUNDS,
    }
    return B7._config_hash(payload), payload


def run_outer_optuna_study(
    *,
    scope: str,
    model_id: str,
    outer_year: int,
    splits: W.StrictPitSplits,
    storage_path: Path,
    n_trials: int = DEFAULT_TRIALS,
    seed: int = DEFAULT_SEED,
    source_fingerprint: str | None = None,
) -> dict[str, Any]:
    """Run or resume a deterministic CPU-only TPE Optuna study on strictly inner data before `outer_year`."""
    import optuna

    cand_feats = _live_close_features("close")
    src_fp = source_fingerprint or BL._source_fingerprint()["src_tree_sha256"]
    sig, sig_payload = _study_signature(
        scope=scope,
        model_id=model_id,
        outer_year=outer_year,
        seed=seed,
        splits=splits,
        source_fingerprint=src_fp,
        cand_features=cand_feats,
    )
    outer_bound_utc, inner_folds = build_inner_pit_folds(
        splits,
        scope=scope,
        outer_year=outer_year,
        stage="close",
        n_folds=N_INNER_FOLDS,
        candidate_features=cand_feats,
    )
    if not inner_folds:
        raise RuntimeError(f"no inner folds available for {scope}/{model_id}/{outer_year}")

    study_name = f"task07c_{scope}_{model_id}_y{outer_year}_{sig[:8]}"
    storage_path.parent.mkdir(parents=True, exist_ok=True)
    storage_url = "sqlite" + f":///{storage_path.as_posix()}"

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    storage = optuna.storages.RDBStorage(url=storage_url)
    sampler = optuna.samplers.TPESampler(seed=seed)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=1)
    study = optuna.create_study(
        study_name=study_name,
        storage=storage,
        load_if_exists=True,
        direction="minimize",
        sampler=sampler,
        pruner=pruner,
    )
    study.set_user_attr("config_signature", sig)
    study.set_user_attr("outer_bound_utc", outer_bound_utc.isoformat())

    done_states = {optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED}
    already_finished = sum(1 for t in study.trials if t.state in done_states)
    remaining = max(0, int(n_trials) - already_finished)

    t0 = time.perf_counter()

    def objective(trial: optuna.Trial) -> float:
        raw_params = suggest_model_params(trial, model_id)
        fold_maes: list[float] = []
        fold_weights: list[int] = []
        best_iters: list[int] = []

        for f in inner_folds:
            preds, best_it = _fit_eval_inner_fold(model_id, f, raw_params, seed=seed)
            mae = float(np.mean(np.abs(preds - f.y_va)))
            if not math.isfinite(mae):
                raise optuna.TrialPruned("non-finite inner MAE")
            fold_maes.append(mae)
            fold_weights.append(f.n_valid)
            best_iters.append(best_it)

            running_mae = float(np.average(fold_maes, weights=fold_weights))
            trial.report(running_mae, step=f.inner_idx)
            if f.inner_idx + 1 < len(inner_folds) and trial.should_prune():
                raise optuna.TrialPruned()

        pooled_mae = float(np.average(fold_maes, weights=fold_weights))
        trial.set_user_attr("inner_fold_maes", [round(x, 4) for x in fold_maes])
        trial.set_user_attr("inner_best_iters", best_iters)
        trial.set_user_attr("median_best_iter", int(round(float(np.median(best_iters)))))
        return pooled_mae

    if remaining > 0:
        study.optimize(objective, n_trials=remaining, n_jobs=1, catch=(ValueError, RuntimeError), show_progress_bar=False)

    elapsed_s = round(time.perf_counter() - t0, 3)
    complete_trials = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    pruned_trials = [t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED]
    failed_trials = [t for t in study.trials if t.state == optuna.trial.TrialState.FAIL]
    if not complete_trials:
        raise RuntimeError(f"Optuna study {study_name} completed zero trials")

    best_tr = study.best_trial
    resolved = dict(best_tr.params)
    # Preserve inner early-stopped effective tree count cleanly for outer full-fold refit
    eff_iter = int(best_tr.user_attrs.get("median_best_iter") or resolved.get("n_estimators") or resolved.get("iterations") or 200)
    if model_id == "lgbm":
        resolved["n_estimators"] = eff_iter
    elif model_id == "catboost":
        resolved["iterations"] = eff_iter

    resolved_est = B7.estimator_params(model_id, seed=seed, use_gpu=False, params_override=resolved)
    return {
        "scope": scope,
        "model_id": model_id,
        "outer_year": int(outer_year),
        "outer_bound_utc": outer_bound_utc.isoformat(),
        "study_name": study_name,
        "config_signature": sig,
        "sig_payload": sig_payload,
        "n_inner_folds": len(inner_folds),
        "inner_sizes": [(f.n_train, f.n_valid) for f in inner_folds],
        "n_trials_target": int(n_trials),
        "n_complete": len(complete_trials),
        "n_pruned": len(pruned_trials),
        "n_failed": len(failed_trials),
        "n_newly_executed": remaining,
        "elapsed_seconds": elapsed_s,
        "best_inner_mae": round(float(best_tr.value), 4),
        "best_raw_params": dict(best_tr.params),
        "best_resolved_params": resolved_est,
    }


def run_timing_pilot(
    splits: W.StrictPitSplits,
    *,
    seed: int = DEFAULT_SEED,
    n_pilot_trials: int = 3,
    n_planned_trials: int = DEFAULT_TRIALS,
) -> list[dict[str, Any]]:
    """Measure inner-CV CPU trial speed and extrapolate full nested wall-clock budget."""
    import optuna

    rows: list[dict[str, Any]] = []
    for scope, mid in PRIMARY_TUNE_TARGETS:
        outer_years = sorted({f.year for f in splits.folds if f.scope == scope and f.stage == "close"})
        sample_year = 2024 if 2024 in outer_years else outer_years[-1]
        _, inner_folds = build_inner_pit_folds(
            splits, scope=scope, outer_year=sample_year, stage="close", n_folds=N_INNER_FOLDS
        )
        if not inner_folds:
            raise RuntimeError(f"no inner folds available for timing pilot ({scope}/{mid}/{sample_year})")
        t0 = time.perf_counter()
        st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))

        def _obj(tr: optuna.Trial) -> float:
            p = suggest_model_params(tr, mid)
            vals = [float(np.mean(np.abs(_fit_eval_inner_fold(mid, f, p, seed=seed)[0] - f.y_va))) for f in inner_folds]
            return float(np.mean(vals))

        st.optimize(_obj, n_trials=n_pilot_trials, n_jobs=1, show_progress_bar=False)
        tot = time.perf_counter() - t0
        sec_per_trial = tot / max(1, n_pilot_trials)
        outer_fits = sum(1 for f in splits.folds if f.scope == scope and f.stage == "close")
        est_search_s = sec_per_trial * n_planned_trials * len(outer_years)
        rows.append({
            "scope": scope,
            "model_id": mid,
            "pilot_outer_year": sample_year,
            "n_outer_years": len(outer_years),
            "n_outer_monthly_folds": outer_fits,
            "n_inner_folds": len(inner_folds),
            "pilot_trials": n_pilot_trials,
            "sec_per_trial": round(sec_per_trial, 3),
            "planned_trials_per_year": n_planned_trials,
            "total_planned_trials": n_planned_trials * len(outer_years),
            "est_optuna_wall_min": round(est_search_s / 60.0, 2),
        })
    return rows


def audit_live_feature_availability(
    splits: W.StrictPitSplits,
    *,
    indices: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Audit F6_live_compatible features across historical strict-PIT rows, live_to_row, and replay_to_row."""
    f6_all = FG.group_features("F6", stage="close")
    f6_live = _live_close_features("close")
    registry.validate_stage_eligibility("close", f6_live)

    # 1. Historical strict-PIT missingness per scope for all 83 F6_live_compatible close columns
    hist_rows: list[dict[str, Any]] = []
    for scope in ("IN_MAIN", "IN_SME"):
        folds = [f for f in splits.folds if f.scope == scope and f.stage == "close"]
        te_X = pd.concat([f.X_te[f6_live] for f in folds], ignore_index=True)
        for col in f6_live:
            miss_pct = float(te_X[col].isna().mean() * 100.0) if col in te_X.columns else 100.0
            hist_rows.append({"scope": scope, "feature": col, "hist_missing_pct": round(miss_pct, 2)})

    # 2. Construct representative schema-shaped live IPO + snapshot replay and check parity
    vocab = F.fit_vocab(splits.usable)
    idx_df = indices if indices is not None else F._default_indices()
    now_ist = cutoffs.IST
    sample_live = LiveIPO(
        ipo_id="sample_co",
        market="IN_MAIN",
        company="Sample Co Ltd",
        symbol="SAMPLE",
        exchange="NSE",
        open_date=date(2025, 3, 3),
        close_date=date(2025, 3, 5),
        listing_date=date(2025, 3, 10),
        price_low=100.0,
        price_high=105.0,
        issue_price=105.0,
        lot_size=140,
        issue_size_m=5000.0,
        fresh_issue_pct=80.0,
        sub={
            k: Sourced(12.5, "nse", datetime(2025, 3, 5, 16, 55, tzinfo=now_ist), source_timestamp=datetime(2025, 3, 5, 16, 55, tzinfo=now_ist))
            for k in ("sub_qib", "sub_nii", "sub_snii", "sub_bnii", "sub_retail", "sub_employee", "sub_shareholder", "sub_total")
        },
        sub_by_day={
            1: {"sub_qib": 1.2, "sub_nii": 2.0, "sub_retail": 3.5, "sub_total": 2.1},
            2: {"sub_qib": 4.0, "sub_nii": 6.5, "sub_retail": 8.2, "sub_total": 6.4},
        },
        provenance={"timestamp_provenance": "source_and_observed"},
    )
    ctx = {"idx_ret_5d": 1.1, "idx_ret_10d": 1.8, "idx_ret_20d": 2.4, "idx_vol_20d": 13.0, "idx_drawdown_60d": -2.1, "vix_level": 14.2}
    live_row = F.live_to_row(sample_live, "close", vocab, context=ctx, history=splits.usable, indices=idx_df)

    # Replay equivalent events
    events = []
    for day, tstamp in [(1, datetime(2025, 3, 3, 11, 30, tzinfo=timezone.utc)), (2, datetime(2025, 3, 4, 11, 30, tzinfo=timezone.utc))]:
        for k, v in sample_live.sub_by_day[day].items():
            events.append({"category": k, "value": v, "source": "nse", "session_date": date(2025, 3, 2 + day).isoformat(), "day_index": day, "observed_at_utc": tstamp.isoformat(), "source_timestamp_utc": tstamp.isoformat()})
    for k, src in sample_live.sub.items():
        events.append({"category": k, "value": src.value, "source": "nse", "session_date": "2025-03-05", "day_index": 3, "observed_at_utc": "2025-03-05T11:25:00+00:00", "source_timestamp_utc": "2025-03-05T11:25:00+00:00"})

    replay_row, _ = F.replay_to_row(
        ipo_id="sample_co", market="IN_MAIN", company="Sample Co Ltd", events=events, stage="close", vocab=vocab,
        as_of_utc=datetime(2025, 3, 5, 11, 45, tzinfo=timezone.utc), context=ctx, history=splits.usable, indices=idx_df,
        symbol="SAMPLE", exchange="NSE", open_date=sample_live.open_date, close_date=sample_live.close_date,
        listing_date=sample_live.listing_date, price_low=100.0, price_high=105.0, issue_price=105.0,
        lot_size=140, issue_size_m=5000.0, fresh_issue_pct=80.0,
    )

    live_computable = [c for c in f6_live if live_row[c].notna().all()]
    replay_computable = [c for c in f6_live if replay_row[c].notna().all()]
    return {
        "f6_total_close": len(f6_all),
        "f6_live_compatible_close": len(f6_live),
        "excluded_features": dict(FG.LIVE_EXCLUDED_FEATURES),
        "live_row_computable_with_full_snapshots": len(live_computable),
        "replay_row_computable_with_full_snapshots": len(replay_computable),
        "missing_when_snapshots_complete": [c for c in f6_live if c not in live_computable],
        "hist_feature_summary": hist_rows,
    }


def analyze_sme_coverage_and_fallback(
    df: pd.DataFrame,
    splits: W.StrictPitSplits,
    sme_preds_df: pd.DataFrame,
    bl_lookup: dict[tuple[str, str, int, str, str], float],
    *,
    sme_preds_untuned_df: pd.DataFrame | None = None,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Quantify 504 excluded IN_SME rows, distribution shift across 2022–2026, and fallback when subs missing."""
    sme_all = df[(df["market"] == "IN_SME") & df["listing_date"].notna() & df[F.TARGET_OPEN].notna()].copy()
    sme_all["yr"] = pd.to_datetime(sme_all["listing_date"]).dt.year
    sme22 = sme_all[sme_all["yr"].isin(EVAL_YEARS)].copy()
    sme22["has_sched"] = sme22["open_date"].notna() & sme22["close_date"].notna()
    sme22["has_sub_total"] = sme22["sub_total"].notna()
    sme22["has_any_sub"] = sme22[[c for c in (*F.SUB_COLS, *F.SUB_DAY_COLS) if c in sme22.columns]].notna().any(axis=1)
    sme22["has_price_band"] = sme22["price_low"].notna() & sme22["price_high"].notna()

    # Quantify exclusion by year + source
    excl_by_yr: list[dict[str, Any]] = []
    for yr, grp in sme22.groupby("yr", sort=True):
        excl_by_yr.append({
            "year": int(yr),
            "n_valid_open": int(len(grp)),
            "n_strict_pit_eligible": int(grp["has_sched"].sum()),
            "n_excluded_no_sched": int((~grp["has_sched"]).sum()),
            "n_has_sub_total": int(grp["has_sub_total"].sum()),
            "n_has_any_sub": int(grp["has_any_sub"].sum()),
            "n_has_price_band": int(grp["has_price_band"].sum()),
            "top_excluded_source": str(grp.loc[~grp["has_sched"], "source"].mode().iloc[0]) if (~grp["has_sched"]).any() else "—",
        })

    # Population comparison: Eligible (386 strict PIT) vs Excluded (504 missing schedule) vs 2022-23 vs 2024-25
    pop_groups = [
        ("Eligible strict PIT (2022–2026)", sme22[sme22["has_sched"]]),
        ("Excluded missing schedule (2022–2026)", sme22[~sme22["has_sched"]]),
        ("Eligible 2022–2023 (pre-regime shift)", sme22[sme22["has_sched"] & sme22["yr"].isin([2022, 2023])]),
        ("Eligible 2024–2025 (recent sparse-sub)", sme22[sme22["has_sched"] & sme22["yr"].isin([2024, 2025])]),
    ]
    pop_stats: list[dict[str, Any]] = []
    for label, sub in pop_groups:
        y = sub[F.TARGET_OPEN].to_numpy(dtype=float)
        has_y = len(y) > 0
        pop_stats.append({
            "cohort": label,
            "n": int(len(sub)),
            "issue_size_m_med": round(float(sub["issue_size_m"].median()), 2) if sub["issue_size_m"].notna().any() else math.nan,
            "issue_price_med": round(float(sub["issue_price"].median()), 2) if sub["issue_price"].notna().any() else math.nan,
            "lot_size_med": round(float(sub["lot_size"].median()), 1) if sub["lot_size"].notna().any() else math.nan,
            "has_sub_total_pct": round(float(sub["has_sub_total"].mean() * 100.0), 1) if has_y else math.nan,
            "has_any_sub_pct": round(float(sub["has_any_sub"].mean() * 100.0), 1) if has_y else math.nan,
            "has_price_band_pct": round(float(sub["has_price_band"].mean() * 100.0), 1) if has_y else math.nan,
            "open_gain_mean": round(float(np.mean(y)), 2) if has_y else math.nan,
            "open_gain_median": round(float(np.median(y)), 2) if has_y else math.nan,
            "open_gain_std": round(float(np.std(y, ddof=1)), 2) if len(y) > 1 else math.nan,
            "open_gain_p90": round(float(np.quantile(y, 0.90)), 2) if has_y else math.nan,
            "pos_rate_pct": round(float((y > 0).mean() * 100.0), 1) if has_y else math.nan,
        })

    # Causal missing-subscription lookup from splits.usable/te_grp
    sub_avail_map = {
        str(r.ipo_id): bool(r.has_any_sub)
        for r in sme22.itertuples(index=False)
    }

    def _eval_policies(src_df: pd.DataFrame, prefix: str) -> list[dict[str, Any]]:
        out_r: list[dict[str, Any]] = []
        if src_df.empty:
            return out_r
        df_s = src_df[src_df["stage"] == "close"].copy()
        df_s["has_any_sub"] = [sub_avail_map.get(str(oid), False) for oid in df_s["ipo_id"]]
        df_ml_only = df_s.copy()
        df_fb_b2 = df_s.copy()
        df_fb_b2["pred_inclusive"] = np.where(df_s["has_any_sub"], df_s["pred_raw"], df_s["ref_pred"])
        df_fb_b1 = df_s.copy()
        df_fb_b1["pred_inclusive"] = np.where(df_s["has_any_sub"], df_s["pred_raw"], df_s["b1_pred"])
        policies = [
            (f"{prefix}: Pure ML (no sub fallback)", df_ml_only),
            (f"{prefix}: ML when sub present else B2 rolling-10", df_fb_b2),
            (f"{prefix}: ML when sub present else B1 expanding", df_fb_b1),
        ]
        if prefix.startswith("Tuned"):
            df_b2_always = df_s.copy()
            df_b2_always["pred_inclusive"] = df_s["ref_pred"]
            policies.append(("Baseline: Always B2 rolling-10", df_b2_always))
        ml_err = np.abs(df_ml_only["pred_inclusive"].to_numpy(float) - df_ml_only["y"].to_numpy(float))
        for label, cand_df in policies:
            m_all = B7.compute_challenger_metrics(cand_df, seed=seed)
            sub_24 = cand_df[cand_df["year"].isin([2024, 2025])]
            m_24 = B7.compute_challenger_metrics(sub_24, seed=seed) if not sub_24.empty else {"n_eligible": 0, "mae": math.nan}
            cand_err = np.abs(cand_df["pred_inclusive"].to_numpy(float) - cand_df["y"].to_numpy(float))
            ci_ml, _ = B7.bootstrap_diff_and_p(cand_err - ml_err, cand_df["listing_date"], seed=seed)
            out_r.append({
                "policy": label,
                "n_all": m_all.get("n_eligible", 0),
                "mae_all": m_all.get("mae", math.nan),
                "rmse_all": m_all.get("rmse", math.nan),
                "bias_all": m_all.get("bias", math.nan),
                "mae_diff_vs_b2_ci": m_all.get("mae_diff_vs_ref_ci"),
                "mae_diff_vs_ml_ci": list(ci_ml) if ci_ml is not None else None,
                "n_2024_2025": m_24.get("n_eligible", 0),
                "mae_2024_2025": m_24.get("mae", math.nan),
                "n_ml_direct_2024_2025": int(sub_24["has_any_sub"].sum()) if not sub_24.empty else 0,
            })
        return out_r

    fallback_rows: list[dict[str, Any]] = []
    if sme_preds_untuned_df is not None and not sme_preds_untuned_df.empty:
        fallback_rows.extend(_eval_policies(sme_preds_untuned_df, "Untuned CatBoost"))
    fallback_rows.extend(_eval_policies(sme_preds_df, "Tuned CatBoost"))

    return {
        "n_sme_2022_2026_valid": int(len(sme22)),
        "n_sme_strict_pit": int(sme22["has_sched"].sum()),
        "n_sme_excluded": int((~sme22["has_sched"]).sum()),
        "excluded_pct": round(float((~sme22["has_sched"]).mean() * 100.0), 1),
        "raw_inputs_available": False,
        "source_audit_note": (
            "dataset_manifest.json records raw_inputs_available=false and historical CSV builders confirm "
            "aman_sme (the sole source of all 504 excluded rows) carries no open_date/close_date or subscription columns; "
            "rimarusama ends May 2025 (NSE only, no subscriptions) and hf stops early 2024."
        ),
        "exclusion_by_year": excl_by_yr,
        "population_comparison": pop_stats,
        "fallback_comparison": fallback_rows,
    }


def _paired_comparison(
    cand_df: pd.DataFrame,
    anchor_df: pd.DataFrame,
    *,
    stage: str = "close",
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Compare identical `(scope, stage, year, ipo_id)` rows of `cand_df` vs `anchor_df`."""
    c = cand_df[cand_df["stage"] == stage][["scope", "year", "ipo_id", "listing_date", "y", "pred_inclusive"]]
    a = anchor_df[anchor_df["stage"] == stage][["scope", "year", "ipo_id", "pred_inclusive"]].rename(
        columns={"pred_inclusive": "anchor_pred"}
    )
    m = c.merge(a, on=["scope", "year", "ipo_id"], how="inner")
    if m.empty:
        return {}
    ec = np.abs(m["pred_inclusive"].to_numpy(float) - m["y"].to_numpy(float))
    ea = np.abs(m["anchor_pred"].to_numpy(float) - m["y"].to_numpy(float))
    ci, p_val = B7.bootstrap_diff_and_p(ec - ea, m["listing_date"], seed=seed)
    c_mae = float(ec.mean())
    a_mae = float(ea.mean())
    return {
        "n": int(len(m)),
        "cand_mae": round(c_mae, 4),
        "anchor_mae": round(a_mae, 4),
        "diff": round(c_mae - a_mae, 4),
        "diff_ci": [round(x, 4) for x in ci] if ci is not None else None,
        "rel_imp_pct": round(100.0 * (a_mae - c_mae) / a_mae, 2) if a_mae > 0 else 0.0,
        "p_value": p_val,
    }


def run_task_07c(
    df: pd.DataFrame | None = None,
    *,
    indices: pd.DataFrame | None = None,
    out_dir: Path | None = None,
    years: Sequence[int] = EVAL_YEARS,
    n_trials: int = DEFAULT_TRIALS,
    seed: int = DEFAULT_SEED,
    seeds_verify: Sequence[int] = SEEDS_VERIFY,
    resume: bool = True,
    include_pilot: bool = True,
) -> dict[str, Any]:
    """Run full Task 07C workflow cleanly on local CPU with zero production weight mutation."""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")

    t_all = time.perf_counter()
    out_path = Path(out_dir or (config.CONFIG_DIR / "experiments" / "task07c"))
    if out_path.resolve() == Path(config.MODELS).resolve():
        raise ValueError("Task 07C artifacts must not overwrite config.MODELS")
    out_path.mkdir(parents=True, exist_ok=True)

    raw_df = LA.load_training_parquet(config.IPOS_PARQUET) if df is None else df
    src_fp_info = BL._source_fingerprint()
    src_fp = src_fp_info["src_tree_sha256"]

    splits = W.prepare_strict_pit_splits(
        raw_df,
        indices=indices,
        scopes=(("IN_MAIN", ("IN_MAIN",), "primary"), ("IN_SME", ("IN_SME",), "primary")),
        stages=("close",),
        years=years,
    )
    bl_res = BL.run_baseline_benchmark(
        raw_df,
        indices=indices,
        years=years,
        include_challenger_pooled_india=False,
        seed=seed,
        splits=splits,
    )
    bl_lookup = B7._build_baseline_lookup(bl_res)
    f6_live_fn = lambda st: _live_close_features(st)

    # 1. Compute pilot
    pilot_rows = run_timing_pilot(splits, seed=seed, n_pilot_trials=3, n_planned_trials=n_trials) if include_pilot else []

    # 2. Live-compatible feature parity audit
    live_audit = audit_live_feature_availability(splits, indices=indices)

    # 3. Untuned 5-seed F6_live_compatible finalists for IN_MAIN & IN_SME
    untuned_yearly_rows: list[dict[str, Any]] = []
    untuned_seed_rows: list[dict[str, Any]] = []
    untuned_seed11_dfs: dict[tuple[str, str], pd.DataFrame] = {}

    for scope, models_for_scope in LIVE_FINALISTS.items():
        for mid in models_for_scope:
            for sd in seeds_verify:
                df_u, rmeta_u = B7.evaluate_experiment(
                    run_id=f"untuned_{scope}_{mid}_live_s{sd}",
                    phase="untuned_live",
                    model_id=mid,
                    splits=splits,
                    bl_lookup=bl_lookup,
                    feature_spec_name="F6_live_compatible",
                    candidate_features_fn=f6_live_fn,
                    min_coverage=0.0,
                    stages=("close",),
                    scopes=(scope,),
                    seed=sd,
                    use_gpu=False,
                    checkpoint_dir=out_path,
                    resume=resume,
                    task_version=TASK_VERSION_07C,
                    objective_version=OBJECTIVE_VERSION_07C,
                    source_fingerprint=src_fp,
                )
                agg_u, yr_u = B7._summarize_run_df(df_u, rmeta_u, seed=sd)
                untuned_seed_rows.extend([a for a in agg_u if a["stage"] == "close"])
                if sd == seed:
                    untuned_seed11_dfs[(scope, mid)] = df_u
                    untuned_yearly_rows.extend([y for y in yr_u if y["stage"] == "close"])

    # Summarize 5-seed untuned stats
    untuned_5seed_summary: list[dict[str, Any]] = []
    if untuned_seed_rows:
        df_u5 = pd.DataFrame(untuned_seed_rows)
        for (sc, mid), grp in df_u5.groupby(["scope", "model_id"], sort=False):
            untuned_5seed_summary.append({
                "scope": sc,
                "model_id": mid,
                "variant": "untuned",
                "n_seeds": int(len(grp)),
                "mae_mean": round(float(grp["mae"].mean()), 4),
                "mae_std": round(float(grp["mae"].std(ddof=1)), 4) if len(grp) > 1 else 0.0,
                "mae_min": round(float(grp["mae"].min()), 4),
                "mae_max": round(float(grp["mae"].max()), 4),
                "rmse_mean": round(float(grp["rmse"].mean()), 4),
                "rel_imp_mean_pct": round(float(grp["rel_mae_imp_vs_ref_pct"].mean()), 2),
                "runtime_mean_s": round(float(grp["runtime_seconds"].mean()), 3),
                "peak_memory_mb_max": round(float(grp["peak_memory_mb"].max()), 2),
            })

    # 4. Nested expanding Optuna TPE optimization for primary candidates
    db_path = out_path / "optuna_task07c.db"
    study_results: list[dict[str, Any]] = []
    selected_params_by_target: dict[tuple[str, str], dict[int, dict[str, Any]]] = {}

    for scope, mid in PRIMARY_TUNE_TARGETS:
        outer_years = sorted({f.year for f in splits.folds if f.scope == scope and f.stage == "close"})
        by_year: dict[int, dict[str, Any]] = {}
        for yr in outer_years:
            st_res = run_outer_optuna_study(
                scope=scope,
                model_id=mid,
                outer_year=int(yr),
                splits=splits,
                storage_path=db_path,
                n_trials=n_trials,
                seed=seed,
                source_fingerprint=src_fp,
            )
            study_results.append(st_res)
            by_year[int(yr)] = st_res["best_resolved_params"]
        selected_params_by_target[(scope, mid)] = by_year

    # 5. Tuned 5-seed outer verification + z_log reference control
    tuned_seed_rows: list[dict[str, Any]] = []
    tuned_seed11_dfs: dict[tuple[str, str], pd.DataFrame] = {}
    tuned_yearly_rows: list[dict[str, Any]] = []
    target_transform_controls: list[dict[str, Any]] = []

    for scope, mid in PRIMARY_TUNE_TARGETS:
        by_year = selected_params_by_target[(scope, mid)]
        for sd in seeds_verify:
            # Propagate verification seed into each year's selected parameter dict
            seed_param_map: dict[int, dict[str, Any]] = {}
            for yr, pdict in by_year.items():
                pc = dict(pdict)
                if mid == "lgbm":
                    pc["random_state"] = int(sd)
                elif mid == "catboost":
                    pc["random_seed"] = int(sd)
                seed_param_map[yr] = pc

            df_t, rmeta_t = B7.evaluate_experiment(
                run_id=f"tuned_{scope}_{mid}_live_s{sd}",
                phase="tuned_live",
                model_id=mid,
                splits=splits,
                bl_lookup=bl_lookup,
                feature_spec_name="F6_live_compatible",
                candidate_features_fn=f6_live_fn,
                min_coverage=0.0,
                stages=("close",),
                scopes=(scope,),
                seed=sd,
                use_gpu=False,
                checkpoint_dir=out_path,
                resume=resume,
                params_by_year=seed_param_map,
                target_mode="direct",
                task_version=TASK_VERSION_07C,
                objective_version=OBJECTIVE_VERSION_07C,
                source_fingerprint=src_fp,
            )
            agg_t, yr_t = B7._summarize_run_df(df_t, rmeta_t, seed=sd)
            tuned_seed_rows.extend([a for a in agg_t if a["stage"] == "close"])
            if sd == seed:
                tuned_seed11_dfs[(scope, mid)] = df_t
                tuned_yearly_rows.extend([y for y in yr_t if y["stage"] == "close"])

        # Controlled z_log target-scale reference (untuned and tuned hyperparams, seed=11)
        for label_t, p_map, tmode in [
            ("untuned_direct_mae", None, "direct"),
            ("untuned_zlog_l1_ref", None, "z_log"),
            ("tuned_direct_mae", by_year, "direct"),
            ("tuned_zlog_l1_ref", by_year, "z_log"),
        ]:
            df_c, rmeta_c = B7.evaluate_experiment(
                run_id=f"tgtctrl_{scope}_{mid}_{label_t}_s{seed}",
                phase="target_controls",
                model_id=mid,
                splits=splits,
                bl_lookup=bl_lookup,
                feature_spec_name="F6_live_compatible",
                candidate_features_fn=f6_live_fn,
                min_coverage=0.0,
                stages=("close",),
                scopes=(scope,),
                seed=seed,
                use_gpu=False,
                checkpoint_dir=out_path,
                resume=resume,
                params_by_year=p_map,
                target_mode=tmode,
                task_version=TASK_VERSION_07C,
                objective_version=f"{OBJECTIVE_VERSION_07C}-{tmode}",
                source_fingerprint=src_fp,
            )
            agg_c, _ = B7._summarize_run_df(df_c, rmeta_c, seed=seed)
            for row_c in agg_c:
                if row_c["stage"] == "close":
                    target_transform_controls.append({"target_control": label_t, "target_mode": tmode, **row_c})

    # Summarize 5-seed tuned stats
    tuned_5seed_summary: list[dict[str, Any]] = []
    if tuned_seed_rows:
        df_t5 = pd.DataFrame(tuned_seed_rows)
        for (sc, mid), grp in df_t5.groupby(["scope", "model_id"], sort=False):
            tuned_5seed_summary.append({
                "scope": sc,
                "model_id": mid,
                "variant": "tuned",
                "n_seeds": int(len(grp)),
                "mae_mean": round(float(grp["mae"].mean()), 4),
                "mae_std": round(float(grp["mae"].std(ddof=1)), 4) if len(grp) > 1 else 0.0,
                "mae_min": round(float(grp["mae"].min()), 4),
                "mae_max": round(float(grp["mae"].max()), 4),
                "rmse_mean": round(float(grp["rmse"].mean()), 4),
                "rel_imp_mean_pct": round(float(grp["rel_mae_imp_vs_ref_pct"].mean()), 2),
                "runtime_mean_s": round(float(grp["runtime_seconds"].mean()), 3),
                "peak_memory_mb_max": round(float(grp["peak_memory_mb"].max()), 2),
            })

    # 6. Paired comparisons (seed=11): tuned primary vs B1, B2, untuned equiv, strongest untuned challenger
    promotion_comparisons: list[dict[str, Any]] = []
    pvals_raw: list[float] = []
    for scope, mid in PRIMARY_TUNE_TARGETS:
        t_df = tuned_seed11_dfs[(scope, mid)]
        u_df = untuned_seed11_dfs[(scope, mid)]
        challengers = [m for m in LIVE_FINALISTS[scope] if m != mid]
        # Pick strongest untuned challenger on MAE at seed=11
        best_chal_mid = min(
            challengers,
            key=lambda m: float(
                next(r["mae"] for r in untuned_seed_rows if r["scope"] == scope and r["model_id"] == m and r["seed"] == seed)
            ),
        )
        c_df = untuned_seed11_dfs[(scope, best_chal_mid)]

        # Construct B1 and B2 anchor DataFrames on identical rows
        t_close = t_df[t_df["stage"] == "close"].copy()
        b1_df = t_close.copy()
        b1_df["pred_inclusive"] = t_close["b1_pred"]
        b2_df = t_close.copy()
        b2_df["pred_inclusive"] = [
            bl_lookup.get((scope, "close", int(r.year), str(r.ipo_id), "B2"), float(r.b1_pred))
            for r in t_close.itertuples(index=False)
        ]

        for anchor_name, anc_df in [
            ("B1 (expanding median)", b1_df),
            ("B2 (rolling-10 median)", b2_df),
            (f"Untuned {mid} (live)", u_df),
            (f"Strongest untuned challenger ({best_chal_mid})", c_df),
        ]:
            comp = _paired_comparison(t_df, anc_df, stage="close", seed=seed)
            pvals_raw.append(comp.get("p_value", math.nan))
            promotion_comparisons.append({
                "scope": scope,
                "tuned_model": mid,
                "comparator": anchor_name,
                **comp,
            })

    holm_adj = B7.holm_bonferroni(pvals_raw)
    for row, ph in zip(promotion_comparisons, holm_adj):
        row["p_holm"] = ph

    # 7. Leaderboard Combining seed=11 Untuned + Tuned Live-Compatible Models (plus Holm vs B1/ref)
    leaderboard_s11: list[dict[str, Any]] = []
    for r in untuned_seed_rows:
        if r["seed"] == seed:
            leaderboard_s11.append({"variant": "untuned", **r})
    for r in tuned_seed_rows:
        if r["seed"] == seed:
            leaderboard_s11.append({"variant": "tuned", **r})
    B7._apply_holm_within_groups(leaderboard_s11, ("scope", "stage"))

    # 8. SME coverage & missing-subscription fallback analysis (using primary tuned SME catboost + untuned)
    sme_analysis = analyze_sme_coverage_and_fallback(
        raw_df,
        splits,
        tuned_seed11_dfs[("IN_SME", "catboost")],
        bl_lookup,
        sme_preds_untuned_df=untuned_seed11_dfs[("IN_SME", "catboost")],
        seed=seed,
    )

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "task_version": TASK_VERSION_07C,
        "objective_version": OBJECTIVE_VERSION_07C,
        "git_commit": BL._git_commit(),
        "source_fingerprint": src_fp_info,
        "data_hash": splits.base.attrs.get("data_hash", LA.compute_data_hash(splits.base)),
        "audit_policy_version": str(splits.base.attrs.get("audit_policy_version", LA.AUDIT_POLICY_VERSION)),
        "feature_schema_version": registry.FEATURE_SCHEMA_VERSION,
        "feature_group_version": FG.FEATURE_GROUP_SCHEMA_VERSION,
        "splits_manifest_fingerprint": B7._config_hash({"split_manifest": splits.split_manifest}),
        "seed_search": seed,
        "seeds_verify": list(seeds_verify),
        "n_trials_per_study": int(n_trials),
        "n_inner_folds": N_INNER_FOLDS,
        "eval_years": list(years),
        "cpu_only": True,
        "use_gpu": False,
        "thread_cap": B7.THREAD_CAP,
        "hardware": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "logical_cpus": os.cpu_count(),
        },
        "dependencies": {**B7._package_versions(), "optuna": _optuna_version()},
        "optuna_db": str(db_path),
        "total_runtime_seconds": round(time.perf_counter() - t_all, 3),
    }

    (out_path / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    (out_path / "splits_manifest.json").write_text(json.dumps(splits.split_manifest, indent=2, default=str), encoding="utf-8")

    summary = {
        "manifest": manifest,
        "pilot": pilot_rows,
        "live_feature_audit": live_audit,
        "baselines_aggregate": bl_res["aggregate_metrics"],
        "unknown_cutoff_metrics": bl_res["unknown_cutoff_metrics"],
        "study_results": study_results,
        "untuned_5seed_summary": untuned_5seed_summary,
        "tuned_5seed_summary": tuned_5seed_summary,
        "untuned_seed_runs": untuned_seed_rows,
        "tuned_seed_runs": tuned_seed_rows,
        "untuned_yearly": untuned_yearly_rows,
        "tuned_yearly": tuned_yearly_rows,
        "target_transform_controls": target_transform_controls,
        "promotion_comparisons": promotion_comparisons,
        "leaderboard_seed11": leaderboard_s11,
        "sme_coverage_analysis": sme_analysis,
    }
    (out_path / "task07c_metrics.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    return summary


def _optuna_version() -> str:
    try:
        from importlib import metadata as pkg_meta

        return pkg_meta.version("optuna")
    except Exception:
        return "unknown"


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run Task 07C nested CPU Optuna tuning and live-compatible evaluation.")
    parser.add_argument("--out-dir", type=Path, default=config.CONFIG_DIR / "experiments" / "task07c")
    parser.add_argument("--n-trials", type=int, default=DEFAULT_TRIALS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--no-pilot", action="store_true")
    args = parser.parse_args(argv)

    from ipo_radar.model import reports_07c

    res = run_task_07c(
        out_dir=args.out_dir,
        n_trials=args.n_trials,
        seed=args.seed,
        resume=not args.no_resume,
        include_pilot=not args.no_pilot,
    )
    paths = reports_07c.write_all_reports(res)
    print(f"wrote reports: {[str(p) for p in paths]}")
    print(f"artifacts dir: {args.out_dir}")
    print(f"runtime: {res['manifest']['total_runtime_seconds']:.2f}s")


if __name__ == "__main__":
    main()
