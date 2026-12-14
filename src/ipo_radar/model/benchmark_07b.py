"""Task 07B — Model comparison, Ridge remediation, feature ablation, and compute benchmark engine.

Consumes the unified strict point-in-time evaluation splits from `walkforward.prepare_strict_pit_splits`,
evaluates P0/P1 candidate models on identical observations with fold-only preprocessing and vocabulary,
adjusts paired listing-week bootstrap comparisons for multiplicity via Holm-Bonferroni, and supports
checkpointed resumption across Phases A, B, C, and D without touching production weights.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import os
import platform
import time
import tracemalloc
from collections.abc import Sequence
from datetime import datetime, timezone
from importlib import metadata as pkg_meta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, QuantileRegressor, Ridge
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler

from ipo_radar.model.process_metrics import peak_rss_mb as measure_peak_rss_mb
from ipo_radar import config
from ipo_radar.data import label_audit as LA
from ipo_radar.model import baselines as BL, cutoffs, feature_groups as FG, features as F, registry, walkforward as W

DEFAULT_SEED = 11
SEEDS_PHASE_D: tuple[int, ...] = (7, 8, 9, 10, 11)
EVAL_YEARS: tuple[int, ...] = (2022, 2023, 2024, 2025, 2026)
MIN_TRAIN_ROWS = 30
THREAD_CAP = 2

# Relevant strict-PIT simple baseline anchor per segment (Task 07A.1 winners).
SEGMENT_REF_BASELINE: dict[str, str] = {
    "IN_MAIN": "B1",
    "IN_SME": "B2",
    "POOLED_INDIA": "B4",
}

MODEL_REGISTRY: tuple[dict[str, Any], ...] = (
    {"id": "lgbm", "name": "LightGBM (L1)", "priority": "P0", "family": "gbdt", "gpu_supported": False},
    {"id": "catboost", "name": "CatBoost (MAE)", "priority": "P0", "family": "gbdt", "gpu_supported": True},
    {"id": "extra_trees", "name": "Extra Trees", "priority": "P0", "family": "forest", "gpu_supported": False},
    {"id": "ridge_robust", "name": "Robust Ridge", "priority": "P0", "family": "linear", "gpu_supported": False},
    {"id": "xgboost", "name": "XGBoost (L1 CUDA/hist)", "priority": "P1", "family": "gbdt", "gpu_supported": True},
    {"id": "random_forest", "name": "Random Forest", "priority": "P1", "family": "forest", "gpu_supported": False},
    {"id": "elastic_net", "name": "Elastic Net", "priority": "P1", "family": "linear", "gpu_supported": False},
    {"id": "linear_quantile", "name": "Linear Quantile (q50)", "priority": "P1", "family": "linear", "gpu_supported": False},
)

RIDGE_REMEDIATION_CONTROLS: tuple[dict[str, str], ...] = (
    {"id": "ridge_orig_control", "label": "1. Original Ridge (StandardScaler + z-target, alpha=10)"},
    {"id": "ridge_robust_scaler", "label": "2. + RobustScaler (with missingness indicators, z-target)"},
    {"id": "ridge_sparse_filtered", "label": "3. + Fold sparse filter (min_cov=25%, StandardScaler, z-target)"},
    {"id": "ridge_stable_log_ratios", "label": "4. + Stable log1p deltas & ratios + RobustScaler (z-target)"},
    {"id": "ridge_direct_pct_target", "label": "5. + Direct percentage-point target (no exp back-transform)"},
    {"id": "ridge_robust", "label": "6. Robust Ridge P0 (alpha=50, min_cov=25%, direct %, RobustScaler)"},
)


def _cuda_available() -> bool:
    try:
        import xgboost as xgb  # type: ignore[import-not-found]

        x = np.zeros((8, 2), dtype=np.float32)
        y = np.zeros(8, dtype=np.float32)
        xgb.XGBRegressor(n_estimators=2, tree_method="hist", device="cuda", max_depth=2).fit(x, y)
        return True
    except Exception:
        return False


def _package_versions() -> dict[str, str]:
    out = BL._package_versions()
    for pkg in ("scipy", "xgboost", "catboost"):
        try:
            out[pkg] = pkg_meta.version(pkg)
        except pkg_meta.PackageNotFoundError:
            out[pkg] = "not_installed"
    return out


def _config_hash(payload: dict[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def balanced_directional_accuracy(pred: np.ndarray, y: np.ndarray) -> float:
    """Balanced accuracy between positive openings (`y > 0`) and non-positive openings (`y <= 0`)."""
    p = np.asarray(pred, dtype=float)
    yt = np.asarray(y, dtype=float)
    pos_true = yt > 0.0
    neg_true = yt <= 0.0
    if not pos_true.any() or not neg_true.any():
        return math.nan
    tpr = float((p[pos_true] > 0.0).mean())
    tnr = float((p[neg_true] <= 0.0).mean())
    return 0.5 * (tpr + tnr) * 100.0


def bootstrap_diff_and_p(
    diff: np.ndarray,
    listing_dates: Sequence[Any],
    seed: int = DEFAULT_SEED,
    *,
    n_boot: int = BL.BOOT_RESAMPLES,
) -> tuple[tuple[float, float, float] | None, float]:
    """Return `(mean, ci_lo, ci_hi)` and one-sided bootstrap p-value for `H1: mean(diff) < 0`."""
    d = np.asarray(diff, dtype=float)
    valid = np.isfinite(d)
    if valid.sum() < BL.MIN_CI_ROWS:
        return None, math.nan
    dates = pd.to_datetime(pd.Series(listing_dates), errors="coerce")
    valid = valid & dates.notna().to_numpy()
    if valid.sum() < BL.MIN_CI_ROWS:
        return None, math.nan
    d = d[valid]
    iso = dates[valid].dt.isocalendar()
    weeks = (iso["year"].astype(int).astype(str) + "-W" + iso["week"].astype(int).astype(str)).to_numpy()
    uniq_weeks, inv = np.unique(weeks, return_inverse=True)
    n_weeks = len(uniq_weeks)
    if n_weeks < BL.MIN_CI_WEEKS:
        return None, math.nan

    rng = np.random.default_rng(seed)
    w_sums = np.bincount(inv, weights=d, minlength=n_weeks).astype(float)
    w_counts = np.bincount(inv, minlength=n_weeks).astype(float)
    sample_idx = rng.integers(0, n_weeks, size=(n_boot, n_weeks))
    boot_means = w_sums[sample_idx].sum(axis=1) / np.maximum(w_counts[sample_idx].sum(axis=1), 1.0)
    obs_mean = float(d.mean())
    centered = boot_means - obs_mean
    # One-sided null bootstrap p-value: probability centered null mean <= obs_mean
    p_one = float((np.sum(centered <= obs_mean) + 1.0) / (n_boot + 1.0))
    lo, hi = np.quantile(boot_means, [0.025, 0.975])
    return (obs_mean, float(lo), float(hi)), p_one


def holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    """Step-down Holm-Bonferroni adjusted p-values (preserving NaNs cleanly)."""
    m_all = len(p_values)
    out = [math.nan] * m_all
    indexed = [(i, float(p)) for i, p in enumerate(p_values) if p is not None and math.isfinite(float(p))]
    m = len(indexed)
    if m == 0:
        return out
    indexed.sort(key=lambda t: t[1])
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        adj = min(1.0, (m - rank) * p)
        running_max = max(running_max, adj)
        out[orig_idx] = running_max
    return out


def compute_challenger_metrics(
    df_preds: pd.DataFrame,
    *,
    b1_col: str = "b1_pred",
    ref_col: str = "ref_pred",
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Compute fallback-inclusive Task 07B evaluation metrics on aligned prediction rows."""
    n = len(df_preds)
    if n == 0:
        return {"n_eligible": 0}
    yt = pd.to_numeric(df_preds["y"], errors="coerce").to_numpy(dtype=float)
    yp_eval = pd.to_numeric(df_preds["pred_inclusive"], errors="coerce").to_numpy(dtype=float)
    is_direct = df_preds["is_direct"].to_numpy(dtype=bool)
    n_direct = int(is_direct.sum())
    n_failures = n - n_direct
    coverage_pct = float(100.0 * n_direct / n)

    ok = np.isfinite(yt) & np.isfinite(yp_eval)
    yt = yt[ok]
    yp = yp_eval[ok]
    err = yp - yt
    abs_err = np.abs(err)
    pcts = np.percentile(abs_err, [25, 50, 75, 90, 95])
    top10 = float(np.quantile(abs_err, 0.90))
    worst_dec = float(abs_err[abs_err >= top10].mean())

    b1 = pd.to_numeric(df_preds[b1_col], errors="coerce").to_numpy(dtype=float)[ok]
    ref = pd.to_numeric(df_preds[ref_col], errors="coerce").to_numpy(dtype=float)[ok]
    ld = pd.Series(df_preds["listing_date"]).iloc[np.flatnonzero(ok)]

    b1_abs = np.abs(b1 - yt)
    ref_abs = np.abs(ref - yt)
    b1_mae = float(b1_abs.mean())
    ref_mae = float(ref_abs.mean())
    mae = float(abs_err.mean())

    ci_b1, p_b1 = bootstrap_diff_and_p(abs_err - b1_abs, ld, seed=seed)
    ci_ref, p_ref = bootstrap_diff_and_p(abs_err - ref_abs, ld, seed=seed)

    return {
        "n_eligible": int(len(yt)),
        "n_direct": n_direct,
        "n_failures": n_failures,
        "prediction_coverage_pct": coverage_pct,
        "mae": mae,
        "medae": float(np.median(abs_err)),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "bias": float(err.mean()),
        "directional_accuracy": float(BL.directional_correct(yp, yt).mean() * 100.0),
        "balanced_directional_accuracy": balanced_directional_accuracy(yp, yt),
        "worst_decile_mae": worst_dec,
        "max_abs_err": float(abs_err.max()),
        "max_pred": float(yp.max()),
        "min_pred": float(yp.min()),
        "err_p25": float(pcts[0]),
        "err_p50": float(pcts[1]),
        "err_p75": float(pcts[2]),
        "err_p90": float(pcts[3]),
        "err_p95": float(pcts[4]),
        "b1_mae": b1_mae,
        "ref_mae": ref_mae,
        "mae_diff_vs_b1": float(mae - b1_mae),
        "mae_diff_vs_b1_ci": list(ci_b1) if ci_b1 is not None else None,
        "rel_mae_imp_vs_b1_pct": float(100.0 * (b1_mae - mae) / b1_mae) if b1_mae > 0 else 0.0,
        "p_vs_b1": p_b1,
        "mae_diff_vs_ref": float(mae - ref_mae),
        "mae_diff_vs_ref_ci": list(ci_ref) if ci_ref is not None else None,
        "rel_mae_imp_vs_ref_pct": float(100.0 * (ref_mae - mae) / ref_mae) if ref_mae > 0 else 0.0,
        "p_vs_ref": p_ref,
    }


def _apply_holm_within_groups(rows: list[dict[str, Any]], group_keys: tuple[str, ...]) -> list[dict[str, Any]]:
    """Populate `p_holm_vs_b1` and `p_holm_vs_ref` across all candidates inside each `group_keys` cell."""
    buckets: dict[tuple[Any, ...], list[int]] = {}
    for idx, r in enumerate(rows):
        k = tuple(r[g] for g in group_keys)
        buckets.setdefault(k, []).append(idx)
    for idxs in buckets.values():
        hb1 = holm_bonferroni([rows[i].get("p_vs_b1", math.nan) for i in idxs])
        href = holm_bonferroni([rows[i].get("p_vs_ref", math.nan) for i in idxs])
        for i, p1, p2 in zip(idxs, hb1, href):
            rows[i]["p_holm_vs_b1"] = p1
            rows[i]["p_holm_vs_ref"] = p2
            ci_ref = rows[i].get("mae_diff_vs_ref_ci")
            rows[i]["statistically_beats_ref_unadj"] = bool(ci_ref is not None and ci_ref[2] < 0.0)
            rows[i]["statistically_beats_ref_holm"] = bool(math.isfinite(p2) and p2 < 0.05)
    return rows


def _prepare_sklearn_inputs(
    X_tr: pd.DataFrame,
    X_te: pd.DataFrame,
    cols: Sequence[str],
    *,
    scaler_kind: str = "standard",
) -> tuple[ColumnTransformer, pd.DataFrame, pd.DataFrame, list[str], list[str]]:
    cat_cols = [c for c in F.CATEGORICAL if c in cols and X_tr[c].dropna().nunique() > 1]
    num_cols = [c for c in cols if c not in F.CATEGORICAL and X_tr[c].notna().any()]
    transformers = []
    if num_cols:
        scaler = RobustScaler() if scaler_kind == "robust" else StandardScaler()
        transformers.append(("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), scaler), num_cols))
    if cat_cols:
        transformers.append((
            "cat",
            make_pipeline(
                SimpleImputer(strategy="constant", fill_value="__missing__"),
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
            cat_cols,
        ))
    pre = ColumnTransformer(transformers, remainder="drop")
    tr_in = X_tr[list(cols)].copy()
    te_in = X_te[list(cols)].copy()
    for c in cat_cols:
        tr_in[c] = tr_in[c].astype(object).where(tr_in[c].notna(), "__missing__")
        te_in[c] = te_in[c].astype(object).where(te_in[c].notna(), "__missing__")
    return pre, tr_in, te_in, num_cols, cat_cols


def estimator_params(
    model_id: str,
    *,
    seed: int = DEFAULT_SEED,
    use_gpu: bool = False,
    params_override: dict[str, Any] | None = None,
    n_train_rows: int | None = None,
) -> dict[str, Any]:
    """Return exact resolved hyperparameters for `model_id` (shared by fit and checkpoint hashing)."""
    ovr = dict(params_override or {})
    if model_id == "lgbm":
        base_mcs = int(np.clip(n_train_rows // 30, 5, 25)) if n_train_rows is not None else 15
        out: dict[str, Any] = {
            "objective": "l1",
            "n_estimators": 200,
            "learning_rate": 0.03,
            "num_leaves": 15,
            "max_depth": 4,
            "min_child_samples": base_mcs,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.8,
            "reg_alpha": 0.0,
            "reg_lambda": 5.0,
            "random_state": int(seed),
            "deterministic": True,
            "force_row_wise": True,
            "n_jobs": THREAD_CAP,
            "device": "cpu",
            "verbose": -1,
        }
        out.update(ovr)
        max_d = int(out["max_depth"])
        out["max_depth"] = max_d
        out["num_leaves"] = max(2, min(int(out["num_leaves"]), 2 ** max_d))
        if n_train_rows is not None:
            # Ensure min_child_samples allows at least binary splits on small outer/inner training folds
            out["min_child_samples"] = min(int(out["min_child_samples"]), max(5, int(n_train_rows) // 4))
        return out

    if model_id == "catboost":
        out = {
            "loss_function": "MAE",
            "iterations": 200,
            "learning_rate": 0.05,
            "depth": 5,
            "l2_leaf_reg": 5.0,
            "task_type": "GPU" if use_gpu else "CPU",
            "thread_count": THREAD_CAP,
            "random_seed": int(seed),
            "allow_writing_files": False,
            "verbose": 0,
        }
        out.update(ovr)
        if "bagging_temperature" in out and "bootstrap_type" not in out:
            out["bootstrap_type"] = "Bayesian"
        return out

    if model_id == "xgboost":
        out = {
            "objective": "reg:absoluteerror",
            "n_estimators": 200,
            "learning_rate": 0.03,
            "max_depth": 4,
            "min_child_weight": 10,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_lambda": 5.0,
            "tree_method": "hist",
            "device": "cuda" if use_gpu else "cpu",
            "enable_categorical": True,
            "n_jobs": THREAD_CAP,
            "random_state": int(seed),
        }
        out.update(ovr)
        return out

    if model_id in ("extra_trees", "random_forest"):
        out = {
            "n_estimators": 150,
            "max_depth": 10,
            "min_samples_leaf": 5,
            "max_features": 0.8,
            "random_state": int(seed),
            "n_jobs": 1,
        }
        out.update(ovr)
        return out

    return dict(ovr)


def fit_predict_fold_candidate(
    model_id: str,
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_te: pd.DataFrame,
    active_cols: Sequence[str],
    *,
    seed: int = DEFAULT_SEED,
    use_gpu: bool = False,
    params_override: dict[str, Any] | None = None,
    target_mode: str = "direct",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Fit and predict a single fold strictly using training inputs `X_tr, y_tr`."""
    meta: dict[str, Any] = {"n_active_cols": len(active_cols), "max_ood_z": 0.0}
    if len(y_tr) < MIN_TRAIN_ROWS or not active_cols:
        raise ValueError("insufficient training rows or active columns")
    if target_mode not in ("direct", "z_log"):
        raise ValueError(f"unknown target_mode {target_mode!r}; expected 'direct' or 'z_log'")

    # ---- Ridge remediation variants & linear baselines ----------------------------------------
    linear_specs: dict[str, dict[str, Any]] = {
        "ridge_orig_control": {"min_cov": 0.0, "scaler": "standard", "log_d": False, "log_r": False, "z_tgt": True, "alpha": 10.0},
        "ridge_robust_scaler": {"min_cov": 0.0, "scaler": "robust", "log_d": False, "log_r": False, "z_tgt": True, "alpha": 10.0},
        "ridge_sparse_filtered": {"min_cov": 0.25, "scaler": "standard", "log_d": False, "log_r": False, "z_tgt": True, "alpha": 10.0},
        "ridge_stable_log_ratios": {"min_cov": 0.25, "scaler": "robust", "log_d": True, "log_r": True, "z_tgt": True, "alpha": 10.0},
        "ridge_direct_pct_target": {"min_cov": 0.25, "scaler": "robust", "log_d": True, "log_r": True, "z_tgt": False, "alpha": 10.0},
        "ridge_robust": {"min_cov": 0.25, "scaler": "robust", "log_d": True, "log_r": True, "z_tgt": False, "alpha": 50.0},
        "elastic_net": {"min_cov": 0.25, "scaler": "robust", "log_d": True, "log_r": True, "z_tgt": False, "alpha": 1.0},
        "linear_quantile": {"min_cov": 0.25, "scaler": "robust", "log_d": True, "log_r": True, "z_tgt": False, "alpha": 0.1},
    }

    if model_id in linear_specs:
        cfg = {**linear_specs[model_id], **(params_override or {})}
        Xtr_w = FG.apply_linear_stabilization(X_tr, stabilize_deltas=cfg["log_d"], stabilize_ratios=cfg["log_r"])
        Xte_w = FG.apply_linear_stabilization(X_te, stabilize_deltas=cfg["log_d"], stabilize_ratios=cfg["log_r"])
        # Re-apply fold coverage filter ONLY if requested and caller did not already filter strictly higher
        cols = FG.select_fold_features(Xtr_w, active_cols, min_coverage=cfg["min_cov"])
        if not cols:
            cols = list(active_cols)
        meta["n_active_cols"] = len(cols)
        pre, tr_in, te_in, num_cols, _ = _prepare_sklearn_inputs(Xtr_w, Xte_w, cols, scaler_kind=cfg["scaler"])
        if model_id == "elastic_net":
            est = ElasticNet(alpha=cfg["alpha"], l1_ratio=0.5, max_iter=3000, random_state=seed)
        elif model_id == "linear_quantile":
            est = QuantileRegressor(quantile=0.5, alpha=cfg["alpha"])
        else:
            est = Ridge(alpha=cfg["alpha"])
        pipe = Pipeline([("pre", pre), ("est", est)])
        tgt = F.to_model_scale(y_tr) if cfg["z_tgt"] else y_tr
        pipe.fit(tr_in, tgt)
        te_trans = pipe.named_steps["pre"].transform(te_in)
        if np.size(te_trans):
            meta["max_ood_z"] = float(np.nanmax(np.abs(te_trans)))
        raw_pred = pipe.predict(te_in)
        pred = F.from_model_scale(raw_pred) if cfg["z_tgt"] else np.asarray(raw_pred, dtype=float)
        # No arbitrary clipping! Report raw model behavior cleanly (including negative or extreme outputs).
        return np.asarray(pred, dtype=float), meta

    fit_target = F.to_model_scale(y_tr) if target_mode == "z_log" else y_tr

    # ---- Forest ensembles (Extra Trees & Random Forest) ---------------------------------------
    if model_id in ("extra_trees", "random_forest"):
        cols = list(active_cols)
        pre, tr_in, te_in, _, _ = _prepare_sklearn_inputs(X_tr, X_te, cols, scaler_kind="standard")
        kw = estimator_params(model_id, seed=seed, use_gpu=use_gpu, params_override=params_override)
        est = ExtraTreesRegressor(**kw) if model_id == "extra_trees" else RandomForestRegressor(**kw)
        pipe = Pipeline([("pre", pre), ("est", est)])
        pipe.fit(tr_in, fit_target)
        raw_pred = pipe.predict(te_in)
        pred = F.from_model_scale(raw_pred) if target_mode == "z_log" else raw_pred
        return np.asarray(pred, dtype=float), meta

    # ---- LightGBM -----------------------------------------------------------------------------
    if model_id == "lgbm":
        import lightgbm as lgb

        Xtr_l = X_tr[list(active_cols)].copy()
        Xte_l = X_te[list(active_cols)].copy()
        kw = estimator_params(
            "lgbm", seed=seed, use_gpu=False, params_override=params_override, n_train_rows=len(Xtr_l)
        )
        model = lgb.LGBMRegressor(**kw)
        model.fit(Xtr_l, fit_target)
        raw_pred = model.predict(Xte_l)
        pred = F.from_model_scale(raw_pred) if target_mode == "z_log" else raw_pred
        return np.asarray(pred, dtype=float), meta

    # ---- XGBoost (optional research dependency) -----------------------------------------------
    if model_id == "xgboost":
        xgb = importlib.import_module("xgboost")
        Xtr_x = X_tr[list(active_cols)].copy()
        Xte_x = X_te[list(active_cols)].copy()
        kw = estimator_params("xgboost", seed=seed, use_gpu=use_gpu, params_override=params_override)
        model = xgb.XGBRegressor(**kw)
        model.fit(Xtr_x, fit_target)
        raw_pred = model.predict(Xte_x)
        pred = F.from_model_scale(raw_pred) if target_mode == "z_log" else raw_pred
        return np.asarray(pred, dtype=float), meta

    # ---- CatBoost (optional research dependency) ----------------------------------------------
    if model_id == "catboost":
        cb = importlib.import_module("catboost")
        Xtr_c = X_tr[list(active_cols)].copy()
        Xte_c = X_te[list(active_cols)].copy()
        cat_cols = [c for c in F.CATEGORICAL if c in Xtr_c.columns]
        for c in cat_cols:
            Xtr_c[c] = Xtr_c[c].astype(object).where(Xtr_c[c].notna(), "__missing__").astype(str)
            Xte_c[c] = Xte_c[c].astype(object).where(Xte_c[c].notna(), "__missing__").astype(str)
        kw = estimator_params("catboost", seed=seed, use_gpu=use_gpu, params_override=params_override)
        kw["cat_features"] = cat_cols
        model = cb.CatBoostRegressor(**kw)
        model.fit(Xtr_c, fit_target)
        raw_pred = model.predict(Xte_c)
        pred = F.from_model_scale(raw_pred) if target_mode == "z_log" else raw_pred
        return np.asarray(pred, dtype=float), meta

    raise ValueError(f"unknown model_id {model_id!r}")


def _build_baseline_lookup(bl_results: dict[str, Any]) -> dict[tuple[str, str, int, str, str], float]:
    """Index `(scope, stage, year, ipo_id, baseline) -> pred` from strict PIT baselines."""
    pa = bl_results["paired_predictions"]
    if pa.empty:
        return {}
    sub = pa[pa["baseline"].isin(["B1", "B2", "B4"])]
    return {
        (str(r.scope), str(r.stage), int(r.year), str(r.ipo_id), str(r.baseline)): float(r.pred)
        for r in sub.itertuples(index=False)
    }


def evaluate_experiment(
    *,
    run_id: str,
    phase: str,
    model_id: str,
    splits: W.StrictPitSplits,
    bl_lookup: dict[tuple[str, str, int, str, str], float],
    feature_spec_name: str,
    candidate_features_fn: Any,
    min_coverage: float = 0.0,
    stages: Sequence[str] = F.STAGES,
    scopes: Sequence[str] = ("IN_MAIN", "IN_SME"),
    seed: int = DEFAULT_SEED,
    use_gpu: bool = False,
    checkpoint_dir: Path | None = None,
    resume: bool = True,
    experiment_meta: dict[str, Any] | None = None,
    params_override: dict[str, Any] | None = None,
    params_by_year: dict[int, dict[str, Any]] | None = None,
    target_mode: str = "direct",
    task_version: str = "task07b-v1",
    objective_version: str = "mae-direct-v1",
    source_fingerprint: str | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run or resume one complete experiment `(run_id)` across matching `StrictPitSplits.folds`."""
    matching_folds = [f for f in splits.folds if f.scope in scopes and f.stage in stages]
    requested_features = {st: list(candidate_features_fn(st)) for st in stages}
    actual_features_by_fold: dict[str, list[str]] = {}
    for f in matching_folds:
        fkey = f"{f.scope}/{f.stage}/{f.year}/{f.period[0]}-{f.period[1]:02d}"
        actual_features_by_fold[fkey] = FG.select_fold_features(
            f.X_tr, requested_features[f.stage], min_coverage=min_coverage
        )
    actual_features_union = sorted({c for cols in actual_features_by_fold.values() for c in cols})

    src_fp = source_fingerprint or BL._source_fingerprint()["src_tree_sha256"]
    audit_ver = str(splits.base.attrs.get("audit_policy_version", LA.AUDIT_POLICY_VERSION))
    split_fp = _config_hash({"split_manifest": splits.split_manifest})
    lib_vers = _package_versions()
    resolved_hyperparams: dict[str, Any] = {
        "default_or_override": estimator_params(
            model_id, seed=seed, use_gpu=use_gpu, params_override=params_override
        ),
        "by_year": {
            str(int(yr)): estimator_params(model_id, seed=seed, use_gpu=use_gpu, params_override=ov)
            for yr, ov in sorted((params_by_year or {}).items())
        },
        "target_mode": target_mode,
    }

    meta_payload = {
        "task_version": task_version,
        "objective_version": objective_version,
        "run_id": run_id,
        "phase": phase,
        "model_id": model_id,
        "feature_spec": feature_spec_name,
        "min_coverage": float(min_coverage),
        "stages": list(stages),
        "scopes": list(scopes),
        "seed": int(seed),
        "use_gpu": bool(use_gpu),
        "device_mode": "gpu_cuda" if use_gpu else "cpu",
        "thread_cap": THREAD_CAP,
        "source_fingerprint": src_fp,
        "data_hash": splits.base.attrs.get("data_hash", LA.compute_data_hash(splits.base)),
        "audit_policy_version": audit_ver,
        "feature_schema_version": registry.FEATURE_SCHEMA_VERSION,
        "feature_group_version": FG.FEATURE_GROUP_SCHEMA_VERSION,
        "splits_manifest_fingerprint": split_fp,
        "model_library_versions": lib_vers,
        "estimator_hyperparams": resolved_hyperparams,
        "requested_features": requested_features,
        "actual_features_union": actual_features_union,
        "actual_features_digest": _config_hash(actual_features_by_fold),
    }
    cfg_hash = _config_hash(meta_payload)

    if checkpoint_dir is not None:
        p_dir = checkpoint_dir / "checkpoints" / phase
        pq_path = p_dir / f"{run_id}.parquet"
        js_path = p_dir / f"{run_id}.meta.json"
        if resume and pq_path.is_file() and js_path.is_file():
            try:
                saved = json.loads(js_path.read_text(encoding="utf-8"))
                if (
                    saved.get("config_hash") == cfg_hash
                    and saved.get("task_version") == task_version
                    and saved.get("objective_version") == objective_version
                ):
                    return pd.read_parquet(pq_path), saved
            except Exception:
                pass

    t0 = time.perf_counter()
    frames: list[pd.DataFrame] = []
    fold_ood_max = 0.0
    n_fold_failures = 0
    failure_msgs: list[str] = []

    for fold in splits.folds:
        if fold.scope not in scopes or fold.stage not in stages:
            continue
        te_grp = fold.te_grp
        y_te = te_grp[F.TARGET_OPEN].to_numpy(dtype=float)
        y_tr = fold.tr_stage[F.TARGET_OPEN].to_numpy(dtype=float)

        b1_arr = np.array([
            bl_lookup.get((fold.scope, fold.stage, fold.year, str(oid), "B1"), 0.0)
            for oid in te_grp["ipo_id"]
        ], dtype=float)
        ref_bid = SEGMENT_REF_BASELINE.get(fold.scope, "B1")
        ref_arr = np.array([
            bl_lookup.get((fold.scope, fold.stage, fold.year, str(oid), ref_bid), b1_arr[i])
            for i, oid in enumerate(te_grp["ipo_id"])
        ], dtype=float)

        fkey = f"{fold.scope}/{fold.stage}/{fold.year}/{fold.period[0]}-{fold.period[1]:02d}"
        active_cols = actual_features_by_fold[fkey]
        fold_params = params_by_year.get(int(fold.year), params_override) if params_by_year is not None else params_override

        pred_raw = np.full(len(te_grp), math.nan, dtype=float)
        try:
            p, fmeta = fit_predict_fold_candidate(
                model_id,
                fold.X_tr,
                y_tr,
                fold.X_te,
                active_cols,
                seed=seed,
                use_gpu=use_gpu,
                params_override=fold_params,
                target_mode=target_mode,
            )
            pred_raw = np.asarray(p, dtype=float)
            fold_ood_max = max(fold_ood_max, float(fmeta.get("max_ood_z", 0.0)))
        except Exception as exc:
            n_fold_failures += 1
            if len(failure_msgs) < 5:
                failure_msgs.append(f"{fold.scope}/{fold.stage}/{fold.year}: {type(exc).__name__}: {exc}")

        is_direct = np.isfinite(pred_raw)
        pred_inclusive = np.where(is_direct, pred_raw, b1_arr)

        frame = pd.DataFrame({
            "run_id": run_id,
            "phase": phase,
            "model_id": model_id,
            "feature_spec": feature_spec_name,
            "min_coverage": float(min_coverage),
            "seed": int(seed),
            "scope": fold.scope,
            "stage": fold.stage,
            "reused_from": "",
            "year": int(fold.year),
            "partial_year": bool(fold.year == 2026),
            "ipo_id": te_grp["ipo_id"].astype(str).to_numpy(),
            "listing_date": pd.to_datetime(te_grp["listing_date"]).to_numpy(),
            "y": y_te,
            "pred_raw": pred_raw,
            "pred_inclusive": pred_inclusive,
            "is_direct": is_direct,
            "b1_pred": b1_arr,
            "ref_pred": ref_arr,
            "ref_baseline": ref_bid,
        })
        frames.append(frame)

        # Preserve explicit closing-estimate reuse for pre_listing when evaluating close stage
        if fold.stage == "close":
            pl = frame.copy()
            pl["stage"] = "pre_listing"
            pl["reused_from"] = "close"
            frames.append(pl)

    runtime_s = round(time.perf_counter() - t0, 4)
    peak_rss_mb = measure_peak_rss_mb()

    df_out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    run_meta = {
        **meta_payload,
        "config_hash": cfg_hash,
        "actual_features_by_fold": actual_features_by_fold,
        "runtime_seconds": runtime_s,
        "peak_memory_mb": peak_rss_mb,
        "max_ood_z": round(fold_ood_max, 3),
        "n_fold_failures": n_fold_failures,
        "failure_messages": failure_msgs,
        **(experiment_meta or {}),
    }

    if checkpoint_dir is not None:
        p_dir = checkpoint_dir / "checkpoints" / phase
        p_dir.mkdir(parents=True, exist_ok=True)
        pq_path = p_dir / f"{run_id}.parquet"
        js_path = p_dir / f"{run_id}.meta.json"
        df_out.to_parquet(pq_path, index=False)
        js_path.write_text(json.dumps(run_meta, indent=2, default=str), encoding="utf-8")

    return df_out, run_meta


def select_phase_b_candidates(
    phase_a_rows: list[dict[str, Any]],
    *,
    max_ablation: int = 2,
    max_multistage: int = 3,
) -> tuple[list[str], list[str]]:
    """Select stable diverse Phase-A candidates programmatically without cherry-picking."""
    df_a = pd.DataFrame(phase_a_rows)
    if df_a.empty:
        return [], []
    # Restrict strictly to primary segments at close stage and exclude diagnostic Ridge controls
    sub = df_a[
        (df_a["stage"] == "close")
        & (df_a["scope"].isin(["IN_MAIN", "IN_SME"]))
        & (~df_a["model_id"].isin([c["id"] for c in RIDGE_REMEDIATION_CONTROLS if c["id"] != "ridge_robust"]))
        & (df_a["max_abs_err"] < 1000.0)
        & (df_a["prediction_coverage_pct"] >= 95.0)
    ].copy()
    if sub.empty:
        return ["lgbm"], ["lgbm", "extra_trees", "ridge_robust"]

    summary = (
        sub.groupby("model_id", as_index=False)
        .agg(
            mean_rel_imp=("rel_mae_imp_vs_ref_pct", "mean"),
            min_rel_imp=("rel_mae_imp_vs_ref_pct", "min"),
            mean_mae=("mae", "mean"),
        )
        .sort_values(["mean_rel_imp", "min_rel_imp"], ascending=[False, False])
    )
    ranked = summary["model_id"].tolist()
    # Pick top 1-2 for costly Phase B ablations (best model + best distinct family runner-up)
    fam_lookup = {m["id"]: m["family"] for m in MODEL_REGISTRY}
    ablation_picks: list[str] = []
    seen_fam: set[str] = set()
    for mid in ranked:
        fam = fam_lookup.get(mid, mid)
        if not ablation_picks or fam not in seen_fam:
            ablation_picks.append(mid)
            seen_fam.add(fam)
        if len(ablation_picks) >= max_ablation:
            break
    if len(ablation_picks) < max_ablation:
        for mid in ranked:
            if mid not in ablation_picks:
                ablation_picks.append(mid)
            if len(ablation_picks) >= max_ablation:
                break

    multistage_picks = ranked[:max_multistage]
    return ablation_picks, multistage_picks


def run_compute_microbenchmark(
    splits: W.StrictPitSplits,
    *,
    seed: int = DEFAULT_SEED,
    use_gpu: bool = False,
) -> list[dict[str, Any]]:
    """Time CPU vs GPU on single and 5-fold strict-PIT `IN_SME` `close` blocks for COMPUTE_BENCHMARK.md."""
    sme_folds = [f for f in splits.folds if f.scope == "IN_SME" and f.stage == "close" and len(f.tr_stage) >= MIN_TRAIN_ROWS]
    if not sme_folds:
        return []
    folds_5 = sme_folds[-5:]
    specs: list[tuple[str, str, bool]] = [
        ("lgbm", "cpu", False),
        ("catboost", "cpu", False),
        ("extra_trees", "cpu", False),
        ("random_forest", "cpu", False),
        ("ridge_robust", "cpu", False),
        ("elastic_net", "cpu", False),
        ("linear_quantile", "cpu", False),
        ("xgboost", "cpu", False),
    ]
    if use_gpu:
        specs.extend([
            ("xgboost", "gpu_cuda", True),
            ("catboost", "gpu_cuda", True),
        ])

    rows: list[dict[str, Any]] = []
    for mid, hw, gpu_flag in specs:
        t0 = time.perf_counter()
        ok = True
        err_msg = ""
        tracemalloc.start()
        try:
            for i, f in enumerate(folds_5):
                cols = FG.select_fold_features(f.X_tr, FG.group_features("F6", stage="close"), min_coverage=0.0)
                y_tr = f.tr_stage[F.TARGET_OPEN].to_numpy(dtype=float)
                fit_predict_fold_candidate(mid, f.X_tr, y_tr, f.X_te, cols, seed=seed, use_gpu=gpu_flag)
                if i == 0:
                    single_s = round(time.perf_counter() - t0, 4)
        except Exception as exc:
            ok = False
            err_msg = f"{type(exc).__name__}: {exc}"
            single_s = math.nan
        total_s = round(time.perf_counter() - t0, 4)
        _, peak_b = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        rows.append({
            "model_id": mid,
            "device": hw,
            "n_folds": len(folds_5),
            "single_fold_s": single_s,
            "five_folds_s": total_s,
            "peak_memory_mb": round(peak_b / (1024.0 * 1024.0), 3),
            "status": "ok" if ok else f"error: {err_msg}",
        })
    return rows


def _summarize_run_df(
    df_preds: pd.DataFrame,
    run_meta: dict[str, Any],
    *,
    extra_cols: dict[str, Any] | None = None,
    seed: int = DEFAULT_SEED,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    agg: list[dict[str, Any]] = []
    yearly: list[dict[str, Any]] = []
    if df_preds.empty:
        return agg, yearly
    base_extra = {
        "run_id": run_meta["run_id"],
        "phase": run_meta["phase"],
        "model_id": run_meta["model_id"],
        "feature_spec": run_meta["feature_spec"],
        "min_coverage": run_meta["min_coverage"],
        "seed": run_meta["seed"],
        "runtime_seconds": run_meta["runtime_seconds"],
        "peak_memory_mb": run_meta["peak_memory_mb"],
        "max_ood_z": run_meta.get("max_ood_z", 0.0),
        "n_fold_failures": run_meta.get("n_fold_failures", 0),
        **(extra_cols or {}),
    }
    for (scope_name, stage, reused_from), grp in df_preds.groupby(["scope", "stage", "reused_from"], sort=False):
        m = compute_challenger_metrics(grp, seed=seed)
        agg.append({"scope": scope_name, "stage": stage, "reused_from": reused_from or None, **base_extra, **m})
    for (scope_name, stage, reused_from, year), grp in df_preds.groupby(["scope", "stage", "reused_from", "year"], sort=False):
        m = compute_challenger_metrics(grp, seed=seed)
        yearly.append({"scope": scope_name, "stage": stage, "reused_from": reused_from or None, "year": int(year), **base_extra, **m})
    return agg, yearly


def run_task_07b(
    df: pd.DataFrame | None = None,
    *,
    indices: pd.DataFrame | None = None,
    out_dir: Path | None = None,
    years: Sequence[int] = EVAL_YEARS,
    seed: int = DEFAULT_SEED,
    seeds_d: Sequence[int] = SEEDS_PHASE_D,
    resume: bool = True,
    use_gpu: bool | None = None,
    include_compute_bench: bool = True,
    phase_a_models: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Execute full checkpointed Task 07B workflow (Phases A–D + Ridge remediation + compute benchmark)."""
    # Cap nested BLAS/OpenMP threads to prevent oversubscription.
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")

    t_all = time.perf_counter()
    out_path = Path(out_dir or (config.CONFIG_DIR / "experiments" / "task07b"))
    if out_path.resolve() == Path(config.MODELS).resolve():
        raise ValueError("Task 07B artifacts must not be written into config.MODELS")
    out_path.mkdir(parents=True, exist_ok=True)

    gpu_avail = _cuda_available() if use_gpu is None else bool(use_gpu)
    raw_df = LA.load_training_parquet(config.IPOS_PARQUET) if df is None else df
    splits = W.prepare_strict_pit_splits(
        raw_df,
        indices=indices,
        scopes=(("IN_MAIN", ("IN_MAIN",), "primary"), ("IN_SME", ("IN_SME",), "primary")),
        stages=F.STAGES,
        years=years,
    )
    bl_res = BL.run_baseline_benchmark(
        raw_df, indices=indices, years=years, include_challenger_pooled_india=False, seed=seed, splits=splits
    )
    bl_lookup = _build_baseline_lookup(bl_res)
    f6_fn = lambda st: FG.group_features("F6", stage=st)

    # ---- Phase A: Close-stage model comparison & Ridge remediation on seed=11 ----------------
    phase_a_agg: list[dict[str, Any]] = []
    phase_a_yr: list[dict[str, Any]] = []
    ridge_rem_agg: list[dict[str, Any]] = []

    default_phase_a = [m["id"] for m in MODEL_REGISTRY] + [
        c["id"] for c in RIDGE_REMEDIATION_CONTROLS if c["id"] != "ridge_robust"
    ]
    all_phase_a_models = list(phase_a_models) if phase_a_models is not None else default_phase_a
    for mid in all_phase_a_models:
        # Use local GPU for XGBoost CUDA while keeping CatBoost CPU fast+MAE-native in main comparison
        # (GPU vs CPU comparison for CatBoost is explicitly measured in compute_benchmark)
        use_hw_gpu = gpu_avail and mid == "xgboost"
        df_p, rmeta = evaluate_experiment(
            run_id=f"phaseA_{mid}_s{seed}",
            phase="phase_a",
            model_id=mid,
            splits=splits,
            bl_lookup=bl_lookup,
            feature_spec_name="F6",
            candidate_features_fn=f6_fn,
            min_coverage=0.0,
            stages=("close",),
            scopes=("IN_MAIN", "IN_SME"),
            seed=seed,
            use_gpu=use_hw_gpu,
            checkpoint_dir=out_path,
            resume=resume,
        )
        agg, yr = _summarize_run_df(df_p, rmeta, seed=seed)
        if mid in {m["id"] for m in MODEL_REGISTRY}:
            phase_a_agg.extend(agg)
            phase_a_yr.extend(yr)
        if mid in {c["id"] for c in RIDGE_REMEDIATION_CONTROLS}:
            label = next(c["label"] for c in RIDGE_REMEDIATION_CONTROLS if c["id"] == mid)
            for row in agg:
                ridge_rem_agg.append({"control_label": label, **row})

    _apply_holm_within_groups(phase_a_agg, ("scope", "stage"))
    ablation_models, multistage_models = select_phase_b_candidates(phase_a_agg)

    # ---- Phase B: Cumulative groups, Leave-one-group-out, Coverage thresholds, Live parity ----
    phase_b_agg: list[dict[str, Any]] = []
    cum_specs = [
        ("F0", ("F0",)),
        ("F0+F1", ("F0", "F1")),
        ("F0..F2", ("F0", "F1", "F2")),
        ("F0..F3", ("F0", "F1", "F2", "F3")),
        ("F0..F4", ("F0", "F1", "F2", "F3", "F4")),
        ("F6 (All F0..F5)", ("F0", "F1", "F2", "F3", "F4", "F5")),
    ]
    logo_specs = [
        (f"F6 - {g}", tuple(x for x in FG.BASE_GROUPS if x != g))
        for g in FG.BASE_GROUPS
    ]

    for mid in ablation_models:
        use_hw_gpu = gpu_avail and mid == "xgboost"
        for exp_kind, spec_list in [("cumulative", cum_specs), ("leave_one_out", logo_specs)]:
            for label, grp_tuple in spec_list:
                safe_lbl = label.replace(" ", "_").replace("+", "plus").replace("(", "").replace(")", "").replace(".", "_")
                df_p, rmeta = evaluate_experiment(
                    run_id=f"phaseB_{mid}_{exp_kind}_{safe_lbl}_s{seed}",
                    phase="phase_b",
                    model_id=mid,
                    splits=splits,
                    bl_lookup=bl_lookup,
                    feature_spec_name=label,
                    candidate_features_fn=lambda st, gt=grp_tuple: FG.group_features(gt, stage=st),
                    min_coverage=0.0,
                    stages=("close",),
                    scopes=("IN_MAIN", "IN_SME"),
                    seed=seed,
                    use_gpu=use_hw_gpu,
                    checkpoint_dir=out_path,
                    resume=resume,
                )
                agg, _ = _summarize_run_df(df_p, rmeta, extra_cols={"ablation_kind": exp_kind}, seed=seed)
                phase_b_agg.extend(agg)

        # Coverage threshold sweep inside training folds (0.10, 0.25, 0.50, 0.75)
        for cov_t in (0.10, 0.25, 0.50, 0.75):
            df_p, rmeta = evaluate_experiment(
                run_id=f"phaseB_{mid}_cov_{int(cov_t * 100)}_s{seed}",
                phase="phase_b",
                model_id=mid,
                splits=splits,
                bl_lookup=bl_lookup,
                feature_spec_name=f"F6_cov>={int(cov_t * 100)}%",
                candidate_features_fn=f6_fn,
                min_coverage=cov_t,
                stages=("close",),
                scopes=("IN_MAIN", "IN_SME"),
                seed=seed,
                use_gpu=use_hw_gpu,
                checkpoint_dir=out_path,
                resume=resume,
            )
            agg, _ = _summarize_run_df(df_p, rmeta, extra_cols={"ablation_kind": "coverage_threshold"}, seed=seed)
            phase_b_agg.extend(agg)

        # Live-inference feature compatibility check
        df_p, rmeta = evaluate_experiment(
            run_id=f"phaseB_{mid}_live_only_s{seed}",
            phase="phase_b",
            model_id=mid,
            splits=splits,
            bl_lookup=bl_lookup,
            feature_spec_name="F6_live_compatible",
            candidate_features_fn=lambda st: FG.live_compatible_features(FG.group_features("F6", stage=st)),
            min_coverage=0.0,
            stages=("close",),
            scopes=("IN_MAIN", "IN_SME"),
            seed=seed,
            use_gpu=use_hw_gpu,
            checkpoint_dir=out_path,
            resume=resume,
        )
        agg, _ = _summarize_run_df(df_p, rmeta, extra_cols={"ablation_kind": "live_compatibility"}, seed=seed)
        phase_b_agg.extend(agg)

    # ---- Phase C: Multi-stage evaluation (pre_open, day1, day2, close + pre_listing reuse) -----
    phase_c_agg: list[dict[str, Any]] = []
    phase_c_yr: list[dict[str, Any]] = []
    for mid in multistage_models:
        use_hw_gpu = gpu_avail and mid == "xgboost"
        df_p, rmeta = evaluate_experiment(
            run_id=f"phaseC_{mid}_allstages_s{seed}",
            phase="phase_c",
            model_id=mid,
            splits=splits,
            bl_lookup=bl_lookup,
            feature_spec_name="F6",
            candidate_features_fn=f6_fn,
            min_coverage=0.0,
            stages=F.STAGES,
            scopes=("IN_MAIN", "IN_SME"),
            seed=seed,
            use_gpu=use_hw_gpu,
            checkpoint_dir=out_path,
            resume=resume,
        )
        agg, yr = _summarize_run_df(df_p, rmeta, seed=seed)
        phase_c_agg.extend(agg)
        phase_c_yr.extend(yr)
    _apply_holm_within_groups(phase_c_agg, ("scope", "stage"))

    # ---- Phase D: Multi-seed stability (seeds 7, 8, 9, 10, 11) for finalists at close ---------
    finalist_models = multistage_models[:2]
    phase_d_runs: list[dict[str, Any]] = []
    for mid in finalist_models:
        use_hw_gpu = gpu_avail and mid == "xgboost"
        for sd in seeds_d:
            df_p, rmeta = evaluate_experiment(
                run_id=f"phaseD_{mid}_close_s{sd}",
                phase="phase_d",
                model_id=mid,
                splits=splits,
                bl_lookup=bl_lookup,
                feature_spec_name="F6",
                candidate_features_fn=f6_fn,
                min_coverage=0.0,
                stages=("close",),
                scopes=("IN_MAIN", "IN_SME"),
                seed=sd,
                use_gpu=use_hw_gpu,
                checkpoint_dir=out_path,
                resume=resume,
            )
            agg, _ = _summarize_run_df(df_p, rmeta, seed=sd)
            phase_d_runs.extend([a for a in agg if a["stage"] == "close"])

    phase_d_summary: list[dict[str, Any]] = []
    if phase_d_runs:
        df_d = pd.DataFrame(phase_d_runs)
        for (scope_name, mid), grp in df_d.groupby(["scope", "model_id"], sort=False):
            phase_d_summary.append({
                "scope": scope_name,
                "stage": "close",
                "model_id": mid,
                "n_seeds": int(len(grp)),
                "mae_mean": float(grp["mae"].mean()),
                "mae_std": float(grp["mae"].std(ddof=1)) if len(grp) > 1 else 0.0,
                "mae_min": float(grp["mae"].min()),
                "mae_max": float(grp["mae"].max()),
                "rmse_mean": float(grp["rmse"].mean()),
                "rel_imp_mean_pct": float(grp["rel_mae_imp_vs_ref_pct"].mean()),
                "runtime_mean_s": float(grp["runtime_seconds"].mean()),
                "peak_memory_mb_max": float(grp["peak_memory_mb"].max()),
            })

    compute_bench = run_compute_microbenchmark(splits, seed=seed, use_gpu=gpu_avail) if include_compute_bench else []

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "task_version": "task07b-v1",
        "git_commit": BL._git_commit(),
        "source_fingerprint": BL._source_fingerprint(),
        "data_hash": splits.base.attrs.get("data_hash", LA.compute_data_hash(splits.base)),
        "audit_policy_version": splits.base.attrs.get("audit_policy_version", LA.AUDIT_POLICY_VERSION),
        "feature_schema_version": registry.FEATURE_SCHEMA_VERSION,
        "feature_group_version": FG.FEATURE_GROUP_SCHEMA_VERSION,
        "seed_primary": seed,
        "seeds_phase_d": list(seeds_d),
        "eval_years": list(years),
        "ablation_models": ablation_models,
        "multistage_models": multistage_models,
        "finalist_models": finalist_models,
        "gpu_detected": gpu_avail,
        "thread_cap": THREAD_CAP,
        "hardware": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "logical_cpus": os.cpu_count(),
        },
        "dependencies": _package_versions(),
        "total_runtime_seconds": round(time.perf_counter() - t_all, 3),
    }

    (out_path / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    (out_path / "splits_manifest.json").write_text(json.dumps(splits.split_manifest, indent=2, default=str), encoding="utf-8")
    summary_payload = {
        "manifest": manifest,
        "baselines_aggregate": bl_res["aggregate_metrics"],
        "unknown_cutoff_metrics": bl_res["unknown_cutoff_metrics"],
        "phase_a_aggregate": phase_a_agg,
        "phase_a_yearly": phase_a_yr,
        "ridge_remediation": ridge_rem_agg,
        "phase_b_ablation": phase_b_agg,
        "phase_c_multistage": phase_c_agg,
        "phase_c_yearly": phase_c_yr,
        "phase_d_runs": phase_d_runs,
        "phase_d_summary": phase_d_summary,
        "compute_benchmark": compute_bench,
    }
    (out_path / "task07b_metrics.json").write_text(json.dumps(summary_payload, indent=2, default=str), encoding="utf-8")
    return summary_payload


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run Task 07B model comparison and feature ablation benchmark.")
    parser.add_argument("--out-dir", type=Path, default=config.CONFIG_DIR / "experiments" / "task07b")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--no-gpu", action="store_true")
    args = parser.parse_args(argv)

    from ipo_radar.model import reports_07b

    res = run_task_07b(
        out_dir=args.out_dir,
        seed=args.seed,
        resume=not args.no_resume,
        use_gpu=False if args.no_gpu else None,
    )
    paths = reports_07b.write_all_reports(res)
    print(f"wrote reports: {[str(p) for p in paths]}")
    print(f"artifacts dir: {args.out_dir}")
    print(f"runtime: {res['manifest']['total_runtime_seconds']:.2f}s")


if __name__ == "__main__":
    main()
