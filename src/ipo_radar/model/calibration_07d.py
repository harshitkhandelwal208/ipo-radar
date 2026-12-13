"""Task 07D — Causal quantile regression, conformal interval calibration, and positive-listing probability.

Every learned calibration threshold (split conformal, expanding CQR, rolling CQR, Platt scaling,
isotonic regression) is estimated strictly out-of-fold using ONLY prior observations satisfying
`outcome_available_utc < fold_cutoff_utc`. Nothing touches production weights or outer test labels.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline

from ipo_radar.model import (
    baselines as BL,
    benchmark_07b as B7,
    candidates_07d as C7,
    cutoffs,
    feature_groups as FG,
    features as F,
    fitting,
    walkforward as W,
)

NOMINAL_ALPHA = 0.20  # 80% nominal prediction intervals -> target [75%, 85%]
MIN_CAL_RESID = 30
ROLLING_CAL_WINDOW = 50
MIN_CLF_CAL_POINTS = 30
ECE_BINS = 10


def wilson_interval(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float] | None:
    """95% Wilson score confidence interval (percentage points 0..100) for binary coverage `k/n`."""
    if n <= 0:
        return None
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return round(max(0.0, center - half) * 100.0, 2), round(min(1.0, center + half) * 100.0, 2)


def winkler_interval_score(y: np.ndarray, lo: np.ndarray, hi: np.ndarray, alpha: float = NOMINAL_ALPHA) -> np.ndarray:
    """Proper interval score S_alpha(l, u; y) = (u - l) + (2/alpha)*(l - y)_+ + (2/alpha)*(y - u)_+."""
    width = np.maximum(0.0, hi - lo)
    below = np.maximum(0.0, lo - y)
    above = np.maximum(0.0, y - hi)
    return width + (2.0 / alpha) * (below + above)


def _conformal_q(scores: np.ndarray, alpha: float = NOMINAL_ALPHA) -> float:
    n = len(scores)
    level = min(1.0, (1.0 - alpha) * (1.0 + 1.0 / max(1, n)))
    return float(np.quantile(scores, level, method="higher"))


def _fit_predict_quantiles_fold(
    model_id: str,
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_te: pd.DataFrame,
    active_cols: Sequence[str],
    *,
    seed: int,
) -> np.ndarray:
    """Fit `[q10, q50, q90]` strictly inside training fold and return shape `(n_te, 3)` raw predictions."""
    if model_id == "lgbm":
        import lightgbm as lgb

        Xtr_l = X_tr[list(active_cols)].copy()
        Xte_l = X_te[list(active_cols)].copy()
        cols_out = []
        for alpha in (0.1, 0.5, 0.9):
            kw = B7.estimator_params("lgbm", seed=seed, use_gpu=False, n_train_rows=len(Xtr_l))
            kw["objective"] = "quantile"
            kw["alpha"] = alpha
            m = lgb.LGBMRegressor(**kw).fit(Xtr_l, y_tr)
            cols_out.append(np.asarray(m.predict(Xte_l), dtype=float))
        return np.column_stack(cols_out)

    if model_id == "catboost":
        from catboost import CatBoostRegressor

        Xtr_c = X_tr[list(active_cols)].copy()
        Xte_c = X_te[list(active_cols)].copy()
        cat_cols = [c for c in F.CATEGORICAL if c in Xtr_c.columns]
        for c in cat_cols:
            Xtr_c[c] = Xtr_c[c].astype(object).where(Xtr_c[c].notna(), "__missing__").astype(str)
            Xte_c[c] = Xte_c[c].astype(object).where(Xte_c[c].notna(), "__missing__").astype(str)
        kw = B7.estimator_params("catboost", seed=seed, use_gpu=False)
        kw["loss_function"] = "MultiQuantile:alpha=0.1,0.5,0.9"
        kw["cat_features"] = cat_cols
        m = CatBoostRegressor(**kw).fit(Xtr_c, y_tr)
        return np.asarray(m.predict(Xte_c), dtype=float)

    raise ValueError(f"unsupported quantile model_id {model_id!r}")


def run_quantile_predictions(
    splits: W.StrictPitSplits,
    *,
    seeds: Sequence[int] = C7.SEEDS_5,
    stages: Sequence[str] = F.STAGES,
    scopes: Sequence[str] = ("IN_MAIN", "IN_SME"),
    checkpoint_dir: Path | None = None,
    resume: bool = True,
    source_fingerprint: str | None = None,
) -> dict[tuple[str, str], pd.DataFrame]:
    """Generate 5-seed averaged OOF quantile triplets `(q10, q50, q90)` + empirical quantiles per `(scope, stage)`."""
    src_fp = source_fingerprint or BL._source_fingerprint()["src_tree_sha256"]
    out: dict[tuple[str, str], pd.DataFrame] = {}

    for scope in scopes:
        prim_id, _ = C7.PRIMARY_BY_SCOPE[scope]
        for stage in stages:
            req_feats = C7.live_compatible_fn(stage)
            cfg_payload = {
                "task_version": C7.TASK_VERSION_07D,
                "kind": "quantiles_5seed",
                "scope": scope,
                "stage": stage,
                "model_id": prim_id,
                "seeds": list(seeds),
                "req_feats": req_feats,
                "src_fp": src_fp,
                "data_hash": splits.base.attrs.get("data_hash"),
                "split_fp": B7._config_hash({"split_manifest": splits.split_manifest}),
            }
            cfg_hash = B7._config_hash(cfg_payload)
            pq_path = None
            js_path = None
            if checkpoint_dir is not None:
                cdir = checkpoint_dir / "checkpoints" / "quantiles_07d"
                cdir.mkdir(parents=True, exist_ok=True)
                pq_path = cdir / f"quant_{scope}_{stage}_{prim_id}.parquet"
                js_path = cdir / f"quant_{scope}_{stage}_{prim_id}.meta.json"
                if resume and pq_path.is_file() and js_path.is_file():
                    try:
                        saved = json.loads(js_path.read_text(encoding="utf-8"))
                        if saved.get("config_hash") == cfg_hash:
                            out[(scope, stage)] = pd.read_parquet(pq_path)
                            continue
                    except Exception:
                        pass

            t0 = time.perf_counter()
            frames: list[pd.DataFrame] = []
            for fold in splits.folds:
                if fold.scope != scope or fold.stage != stage:
                    continue
                te = fold.te_grp
                y_tr = fold.tr_stage[F.TARGET_OPEN].to_numpy(float)
                y_te = te[F.TARGET_OPEN].to_numpy(float)
                active_cols = FG.select_fold_features(fold.X_tr, req_feats, min_coverage=0.0)
                hist_q10 = float(np.quantile(y_tr, 0.10)) if len(y_tr) >= 10 else math.nan
                hist_q50 = float(np.quantile(y_tr, 0.50)) if len(y_tr) >= 1 else math.nan
                hist_q90 = float(np.quantile(y_tr, 0.90)) if len(y_tr) >= 10 else math.nan

                acc = np.zeros((len(te), 3), dtype=float)
                ok_seeds = 0
                raw_cross_any = np.zeros(len(te), dtype=bool)
                if len(y_tr) >= B7.MIN_TRAIN_ROWS and active_cols:
                    for sd in seeds:
                        qmat = _fit_predict_quantiles_fold(
                            prim_id, fold.X_tr, y_tr, fold.X_te, active_cols, seed=int(sd)
                        )
                        raw_cross_any |= (qmat[:, 0] > qmat[:, 1]) | (qmat[:, 1] > qmat[:, 2]) | (qmat[:, 0] > qmat[:, 2])
                        acc += qmat
                        ok_seeds += 1
                if ok_seeds > 0:
                    raw_mean = acc / ok_seeds
                    crossed = (raw_mean[:, 0] > raw_mean[:, 1]) | (raw_mean[:, 1] > raw_mean[:, 2]) | (raw_mean[:, 0] > raw_mean[:, 2])
                    sorted_q = np.sort(raw_mean, axis=1)
                else:
                    crossed = np.zeros(len(te), dtype=bool)
                    sorted_q = np.full((len(te), 3), math.nan, dtype=float)

                oa_list = [cutoffs.listing_outcome_available_utc(d) for d in te["listing_date"]]
                frames.append(pd.DataFrame({
                    "scope": scope,
                    "stage": stage,
                    "model_id": prim_id,
                    "year": int(fold.year),
                    "ipo_id": te["ipo_id"].astype(str).to_numpy(),
                    "listing_date": pd.to_datetime(te["listing_date"]).to_numpy(),
                    "fold_cutoff_utc": pd.Timestamp(fold.fold_cutoff_utc),
                    "outcome_available_utc": [pd.Timestamp(x) if x is not None else pd.NaT for x in oa_list],
                    "y": y_te,
                    "q10_raw": sorted_q[:, 0],
                    "q50_raw": sorted_q[:, 1],
                    "q90_raw": sorted_q[:, 2],
                    "crossed_pre_sort": crossed,
                    "crossed_any_seed": raw_cross_any,
                    "hist_q10": hist_q10,
                    "hist_q50": hist_q50,
                    "hist_q90": hist_q90,
                }))

            df_q = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
            if pq_path is not None and js_path is not None:
                df_q.to_parquet(pq_path, index=False)
                js_path.write_text(
                    json.dumps({**cfg_payload, "config_hash": cfg_hash, "runtime_s": round(time.perf_counter() - t0, 3)}, indent=2, default=str),
                    encoding="utf-8",
                )
            out[(scope, stage)] = df_q

    return out


def evaluate_conformal_methods(
    quant_dfs: dict[tuple[str, str], pd.DataFrame],
    *,
    eval_years: Sequence[int] = C7.EVAL_YEARS,
    seed: int = C7.DEFAULT_SEED,
) -> dict[str, Any]:
    """Evaluate raw quantiles, split conformal, expanding CQR, rolling-50 CQR, and historical empirical intervals."""
    summary_rows: list[dict[str, Any]] = []
    period_rows: list[dict[str, Any]] = []
    eval_frames: dict[tuple[str, str], pd.DataFrame] = {}

    for (scope, stage), qdf in quant_dfs.items():
        if qdf.empty:
            continue
        df = qdf.sort_values(["fold_cutoff_utc", "listing_date", "ipo_id"]).reset_index(drop=True)
        y = df["y"].to_numpy(float)
        p10 = df["q10_raw"].to_numpy(float)
        p50 = df["q50_raw"].to_numpy(float)
        p90 = df["q90_raw"].to_numpy(float)
        hq10 = df["hist_q10"].to_numpy(float)
        hq90 = df["hist_q90"].to_numpy(float)
        fcuts = pd.to_datetime(df["fold_cutoff_utc"])
        outs = pd.to_datetime(df["outcome_available_utc"])

        abs_res = np.abs(y - p50)
        cqr_scores = np.maximum(p10 - y, y - p90)

        split_lo = np.full(len(df), math.nan)
        split_hi = np.full(len(df), math.nan)
        exp_cqr_lo = np.full(len(df), math.nan)
        exp_cqr_hi = np.full(len(df), math.nan)
        roll_cqr_lo = np.full(len(df), math.nan)
        roll_cqr_hi = np.full(len(df), math.nan)

        for fc in fcuts.dropna().unique():
            m_ev = fcuts == fc
            m_cal = outs.notna() & (outs < fc) & np.isfinite(p10) & np.isfinite(p50) & np.isfinite(p90) & np.isfinite(y)
            n_cal = int(m_cal.sum())
            if n_cal < MIN_CAL_RESID:
                continue

            # Expanding conformal thresholds
            q_split = _conformal_q(abs_res[m_cal], NOMINAL_ALPHA)
            q_cqr_exp = _conformal_q(cqr_scores[m_cal], NOMINAL_ALPHA)
            split_lo[m_ev] = p50[m_ev] - q_split
            split_hi[m_ev] = p50[m_ev] + q_split
            exp_cqr_lo[m_ev] = np.minimum(p10[m_ev] - q_cqr_exp, p50[m_ev])
            exp_cqr_hi[m_ev] = np.maximum(p90[m_ev] + q_cqr_exp, p50[m_ev])

            # Rolling trailing-W conformal calibration strictly before fold cutoff
            cal_idx = np.flatnonzero(m_cal)
            order = np.argsort(outs.iloc[cal_idx].to_numpy())
            recent_scores = cqr_scores[cal_idx[order[-ROLLING_CAL_WINDOW:]]]
            q_cqr_roll = _conformal_q(recent_scores, NOMINAL_ALPHA)
            roll_cqr_lo[m_ev] = np.minimum(p10[m_ev] - q_cqr_roll, p50[m_ev])
            roll_cqr_hi[m_ev] = np.maximum(p90[m_ev] + q_cqr_roll, p50[m_ev])

        ev_df = df.copy()
        ev_df["split_lo"] = split_lo
        ev_df["split_hi"] = split_hi
        ev_df["exp_cqr_lo"] = exp_cqr_lo
        ev_df["exp_cqr_hi"] = exp_cqr_hi
        ev_df["roll_cqr_lo"] = roll_cqr_lo
        ev_df["roll_cqr_hi"] = roll_cqr_hi
        eval_frames[(scope, stage)] = ev_df[ev_df["year"].isin(eval_years)].copy()

        sub_ev = eval_frames[(scope, stage)]
        if sub_ev.empty:
            continue

        yt = sub_ev["y"].to_numpy(float)
        methods: list[tuple[str, np.ndarray, np.ndarray, np.ndarray | None]] = [
            ("1. Historical empirical [q10, q90]", sub_ev["hist_q10"].to_numpy(float), sub_ev["hist_q90"].to_numpy(float), sub_ev["hist_q50"].to_numpy(float)),
            ("2. Uncalibrated quantile [p10, p90]", sub_ev["q10_raw"].to_numpy(float), sub_ev["q90_raw"].to_numpy(float), sub_ev["q50_raw"].to_numpy(float)),
            ("3. Expanding split conformal", sub_ev["split_lo"].to_numpy(float), sub_ev["split_hi"].to_numpy(float), sub_ev["q50_raw"].to_numpy(float)),
            ("4. Expanding CQR", sub_ev["exp_cqr_lo"].to_numpy(float), sub_ev["exp_cqr_hi"].to_numpy(float), sub_ev["q50_raw"].to_numpy(float)),
            (f"5. Rolling-{ROLLING_CAL_WINDOW} CQR", sub_ev["roll_cqr_lo"].to_numpy(float), sub_ev["roll_cqr_hi"].to_numpy(float), sub_ev["q50_raw"].to_numpy(float)),
        ]

        raw_cross_pct = float(sub_ev["crossed_pre_sort"].mean() * 100.0)
        any_seed_cross_pct = float(sub_ev["crossed_any_seed"].mean() * 100.0)
        pb10 = float(np.mean(np.maximum(0.1 * (yt - sub_ev["q10_raw"].to_numpy(float)), -0.9 * (yt - sub_ev["q10_raw"].to_numpy(float)))))
        pb50 = float(np.mean(np.maximum(0.5 * (yt - sub_ev["q50_raw"].to_numpy(float)), -0.5 * (yt - sub_ev["q50_raw"].to_numpy(float)))))
        pb90 = float(np.mean(np.maximum(0.9 * (yt - sub_ev["q90_raw"].to_numpy(float)), -0.1 * (yt - sub_ev["q90_raw"].to_numpy(float)))))

        for mname, lo_a, hi_a, mid_a in methods:
            ok = np.isfinite(lo_a) & np.isfinite(hi_a) & np.isfinite(yt)
            n_ok = int(ok.sum())
            avail_pct = float(100.0 * n_ok / len(yt))
            if n_ok < 15:
                summary_rows.append({
                    "scope": scope, "stage": stage, "method": mname, "n": len(yt), "n_avail": n_ok,
                    "avail_pct": round(avail_pct, 1), "coverage_pct": math.nan, "cov_ci": None,
                    "within_75_85": False, "mean_width": math.nan, "median_width": math.nan,
                    "interval_score": math.nan, "pinball_p10": pb10, "pinball_p50": pb50, "pinball_p90": pb90,
                    "raw_crossing_pct": round(raw_cross_pct, 2), "any_seed_crossing_pct": round(any_seed_cross_pct, 2),
                    "status": "unavailable",
                })
                continue

            yo, loo, hio = yt[ok], lo_a[ok], hi_a[ok]
            covered = (yo >= loo) & (yo <= hio)
            cov_pct = float(covered.mean() * 100.0)
            wci = wilson_interval(int(covered.sum()), n_ok)
            widths = np.maximum(0.0, hio - loo)
            iscore = float(np.mean(winkler_interval_score(yo, loo, hio, NOMINAL_ALPHA)))
            in_band = 75.0 <= cov_pct <= 85.0
            summary_rows.append({
                "scope": scope, "stage": stage, "method": mname, "n": len(yt), "n_avail": n_ok,
                "avail_pct": round(avail_pct, 1), "coverage_pct": round(cov_pct, 2),
                "cov_ci": list(wci) if wci else None, "within_75_85": bool(in_band and avail_pct >= 90.0),
                "mean_width": round(float(widths.mean()), 2), "median_width": round(float(np.median(widths)), 2),
                "interval_score": round(iscore, 2),
                "pinball_p10": round(pb10, 3), "pinball_p50": round(pb50, 3), "pinball_p90": round(pb90, 3),
                "raw_crossing_pct": round(raw_cross_pct, 2), "any_seed_crossing_pct": round(any_seed_cross_pct, 2),
                "status": "qualified_band" if (in_band and avail_pct >= 90.0) else "outside_target_band",
            })

            # Track recent periods (2024, 2025, 2026) at close stage
            if stage == "close":
                sub_yrs = sub_ev.loc[ok, "year"].to_numpy()
                for yr in sorted({int(x) for x in sub_yrs if int(x) >= 2022}):
                    ym = sub_yrs == yr
                    if int(ym.sum()) < 5:
                        continue
                    yc = covered[ym]
                    yw = widths[ym]
                    ysc = winkler_interval_score(yo[ym], loo[ym], hio[ym], NOMINAL_ALPHA)
                    period_rows.append({
                        "scope": scope, "stage": stage, "year": yr, "method": mname,
                        "n": int(ym.sum()), "coverage_pct": round(float(yc.mean() * 100.0), 1),
                        "mean_width": round(float(yw.mean()), 1), "interval_score": round(float(ysc.mean()), 1),
                    })

    return {"summary_rows": summary_rows, "period_rows": period_rows, "eval_frames": eval_frames}


def _fit_predict_clf_fold(
    clf_id: str,
    X_tr: pd.DataFrame,
    yb_tr: np.ndarray,
    X_te: pd.DataFrame,
    active_cols: Sequence[str],
    *,
    seed: int,
) -> np.ndarray:
    """Fit binary classifier for `P(list_open_gain_pct > 0)` strictly inside training fold."""
    if clf_id == "logistic":
        Xtr_w = FG.apply_linear_stabilization(X_tr, stabilize_deltas=True, stabilize_ratios=True)
        Xte_w = FG.apply_linear_stabilization(X_te, stabilize_deltas=True, stabilize_ratios=True)
        cols = FG.select_fold_features(Xtr_w, active_cols, min_coverage=0.25) or list(active_cols)
        pre, tr_in, te_in, _, _ = B7._prepare_sklearn_inputs(Xtr_w, Xte_w, cols, scaler_kind="robust")
        est = LogisticRegression(C=0.5, max_iter=1000, random_state=seed)
        pipe = Pipeline([("pre", pre), ("est", est)])
        pipe.fit(tr_in, yb_tr)
        return np.asarray(pipe.predict_proba(te_in)[:, 1], dtype=float)

    if clf_id == "lgbm_clf":
        import lightgbm as lgb

        Xtr_l = X_tr[list(active_cols)].copy()
        Xte_l = X_te[list(active_cols)].copy()
        kw = B7.estimator_params("lgbm", seed=seed, use_gpu=False, n_train_rows=len(Xtr_l))
        kw.pop("objective", None)
        kw["objective"] = "binary"
        m = lgb.LGBMClassifier(**kw).fit(Xtr_l, yb_tr)
        return np.asarray(m.predict_proba(Xte_l)[:, 1], dtype=float)

    if clf_id == "catboost_clf":
        from catboost import CatBoostClassifier

        Xtr_c = X_tr[list(active_cols)].copy()
        Xte_c = X_te[list(active_cols)].copy()
        cat_cols = [c for c in F.CATEGORICAL if c in Xtr_c.columns]
        for c in cat_cols:
            Xtr_c[c] = Xtr_c[c].astype(object).where(Xtr_c[c].notna(), "__missing__").astype(str)
            Xte_c[c] = Xte_c[c].astype(object).where(Xte_c[c].notna(), "__missing__").astype(str)
        kw = B7.estimator_params("catboost", seed=seed, use_gpu=False)
        kw["loss_function"] = "Logloss"
        kw["cat_features"] = cat_cols
        m = CatBoostClassifier(**kw).fit(Xtr_c, yb_tr)
        return np.asarray(m.predict_proba(Xte_c)[:, 1], dtype=float)

    raise ValueError(f"unknown clf_id {clf_id!r}")


def _logit(p: np.ndarray) -> np.ndarray:
    pc = np.clip(p, 1e-4, 1.0 - 1e-4)
    return np.log(pc / (1.0 - pc))


def _cal_slope_intercept(yb: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    """Estimate calibration intercept `a` and slope `b` via logistic recalibration `logit(y) ~ a + b*logit(p)`."""
    if len(yb) < 20 or len(np.unique(yb)) < 2 or np.std(p) < 1e-6:
        return math.nan, math.nan
    try:
        lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=500)
        lr.fit(_logit(p).reshape(-1, 1), yb)
        return round(float(lr.coef_[0][0]), 3), round(float(lr.intercept_[0]), 3)
    except Exception:
        return math.nan, math.nan


def _ece_and_bins(yb: np.ndarray, p: np.ndarray, n_bins: int = ECE_BINS) -> tuple[float, list[dict[str, Any]]]:
    """Compute 10-bin Expected Calibration Error and reliability bin statistics."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    ece = 0.0
    rows: list[dict[str, Any]] = []
    n_tot = len(yb)
    for b in range(n_bins):
        m = bins == b
        nb = int(m.sum())
        mp = float(p[m].mean()) if nb > 0 else math.nan
        op = float(yb[m].mean()) if nb > 0 else math.nan
        if nb > 0:
            ece += (nb / max(1, n_tot)) * abs(mp - op)
        rows.append({
            "bin": f"{edges[b]*100:.0f}-{edges[b+1]*100:.0f}%",
            "n": nb,
            "mean_pred_pct": round(mp * 100.0, 2) if nb > 0 else math.nan,
            "obs_pos_pct": round(op * 100.0, 2) if nb > 0 else math.nan,
        })
    return round(ece, 4), rows


def evaluate_probability_models(
    splits: W.StrictPitSplits,
    *,
    seeds: Sequence[int] = C7.SEEDS_5,
    stages: Sequence[str] = F.STAGES,
    scopes: Sequence[str] = ("IN_MAIN", "IN_SME"),
    eval_years: Sequence[int] = C7.EVAL_YEARS,
    checkpoint_dir: Path | None = None,
    resume: bool = True,
    source_fingerprint: str | None = None,
) -> dict[str, Any]:
    """Evaluate Logistic, LightGBM, and CatBoost classifiers with causal uncalibrated/Platt/Isotonic calibration."""
    src_fp = source_fingerprint or BL._source_fingerprint()["src_tree_sha256"]
    prob_summary_rows: list[dict[str, Any]] = []
    reliability_bins_map: dict[str, list[dict[str, Any]]] = {}
    clf_frames: dict[tuple[str, str, str], pd.DataFrame] = {}

    for scope in scopes:
        for stage in stages:
            req_feats = C7.live_compatible_fn(stage)
            for clf_id in ("logistic", "lgbm_clf", "catboost_clf"):
                clf_seeds = (C7.DEFAULT_SEED,) if clf_id == "logistic" else tuple(seeds)
                cfg_payload = {
                    "task_version": C7.TASK_VERSION_07D,
                    "kind": "classifier_07d",
                    "scope": scope,
                    "stage": stage,
                    "clf_id": clf_id,
                    "seeds": list(clf_seeds),
                    "req_feats": req_feats,
                    "src_fp": src_fp,
                    "data_hash": splits.base.attrs.get("data_hash"),
                    "split_fp": B7._config_hash({"split_manifest": splits.split_manifest}),
                }
                cfg_hash = B7._config_hash(cfg_payload)
                pq_path = None
                js_path = None
                df_raw = None
                if checkpoint_dir is not None:
                    cdir = checkpoint_dir / "checkpoints" / "classifiers_07d"
                    cdir.mkdir(parents=True, exist_ok=True)
                    pq_path = cdir / f"clf_{scope}_{stage}_{clf_id}.parquet"
                    js_path = cdir / f"clf_{scope}_{stage}_{clf_id}.meta.json"
                    if resume and pq_path.is_file() and js_path.is_file():
                        try:
                            saved = json.loads(js_path.read_text(encoding="utf-8"))
                            if saved.get("config_hash") == cfg_hash:
                                df_raw = pd.read_parquet(pq_path)
                        except Exception:
                            df_raw = None

                if df_raw is None:
                    parts: list[pd.DataFrame] = []
                    for fold in splits.folds:
                        if fold.scope != scope or fold.stage != stage:
                            continue
                        y_tr = fold.tr_stage[F.TARGET_OPEN].to_numpy(float)
                        yb_tr = (y_tr > 0.0).astype(int)
                        y_te = fold.te_grp[F.TARGET_OPEN].to_numpy(float)
                        yb_te = (y_te > 0.0).astype(int)
                        base_pos = float(yb_tr.mean()) if len(yb_tr) > 0 else 0.5
                        active_cols = FG.select_fold_features(fold.X_tr, req_feats, min_coverage=0.0)

                        if len(y_tr) >= B7.MIN_TRAIN_ROWS and active_cols and len(np.unique(yb_tr)) == 2:
                            acc = np.zeros(len(fold.te_grp), dtype=float)
                            for sd in clf_seeds:
                                acc += _fit_predict_clf_fold(
                                    clf_id, fold.X_tr, yb_tr, fold.X_te, active_cols, seed=int(sd)
                                )
                            p_raw = np.clip(acc / len(clf_seeds), 1e-5, 1.0 - 1e-5)
                        else:
                            p_raw = np.full(len(fold.te_grp), np.clip(base_pos, 1e-5, 1.0 - 1e-5), dtype=float)

                        oa_list = [cutoffs.listing_outcome_available_utc(d) for d in fold.te_grp["listing_date"]]
                        parts.append(pd.DataFrame({
                            "scope": scope, "stage": stage, "clf_id": clf_id, "year": int(fold.year),
                            "ipo_id": fold.te_grp["ipo_id"].astype(str).to_numpy(),
                            "listing_date": pd.to_datetime(fold.te_grp["listing_date"]).to_numpy(),
                            "fold_cutoff_utc": pd.Timestamp(fold.fold_cutoff_utc),
                            "outcome_available_utc": [pd.Timestamp(x) if x is not None else pd.NaT for x in oa_list],
                            "yb": yb_te, "base_pos": np.clip(base_pos, 1e-5, 1.0 - 1e-5), "p_uncal": p_raw,
                        }))
                    df_raw = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
                    if pq_path is not None and js_path is not None:
                        df_raw.to_parquet(pq_path, index=False)
                        js_path.write_text(json.dumps({**cfg_payload, "config_hash": cfg_hash}, indent=2, default=str), encoding="utf-8")

                if df_raw.empty:
                    continue

                # Apply causal Platt scaling & Isotonic calibration strictly using prior outcomes < fold_cutoff_utc
                df_c = df_raw.sort_values(["fold_cutoff_utc", "listing_date", "ipo_id"]).reset_index(drop=True)
                p_u = df_c["p_uncal"].to_numpy(float)
                yb = df_c["yb"].to_numpy(int)
                fcuts = pd.to_datetime(df_c["fold_cutoff_utc"])
                outs = pd.to_datetime(df_c["outcome_available_utc"])

                p_platt = p_u.copy()
                p_iso = p_u.copy()
                for fc in fcuts.dropna().unique():
                    m_ev = fcuts == fc
                    m_cal = outs.notna() & (outs < fc) & np.isfinite(p_u)
                    if int(m_cal.sum()) < MIN_CLF_CAL_POINTS or len(np.unique(yb[m_cal])) < 2:
                        continue
                    try:
                        pl = LogisticRegression(C=1.0, solver="lbfgs", max_iter=500)
                        pl.fit(_logit(p_u[m_cal]).reshape(-1, 1), yb[m_cal])
                        p_platt[m_ev] = np.clip(pl.predict_proba(_logit(p_u[m_ev]).reshape(-1, 1))[:, 1], 1e-5, 1.0 - 1e-5)
                    except Exception:
                        pass
                    try:
                        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
                        iso.fit(p_u[m_cal], yb[m_cal].astype(float))
                        p_iso[m_ev] = np.clip(iso.predict(p_u[m_ev]), 1e-5, 1.0 - 1e-5)
                    except Exception:
                        pass

                df_c["p_platt"] = p_platt
                df_c["p_isotonic"] = p_iso
                ev = df_c[df_c["year"].isin(eval_years)].copy()
                clf_frames[(scope, stage, clf_id)] = ev
                if ev.empty:
                    continue

                ye = ev["yb"].to_numpy(int)
                pb_arr = ev["base_pos"].to_numpy(float)
                brier_base = float(brier_score_loss(ye, pb_arr))
                ll_base = float(log_loss(ye, pb_arr, labels=[0, 1]))

                for cal_name, p_col in [("uncalibrated", "p_uncal"), ("platt_sigmoid", "p_platt"), ("isotonic", "p_isotonic")]:
                    pe = ev[p_col].to_numpy(float)
                    br = float(brier_score_loss(ye, pe))
                    ll = float(log_loss(ye, pe, labels=[0, 1]))
                    auc = float(roc_auc_score(ye, pe)) if len(np.unique(ye)) == 2 else math.nan
                    slope, inter = _cal_slope_intercept(ye, pe)
                    ece, bins_tbl = _ece_and_bins(ye, pe)
                    diff_br = (ye.astype(float) - pe) ** 2 - (ye.astype(float) - pb_arr) ** 2
                    ci_br, p_br = B7.bootstrap_diff_and_p(diff_br, ev["listing_date"], seed=C7.DEFAULT_SEED)
                    prob_summary_rows.append({
                        "scope": scope, "stage": stage, "classifier": clf_id, "calibration": cal_name,
                        "n": int(len(ye)), "pos_rate_pct": round(float(ye.mean() * 100.0), 1),
                        "brier": round(br, 4), "brier_base": round(brier_base, 4),
                        "brier_diff_ci": [round(x, 4) for x in ci_br] if ci_br else None,
                        "p_vs_base": p_br,
                        "log_loss": round(ll, 4), "log_loss_base": round(ll_base, 4),
                        "roc_auc": round(auc, 4) if math.isfinite(auc) else math.nan,
                        "cal_slope": slope, "cal_intercept": inter, "ece_10bin": ece,
                        "beats_prevalence_ci": bool(ci_br is not None and ci_br[2] < 0.0 and br < brier_base),
                    })
                    if stage == "close":
                        reliability_bins_map[f"{scope}:{clf_id}:{cal_name}"] = bins_tbl

    buckets: dict[tuple[str, str], list[int]] = {}
    for idx, r in enumerate(prob_summary_rows):
        buckets.setdefault((r["scope"], r["stage"]), []).append(idx)
    for idxs in buckets.values():
        hp = B7.holm_bonferroni([prob_summary_rows[i]["p_vs_base"] for i in idxs])
        for i, ph in zip(idxs, hp):
            prob_summary_rows[i]["p_holm_vs_base"] = ph
            ci_b = prob_summary_rows[i].get("brier_diff_ci")
            prob_summary_rows[i]["qualifies_holm"] = bool(
                ci_b is not None and ci_b[2] < 0.0 and math.isfinite(ph) and ph < 0.05
            )

    return {
        "prob_summary_rows": prob_summary_rows,
        "reliability_bins": reliability_bins_map,
        "clf_frames": clf_frames,
    }
