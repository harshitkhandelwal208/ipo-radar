"""Task 07D — Frozen live-compatible candidates, multi-stage OOF evaluation, and ensemble experiments.

Evaluates conservative untuned GBDTs (LightGBM + CatBoost) across all four active stages
(`pre_open`, `day1`, `day2`, `close`, plus explicit `pre_listing` reuse of `close`) using `F6_live_compatible`
features and strict point-in-time expanding folds (`2020–2026` causal OOF stream, scored strictly on `2022–2026`).
Includes controlled `IN_SME` direct-vs-`z_log` target tests, 5-seed SME missing-subscription `B2` fallback,
and predefined / inner-OOF learned ensemble comparisons without launching any Optuna search.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ipo_radar.model import (
    baselines as BL,
    benchmark_07b as B7,
    cutoffs,
    feature_groups as FG,
    features as F,
    walkforward as W,
)

TASK_VERSION_07D = "task07d-v1"
OBJECTIVE_VERSION_07D = "frozen-untuned-pit-v1"
DEFAULT_SEED = 11
SEEDS_5: tuple[int, ...] = (7, 8, 9, 10, 11)
OOF_YEARS: tuple[int, ...] = (2020, 2021, 2022, 2023, 2024, 2025, 2026)
EVAL_YEARS: tuple[int, ...] = (2022, 2023, 2024, 2025, 2026)

PRIMARY_BY_SCOPE: dict[str, tuple[str, str]] = {
    "IN_MAIN": ("lgbm", "catboost"),
    "IN_SME": ("catboost", "lgbm"),
}

MIN_WEIGHT_CAL_ROWS = 40


def live_compatible_fn(stage: str) -> list[str]:
    """Return frozen `F6_live_compatible` features permitted at `stage`."""
    return FG.live_compatible_features(FG.group_features("F6", stage=stage))


def _attach_causal_metadata(
    preds_df: pd.DataFrame,
    splits: W.StrictPitSplits,
    has_sub_map: dict[str, bool],
) -> pd.DataFrame:
    """Attach `fold_cutoff_utc`, `outcome_available_utc`, and `has_any_sub` deterministically."""
    if preds_df.empty:
        return preds_df
    cutoff_map: dict[tuple[str, str, int, str], pd.Timestamp] = {}
    for f in splits.folds:
        fc = pd.Timestamp(f.fold_cutoff_utc)
        for oid in f.te_grp["ipo_id"].astype(str):
            cutoff_map[(f.scope, f.stage, int(f.year), oid)] = fc
    close_map = {k: v for k, v in cutoff_map.items() if k[1] == "close"}

    df = preds_df.copy()
    cut_vals: list[pd.Timestamp] = []
    out_vals: list[pd.Timestamp] = []
    sub_flags: list[bool] = []
    for r in df.itertuples(index=False):
        st_lookup = "close" if str(r.stage) == "pre_listing" else str(r.stage)
        key = (str(r.scope), st_lookup, int(r.year), str(r.ipo_id))
        fc = cutoff_map.get(key) or close_map.get((str(r.scope), "close", int(r.year), str(r.ipo_id)))
        cut_vals.append(fc if fc is not None else pd.NaT)
        oa = cutoffs.listing_outcome_available_utc(r.listing_date)
        out_vals.append(pd.Timestamp(oa) if oa is not None else pd.NaT)
        sub_flags.append(bool(has_sub_map.get(str(r.ipo_id), False)))

    df["fold_cutoff_utc"] = cut_vals
    df["outcome_available_utc"] = out_vals
    df["has_any_sub"] = sub_flags
    return df


def build_has_sub_map(df: pd.DataFrame) -> dict[str, bool]:
    """Map canonical/exact `ipo_id` -> whether ANY subscription column is populated on the raw table."""
    sub_cols = [c for c in (*F.SUB_COLS, *F.SUB_DAY_COLS) if c in df.columns]
    if not sub_cols:
        return {}
    has_sub = df[sub_cols].notna().any(axis=1)
    return {str(oid): bool(flag) for oid, flag in zip(df["ipo_id"].astype(str), has_sub)}


def run_frozen_point_models(
    splits: W.StrictPitSplits,
    bl_lookup: dict[tuple[str, str, int, str, str], float],
    has_sub_map: dict[str, bool],
    *,
    seeds: Sequence[int] = SEEDS_5,
    stages: Sequence[str] = F.STAGES,
    scopes: Sequence[str] = ("IN_MAIN", "IN_SME"),
    checkpoint_dir: Path | None = None,
    resume: bool = True,
    source_fingerprint: str | None = None,
) -> dict[str, Any]:
    """Run all frozen point candidates across `seeds` and `stages`, plus SME `z_log` target controls."""
    src_fp = source_fingerprint or BL._source_fingerprint()["src_tree_sha256"]
    seed_dfs: dict[tuple[str, str, int], pd.DataFrame] = {}
    per_seed_eval_rows: list[dict[str, Any]] = []

    for mid in ("lgbm", "catboost"):
        for sd in seeds:
            df_p, rmeta = B7.evaluate_experiment(
                run_id=f"point_{mid}_live_s{sd}",
                phase="point_models",
                model_id=mid,
                splits=splits,
                bl_lookup=bl_lookup,
                feature_spec_name="F6_live_compatible",
                candidate_features_fn=live_compatible_fn,
                min_coverage=0.0,
                stages=stages,
                scopes=scopes,
                seed=sd,
                use_gpu=False,
                checkpoint_dir=checkpoint_dir,
                resume=resume,
                target_mode="direct",
                task_version=TASK_VERSION_07D,
                objective_version=OBJECTIVE_VERSION_07D,
                source_fingerprint=src_fp,
            )
            df_p = _attach_causal_metadata(df_p, splits, has_sub_map)
            df_eval = df_p[df_p["year"].isin(EVAL_YEARS)].copy()
            agg_rows, _ = B7._summarize_run_df(df_eval, rmeta, extra_cols={"target_mode": "direct"}, seed=sd)
            per_seed_eval_rows.extend(agg_rows)
            for sc in scopes:
                seed_dfs[(sc, mid, int(sd))] = df_p[df_p["scope"] == sc].copy()

    # Controlled IN_SME CatBoost `z_log` target-scale comparison across all 5 seeds at close
    sme_zlog_dfs: dict[int, pd.DataFrame] = {}
    sme_zlog_rows: list[dict[str, Any]] = []
    if "IN_SME" in scopes and "close" in stages:
        for sd in seeds:
            df_z, rmeta_z = B7.evaluate_experiment(
                run_id=f"point_catboost_sme_zlog_s{sd}",
                phase="point_models",
                model_id="catboost",
                splits=splits,
                bl_lookup=bl_lookup,
                feature_spec_name="F6_live_compatible",
                candidate_features_fn=live_compatible_fn,
                min_coverage=0.0,
                stages=("close",),
                scopes=("IN_SME",),
                seed=sd,
                use_gpu=False,
                checkpoint_dir=checkpoint_dir,
                resume=resume,
                target_mode="z_log",
                task_version=TASK_VERSION_07D,
                objective_version=f"{OBJECTIVE_VERSION_07D}-zlog",
                source_fingerprint=src_fp,
            )
            df_z = _attach_causal_metadata(df_z, splits, has_sub_map)
            df_ze = df_z[df_z["year"].isin(EVAL_YEARS)].copy()
            agg_z, _ = B7._summarize_run_df(df_ze, rmeta_z, extra_cols={"target_mode": "z_log"}, seed=sd)
            sme_zlog_rows.extend(agg_z)
            sme_zlog_dfs[int(sd)] = df_z

    return {
        "seed_dfs": seed_dfs,
        "per_seed_eval_rows": per_seed_eval_rows,
        "sme_zlog_dfs": sme_zlog_dfs,
        "sme_zlog_rows": sme_zlog_rows,
    }


def _aggregate_seed_predictions(
    seed_frames: dict[int, pd.DataFrame],
    *,
    stage: str,
    agg: str = "mean",
) -> pd.DataFrame:
    """Align predictions across seeds for `(scope, stage, year, ipo_id)` and compute seed mean & median."""
    ordered = [df[df["stage"] == stage].copy() for _, df in sorted(seed_frames.items())]
    base = ordered[0].sort_values(["scope", "year", "ipo_id"]).reset_index(drop=True)
    key_cols = ["scope", "stage", "reused_from", "year", "partial_year", "ipo_id", "listing_date",
                "y", "b1_pred", "ref_pred", "ref_baseline", "fold_cutoff_utc", "outcome_available_utc", "has_any_sub"]
    mat = np.column_stack([
        d.sort_values(["scope", "year", "ipo_id"])["pred_inclusive"].to_numpy(float)
        for d in ordered
    ])
    raw_mat = np.column_stack([
        d.sort_values(["scope", "year", "ipo_id"])["pred_raw"].to_numpy(float)
        for d in ordered
    ])
    out = base[key_cols].copy()
    raw_ok = np.isfinite(raw_mat).any(axis=1)
    raw_agg = np.full(len(base), math.nan, dtype=float)
    if agg == "median":
        out["pred_inclusive"] = np.nanmedian(mat, axis=1)
        if raw_ok.any():
            raw_agg[raw_ok] = np.nanmedian(raw_mat[raw_ok], axis=1)
    else:
        out["pred_inclusive"] = np.nanmean(mat, axis=1)
        if raw_ok.any():
            raw_agg[raw_ok] = np.nanmean(raw_mat[raw_ok], axis=1)
    out["pred_raw"] = raw_agg
    out["is_direct"] = np.isfinite(out["pred_raw"])
    return out


def _causal_inner_blend_weights(df_pair: pd.DataFrame) -> np.ndarray:
    """Estimate `w in [0, 1]` for `w * p_prim + (1 - w) * p_sec` using strictly prior completed OOF rows."""
    p1 = df_pair["pred_prim"].to_numpy(float)
    p2 = df_pair["pred_sec"].to_numpy(float)
    y = df_pair["y"].to_numpy(float)
    fcuts = pd.to_datetime(df_pair["fold_cutoff_utc"])
    outs = pd.to_datetime(df_pair["outcome_available_utc"])
    grid = np.linspace(0.0, 1.0, 21)

    weights = np.full(len(df_pair), 0.75, dtype=float)
    # Compute weight once per distinct fold_cutoff_utc timestamp strictly from earlier outcomes
    for fc in fcuts.dropna().unique():
        mask_eval = fcuts == fc
        mask_cal = outs.notna() & (outs < fc) & np.isfinite(p1) & np.isfinite(p2) & np.isfinite(y)
        if int(mask_cal.sum()) < MIN_WEIGHT_CAL_ROWS:
            weights[mask_eval] = 0.75
            continue
        c1, c2, cy = p1[mask_cal], p2[mask_cal], y[mask_cal]
        best_w = 0.75
        best_mae = float("inf")
        for w in grid:
            mae = float(np.mean(np.abs(w * c1 + (1.0 - w) * c2 - cy)))
            if mae < best_mae:
                best_mae = mae
                best_w = float(w)
        weights[mask_eval] = best_w
    return weights


def evaluate_ensembles_and_sme_fallback(
    point_res: dict[str, Any],
    *,
    seeds: Sequence[int] = SEEDS_5,
    stages: Sequence[str] = F.STAGES,
    scopes: Sequence[str] = ("IN_MAIN", "IN_SME"),
    eval_years: Sequence[int] = EVAL_YEARS,
    seed_boot: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Evaluate all required ensembles and 5-seed SME missing-subscription B2 fallback policies."""
    seed_dfs = point_res["seed_dfs"]
    sme_zlog_dfs = point_res["sme_zlog_dfs"]
    per_seed_rows = point_res["per_seed_eval_rows"]

    ensemble_rows: list[dict[str, Any]] = []
    ensemble_yearly: list[dict[str, Any]] = []
    ensemble_oof_frames: dict[tuple[str, str], pd.DataFrame] = {}

    for scope in scopes:
        prim_id, sec_id = PRIMARY_BY_SCOPE[scope]
        prim_seeds = {sd: seed_dfs[(scope, prim_id, int(sd))] for sd in seeds}
        sec_seeds = {sd: seed_dfs[(scope, sec_id, int(sd))] for sd in seeds}

        stages_eval = tuple(stages) + (("pre_listing",) if "close" in stages and "pre_listing" not in stages else ())
        for stage in stages_eval:
            # Evaluate on full causal OOF (2020..2026) so inner blend weights only use prior outcomes,
            # then slice strictly to `eval_years` (2022..2026) for reporting.
            p_mean_full = _aggregate_seed_predictions(prim_seeds, stage=stage, agg="mean")
            p_med_full = _aggregate_seed_predictions(prim_seeds, stage=stage, agg="median")
            s_mean_full = _aggregate_seed_predictions(sec_seeds, stage=stage, agg="mean")

            merged = p_mean_full.merge(
                s_mean_full[["scope", "stage", "year", "ipo_id", "pred_inclusive"]].rename(
                    columns={"pred_inclusive": "pred_sec"}
                ),
                on=["scope", "stage", "year", "ipo_id"],
                how="inner",
            ).rename(columns={"pred_inclusive": "pred_prim"})

            w_causal = _causal_inner_blend_weights(merged)
            p_equal = 0.50 * merged["pred_prim"] + 0.50 * merged["pred_sec"]
            p_75_25 = 0.75 * merged["pred_prim"] + 0.25 * merged["pred_sec"]
            p_learned = w_causal * merged["pred_prim"] + (1.0 - w_causal) * merged["pred_sec"]

            # Save aligned primary-mean and 50/50 OOF stream (2020..2026) for downstream calibration
            p_mean_full = p_mean_full.copy()
            p_mean_full["pred_secondary"] = merged["pred_sec"].to_numpy()
            p_mean_full["pred_blend50"] = p_equal.to_numpy()
            ensemble_oof_frames[(scope, stage)] = p_mean_full

            # Compute primary-alone 5-seed std at (scope, stage)
            ps_sub = [
                r["mae"] for r in per_seed_rows
                if r["scope"] == scope and r["model_id"] == prim_id and r["stage"] == stage
            ]
            prim_seed_std = float(np.std(ps_sub, ddof=1)) if len(ps_sub) > 1 else 0.0
            prim_runtime = float(np.mean([
                r["runtime_seconds"] for r in per_seed_rows
                if r["scope"] == scope and r["model_id"] == prim_id and r["stage"] == stage
            ]))
            sec_runtime = float(np.mean([
                r["runtime_seconds"] for r in per_seed_rows
                if r["scope"] == scope and r["model_id"] == sec_id and r["stage"] == stage
            ]))
            max_rss = float(max([
                r["peak_memory_mb"] for r in per_seed_rows
                if r["scope"] == scope and r["stage"] == stage
            ] or [0.0]))

            eval_mask = p_mean_full["year"].isin(eval_years)
            prim_eval_df = p_mean_full.loc[eval_mask].copy()
            prim_eval_err = np.abs(prim_eval_df["pred_inclusive"].to_numpy(float) - prim_eval_df["y"].to_numpy(float))

            variants: list[tuple[str, pd.DataFrame, float, float]] = [
                (f"Primary alone ({prim_id}, 5-seed mean)", p_mean_full, prim_runtime * len(seeds), prim_seed_std),
                (f"Primary seed-median ({prim_id}, 5-seed median)", p_med_full, prim_runtime * len(seeds), prim_seed_std),
                (f"Secondary alone ({sec_id}, 5-seed mean)", s_mean_full, sec_runtime * len(seeds), 0.0),
                (
                    f"Equal 50/50 ({prim_id}+{sec_id})",
                    p_mean_full.assign(pred_inclusive=p_equal.to_numpy(), pred_raw=p_equal.to_numpy()),
                    (prim_runtime + sec_runtime) * len(seeds),
                    0.0,
                ),
                (
                    f"Weighted 75/25 ({prim_id}/{sec_id})",
                    p_mean_full.assign(pred_inclusive=p_75_25.to_numpy(), pred_raw=p_75_25.to_numpy()),
                    (prim_runtime + sec_runtime) * len(seeds),
                    0.0,
                ),
                (
                    f"Causal Inner-OOF Learned Blend ({prim_id}/{sec_id})",
                    p_mean_full.assign(pred_inclusive=p_learned.to_numpy(), pred_raw=p_learned.to_numpy()),
                    (prim_runtime + sec_runtime) * len(seeds),
                    0.0,
                ),
            ]

            for vlabel, vdf_full, est_rt, s_std in variants:
                vdf = vdf_full[vdf_full["year"].isin(eval_years)].copy()
                if vdf.empty:
                    continue
                m = B7.compute_challenger_metrics(vdf, seed=seed_boot)
                verr = np.abs(vdf["pred_inclusive"].to_numpy(float) - vdf["y"].to_numpy(float))
                ci_prim, p_prim = B7.bootstrap_diff_and_p(verr - prim_eval_err, vdf["listing_date"], seed=seed_boot)
                row_out = {
                    "scope": scope,
                    "stage": stage,
                    "ensemble": vlabel,
                    "primary_model": prim_id,
                    "secondary_model": sec_id,
                    "learned_weight_mean": round(float(np.mean(w_causal[merged["year"].isin(eval_years)])), 3)
                    if "Learned" in vlabel else None,
                    "seed_mae_std": round(s_std, 4),
                    "est_runtime_s": round(est_rt, 2),
                    "peak_memory_mb": max_rss,
                    "mae_diff_vs_primary_ci": list(ci_prim) if ci_prim is not None else None,
                    "p_vs_primary": p_prim,
                    **m,
                }
                ensemble_rows.append(row_out)

                if stage == "close":
                    for yr, ygrp in vdf.groupby("year", sort=True):
                        ym = B7.compute_challenger_metrics(ygrp, seed=seed_boot)
                        ensemble_yearly.append({"scope": scope, "stage": stage, "year": int(yr), "ensemble": vlabel, **ym})

    B7._apply_holm_within_groups(ensemble_rows, ("scope", "stage"))

    # ---- 5-Seed SME Missing-Subscription B2 Fallback + Direct vs z_log Target Evaluation ----
    sme_fallback_5seed_rows: list[dict[str, Any]] = []
    if "IN_SME" in scopes and "close" in stages:
        sme_direct_mean = _aggregate_seed_predictions(
            {sd: seed_dfs[("IN_SME", "catboost", int(sd))] for sd in seeds}, stage="close", agg="mean"
        )
        sme_zlog_mean = _aggregate_seed_predictions(sme_zlog_dfs, stage="close", agg="mean")

        sme_eval_direct = sme_direct_mean[sme_direct_mean["year"].isin(eval_years)].copy()
        pure_err = np.abs(sme_eval_direct["pred_inclusive"].to_numpy(float) - sme_eval_direct["y"].to_numpy(float))

        def _make_fb(df_in: pd.DataFrame) -> pd.DataFrame:
            out = df_in.copy()
            out["pred_inclusive"] = np.where(out["has_any_sub"], out["pred_raw"], out["ref_pred"])
            return out

        fb_configs: list[tuple[str, pd.DataFrame]] = [
            ("Direct CatBoost 5-seed mean (no fallback)", sme_eval_direct),
            ("Direct CatBoost 5-seed + B2 sub fallback", _make_fb(sme_eval_direct)),
            ("z_log CatBoost 5-seed mean (no fallback)", sme_zlog_mean[sme_zlog_mean["year"].isin(eval_years)].copy()),
            ("z_log CatBoost 5-seed + B2 sub fallback", _make_fb(sme_zlog_mean[sme_zlog_mean["year"].isin(eval_years)])),
            ("Always B2 rolling-10 baseline", sme_eval_direct.assign(pred_inclusive=sme_eval_direct["ref_pred"])),
        ]
        # Also evaluate per individual seed (7..11) for Direct + B2 fallback to verify seed stability
        seed_fb_maes: list[float] = []
        for sd in seeds:
            d_sd = seed_dfs[("IN_SME", "catboost", int(sd))]
            d_sd = d_sd[(d_sd["stage"] == "close") & d_sd["year"].isin(eval_years)].copy()
            d_sd_fb = _make_fb(d_sd)
            seed_fb_maes.append(float(B7.compute_challenger_metrics(d_sd_fb, seed=int(sd))["mae"]))

        for label, cdf in fb_configs:
            m_all = B7.compute_challenger_metrics(cdf, seed=seed_boot)
            nosub = cdf[~cdf["has_any_sub"]]
            hassub = cdf[cdf["has_any_sub"]]
            m_nosub = B7.compute_challenger_metrics(nosub, seed=seed_boot) if not nosub.empty else {"mae": math.nan}
            m_sub = B7.compute_challenger_metrics(hassub, seed=seed_boot) if not hassub.empty else {"mae": math.nan}
            cerr = np.abs(cdf["pred_inclusive"].to_numpy(float) - cdf["y"].to_numpy(float))
            ci_pure, _ = B7.bootstrap_diff_and_p(cerr - pure_err, cdf["listing_date"], seed=seed_boot)
            direct_ml_share = (
                100.0 if "no fallback" in label
                else (0.0 if "Always B2" in label else float(cdf["has_any_sub"].mean() * 100.0))
            )
            sme_fallback_5seed_rows.append({
                "policy": label,
                "n": m_all["n_eligible"],
                "direct_ml_pct": round(direct_ml_share, 1),
                "fallback_pct": round(100.0 - direct_ml_share, 1),
                "mae": m_all["mae"],
                "rmse": m_all["rmse"],
                "bias": m_all["bias"],
                "mae_diff_vs_b2_ci": m_all["mae_diff_vs_ref_ci"],
                "mae_diff_vs_pure_ml_ci": list(ci_pure) if ci_pure is not None else None,
                "mae_when_sub_present": m_sub.get("mae", math.nan),
                "mae_when_sub_missing": m_nosub.get("mae", math.nan),
                "seed_maes_7_to_11": [round(x, 3) for x in seed_fb_maes] if label == "Direct CatBoost 5-seed + B2 sub fallback" else None,
                "seed_std": round(float(np.std(seed_fb_maes, ddof=1)), 4) if label == "Direct CatBoost 5-seed + B2 sub fallback" else None,
            })

    return {
        "ensemble_rows": ensemble_rows,
        "ensemble_yearly": ensemble_yearly,
        "ensemble_oof_frames": ensemble_oof_frames,
        "sme_fallback_5seed_rows": sme_fallback_5seed_rows,
    }
