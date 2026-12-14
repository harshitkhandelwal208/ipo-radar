"""Task 08D — Pure prospective evaluation metrics, minimum-sample guards, and uncertainty intervals.

Stays strictly free of database, network, live-state, or alert dependencies so `ipo_radar.model` remains pure.
Does not activate experiments or make model promotion decisions.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from ipo_radar.model import (
    baselines as BL,
    benchmark_07b as B7,
    calibration_07d as K7,
)

MIN_DESCRIPTIVE_SAMPLE = 15
MIN_CAL_SLOPE_SAMPLE = 20
MIN_CI_ROWS = BL.MIN_CI_ROWS
MIN_CI_WEEKS = BL.MIN_CI_WEEKS
MIN_PROTOCOL_SAMPLE = 50
MIN_PROTOCOL_WEEKS = 20
NOMINAL_INTERVAL_COVERAGE_PCT = 80.0
INTERVAL_TARGET_BAND_PCT: tuple[float, float] = (75.0, 85.0)
NOMINAL_ALPHA = K7.NOMINAL_ALPHA
BOOT_RESAMPLES = BL.BOOT_RESAMPLES
BOOT_SEED = BL.DEFAULT_SEED


def sanitize_json_numbers(value: Any) -> Any:
    """Convert non-finite floats and numpy scalars into strict-JSON-safe Python primitives."""
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        fval = float(value)
        return fval if math.isfinite(fval) else None
    if isinstance(value, dict):
        return {k: sanitize_json_numbers(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize_json_numbers(v) for v in value]
    return value


def count_independent_listing_weeks(listing_dates: Sequence[Any]) -> int:
    """Count distinct valid ISO listing weeks `(year, week)` across observations."""
    if not listing_dates:
        return 0
    dates = pd.to_datetime(pd.Series(list(listing_dates)), errors="coerce")
    valid = dates.notna()
    if not valid.any():
        return 0
    iso = dates[valid].dt.isocalendar()
    weeks = (iso["year"].astype(int).astype(str) + "-W" + iso["week"].astype(int).astype(str)).unique()
    return int(len(weeks))


def _round_opt(val: float | None, digits: int = 4) -> float | None:
    if val is None or not math.isfinite(val):
        return None
    return round(float(val), digits)


def _round_ci(ci: tuple[float, float, float] | Sequence[float] | None, digits: int = 4) -> list[float] | None:
    if ci is None:
        return None
    vals = [float(x) for x in ci]
    if not all(math.isfinite(x) for x in vals):
        return None
    return [round(x, digits) for x in vals]


def _bootstrap_mean_ci(
    values: np.ndarray,
    listing_dates: Sequence[Any],
    *,
    seed: int = BOOT_SEED,
    n_boot: int = BOOT_RESAMPLES,
) -> tuple[list[float] | None, list[str]]:
    """Compute mean + 95% listing-week block-bootstrap CI when sample and cluster floors hold."""
    n = int(len(values))
    n_weeks = count_independent_listing_weeks(listing_dates)
    reasons: list[str] = []
    if n < MIN_CI_ROWS:
        reasons.append(f"n_paired={n} < min_ci_rows={MIN_CI_ROWS}")
    if n_weeks < MIN_CI_WEEKS:
        reasons.append(f"n_weeks={n_weeks} < min_ci_weeks={MIN_CI_WEEKS}")
    if reasons:
        return None, reasons
    rng = np.random.default_rng(seed)
    res = BL.listing_week_block_bootstrap_ci(
        values,
        listing_dates,
        rng,
        n_boot=n_boot,
        min_rows=MIN_CI_ROWS,
        min_weeks=MIN_CI_WEEKS,
    )
    return _round_ci(res), ([] if res is not None else ["bootstrap_unavailable"])


def _compute_point_slice(
    y: np.ndarray,
    pred: np.ndarray,
    baseline_pred: np.ndarray,
    listing_dates: Sequence[Any],
    baseline_ids: Sequence[str],
    *,
    seed: int = BOOT_SEED,
    n_boot: int = BOOT_RESAMPLES,
) -> dict[str, Any]:
    """Compute point-prediction metrics and paired baseline differences with minimum-sample guards."""
    ok = np.isfinite(y) & np.isfinite(pred)
    n = int(ok.sum())
    ld_ok = [ld for ld, flag in zip(listing_dates, ok) if flag]
    n_weeks = count_independent_listing_weeks(ld_ok)

    empty_payload: dict[str, Any] = {
        "n": n,
        "n_weeks": n_weeks,
        "sufficient_for_descriptive": False,
        "sufficient_for_ci": False,
        "mae": None,
        "medae": None,
        "rmse": None,
        "signed_bias": None,
        "directional_accuracy_pct": None,
        "directional_accuracy_wilson_95_ci": None,
        "balanced_directional_accuracy_pct": None,
        "mae_ci": None,
        "signed_bias_ci": None,
        "baseline_ids_used": sorted({str(b) for b, flag in zip(baseline_ids, ok) if flag and b}),
        "n_baseline_paired": 0,
        "baseline_mae": None,
        "baseline_medae": None,
        "baseline_rmse": None,
        "paired_mae_diff": None,
        "paired_rel_mae_improvement_pct": None,
        "paired_mae_diff_ci": None,
        "paired_mae_diff_p_value": None,
    }
    if n == 0:
        return {
            "status": "empty",
            "insufficient_reasons": ["no_completed_evaluation_pairs"],
            "ci_insufficient_reasons": ["no_completed_evaluation_pairs"],
            **empty_payload,
        }
    if n < MIN_DESCRIPTIVE_SAMPLE:
        return {
            "status": "insufficient_evidence",
            "insufficient_reasons": [f"n_paired={n} < min_descriptive_sample={MIN_DESCRIPTIVE_SAMPLE}"],
            "ci_insufficient_reasons": [f"n_paired={n} < min_ci_rows={MIN_CI_ROWS}"],
            **empty_payload,
        }

    yt = y[ok]
    yp = pred[ok]
    err = yp - yt
    abs_err = np.abs(err)

    dir_hits = BL.directional_correct(yp, yt)
    k_dir = int(dir_hits.sum())
    dir_pct = float(dir_hits.mean() * 100.0)
    dir_wci = K7.wilson_interval(k_dir, n)
    bal_dir = B7.balanced_directional_accuracy(yp, yt)

    mae_ci, mae_ci_reasons = _bootstrap_mean_ci(abs_err, ld_ok, seed=seed, n_boot=n_boot)
    bias_ci, _ = _bootstrap_mean_ci(err, ld_ok, seed=seed, n_boot=n_boot)

    # Paired comparison against preregistered causal baseline
    bp_ok_arr = baseline_pred[ok]
    has_base = np.isfinite(bp_ok_arr)
    n_base = int(has_base.sum())
    base_ids_used = sorted({str(b) for b, flag in zip(baseline_ids, ok) if flag and b and b != "none"})

    b_mae: float | None = None
    b_medae: float | None = None
    b_rmse: float | None = None
    diff_mean: float | None = None
    rel_imp: float | None = None
    diff_ci: list[float] | None = None
    diff_p: float | None = None
    if n_base >= MIN_DESCRIPTIVE_SAMPLE:
        yt_b = yt[has_base]
        yp_b = yp[has_base]
        bp = bp_ok_arr[has_base]
        ld_b = [ld for ld, flag in zip(ld_ok, has_base) if flag]
        b_err = bp - yt_b
        b_abs = np.abs(b_err)
        p_abs_b = np.abs(yp_b - yt_b)
        b_mae = float(b_abs.mean())
        b_medae = float(np.median(b_abs))
        b_rmse = float(np.sqrt(np.mean(b_err ** 2)))
        diff_arr = p_abs_b - b_abs
        diff_mean = float(diff_arr.mean())
        p_mae_b = float(p_abs_b.mean())
        rel_imp = float(100.0 * (b_mae - p_mae_b) / b_mae) if b_mae > 0.0 else None
        if n_base >= MIN_CI_ROWS and count_independent_listing_weeks(ld_b) >= MIN_CI_WEEKS:
            ci_tup, p_val = B7.bootstrap_diff_and_p(diff_arr, ld_b, seed=seed, n_boot=n_boot)
            diff_ci = _round_ci(ci_tup)
            diff_p = _round_opt(p_val, 6)

    sufficient_ci = mae_ci is not None
    return sanitize_json_numbers({
        "status": "ci_available" if sufficient_ci else "preliminary_descriptive",
        "insufficient_reasons": [],
        "ci_insufficient_reasons": mae_ci_reasons,
        "n": n,
        "n_weeks": n_weeks,
        "sufficient_for_descriptive": True,
        "sufficient_for_ci": sufficient_ci,
        "mae": _round_opt(float(abs_err.mean())),
        "medae": _round_opt(float(np.median(abs_err))),
        "rmse": _round_opt(float(np.sqrt(np.mean(err ** 2)))),
        "signed_bias": _round_opt(float(err.mean())),
        "directional_accuracy_pct": _round_opt(dir_pct, 2),
        "directional_accuracy_wilson_95_ci": list(dir_wci) if dir_wci else None,
        "balanced_directional_accuracy_pct": _round_opt(bal_dir, 2),
        "mae_ci": mae_ci,
        "signed_bias_ci": bias_ci,
        "baseline_ids_used": base_ids_used,
        "n_baseline_paired": n_base,
        "baseline_mae": _round_opt(b_mae),
        "baseline_medae": _round_opt(b_medae),
        "baseline_rmse": _round_opt(b_rmse),
        "paired_mae_diff": _round_opt(diff_mean),
        "paired_rel_mae_improvement_pct": _round_opt(rel_imp, 2),
        "paired_mae_diff_ci": diff_ci,
        "paired_mae_diff_p_value": diff_p,
    })


def evaluate_point_predictions(
    *,
    y: Sequence[float],
    pred: Sequence[float | None],
    baseline_pred: Sequence[float | None],
    listing_dates: Sequence[Any],
    is_direct_ml: Sequence[bool],
    baseline_ids: Sequence[str],
    seed: int = BOOT_SEED,
    n_boot: int = BOOT_RESAMPLES,
) -> dict[str, Any]:
    """Evaluate fallback-inclusive and direct-ML-only point predictions independently."""
    y_arr = np.array([float(v) if v is not None else math.nan for v in y], dtype=float)
    p_arr = np.array([float(v) if v is not None else math.nan for v in pred], dtype=float)
    b_arr = np.array([float(v) if v is not None else math.nan for v in baseline_pred], dtype=float)
    ml_mask = np.array([bool(v) for v in is_direct_ml], dtype=bool)

    fb_incl = _compute_point_slice(
        y_arr, p_arr, b_arr, listing_dates, baseline_ids, seed=seed, n_boot=n_boot,
    )
    ml_only = _compute_point_slice(
        y_arr[ml_mask],
        p_arr[ml_mask],
        b_arr[ml_mask],
        [ld for ld, flag in zip(listing_dates, ml_mask) if flag],
        [bid for bid, flag in zip(baseline_ids, ml_mask) if flag],
        seed=seed,
        n_boot=n_boot,
    )
    return {
        "fallback_inclusive": fb_incl,
        "direct_ml_only": ml_only,
    }


def evaluate_intervals(
    *,
    y: Sequence[float],
    p10: Sequence[float | None],
    p90: Sequence[float | None],
    listing_dates: Sequence[Any],
    interval_methods: Sequence[str],
    comp_p10: Sequence[float | None] | None = None,
    comp_p90: Sequence[float | None] | None = None,
    comparator_status: str | None = None,
    seed: int = BOOT_SEED,
    n_boot: int = BOOT_RESAMPLES,
) -> dict[str, Any]:
    """Evaluate prediction intervals independently using coverage, width, and Winkler interval score."""
    y_arr = np.array([float(v) if v is not None else math.nan for v in y], dtype=float)
    lo_arr = np.array([float(v) if v is not None else math.nan for v in p10], dtype=float)
    hi_arr = np.array([float(v) if v is not None else math.nan for v in p90], dtype=float)
    ok = np.isfinite(y_arr) & np.isfinite(lo_arr) & np.isfinite(hi_arr)
    n = int(ok.sum())
    ld_ok = [ld for ld, flag in zip(listing_dates, ok) if flag]
    n_weeks = count_independent_listing_weeks(ld_ok)
    methods_used = sorted({str(m) for m, flag in zip(interval_methods, ok) if flag and m and m != "unavailable"})

    base_out: dict[str, Any] = {
        "n": n,
        "n_weeks": n_weeks,
        "interval_methods_used": methods_used,
        "sufficient_for_descriptive": False,
        "sufficient_for_ci": False,
        "nominal_coverage_pct": NOMINAL_INTERVAL_COVERAGE_PCT,
        "target_band_pct": list(INTERVAL_TARGET_BAND_PCT),
        "coverage_pct": None,
        "coverage_wilson_95_ci": None,
        "within_target_band_75_85": None,
        "mean_width": None,
        "median_width": None,
        "mean_width_ci": None,
        "mean_interval_score": None,
        "median_interval_score": None,
        "mean_interval_score_ci": None,
        "comparator_status": comparator_status or ("empty" if n == 0 else "insufficient_evidence"),
        "n_comparator_paired": 0,
        "comparator_coverage_pct": None,
        "comparator_mean_width": None,
        "comparator_median_width": None,
        "comparator_mean_interval_score": None,
        "paired_interval_score_diff": None,
        "paired_interval_score_diff_ci": None,
        "paired_interval_score_diff_p_value": None,
    }
    if n == 0:
        return {
            "status": "empty",
            "insufficient_reasons": ["no_completed_interval_pairs"],
            "ci_insufficient_reasons": ["no_completed_interval_pairs"],
            **base_out,
        }
    if n < MIN_DESCRIPTIVE_SAMPLE:
        return {
            "status": "insufficient_evidence",
            "insufficient_reasons": [f"n_interval={n} < min_descriptive_sample={MIN_DESCRIPTIVE_SAMPLE}"],
            "ci_insufficient_reasons": [f"n_interval={n} < min_ci_rows={MIN_CI_ROWS}"],
            **base_out,
        }

    yo = y_arr[ok]
    loo = lo_arr[ok]
    hio = hi_arr[ok]
    covered = (yo >= loo) & (yo <= hio)
    k_cov = int(covered.sum())
    cov_pct = float(covered.mean() * 100.0)
    cov_wci = K7.wilson_interval(k_cov, n)
    widths = np.maximum(0.0, hio - loo)
    scores = K7.winkler_interval_score(yo, loo, hio, alpha=NOMINAL_ALPHA)

    width_ci, ci_reasons = _bootstrap_mean_ci(widths, ld_ok, seed=seed, n_boot=n_boot)
    score_ci, _ = _bootstrap_mean_ci(scores, ld_ok, seed=seed, n_boot=n_boot)

    eff_comp_status = comparator_status or "unavailable_without_baseline_history"
    n_comp = 0
    comp_cov: float | None = None
    comp_mw: float | None = None
    comp_medw: float | None = None
    comp_ms: float | None = None
    diff_is: float | None = None
    diff_is_ci: list[float] | None = None
    diff_is_p: float | None = None

    if comp_p10 is not None and comp_p90 is not None:
        c_lo = np.array([float(v) if v is not None else math.nan for v in comp_p10], dtype=float)[ok]
        c_hi = np.array([float(v) if v is not None else math.nan for v in comp_p90], dtype=float)[ok]
        c_ok = np.isfinite(c_lo) & np.isfinite(c_hi)
        n_comp = int(c_ok.sum())
        if n_comp >= MIN_DESCRIPTIVE_SAMPLE:
            eff_comp_status = comparator_status or "available"
            yc = yo[c_ok]
            cloc = c_lo[c_ok]
            chic = c_hi[c_ok]
            c_cov = (yc >= cloc) & (yc <= chic)
            c_widths = np.maximum(0.0, chic - cloc)
            c_scores = K7.winkler_interval_score(yc, cloc, chic, alpha=NOMINAL_ALPHA)
            comp_cov = float(c_cov.mean() * 100.0)
            comp_mw = float(c_widths.mean())
            comp_medw = float(np.median(c_widths))
            comp_ms = float(c_scores.mean())
            diff_arr = scores[c_ok] - c_scores
            diff_is = float(diff_arr.mean())
            ld_c = [ld for ld, flag in zip(ld_ok, c_ok) if flag]
            if n_comp >= MIN_CI_ROWS and count_independent_listing_weeks(ld_c) >= MIN_CI_WEEKS:
                ci_t, p_v = B7.bootstrap_diff_and_p(diff_arr, ld_c, seed=seed, n_boot=n_boot)
                diff_is_ci = _round_ci(ci_t)
                diff_is_p = _round_opt(p_v, 6)
        elif n_comp > 0:
            eff_comp_status = "insufficient_evidence"

    sufficient_ci = score_ci is not None
    return sanitize_json_numbers({
        "status": "ci_available" if sufficient_ci else "preliminary_descriptive",
        "insufficient_reasons": [],
        "ci_insufficient_reasons": ci_reasons,
        "n": n,
        "n_weeks": n_weeks,
        "interval_methods_used": methods_used,
        "sufficient_for_descriptive": True,
        "sufficient_for_ci": sufficient_ci,
        "nominal_coverage_pct": NOMINAL_INTERVAL_COVERAGE_PCT,
        "target_band_pct": list(INTERVAL_TARGET_BAND_PCT),
        "coverage_pct": _round_opt(cov_pct, 2),
        "coverage_wilson_95_ci": list(cov_wci) if cov_wci else None,
        "within_target_band_75_85": bool(INTERVAL_TARGET_BAND_PCT[0] <= cov_pct <= INTERVAL_TARGET_BAND_PCT[1]),
        "mean_width": _round_opt(float(widths.mean())),
        "median_width": _round_opt(float(np.median(widths))),
        "mean_width_ci": width_ci,
        "mean_interval_score": _round_opt(float(scores.mean())),
        "median_interval_score": _round_opt(float(np.median(scores))),
        "mean_interval_score_ci": score_ci,
        "comparator_status": eff_comp_status,
        "n_comparator_paired": n_comp,
        "comparator_coverage_pct": _round_opt(comp_cov, 2),
        "comparator_mean_width": _round_opt(comp_mw),
        "comparator_median_width": _round_opt(comp_medw),
        "comparator_mean_interval_score": _round_opt(comp_ms),
        "paired_interval_score_diff": _round_opt(diff_is),
        "paired_interval_score_diff_ci": diff_is_ci,
        "paired_interval_score_diff_p_value": diff_is_p,
    })


def evaluate_probabilities(
    *,
    y: Sequence[float],
    p_positive: Sequence[float | None],
    listing_dates: Sequence[Any],
    prob_sources: Sequence[str],
    comp_p_pos: Sequence[float | None] | None = None,
    comparator_status: str | None = None,
    seed: int = BOOT_SEED,
    n_boot: int = BOOT_RESAMPLES,
) -> dict[str, Any]:
    """Evaluate positive-listing probabilities independently using Brier score, log loss, and calibration."""
    y_arr = np.array([float(v) if v is not None else math.nan for v in y], dtype=float)
    p_arr = np.array([float(v) if v is not None else math.nan for v in p_positive], dtype=float)
    ok = np.isfinite(y_arr) & np.isfinite(p_arr) & (p_arr >= 0.0) & (p_arr <= 1.0)
    n = int(ok.sum())
    ld_ok = [ld for ld, flag in zip(listing_dates, ok) if flag]
    n_weeks = count_independent_listing_weeks(ld_ok)
    sources_used = sorted({str(s) for s, flag in zip(prob_sources, ok) if flag and s and s != "unavailable"})
    is_prev_only = bool(sources_used) and sources_used == ["historical_prevalence_only"]

    base_out: dict[str, Any] = {
        "n": n,
        "n_weeks": n_weeks,
        "prob_sources_used": sources_used,
        "sufficient_for_descriptive": False,
        "sufficient_for_ci": False,
        "n_positive": 0,
        "observed_positive_rate_pct": None,
        "observed_positive_rate_wilson_95_ci": None,
        "mean_predicted_prob_pct": None,
        "brier_score": None,
        "brier_score_ci": None,
        "log_loss": None,
        "log_loss_ci": None,
        "roc_auc": None,
        "roc_auc_note": None,
        "ece_10bin": None,
        "calibration_slope": None,
        "calibration_intercept": None,
        "calibration_slope_note": None,
        "reliability_bins": [],
        "comparator_status": comparator_status or ("empty" if n == 0 else "insufficient_evidence"),
        "n_comparator_paired": 0,
        "brier_comparator": None,
        "log_loss_comparator": None,
        "paired_brier_diff": None,
        "paired_brier_diff_ci": None,
        "paired_brier_diff_p_value": None,
        "paired_log_loss_diff": None,
        "paired_log_loss_diff_ci": None,
    }
    if n == 0:
        return {
            "status": "empty",
            "insufficient_reasons": ["no_completed_probability_pairs"],
            "ci_insufficient_reasons": ["no_completed_probability_pairs"],
            **base_out,
        }
    if n < MIN_DESCRIPTIVE_SAMPLE:
        return {
            "status": "insufficient_evidence",
            "insufficient_reasons": [f"n_probability={n} < min_descriptive_sample={MIN_DESCRIPTIVE_SAMPLE}"],
            "ci_insufficient_reasons": [f"n_probability={n} < min_ci_rows={MIN_CI_ROWS}"],
            **base_out,
        }

    yo = y_arr[ok]
    yb = (yo > 0.0).astype(int)
    po = p_arr[ok]
    p_clip = np.clip(po, 1e-15, 1.0 - 1e-15)
    n_pos = int(yb.sum())
    obs_rate = float(yb.mean() * 100.0)
    obs_wci = K7.wilson_interval(n_pos, n)

    brier_arr = (yb.astype(float) - po) ** 2
    ll_arr = -(yb.astype(float) * np.log(p_clip) + (1.0 - yb.astype(float)) * np.log(1.0 - p_clip))
    brier_val = float(brier_score_loss(yb, po))
    ll_val = float(log_loss(yb, p_clip, labels=[0, 1]))

    brier_ci, ci_reasons = _bootstrap_mean_ci(brier_arr, ld_ok, seed=seed, n_boot=n_boot)
    ll_ci, _ = _bootstrap_mean_ci(ll_arr, ld_ok, seed=seed, n_boot=n_boot)

    auc_val: float | None = None
    auc_note: str | None = None
    if len(np.unique(yb)) == 2:
        auc_val = float(roc_auc_score(yb, po))
    else:
        auc_note = "single_class_in_cohort"

    ece_val, rel_bins = K7._ece_and_bins(yb, po)
    slope: float | None = None
    intercept: float | None = None
    slope_note: str | None = None
    if n < MIN_CAL_SLOPE_SAMPLE:
        slope_note = f"n_probability={n} < min_cal_slope_sample={MIN_CAL_SLOPE_SAMPLE}"
    elif len(np.unique(yb)) < 2:
        slope_note = "single_class_in_cohort"
    elif float(np.std(po)) < 1e-6:
        slope_note = "degenerate_constant_probabilities"
    else:
        sl, ic = K7._cal_slope_intercept(yb, po)
        slope = sl if math.isfinite(sl) else None
        intercept = ic if math.isfinite(ic) else None
        if slope is None:
            slope_note = "calibration_fit_unavailable"

    if is_prev_only:
        eff_comp_status = "cell_uses_historical_prevalence_only"
    else:
        eff_comp_status = comparator_status or "unavailable_without_baseline_history"

    n_comp = 0
    brier_comp: float | None = None
    ll_comp: float | None = None
    diff_br: float | None = None
    diff_br_ci: list[float] | None = None
    diff_br_p: float | None = None
    diff_ll: float | None = None
    diff_ll_ci: list[float] | None = None

    if comp_p_pos is not None:
        cp_raw = np.array([float(v) if v is not None else math.nan for v in comp_p_pos], dtype=float)[ok]
        c_ok = np.isfinite(cp_raw) & (cp_raw >= 0.0) & (cp_raw <= 1.0)
        n_comp = int(c_ok.sum())
        if n_comp >= MIN_DESCRIPTIVE_SAMPLE:
            eff_comp_status = comparator_status or ("cell_uses_historical_prevalence_only" if is_prev_only else "available")
            ybc = yb[c_ok]
            cp = cp_raw[c_ok]
            cp_clip = np.clip(cp, 1e-15, 1.0 - 1e-15)
            brier_comp = float(brier_score_loss(ybc, cp))
            ll_comp = float(log_loss(ybc, cp_clip, labels=[0, 1]))
            br_diff_arr = brier_arr[c_ok] - ((ybc.astype(float) - cp) ** 2)
            c_ll_arr = -(ybc.astype(float) * np.log(cp_clip) + (1.0 - ybc.astype(float)) * np.log(1.0 - cp_clip))
            ll_diff_arr = ll_arr[c_ok] - c_ll_arr
            diff_br = float(br_diff_arr.mean())
            diff_ll = float(ll_diff_arr.mean())
            ld_c = [ld for ld, flag in zip(ld_ok, c_ok) if flag]
            if n_comp >= MIN_CI_ROWS and count_independent_listing_weeks(ld_c) >= MIN_CI_WEEKS:
                ci_t, p_v = B7.bootstrap_diff_and_p(br_diff_arr, ld_c, seed=seed, n_boot=n_boot)
                diff_br_ci = _round_ci(ci_t)
                diff_br_p = _round_opt(p_v, 6)
                diff_ll_ci, _ = _bootstrap_mean_ci(ll_diff_arr, ld_c, seed=seed, n_boot=n_boot)
        elif n_comp > 0 and not is_prev_only:
            eff_comp_status = "insufficient_evidence"

    sufficient_ci = brier_ci is not None
    return sanitize_json_numbers({
        "status": "ci_available" if sufficient_ci else "preliminary_descriptive",
        "insufficient_reasons": [],
        "ci_insufficient_reasons": ci_reasons,
        "n": n,
        "n_weeks": n_weeks,
        "prob_sources_used": sources_used,
        "sufficient_for_descriptive": True,
        "sufficient_for_ci": sufficient_ci,
        "n_positive": n_pos,
        "observed_positive_rate_pct": _round_opt(obs_rate, 2),
        "observed_positive_rate_wilson_95_ci": list(obs_wci) if obs_wci else None,
        "mean_predicted_prob_pct": _round_opt(float(po.mean() * 100.0), 2),
        "brier_score": _round_opt(brier_val, 4),
        "brier_score_ci": brier_ci,
        "log_loss": _round_opt(ll_val, 4),
        "log_loss_ci": ll_ci,
        "roc_auc": _round_opt(auc_val, 4),
        "roc_auc_note": auc_note,
        "ece_10bin": _round_opt(ece_val, 4),
        "calibration_slope": slope,
        "calibration_intercept": intercept,
        "calibration_slope_note": slope_note,
        "reliability_bins": rel_bins,
        "comparator_status": eff_comp_status,
        "n_comparator_paired": n_comp,
        "brier_comparator": _round_opt(brier_comp, 4),
        "log_loss_comparator": _round_opt(ll_comp, 4),
        "paired_brier_diff": _round_opt(diff_br, 4),
        "paired_brier_diff_ci": diff_br_ci,
        "paired_brier_diff_p_value": diff_br_p,
        "paired_log_loss_diff": _round_opt(diff_ll, 4),
        "paired_log_loss_diff_ci": diff_ll_ci,
    })


def summarize_sample_maturity(
    *,
    n_completed_pairs: int,
    n_weeks: int,
    min_protocol_sample: int = MIN_PROTOCOL_SAMPLE,
    min_protocol_weeks: int = MIN_PROTOCOL_WEEKS,
    planned_sample_reviews: Sequence[int] = (50, 82, 166),
) -> dict[str, Any]:
    """Summarize prospective sample maturity against protocol checkpoints without making promotion decisions."""
    if n_completed_pairs == 0:
        maturity = "empty"
    elif n_completed_pairs < MIN_DESCRIPTIVE_SAMPLE:
        maturity = "insufficient_evidence"
    elif n_completed_pairs < MIN_CI_ROWS or n_weeks < MIN_CI_WEEKS:
        maturity = "preliminary_descriptive"
    elif n_completed_pairs < min_protocol_sample or n_weeks < min_protocol_weeks:
        maturity = "interim_ci_available"
    elif planned_sample_reviews and n_completed_pairs < max(planned_sample_reviews):
        maturity = "operational_look_reached"
    else:
        maturity = "confirmatory_horizon_reached"

    return {
        "sample_maturity": maturity,
        "completed_evaluation_pairs": int(n_completed_pairs),
        "independent_listing_weeks": int(n_weeks),
        "min_descriptive_sample": MIN_DESCRIPTIVE_SAMPLE,
        "min_ci_sample": MIN_CI_ROWS,
        "min_ci_weeks": MIN_CI_WEEKS,
        "min_protocol_sample": int(min_protocol_sample),
        "min_protocol_weeks": int(min_protocol_weeks),
        "planned_sample_reviews": [int(x) for x in planned_sample_reviews],
        "protocol_operational_sample_met": bool(
            n_completed_pairs >= min_protocol_sample and n_weeks >= min_protocol_weeks
        ),
        "promotion_decision": "none",
    }
