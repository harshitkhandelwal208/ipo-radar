"""Task 07A.1 strict point-in-time baseline evaluation and historical regime benchmarking engine.

Evaluates B0..B6 chronologically across listing years 2022-2026 (treating 2026 as partial) separately for
`IN_MAIN` and `IN_SME` (with `POOLED_INDIA` optionally reported as an explicit non-primary challenger).
Every training observation strictly satisfies `training_outcome_available_utc < prediction_cutoff_utc`
via causal per-row lookup and conservative chronological `(cutoff_year, cutoff_month)` fold groups.
Rows with unknown prediction cutoffs are excluded from strict PIT metrics and reported separately.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime, time as dt_time, timedelta, timezone
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ipo_radar import config
from ipo_radar.data import label_audit as LA
from ipo_radar.model import cutoffs, eligibility, features as F, registry, walkforward as W

EVAL_YEARS = (2022, 2023, 2024, 2025, 2026)
PRIMARY_SEGMENTS = ("IN_MAIN", "IN_SME")
BASELINE_IDS = ("B0", "B1", "B2", "B3", "B4", "B5", "B6")
BASELINE_NAMES = {
    "B0": "Zero-return (0.0 pp)",
    "B1": "Expanding segment median",
    "B2": "Rolling median (prev 10)",
    "B3": "Rolling median (prev 20)",
    "B4": "Rolling median (prev 50)",
    "B5": "Expanding segment mean",
    "B6": "Regularized Ridge (alpha=10)",
}
ROLLING_WINDOWS = {"B2": 10, "B3": 20, "B4": 50}
RIDGE_ALPHA = 10.0
MIN_RIDGE_ROWS = 30
MIN_CI_ROWS = 30
MIN_CI_WEEKS = 10
BOOT_RESAMPLES = 2000
DEFAULT_SEED = 11

# Superseded Task 07A snapshot (commit 5ee4fa1ab4e7, 2026-12-12T15:38:47Z) preserved as historical audit evidence.
TASK07A_SUPERSEDED_REF: dict[str, Any] = {
    "generated_at_utc": "2026-12-12T15:38:47Z",
    "runtime_seconds": 14.938,
    "scopes": {
        ("IN_MAIN", "pre_open"): {"n": 341, "winner": "B2", "winner_mae": 20.23, "b1_mae": 20.51, "b6_mae": 23.17, "b6_rmse": 31.34, "b1_cov80": 78.9},
        ("IN_MAIN", "day1"): {"n": 341, "winner": "B4", "winner_mae": 20.34, "b1_mae": 20.51, "b6_mae": 21.63, "b6_rmse": 29.88, "b1_cov80": 78.9},
        ("IN_MAIN", "day2"): {"n": 341, "winner": "B4", "winner_mae": 20.25, "b1_mae": 20.51, "b6_mae": 24.53, "b6_rmse": 42.93, "b1_cov80": 78.9},
        ("IN_MAIN", "close"): {"n": 341, "winner": "B4", "winner_mae": 20.26, "b1_mae": 20.51, "b6_mae": 22.91, "b6_rmse": 61.62, "b1_cov80": 78.9},
        ("IN_SME", "pre_open"): {"n": 890, "winner": "B2", "winner_mae": 34.59, "b1_mae": 36.47, "b6_mae": 35.76, "b6_rmse": 54.53, "b1_cov80": 55.3},
        ("IN_SME", "day1"): {"n": 890, "winner": "B2", "winner_mae": 34.60, "b1_mae": 36.47, "b6_mae": 46.48, "b6_rmse": 224.03, "b1_cov80": 55.3},
        ("IN_SME", "day2"): {"n": 890, "winner": "B2", "winner_mae": 34.39, "b1_mae": 36.47, "b6_mae": 49.29, "b6_rmse": 124.01, "b1_cov80": 55.3},
        ("IN_SME", "close"): {"n": 890, "winner": "B2", "winner_mae": 34.03, "b1_mae": 36.47, "b6_mae": 56.34, "b6_rmse": 179.43, "b1_cov80": 55.3},
    },
}


def _git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=config.ROOT,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        return out.stdout.strip() if out.returncode == 0 else "unknown"
    except Exception:
        return "unknown"


def _source_fingerprint() -> dict[str, Any]:
    """Compute working-tree SHA-256 over Python source modules alongside git dirty status."""
    src_root = config.ROOT / "src" / "ipo_radar"
    h = hashlib.sha256()
    files = sorted(src_root.rglob("*.py")) if src_root.exists() else []
    for p in files:
        h.update(p.relative_to(config.ROOT).as_posix().encode("utf-8"))
        h.update(b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")
    dirty_count = 0
    try:
        st = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=config.ROOT,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if st.returncode == 0:
            dirty_count = sum(1 for ln in st.stdout.splitlines() if ln.strip())
    except Exception:
        pass
    return {
        "src_tree_sha256": h.hexdigest()[:16],
        "src_file_count": len(files),
        "git_dirty": bool(dirty_count),
        "dirty_paths_count": dirty_count,
    }


def _package_versions() -> dict[str, str]:
    out = {"python": sys.version.split()[0]}
    for pkg in ("numpy", "pandas", "scikit-learn", "pyarrow", "lightgbm", "joblib"):
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            out[pkg] = "not_installed"
    return out


def _table(headers: list[str], rows: list[list[object]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def _fmt(x: object, nd: int = 2, sign: bool = False) -> str:
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "n/a"
    return f"{float(x):+.{nd}f}" if sign else f"{float(x):.{nd}f}"


def _fmt_ci(ci: tuple[float, float, float] | None) -> str:
    if ci is None:
        return "insufficient sample/weeks"
    return f"{ci[0]:+.2f} [{ci[1]:+.2f}, {ci[2]:+.2f}]"


def directional_correct(pred: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Strict directional match indicator.

    Exact-zero predictions (`pred == 0`) match ONLY when `y == 0`; non-zero predictions match when
    `sign(pred) == sign(y)`. Returns float array of `{0.0, 1.0}`.
    """
    p = np.asarray(pred, dtype=float)
    yt = np.asarray(y, dtype=float)
    pos_hit = (p > 0.0) & (yt > 0.0)
    neg_hit = (p < 0.0) & (yt < 0.0)
    zero_hit = (p == 0.0) & (yt == 0.0)
    return (pos_hit | neg_hit | zero_hit).astype(float)


def listing_week_block_bootstrap_ci(
    diff: np.ndarray,
    listing_dates: Sequence[Any],
    rng: np.random.Generator,
    *,
    n_boot: int = BOOT_RESAMPLES,
    min_rows: int = MIN_CI_ROWS,
    min_weeks: int = MIN_CI_WEEKS,
) -> tuple[float, float, float] | None:
    """Paired mean difference with 95% block-bootstrap CI clustered by listing ISO week `(year, week)`."""
    d = np.asarray(diff, dtype=float)
    valid = np.isfinite(d)
    if valid.sum() < min_rows:
        return None
    dates = pd.to_datetime(pd.Series(listing_dates), errors="coerce")
    valid = valid & dates.notna().to_numpy()
    if valid.sum() < min_rows:
        return None
    d = d[valid]
    iso = dates[valid].dt.isocalendar()
    weeks = (iso["year"].astype(int).astype(str) + "-W" + iso["week"].astype(int).astype(str)).to_numpy()
    uniq_weeks, inv = np.unique(weeks, return_inverse=True)
    n_weeks = len(uniq_weeks)
    if n_weeks < min_weeks:
        return None

    w_sums = np.bincount(inv, weights=d, minlength=n_weeks).astype(float)
    w_counts = np.bincount(inv, minlength=n_weeks).astype(float)

    sample_idx = rng.integers(0, n_weeks, size=(n_boot, n_weeks))
    boot_sums = w_sums[sample_idx].sum(axis=1)
    boot_cnts = w_counts[sample_idx].sum(axis=1)
    boot_means = boot_sums / np.maximum(boot_cnts, 1.0)
    lo, hi = np.quantile(boot_means, [0.025, 0.975])
    return float(d.mean()), float(lo), float(hi)


def compute_metrics(
    y: np.ndarray,
    pred: np.ndarray,
    *,
    p10: np.ndarray | None = None,
    p90: np.ndarray | None = None,
    b1_pred: np.ndarray | None = None,
    listing_dates: Sequence[Any] | None = None,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Compute full Task 07A metric suite for a slice of paired predictions."""
    yt = np.asarray(y, dtype=float)
    yp = np.asarray(pred, dtype=float)
    ok = np.isfinite(yt) & np.isfinite(yp)
    n = int(ok.sum())
    if n == 0:
        return {"n": 0}
    yt = yt[ok]
    yp = yp[ok]
    err = yp - yt
    abs_err = np.abs(err)
    pcts = np.percentile(abs_err, [25, 50, 75, 90, 95])
    top10_thresh = float(np.quantile(abs_err, 0.90))
    worst_dec = float(abs_err[abs_err >= top10_thresh].mean())

    cov80 = math.nan
    if p10 is not None and p90 is not None:
        lo = np.asarray(p10, dtype=float)[ok]
        hi = np.asarray(p90, dtype=float)[ok]
        both = np.isfinite(lo) & np.isfinite(hi)
        if both.any():
            cov80 = float(((yt[both] >= lo[both]) & (yt[both] <= hi[both])).mean() * 100.0)

    diff_b1_ci = None
    mae_diff_b1 = math.nan
    if b1_pred is not None:
        b1 = np.asarray(b1_pred, dtype=float)[ok]
        b1_ok = np.isfinite(b1)
        if b1_ok.any():
            diff = abs_err[b1_ok] - np.abs(b1[b1_ok] - yt[b1_ok])
            mae_diff_b1 = float(diff.mean())
            if listing_dates is not None:
                ld_sub = pd.Series(list(listing_dates)).iloc[np.flatnonzero(ok)][b1_ok]
                diff_b1_ci = listing_week_block_bootstrap_ci(diff, ld_sub, np.random.default_rng(seed))

    return {
        "n": n,
        "mae": float(abs_err.mean()),
        "medae": float(np.median(abs_err)),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "mean_signed_error": float(err.mean()),
        "directional_accuracy": float(directional_correct(yp, yt).mean() * 100.0),
        "coverage_80": cov80,
        "err_p25": float(pcts[0]),
        "err_p50": float(pcts[1]),
        "err_p75": float(pcts[2]),
        "err_p90": float(pcts[3]),
        "err_p95": float(pcts[4]),
        "worst_decile_mae": worst_dec,
        "mae_diff_vs_b1": mae_diff_b1,
        "mae_diff_vs_b1_ci": list(diff_b1_ci) if diff_b1_ci is not None else None,
    }


_UTC_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


def _utc_us(dt: datetime) -> int:
    """Exact integer microseconds since Unix epoch for strict `<` timestamp comparisons."""
    return (cutoffs.normalize_utc(dt) - _UTC_EPOCH) // timedelta(microseconds=1)


@dataclass(frozen=True)
class CausalBaselineResolution:
    """Point-in-time historical baseline resolution with reproducibility hash and private provenance."""

    baseline_id: str                       # "B1" | "B2" | "B1_fallback_from_B2" | "unavailable"
    requested_baseline_id: str
    segment: str
    value: float | None
    q10: float | None
    q90: float | None
    pos_rate: float | None
    n_segment_eligible: int
    n_window_used: int
    cutoff_utc: str | None
    history_hash: str
    contributing_ipo_ids: tuple[str, ...]
    contributing_outcome_utcs: tuple[str, ...]
    excluded_reasons: dict[str, int]
    fallback_reason: str | None = None
    outcome_event_ids: tuple[tuple[str, str], ...] = ()


def valid_label_audit_mask(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return `(valid_mask, is_disputed_or_unverified_mask)` excluding disputed/unverified audit statuses."""
    return LA.valid_open_label_mask(df)


def _filter_causal_outcome_rows(history_pool: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Filter history rows to valid non-disputed outcomes with known availability timestamps."""
    counts = {"disputed_or_unverified": 0, "missing_outcome_or_date": 0}
    if history_pool.empty:
        return history_pool.copy(), counts

    h = history_pool.copy()
    valid_audit, bad_audit = valid_label_audit_mask(h)
    counts["disputed_or_unverified"] = int(bad_audit.sum())

    y_num = pd.to_numeric(h[F.TARGET_OPEN], errors="coerce").to_numpy(dtype=float)
    y_ok = np.isfinite(y_num)
    list_utcs = W.outcome_timestamps_utc(h)
    date_ok = np.array([ts is not None for ts in list_utcs], dtype=bool)
    counts["missing_outcome_or_date"] = int((valid_audit & (~y_ok | ~date_ok)).sum())

    keep = valid_audit & y_ok & date_ok
    out = h.loc[keep].copy()
    out["_cid"] = [F.canonical_ipo_id(x) for x in out["ipo_id"]]
    out["_y"] = y_num[keep]
    out["_list_utc"] = [ts for ts, flag in zip(list_utcs, keep) if flag]
    return out, counts


def _prepare_causal_history(history_pool: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sort verified completed history outcomes by `listing_outcome_available_utc` with canonical-ID deduplication."""
    if history_pool.empty:
        return np.array([], dtype=np.int64), np.array([], dtype=float), np.array([], dtype=object)
    h, _ = _filter_causal_outcome_rows(history_pool)
    if h.empty:
        return np.array([], dtype=np.int64), np.array([], dtype=float), np.array([], dtype=object)
    h = h.sort_values(["_list_utc", "_cid"]).drop_duplicates(subset=["_cid"], keep="first")
    ts_us = np.array([_utc_us(dt) for dt in h["_list_utc"]], dtype=np.int64)
    ys = h["_y"].to_numpy(dtype=float)
    cids = h["_cid"].to_numpy(dtype=object)
    return ts_us, ys, cids


def resolve_causal_baseline(
    history: pd.DataFrame | None,
    *,
    segment: str,
    prediction_cutoff_utc: datetime | str | None,
    current_ipo_id: object = "",
    baseline_id: str = "B2",
    window: int | None = None,
) -> CausalBaselineResolution:
    """Shared strict point-in-time resolver for `B1` (expanding median) and `B2` (rolling-10 median).

    Guarantees `outcome_available_utc < prediction_cutoff_utc`, same-segment isolation, disputed/unverified
    label exclusion, canonical duplicate removal, current-IPO exclusion, private provenance recording, and
    reproducible history hashing.
    """
    req_bid = str(baseline_id)
    win = int(window if window is not None else ROLLING_WINDOWS.get(req_bid, 10))
    empty_excl = {
        "wrong_segment": 0,
        "disputed_or_unverified": 0,
        "missing_outcome_or_date": 0,
        "duplicate": 0,
        "current_ipo": 0,
        "future_or_equal": 0,
    }
    if prediction_cutoff_utc is None:
        return CausalBaselineResolution(
            baseline_id="unavailable", requested_baseline_id=req_bid, segment=segment,
            value=None, q10=None, q90=None, pos_rate=None,
            n_segment_eligible=0, n_window_used=0, cutoff_utc=None,
            history_hash=hashlib.sha256(b"missing_cutoff").hexdigest()[:16],
            contributing_ipo_ids=(), contributing_outcome_utcs=(),
            excluded_reasons=empty_excl, fallback_reason="missing_prediction_cutoff",
        )

    cutoff_dt = cutoffs.normalize_utc(prediction_cutoff_utc)
    cutoff_iso = cutoff_dt.isoformat()
    cutoff_us = _utc_us(cutoff_dt)

    req_cols = {"ipo_id", "market", "listing_date", F.TARGET_OPEN}
    if history is None or history.empty or not req_cols.issubset(set(history.columns)):
        return CausalBaselineResolution(
            baseline_id="unavailable", requested_baseline_id=req_bid, segment=segment,
            value=None, q10=None, q90=None, pos_rate=None,
            n_segment_eligible=0, n_window_used=0, cutoff_utc=cutoff_iso,
            history_hash=hashlib.sha256(b"empty_history").hexdigest()[:16],
            contributing_ipo_ids=(), contributing_outcome_utcs=(),
            excluded_reasons=empty_excl, fallback_reason="missing_or_invalid_historical_context",
        )

    excl = dict(empty_excl)
    seg_mask = history["market"].astype(str) == str(segment)
    excl["wrong_segment"] = int((~seg_mask).sum())
    seg_df = history.loc[seg_mask]

    filtered, filt_counts = _filter_causal_outcome_rows(seg_df)
    excl["disputed_or_unverified"] = filt_counts["disputed_or_unverified"]
    excl["missing_outcome_or_date"] = filt_counts["missing_outcome_or_date"]

    if not filtered.empty:
        filtered = filtered.sort_values(["_list_utc", "_cid"])
        before_dup = len(filtered)
        filtered = filtered.drop_duplicates(subset=["_cid"], keep="first")
        excl["duplicate"] = before_dup - len(filtered)

    cur_cid = F.canonical_ipo_id(current_ipo_id)
    eligible: list[tuple[datetime, str, float]] = []
    for cid_raw, ts_raw, y_raw in zip(
        filtered["_cid"].tolist(),
        filtered["_list_utc"].tolist(),
        filtered["_y"].tolist(),
    ):
        cid = str(cid_raw)
        if cur_cid and cid == cur_cid:
            excl["current_ipo"] += 1
            continue
        ts_dt = cutoffs.normalize_utc(ts_raw)
        if _utc_us(ts_dt) >= cutoff_us:
            excl["future_or_equal"] += 1
            continue
        eligible.append((ts_dt, cid, float(y_raw)))

    # Include immutable revision IDs while preserving historical-only fingerprints.
    revisions = {}
    if "_outcome_id" in filtered:
        revisions = {str(cid): str(event) for cid, event in
                     zip(filtered["_cid"], filtered["_outcome_id"]) if pd.notna(event)}
    hist_payload = json.dumps(
        [(cid, ts.isoformat(), round(val, 8), *([revisions[cid]] if cid in revisions else []))
         for ts, cid, val in eligible],
        separators=(",", ":"),
    ).encode("utf-8")
    history_hash = hashlib.sha256(hist_payload).hexdigest()[:16]

    n_elig = len(eligible)
    if n_elig == 0:
        return CausalBaselineResolution(
            baseline_id="unavailable", requested_baseline_id=req_bid, segment=segment,
            value=None, q10=None, q90=None, pos_rate=None,
            n_segment_eligible=0, n_window_used=0, cutoff_utc=cutoff_iso,
            history_hash=history_hash,
            contributing_ipo_ids=(), contributing_outcome_utcs=(),
            excluded_reasons=excl, fallback_reason="insufficient_historical_baseline_observations",
        )

    all_y = np.array([val for _, _, val in eligible], dtype=float)
    pos_rate = float(np.mean(all_y > 0.0))

    fb_reason: str | None = None
    if req_bid == "B1":
        selected = eligible
        used_bid = "B1"
    elif req_bid in ROLLING_WINDOWS or req_bid == "B2":
        if n_elig >= win:
            selected = eligible[-win:]
            used_bid = req_bid
        else:
            selected = eligible
            used_bid = "B1_fallback_from_B2" if req_bid == "B2" else f"B1_fallback_from_{req_bid}"
            fb_reason = f"insufficient_{req_bid.lower()}_history_fallback_to_b1"
    else:
        raise ValueError(f"unsupported baseline_id {baseline_id!r}")

    sel_y = np.array([val for _, _, val in selected], dtype=float)
    return CausalBaselineResolution(
        baseline_id=used_bid,
        requested_baseline_id=req_bid,
        segment=segment,
        value=float(np.median(sel_y)),
        q10=float(np.quantile(sel_y, 0.10)),
        q90=float(np.quantile(sel_y, 0.90)),
        pos_rate=pos_rate,
        n_segment_eligible=n_elig,
        n_window_used=len(selected),
        cutoff_utc=cutoff_iso,
        history_hash=history_hash,
        contributing_ipo_ids=tuple(cid for _, cid, _ in selected),
        outcome_event_ids=tuple((cid, revisions[cid]) for _, cid, _ in selected if cid in revisions),
        contributing_outcome_utcs=tuple(ts.isoformat() for ts, _, _ in selected),
        excluded_reasons=excl,
        fallback_reason=fb_reason,
    )


def _expanding_causal_predictions(
    te_rows: pd.DataFrame,
    history_pool: pd.DataFrame,
    stage: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    """Causal expanding median/mean/intervals using strictly `outcome_available_utc < cutoff_utc`."""
    n = len(te_rows)
    meds = np.zeros(n, dtype=float)
    means = np.zeros(n, dtype=float)
    q10s = np.full(n, math.nan, dtype=float)
    q90s = np.full(n, math.nan, dtype=float)
    counts = {"used_expanding": 0, "fallback_missing_cutoff": 0, "fallback_insufficient_history": 0}

    ts_us, ys, cids = _prepare_causal_history(history_pool)
    if len(ts_us) == 0:
        counts["fallback_insufficient_history"] = n
        return meds, q10s, q90s, means, counts

    for i, row in enumerate(te_rows.itertuples(index=False)):
        cid = F.canonical_ipo_id(getattr(row, "ipo_id", ""))
        pts = cutoffs.compute_issue_cutoffs(
            getattr(row, "open_date", None),
            getattr(row, "close_date", None),
            getattr(row, "listing_date", None),
        )
        cpt = pts[stage].cutoff_utc
        if cpt is None:
            counts["fallback_missing_cutoff"] += 1
            continue
        cutoff_us = _utc_us(cpt)
        end = int(np.searchsorted(ts_us, cutoff_us, side="left"))
        if end < 1:
            counts["fallback_insufficient_history"] += 1
            continue
        if cid:
            prior_mask = cids[:end] != cid
            arr = ys[:end][prior_mask]
        else:
            arr = ys[:end]
        if len(arr) == 0:
            counts["fallback_insufficient_history"] += 1
            continue
        meds[i] = float(np.median(arr))
        means[i] = float(np.mean(arr))
        q10s[i] = float(np.quantile(arr, 0.10))
        q90s[i] = float(np.quantile(arr, 0.90))
        counts["used_expanding"] += 1
    return meds, q10s, q90s, means, counts


def _rolling_predictions(
    te_rows: pd.DataFrame,
    history_pool: pd.DataFrame,
    stage: str,
    window: int,
    fallback_pred: float | np.ndarray,
    fallback_q10: float | np.ndarray,
    fallback_q90: float | np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    """Causal rolling median of previous `window` completed same-segment IPOs strictly before cutoff."""
    n = len(te_rows)
    preds = np.broadcast_to(np.asarray(fallback_pred, dtype=float), (n,)).copy()
    q10s = np.broadcast_to(np.asarray(fallback_q10, dtype=float), (n,)).copy()
    q90s = np.broadcast_to(np.asarray(fallback_q90, dtype=float), (n,)).copy()
    counts = {"used_rolling": 0, "fallback_missing_cutoff": 0, "fallback_insufficient_history": 0}

    ts_us, ys, cids = _prepare_causal_history(history_pool)
    if len(ts_us) == 0:
        counts["fallback_insufficient_history"] = n
        return preds, q10s, q90s, counts

    for i, row in enumerate(te_rows.itertuples(index=False)):
        cid = F.canonical_ipo_id(getattr(row, "ipo_id", ""))
        pts = cutoffs.compute_issue_cutoffs(
            getattr(row, "open_date", None),
            getattr(row, "close_date", None),
            getattr(row, "listing_date", None),
        )
        cpt = pts[stage].cutoff_utc
        if cpt is None:
            counts["fallback_missing_cutoff"] += 1
            continue
        cutoff_us = _utc_us(cpt)
        end = int(np.searchsorted(ts_us, cutoff_us, side="left"))
        if end < window:
            counts["fallback_insufficient_history"] += 1
            continue
        vals: list[float] = []
        for j in range(end - 1, -1, -1):
            if cid and cids[j] == cid:
                continue
            vals.append(ys[j])
            if len(vals) >= window:
                break
        if len(vals) < window:
            counts["fallback_insufficient_history"] += 1
            continue
        arr = np.array(vals, dtype=float)
        preds[i] = float(np.median(arr))
        q10s[i] = float(np.quantile(arr, 0.10))
        q90s[i] = float(np.quantile(arr, 0.90))
        counts["used_rolling"] += 1
    return preds, q10s, q90s, counts


def _fit_predict_ridge(
    tr_rows: pd.DataFrame,
    te_rows: pd.DataFrame,
    stage: str,
    vocab: F.Vocab,
    fallback_pred: float | np.ndarray,
    fallback_q10: float | np.ndarray,
    fallback_q90: float | np.ndarray,
    *,
    X_tr_pre: pd.DataFrame | None = None,
    X_te_pre: pd.DataFrame | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    """Regularized Ridge baseline fitted strictly on training-fold features and targets."""
    n = len(te_rows)
    preds = np.broadcast_to(np.asarray(fallback_pred, dtype=float), (n,)).copy()
    q10s = np.broadcast_to(np.asarray(fallback_q10, dtype=float), (n,)).copy()
    q90s = np.broadcast_to(np.asarray(fallback_q90, dtype=float), (n,)).copy()
    info = {"used_ridge": 0, "fallback_insufficient_history": 0, "active_numeric_cols": 0}

    tr_open = tr_rows[tr_rows[F.TARGET_OPEN].notna()].copy()
    if len(tr_open) < MIN_RIDGE_ROWS or te_rows.empty:
        info["fallback_insufficient_history"] = n
        return preds, q10s, q90s, info

    X_tr = X_tr_pre if X_tr_pre is not None else F.design(tr_open, stage, vocab)
    X_te = X_te_pre if X_te_pre is not None else F.design(te_rows, stage, vocab)
    y_tr = tr_open[F.TARGET_OPEN].to_numpy(dtype=float)
    z_tr = F.to_model_scale(y_tr)

    cat_cols = [c for c in F.CATEGORICAL if c in X_tr.columns and X_tr[c].dropna().nunique() > 1]
    num_cols = [
        c for c in X_tr.columns
        if c not in F.CATEGORICAL and X_tr[c].notna().any()
    ]
    info["active_numeric_cols"] = len(num_cols)
    if not num_cols and not cat_cols:
        info["fallback_insufficient_history"] = n
        return preds, q10s, q90s, info

    transformers = []
    if num_cols:
        transformers.append((
            "num",
            make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()),
            num_cols,
        ))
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
    pipe = Pipeline([("pre", pre), ("ridge", Ridge(alpha=RIDGE_ALPHA))])
    tr_in = X_tr.copy()
    te_in = X_te.copy()
    for c in cat_cols:
        tr_in[c] = tr_in[c].astype(object).where(tr_in[c].notna(), "__missing__")
        te_in[c] = te_in[c].astype(object).where(te_in[c].notna(), "__missing__")

    pipe.fit(tr_in, z_tr)
    pred_te = F.from_model_scale(pipe.predict(te_in))
    pred_tr = F.from_model_scale(pipe.predict(tr_in))
    # Clamp below -100% only if linear extrapolation exceeds physical equity floor.
    pred_te = np.maximum(pred_te, -100.0)
    resid = y_tr - pred_tr
    rq10 = float(np.quantile(resid, 0.10))
    rq90 = float(np.quantile(resid, 0.90))

    preds[:] = pred_te
    q10s[:] = np.maximum(pred_te + rq10, -100.0)
    q90s[:] = np.maximum(pred_te + rq90, pred_te)
    info["used_ridge"] = n
    return preds, q10s, q90s, info


def audit_temporal_leakage(
    df: pd.DataFrame,
    *,
    years: Sequence[int] = EVAL_YEARS,
) -> list[dict[str, Any]]:
    """Audit legacy `listing_year < test_year` splits for cross-boundary outcome leakage and unknown cutoffs."""
    usable = df[df["listing_date"].notna()].copy()
    usable["_list_year"] = pd.to_datetime(usable["listing_date"]).dt.year
    usable["_out_utc"] = W.outcome_timestamps_utc(usable)

    rows_out: list[dict[str, Any]] = []
    for mkt in PRIMARY_SEGMENTS:
        sub = usable[usable["market"].astype(str) == mkt]
        for year in years:
            te = sub[(sub["_list_year"] == year) & sub[F.TARGET_OPEN].notna()].copy()
            tr_legacy = sub[(sub["_list_year"] < year) & sub[F.TARGET_OPEN].notna()].copy()
            for stage in F.STAGES:
                cpts = W.stage_cutoff_timestamps_utc(te, stage)
                n_total = len(te)
                n_unknown = sum(c is None for c in cpts)
                n_leaked = 0
                examples: list[str] = []
                for idx_row, cpt in zip(te.itertuples(index=False), cpts):
                    if cpt is None:
                        continue
                    bad_tr = tr_legacy[
                        tr_legacy["_out_utc"].map(lambda u: u is not None and u >= cpt)
                    ]
                    if not bad_tr.empty:
                        n_leaked += 1
                        if len(examples) < 3:
                            latest_bad = max(u for u in bad_tr["_out_utc"] if u is not None)
                            examples.append(
                                f"{getattr(idx_row, 'ipo_id')} (cutoff {cpt.astimezone(cutoffs.IST).date()} "
                                f"<= train {latest_bad.astimezone(cutoffs.IST).date()}, {len(bad_tr)} rows)"
                            )
                rows_out.append({
                    "market": mkt,
                    "year": int(year),
                    "stage": stage,
                    "n_eligible": n_total,
                    "n_strict_pit": n_total - n_unknown,
                    "n_unknown_cutoff": n_unknown,
                    "n_legacy_leaked_ipos": n_leaked,
                    "examples": examples,
                })
    return rows_out


def run_baseline_benchmark(
    df: pd.DataFrame | None = None,
    *,
    indices: pd.DataFrame | None = None,
    years: Sequence[int] = EVAL_YEARS,
    include_challenger_pooled_india: bool = True,
    seed: int = DEFAULT_SEED,
    splits: W.StrictPitSplits | None = None,
) -> dict[str, Any]:
    """Run strict point-in-time Task 07A.1/07B baseline evaluation across segments, stages, and years."""
    t_start = time.perf_counter()
    scopes: list[tuple[str, tuple[str, ...], str]] = [
        ("IN_MAIN", ("IN_MAIN",), "primary"),
        ("IN_SME", ("IN_SME",), "primary"),
    ]
    if include_challenger_pooled_india:
        scopes.append(("POOLED_INDIA", ("IN_MAIN", "IN_SME"), "challenger"))

    if splits is None:
        raw_df = LA.load_training_parquet(config.IPOS_PARQUET) if df is None else df
        splits = W.prepare_strict_pit_splits(
            raw_df,
            indices=indices,
            scopes=scopes,
            stages=F.STAGES,
            years=years,
        )

    base = splits.base
    usable = splits.usable
    leakage_audit = audit_temporal_leakage(usable, years=years)

    pred_frames: list[pd.DataFrame] = []
    unk_frames: list[pd.DataFrame] = []
    fold_time_acc: dict[tuple[str, int], float] = {}
    fallback_logs: list[dict[str, Any]] = []

    hist_pools: dict[str, pd.DataFrame] = {}
    for scope_name, markets, _ in scopes:
        scope_base = usable[usable["market"].astype(str).isin(markets)]
        hist_pools[scope_name] = scope_base[scope_base[F.TARGET_OPEN].notna()].copy()

    # Unknown-cutoff rows reported separately (never silently included in strict PIT folds)
    for us in splits.unknown_slices:
        te_unknown = us.te_unknown
        tr_unk_open = us.tr_unk_base[us.tr_unk_base[F.TARGET_OPEN].notna()]
        y_unk = te_unknown[F.TARGET_OPEN].to_numpy(dtype=float)
        y_unk_tr = tr_unk_open[F.TARGET_OPEN].to_numpy(dtype=float)
        b1_u = float(np.median(y_unk_tr)) if len(y_unk_tr) else 0.0
        b5_u = float(np.mean(y_unk_tr)) if len(y_unk_tr) else 0.0
        q10_u = float(np.quantile(y_unk_tr, 0.10)) if len(y_unk_tr) else math.nan
        q90_u = float(np.quantile(y_unk_tr, 0.90)) if len(y_unk_tr) else math.nan
        n_u = len(te_unknown)
        unk_map = {
            "B0": (np.zeros(n_u), np.full(n_u, math.nan), np.full(n_u, math.nan)),
            "B1": (np.full(n_u, b1_u), np.full(n_u, q10_u), np.full(n_u, q90_u)),
            "B5": (np.full(n_u, b5_u), np.full(n_u, q10_u), np.full(n_u, q90_u)),
        }
        for bid, (yp_u, y10_u, y90_u) in unk_map.items():
            unk_frames.append(pd.DataFrame({
                "scope": us.scope,
                "scope_kind": us.scope_kind,
                "stage": us.stage,
                "year": int(us.year),
                "ipo_id": te_unknown["ipo_id"].astype(str).to_numpy(),
                "listing_date": pd.to_datetime(te_unknown["listing_date"]).to_numpy(),
                "baseline": bid,
                "y": y_unk,
                "pred": yp_u,
                "p10": y10_u,
                "p90": y90_u,
                "b1_pred": unk_map["B1"][0],
            }))

    # Strictly point-in-time folds from shared splits
    for fold in splits.folds:
        t_f0 = time.perf_counter()
        te_grp = fold.te_grp
        hist_pool = hist_pools.get(fold.scope)
        if hist_pool is None:
            hist_pool = fold.tr_base[fold.tr_base[F.TARGET_OPEN].notna()]
            hist_pools[fold.scope] = hist_pool

        tr_open_base = fold.tr_base[fold.tr_base[F.TARGET_OPEN].notna()]
        vol_med = float(tr_open_base["idx_vol_20d"].median()) if tr_open_base["idx_vol_20d"].notna().any() else math.nan
        sub_med = float(tr_open_base["sub_total"].median()) if tr_open_base["sub_total"].notna().any() else math.nan
        size_med = float(tr_open_base["issue_size_m"].median()) if tr_open_base["issue_size_m"].notna().any() else math.nan

        y_te = te_grp[F.TARGET_OPEN].to_numpy(dtype=float)
        n_te = len(te_grp)

        b1_arr, b1_q10, b1_q90, b5_arr, _ = _expanding_causal_predictions(te_grp, hist_pool, fold.stage)

        preds_map: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        preds_map["B0"] = (
            np.zeros(n_te, dtype=float),
            np.full(n_te, math.nan, dtype=float),
            np.full(n_te, math.nan, dtype=float),
        )
        preds_map["B1"] = (b1_arr, b1_q10, b1_q90)
        preds_map["B5"] = (b5_arr, b1_q10, b1_q90)

        for bid, win in ROLLING_WINDOWS.items():
            rp, rq10, rq90, rcounts = _rolling_predictions(
                te_grp, hist_pool, fold.stage, win, b1_arr, b1_q10, b1_q90
            )
            preds_map[bid] = (rp, rq10, rq90)
            fallback_logs.append({
                "scope": fold.scope, "year": int(fold.year), "stage": fold.stage, "baseline": bid, **rcounts
            })

        ridge_p, ridge_q10, ridge_q90, rinfo = _fit_predict_ridge(
            fold.tr_stage,
            te_grp,
            fold.stage,
            fold.vocab,
            b1_arr,
            b1_q10,
            b1_q90,
            X_tr_pre=fold.X_tr if not fold.X_tr.empty else None,
            X_te_pre=fold.X_te if not fold.X_te.empty else None,
        )
        preds_map["B6"] = (ridge_p, ridge_q10, ridge_q90)
        fallback_logs.append({
            "scope": fold.scope, "year": int(fold.year), "stage": fold.stage, "baseline": "B6", **rinfo
        })

        for bid in BASELINE_IDS:
            yp, y10, y90 = preds_map[bid]
            frame = pd.DataFrame({
                "scope": fold.scope,
                "scope_kind": fold.scope_kind,
                "market": te_grp["market"].astype(str).to_numpy(),
                "stage": fold.stage,
                "reused_from": "",
                "year": int(fold.year),
                "partial_year": bool(fold.year == 2026),
                "ipo_id": te_grp["ipo_id"].astype(str).to_numpy(),
                "listing_date": pd.to_datetime(te_grp["listing_date"]).to_numpy(),
                "baseline": bid,
                "y": y_te,
                "pred": yp,
                "p10": y10,
                "p90": y90,
                "b1_pred": preds_map["B1"][0],
                "idx_ret_20d": pd.to_numeric(te_grp["idx_ret_20d"], errors="coerce").to_numpy(float),
                "idx_vol_20d": pd.to_numeric(te_grp["idx_vol_20d"], errors="coerce").to_numpy(float),
                "sub_total": pd.to_numeric(te_grp["sub_total"], errors="coerce").to_numpy(float),
                "issue_size_m": pd.to_numeric(te_grp["issue_size_m"], errors="coerce").to_numpy(float),
                "fold_vol_med": vol_med,
                "fold_sub_med": sub_med,
                "fold_size_med": size_med,
            })
            pred_frames.append(frame)

            if fold.stage == "close":
                pl_frame = frame.copy()
                pl_frame["stage"] = "pre_listing"
                pl_frame["reused_from"] = "close"
                pred_frames.append(pl_frame)

        key = (fold.scope, int(fold.year))
        fold_time_acc[key] = fold_time_acc.get(key, 0.0) + (time.perf_counter() - t_f0)

    fold_timings = [
        {"scope": sc, "year": yr, "seconds": round(sec, 4)}
        for (sc, yr), sec in fold_time_acc.items()
    ]

    paired = pd.concat(pred_frames, ignore_index=True) if pred_frames else pd.DataFrame()
    unknown_paired = pd.concat(unk_frames, ignore_index=True) if unk_frames else pd.DataFrame()

    # Aggregate metrics per (scope, stage, baseline) over 2022-2026 and per year
    agg_rows: list[dict[str, Any]] = []
    year_rows: list[dict[str, Any]] = []
    if not paired.empty:
        for (scope_name, scope_kind, stage, reused_from, bid), grp in paired.groupby(
            ["scope", "scope_kind", "stage", "reused_from", "baseline"], sort=False
        ):
            m = compute_metrics(
                grp["y"].to_numpy(),
                grp["pred"].to_numpy(),
                p10=grp["p10"].to_numpy(),
                p90=grp["p90"].to_numpy(),
                b1_pred=grp["b1_pred"].to_numpy(),
                listing_dates=grp["listing_date"],
                seed=seed,
            )
            agg_rows.append({
                "scope": scope_name,
                "scope_kind": scope_kind,
                "stage": stage,
                "reused_from": reused_from or None,
                "baseline": bid,
                **m,
            })
        for (scope_name, stage, year, bid), grp in paired.groupby(["scope", "stage", "year", "baseline"], sort=False):
            m = compute_metrics(
                grp["y"].to_numpy(),
                grp["pred"].to_numpy(),
                p10=grp["p10"].to_numpy(),
                p90=grp["p90"].to_numpy(),
                b1_pred=grp["b1_pred"].to_numpy(),
                listing_dates=grp["listing_date"],
                seed=seed,
            )
            year_rows.append({
                "scope": scope_name,
                "stage": stage,
                "year": int(year),
                "partial_year": int(year) == 2026,
                "baseline": bid,
                **m,
            })

    # Historical regime slices (primary segments IN_MAIN & IN_SME at pre_open and close)
    regime_rows: list[dict[str, Any]] = []
    if not paired.empty:
        for scope_name in PRIMARY_SEGMENTS:
            for stage in ("pre_open", "close"):
                sub = paired[(paired["scope"] == scope_name) & (paired["stage"] == stage)]
                if sub.empty:
                    continue
                slices: list[tuple[str, str, pd.Series]] = [
                    ("market_direction", "rising (idx_ret_20d > 0)", sub["idx_ret_20d"] > 0),
                    ("market_direction", "declining (idx_ret_20d <= 0)", sub["idx_ret_20d"] <= 0),
                    ("market_direction", "missing context", sub["idx_ret_20d"].isna()),
                    ("volatility", "high vol (> train median)", sub["idx_vol_20d"] > sub["fold_vol_med"]),
                    ("volatility", "low vol (<= train median)", sub["idx_vol_20d"] <= sub["fold_vol_med"]),
                    ("volatility", "missing vol", sub["idx_vol_20d"].isna()),
                    ("issue_size", "large (> train median)", sub["issue_size_m"] > sub["fold_size_med"]),
                    ("issue_size", "small (<= train median)", sub["issue_size_m"] <= sub["fold_size_med"]),
                    ("period", "earlier (2022-2024)", sub["year"].isin([2022, 2023, 2024])),
                    ("period", "recent (2025-2026 partial)", sub["year"].isin([2025, 2026])),
                ]
                if stage == "close":
                    slices.extend([
                        ("demand", "high sub (> train median)", sub["sub_total"] > sub["fold_sub_med"]),
                        ("demand", "low sub (<= train median)", sub["sub_total"] <= sub["fold_sub_med"]),
                        ("demand", "missing sub_total", sub["sub_total"].isna()),
                    ])
                for dim, label, cond in slices:
                    sl = sub[cond.fillna(False)]
                    for bid in ("B0", "B1", "B3", "B6"):
                        sg = sl[sl["baseline"] == bid]
                        if sg.empty:
                            continue
                        m = compute_metrics(
                            sg["y"].to_numpy(),
                            sg["pred"].to_numpy(),
                            p10=sg["p10"].to_numpy(),
                            p90=sg["p90"].to_numpy(),
                            b1_pred=sg["b1_pred"].to_numpy(),
                            listing_dates=sg["listing_date"],
                            seed=seed,
                        )
                        regime_rows.append({
                            "scope": scope_name,
                            "stage": stage,
                            "dimension": dim,
                            "regime": label,
                            "baseline": bid,
                            **m,
                        })

    # Identify strongest simple baseline per (scope, stage)
    winners: list[dict[str, Any]] = []
    agg_df = pd.DataFrame(agg_rows)
    if not agg_df.empty:
        for (scope_name, stage), grp in agg_df.groupby(["scope", "stage"], sort=False):
            best = grp.sort_values(["mae", "medae", "baseline"]).iloc[0]
            b1_row = grp[grp["baseline"] == "B1"].iloc[0]
            ci = best["mae_diff_vs_b1_ci"]
            beats_b1 = bool(ci is not None and ci[2] < 0.0)
            winners.append({
                "scope": scope_name,
                "stage": stage,
                "reused_from": best["reused_from"],
                "strongest_baseline": str(best["baseline"]),
                "best_mae": float(best["mae"]),
                "b1_mae": float(b1_row["mae"]),
                "mae_diff_vs_b1_ci": ci,
                "beats_b1_statistically": beats_b1,
                "n": int(best["n"]),
            })

    # Unknown-cutoff excluded rows summary (never merged into strict PIT metrics)
    unknown_metrics: list[dict[str, Any]] = []
    if not unknown_paired.empty:
        for (scope_name, scope_kind, stage, bid), grp in unknown_paired.groupby(
            ["scope", "scope_kind", "stage", "baseline"], sort=False
        ):
            m = compute_metrics(
                grp["y"].to_numpy(),
                grp["pred"].to_numpy(),
                p10=grp["p10"].to_numpy(),
                p90=grp["p90"].to_numpy(),
                b1_pred=grp["b1_pred"].to_numpy(),
                listing_dates=grp["listing_date"],
                seed=seed,
            )
            unknown_metrics.append({
                "scope": scope_name,
                "scope_kind": scope_kind,
                "stage": stage,
                "baseline": bid,
                **m,
            })

    # Ridge IN_SME close extreme-error diagnostics (computed directly from paired strict PIT rows)
    ridge_diag: dict[str, Any] = {}
    if not paired.empty:
        r_sme = paired[(paired["scope"] == "IN_SME") & (paired["stage"] == "close") & (paired["baseline"] == "B6")].copy()
        if not r_sme.empty:
            r_sme["abs_err"] = (r_sme["pred"] - r_sme["y"]).abs()
            r_sme_sorted = r_sme.sort_values("abs_err", ascending=False)
            n_extreme = int((r_sme["pred"] > 500.0).sum())
            without_extreme = r_sme[r_sme["pred"] <= 500.0]
            ridge_diag = {
                "scope": "IN_SME",
                "stage": "close",
                "n": int(len(r_sme)),
                "n_pred_gt_500pct": n_extreme,
                "max_pred_pct": float(r_sme["pred"].max()),
                "mae_all": float(r_sme["abs_err"].mean()),
                "rmse_all": float(np.sqrt(((r_sme["pred"] - r_sme["y"]) ** 2).mean())),
                "medae_all": float(r_sme["abs_err"].median()),
                "mae_excluding_pred_gt_500": float(without_extreme["abs_err"].mean()) if not without_extreme.empty else math.nan,
                "rmse_excluding_pred_gt_500": float(np.sqrt(((without_extreme["pred"] - without_extreme["y"]) ** 2).mean())) if not without_extreme.empty else math.nan,
                "top_outliers": [
                    {
                        "year": int(row.year),
                        "ipo_id": str(row.ipo_id),
                        "y": round(float(row.y), 2),
                        "pred": round(float(row.pred), 2),
                        "abs_err": round(float(row.abs_err), 2),
                    }
                    for row in r_sme_sorted.head(5).itertuples(index=False)
                ],
            }

    # Build before-and-after reconciliation vs superseded Task 07A reference
    reconciliation: list[dict[str, Any]] = []
    for (scope_name, st), ref in TASK07A_SUPERSEDED_REF["scopes"].items():
        w_cur = next((w for w in winners if w["scope"] == scope_name and w["stage"] == st), None)
        b6_cur = next(
            (a for a in agg_rows if a["scope"] == scope_name and a["stage"] == st and a["baseline"] == "B6"),
            None,
        )
        b1_cur = next(
            (a for a in agg_rows if a["scope"] == scope_name and a["stage"] == st and a["baseline"] == "B1"),
            None,
        )
        unk_row = next(
            (u for u in unknown_metrics if u["scope"] == scope_name and u["stage"] == st and u["baseline"] == "B1"),
            None,
        )
        if w_cur is None or b1_cur is None or b6_cur is None:
            continue
        reconciliation.append({
            "scope": scope_name,
            "stage": st,
            "old_n": ref["n"],
            "new_n_pit": w_cur["n"],
            "excluded_unknown_cutoff": int(unk_row["n"]) if unk_row else 0,
            "old_winner": ref["winner"],
            "old_winner_mae": ref["winner_mae"],
            "new_winner": w_cur["strongest_baseline"],
            "new_winner_mae": round(float(w_cur["best_mae"]), 2),
            "old_b1_mae": ref["b1_mae"],
            "new_b1_mae": round(float(b1_cur["mae"]), 2),
            "old_b1_cov80": ref["b1_cov80"],
            "new_b1_cov80": round(float(b1_cur["coverage_80"]), 1) if math.isfinite(b1_cur["coverage_80"]) else None,
            "old_b6_mae": ref["b6_mae"],
            "new_b6_mae": round(float(b6_cur["mae"]), 2),
            "old_b6_rmse": ref["b6_rmse"],
            "new_b6_rmse": round(float(b6_cur["rmse"]), 2),
            "beats_b1_ci": w_cur["beats_b1_statistically"],
        })

    src_fp = _source_fingerprint()
    total_runtime = round(time.perf_counter() - t_start, 4)
    return {
        "metadata": {
            "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "task_version": "task07a.1-strict-pit",
            "git_commit": _git_commit(),
            "source_fingerprint": src_fp,
            "data_hash": base.attrs.get("data_hash", LA.compute_data_hash(base)),
            "audit_policy_version": base.attrs.get("audit_policy_version", LA.AUDIT_POLICY_VERSION),
            "feature_schema_version": registry.FEATURE_SCHEMA_VERSION,
            "seed": seed,
            "eval_years": list(years),
            "partial_year": 2026 if 2026 in years else None,
            "ridge_alpha": RIDGE_ALPHA,
            "rolling_windows": dict(ROLLING_WINDOWS),
            "hardware": {
                "platform": platform.platform(),
                "processor": platform.processor(),
                "logical_cpus": os.cpu_count(),
            },
            "dependencies": _package_versions(),
            "total_runtime_seconds": total_runtime,
            "superseded_task07a_runtime_seconds": TASK07A_SUPERSEDED_REF["runtime_seconds"],
            "eligible_eval_rows_india_pit": int(len(paired[(paired["scope"].isin(PRIMARY_SEGMENTS)) & (paired["stage"] == "pre_open") & (paired["baseline"] == "B0")])) if not paired.empty else 0,
            "excluded_unknown_cutoff_india": int(len(unknown_paired[(unknown_paired["scope"].isin(PRIMARY_SEGMENTS)) & (unknown_paired["stage"] == "pre_open") & (unknown_paired["baseline"] == "B0")])) if not unknown_paired.empty else 0,
        },
        "aggregate_metrics": agg_rows,
        "yearly_metrics": year_rows,
        "regime_metrics": regime_rows,
        "unknown_cutoff_metrics": unknown_metrics,
        "leakage_audit": leakage_audit,
        "reconciliation": reconciliation,
        "ridge_diagnostics": ridge_diag,
        "winners": winners,
        "fold_timings": fold_timings,
        "fallback_logs": fallback_logs,
        "paired_predictions": paired,
        "unknown_cutoff_predictions": unknown_paired,
    }


def write_baseline_report(
    results: dict[str, Any],
    *,
    out_path: Path | None = None,
    repro_cmd: str = ".venv/bin/python -m ipo_radar.model.baselines",
) -> Path:
    """Render `docs/BASELINE_MODEL_REPORT.md` from strict point-in-time Task 07A.1 results."""
    meta = results["metadata"]
    src_fp = meta.get("source_fingerprint", {})
    agg = pd.DataFrame(results["aggregate_metrics"])
    yr = pd.DataFrame(results["yearly_metrics"])
    reg = pd.DataFrame(results["regime_metrics"])
    unk_agg = pd.DataFrame(results.get("unknown_cutoff_metrics", []))
    leak_rows = results.get("leakage_audit", [])
    recon_rows = results.get("reconciliation", [])
    ridge_diag = results.get("ridge_diagnostics", {})
    winners = results["winners"]
    timings = results["fold_timings"]
    fallbacks = pd.DataFrame(results["fallback_logs"])

    primary_fold_times = [t["seconds"] for t in timings if t["scope"] in PRIMARY_SEGMENTS]
    mean_fold_s = float(np.mean(primary_fold_times)) if primary_fold_times else 0.0
    max_fold_s = float(np.max(primary_fold_times)) if primary_fold_times else 0.0

    lines: list[str] = [
        "# Baseline Model Benchmark Report (Task 07A.1 — Strict Point-in-Time)",
        "",
        f"Generated `{meta['generated_at_utc']}` | Policy `{meta.get('task_version', 'task07a.1-strict-pit')}` | "
        f"Commit `{meta['git_commit'][:12]}` (`src_sha256={src_fp.get('src_tree_sha256', 'n/a')}`, "
        f"`git_dirty={src_fp.get('git_dirty', 'n/a')}`) | "
        f"Dataset `{meta['data_hash']}` (`{meta['audit_policy_version']}`) | "
        f"Feature schema `{meta['feature_schema_version']}`.",
        "",
        "> [!NOTE]",
        "> Listing years `2022–2026` are retrospective development evidence (`2026` is a partial year) that were previously inspected; "
        "no unseen prospective holdout exists yet. Prior Task 07A metrics computed with `listing_year < test_year` and mixed unknown-cutoff SME rows "
        "are explicitly **superseded** below (`§5`) and retained only as historical audit evidence. No Optuna optimization was performed and no production model weights were modified.",
        "",
        "## 1. Reproducibility & Environment",
        "",
        f"- **Exact rerun command:** `{repro_cmd}`",
        f"- **Git commit:** `{meta['git_commit']}`",
        f"- **Working-tree source fingerprint:** `src_tree_sha256={src_fp.get('src_tree_sha256')}` across `{src_fp.get('src_file_count')}` Python source files (`git_dirty={src_fp.get('git_dirty')}`, `dirty_paths={src_fp.get('dirty_paths_count')}`)",
        f"- **Dataset hash / audit policy:** `{meta['data_hash']}` / `{meta['audit_policy_version']}`",
        f"- **Feature schema version:** `{meta['feature_schema_version']}`",
        f"- **Seed / Evaluation years:** `{meta['seed']}` / `{meta['eval_years']}` (`2026` partial)",
        f"- **Hardware:** `{meta['hardware']['platform']}`, logical CPUs `{meta['hardware']['logical_cpus']}`",
        f"- **Dependencies:** `{json.dumps(meta['dependencies'])}`",
        f"- **Total runtime:** `{meta['total_runtime_seconds']:.3f}s` (mean single primary fold `{mean_fold_s:.3f}s`, max `{max_fold_s:.3f}s`; superseded Task 07A `{meta.get('superseded_task07a_runtime_seconds', 14.938):.3f}s`)",
        f"- **Strict PIT primary India eval rows (`pre_open`):** `{meta.get('eligible_eval_rows_india_pit', 0)}` (excluded unknown-cutoff rows reported separately in `§6`: `{meta.get('excluded_unknown_cutoff_india', 0)}`)",
        "",
        "## 2. Strict Point-in-Time Rules & Cross-Boundary Leakage Audit",
        "",
        "- **Causal rule enforced globally:** Every training observation (`B1` expanding median, `B2–B4` rolling medians, `B5` expanding mean, `B6` Ridge + imputer + scaler + `OneHotEncoder`, `Vocab`, regime medians, and `walkforward.run_walk`) must strictly satisfy `training_outcome_available_utc < prediction_cutoff_utc` (`listing_date 10:00 IST < cutoff_utc`). Exact equality (`==`) and same-day post-cutoff listings are excluded, duplicate canonical IDs cannot straddle folds, and unknown-cutoff rows are excluded from strict PIT scoring (`§6`).",
        "- **Parametric fold grouping:** `walkforward.iter_pit_cutoff_groups` partitions known-cutoff test rows chronologically by `(cutoff_year, cutoff_month)` and uses conservative group boundary `fold_cutoff_utc = min(cutoff_utc in group)` so `training_outcome_available_utc < fold_cutoff_utc <= row.cutoff_utc` for every test row.",
        "- **B0 (`zero_return`):** Predicts `0.0` pp for every IPO (no prediction interval).",
        "- **B1 (`expanding_median`):** Causal expanding same-segment median (`training_outcome_available_utc < row_cutoff_utc`); interval = `[q10_train, q90_train]`.",
        "- **B2 / B3 / B4 (`rolling_median_10 / 20 / 50`):** Median of previous `10 / 20 / 50` completed same-segment IPOs with `training_outcome_available_utc < row_cutoff_utc` (falls back to row-level `B1` if `< K` prior completed IPOs).",
        "- **B5 (`expanding_mean`):** Causal expanding same-segment mean (`training_outcome_available_utc < row_cutoff_utc`); interval = `[q10_train, q90_train]`.",
        "- **B6 (`ridge`):** Regularized `Ridge(alpha=10.0)` with median imputation + missingness indicators + `StandardScaler` + fold-fitted `Vocab`/one-hot, trained on `to_model_scale(y)` strictly on `training_outcome_available_utc < fold_cutoff_utc`.",
        "- **Pre-listing handling:** `pre_listing` explicitly reuses the `close`-stage prediction (`reused_from='close'`); never represented as a newly trained `pre_listing` model.",
        "- **Directional accuracy tie rule:** Strict sign agreement (`(pred > 0 and y > 0) or (pred < 0 and y < 0) or (pred == 0 and y == 0)`). Exact-zero predictions (`B0`) count as wrong when `y != 0`.",
        "- **Confidence intervals:** 95% listing-week block bootstrap CIs on paired absolute-error differences `|err(model)| - |err(B1)|` (2,000 resamples; requires `n >= 30` and `>= 10` listing weeks).",
        "",
    ]

    leaked_only = [r for r in leak_rows if r["n_legacy_leaked_ipos"] > 0 or r["n_unknown_cutoff"] > 0]
    if leaked_only:
        lines += [
            "### Audited Cross-Boundary Leaks Fixed from Superseded Task 07A",
            "",
            _table(
                ["Market", "Year", "Stage", "Legacy n", "Strict PIT n", "Unknown cutoff", "Cross-yr leaked IPOs", "Confirmed Examples"],
                [
                    [
                        r["market"], r["year"], r["stage"], r["n_eligible"], r["n_strict_pit"],
                        r["n_unknown_cutoff"], r["n_legacy_leaked_ipos"], "; ".join(r["examples"]) or "—",
                    ]
                    for r in leaked_only
                ],
            ),
            "",
        ]

    lines += ["## 3. Primary Strict PIT India Benchmark (`IN_MAIN` & `IN_SME`, 2022–2026 Pooled)", ""]

    for scope_name in (*PRIMARY_SEGMENTS, "POOLED_INDIA"):
        sub = agg[agg["scope"] == scope_name]
        if sub.empty:
            continue
        title = (
            f"### {scope_name} (Primary Benchmark — Strict PIT Known-Cutoff Rows)"
            if scope_name in PRIMARY_SEGMENTS
            else f"### {scope_name} (Non-Primary Challenger — Pooled IN_MAIN + IN_SME Known-Cutoff)"
        )
        lines += [title, ""]
        rows: list[list[object]] = []
        for st in cutoffs.CUTOFF_STAGES:
            st_sub = sub[sub["stage"] == st]
            if st_sub.empty:
                continue
            for r in st_sub.itertuples(index=False):
                st_lbl = f"{r.stage} (reused close)" if (isinstance(r.reused_from, str) and r.reused_from) else r.stage
                rows.append([
                    st_lbl,
                    r.baseline,
                    r.n,
                    _fmt(r.mae),
                    _fmt(r.medae),
                    _fmt(r.rmse),
                    _fmt(r.mean_signed_error, sign=True),
                    f"{_fmt(r.directional_accuracy, 1)}%",
                    f"{_fmt(r.coverage_80, 1)}%" if math.isfinite(r.coverage_80) else "n/a",
                    f"{_fmt(r.err_p50, 1)} / {_fmt(r.err_p90, 1)}",
                    _fmt(r.worst_decile_mae, 1),
                    _fmt_ci(tuple(r.mae_diff_vs_b1_ci) if r.mae_diff_vs_b1_ci is not None else None),
                ])
        lines += [
            _table(
                ["Stage", "Base", "n", "MAE", "MedAE", "RMSE", "Bias", "Dir Acc", "Cov 80%",
                 "p50/p90 |e|", "Worst 10%", "MAE - B1 (95% week CI)"],
                rows,
            ),
            "",
        ]

    lines += ["## 4. Strongest Simple Baseline per Segment and Stage (Strict PIT)", ""]
    win_rows = [
        [
            w["scope"],
            f"{w['stage']} (reused close)" if (isinstance(w["reused_from"], str) and w["reused_from"]) else w["stage"],
            w["n"],
            w["strongest_baseline"],
            _fmt(w["best_mae"]),
            _fmt(w["b1_mae"]),
            _fmt_ci(tuple(w["mae_diff_vs_b1_ci"]) if w["mae_diff_vs_b1_ci"] is not None else None),
            "yes" if w["beats_b1_statistically"] else "no",
        ]
        for w in winners
    ]
    lines += [
        _table(
            ["Scope", "Stage", "n", "Winner", "Best MAE", "B1 MAE", "Winner - B1 (95% week CI)", "Beats B1 (CI < 0)"],
            win_rows,
        ),
        "",
    ]

    lines += [
        "## 5. Before-and-After Benchmark Reconciliation (Task 07A Superseded vs Task 07A.1 Strict PIT)",
        "",
        "Task 07A metrics (`generated_at=2026-12-12T15:38:47Z`) are **superseded** due to (a) cross-year leakage (`listing_year < test_year` instead of `outcome_available_utc < cutoff_utc`) and (b) silent inclusion of `504` unknown-cutoff `IN_SME` rows.",
        "",
    ]
    if recon_rows:
        lines += [
            _table(
                [
                    "Scope", "Stage", "Old n", "PIT n", "Excl Unk",
                    "Old Win (MAE)", "PIT Win (MAE)", "Old B1 -> PIT B1 MAE",
                    "Old Cov80 -> PIT Cov80", "Old B6 MAE -> PIT B6 MAE", "Old B6 RMSE -> PIT B6 RMSE",
                ],
                [
                    [
                        r["scope"], r["stage"], r["old_n"], r["new_n_pit"], r["excluded_unknown_cutoff"],
                        f"{r['old_winner']} ({r['old_winner_mae']:.2f})",
                        f"{r['new_winner']} ({r['new_winner_mae']:.2f})",
                        f"{r['old_b1_mae']:.2f} -> {r['new_b1_mae']:.2f}",
                        f"{r['old_b1_cov80']:.1f}% -> {r['new_b1_cov80']:.1f}%",
                        f"{r['old_b6_mae']:.2f} -> {r['new_b6_mae']:.2f}",
                        f"{r['old_b6_rmse']:.2f} -> {r['new_b6_rmse']:.2f}",
                    ]
                    for r in recon_rows
                ],
            ),
            "",
        ]

    lines += [
        "## 6. Unknown-Cutoff Excluded Segment (Reported Separately — Fallback Diagnostics Only)",
        "",
        "Rows lacking `open_date`/`close_date` schedules (`cutoff_utc is None`) are excluded from strict PIT metrics (`§3–§5`) and tracked separately using conservative prior-year (`< Jan 1`) `B0`, `B1`, and `B5` baselines:",
        "",
    ]
    if not unk_agg.empty:
        lines += [
            _table(
                ["Scope", "Stage", "Base", "n (unknown cutoff)", "MAE", "MedAE", "RMSE", "Bias", "Cov 80%"],
                [
                    [
                        r.scope, r.stage, r.baseline, r.n, _fmt(r.mae), _fmt(r.medae),
                        _fmt(r.rmse), _fmt(r.mean_signed_error, sign=True),
                        f"{_fmt(r.coverage_80, 1)}%" if math.isfinite(r.coverage_80) else "n/a",
                    ]
                    for r in unk_agg.itertuples(index=False)
                ],
            ),
            "",
        ]
    else:
        lines += ["- `0` unknown-cutoff rows in the evaluated slices.", ""]

    lines += ["## 7. Year-by-Year Primary Results (`B0`, `B1`, `B3`, `B6` at `pre_open` and `close`, Strict PIT)", ""]
    if not yr.empty:
        yr_sub = yr[(yr["scope"].isin(PRIMARY_SEGMENTS)) & (yr["stage"].isin(["pre_open", "close"])) & (yr["baseline"].isin(["B0", "B1", "B3", "B6"]))]
        y_rows = [
            [
                r.scope, r.stage, f"{r.year}{'*' if r.partial_year else ''}", r.baseline, r.n,
                _fmt(r.mae), _fmt(r.medae), _fmt(r.mean_signed_error, sign=True),
                f"{_fmt(r.directional_accuracy, 1)}%", _fmt(r.worst_decile_mae, 1),
            ]
            for r in yr_sub.sort_values(["scope", "stage", "year", "baseline"]).itertuples(index=False)
        ]
        lines += [
            _table(["Scope", "Stage", "Year (*partial)", "Base", "n", "MAE", "MedAE", "Bias", "Dir Acc", "Worst 10%"], y_rows),
            "",
        ]

    lines += ["## 8. Historical Regime Analysis (Primary `IN_MAIN` & `IN_SME` Strict PIT, 2022–2026)", ""]
    if not reg.empty:
        reg_rows = [
            [
                r.scope, r.stage, r.dimension, r.regime, r.baseline, r.n,
                _fmt(r.mae), _fmt(r.medae), _fmt(r.mean_signed_error, sign=True),
                _fmt_ci(tuple(r.mae_diff_vs_b1_ci) if r.mae_diff_vs_b1_ci is not None else None),
            ]
            for r in reg.itertuples(index=False)
        ]
        lines += [
            _table(["Scope", "Stage", "Dimension", "Regime", "Base", "n", "MAE", "MedAE", "Bias", "MAE - B1 (95% week CI)"], reg_rows),
            "",
        ]

    lines += ["## 9. Ridge Regression `IN_SME` `close` Instability Investigation", ""]
    if ridge_diag:
        lines += [
            f"- **Observed strict PIT `IN_SME` `close` `B6` stats (`n={ridge_diag['n']}`):** "
            f"`MAE = {ridge_diag['mae_all']:.2f}`, `RMSE = {ridge_diag['rmse_all']:.2f}`, `MedAE = {ridge_diag['medae_all']:.2f}`, "
            f"`n(pred > 500%) = {ridge_diag['n_pred_gt_500pct']}` (`max_pred = {ridge_diag['max_pred_pct']:.2f}%`). "
            f"Excluding those `{ridge_diag['n_pred_gt_500pct']}` tail extrapolations drops `MAE` to `{ridge_diag['mae_excluding_pred_gt_500']:.2f}` and `RMSE` to `{ridge_diag['rmse_excluding_pred_gt_500']:.2f}` (reported diagnostically only — no arbitrary clipping or evaluation-year tuning applied).",
            "- **Root Cause 1 — Post-imputation variance collapse on ultra-sparse `_d1`/`_d2`/`_close` deltas & ratios:** Features such as `ratio_retail_qib_d2` / `ratio_nii_qib_d2` (in `2022` `IN_SME:816`: `+1,165` and `+1,033` post-scaling standard deviations) and `delta_sub_qib_d1_d2` (`7/834` non-null before `2023`: `+144` to `+167` sigma) are median-imputed across `96–99%` of training rows before `StandardScaler`, collapsing training `std` and turning genuine OOD readings into thousand-sigma standardized inputs.",
            "- **Root Cause 2 — Unbounded heavy-tailed raw deltas/ratios + exponential `from_model_scale` (`100*(exp(z)-1)`) inversion:** Raw difference/ratio features (`delta_sub_retail_d2_close=640.2` in `2022` `IN_SME:345` vs training max `261.4`; `IN_SME:816` `ratio_retail_qib_d2` / `ratio_nii_qib_d2`) push linear `z_hat` far above training bounds (`z_tr_max = 1.466`), which exponentiates via `100*(exp(z)-1)` (`z_hat=2.9` -> `+1,667%`, `z_hat=24.5` -> `+4.19e12%`). Rare one-hot categories were NOT the driver of the top extreme errors.",
            "- **Implication for Task 07B:** Avoid unclipped linear L2 extrapolation across heavily imputed, skewed `delta_sub_*` features in `IN_SME`; test rank/quantile-invariant tree ensembles (`LightGBM`, `Random Forest`, `Extra Trees`, `CatBoost`, `XGBoost`) and robust/winsorized fold-internal preprocessing.",
            "",
        ]
        if ridge_diag.get("top_outliers"):
            lines += [
                _table(
                    ["Year", "IPO ID", "True y (%)", "Ridge pred (%)", "Abs error (pp)"],
                    [[o["year"], o["ipo_id"], o["y"], o["pred"], o["abs_err"]] for o in ridge_diag["top_outliers"]],
                ),
                "",
            ]

    lines += ["## 10. Insufficient-History Fallback Accounting & Computational Cost", ""]
    if not fallbacks.empty:
        fb_agg = fallbacks.groupby(["scope", "stage", "baseline"], as_index=False).sum(numeric_only=True)
        fb_rows = []
        for r in fb_agg.itertuples(index=False):
            if r.baseline in ROLLING_WINDOWS:
                fb_rows.append([
                    r.scope, r.stage, r.baseline, int(r.used_rolling),
                    int(r.fallback_missing_cutoff), int(r.fallback_insufficient_history),
                ])
            elif r.baseline == "B6":
                fb_rows.append([
                    r.scope, r.stage, r.baseline, int(r.used_ridge), 0, int(r.fallback_insufficient_history),
                ])
        lines += [
            _table(["Scope", "Stage", "Base", "Active predictions", "Fallback (missing cutoff)", "Fallback (insufficient hist)"], fb_rows),
            "",
        ]

    lines += [
        f"- **Observed Task 07A.1 strict PIT runtime:** `{meta['total_runtime_seconds']:.2f}s` across `{len(timings)}` `(scope, year)` blocks (`mean fold {mean_fold_s:.3f}s`, `max {max_fold_s:.3f}s` on `{meta['hardware']['logical_cpus']}`-CPU local machine; superseded Task 07A was `{meta.get('superseded_task07a_runtime_seconds', 14.938):.2f}s`).",
        "- **Estimated Task 07B local CPU budget:** comparing 8–9 model families across 2 primary segments x chronological cutoff-month/year folds x 4 stages at bounded/default settings is estimated at ~`3–10 minutes` total on local CPU.",
        "",
    ]

    dest = out_path or (config.ROOT / "docs" / "BASELINE_MODEL_REPORT.md")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("\n".join(lines), encoding="utf-8")
    return dest


def save_artifacts(
    results: dict[str, Any],
    elig: dict[str, Any],
    cov: dict[str, Any],
    out_dir: Path,
) -> dict[str, Path]:
    """Write machine-readable aggregate metrics, manifest, and private paired predictions to `out_dir`."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Refuse writing into production models directory to prevent accidental bundle replacement.
    if out_dir.resolve() == Path(config.MODELS).resolve():
        raise ValueError("Task 07A.1 artifacts must not be written into config.MODELS")

    paired: pd.DataFrame = results["paired_predictions"]
    paired_path = out_dir / "paired_predictions.parquet"
    paired.to_parquet(paired_path, index=False)

    agg_payload = {
        "metadata": results["metadata"],
        "winners": results["winners"],
        "aggregate_metrics": results["aggregate_metrics"],
        "unknown_cutoff_metrics": results.get("unknown_cutoff_metrics", []),
        "leakage_audit": results.get("leakage_audit", []),
        "reconciliation": results.get("reconciliation", []),
        "ridge_diagnostics": results.get("ridge_diagnostics", {}),
        "yearly_metrics": results["yearly_metrics"],
        "regime_metrics": results["regime_metrics"],
        "fold_timings": results["fold_timings"],
        "fallback_logs": results["fallback_logs"],
    }
    agg_path = out_dir / "aggregate_metrics.json"
    agg_path.write_text(json.dumps(agg_payload, indent=2, default=str), encoding="utf-8")

    elig_path = out_dir / "eligibility_summary.json"
    elig_path.write_text(json.dumps({"eligibility": elig, "coverage_summary": {
        "n_implemented": cov["n_implemented"],
        "constant_and_near_constant": cov["constant_and_near_constant"],
        "stage_coverage": cov["stage_coverage"],
    }}, indent=2, default=str), encoding="utf-8")

    manifest = {
        **results["metadata"],
        "paired_predictions_sha256": hashlib.sha256(paired_path.read_bytes()).hexdigest(),
        "aggregate_metrics_sha256": hashlib.sha256(agg_path.read_bytes()).hexdigest(),
        "artifacts": [paired_path.name, agg_path.name, elig_path.name],
    }
    manifest_path = out_dir / "run_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    return {
        "paired_predictions": paired_path,
        "aggregate_metrics": agg_path,
        "eligibility_summary": elig_path,
        "run_manifest": manifest_path,
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run Task 07A.1 strict PIT baseline evaluation and eligibility analysis.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=config.CONFIG_DIR / "experiments" / "task07a_1",
        help="Scratch/private output folder for paired predictions and JSON metrics.",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=config.ROOT / "docs" / "BASELINE_MODEL_REPORT.md",
        help="Destination path for the baseline model report.",
    )
    parser.add_argument(
        "--coverage-report",
        type=Path,
        default=config.ROOT / "docs" / "FEATURE_COVERAGE_REPORT.md",
        help="Destination path for the dataset eligibility & feature coverage report.",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args(argv)

    df = LA.load_training_parquet(config.IPOS_PARQUET)
    cov_path, elig, cov = eligibility.write_feature_coverage_report(df, out_path=args.coverage_report)
    results = run_baseline_benchmark(df, seed=args.seed)
    rep_path = write_baseline_report(results, out_path=args.report)
    paths = save_artifacts(results, elig, cov, args.out_dir)

    print(f"wrote {cov_path}")
    print(f"wrote {rep_path}")
    print(f"wrote artifacts in {args.out_dir}: {[p.name for p in paths.values()]}")
    print(f"runtime: {results['metadata']['total_runtime_seconds']:.3f}s")


if __name__ == "__main__":
    main()
