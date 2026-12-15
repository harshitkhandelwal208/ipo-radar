"""Leakage-safe feature engineering shared by training, walk-forward evaluation, replay, and serving.

There is one design pipeline (`build_features` / `design`), so historical training, walk-forward evaluation,
Kaggle training, snapshot replay, and live inference compute identical columns, dtypes, and transformations.

Stages are cumulative (`pre_open` -> `day1` -> `day2` -> `close`), while `cutoffs.CUTOFF_STAGES` also resolves
the `pre_listing` cutoff timestamp. Missing values remain NaN (never filled with 0); true zeros stay 0.0.
`log_` features compute `log1p(x)` for `x > -1`.
"""
from __future__ import annotations

import functools
import math
import re
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from ipo_radar import config
from ipo_radar.data import context as ctx_mod
from ipo_radar.model import cutoffs, registry
from ipo_radar.model.design import segment_of
from ipo_radar.schema import CONTEXT_COLS, ISSUE_COLS, MARKETS, SUB_COLS, SUB_DAY_COLS, LiveIPO

STAGES = ("pre_open", "day1", "day2", "close")
CUTOFF_STAGES = cutoffs.CUTOFF_STAGES
FEATURE_SCHEMA_VERSION = registry.FEATURE_SCHEMA_VERSION

TARGET_OPEN = "list_open_gain_pct"
TARGET_CLOSE = "list_close_gain_pct"
SECTOR_TOP_N = 25
OTHER = "other"
CATEGORICAL = ("market", "exchange", "sector")
PRE_OPEN_CONTEXT = ("idx_ret_5d", "idx_ret_10d", "idx_ret_20d", "idx_vol_20d", "idx_drawdown_60d", "vix_level")
HIST_REGIME_COLS = (
    "hist_ipo_ret_mean_5",
    "hist_ipo_ret_mean_10",
    "hist_ipo_ret_mean_20",
    "hist_ipo_ret_median_20",
    "hist_ipo_discount_freq_20",
    "hist_ipo_ret_std_20",
    "hist_ipo_sub_median_20",
)

# Raw schema columns each stage adds. asof_expand blanks the columns of every later stage.
STAGE_RAW: dict[str, tuple[str, ...]] = {
    "pre_open": tuple(ISSUE_COLS) + tuple(CONTEXT_COLS[:-1]) + ("idx_ret_10d", "idx_drawdown_60d", "timestamp_reliability"),
    "day1": tuple(f"{c}_d1" for c in ("sub_qib", "sub_nii", "sub_retail", "sub_total")),
    "day2": tuple(f"{c}_d2" for c in ("sub_qib", "sub_nii", "sub_retail", "sub_total")),
    "close": tuple(SUB_COLS) + ("idx_ret_issue_window", "issue_price") + tuple(c for c in SUB_DAY_COLS if c.endswith("_d3")),
}

# Derived from registry (single source of truth).
_NEW_FEATURES: dict[str, tuple[str, ...]] = {
    stage: tuple(
        spec.name
        for spec in registry.FEATURE_REGISTRY.values()
        if spec.status == "implemented" and spec.earliest_availability == stage
    )
    for stage in STAGES
}

GROUPS: dict[str, tuple[str, ...]] = {}
for _spec in registry.FEATURE_REGISTRY.values():
    if _spec.status == "implemented":
        GROUPS.setdefault(_spec.importance_group, ())
        GROUPS[_spec.importance_group] = (*GROUPS[_spec.importance_group], _spec.name)

# Inputs that must be present for a stage to be trusted (only counted when the market normally has them).
CORE_NEW: dict[str, tuple[str, ...]] = {
    "pre_open": ("log_price_ref", "log_issue_size_m", "lot_size", "fresh_issue_pct", "idx_ret_20d"),
    "day1": ("log_sub_total_d1", "log_sub_qib_d1"),
    "day2": ("log_sub_total_d2", "log_sub_qib_d2"),
    "close": ("log_sub_total", "log_sub_qib", "log_sub_retail"),
}
CORE_LABELS = {
    "log_price_ref": "price band or issue price",
    "log_issue_size_m": "issue size",
    "lot_size": "lot size",
    "fresh_issue_pct": "fresh-issue share",
    "idx_ret_20d": "index 20-day return",
    "log_sub_total_d1": "day-1 total subscription",
    "log_sub_qib_d1": "day-1 QIB subscription",
    "log_sub_total_d2": "day-2 total subscription",
    "log_sub_qib_d2": "day-2 QIB subscription",
    "log_sub_total": "total subscription",
    "log_sub_qib": "QIB subscription",
    "log_sub_retail": "retail subscription",
}
RANGE_PREFIXES = ("log_sub_", "log_issue_size_m")   # features checked against the training 1st-99th percentile

_CANONICAL_SUFFIX_RE = re.compile(r"#\d+$")


@dataclass(frozen=True)
class Vocab:
    """Category levels learned strictly from training-fold rows. Sectors outside top-N become 'other'."""
    sectors: tuple[str, ...]
    exchanges: tuple[str, ...]


def canonical_ipo_id(ipo_id: object) -> str:
    """Strip synthetic duplicate suffixes (`#2`, `#3`) for duplicate-safe fold and regime checks."""
    if ipo_id is None or (isinstance(ipo_id, float) and math.isnan(ipo_id)):
        return ""
    return _CANONICAL_SUFFIX_RE.sub("", str(ipo_id).strip())


def stage_index(stage: str) -> int:
    if stage not in STAGES:
        raise ValueError(f"unknown stage {stage!r}; expected one of {STAGES}")
    return STAGES.index(stage)


def stage_features(stage: str) -> list[str]:
    """Feature names for a model stage, in fixed order, validated against the feature registry."""
    out: list[str] = []
    for s in STAGES[: stage_index(stage) + 1]:
        out += list(_NEW_FEATURES[s])
    registry.validate_stage_eligibility(stage, out)
    return out


def cutoff_stage_features(stage: str) -> list[str]:
    """Feature names for any of the 5 cutoff stages; `pre_listing` reuses the `close` feature schema."""
    if stage not in CUTOFF_STAGES:
        raise ValueError(f"unknown stage {stage!r}; expected one of {CUTOFF_STAGES}")
    return stage_features("close" if stage == "pre_listing" else stage)


def core_features(stage: str) -> tuple[str, ...]:
    out: tuple[str, ...] = ()
    for s in STAGES[: stage_index(stage) + 1]:
        out += CORE_NEW[s]
    return out


def group_of(feature: str) -> str:
    for group, names in GROUPS.items():
        if feature in names:
            return group
    raise KeyError(f"feature {feature!r} has no importance group")


def fit_vocab(df: pd.DataFrame) -> Vocab:
    """Fit sector top-N and exchange categories strictly on the supplied training-fold DataFrame."""
    counts = df["sector"].dropna().astype(str).value_counts()
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))  # ties by name: reproducible
    sectors = tuple(name for name, _ in ranked[:SECTOR_TOP_N])
    exchanges = tuple(sorted(df["exchange"].dropna().astype(str).unique()))
    return Vocab(sectors, exchanges)


def to_model_scale(pct: np.ndarray | pd.Series | float) -> np.ndarray:
    """Monotone transform for the regression target: sign(y) * log1p(|y| / 100). Quantiles map back exactly."""
    arr = np.asarray(pct, dtype=float)
    return np.sign(arr) * np.log1p(np.abs(arr) / 100.0)


def from_model_scale(z: np.ndarray | float) -> np.ndarray:
    arr = np.asarray(z, dtype=float)
    return np.sign(arr) * 100.0 * np.expm1(np.abs(arr))


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce").astype("float64")


def _log(s: pd.Series) -> pd.Series:
    n = _num(s)
    return np.log1p(n.where(n > -1))


def _ratio(num: pd.Series, den: pd.Series) -> pd.Series:
    d = _num(den)
    return _num(num) / d.where(d > 0)


def _categorical(values: list, categories: list) -> pd.Categorical:
    return pd.Categorical(values, categories=categories)


@functools.lru_cache(maxsize=2)
def _load_indices_cached(path_str: str, mtime_ns: int, size: int) -> pd.DataFrame:
    return pd.read_parquet(path_str)


def _default_indices() -> pd.DataFrame | None:
    path = Path(config.INDICES_PARQUET)
    if not path.is_file():
        return None
    st = path.stat()
    return _load_indices_cached(str(path), st.st_mtime_ns, st.st_size)


def _empty_regime_frame(index: pd.Index) -> pd.DataFrame:
    return pd.DataFrame({c: np.full(len(index), np.nan, dtype="float64") for c in HIST_REGIME_COLS}, index=index)


def _row_cutoff_utc(row_open, row_close, row_listing, stage: str, *, holidays: Collection[date] = ()) -> datetime | None:
    pts = cutoffs.compute_issue_cutoffs(row_open, row_close, row_listing, holidays=holidays)
    return pts[stage].cutoff_utc


def outcome_timestamps_utc(df: pd.DataFrame) -> list[datetime | None]:
    """Use scheduled times for historical rows only. Prospective labels need known availability."""
    if "listing_date" not in df:
        return [None] * len(df)
    scheduled = [cutoffs.listing_outcome_available_utc(d) for d in df["listing_date"]]
    if "_outcome_available_utc" not in df and "_outcome_id" not in df:
        return scheduled
    observed = df.get("_outcome_available_utc", [None] * len(df))
    identities = df.get("_outcome_id", [None] * len(df))
    result = []
    for schedule, raw, event in zip(scheduled, observed, identities):
        if pd.isna(raw):
            result.append(schedule if pd.isna(event) else None)
            continue
        try:
            known = cutoffs.normalize_utc(raw)
        except (ValueError, TypeError, OverflowError):
            result.append(None)
            continue
        result.append(max(schedule, known) if schedule else None)
    return result


def compute_historical_regime(
    target_rows: pd.DataFrame,
    history: pd.DataFrame | None,
    stage: str,
    *,
    holidays: Collection[date] = (),
    as_of_utc: datetime | None = None,
) -> pd.DataFrame:
    """Compute strictly causal, segment-isolated historical IPO regime features.

    Only completed same-segment IPOs with `listing_open_utc < row_cutoff_utc` enter a row's rolling windows.
    Duplicate `#2`/`#3` historical records are collapsed by canonical `ipo_id` so windows never double-count.
    """
    out = _empty_regime_frame(target_rows.index)
    if target_rows.empty or history is None or history.empty:
        return out
    if stage not in CUTOFF_STAGES:
        raise ValueError(f"unknown stage {stage!r}; expected one of {CUTOFF_STAGES}")

    from ipo_radar.data import label_audit as LA

    valid_audit, _ = LA.valid_open_label_mask(history)
    h = history.loc[valid_audit].copy()
    if h.empty:
        return out
    h["_seg"] = [segment_of(m) for m in h["market"].astype(str)]
    h["_cid"] = [canonical_ipo_id(x) for x in h["ipo_id"]]
    h["_open_gain"] = pd.to_numeric(h[TARGET_OPEN], errors="coerce")
    h["_sub_log"] = _log(h["sub_total"]) if "sub_total" in h.columns else np.nan
    h["_list_utc"] = outcome_timestamps_utc(h)
    h = h[h["_seg"].notna() & h["_list_utc"].notna()].copy()
    if h.empty:
        return out

    # Order deterministically and collapse duplicate canonical IDs so primary record wins.
    h["_has_gain"] = h["_open_gain"].notna().astype(int)
    h = h.sort_values(["_list_utc", "_has_gain", "_cid"], ascending=[True, False, True])
    h = h.drop_duplicates(subset=["_seg", "_cid", "listing_date"], keep="first")

    # Pre-index sorted arrays per segment for O(log N) causal lookup.
    seg_data: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for seg, grp in h.groupby("_seg", sort=False):
        ts_ns = np.array([int(dt.timestamp() * 1_000_000) for dt in grp["_list_utc"]], dtype=np.int64)
        gains = grp["_open_gain"].to_numpy(dtype=float)
        subs = grp["_sub_log"].to_numpy(dtype=float)
        cids = grp["_cid"].to_numpy(dtype=object)
        seg_data[str(seg)] = (ts_ns, gains, subs, cids)

    row_cids = [canonical_ipo_id(x) for x in target_rows["ipo_id"]] if "ipo_id" in target_rows.columns else [""] * len(target_rows)
    row_segs = [segment_of(m) for m in target_rows["market"].astype(str)]
    od_vals = target_rows["open_date"] if "open_date" in target_rows.columns else [None] * len(target_rows)
    cd_vals = target_rows["close_date"] if "close_date" in target_rows.columns else [None] * len(target_rows)
    ld_vals = target_rows["listing_date"] if "listing_date" in target_rows.columns else [None] * len(target_rows)

    fixed_us = int(cutoffs.normalize_utc(as_of_utc).timestamp() * 1_000_000) if as_of_utc is not None else None

    m5 = np.full(len(target_rows), np.nan, dtype=float)
    m10 = np.full(len(target_rows), np.nan, dtype=float)
    m20 = np.full(len(target_rows), np.nan, dtype=float)
    med20 = np.full(len(target_rows), np.nan, dtype=float)
    disc20 = np.full(len(target_rows), np.nan, dtype=float)
    std20 = np.full(len(target_rows), np.nan, dtype=float)
    sub_med20 = np.full(len(target_rows), np.nan, dtype=float)

    for i, (seg, cid, od, cd, ld) in enumerate(zip(row_segs, row_cids, od_vals, cd_vals, ld_vals)):
        if seg is None or seg not in seg_data:
            continue
        if fixed_us is not None:
            cutoff_us = fixed_us
        else:
            cdt = _row_cutoff_utc(od, cd, ld, stage, holidays=holidays)
            if cdt is None:
                continue
            cutoff_us = int(cdt.timestamp() * 1_000_000)

        ts_ns, gains, subs, cids = seg_data[seg]
        end = int(np.searchsorted(ts_ns, cutoff_us, side="left"))
        if end == 0:
            continue

        # Collect last 20 valid open-gain rows strictly before cutoff, excluding same canonical ID.
        gain_vals: list[float] = []
        sub_vals: list[float] = []
        for j in range(end - 1, -1, -1):
            if cid and cids[j] == cid:
                continue
            g = gains[j]
            if math.isfinite(g) and len(gain_vals) < 20:
                gain_vals.append(g)
            s = subs[j]
            if math.isfinite(s) and len(sub_vals) < 20:
                sub_vals.append(s)
            if len(gain_vals) >= 20 and len(sub_vals) >= 20:
                break

        if len(gain_vals) >= 5:
            g5 = np.array(gain_vals[:5], dtype=float)
            m5[i] = float(np.mean(g5))
            g20 = np.array(gain_vals, dtype=float)
            med20[i] = float(np.median(g20))
            disc20[i] = float(np.mean(g20 < 0.0))
            std20[i] = float(np.std(g20, ddof=1))
        if len(gain_vals) >= 10:
            m10[i] = float(np.mean(gain_vals[:10]))
        if len(gain_vals) >= 20:
            m20[i] = float(np.mean(gain_vals[:20]))
        if len(sub_vals) >= 5:
            sub_med20[i] = float(np.median(sub_vals))

    out["hist_ipo_ret_mean_5"] = m5
    out["hist_ipo_ret_mean_10"] = m10
    out["hist_ipo_ret_mean_20"] = m20
    out["hist_ipo_ret_median_20"] = med20
    out["hist_ipo_discount_freq_20"] = disc20
    out["hist_ipo_ret_std_20"] = std20
    out["hist_ipo_sub_median_20"] = sub_med20
    return out


def _schedule_metrics(rows: pd.DataFrame, *, holidays: Collection[date] = ()) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per row: (bidding_days, elapsed_d1_d2, elapsed_d2_close, has_schedule_bool)."""
    n = len(rows)
    bdays = np.full(n, np.nan, dtype="float64")
    e12 = np.full(n, np.nan, dtype="float64")
    e2c = np.full(n, np.nan, dtype="float64")
    has_sched = np.zeros(n, dtype=bool)
    od_col = rows["open_date"] if "open_date" in rows.columns else [None] * n
    cd_col = rows["close_date"] if "close_date" in rows.columns else [None] * n
    ld_col = rows["listing_date"] if "listing_date" in rows.columns else [None] * n

    for i, (od, cd, ld) in enumerate(zip(od_col, cd_col, ld_col)):
        pts = cutoffs.compute_issue_cutoffs(od, cd, ld, holidays=holidays)
        close_pt = pts["close"]
        if close_pt.bidding_days is not None and not pts["pre_open"].skipped:
            has_sched[i] = True
            bdays[i] = float(close_pt.bidding_days)
            if close_pt.bidding_days >= 2:
                e12[i] = 1.0
            if close_pt.elapsed_sessions_since_prev is not None and close_pt.elapsed_sessions_since_prev > 0:
                e2c[i] = float(close_pt.elapsed_sessions_since_prev)
    return bdays, e12, e2c, has_sched


def _all_features(
    rows: pd.DataFrame,
    vocab: Vocab,
    *,
    stage: str = "close",
    history: pd.DataFrame | None = None,
    indices: pd.DataFrame | None = None,
    holidays: Collection[date] = (),
    as_of_utc: datetime | None = None,
) -> pd.DataFrame:
    """Compute every implemented feature from raw schema columns + point-in-time context/history."""
    r = rows
    out = pd.DataFrame(index=rows.index)

    # ---- A. Structure ----
    lo = _num(r["price_low"])
    hi = _num(r["price_high"])
    # Band midpoint only: never use final issue_price before close.
    out["log_price_ref"] = np.log1p(((lo + hi) / 2).where(lambda x: x > -1))
    out["price_band_width_pct"] = ((hi - lo) / lo.where(lo > 0)) * 100.0
    out.loc[(hi < lo) | lo.isna() | hi.isna(), "price_band_width_pct"] = np.nan

    out["log_issue_size_usd_m"] = _log(r["issue_size_usd_m"])
    out["log_issue_size_m"] = _log(r["issue_size_m"])
    lot = _num(r["lot_size"])
    out["lot_size"] = lot
    ticket = lot * hi
    out["log_min_retail_ticket"] = np.log1p(ticket.where((lot > 0) & (hi > 0)))
    out["fresh_issue_pct"] = _num(r["fresh_issue_pct"])
    out["ofs_pct"] = _num(r["ofs_pct"])

    # ---- Calendar ----
    listing = pd.to_datetime(r["listing_date"], errors="coerce")
    out["listing_month"] = listing.dt.month.astype("float64")
    out["listing_weekday"] = listing.dt.day_of_week.astype("float64")
    close = pd.to_datetime(r["close_date"], errors="coerce")
    out["days_close_to_listing"] = (listing - close).dt.days.astype("float64")

    # ---- D. Market Conditions ----
    for col in ("idx_ret_5d", "idx_ret_20d", "idx_vol_20d", "vix_level", "idx_ret_issue_window"):
        out[col] = _num(r[col]) if col in r.columns else np.nan

    has_10d = "idx_ret_10d" in r.columns and r["idx_ret_10d"].notna().any()
    has_dd60 = "idx_drawdown_60d" in r.columns and r["idx_drawdown_60d"].notna().any()
    if has_10d and has_dd60:
        out["idx_ret_10d"] = _num(r["idx_ret_10d"])
        out["idx_drawdown_60d"] = _num(r["idx_drawdown_60d"])
    else:
        idx_df = indices if indices is not None else (_default_indices() if "idx_ret_10d" not in r.columns else None)
        if idx_df is not None and not r.empty:
            date_col = "listing_date" if stage == "pre_listing" and "listing_date" in r.columns else "open_date"
            ext = ctx_mod.compute_extended_market_features(
                r, idx_df, date_col=date_col, cutoff_utc=as_of_utc
            )
            out["idx_ret_10d"] = _num(r["idx_ret_10d"]) if has_10d else ext["idx_ret_10d"]
            out["idx_drawdown_60d"] = _num(r["idx_drawdown_60d"]) if has_dd60 else ext["idx_drawdown_60d"]
        else:
            out["idx_ret_10d"] = _num(r["idx_ret_10d"]) if "idx_ret_10d" in r.columns else np.nan
            out["idx_drawdown_60d"] = _num(r["idx_drawdown_60d"]) if "idx_drawdown_60d" in r.columns else np.nan

    # ---- E. Historical IPO Regime ----
    if all(col in r.columns for col in HIST_REGIME_COLS):
        for col in HIST_REGIME_COLS:
            out[col] = _num(r[col])
    elif history is not None:
        reg = compute_historical_regime(r, history, stage, holidays=holidays, as_of_utc=as_of_utc)
        for col in HIST_REGIME_COLS:
            out[col] = reg[col]
    else:
        for col in HIST_REGIME_COLS:
            out[col] = np.nan

    # ---- Schedule & F. Data Quality (pre_open) ----
    bdays, e12, e2c, has_sched = _schedule_metrics(r, holidays=holidays)
    out["missing_price_band_flag"] = (lo.isna() | hi.isna()).astype("float64")
    out["missing_schedule_flag"] = (~pd.Series(has_sched, index=r.index)).astype("float64")
    if "timestamp_reliability" in r.columns:
        rel = _num(r["timestamp_reliability"])
        fallback_rel = np.where(has_sched, 0.4, 0.0)
        out["timestamp_reliability"] = rel.fillna(pd.Series(fallback_rel, index=r.index))
    else:
        out["timestamp_reliability"] = np.where(has_sched, 0.4, 0.0).astype("float64")

    # ---- B. Subscription Demand ----
    for suffix in ("", "_d1", "_d2"):
        cols = ["sub_qib", "sub_nii", "sub_retail", "sub_total"]
        if suffix == "":
            cols += ["sub_snii", "sub_bnii", "sub_employee", "sub_shareholder"]
        for col in cols:
            out[f"log_{col}{suffix}"] = _log(r[f"{col}{suffix}"])
        out[f"ratio_retail_qib{suffix}"] = _ratio(r[f"sub_retail{suffix}"], r[f"sub_qib{suffix}"])
        out[f"ratio_nii_qib{suffix}"] = _ratio(r[f"sub_nii{suffix}"], r[f"sub_qib{suffix}"])

    # ---- C. Demand Dynamics & F. Stage Data Quality ----
    qib_d1, ret_d1, tot_d1 = _num(r["sub_qib_d1"]), _num(r["sub_retail_d1"]), _num(r["sub_total_d1"])
    nii_d1 = _num(r["sub_nii_d1"])
    qib_d2, ret_d2, tot_d2 = _num(r["sub_qib_d2"]), _num(r["sub_retail_d2"]), _num(r["sub_total_d2"])
    nii_d2 = _num(r["sub_nii_d2"])
    qib_c, ret_c, tot_c = _num(r["sub_qib"]), _num(r["sub_retail"]), _num(r["sub_total"])
    nii_c = _num(r["sub_nii"])

    out["qib_vs_total_d1"] = out["log_sub_qib_d1"] - out["log_sub_total_d1"]
    out["missing_sub_qib_d1_flag"] = qib_d1.isna().astype("float64")
    obs_d1 = pd.concat([qib_d1, nii_d1, ret_d1, tot_d1], axis=1).notna().sum(axis=1).astype("float64")
    out["obs_count_day1"] = obs_d1

    out["delta_sub_total_d1_d2"] = tot_d2 - tot_d1
    out["log_growth_sub_total_d1_d2"] = out["log_sub_total_d2"] - out["log_sub_total_d1"]
    out["delta_sub_qib_d1_d2"] = qib_d2 - qib_d1
    out["log_growth_sub_qib_d1_d2"] = out["log_sub_qib_d2"] - out["log_sub_qib_d1"]
    out["delta_sub_retail_d1_d2"] = ret_d2 - ret_d1
    out["log_growth_sub_retail_d1_d2"] = out["log_sub_retail_d2"] - out["log_sub_retail_d1"]
    out["divergence_retail_qib_d1_d2"] = out["log_growth_sub_retail_d1_d2"] - out["log_growth_sub_qib_d1_d2"]
    e12_s = pd.Series(e12, index=r.index, dtype="float64")
    out["momentum_sub_total_d1_d2"] = out["log_growth_sub_total_d1_d2"] / e12_s
    out["qib_vs_total_d2"] = out["log_sub_qib_d2"] - out["log_sub_total_d2"]
    out["delta_qib_vs_total_d1_d2"] = out["qib_vs_total_d2"] - out["qib_vs_total_d1"]
    out["missing_sub_qib_d2_flag"] = qib_d2.isna().astype("float64")
    obs_d2 = obs_d1 + pd.concat([qib_d2, nii_d2, ret_d2, tot_d2], axis=1).notna().sum(axis=1).astype("float64")
    out["obs_count_day2"] = obs_d2

    bdays_s = pd.Series(bdays, index=r.index, dtype="float64")
    gap_12 = np.where(has_sched & (bdays_s >= 2), tot_d1.isna().astype("float64"), np.nan)
    out["coverage_gap_d1_d2_flag"] = gap_12

    out["delta_sub_total_d2_close"] = tot_c - tot_d2
    out["log_growth_sub_total_d2_close"] = out["log_sub_total"] - out["log_sub_total_d2"]
    out["delta_sub_qib_d2_close"] = qib_c - qib_d2
    out["log_growth_sub_qib_d2_close"] = out["log_sub_qib"] - out["log_sub_qib_d2"]
    out["delta_sub_retail_d2_close"] = ret_c - ret_d2
    out["log_growth_sub_retail_d2_close"] = out["log_sub_retail"] - out["log_sub_retail_d2"]
    out["divergence_retail_qib_d2_close"] = out["log_growth_sub_retail_d2_close"] - out["log_growth_sub_qib_d2_close"]
    e2c_s = pd.Series(e2c, index=r.index, dtype="float64")
    out["final_session_velocity_total"] = out["log_growth_sub_total_d2_close"] / e2c_s
    out["demand_accel_total"] = out["final_session_velocity_total"] - out["momentum_sub_total_d1_d2"]
    out["qib_vs_total_close"] = out["log_sub_qib"] - out["log_sub_total"]
    out["delta_qib_vs_total_d2_close"] = out["qib_vs_total_close"] - out["qib_vs_total_d2"]

    out["has_category_sub"] = r[["sub_qib", "sub_nii", "sub_retail"]].notna().any(axis=1).astype("float64")
    out["missing_sub_qib_flag"] = qib_c.isna().astype("float64")
    out["missing_sub_nii_flag"] = nii_c.isna().astype("float64")
    out["missing_sub_retail_flag"] = ret_c.isna().astype("float64")
    obs_close = obs_d2 + r[SUB_COLS].notna().sum(axis=1).astype("float64")
    out["obs_count_close"] = obs_close

    gap_count = np.where(
        has_sched,
        np.where(bdays_s >= 2, tot_d1.isna().astype("float64"), 0.0)
        + np.where(bdays_s >= 3, tot_d2.isna().astype("float64"), 0.0),
        np.nan,
    )
    out["coverage_gap_count"] = gap_count

    # ---- Categoricals ----
    sector = r["sector"]
    top = set(vocab.sectors)
    out_sector = [None if pd.isna(x) else (str(x) if str(x) in top else OTHER) for x in sector]
    out["sector"] = _categorical(out_sector, [*vocab.sectors, OTHER])
    out["market"] = _categorical([x if x in MARKETS else None for x in r["market"]], list(MARKETS))
    out["exchange"] = _categorical(
        [None if pd.isna(x) else (str(x) if str(x) in vocab.exchanges else None) for x in r["exchange"]],
        list(vocab.exchanges),
    )
    return out


def design(
    rows: pd.DataFrame,
    stage: str,
    vocab: Vocab,
    *,
    history: pd.DataFrame | None = None,
    indices: pd.DataFrame | None = None,
    holidays: Collection[date] = (),
    as_of_utc: datetime | None = None,
) -> pd.DataFrame:
    """The model's input matrix for one stage: columns exactly stage_features(stage), in that order."""
    feats = stage_features(stage)
    full = _all_features(
        rows, vocab, stage=stage, history=history, indices=indices, holidays=holidays, as_of_utc=as_of_utc
    )
    return full[feats]


def build_features(
    rows: pd.DataFrame,
    cutoff_stage: str,
    vocab: Vocab,
    *,
    history: pd.DataFrame | None = None,
    indices: pd.DataFrame | None = None,
    holidays: Collection[date] = (),
    as_of_utc: datetime | None = None,
) -> pd.DataFrame:
    """Build point-in-time feature matrix for any of the 5 cutoff stages (mapping `pre_listing` to `close` features)."""
    if cutoff_stage not in CUTOFF_STAGES:
        raise ValueError(f"unknown cutoff stage {cutoff_stage!r}; expected one of {CUTOFF_STAGES}")
    model_stage = "close" if cutoff_stage == "pre_listing" else cutoff_stage
    feats = stage_features(model_stage)
    registry.validate_stage_eligibility(cutoff_stage, feats)
    full = _all_features(
        rows, vocab, stage=cutoff_stage, history=history, indices=indices, holidays=holidays, as_of_utc=as_of_utc
    )
    return full[feats]


def asof_expand(
    df: pd.DataFrame,
    *,
    history: pd.DataFrame | None = None,
    indices: pd.DataFrame | None = None,
    holidays: Collection[date] = (),
) -> pd.DataFrame:
    """One row per IPO per stage. Columns of later stages are set to NaN, so a stage cannot see the future.

    When `history` is supplied, strictly causal segment-isolated historical IPO regime features are precomputed
    per `(row, stage)` using only outcomes with `listing_open_utc < cutoff_utc`. When `indices` is supplied (or
    available on disk), extended pre-open market context (`idx_ret_10d`, `idx_drawdown_60d`) is attached.
    """
    base = df
    idx_df = indices if indices is not None else _default_indices()
    if idx_df is not None and ("idx_ret_10d" not in base.columns or "idx_drawdown_60d" not in base.columns):
        ext = ctx_mod.compute_extended_market_features(base, idx_df, date_col="open_date")
        base = base.copy()
        if "idx_ret_10d" not in base.columns:
            base["idx_ret_10d"] = ext["idx_ret_10d"]
        if "idx_drawdown_60d" not in base.columns:
            base["idx_drawdown_60d"] = ext["idx_drawdown_60d"]

    parts = []
    for i, stage in enumerate(STAGES):
        part = base.copy()
        later = [c for s in STAGES[i + 1:] for c in STAGE_RAW[s] if c in part.columns]
        if later:
            part[later] = np.nan
        if history is not None:
            reg = compute_historical_regime(part, history, stage, holidays=holidays)
            for col in HIST_REGIME_COLS:
                part[col] = reg[col]
        part["as_of"] = pd.Categorical([stage] * len(part), categories=list(STAGES))
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def make_xy(
    df: pd.DataFrame,
    target: str,
    vocab: Vocab | None = None,
    *,
    history: pd.DataFrame | None = None,
    indices: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """Design matrix and target for the rows of one stage (df has a single as_of), dropping rows without target."""
    stages = sorted(set(df["as_of"].astype(str)))
    if len(stages) != 1:
        raise ValueError(f"make_xy needs rows of one stage, got {stages}")
    vocab = vocab or fit_vocab(df)
    keep = df[target].notna()
    rows = df.loc[keep]
    return design(rows, stages[0], vocab, history=history, indices=indices), rows[target].astype(float)


def _finite(value: object) -> bool:
    return value is not None and isinstance(value, (int, float)) and math.isfinite(float(value))


def _opt(value: object) -> float:
    return float(value) if _finite(value) else math.nan


def _day(value: date | None) -> pd.Timestamp:
    return pd.NaT if value is None else pd.Timestamp(value)


def live_raw_row(live: LiveIPO, context: Mapping[str, float] | None = None) -> dict:
    """Schema-shaped raw values for one live IPO. Fields the live feed does not carry remain missing, not guessed."""
    ctx = dict(context) if context else {}
    row: dict = {c: math.nan for c in (*ISSUE_COLS, *SUB_COLS, *SUB_DAY_COLS, *ctx_mod.EXTENDED_CONTEXT_COLS)}
    exch = getattr(live, "exchange", "") or None
    row.update({
        "ipo_id": live.ipo_id,
        "market": live.market,
        "exchange": exch,
        "sector": None,
        "open_date": _day(live.open_date),
        "close_date": _day(live.close_date),
        "listing_date": _day(live.listing_date),
        "price_low": _opt(live.price_low),
        "price_high": _opt(live.price_high),
        "issue_price": _opt(live.issue_price),
        "lot_size": _opt(live.lot_size),
        "issue_size_m": _opt(live.issue_size_m),
        "fresh_issue_pct": _opt(live.fresh_issue_pct),
        "ofs_pct": _opt(100 - live.fresh_issue_pct) if _finite(live.fresh_issue_pct) else math.nan,
    })
    has_sched = live.open_date is not None and live.close_date is not None
    prov = (getattr(live, "provenance", None) or {}).get("timestamp_provenance")
    if prov is None:
        if any(s.source_timestamp is not None for s in live.sub.values()):
            prov = "source_and_observed"
        elif any(s.fetched_at is not None for s in live.sub.values()):
            prov = "observed_only"
    row["timestamp_reliability"] = cutoffs.timestamp_reliability_score(prov, has_schedule=has_sched)

    for key in SUB_COLS:
        sourced = live.sub.get(key)
        row[key] = _opt(sourced.value) if sourced is not None else math.nan
    for day, values in live.sub_by_day.items():
        for key, value in values.items():
            if f"{key}_d{day}" in row:
                row[f"{key}_d{day}"] = _opt(value)
    for key in ctx_mod.EXTENDED_CONTEXT_COLS:
        row[key] = _opt(ctx.get(key))
    return row


def live_to_row(
    live: LiveIPO,
    as_of: str,
    vocab: Vocab,
    context: Mapping[str, float] | None = None,
    *,
    history: pd.DataFrame | None = None,
    indices: pd.DataFrame | None = None,
    holidays: Collection[date] = (),
    as_of_utc: datetime | None = None,
) -> pd.DataFrame:
    """One-row design matrix for a live IPO at `as_of`: identical columns, order, and transforms as training."""
    raw = pd.DataFrame([live_raw_row(live, context)])
    if as_of == "pre_listing":
        return build_features(
            raw, as_of, vocab, history=history, indices=indices, holidays=holidays, as_of_utc=as_of_utc
        )
    return design(raw, as_of, vocab, history=history, indices=indices, holidays=holidays, as_of_utc=as_of_utc)


def replay_to_row(
    *,
    ipo_id: str,
    market: str,
    company: str,
    events: Iterable[Mapping[str, object]] | pd.DataFrame,
    stage: str,
    vocab: Vocab,
    as_of_utc: datetime,
    context: Mapping[str, float] | None = None,
    history: pd.DataFrame | None = None,
    indices: pd.DataFrame | None = None,
    symbol: str = "",
    exchange: str = "",
    open_date: date | None = None,
    close_date: date | None = None,
    allotment_date: date | None = None,
    listing_date: date | None = None,
    price_low: float | None = None,
    price_high: float | None = None,
    issue_price: float | None = None,
    lot_size: int | None = None,
    issue_size_m: float | None = None,
    fresh_issue_pct: float | None = None,
    holidays: Collection[date] = (),
) -> tuple[pd.DataFrame, cutoffs.ReplayQuality]:
    """Replay snapshot events strictly at `as_of_utc` and build the exact parity feature vector."""
    live, quality = cutoffs.replay_snapshots_as_of(
        events,
        ipo_id=ipo_id,
        market=market,
        company=company,
        as_of_utc=as_of_utc,
        symbol=symbol,
        exchange=exchange,
        open_date=open_date,
        close_date=close_date,
        allotment_date=allotment_date,
        listing_date=listing_date,
        price_low=price_low,
        price_high=price_high,
        issue_price=issue_price,
        lot_size=lot_size,
        issue_size_m=issue_size_m,
        fresh_issue_pct=fresh_issue_pct,
        holidays=holidays,
    )
    row = live_to_row(
        live,
        stage,
        vocab,
        context=context,
        history=history,
        indices=indices,
        holidays=holidays,
        as_of_utc=as_of_utc,
    )
    return row, quality
