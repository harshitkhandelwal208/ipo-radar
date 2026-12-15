"""Versioned experimental feature-group registry and fold-safe eligibility filtering (Task 07B).

Maps all 86 implemented point-in-time features from `registry.py` into disjoint groups F0..F5
and combined F6, enforces training-fold-only coverage/constant filtering (`10%/25%/50%/75%`),
flags live-inference availability gaps, and provides leakage-free linear stabilization transforms.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ipo_radar.model import features as F, registry

FEATURE_GROUP_SCHEMA_VERSION = "2026.07b-v1"

LIVE_EXCLUDED_FEATURES: dict[str, str] = {
    "sector": "Absent (NaN) in live NSE/Chittorgarh feeds and 0% in 2025-2026 historical India rows.",
    "idx_ret_issue_window": "Unavailable (NaN) during live closing afternoon prior to market EOD settlement.",
    "log_issue_size_usd_m": "US-only USD issue size (0.0% historical and live coverage in India).",
}

RAW_DELTA_COLS: tuple[str, ...] = (
    "delta_sub_total_d1_d2",
    "delta_sub_qib_d1_d2",
    "delta_sub_retail_d1_d2",
    "delta_sub_total_d2_close",
    "delta_sub_qib_d2_close",
    "delta_sub_retail_d2_close",
    "final_session_velocity_total",
    "demand_accel_total",
)

RAW_RATIO_COLS: tuple[str, ...] = (
    "ratio_retail_qib_d1",
    "ratio_nii_qib_d1",
    "ratio_retail_qib_d2",
    "ratio_nii_qib_d2",
    "ratio_retail_qib",
    "ratio_nii_qib",
)


@dataclass(frozen=True)
class FeatureGroupSpec:
    """Definition of one experimental feature group."""

    code: str
    name: str
    families: tuple[str, ...]
    description: str


GROUP_SPECS: tuple[FeatureGroupSpec, ...] = (
    FeatureGroupSpec("F0", "Basic IPO structure", ("structure", "calendar", "identity"),
                     "Offer size, price band, lot size, fresh/OFS %, calendar timetable, and identity."),
    FeatureGroupSpec("F1", "Subscription demand", ("subscription",),
                     "Category-wise log1p subscription multiples and QIB ratios at active stages."),
    FeatureGroupSpec("F2", "Subscription dynamics", ("demand_dynamics",),
                     "Absolute deltas, log growth, divergence, QIB share shifts, velocity, and acceleration."),
    FeatureGroupSpec("F3", "Market context", ("market_conditions",),
                     "Pre-open index returns (5/10/20d), volatility, 60d drawdown, VIX, and issue-window return."),
    FeatureGroupSpec("F4", "Historical IPO regime", ("historical_regime",),
                     "Strictly causal segment-isolated trailing completed IPO return/discount/demand stats."),
    FeatureGroupSpec("F5", "Data completeness & missingness", ("data_quality",),
                     "Missingness indicators, schedule/band flags, timestamp reliability, obs counts, gaps."),
    FeatureGroupSpec("F6", "Combined eligible features",
                     ("structure", "calendar", "identity", "subscription", "demand_dynamics",
                      "market_conditions", "historical_regime", "data_quality"),
                     "Full union of implemented point-in-time features (F0..F5)."),
)
GROUP_MAP: dict[str, FeatureGroupSpec] = {g.code: g for g in GROUP_SPECS}
BASE_GROUPS: tuple[str, ...] = ("F0", "F1", "F2", "F3", "F4", "F5")


def group_features(groups: str | Sequence[str], *, stage: str | None = None) -> list[str]:
    """Return ordered implemented features belonging to `groups` and permitted at `stage`."""
    codes = (groups,) if isinstance(groups, str) else tuple(groups)
    allowed_families: set[str] = set()
    for code in codes:
        if code not in GROUP_MAP:
            raise ValueError(f"unknown feature group {code!r}; expected one of {tuple(GROUP_MAP)}")
        allowed_families.update(GROUP_MAP[code].families)

    eligible = set(registry.implemented_features(stage))
    ordered = [
        spec.name
        for spec in registry.FEATURE_REGISTRY.values()
        if spec.status == "implemented" and spec.name in eligible and spec.family in allowed_families
    ]
    if stage is not None:
        registry.validate_stage_eligibility(stage, ordered)
    return ordered


def live_compatible_features(features: Sequence[str]) -> list[str]:
    """Drop features unavailable during live closing inference (`sector`, `idx_ret_issue_window`, `log_issue_size_usd_m`)."""
    return [f for f in features if f not in LIVE_EXCLUDED_FEATURES]


def select_fold_features(
    X_tr: pd.DataFrame,
    candidate_features: Sequence[str],
    *,
    min_coverage: float = 0.0,
) -> list[str]:
    """Select active non-constant features strictly inside a training fold using `min_coverage`.

    Never inspects evaluation/test rows. Features with zero non-null values or <= 1 unique non-null
    value in `X_tr` are removed alongside features below `min_coverage`.
    """
    if X_tr.empty:
        return []
    if not 0.0 <= min_coverage <= 1.0:
        raise ValueError(f"min_coverage must be in [0, 1], got {min_coverage}")
    selected: list[str] = []
    for col in candidate_features:
        if col not in X_tr.columns:
            continue
        s = X_tr[col]
        cov = float(s.notna().mean())
        if cov <= 0.0 or cov < min_coverage:
            continue
        if int(s.dropna().nunique()) <= 1:
            continue
        selected.append(col)
    return selected


def apply_linear_stabilization(
    X: pd.DataFrame,
    *,
    stabilize_deltas: bool = True,
    stabilize_ratios: bool = True,
) -> pd.DataFrame:
    """Deterministic row-wise `signed_log1p` and `log1p(ratio)` stabilization with zero data-dependent state."""
    out = X.copy()
    if stabilize_deltas:
        for col in RAW_DELTA_COLS:
            if col in out.columns:
                vals = pd.to_numeric(out[col], errors="coerce").to_numpy(dtype=float)
                out[col] = np.where(np.isfinite(vals), np.sign(vals) * np.log1p(np.abs(vals)), np.nan)
    if stabilize_ratios:
        for col in RAW_RATIO_COLS:
            if col in out.columns:
                vals = pd.to_numeric(out[col], errors="coerce").to_numpy(dtype=float)
                out[col] = np.where(np.isfinite(vals), np.log1p(np.maximum(vals, 0.0)), np.nan)
    return out


def verify_partition() -> dict[str, int]:
    """Verify F0..F5 form an exact disjoint partition of all 86 implemented features in F6."""
    seen: list[str] = []
    counts: dict[str, int] = {}
    for code in BASE_GROUPS:
        feats = group_features(code)
        counts[code] = len(feats)
        seen.extend(feats)
    f6 = group_features("F6")
    assert len(seen) == len(set(seen)), "overlapping features across F0..F5"
    assert set(seen) == set(f6) == set(registry.implemented_features()), "feature-group partition mismatch"
    counts["F6"] = len(f6)
    return counts
