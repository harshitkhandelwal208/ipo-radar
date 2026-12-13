"""Versioned feature registry and stage-eligibility validator for IPO Radar.

Every candidate feature (implemented or deferred) is documented with its dtype, mathematical definition,
source, unit, earliest availability, permitted prediction stages, missing-value policy, historical coverage,
and leakage risk. `validate_stage_eligibility` enforces that deferred, unknown, or future-stage features
can never enter a prediction or training design matrix.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from ipo_radar.model.cutoffs import CUTOFF_STAGES

FEATURE_SCHEMA_VERSION = "2026.06-v2"

_PRE_OPEN_PERMITTED = ("pre_open", "day1", "day2", "close", "pre_listing")
_DAY1_PERMITTED = ("day1", "day2", "close", "pre_listing")
_DAY2_PERMITTED = ("day2", "close", "pre_listing")
_CLOSE_PERMITTED = ("close", "pre_listing")


class FeatureEligibilityError(ValueError):
    """Raised when a feature is unknown, deferred, or not permitted at a prediction stage."""


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    family: str
    importance_group: str
    dtype: str
    definition: str
    source: str
    unit: str
    earliest_availability: str
    permitted_stages: tuple[str, ...]
    missing_policy: str
    historical_coverage: str
    leakage_risk: str
    status: str = "implemented"      # "implemented" | "deferred"
    defer_reason: str | None = None


def _spec(
    name: str,
    family: str,
    group: str,
    dtype: str,
    definition: str,
    source: str,
    unit: str,
    earliest: str,
    permitted: tuple[str, ...],
    missing_policy: str,
    coverage: str,
    leakage_risk: str,
) -> FeatureSpec:
    return FeatureSpec(
        name=name, family=family, importance_group=group, dtype=dtype, definition=definition,
        source=source, unit=unit, earliest_availability=earliest, permitted_stages=permitted,
        missing_policy=missing_policy, historical_coverage=coverage, leakage_risk=leakage_risk,
        status="implemented", defer_reason=None,
    )


def _deferred(
    name: str,
    family: str,
    group: str,
    dtype: str,
    definition: str,
    source: str,
    unit: str,
    earliest: str,
    coverage: str,
    leakage_risk: str,
    reason: str,
) -> FeatureSpec:
    return FeatureSpec(
        name=name, family=family, importance_group=group, dtype=dtype, definition=definition,
        source=source, unit=unit, earliest_availability=earliest, permitted_stages=(),
        missing_policy="unavailable_deferred", historical_coverage=coverage, leakage_risk=leakage_risk,
        status="deferred", defer_reason=reason,
    )


def _build_registry() -> dict[str, FeatureSpec]:
    items: list[FeatureSpec] = [
        # ---- A. IPO Structure (pre_open+) ----------------------------------------------------------
        _spec(
            "log_issue_size_usd_m", "structure", "issue", "float64",
            "log1p(issue_size_usd_m) when > -1 else NaN",
            "ipos.audited-v2 / global_ipos", "log1p(USD millions)", "pre_open", _PRE_OPEN_PERMITTED,
            "keep_nan_never_zero", "US ~90.6%; India 0.0% (INR reported in log_issue_size_m)",
            "Low if gross size comes from RHP; historical FX conversion uses listing date.",
        ),
        _spec(
            "log_issue_size_m", "structure", "issue", "float64",
            "log1p(issue_size_m) when > -1 else NaN",
            "ipos.audited-v2 / nse+chittorgarh", "log1p(local currency millions)", "pre_open", _PRE_OPEN_PERMITTED,
            "keep_nan_never_zero", "IN_MAIN 90.9%, IN_SME 99.7%, US 90.6%, HK 99.1%",
            "Low when based on prospectus upper-band offer size; post-greenshoe changes excluded.",
        ),
        _spec(
            "log_price_ref", "structure", "issue", "float64",
            "log1p((price_low + price_high) / 2) using pre-open price band midpoint only",
            "ipos.audited-v2 / nse+chittorgarh", "log1p(currency/share)", "pre_open", _PRE_OPEN_PERMITTED,
            "keep_nan_never_zero", "IN_MAIN 40.2%, IN_SME 8.4%, live feeds ~100%",
            "Strictly band-only (never final issue_price) to prevent post-close price-setting leakage.",
        ),
        _spec(
            "price_band_width_pct", "structure", "issue", "float64",
            "100 * (price_high - price_low) / price_low when price_low > 0 and both bounds exist (0.0 for fixed price)",
            "ipos.audited-v2 / nse+chittorgarh", "percent", "pre_open", _PRE_OPEN_PERMITTED,
            "keep_nan_never_zero", "IN_MAIN 40.2%, IN_SME 8.4%, live feeds ~100%",
            "Zero leakage: price band is published in RHP/exchange notice before bidding opens.",
        ),
        _spec(
            "lot_size", "structure", "issue", "float64",
            "Minimum bid quantity in equity shares",
            "ipos.audited-v2 / nse+chittorgarh", "shares", "pre_open", _PRE_OPEN_PERMITTED,
            "keep_nan_never_zero", "IN_MAIN 71.7%, IN_SME 93.7%, HK 100.0%",
            "Zero leakage: fixed before bidding opens.",
        ),
        _spec(
            "log_min_retail_ticket", "structure", "issue", "float64",
            "log1p(lot_size * price_high) when both > 0",
            "ipos.audited-v2 / nse+chittorgarh", "log1p(local currency)", "pre_open", _PRE_OPEN_PERMITTED,
            "keep_nan_never_zero", "IN_MAIN ~40.2%, IN_SME ~8.4%, live feeds ~100%",
            "Zero leakage: uses lot size and upper price band published pre-open.",
        ),
        _spec(
            "fresh_issue_pct", "structure", "issue", "float64",
            "Share of total issue proceeds raised as fresh equity (0-100)",
            "ipos.audited-v2 / nse+chittorgarh", "percent", "pre_open", _PRE_OPEN_PERMITTED,
            "keep_nan_never_zero", "IN_MAIN 57.9%, IN_SME 19.0%, live feeds ~100%",
            "Zero leakage: disclosed in prospectus prior to open.",
        ),
        _spec(
            "ofs_pct", "structure", "issue", "float64",
            "Offer-for-sale share (0-100; derived 100 - fresh_issue_pct in live when fresh_issue_pct is known)",
            "ipos.audited-v2 / nse+chittorgarh", "percent", "pre_open", _PRE_OPEN_PERMITTED,
            "keep_nan_never_zero", "IN_MAIN 12.9%, IN_SME 4.0%, live feeds ~100%",
            "Zero leakage: disclosed in prospectus prior to open.",
        ),

        # ---- Calendar & Identity (pre_open+) -------------------------------------------------------
        _spec(
            "listing_month", "calendar", "calendar", "float64",
            "Calendar month (1..12) of scheduled listing_date",
            "ipos.audited-v2 / nse+chittorgarh", "month (1-12)", "pre_open", _PRE_OPEN_PERMITTED,
            "keep_nan_never_zero", "All markets 100.0%",
            "Low: tentative listing date is published in RHP timetable; minor shift if listing is delayed.",
        ),
        _spec(
            "listing_weekday", "calendar", "calendar", "float64",
            "Day of week (0=Mon..6=Sun) of scheduled listing_date",
            "ipos.audited-v2 / nse+chittorgarh", "weekday (0-6)", "pre_open", _PRE_OPEN_PERMITTED,
            "keep_nan_never_zero", "All markets 100.0%",
            "Low: tentative timetable known pre-open.",
        ),
        _spec(
            "days_close_to_listing", "calendar", "calendar", "float64",
            "(listing_date - close_date).days when both dates exist",
            "ipos.audited-v2 / nse+chittorgarh", "calendar days", "pre_open", _PRE_OPEN_PERMITTED,
            "keep_nan_never_zero", "IN_MAIN 71.7%, IN_SME 46.7%",
            "Moderate historical caveat: backfilled dates may reflect actual rather than tentative listing date.",
        ),
        _spec(
            "market", "identity", "identity", "category",
            "Market/segment identifier (IN_MAIN, IN_SME, US, HK, OTHER)",
            "ipos.audited-v2 / nse+chittorgarh", "category", "pre_open", _PRE_OPEN_PERMITTED,
            "keep_nan_categorical", "All markets 100.0%",
            "Zero leakage: structural exchange segment.",
        ),
        _spec(
            "exchange", "identity", "identity", "category",
            "Normalized exchange token fitted on training fold vocabulary only",
            "ipos.audited-v2 / nse+chittorgarh", "category", "pre_open", _PRE_OPEN_PERMITTED,
            "keep_nan_categorical", "IN_MAIN/IN_SME 42.8% combined (live NSE/Chittorgarh populated)",
            "Vocabulary fitted strictly on training fold to prevent unseen-exchange leakage.",
        ),
        _spec(
            "sector", "identity", "identity", "category",
            "Industry sector mapped to training-fold top-N vocabulary (unseen -> 'other', missing -> NaN)",
            "ipos.audited-v2", "category", "pre_open", _PRE_OPEN_PERMITTED,
            "keep_nan_categorical", "IN_MAIN 40.3%, IN_SME 35.8% (0% in 2025-2026 & live feeds)",
            "Top-N vocabulary fitted strictly on training fold; missing live stays NaN.",
        ),

        # ---- D. Market Conditions (pre_open+, and issue_window at close+) --------------------------
        _spec(
            "idx_ret_5d", "market_conditions", "market_context", "float64",
            "100 * (close[t-1] / close[t-6] - 1) over benchmark trading sessions strictly before open_date",
            "indices.parquet / NSE allIndices", "percent", "pre_open", _PRE_OPEN_PERMITTED,
            "keep_nan_never_zero", "IN_MAIN 71.8%, IN_SME 46.9%",
            "Strictly uses completed closes before open_date (< open_date); never uses open_date close.",
        ),
        _spec(
            "idx_ret_10d", "market_conditions", "market_context", "float64",
            "100 * (close[t-1] / close[t-11] - 1) over benchmark trading sessions strictly before open_date",
            "indices.parquet / NSE allIndices", "percent", "pre_open", _PRE_OPEN_PERMITTED,
            "keep_nan_never_zero", "IN_MAIN ~71.8%, IN_SME ~46.9% (computed from indices.parquet)",
            "Strictly uses completed closes before open_date (< open_date).",
        ),
        _spec(
            "idx_ret_20d", "market_conditions", "market_context", "float64",
            "100 * (close[t-1] / close[t-21] - 1) over benchmark trading sessions strictly before open_date",
            "indices.parquet / NSE allIndices", "percent", "pre_open", _PRE_OPEN_PERMITTED,
            "keep_nan_never_zero", "IN_MAIN 71.8%, IN_SME 46.9%",
            "Strictly uses completed closes before open_date (< open_date).",
        ),
        _spec(
            "idx_vol_20d", "market_conditions", "market_context", "float64",
            "Sample std of last 20 daily log returns before open_date * sqrt(252) * 100",
            "indices.parquet / NSE allIndices", "annualized percent", "pre_open", _PRE_OPEN_PERMITTED,
            "keep_nan_never_zero", "IN_MAIN 71.8%, IN_SME 46.9%",
            "Strictly uses completed closes before open_date.",
        ),
        _spec(
            "idx_drawdown_60d", "market_conditions", "market_context", "float64",
            "100 * (close[t-1] / max(close[t-60..t-1]) - 1) strictly before open_date (<= 0.0)",
            "indices.parquet / NSE allIndices", "percent", "pre_open", _PRE_OPEN_PERMITTED,
            "keep_nan_never_zero", "IN_MAIN ~71.8%, IN_SME ~46.9% (computed from indices.parquet)",
            "Strictly uses completed closes before open_date.",
        ),
        _spec(
            "vix_level", "market_conditions", "market_context", "float64",
            "Volatility index close (INDIAVIX / VIX) on last trading day strictly before open_date",
            "indices.parquet / NSE allIndices", "index points", "pre_open", _PRE_OPEN_PERMITTED,
            "keep_nan_never_zero", "IN_MAIN 69.7%, IN_SME 46.9%",
            "Strictly uses completed closes before open_date.",
        ),
        _spec(
            "idx_ret_issue_window", "market_conditions", "market_context", "float64",
            "100 * (close_on_or_before(close_date) / close_before(open_date) - 1)",
            "indices.parquet", "percent", "close", _CLOSE_PERMITTED,
            "keep_nan_never_zero", "IN_MAIN 71.7%, IN_SME 46.6% (NaN live on closing afternoon before EOD)",
            "Contains market moves during bidding; strictly excluded from pre_open, day1, and day2.",
        ),

        # ---- E. Historical IPO Regime (pre_open+, strictly causal & segment-isolated) ---------------
        _spec(
            "hist_ipo_ret_mean_5", "historical_regime", "historical_regime", "float64",
            "Mean list_open_gain_pct of previous 5 same-segment IPOs with listing_open_utc < cutoff_utc",
            "ipos.audited-v2 (causal history)", "percent", "pre_open", _PRE_OPEN_PERMITTED,
            "keep_nan_never_zero", "Requires >= 5 completed same-segment IPOs and known cutoff",
            "Strictly isolated by segment (IN_MAIN vs IN_SME) and listing_open_utc < cutoff_utc; never sees own outcome.",
        ),
        _spec(
            "hist_ipo_ret_mean_10", "historical_regime", "historical_regime", "float64",
            "Mean list_open_gain_pct of previous 10 same-segment IPOs with listing_open_utc < cutoff_utc",
            "ipos.audited-v2 (causal history)", "percent", "pre_open", _PRE_OPEN_PERMITTED,
            "keep_nan_never_zero", "Requires >= 10 completed same-segment IPOs and known cutoff",
            "Strictly isolated by segment and listing_open_utc < cutoff_utc.",
        ),
        _spec(
            "hist_ipo_ret_mean_20", "historical_regime", "historical_regime", "float64",
            "Mean list_open_gain_pct of previous 20 same-segment IPOs with listing_open_utc < cutoff_utc",
            "ipos.audited-v2 (causal history)", "percent", "pre_open", _PRE_OPEN_PERMITTED,
            "keep_nan_never_zero", "Requires >= 20 completed same-segment IPOs and known cutoff",
            "Strictly isolated by segment and listing_open_utc < cutoff_utc.",
        ),
        _spec(
            "hist_ipo_ret_median_20", "historical_regime", "historical_regime", "float64",
            "Median list_open_gain_pct of up to 20 prior completed same-segment IPOs (min 5)",
            "ipos.audited-v2 (causal history)", "percent", "pre_open", _PRE_OPEN_PERMITTED,
            "keep_nan_never_zero", "Requires >= 5 completed same-segment IPOs and known cutoff",
            "Strictly isolated by segment and listing_open_utc < cutoff_utc.",
        ),
        _spec(
            "hist_ipo_discount_freq_20", "historical_regime", "historical_regime", "float64",
            "Share of up to 20 prior completed same-segment IPOs with list_open_gain_pct < 0 (min 5)",
            "ipos.audited-v2 (causal history)", "proportion [0, 1]", "pre_open", _PRE_OPEN_PERMITTED,
            "keep_nan_never_zero", "Requires >= 5 completed same-segment IPOs and known cutoff",
            "Strictly isolated by segment and listing_open_utc < cutoff_utc.",
        ),
        _spec(
            "hist_ipo_ret_std_20", "historical_regime", "historical_regime", "float64",
            "Sample std (ddof=1) of list_open_gain_pct over up to 20 prior completed same-segment IPOs (min 5)",
            "ipos.audited-v2 (causal history)", "percent", "pre_open", _PRE_OPEN_PERMITTED,
            "keep_nan_never_zero", "Requires >= 5 completed same-segment IPOs and known cutoff",
            "Strictly isolated by segment and listing_open_utc < cutoff_utc.",
        ),
        _spec(
            "hist_ipo_sub_median_20", "historical_regime", "historical_regime", "float64",
            "Median log1p(sub_total) over up to 20 prior completed same-segment IPOs (min 5)",
            "ipos.audited-v2 (causal history)", "log1p(x)", "pre_open", _PRE_OPEN_PERMITTED,
            "keep_nan_never_zero", "Requires >= 5 completed same-segment IPOs with sub_total and known cutoff",
            "Uses only completed IPOs listed before cutoff_utc so ongoing concurrent IPOs cannot leak.",
        ),

        # ---- F. Data Quality (pre_open+) -----------------------------------------------------------
        _spec(
            "missing_price_band_flag", "data_quality", "data_quality", "float64",
            "1.0 if price_low or price_high is missing, else 0.0",
            "ipos.audited-v2 / live feed", "binary {0, 1}", "pre_open", _PRE_OPEN_PERMITTED,
            "never_nan_derived_from_presence", "All markets 100.0%",
            "Zero leakage: reflects pre-open input availability.",
        ),
        _spec(
            "missing_schedule_flag", "data_quality", "data_quality", "float64",
            "1.0 if open_date or close_date is missing, else 0.0",
            "ipos.audited-v2 / live feed", "binary {0, 1}", "pre_open", _PRE_OPEN_PERMITTED,
            "never_nan_derived_from_presence", "All markets 100.0%",
            "Zero leakage: reflects schedule metadata availability.",
        ),
        _spec(
            "timestamp_reliability", "data_quality", "data_quality", "float64",
            "Provenance score: 1.0 source_and_observed, 0.7 observed_only, 0.4 historical schedule, 0.0 unknown",
            "cutoffs / snapshot provenance", "score [0, 1]", "pre_open", _PRE_OPEN_PERMITTED,
            "never_nan_default_0", "All markets 100.0% (0.0/0.4 historical; 0.7/1.0 live v2)",
            "Low: indicates historical vs live timestamp provenance.",
        ),

        # ---- B/C/F. Day 1 Subscription, Dynamics, Quality (day1+) ----------------------------------
        _spec("log_sub_qib_d1", "subscription", "subscription", "float64", "log1p(sub_qib_d1)",
              "ipos.audited-v2 / snapshots", "log1p(x)", "day1", _DAY1_PERMITTED,
              "keep_nan_never_zero", "IN_MAIN 28.4%, IN_SME 3.4%", "Excluded from pre_open."),
        _spec("log_sub_nii_d1", "subscription", "subscription", "float64", "log1p(sub_nii_d1)",
              "ipos.audited-v2 / snapshots", "log1p(x)", "day1", _DAY1_PERMITTED,
              "keep_nan_never_zero", "IN_MAIN ~30%, IN_SME ~8%", "Excluded from pre_open."),
        _spec("log_sub_retail_d1", "subscription", "subscription", "float64", "log1p(sub_retail_d1)",
              "ipos.audited-v2 / snapshots", "log1p(x)", "day1", _DAY1_PERMITTED,
              "keep_nan_never_zero", "IN_MAIN ~37%, IN_SME ~31%", "Excluded from pre_open."),
        _spec("log_sub_total_d1", "subscription", "subscription", "float64", "log1p(sub_total_d1)",
              "ipos.audited-v2 / snapshots", "log1p(x)", "day1", _DAY1_PERMITTED,
              "keep_nan_never_zero", "IN_MAIN 39.3%, IN_SME 31.6%", "Excluded from pre_open."),
        _spec("ratio_retail_qib_d1", "subscription", "subscription", "float64", "sub_retail_d1 / sub_qib_d1 (qib > 0)",
              "ipos.audited-v2 / snapshots", "ratio", "day1", _DAY1_PERMITTED,
              "keep_nan_never_zero", "IN_MAIN 25.9%, IN_SME 3.4%", "Excluded from pre_open; NaN on 0 QIB."),
        _spec("ratio_nii_qib_d1", "subscription", "subscription", "float64", "sub_nii_d1 / sub_qib_d1 (qib > 0)",
              "ipos.audited-v2 / snapshots", "ratio", "day1", _DAY1_PERMITTED,
              "keep_nan_never_zero", "IN_MAIN ~25%, IN_SME ~3%", "Excluded from pre_open; NaN on 0 QIB."),
        _spec("qib_vs_total_d1", "demand_dynamics", "demand_dynamics", "float64",
              "log1p(sub_qib_d1) - log1p(sub_total_d1)",
              "ipos.audited-v2 / snapshots", "log-difference", "day1", _DAY1_PERMITTED,
              "keep_nan_never_zero", "IN_MAIN ~28%, IN_SME ~3.4%", "Safe at day1; zero-safe."),
        _spec("missing_sub_qib_d1_flag", "data_quality", "data_quality", "float64",
              "1.0 if sub_qib_d1 is NaN else 0.0",
              "ipos.audited-v2 / snapshots", "binary {0, 1}", "day1", _DAY1_PERMITTED,
              "never_nan_derived_from_presence", "All rows 100%", "Safe at day1+."),
        _spec("obs_count_day1", "data_quality", "data_quality", "float64",
              "Count of non-null Day-1 category readings among (qib, nii, retail, total)",
              "ipos.audited-v2 / snapshots", "count (0-4)", "day1", _DAY1_PERMITTED,
              "never_nan_derived_from_presence", "All rows 100%", "Safe at day1+."),

        # ---- B/C/F. Day 2 Subscription, Dynamics, Quality (day2+) ----------------------------------
        _spec("log_sub_qib_d2", "subscription", "subscription", "float64", "log1p(sub_qib_d2)",
              "ipos.audited-v2 / snapshots", "log1p(x)", "day2", _DAY2_PERMITTED,
              "keep_nan_never_zero", "IN_MAIN 35.6%, IN_SME 4.8%", "Excluded from pre_open and day1."),
        _spec("log_sub_nii_d2", "subscription", "subscription", "float64", "log1p(sub_nii_d2)",
              "ipos.audited-v2 / snapshots", "log1p(x)", "day2", _DAY2_PERMITTED,
              "keep_nan_never_zero", "IN_MAIN ~36%, IN_SME ~6%", "Excluded from pre_open and day1."),
        _spec("log_sub_retail_d2", "subscription", "subscription", "float64", "log1p(sub_retail_d2)",
              "ipos.audited-v2 / snapshots", "log1p(x)", "day2", _DAY2_PERMITTED,
              "keep_nan_never_zero", "IN_MAIN ~38%, IN_SME ~32%", "Excluded from pre_open and day1."),
        _spec("log_sub_total_d2", "subscription", "subscription", "float64", "log1p(sub_total_d2)",
              "ipos.audited-v2 / snapshots", "log1p(x)", "day2", _DAY2_PERMITTED,
              "keep_nan_never_zero", "IN_MAIN 39.9%, IN_SME 31.9%", "Excluded from pre_open and day1."),
        _spec("ratio_retail_qib_d2", "subscription", "subscription", "float64", "sub_retail_d2 / sub_qib_d2 (qib > 0)",
              "ipos.audited-v2 / snapshots", "ratio", "day2", _DAY2_PERMITTED,
              "keep_nan_never_zero", "IN_MAIN 34.6%, IN_SME 4.8%", "Excluded from pre_open and day1."),
        _spec("ratio_nii_qib_d2", "subscription", "subscription", "float64", "sub_nii_d2 / sub_qib_d2 (qib > 0)",
              "ipos.audited-v2 / snapshots", "ratio", "day2", _DAY2_PERMITTED,
              "keep_nan_never_zero", "IN_MAIN ~34%, IN_SME ~4.8%", "Excluded from pre_open and day1."),
        _spec("delta_sub_total_d1_d2", "demand_dynamics", "demand_dynamics", "float64",
              "sub_total_d2 - sub_total_d1",
              "ipos.audited-v2 / snapshots", "x (multiple delta)", "day2", _DAY2_PERMITTED,
              "keep_nan_never_zero", "IN_MAIN 39.1%, IN_SME 31.2%", "Uses only day1 and day2."),
        _spec("log_growth_sub_total_d1_d2", "demand_dynamics", "demand_dynamics", "float64",
              "log1p(sub_total_d2) - log1p(sub_total_d1)",
              "ipos.audited-v2 / snapshots", "log-growth", "day2", _DAY2_PERMITTED,
              "keep_nan_never_zero", "IN_MAIN 39.1%, IN_SME 31.2%", "Uses only day1 and day2."),
        _spec("delta_sub_qib_d1_d2", "demand_dynamics", "demand_dynamics", "float64",
              "sub_qib_d2 - sub_qib_d1",
              "ipos.audited-v2 / snapshots", "x (multiple delta)", "day2", _DAY2_PERMITTED,
              "keep_nan_never_zero", "IN_MAIN 28.3%, IN_SME 3.4%", "Uses only day1 and day2."),
        _spec("log_growth_sub_qib_d1_d2", "demand_dynamics", "demand_dynamics", "float64",
              "log1p(sub_qib_d2) - log1p(sub_qib_d1)",
              "ipos.audited-v2 / snapshots", "log-growth", "day2", _DAY2_PERMITTED,
              "keep_nan_never_zero", "IN_MAIN 28.3%, IN_SME 3.4%", "Uses only day1 and day2."),
        _spec("delta_sub_retail_d1_d2", "demand_dynamics", "demand_dynamics", "float64",
              "sub_retail_d2 - sub_retail_d1",
              "ipos.audited-v2 / snapshots", "x (multiple delta)", "day2", _DAY2_PERMITTED,
              "keep_nan_never_zero", "IN_MAIN 35.8%, IN_SME 30.8%", "Uses only day1 and day2."),
        _spec("log_growth_sub_retail_d1_d2", "demand_dynamics", "demand_dynamics", "float64",
              "log1p(sub_retail_d2) - log1p(sub_retail_d1)",
              "ipos.audited-v2 / snapshots", "log-growth", "day2", _DAY2_PERMITTED,
              "keep_nan_never_zero", "IN_MAIN 35.8%, IN_SME 30.8%", "Uses only day1 and day2."),
        _spec("divergence_retail_qib_d1_d2", "demand_dynamics", "demand_dynamics", "float64",
              "log_growth_sub_retail_d1_d2 - log_growth_sub_qib_d1_d2",
              "ipos.audited-v2 / snapshots", "log-growth diff", "day2", _DAY2_PERMITTED,
              "keep_nan_never_zero", "IN_MAIN ~25%, IN_SME ~3.4%", "Uses only day1 and day2."),
        _spec("momentum_sub_total_d1_d2", "demand_dynamics", "demand_dynamics", "float64",
              "(log1p(sub_total_d2) - log1p(sub_total_d1)) / elapsed_sessions_d1_d2 (requires known schedule >= 2 days)",
              "ipos.audited-v2 / cutoffs", "log-growth / session", "day2", _DAY2_PERMITTED,
              "keep_nan_when_schedule_unknown", "IN_MAIN 39.0%, IN_SME 30.9%",
              "Requires known open_date & close_date so missing-schedule rows stay NaN.",
        ),
        _spec("qib_vs_total_d2", "demand_dynamics", "demand_dynamics", "float64",
              "log1p(sub_qib_d2) - log1p(sub_total_d2)",
              "ipos.audited-v2 / snapshots", "log-difference", "day2", _DAY2_PERMITTED,
              "keep_nan_never_zero", "IN_MAIN ~35%, IN_SME ~4.8%", "Uses only day2."),
        _spec("delta_qib_vs_total_d1_d2", "demand_dynamics", "demand_dynamics", "float64",
              "qib_vs_total_d2 - qib_vs_total_d1",
              "ipos.audited-v2 / snapshots", "log-diff delta", "day2", _DAY2_PERMITTED,
              "keep_nan_never_zero", "IN_MAIN ~28%, IN_SME ~3.4%", "Uses only day1 and day2."),
        _spec("missing_sub_qib_d2_flag", "data_quality", "data_quality", "float64",
              "1.0 if sub_qib_d2 is NaN else 0.0",
              "ipos.audited-v2 / snapshots", "binary {0, 1}", "day2", _DAY2_PERMITTED,
              "never_nan_derived_from_presence", "All rows 100%", "Safe at day2+."),
        _spec("obs_count_day2", "data_quality", "data_quality", "float64",
              "Cumulative non-null category readings across day1 and day2 (0-8)",
              "ipos.audited-v2 / snapshots", "count (0-8)", "day2", _DAY2_PERMITTED,
              "never_nan_derived_from_presence", "All rows 100%", "Safe at day2+."),
        _spec("coverage_gap_d1_d2_flag", "data_quality", "data_quality", "float64",
              "1.0 if schedule has >=2 sessions and sub_total_d1 is missing; NaN if schedule unknown",
              "ipos.audited-v2 / cutoffs", "binary {0, 1}", "day2", _DAY2_PERMITTED,
              "keep_nan_when_schedule_unknown", "IN_MAIN 71.7%, IN_SME 46.7%",
              "Requires known schedule so missing dates are not mislabelled.",
        ),

        # ---- B/C/F. Close Subscription, Dynamics, Quality (close+) ---------------------------------
        _spec("log_sub_qib", "subscription", "subscription", "float64", "log1p(sub_qib)",
              "ipos.audited-v2 / snapshots", "log1p(x)", "close", _CLOSE_PERMITTED,
              "keep_nan_never_zero", "IN_MAIN 82.4%, IN_SME 5.5%", "Excluded before close."),
        _spec("log_sub_nii", "subscription", "subscription", "float64", "log1p(sub_nii)",
              "ipos.audited-v2 / snapshots", "log1p(x)", "close", _CLOSE_PERMITTED,
              "keep_nan_never_zero", "IN_MAIN 81.9%, IN_SME 4.0%", "Excluded before close."),
        _spec("log_sub_snii", "subscription", "subscription", "float64", "log1p(sub_snii)",
              "ipos.audited-v2 / snapshots", "log1p(x)", "close", _CLOSE_PERMITTED,
              "keep_nan_never_zero", "IN_MAIN 34.7%, IN_SME 0.0%", "Excluded before close."),
        _spec("log_sub_bnii", "subscription", "subscription", "float64", "log1p(sub_bnii)",
              "ipos.audited-v2 / snapshots", "log1p(x)", "close", _CLOSE_PERMITTED,
              "keep_nan_never_zero", "IN_MAIN 34.7%, IN_SME 0.0%", "Excluded before close."),
        _spec("log_sub_retail", "subscription", "subscription", "float64", "log1p(sub_retail)",
              "ipos.audited-v2 / snapshots", "log1p(x)", "close", _CLOSE_PERMITTED,
              "keep_nan_never_zero", "IN_MAIN 77.3%, IN_SME 32.4%, HK 100.0%", "Excluded before close."),
        _spec("log_sub_employee", "subscription", "subscription", "float64", "log1p(sub_employee)",
              "ipos.audited-v2 / snapshots", "log1p(x)", "close", _CLOSE_PERMITTED,
              "keep_nan_never_zero", "IN_MAIN 25.9%, IN_SME 0.3%", "Excluded before close."),
        _spec("log_sub_shareholder", "subscription", "subscription", "float64", "log1p(sub_shareholder)",
              "ipos.audited-v2 / snapshots", "log1p(x)", "close", _CLOSE_PERMITTED,
              "keep_nan_never_zero", "IN_MAIN 0.8%, IN_SME 0.0%", "Excluded before close."),
        _spec("log_sub_total", "subscription", "subscription", "float64", "log1p(sub_total)",
              "ipos.audited-v2 / snapshots", "log1p(x)", "close", _CLOSE_PERMITTED,
              "keep_nan_never_zero", "IN_MAIN 82.0%, IN_SME 32.5%", "Excluded before close."),
        _spec("ratio_retail_qib", "subscription", "subscription", "float64", "sub_retail / sub_qib (qib > 0)",
              "ipos.audited-v2 / snapshots", "ratio", "close", _CLOSE_PERMITTED,
              "keep_nan_never_zero", "IN_MAIN 75.3%, IN_SME 5.5%", "Excluded before close."),
        _spec("ratio_nii_qib", "subscription", "subscription", "float64", "sub_nii / sub_qib (qib > 0)",
              "ipos.audited-v2 / snapshots", "ratio", "close", _CLOSE_PERMITTED,
              "keep_nan_never_zero", "IN_MAIN ~75%, IN_SME ~4%", "Excluded before close."),
        _spec("delta_sub_total_d2_close", "demand_dynamics", "demand_dynamics", "float64",
              "sub_total - sub_total_d2",
              "ipos.audited-v2 / snapshots", "x (multiple delta)", "close", _CLOSE_PERMITTED,
              "keep_nan_never_zero", "IN_MAIN 32.5%, IN_SME 31.9%", "Excluded before close."),
        _spec("log_growth_sub_total_d2_close", "demand_dynamics", "demand_dynamics", "float64",
              "log1p(sub_total) - log1p(sub_total_d2)",
              "ipos.audited-v2 / snapshots", "log-growth", "close", _CLOSE_PERMITTED,
              "keep_nan_never_zero", "IN_MAIN 32.5%, IN_SME 31.9%", "Excluded before close."),
        _spec("delta_sub_qib_d2_close", "demand_dynamics", "demand_dynamics", "float64",
              "sub_qib - sub_qib_d2",
              "ipos.audited-v2 / snapshots", "x (multiple delta)", "close", _CLOSE_PERMITTED,
              "keep_nan_never_zero", "IN_MAIN 30.1%, IN_SME 4.8%", "Excluded before close."),
        _spec("log_growth_sub_qib_d2_close", "demand_dynamics", "demand_dynamics", "float64",
              "log1p(sub_qib) - log1p(sub_qib_d2)",
              "ipos.audited-v2 / snapshots", "log-growth", "close", _CLOSE_PERMITTED,
              "keep_nan_never_zero", "IN_MAIN 30.1%, IN_SME 4.8%", "Excluded before close."),
        _spec("delta_sub_retail_d2_close", "demand_dynamics", "demand_dynamics", "float64",
              "sub_retail - sub_retail_d2",
              "ipos.audited-v2 / snapshots", "x (multiple delta)", "close", _CLOSE_PERMITTED,
              "keep_nan_never_zero", "IN_MAIN 29.3%, IN_SME 31.8%", "Excluded before close."),
        _spec("log_growth_sub_retail_d2_close", "demand_dynamics", "demand_dynamics", "float64",
              "log1p(sub_retail) - log1p(sub_retail_d2)",
              "ipos.audited-v2 / snapshots", "log-growth", "close", _CLOSE_PERMITTED,
              "keep_nan_never_zero", "IN_MAIN 29.3%, IN_SME 31.8%", "Excluded before close."),
        _spec("divergence_retail_qib_d2_close", "demand_dynamics", "demand_dynamics", "float64",
              "log_growth_sub_retail_d2_close - log_growth_sub_qib_d2_close",
              "ipos.audited-v2 / snapshots", "log-growth diff", "close", _CLOSE_PERMITTED,
              "keep_nan_never_zero", "IN_MAIN ~28%, IN_SME ~4.8%", "Excluded before close."),
        _spec("final_session_velocity_total", "demand_dynamics", "demand_dynamics", "float64",
              "(log1p(sub_total) - log1p(sub_total_d2)) / elapsed_sessions_d2_close (requires known schedule >= 3 days)",
              "ipos.audited-v2 / cutoffs", "log-growth / session", "close", _CLOSE_PERMITTED,
              "keep_nan_when_schedule_unknown_or_short", "IN_MAIN ~32%, IN_SME ~31%",
              "Normalizes extended bidding (>3 days) by actual active sessions; NaN for <=2-day or unknown schedule.",
        ),
        _spec("demand_accel_total", "demand_dynamics", "demand_dynamics", "float64",
              "final_session_velocity_total - momentum_sub_total_d1_d2",
              "ipos.audited-v2 / cutoffs", "log-growth / session^2", "close", _CLOSE_PERMITTED,
              "keep_nan_when_schedule_or_day_missing", "IN_MAIN ~31%, IN_SME ~30%",
              "Requires d1, d2, close readings and known schedule >= 3 days.",
        ),
        _spec("qib_vs_total_close", "demand_dynamics", "demand_dynamics", "float64",
              "log1p(sub_qib) - log1p(sub_total)",
              "ipos.audited-v2 / snapshots", "log-difference", "close", _CLOSE_PERMITTED,
              "keep_nan_never_zero", "IN_MAIN ~80%, IN_SME ~5.5%", "Excluded before close."),
        _spec("delta_qib_vs_total_d2_close", "demand_dynamics", "demand_dynamics", "float64",
              "qib_vs_total_close - qib_vs_total_d2",
              "ipos.audited-v2 / snapshots", "log-diff delta", "close", _CLOSE_PERMITTED,
              "keep_nan_never_zero", "IN_MAIN ~30%, IN_SME ~4.8%", "Excluded before close."),
        _spec("has_category_sub", "data_quality", "data_quality", "float64",
              "1.0 if any of (sub_qib, sub_nii, sub_retail) is non-null else 0.0",
              "ipos.audited-v2 / snapshots", "binary {0, 1}", "close", _CLOSE_PERMITTED,
              "never_nan_derived_from_presence", "All rows 100%", "Excluded before close."),
        _spec("missing_sub_qib_flag", "data_quality", "data_quality", "float64",
              "1.0 if sub_qib is NaN else 0.0",
              "ipos.audited-v2 / snapshots", "binary {0, 1}", "close", _CLOSE_PERMITTED,
              "never_nan_derived_from_presence", "All rows 100%", "Excluded before close."),
        _spec("missing_sub_nii_flag", "data_quality", "data_quality", "float64",
              "1.0 if sub_nii is NaN else 0.0",
              "ipos.audited-v2 / snapshots", "binary {0, 1}", "close", _CLOSE_PERMITTED,
              "never_nan_derived_from_presence", "All rows 100%", "Excluded before close."),
        _spec("missing_sub_retail_flag", "data_quality", "data_quality", "float64",
              "1.0 if sub_retail is NaN else 0.0",
              "ipos.audited-v2 / snapshots", "binary {0, 1}", "close", _CLOSE_PERMITTED,
              "never_nan_derived_from_presence", "All rows 100%", "Excluded before close."),
        _spec("obs_count_close", "data_quality", "data_quality", "float64",
              "Cumulative non-null subscription category readings across day1, day2, and close (0-16)",
              "ipos.audited-v2 / snapshots", "count (0-16)", "close", _CLOSE_PERMITTED,
              "never_nan_derived_from_presence", "All rows 100%", "Excluded before close."),
        _spec("coverage_gap_count", "data_quality", "data_quality", "float64",
              "Count of missed intermediate daily totals (d1, d2) expected by the issue schedule (NaN if schedule unknown)",
              "ipos.audited-v2 / cutoffs", "count (0-2)", "close", _CLOSE_PERMITTED,
              "keep_nan_when_schedule_unknown", "IN_MAIN 71.7%, IN_SME 46.7%",
              "Requires known schedule so missing historical dates stay NaN rather than 0.",
        ),

        # ---- Deferred Candidates (not emitted in model design matrices) ----------------------------
        _deferred("log_mcap_issue_usd_m", "structure", "financials", "float64",
                  "log1p(mcap_issue_usd_m)", "ipos.audited-v2", "log1p(USD millions)", "pre_open",
                  "0.0% (0/4933)", "Post-issue price/FX risk",
                  "Zero historical and zero live coverage in audited dataset."),
        _deferred("pe_issue", "financials", "financials", "float64",
                  "P/E multiple at issue price", "RHP (not ingested)", "ratio", "pre_open",
                  "0.0% (0/4933)", "Un-dated RHP financials risk",
                  "Zero historical and zero live coverage; deferred until dated RHP inputs exist."),
        _deferred("roe", "financials", "financials", "float64",
                  "Return on equity", "RHP (not ingested)", "percent", "pre_open",
                  "0.0% (0/4933)", "Post-listing financial statement leakage if undated",
                  "Zero historical and zero live coverage."),
        _deferred("roce", "financials", "financials", "float64",
                  "Return on capital employed", "RHP (not ingested)", "percent", "pre_open",
                  "0.0% (0/4933)", "Post-listing financial statement leakage if undated",
                  "Zero historical and zero live coverage."),
        _deferred("debt_equity", "financials", "financials", "float64",
                  "Debt-to-equity ratio", "RHP (not ingested)", "ratio", "pre_open",
                  "0.0% (0/4933)", "Post-listing financial statement leakage if undated",
                  "Zero historical and zero live coverage."),
        _deferred("revenue_growth_pct", "financials", "financials", "float64",
                  "YoY revenue growth percentage", "RHP (not ingested)", "percent", "pre_open",
                  "0.0% (0/4933)", "Post-listing financial statement leakage if undated",
                  "Zero historical and zero live coverage."),
        _deferred("pat_margin_pct", "financials", "financials", "float64",
                  "Profit-after-tax margin percentage", "RHP (not ingested)", "percent", "pre_open",
                  "0.0% (0/4933)", "Post-listing financial statement leakage if undated",
                  "Zero historical and zero live coverage."),
        _deferred("is_loss_making", "financials", "financials", "float64",
                  "Binary loss-making indicator", "RHP (not ingested)", "binary {0, 1}", "pre_open",
                  "0.0% (0/4933)", "Post-listing financial statement leakage if undated",
                  "Zero historical and zero live coverage."),
        _deferred("anchor_pct", "structure", "issue", "float64",
                  "Anchor investor allocation share", "RHP / Exchange filing", "percent", "pre_open",
                  "0.0% (0/4933)", "Permitted dated anchor input unavailable",
                  "Zero historical and zero live coverage."),
        _deferred("n_underwriters", "structure", "issue", "float64",
                  "Number of book-running lead managers", "RHP (not ingested)", "count", "pre_open",
                  "0.0% (0/4933)", "Un-dated prospectus metadata",
                  "Zero historical and zero live coverage."),
        _deferred("final_price_vs_band_pct", "structure", "issue", "float64",
                  "100 * (issue_price - band_mid) / band_mid", "Exchange allotment notice", "percent", "pre_listing",
                  "Historical issue_price 99.8%, but live Day-3 close issue_price is None",
                  "High: final issue_price is not fixed at bidding close; causes train/live mismatch.",
                  "Deferred until pre_listing is separated from bidding close in prospective tracking."),
        _deferred("intraday_velocity_total", "demand_dynamics", "demand_dynamics", "float64",
                  "d(log1p(sub_total)) / dt_hours across intraday snapshots", "v2 snapshots", "log-growth/hour", "day1",
                  "0.0% historical (0 prospective v2 snapshots yet)",
                  "High if computed on backfilled or non-observed timestamps",
                  "Deferred until prospective v2 snapshot soak provides sufficient timestamped intraday coverage."),
        _deferred("intraday_velocity_qib", "demand_dynamics", "demand_dynamics", "float64",
                  "d(log1p(sub_qib)) / dt_hours across intraday snapshots", "v2 snapshots", "log-growth/hour", "day1",
                  "0.0% historical (0 prospective v2 snapshots yet)",
                  "High if computed on non-observed timestamps",
                  "Deferred until prospective v2 snapshot soak provides sufficient timestamped intraday coverage."),
        _deferred("sector_ret_20d", "market_conditions", "market_context", "float64",
                  "Trailing 20-session return of matching NSE sectoral index", "indices.parquet (absent)", "percent", "pre_open",
                  "0.0% (no sectoral index series; 0% sector in 2025-2026 & live)",
                  "Future sector mapping leakage if backfilled",
                  "Deferred: no dated sectoral index series and live feeds do not carry sector."),
        _deferred("source_age_hours", "data_quality", "data_quality", "float64",
                  "Hours elapsed from newest visible observed_at_utc to prediction cutoff", "v2 snapshots", "hours", "day1",
                  "0.0% historical (100% NaN in historical table; computed in ReplayQuality metadata)",
                  "100% train/live distribution skew if included in model before prospective soak",
                  "Computed in ReplayQuality/diagnostics; deferred from model matrix until v2 soak history accumulates."),
        _deferred("is_stale_data_flag", "data_quality", "data_quality", "float64",
                  "1.0 if source_age_hours > 24.0 else 0.0", "v2 snapshots / live cache", "binary {0, 1}", "day1",
                  "0.0% historical (computed in ReplayQuality/CacheStatus metadata)",
                  "100% train/live distribution skew if included in model before prospective soak",
                  "Computed in ReplayQuality/CacheStatus; deferred from model matrix until v2 soak history accumulates."),
    ]
    return {item.name: item for item in items}


FEATURE_REGISTRY: dict[str, FeatureSpec] = _build_registry()


def get_spec(name: str) -> FeatureSpec:
    if name not in FEATURE_REGISTRY:
        raise FeatureEligibilityError(f"unknown feature {name!r} is not registered in schema {FEATURE_SCHEMA_VERSION}")
    return FEATURE_REGISTRY[name]


def implemented_features(stage: str | None = None) -> tuple[str, ...]:
    """Ordered implemented feature names, optionally restricted to those permitted at `stage`."""
    if stage is not None and stage not in CUTOFF_STAGES:
        raise ValueError(f"unknown stage {stage!r}; expected one of {CUTOFF_STAGES}")
    return tuple(
        spec.name
        for spec in FEATURE_REGISTRY.values()
        if spec.status == "implemented" and (stage is None or stage in spec.permitted_stages)
    )


def deferred_features() -> tuple[FeatureSpec, ...]:
    """All explicitly deferred candidate features."""
    return tuple(spec for spec in FEATURE_REGISTRY.values() if spec.status == "deferred")


def validate_stage_eligibility(stage: str, features: Sequence[str]) -> None:
    """Verify every feature in `features` is registered, implemented, GMP-free, and permitted at `stage`."""
    if stage not in CUTOFF_STAGES:
        raise FeatureEligibilityError(f"unknown cutoff stage {stage!r}; expected one of {CUTOFF_STAGES}")
    seen: set[str] = set()
    for name in features:
        if "gmp" in name.lower():
            raise FeatureEligibilityError(f"retired GMP feature {name!r} is forbidden")
        if name in seen:
            raise FeatureEligibilityError(f"duplicate feature {name!r} at stage {stage!r}")
        seen.add(name)
        spec = FEATURE_REGISTRY.get(name)
        if spec is None:
            raise FeatureEligibilityError(
                f"unregistered feature {name!r} at stage {stage!r} (schema {FEATURE_SCHEMA_VERSION})"
            )
        if spec.status != "implemented":
            raise FeatureEligibilityError(
                f"deferred/unsupported feature {name!r} cannot be used at stage {stage!r}: {spec.defer_reason}"
            )
        if stage not in spec.permitted_stages:
            raise FeatureEligibilityError(
                f"feature {name!r} (earliest={spec.earliest_availability!r}) is not permitted at stage {stage!r} "
                "(potential future-stage leakage)"
            )


def registry_summary() -> dict[str, Any]:
    """Summary counts for reporting and verification."""
    all_specs = list(FEATURE_REGISTRY.values())
    impl = [s for s in all_specs if s.status == "implemented"]
    defr = [s for s in all_specs if s.status == "deferred"]
    return {
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "total_candidates": len(all_specs),
        "implemented_count": len(impl),
        "deferred_count": len(defr),
        "by_stage": {st: len(implemented_features(st)) for st in CUTOFF_STAGES},
    }
