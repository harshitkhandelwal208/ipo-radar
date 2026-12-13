"""Single source of truth for the data contract. Every module imports column names from here.

Rule for all code: a value that is not known is None / NaN. Never fill a guess. Never convert a missing
subscription figure to 0. Each live value carries the source it came from and when it was fetched.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any

CONTRACT_VERSION = 2

# ---- markets -------------------------------------------------------------------------------------
# Market codes. `segment` distinguishes India main board from SME (they behave very differently).
MARKETS = ("IN_MAIN", "IN_SME", "US", "HK", "OTHER")

# ---- field precedence (Milestone 2 source authority) ---------------------------------------------
FIELD_PRECEDENCE: dict[str, tuple[str, ...]] = {
    "company": ("nse", "chittorgarh"),
    "symbol": ("nse", "chittorgarh"),
    "exchange": ("nse", "chittorgarh"),
    "exchange_id": ("nse", "chittorgarh"),
    "market": ("nse", "chittorgarh"),  # Chittorgarh fills segment when NSE omits IN_MAIN vs IN_SME
    "open_date": ("nse", "chittorgarh"),
    "close_date": ("nse", "chittorgarh"),
    "allotment_date": ("nse", "chittorgarh"),
    "listing_date": ("nse", "chittorgarh"),
    "price_low": ("nse", "chittorgarh"),
    "price_high": ("nse", "chittorgarh"),
    "issue_price": ("nse", "chittorgarh"),
    "lot_size": ("nse", "chittorgarh"),
    "issue_size_m": ("nse", "chittorgarh"),
    "fresh_issue_pct": ("nse", "chittorgarh"),
    "sub": ("nse", "chittorgarh"),  # Exchange wins when both report; mismatches flagged as warnings
    "sub_by_day": ("chittorgarh", "own snapshot"),
    "listing": ("nse", "chittorgarh"),
}

# ---- historical table: one row per IPO (data/processed/ipos.parquet) --------------------------------
ID_COLS = ["ipo_id", "market", "country", "exchange", "company", "symbol", "sector"]
DATE_COLS = ["open_date", "close_date", "listing_date"]
ISSUE_COLS = [
    "currency", "price_low", "price_high", "issue_price", "lot_size",
    "issue_size_m",        # issue size in millions of local currency (INR: crore*10)
    "issue_size_usd_m",    # same, converted at listing-date FX (blank if FX unknown)
    "fresh_issue_pct",     # share of the issue that is a fresh issue (0-100); rest is offer for sale
    "ofs_pct",
    "mcap_issue_usd_m",    # market cap at issue price, USD millions
    "pe_issue", "roe", "roce", "debt_equity", "revenue_growth_pct", "pat_margin_pct", "is_loss_making",
    "anchor_pct", "n_underwriters",
]
# Subscription multiples (times subscribed) at the close of the issue. Indian category names are used for
# all markets; HK public-offer -> sub_retail, HK international tranche -> sub_qib (documented approximations;
# models always receive `market`). NaN when the market has no such tranche.
SUB_COLS = ["sub_qib", "sub_nii", "sub_snii", "sub_bnii", "sub_retail", "sub_employee", "sub_shareholder", "sub_total"]
# Day-wise subscription snapshots (end of issue day N; index starts at 1). Only the total and the big three.
SUB_DAY_COLS = [f"{c}_d{d}" for d in (1, 2, 3) for c in ("sub_qib", "sub_nii", "sub_retail", "sub_total")]
# Targets (percent vs issue price). Listing day = first trading day.
TARGET_COLS = ["list_open_gain_pct", "list_high_gain_pct", "list_low_gain_pct", "list_close_gain_pct"]
CONTEXT_COLS = [  # market regime, filled by data.context (from index series; as of the day BEFORE open_date)
    "idx_ret_5d", "idx_ret_20d", "idx_vol_20d", "vix_level", "idx_ret_issue_window",
]
META_COLS = ["source", "source_url", "n_missing_core"]
ALL_COLS = (ID_COLS + DATE_COLS + ISSUE_COLS + SUB_COLS + SUB_DAY_COLS + TARGET_COLS
            + CONTEXT_COLS + META_COLS)

# ---- live objects ---------------------------------------------------------------------------------
@dataclass
class Sourced:
    """A live number with provenance. `value=None` means unknown (source down or field absent)."""
    value: float | None
    source: str = ""
    fetched_at: datetime | None = None
    note: str = ""
    source_timestamp: datetime | None = field(default=None, kw_only=True)
    unit: str = field(default="", kw_only=True)


@dataclass
class LiveIPO:
    ipo_id: str
    market: str                      # one of MARKETS
    company: str
    symbol: str = ""
    exchange: str = field(default="", kw_only=True)
    exchange_id: str = field(default="", kw_only=True)
    status: str = "unknown"          # upcoming | open | closed | allotment | listing_today | listed
    open_date: date | None = None
    close_date: date | None = None
    allotment_date: date | None = None
    listing_date: date | None = None
    price_low: float | None = None
    price_high: float | None = None
    issue_price: float | None = None  # final price once discovered (after close); None while it is only a band
    lot_size: int | None = None
    issue_size_m: float | None = None
    fresh_issue_pct: float | None = None
    # live subscription, by category, each with provenance
    sub: dict[str, Sourced] = field(default_factory=dict)       # keys from SUB_COLS
    sub_by_day: dict[int, dict[str, float]] = field(default_factory=dict)
    sub_by_day_source: str = ""  # where sub_by_day came from: 'chittorgarh', 'own snapshot', or both joined
    listing: dict[str, float] = field(default_factory=dict)     # once listed: open/high/low/close price
    warnings: list[str] = field(default_factory=list)           # e.g. "price_high disagree: nse 100 vs chittorgarh 105"
    sources: list[str] = field(default_factory=list)
    provenance: dict[str, str] = field(default_factory=dict, kw_only=True)


# ---- model I/O ------------------------------------------------------------------------------------
@dataclass
class Prediction:
    ipo_id: str
    as_of: str                       # 'pre_open' | 'day1' | 'day2' | 'close' (original model stage)
    open_gain_pct_p10: float
    open_gain_pct_p50: float
    open_gain_pct_p90: float
    p_positive_open: float           # calibrated probability that listing open > issue price
    close_gain_pct_p50: float | None
    drivers: list[tuple[str, float]] # (feature, contribution in pct points), top 6
    model_version: str
    reliable: bool                   # False when the inputs fall outside what the model saw in training
    caveats: list[str]
    requested_as_of: str | None = None
    is_reused_estimate: bool = False
    source_stage: str | None = None


# ---- versioned backend/client contracts (Milestone 2) --------------------------------------------
@dataclass
class CacheStatus:
    state: str = "unknown"             # fresh | live | partial | stale | unavailable
    mode: str = "cache"                # cache | refresh | snapshot | stale_fallback | error
    stale: bool = False
    age_seconds: float | None = None
    fetched_at: str | None = None
    stale_reason: str | None = None
    cache_schema_version: int = CONTRACT_VERSION


@dataclass
class SourceTelemetry:
    name: str
    state: str                         # ok | down | unknown
    ok: bool | None = None
    latency_ms: float | None = None
    detail: str = ""
    fix: str | None = None
    last_success: str | None = None
    row_count: int | None = None
    parser_failures: int = 0


@dataclass
class ModelStatus:
    available: bool
    status: str                        # ready | partial | missing | incompatible | error | skipped
    version: str | None = None
    trained_at: str | None = None
    n_rows: int | None = None
    reason: str | None = None
    message: str | None = None
    unused_stages: dict[str, str] = field(default_factory=dict)


@dataclass
class AliasQuarantine:
    source: str
    candidate_company: str
    candidate_symbol: str
    candidate_market: str
    open_date: str | None
    matching_targets: list[dict[str, str]]
    reason: str


@dataclass
class TimelineContract:
    contract_version: int
    schema_version: int
    ipo_id: str
    company: str
    symbol: str
    market: str
    status: str
    reading_count: int
    readings: list[dict[str, Any]]
    coverage_gaps: list[dict[str, Any]]
    stale: bool
    age_seconds: float | None
    source: str
    generated_at: str


_CONTRACT_KEYS: dict[str, tuple[str, ...]] = {
    "list": ("schema_version", "contract_version", "fetched_at", "sources", "model", "model_status", "cache", "ipos", "diagnostics"),
    "detail": ("contract_version", "schema_version", "ipo_id", "company", "market", "status", "issue", "subs", "sources", "provenance"),
    "timeline": ("contract_version", "schema_version", "ipo_id", "company", "reading_count", "readings", "coverage_gaps", "stale", "generated_at"),
    "health": ("contract_version", "schema_version", "ok", "checks", "sources", "diagnostics"),
    "model": ("contract_version", "schema_version", "available", "status", "version", "trained_at", "n_rows", "reason", "message", "unused_stages"),
}


def _contains_gmp_key(value: Any) -> bool:
    if isinstance(value, list):
        return any(_contains_gmp_key(item) for item in value)
    if isinstance(value, dict):
        for key, item in value.items():
            if "gmp" in str(key).lower():
                return True
            if _contains_gmp_key(item):
                return True
    return False


def validate_contract(payload: dict[str, Any], kind: str) -> list[str]:
    """Return contract violation descriptions; an empty list means valid version-2 output."""
    errors: list[str] = []
    if kind not in _CONTRACT_KEYS:
        return [f"unknown contract kind: {kind!r}"]
    if not isinstance(payload, dict):
        return ["payload must be a JSON object"]
    if payload.get("schema_version") != CONTRACT_VERSION:
        errors.append(f"schema_version must be {CONTRACT_VERSION}, got {payload.get('schema_version')!r}")
    if payload.get("contract_version") != CONTRACT_VERSION:
        errors.append(f"contract_version must be {CONTRACT_VERSION}, got {payload.get('contract_version')!r}")
    for key in _CONTRACT_KEYS[kind]:
        if key not in payload:
            errors.append(f"missing required key {key!r} for {kind} contract")
    if _contains_gmp_key(payload):
        errors.append("retired GMP field present in payload")
    return errors
