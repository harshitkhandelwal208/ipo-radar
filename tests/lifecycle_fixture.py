"""Reusable synthetic IPO lifecycle fixture loader and builders for offline tests."""
from __future__ import annotations

import json
from copy import deepcopy
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ipo_radar.live._util import issue_day_index
from ipo_radar.live.snapshots import OWN_SOURCE
from ipo_radar.schema import ALL_COLS, DATE_COLS, ID_COLS, SUB_COLS, LiveIPO, Sourced

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "lifecycle" / "synthetic_ipo_lifecycle.json"
_STR_COLS = set(ID_COLS + ["currency", "source", "source_url"])


def load_lifecycle() -> dict[str, Any]:
    """Load the canonical synthetic IPO lifecycle fixture JSON."""
    return json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))


def _event_index(data: dict[str, Any], phase_or_id: str) -> int:
    for idx, event in enumerate(data["events"]):
        if event["event_id"] == phase_or_id or event["phase"] == phase_or_id:
            return idx
    known = [f"{e['phase']} ({e['event_id']})" for e in data["events"]]
    raise KeyError(f"unknown lifecycle phase {phase_or_id!r}; expected one of {known}")


def _build_sub(
    raw_sub: dict[str, float | None],
    *,
    source: str,
    sampled_at: datetime,
    note: str,
    include_missing_sourced: bool,
) -> dict[str, Sourced]:
    out: dict[str, Sourced] = {}
    for key, value in raw_sub.items():
        if value is None:
            if include_missing_sourced:
                out[key] = Sourced(None, source, sampled_at, note=note)
            continue
        out[key] = Sourced(float(value), source, sampled_at, note=note)
    return out


def _event_to_live_ipo(
    issue: dict[str, Any],
    event: dict[str, Any],
    *,
    include_missing_sourced: bool = False,
    sub_by_day: dict[int, dict[str, float]] | None = None,
    sub_by_day_source: str = "",
) -> LiveIPO:
    observed_at = datetime.fromisoformat(event["observed_at_utc"]).astimezone(timezone.utc)
    sub = _build_sub(
        event["sub"],
        source=event["source"],
        sampled_at=observed_at,
        note=event["event_id"],
        include_missing_sourced=include_missing_sourced,
    )
    return LiveIPO(
        ipo_id=issue["ipo_id"],
        market=issue["market"],
        company=issue["company"],
        symbol=issue["symbol"],
        status=event["expected_status"],
        open_date=date.fromisoformat(issue["open_date"]),
        close_date=date.fromisoformat(issue["close_date"]),
        allotment_date=date.fromisoformat(issue["allotment_date"]),
        listing_date=date.fromisoformat(issue["listing_date"]),
        price_low=float(issue["price_low"]),
        price_high=float(issue["price_high"]),
        issue_price=float(event["issue_price"]) if event["issue_price"] is not None else None,
        lot_size=int(issue["lot_size"]),
        issue_size_m=float(issue["issue_size_m"]),
        fresh_issue_pct=float(issue["fresh_issue_pct"]),
        sub=sub,
        sub_by_day=deepcopy(sub_by_day) if sub_by_day else {},
        sub_by_day_source=sub_by_day_source,
        listing={k: float(v) for k, v in event["listing"].items()},
        warnings=[],
        sources=list(issue["sources"]),
    )


def lifecycle_sequence(*, include_missing_sourced: bool = False) -> list[tuple[dict[str, Any], LiveIPO]]:
    """Chronological list of (event_metadata, LiveIPO_feed_snapshot) across the full IPO lifecycle."""
    data = load_lifecycle()
    issue = data["issue"]
    return [
        (deepcopy(event), _event_to_live_ipo(issue, event, include_missing_sourced=include_missing_sourced))
        for event in data["events"]
    ]


def lifecycle_live_ipo(
    phase: str = "close",
    *,
    include_missing_sourced: bool = False,
    with_day_history: bool = True,
) -> LiveIPO:
    """Build a LiveIPO at `phase` (e.g. 'announcement', 'day1_open', 'day2_eod', 'close', 'listed')."""
    data = load_lifecycle()
    issue = data["issue"]
    idx = _event_index(data, phase)
    event = data["events"][idx]

    sub_by_day: dict[int, dict[str, float]] = {}
    if with_day_history:
        open_d = date.fromisoformat(issue["open_date"])
        for ev in data["events"][: idx + 1]:
            if not ev.get("record_snapshot"):
                continue
            d_idx = issue_day_index(open_d, date.fromisoformat(ev["today"]))
            if d_idx is None:
                continue
            vals = {k: float(v) for k, v in ev["sub"].items() if v is not None}
            if vals:
                sub_by_day[d_idx] = vals

    return _event_to_live_ipo(
        issue,
        event,
        include_missing_sourced=include_missing_sourced,
        sub_by_day=sub_by_day,
        sub_by_day_source=OWN_SOURCE if sub_by_day else "",
    )


def lifecycle_context(stage: str = "close") -> dict[str, float]:
    """Market context dict at pre-open or close for the synthetic lifecycle IPO."""
    data = load_lifecycle()
    ctx = dict(data["market_context"]["pre_open"])
    if stage in ("close", "pre_listing"):
        ctx.update(data["market_context"]["close"])
    return ctx


def lifecycle_history_row() -> pd.DataFrame:
    """Single-row historical DataFrame matching schema.ALL_COLS and dtypes for the listed lifecycle IPO."""
    data = load_lifecycle()
    issue = data["issue"]
    outcomes = data["expected_outcomes"]
    day_figs = outcomes["day_figures_after_close"]
    close_ev = data["events"][_event_index(data, "close")]
    ctx_pre = data["market_context"]["pre_open"]
    ctx_close = data["market_context"]["close"]

    rec: dict[str, Any] = {col: np.nan for col in ALL_COLS}
    rec.update(
        {
            "ipo_id": issue["ipo_id"],
            "market": issue["market"],
            "country": issue["country"],
            "exchange": issue["exchange"],
            "company": issue["company"],
            "symbol": issue["symbol"],
            "sector": issue["sector"],
            "open_date": pd.Timestamp(issue["open_date"]),
            "close_date": pd.Timestamp(issue["close_date"]),
            "listing_date": pd.Timestamp(issue["listing_date"]),
            "currency": issue["currency"],
            "price_low": float(issue["price_low"]),
            "price_high": float(issue["price_high"]),
            "issue_price": float(outcomes["final_offer_price"]),
            "lot_size": float(issue["lot_size"]),
            "issue_size_m": float(issue["issue_size_m"]),
            "fresh_issue_pct": float(issue["fresh_issue_pct"]),
            "ofs_pct": float(issue["ofs_pct"]),
            "list_open_gain_pct": float(outcomes["list_open_gain_pct"]),
            "list_high_gain_pct": float(outcomes["list_high_gain_pct"]),
            "list_low_gain_pct": float(outcomes["list_low_gain_pct"]),
            "list_close_gain_pct": float(outcomes["list_close_gain_pct"]),
            "idx_ret_5d": float(ctx_pre["idx_ret_5d"]),
            "idx_ret_20d": float(ctx_pre["idx_ret_20d"]),
            "idx_vol_20d": float(ctx_pre["idx_vol_20d"]),
            "vix_level": float(ctx_pre["vix_level"]),
            "idx_ret_issue_window": float(ctx_close["idx_ret_issue_window"]),
            "source": "synthetic_lifecycle",
            "source_url": "",
            "n_missing_core": 0,
        }
    )
    for key in SUB_COLS:
        val = close_ev["sub"].get(key)
        rec[key] = float(val) if val is not None else np.nan
    for day_str in ("1", "2", "3"):
        day_vals = day_figs.get(day_str, {})
        for cat in ("sub_qib", "sub_nii", "sub_retail", "sub_total"):
            val = day_vals.get(cat)
            rec[f"{cat}_d{day_str}"] = float(val) if val is not None else np.nan

    df = pd.DataFrame([rec])
    for col in ALL_COLS:
        if col in _STR_COLS:
            df[col] = df[col].astype("string")
        elif col in DATE_COLS:
            df[col] = pd.to_datetime(df[col]).astype("datetime64[ns]")
        elif col == "n_missing_core":
            df[col] = df[col].astype("int64")
        else:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
    return df[ALL_COLS].reset_index(drop=True)
