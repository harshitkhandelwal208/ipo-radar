"""Task 08G.1 regression tests: timestamp semantics, provider freshness, market index recovery,
calendar-aware PIT feature math, and strict readiness isolation.

100% offline and isolated: zero real HTTP calls, zero writes to live storage or repo data/raw.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx
import numpy as np
import pandas as pd
import pytest

from ipo_radar.data import context as ctx_mod, indices as idx_mod, label_audit as LA
from ipo_radar.errors import SourceError
from ipo_radar.live import (
    chittorgarh,
    nse,
    provider_verify as PV,
    readiness as RD,
    simulation as SIM,
    snapshots,
    storage as ST,
)
from ipo_radar.model import cutoffs, features as F, prospective as PR, research_bundle_07d as RB7, scheduler as MS
from ipo_radar.schema import LiveIPO, Sourced
from model_synth import make_ipos

pytestmark = pytest.mark.usefixtures("live_isolation")

IST = ZoneInfo("Asia/Kolkata")


def _cg_html(
    company: str,
    date_text: str,
    bid_dates: list[str] | None = None,
    *,
    qib: float = 1.5,
    total: float = 2.0,
) -> str:
    snaps = [
        {"bid_date": bd, "qib": qib, "nii": 1.2, "rii": 0.9, "total": total}
        for bd in (bid_dates or [])
    ]
    payload = ""
    if bid_dates is not None:
        escaped = json.dumps({"subscriptionDataResponse": {"ipoBiddingDetails": snaps}}).replace('"', '\\"')
        payload = f'<script>self.__next_f.push([1,"{escaped}"])</script>'
    return (
        f"<html><h1>{company} IPO Details</h1>"
        f"<table><tr><td>IPO Date</td><td>{date_text}</td></tr>"
        "<tr><td>Listing At</td><td>BSE, NSE</td></tr>"
        "<tr><td>Price Band</td><td>Rs 100 to Rs 110</td></tr></table>"
        f"{payload}</html>"
    )


def _nse_mock_from_map(
    *,
    current_rows: list[dict],
    bid_details_by_sym: dict[str, dict],
    idx_day: str = "11-Dec-2026",
) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path in ("/", "/market-data/all-upcoming-issues-ipo"):
            return httpx.Response(200, text="<html>warm</html>")
        if path == "/api/ipo-current-issue":
            return httpx.Response(200, json=current_rows)
        if path in ("/api/all-upcoming-issues", "/api/public-past-issues"):
            return httpx.Response(200, json=[])
        if path == "/api/ipo-bid-details":
            sym = request.url.params.get("symbol", "")
            return httpx.Response(200, json=bid_details_by_sym.get(sym, {"data": []}))
        if path == "/api/allIndices":
            return httpx.Response(
                200,
                json={
                    "timestamp": f"{idx_day} 15:30:00",
                    "data": [
                        {"index": "NIFTY 50", "previousDay": idx_day, "previousDayVal": 25921.8},
                        {"index": "INDIA VIX", "previousDay": idx_day, "previousDayVal": 14.85},
                    ],
                },
            )
        return httpx.Response(404)

    return httpx.MockTransport(handler)


def _cg_mock_from_pages(pages: dict[str, str]) -> httpx.MockTransport:
    links_html = "<html>" + "".join(f'<a href="{p}">{p}</a>' for p in pages) + "</html>"

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path in ("/", "/report/ipo-in-india-list-main-board-sme/82/all/", "/report/ipo-in-india-list-main-board-sme/82/mainboard/"):
            return httpx.Response(200, text=links_html)
        if path in pages:
            return httpx.Response(200, text=pages[path])
        return httpx.Response(404)

    return httpx.MockTransport(handler)


# ---------------------------------------------------------------------------
# 1-11: Timestamp conversions, provider timestamps, freshness & session cases
# ---------------------------------------------------------------------------

def test_1_utc_and_ist_conversions_and_date_boundary():
    # 17:07 IST -> 11:37 UTC
    dt_ist = datetime(2026, 12, 11, 17, 7, tzinfo=IST)
    dt_utc = cutoffs.normalize_utc(dt_ist)
    assert dt_utc == datetime(2026, 12, 11, 11, 37, tzinfo=timezone.utc)

    # 12:24 UTC -> 17:54 IST
    dt_1224_utc = datetime(2026, 12, 11, 12, 24, tzinfo=timezone.utc)
    assert dt_1224_utc.astimezone(IST) == datetime(2026, 12, 11, 17, 54, tzinfo=IST)

    # UTC date-boundary conversion: 02:30 IST on Dec 14 == 21:00 UTC on Dec 13
    html_early = _cg_html("Midnight Co", "14 to 16 Dec, 2026", ["Dec 14, 2026 02:30"])
    ipo = chittorgarh.parse_detail(html_early)
    src_ts = ipo.sub["sub_total"].source_timestamp
    assert src_ts is not None
    assert src_ts.astimezone(IST).date() == date(2026, 12, 14)
    assert cutoffs.normalize_utc(src_ts) == datetime(2026, 12, 13, 21, 0, tzinfo=timezone.utc)

    # Naive timestamps are rejected rather than guessing timezone
    with pytest.raises(ValueError, match="timezone-aware"):
        cutoffs.normalize_utc(datetime(2026, 12, 11, 17, 7))


def test_2_and_9_closed_rows_never_mask_active_row_timestamps(tmp_path: Path):
    """Exact reproduction of Task 08G discrepancy: closed row at 17:54 IST vs active row at 17:07 IST."""
    now_dt = datetime(2026, 12, 14, 5, 8, 29, tzinfo=timezone.utc)  # 10:38:29 IST Monday
    pages = {
        "/ipo/active-alpha-ipo/101/": _cg_html("Active Alpha", "11 to 15 Dec, 2026", ["Dec 11, 2026 17:07"]),
        "/ipo/closed-beta-ipo/102/": _cg_html("Closed Beta", "9 to 11 Dec, 2026", ["Dec 11, 2026 17:54"]),
    }
    with httpx.Client(transport=_cg_mock_from_pages(pages)) as cg_c:
        res = PV.verify_live_providers(
            config_dir=tmp_path,
            chittorgarh_client=cg_c,
            now_utc=now_dt,
            persist=False,
        )
    cg = res["providers"]["chittorgarh"]
    diag = cg["row_diagnostics"]
    assert cg["status"] == "stale_data"
    assert diag["active_bidding_count"] == 1
    assert diag["closed_or_listed_count"] == 1
    # Active timestamp (17:07 IST = 11:37 UTC) is reported, NOT closed row's 17:54 IST (12:24 UTC)
    assert diag["latest_observation_utc"] == "2026-12-11T11:37:00+00:00"
    assert diag["latest_observation_ist"] == "2026-12-11T17:07:00+05:30"
    assert diag["latest_closed_observation_utc"] == "2026-12-11T12:24:00+00:00"


def test_3_friday_observations_on_monday_remain_stale_under_strict_gate(tmp_path: Path):
    now_mon = datetime(2026, 12, 14, 5, 30, tzinfo=timezone.utc)  # Mon 11:00 IST (active bidding)
    fri_ts = datetime(2026, 12, 11, 11, 37, tzinfo=timezone.utc)  # Fri 17:07 IST
    rows = [
        LiveIPO(
            ipo_id="IN_MAIN:FRI",
            market="IN_MAIN",
            company="Fri Co",
            status="open",
            open_date=date(2026, 12, 11),
            close_date=date(2026, 12, 15),
            sub={"sub_total": Sourced(2.0, "chittorgarh", fri_ts, source_timestamp=fri_ts)},
        )
    ]
    diag = PV._inspect_ipo_rows(rows, now_dt=now_mon, stale_threshold_seconds=PV.DEFAULT_STALE_OBSERVATION_SECONDS)
    assert diag["is_stale"] is True
    assert diag["stale_active_ipo_count"] == 1
    assert diag["latest_observation_age_seconds"] == pytest.approx(237180.0)


def test_4_weekend_and_holiday_session_metadata_without_relaxing_strict_gate(tmp_path: Path):
    cfg = tmp_path / "cfg"
    cfg.mkdir(parents=True, exist_ok=True)
    cfg_toml = cfg / "config.toml"
    cfg_toml.write_text('[scheduler]\nholidays = ["2026-12-25"]\n', encoding="utf-8")

    # Saturday session summary
    sat_utc = datetime(2026, 12, 12, 6, 0, tzinfo=timezone.utc)  # Sat 11:30 IST
    res_sat = PV.verify_live_providers(config_dir=cfg, dry_run=True, now_utc=sat_utc)
    assert res_sat["market_session"]["is_weekend"] is True
    assert res_sat["market_session"]["is_trading_day"] is False
    assert res_sat["market_session"]["session_phase"] == "weekend"

    # Exchange holiday summary (Christmas 2026-12-25)
    hol_utc = datetime(2026, 12, 25, 6, 0, tzinfo=timezone.utc)
    res_hol = PV.verify_live_providers(config_dir=cfg, dry_run=True, now_utc=hol_utc)
    assert res_hol["market_session"]["is_holiday"] is True
    assert res_hol["market_session"]["is_trading_day"] is False
    assert res_hol["market_session"]["session_phase"] == "exchange_holiday"


def test_5_before_market_and_8_upcoming_and_9_closed_only_no_active(tmp_path: Path):
    # Before market (09:15 IST) on open_date with upcoming IPO (no sub) & historical closed IPO (old timestamp)
    before_mkt_utc = datetime(2026, 12, 14, 3, 45, tzinfo=timezone.utc)  # Mon 09:15 IST
    pages = {
        "/ipo/upcoming-new-ipo/201/": _cg_html("Upcoming New", "16 to 18 Dec, 2026", None),
        "/ipo/closed-old-ipo/202/": _cg_html("Closed Old", "1 to 3 Dec, 2026", ["Dec 03, 2026 17:54"]),
    }
    with httpx.Client(transport=_cg_mock_from_pages(pages)) as cg_c:
        res = PV.verify_live_providers(
            config_dir=tmp_path,
            chittorgarh_client=cg_c,
            now_utc=before_mkt_utc,
            persist=False,
        )
    assert res["market_session"]["session_phase"] == "pre_market"
    cg = res["providers"]["chittorgarh"]
    # Closed IPOs with old timestamps must NOT trigger stale_data when 0 active IPOs exist!
    assert cg["status"] == "healthy_no_active_ipos"
    assert cg["row_diagnostics"]["active_bidding_count"] == 0
    assert cg["row_diagnostics"]["upcoming_count"] == 1
    assert cg["row_diagnostics"]["closed_or_listed_count"] == 1
    assert cg["row_diagnostics"]["is_stale"] is False


def test_6_and_7_stale_during_bidding_and_mixed_fresh_stale_active_ipos(tmp_path: Path):
    now_dt = datetime(2026, 12, 14, 5, 30, tzinfo=timezone.utc)  # Mon 11:00 IST
    pages = {
        "/ipo/fresh-ipo/301/": _cg_html("Fresh Co", "14 to 16 Dec, 2026", ["Dec 14, 2026 10:55"]),
        "/ipo/stale-ipo/302/": _cg_html("Stale Co", "11 to 15 Dec, 2026", ["Dec 11, 2026 17:07"]),
    }
    with httpx.Client(transport=_cg_mock_from_pages(pages)) as cg_c:
        res = PV.verify_live_providers(
            config_dir=tmp_path,
            chittorgarh_client=cg_c,
            now_utc=now_dt,
            persist=False,
        )
    cg = res["providers"]["chittorgarh"]
    # Fresh active row MUST NOT mask stale active row!
    assert cg["status"] == "stale_data"
    assert res["status"] == "stale_data"
    assert res["verified"] is False
    diag = cg["row_diagnostics"]
    assert diag["active_bidding_count"] == 2
    assert diag["fresh_active_ipo_count"] == 1
    assert diag["stale_active_ipo_count"] == 1
    assert diag["latest_observation_utc"] == "2026-12-14T05:25:00+00:00"
    assert diag["oldest_active_observation_utc"] == "2026-12-11T11:37:00+00:00"
    assert diag["is_stale"] is True


def test_10_and_11_missing_invalid_future_timestamps_and_fetch_time_never_substitutes(tmp_path: Path):
    now_dt = datetime(2026, 12, 14, 5, 30, tzinfo=timezone.utc)  # Mon 11:00 IST

    # A. Missing provider timestamp: fetched_at is NOW, source_timestamp is None -> must NOT look fresh!
    nse_no_ts = _nse_mock_from_map(
        current_rows=[{
            "symbol": "NOTS",
            "companyName": "No Timestamp Co",
            "series": "EQ",
            "issueStartDate": "14-Dec-2026",
            "issueEndDate": "16-Dec-2026",
            "issuePrice": "100-110",
            "noOfTime": "1.50",
        }],
        bid_details_by_sym={
            "NOTS": {
                "data": [{"srNo": None, "category": "Total", "noOfTime": "1.50"}],
            }
        },
    )
    with httpx.Client(transport=nse_no_ts) as c_nse:
        res_no_ts = PV.verify_live_providers(config_dir=tmp_path, nse_client=c_nse, now_utc=now_dt, persist=False)
    assert res_no_ts["verified"] is False
    assert res_no_ts["providers"]["nse"]["status"] == "incomplete_response"
    assert res_no_ts["providers"]["nse"]["row_diagnostics"]["missing_timestamp_on_open_count"] == 1
    assert res_no_ts["providers"]["nse"]["row_diagnostics"]["latest_observation_utc"] is None

    # B. Invalid non-empty NSE updateTime -> unsupported_schema (parser failure recorded)
    nse_bad_ts = _nse_mock_from_map(
        current_rows=[{
            "symbol": "BADTS",
            "companyName": "Bad Timestamp Co",
            "series": "EQ",
            "issueStartDate": "14-Dec-2026",
            "issueEndDate": "16-Dec-2026",
            "issuePrice": "100-110",
            "noOfTime": "1.50",
        }],
        bid_details_by_sym={
            "BADTS": {
                "updateTime": "Updated as on invalid-date-here",
                "data": [{"srNo": None, "category": "Total", "noOfTime": "1.50"}],
            }
        },
    )
    with httpx.Client(transport=nse_bad_ts) as c_bad:
        res_bad = PV.verify_live_providers(config_dir=tmp_path, nse_client=c_bad, now_utc=now_dt, persist=False)
    assert res_bad["verified"] is False
    assert res_bad["providers"]["nse"]["status"] == "unsupported_schema"
    assert res_bad["providers"]["nse"]["stats"]["parser_failures"] >= 1

    # C. Future timestamp (> now + 5m) -> incomplete_response
    nse_fut = _nse_mock_from_map(
        current_rows=[{
            "symbol": "FUTTS",
            "companyName": "Future Timestamp Co",
            "series": "EQ",
            "issueStartDate": "14-Dec-2026",
            "issueEndDate": "16-Dec-2026",
            "issuePrice": "100-110",
            "noOfTime": "1.50",
        }],
        bid_details_by_sym={
            "FUTTS": {
                "updateTime": "Updated as on 14-Dec-2026 12:30:00 hrs",
                "data": [{"srNo": None, "category": "Total", "noOfTime": "1.50"}],
            }
        },
    )
    with httpx.Client(transport=nse_fut) as c_fut:
        res_fut = PV.verify_live_providers(config_dir=tmp_path, nse_client=c_fut, now_utc=now_dt, persist=False)
    assert res_fut["verified"] is False
    assert res_fut["providers"]["nse"]["status"] == "incomplete_response"
    assert res_fut["providers"]["nse"]["row_diagnostics"]["future_observation_timestamp_count"] == 1


# ---------------------------------------------------------------------------
# 12-18 & 26: Missing sessions, exchange holidays, incremental sync & safety
# ---------------------------------------------------------------------------

def _make_base_indices(dates: list[date], nifty_start: float = 22000.0, vix_val: float = 14.0) -> pd.DataFrame:
    rows = []
    for i, d in enumerate(dates):
        rows.append({"date": pd.Timestamp(d), "symbol": "NIFTY50", "close": nifty_start + i * 25.0})
        rows.append({"date": pd.Timestamp(d), "symbol": "INDIAVIX", "close": vix_val + (i % 3) * 0.1})
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[us]")
    df["close"] = df["close"].astype("float64")
    return df


def test_12_and_13_missing_trading_session_vs_legitimate_exchange_holiday():
    # Build 65 sessions from 2026-09-01 onwards respecting NSE_2026_HOLIDAYS + Muhurat special day
    all_sessions = idx_mod._expected_trading_days(
        date(2026, 9, 1),
        date(2026, 12, 11),
        holidays=MS.NSE_2026_HOLIDAYS,
        special_trading_days=MS.NSE_2026_SPECIAL_TRADING_DAYS,
    )
    full_df = _make_base_indices(all_sessions)
    cutoff_dt = datetime(2026, 12, 14, 4, 0, tzinfo=timezone.utc)  # Mon 09:30 IST

    # 13. With official holidays + special Muhurat trading day, zero missing sessions -> status == "ok"
    res_ok = ctx_mod.point_in_time_context(
        "IN_MAIN",
        indices=full_df,
        cutoff_utc=cutoff_dt,
        open_date=date(2026, 12, 14),
        holidays=MS.NSE_2026_HOLIDAYS,
        special_trading_days=MS.NSE_2026_SPECIAL_TRADING_DAYS,
    )
    assert res_ok["stale"] is False
    assert res_ok["status"] == "ok"
    assert math.isfinite(res_ok["idx_ret_5d"])
    assert math.isfinite(res_ok["idx_vol_20d"])
    assert math.isfinite(res_ok["idx_drawdown_60d"])

    # 13b. Even a long legitimate multi-day exchange closure (> 5 weekdays) is permitted when in `holidays`
    long_hols = set(MS.NSE_2026_HOLIDAYS) | {
        date(2026, 11, 30), date(2026, 12, 1), date(2026, 12, 2),
        date(2026, 12, 3), date(2026, 12, 4), date(2026, 12, 7),
    }
    closed_df = full_df[~full_df["date"].isin([pd.Timestamp(d) for d in long_hols])].reset_index(drop=True)
    res_long_hol = ctx_mod.point_in_time_context(
        "IN_MAIN",
        indices=closed_df,
        cutoff_utc=cutoff_dt,
        open_date=date(2026, 12, 14),
        holidays=long_hols,
        special_trading_days=MS.NSE_2026_SPECIAL_TRADING_DAYS,
    )
    assert res_long_hol["stale"] is False
    assert res_long_hol["status"] == "ok"

    # 12. Removing just ONE genuine trading day (2026-12-09, busday_count=2 <= 5!) MUST be rejected when calendar is active!
    missing_one = full_df[full_df["date"] != pd.Timestamp("2026-12-09")].reset_index(drop=True)
    res_gap = ctx_mod.point_in_time_context(
        "IN_MAIN",
        indices=missing_one,
        cutoff_utc=cutoff_dt,
        open_date=date(2026, 12, 14),
        holidays=MS.NSE_2026_HOLIDAYS,
        special_trading_days=MS.NSE_2026_SPECIAL_TRADING_DAYS,
    )
    assert res_gap["stale"] is True
    assert res_gap["status"] == "insufficient_market_history"
    assert math.isnan(res_gap["idx_ret_5d"])
    assert math.isnan(res_gap["idx_vol_20d"])


def _nse_hist_transport(
    n50_rows: list[dict],
    vix_rows: list[dict],
    *,
    fail_status: int | None = None,
) -> tuple[httpx.MockTransport, list[str]]:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        path = request.url.path
        if path in ("/", "/market-data/all-upcoming-issues-ipo"):
            return httpx.Response(200, text="<html>warm</html>")
        if fail_status is not None:
            return httpx.Response(fail_status, text="error")
        if path == "/api/historicalOR/indicesHistory":
            return httpx.Response(200, json={"data": n50_rows})
        if path == "/api/historicalOR/vixhistory":
            return httpx.Response(200, json={"data": vix_rows})
        return httpx.Response(404)

    return httpx.MockTransport(handler), calls


def test_14_15_16_17_18_26_incremental_market_history_recovery_and_safety(tmp_path: Path):
    pq = tmp_path / "indices.parquet"
    lc = tmp_path / "live-cache" / "live_indices.json"
    bdir = tmp_path / "backups"

    base_dates = [date(2026, 12, 7), date(2026, 12, 8), date(2026, 12, 9)]
    _make_base_indices(base_dates, nifty_start=25000.0, vix_val=14.0).to_parquet(pq, index=False)
    orig_bytes = pq.read_bytes()
    orig_sha = hashlib.sha256(orig_bytes).hexdigest()

    # 16. Conflicting observation on overlapping date (2026-12-09 differs by > 0.5%) -> abort without mutating!
    conflict_n50 = [
        {"EOD_TIMESTAMP": "09-DEC-2026", "EOD_CLOSE_INDEX_VAL": 29999.0},
        {"EOD_TIMESTAMP": "10-DEC-2026", "EOD_CLOSE_INDEX_VAL": 25100.0},
    ]
    tr_conf, _ = _nse_hist_transport(conflict_n50, [])
    with httpx.Client(transport=tr_conf) as c_conf:
        with pytest.raises(SourceError, match="conflicting observation"):
            idx_mod.sync_missing_market_indices(
                indices_path=pq,
                live_cache_path=lc,
                backup_dir=bdir,
                client=c_conf,
                end_date=date(2026, 12, 11),
                now_utc=datetime(2026, 12, 14, 5, 0, tzinfo=timezone.utc),
            )
    assert hashlib.sha256(pq.read_bytes()).hexdigest() == orig_sha

    # 17. Failed download preserves valid history intact
    tr_fail, _ = _nse_hist_transport([], [], fail_status=503)
    with httpx.Client(transport=tr_fail) as c_fail:
        with pytest.raises(SourceError, match="HTTP 503"):
            idx_mod.sync_missing_market_indices(
                indices_path=pq,
                live_cache_path=lc,
                backup_dir=bdir,
                client=c_fail,
                end_date=date(2026, 12, 11),
                now_utc=datetime(2026, 12, 14, 5, 0, tzinfo=timezone.utc),
            )
    assert hashlib.sha256(pq.read_bytes()).hexdigest() == orig_sha

    # 14 & 15 & 18. Incremental sync with duplicate rows in download + atomic replacement + backup
    n50_rows = [
        {"EOD_TIMESTAMP": "09-DEC-2026", "EOD_CLOSE_INDEX_VAL": 25050.0, "HI_TIMESTAMP": "2026-12-08T18:30:00.000Z"},
        {"EOD_TIMESTAMP": "10-DEC-2026", "EOD_CLOSE_INDEX_VAL": 25120.0, "HI_TIMESTAMP": "2026-12-09T18:30:00.000Z"},
        {"EOD_TIMESTAMP": "10-DEC-2026", "EOD_CLOSE_INDEX_VAL": 25120.0, "HI_TIMESTAMP": "2026-12-09T18:30:00.000Z"},  # dup
        {"EOD_TIMESTAMP": "11-DEC-2026", "EOD_CLOSE_INDEX_VAL": 25921.8, "HI_TIMESTAMP": "2026-12-10T18:30:00.000Z"},
    ]
    vix_rows = [
        {"EOD_TIMESTAMP": "09-DEC-2026", "EOD_CLOSE_INDEX_VAL": 14.2},
        {"EOD_TIMESTAMP": "10-DEC-2026", "EOD_CLOSE_INDEX_VAL": 14.5},
        {"EOD_TIMESTAMP": "11-DEC-2026", "EOD_CLOSE_INDEX_VAL": 14.85},
    ]
    tr_ok, calls_1 = _nse_hist_transport(n50_rows, vix_rows)
    with httpx.Client(transport=tr_ok) as c_ok:
        sync1 = idx_mod.sync_missing_market_indices(
            indices_path=pq,
            live_cache_path=lc,
            backup_dir=bdir,
            client=c_ok,
            end_date=date(2026, 12, 11),
            now_utc=datetime(2026, 12, 14, 5, 0, tzinfo=timezone.utc),
        )
    assert sync1["ok"] is True
    assert sync1["total_added_rows"] == 4  # 2 NIFTY50 + 2 INDIAVIX
    assert sync1["backup"] is not None
    assert sync1["backup"]["sha256"] == orig_sha
    assert Path(sync1["backup"]["backup_path"]).read_bytes() == orig_bytes
    df_after = pd.read_parquet(pq)
    assert len(df_after) == 10
    assert df_after.duplicated(subset=["symbol", "date"]).sum() == 0
    # Existing Dec 9 value preserved and Dec 11 recovered
    assert float(df_after[(df_after["symbol"] == "NIFTY50") & (df_after["date"] == pd.Timestamp("2026-12-11"))]["close"].iloc[0]) == pytest.approx(25921.8)
    # Atomic write leaves no leftover .tmp files
    assert [p.name for p in tmp_path.glob("*.tmp")] == []
    # Provenance & retrieval timestamps persisted privately
    lc_data = json.loads(lc.read_text(encoding="utf-8"))
    assert len(lc_data["observations"]) == 6
    assert all("retrieved_at_utc" in o and "available_at_utc" in o for o in lc_data["observations"])

    # 26. Repeated recovery is idempotent (0 new fetches, 0 added rows, identical SHA-256)
    sha_after_1 = hashlib.sha256(pq.read_bytes()).hexdigest()
    tr_rep, calls_2 = _nse_hist_transport([], [])
    with httpx.Client(transport=tr_rep) as c_rep:
        sync2 = idx_mod.sync_missing_market_indices(
            indices_path=pq,
            live_cache_path=lc,
            backup_dir=bdir,
            client=c_rep,
            end_date=date(2026, 12, 11),
            now_utc=datetime(2026, 12, 14, 5, 0, tzinfo=timezone.utc),
        )
    assert sync2["total_added_rows"] == 0
    assert hashlib.sha256(pq.read_bytes()).hexdigest() == sha_after_1
    assert not any("/api/historicalOR/" in u for u in calls_2)


# ---------------------------------------------------------------------------
# 19-24: Market feature math, insufficient obs, leakage, bundle integrity, parity
# ---------------------------------------------------------------------------

def test_19_20_21_22_24_market_feature_math_leakage_and_parity():
    days = [d.date() for d in pd.bdate_range("2026-08-03", "2026-12-14")]
    rng = np.random.default_rng(42)
    closes = 23000.0 * np.exp(np.cumsum(rng.normal(0.0004, 0.009, len(days))))
    vix = 13.0 + np.sin(np.arange(len(days)) * 0.2)
    df = pd.concat(
        [
            pd.DataFrame({"date": pd.to_datetime(days), "symbol": "NIFTY50", "close": closes}),
            pd.DataFrame({"date": pd.to_datetime(days), "symbol": "INDIAVIX", "close": vix}),
        ],
        ignore_index=True,
    )

    open_d = date(2026, 12, 14)
    # 22. Same-day close leakage prevention: Dec 14 15:00 IST (< 15:30 close) excludes Dec 14 close
    pit_early = ctx_mod.point_in_time_context(
        "IN_MAIN",
        indices=df,
        cutoff_utc=datetime(2026, 12, 14, 9, 30, tzinfo=timezone.utc),  # 15:00 IST
    )
    assert pit_early["context_as_of"] == date(2026, 12, 11)
    # After 15:30 IST close on Dec 14 -> Dec 14 close IS available when open_date is None
    pit_after = ctx_mod.point_in_time_context(
        "IN_MAIN",
        indices=df,
        cutoff_utc=datetime(2026, 12, 14, 10, 5, tzinfo=timezone.utc),  # 15:35 IST
    )
    assert pit_after["context_as_of"] == date(2026, 12, 14)

    # 19 & 20. Exact 5-session return and 20-session volatility for open_date = 2026-12-14
    pit = ctx_mod.point_in_time_context(
        "IN_MAIN",
        indices=df,
        cutoff_utc=datetime(2026, 12, 14, 11, 0, tzinfo=timezone.utc),
        open_date=open_d,
    )
    assert pit["context_as_of"] == date(2026, 12, 11)
    idx_before = [i for i, d in enumerate(days) if d < open_d]
    p = idx_before[-1]
    exp_ret5 = (closes[p] / closes[p - 5] - 1.0) * 100.0
    exp_ret10 = (closes[p] / closes[p - 10] - 1.0) * 100.0
    exp_ret20 = (closes[p] / closes[p - 20] - 1.0) * 100.0
    exp_vol20 = float(np.std(np.diff(np.log(closes[p - 20 : p + 1])), ddof=1) * np.sqrt(252) * 100.0)
    exp_dd60 = (closes[p] / np.max(closes[p - 59 : p + 1]) - 1.0) * 100.0
    assert pit["idx_ret_5d"] == pytest.approx(exp_ret5)
    assert pit["idx_ret_10d"] == pytest.approx(exp_ret10)
    assert pit["idx_ret_20d"] == pytest.approx(exp_ret20)
    assert pit["idx_vol_20d"] == pytest.approx(exp_vol20)
    assert pit["idx_drawdown_60d"] == pytest.approx(exp_dd60)
    assert pit["vix_level"] == pytest.approx(float(vix[p]))

    # 24. Historical vs live feature parity
    hist_row = pd.DataFrame([{"ipo_id": "IN_MAIN:X", "market": "IN_MAIN", "open_date": open_d, "close_date": date(2026, 12, 16)}])
    hist_ctx = ctx_mod.add_context(hist_row, df).iloc[0]
    hist_ext = ctx_mod.compute_extended_market_features(hist_row, df, date_col="open_date").iloc[0]
    assert pit["idx_ret_5d"] == pytest.approx(float(hist_ctx["idx_ret_5d"]))
    assert pit["idx_ret_20d"] == pytest.approx(float(hist_ctx["idx_ret_20d"]))
    assert pit["idx_vol_20d"] == pytest.approx(float(hist_ctx["idx_vol_20d"]))
    assert pit["vix_level"] == pytest.approx(float(hist_ctx["vix_level"]))
    assert pit["idx_ret_10d"] == pytest.approx(float(hist_ext["idx_ret_10d"]))
    assert pit["idx_drawdown_60d"] == pytest.approx(float(hist_ext["idx_drawdown_60d"]))

    # 21. Insufficient observations produce NaN for longer windows while retaining shorter valid windows
    short_days = days[-10:]  # 10 obs -> idx_ret_5d valid (pos=9 >= 5), 10d/20d/vol20/dd60 NaN
    short_df = df[df["date"].isin(pd.to_datetime(short_days))].reset_index(drop=True)
    pit_short = ctx_mod.point_in_time_context(
        "IN_MAIN",
        indices=short_df,
        cutoff_utc=datetime(2026, 12, 14, 11, 0, tzinfo=timezone.utc),
        open_date=open_d,
    )
    assert math.isfinite(pit_short["idx_ret_5d"])
    assert math.isnan(pit_short["idx_ret_10d"])
    assert math.isnan(pit_short["idx_ret_20d"])
    assert math.isnan(pit_short["idx_vol_20d"])
    assert math.isnan(pit_short["idx_drawdown_60d"])


def test_23_and_25_frozen_artifact_integrity_and_strict_readiness_rejects_stale(tmp_path: Path):
    priv = tmp_path / "priv"
    priv.mkdir(parents=True, exist_ok=True)
    os.chmod(priv, 0o700)
    snapshots.migrate(priv / "state.sqlite")
    os.chmod(priv / "state.sqlite", 0o600)
    ST.init_storage(config_dir=priv)
    ST.repair_permissions(config_dir=priv)

    now_dt = datetime(2026, 12, 14, 5, 30, tzinfo=timezone.utc)
    hist, indices = SIM._make_synthetic_history_and_indices(date(2026, 12, 14))
    bdir = SIM._build_lightweight_synthetic_bundle(tmp_path / "bundle", hist, indices)
    audit_pq = tmp_path / "audited.parquet"
    LA.write_audited_training_parquet(make_ipos(n_per_year=6, years=[2024, 2025], seed=7), audit_pq)
    idx_pq = tmp_path / "indices.parquet"
    indices.to_parquet(idx_pq, index=False)

    # 23. Tampering with bundle artifact is rejected by manifest verification
    manifest = json.loads((bdir / "bundle_manifest.json").read_text(encoding="utf-8"))
    assert manifest["contract_version"] == "07d.1-research-v1"
    bad_bdir = SIM._build_bad_bundle(tmp_path / "bad_bundle")
    with pytest.raises(RB7.ResearchBundleError):
        RB7.load_and_validate_research_bundle(bad_bdir)

    # 25. Strict readiness continues rejecting genuinely stale provider verification
    pages = {
        "/ipo/active-alpha-ipo/101/": _cg_html("Active Alpha", "11 to 15 Dec, 2026", ["Dec 11, 2026 17:07"]),
    }
    with httpx.Client(transport=_cg_mock_from_pages(pages)) as cg_c:
        pv = PV.verify_live_providers(
            config_dir=priv,
            chittorgarh_client=cg_c,
            now_utc=now_dt,
            persist=True,
            indices_parquet=idx_pq,
        )
    assert pv["status"] == "stale_data"
    assert pv["verified"] is False

    rd = RD.evaluate_readiness(
        config_dir=priv,
        bundle_dir=bdir,
        ipos_path=audit_pq,
        indices_parquet=idx_pq,
        now_utc=now_dt,
    )
    assert rd["ready_for_live_collection"] is False
    assert rd["preflight"]["ready_for_operator_activation"] is False
    assert "insufficient_provider_verification_evidence" in rd["preflight"]["blocker_reason_codes"]
