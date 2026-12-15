"""Task 08G.2 — Offline provider resilience, capability analysis, and 24-scenario outage/equivalence tests.

Runs strictly isolated in `tmp_path` with zero live HTTP calls and zero mutation of genuine storage.
"""
from __future__ import annotations

import hashlib
import json
from datetime import date, datetime, timezone
from pathlib import Path

import pytest
from typer.testing import CliRunner

from ipo_radar import config
from ipo_radar.cli.app import app
from ipo_radar.live import merge as merge_mod, provider_resilience as PR
from ipo_radar.schema import LiveIPO, Sourced

pytestmark = pytest.mark.usefixtures("live_isolation")

NOW_UTC = datetime(2026, 12, 14, 6, 30, 0, tzinfo=timezone.utc)  # 12:00 IST Monday
FRESH_TS = datetime(2026, 12, 14, 6, 15, 0, tzinfo=timezone.utc)
STALE_TS = datetime(2026, 12, 11, 11, 37, 0, tzinfo=timezone.utc)
FUTURE_TS = datetime(2026, 12, 14, 9, 0, 0, tzinfo=timezone.utc)


def _fresh_row(
    ipo_id: str,
    *,
    ts: datetime | None = FRESH_TS,
    stale: bool = False,
    missing_sub: bool = False,
    missing_ts: bool = False,
) -> dict:
    return {
        "ipo_id": ipo_id,
        "open_date": "2026-12-11",
        "close_date": "2026-12-15",
        "latest_observation_utc": ts.isoformat() if ts is not None and not missing_ts else None,
        "latest_observation_ist": None,
        "age_seconds": None if ts is None or missing_ts else round((NOW_UTC - ts).total_seconds(), 2),
        "is_stale": stale,
        "missing_subscription": missing_sub,
        "missing_source_timestamp": missing_ts and not missing_sub,
    }


def _provider_entry(
    name: str,
    *,
    status: str = "healthy",
    connectivity_ok: bool = True,
    parser_compatible: bool = True,
    active_rows: list[dict] | None = None,
    closed_count: int = 0,
    upcoming_count: int = 0,
    parser_failures: int = 0,
    skipped_pages: int = 0,
    missing_sched: int = 0,
    missing_sub: int = 0,
    missing_ts: int = 0,
    future_ts: int = 0,
) -> dict:
    rows = active_rows or []
    fresh_n = sum(1 for r in rows if r.get("latest_observation_utc") and not r.get("is_stale"))
    stale_n = sum(1 for r in rows if r.get("latest_observation_utc") and r.get("is_stale"))
    return {
        "provider": name,
        "status": status,
        "connectivity_ok": connectivity_ok,
        "parser_compatible": parser_compatible,
        "stats": {"parser_failures": parser_failures, "skipped_pages": skipped_pages},
        "row_diagnostics": {
            "row_count": len(rows) + closed_count + upcoming_count,
            "active_bidding_count": len(rows),
            "upcoming_count": upcoming_count,
            "closed_or_listed_count": closed_count,
            "fresh_active_ipo_count": fresh_n,
            "stale_active_ipo_count": stale_n,
            "missing_schedule_on_open_count": missing_sched,
            "missing_sub_on_open_count": missing_sub,
            "missing_timestamp_on_open_count": missing_ts,
            "future_observation_timestamp_count": future_ts,
            "is_stale": stale_n > 0,
            "active_ipo_freshness": rows,
        },
    }


def _live_ipo(
    ipo_id: str = "alpha tech",
    *,
    market: str = "IN_MAIN",
    exchange: str = "NSE/BSE",
    status: str = "open",
    lot_size: int | None = 15,
    issue_size_m: float | None = 5000.0,
    price_low: float | None = 95.0,
    price_high: float | None = 100.0,
    open_date: date | None = date(2026, 12, 11),
    close_date: date | None = date(2026, 12, 15),
    listing_date: date | None = date(2026, 12, 18),
    sub_source: str = "chittorgarh",
    include_splits: bool = True,
    sub_ts: datetime | None = FRESH_TS,
    sources: list[str] | None = None,
) -> LiveIPO:
    sub = {"sub_total": Sourced(2.4, sub_source, source_timestamp=sub_ts)}
    if include_splits:
        sub["sub_qib"] = Sourced(3.1, sub_source, source_timestamp=sub_ts)
        sub["sub_nii"] = Sourced(2.0, sub_source, source_timestamp=sub_ts)
        sub["sub_retail"] = Sourced(1.8, sub_source, source_timestamp=sub_ts)
    return LiveIPO(
        ipo_id=ipo_id,
        market=market,
        company=ipo_id.title(),
        symbol="ALPHA",
        exchange=exchange,
        status=status,
        open_date=open_date,
        close_date=close_date,
        listing_date=listing_date,
        price_low=price_low,
        price_high=price_high,
        lot_size=lot_size,
        issue_size_m=issue_size_m,
        fresh_issue_pct=80.0 if issue_size_m is not None else None,
        sub=sub,
        sources=sources if sources is not None else (["nse", "chittorgarh"] if sub_source == "chittorgarh" else ["nse"]),
    )


def _eval(
    tmp_path: Path,
    *,
    nse_entry: dict,
    cg_entry: dict,
    ipos: list[LiveIPO],
    index_complete: bool = True,
    index_rows: int = 5439,
    expired: bool = False,
    quarantined_aliases: list[dict] | None = None,
    duplicate_conflicts: list[dict] | None = None,
    timestamp_conflicts: list[dict] | None = None,
    experiment_policy: dict | None = None,
) -> dict:
    return PR.evaluate_provider_capabilities(
        config_dir=tmp_path,
        live_cache_dir=tmp_path / "cache",
        state_db=tmp_path / "state.sqlite",
        indices_parquet=tmp_path / "missing_indices.parquet",
        audited_parquet=tmp_path / "missing_audited.parquet",
        bundle_dir=tmp_path / "missing_bundle",
        now_utc=NOW_UTC,
        verification_override={
            "exists": True,
            "expired": expired,
            "providers": {"nse": nse_entry, "chittorgarh": cg_entry},
        },
        ipos_override=ipos,
        index_readiness_override={
            "row_count": index_rows,
            "recent_history_complete": index_complete,
            "missing_recent_sessions": 0 if index_complete else 3,
            "latest_date": "2026-12-11" if index_complete else None,
            "freshness_status": "fresh" if index_complete else "stale",
        },
        quarantined_aliases_override=quarantined_aliases,
        duplicate_conflicts_override=duplicate_conflicts,
        timestamp_conflicts_override=timestamp_conflicts,
        experiment_policy_override=experiment_policy,
    )


def test_scenario_01_both_providers_healthy(tmp_path: Path):
    res = _eval(
        tmp_path,
        nse_entry=_provider_entry("nse", active_rows=[_fresh_row("alpha tech")]),
        cg_entry=_provider_entry("chittorgarh", active_rows=[_fresh_row("alpha tech")]),
        ipos=[_live_ipo("alpha tech")],
    )
    assert res["operational_mode"] == "MODE_A_FULL_COVERAGE"
    assert res["provider_health"]["nse"]["state"] == "HEALTHY"
    assert res["provider_health"]["chittorgarh"]["state"] == "HEALTHY"
    assert res["current_policy_eligibility"]["ready_for_forecasting"] is True
    assert res["current_policy_eligibility"]["eligible_ipo_count"] == 1
    assert "close" in res["current_policy_eligibility"]["eligible_prediction_windows"]["alpha tech"]
    assert res["prediction_emitted"] is False
    assert res["experiment_activated"] is False


def test_scenario_02_nse_healthy_chittorgarh_stale(tmp_path: Path):
    res = _eval(
        tmp_path,
        nse_entry=_provider_entry("nse", active_rows=[_fresh_row("alpha tech")]),
        cg_entry=_provider_entry("chittorgarh", status="stale_data", active_rows=[_fresh_row("alpha tech", ts=STALE_TS, stale=True)]),
        ipos=[_live_ipo("alpha tech", sub_source="nse", sources=["nse", "chittorgarh"])],
    )
    assert res["provider_health"]["nse"]["state"] == "HEALTHY"
    assert res["provider_health"]["chittorgarh"]["state"] == "STALE"
    assert res["operational_mode"] == "MODE_C_OBSERVATION_ONLY"
    assert res["current_policy_eligibility"]["ready_for_forecasting"] is False
    assert res["current_policy_eligibility"]["eligible_ipo_count"] == 0
    assert "chittorgarh_observation_stale" in res["explicit_abstention_reasons"]["alpha tech"]
    assert res["hypothetical_eligibility"]["applies_to_live_operation"] is False
    assert res["hypothetical_eligibility"]["requires_new_experiment"] is True


def test_scenario_03_nse_healthy_chittorgarh_unavailable(tmp_path: Path):
    res = _eval(
        tmp_path,
        nse_entry=_provider_entry("nse", active_rows=[_fresh_row("alpha tech")]),
        cg_entry=_provider_entry("chittorgarh", status="temporarily_unavailable", connectivity_ok=False),
        ipos=[_live_ipo("alpha tech", sub_source="nse", lot_size=None, issue_size_m=None, listing_date=None)],
    )
    assert res["provider_health"]["chittorgarh"]["state"] == "UNAVAILABLE"
    assert res["operational_mode"] == "MODE_C_OBSERVATION_ONLY"
    assert res["current_policy_eligibility"]["eligible_ipo_count"] == 0
    assert "chittorgarh_unavailable" in res["explicit_abstention_reasons"]["alpha tech"]


def test_scenario_04_nse_unavailable_chittorgarh_healthy(tmp_path: Path):
    res = _eval(
        tmp_path,
        nse_entry=_provider_entry("nse", status="rate_limited", connectivity_ok=False),
        cg_entry=_provider_entry("chittorgarh", active_rows=[_fresh_row("alpha tech")]),
        ipos=[_live_ipo("alpha tech", sources=["chittorgarh"])],
    )
    assert res["provider_health"]["nse"]["state"] == "UNAVAILABLE"
    assert res["provider_health"]["chittorgarh"]["state"] == "HEALTHY"
    assert res["operational_mode"] == "MODE_C_OBSERVATION_ONLY"
    assert res["current_policy_eligibility"]["eligible_ipo_count"] == 0
    assert "nse_unavailable" in res["explicit_abstention_reasons"]["alpha tech"]


def test_scenario_05_both_providers_unavailable(tmp_path: Path):
    res = _eval(
        tmp_path,
        nse_entry=_provider_entry("nse", status="temporarily_unavailable", connectivity_ok=False),
        cg_entry=_provider_entry("chittorgarh", status="temporarily_unavailable", connectivity_ok=False),
        ipos=[_live_ipo("alpha tech")],
    )
    assert res["operational_mode"] == "MODE_D_ABSTENTION"
    assert res["current_policy_eligibility"]["ready_for_forecasting"] is False
    assert res["current_policy_eligibility"]["eligible_ipo_count"] == 0


def test_scenario_06_fresh_nse_with_stale_chittorgarh_rows(tmp_path: Path):
    res = _eval(
        tmp_path,
        nse_entry=_provider_entry("nse", active_rows=[_fresh_row("alpha tech")]),
        cg_entry=_provider_entry("chittorgarh", status="stale_data", active_rows=[_fresh_row("alpha tech", ts=STALE_TS, stale=True)]),
        ipos=[_live_ipo("alpha tech", sub_source="nse")],
    )
    cov = res["source_coverage_by_ipo"]["alpha tech"]
    assert cov["nse_observation_fresh"] is True
    assert cov["chittorgarh_observation_fresh"] is False
    assert res["current_policy_eligibility"]["eligible_prediction_windows"]["alpha tech"] == []


def test_scenario_07_one_stale_ipo_among_fresh_ipos(tmp_path: Path):
    res = _eval(
        tmp_path,
        nse_entry=_provider_entry("nse", active_rows=[_fresh_row("fresh ipo"), _fresh_row("stale ipo")]),
        cg_entry=_provider_entry(
            "chittorgarh",
            status="stale_data",
            active_rows=[_fresh_row("fresh ipo"), _fresh_row("stale ipo", ts=STALE_TS, stale=True)],
        ),
        ipos=[_live_ipo("fresh ipo"), _live_ipo("stale ipo")],
    )
    assert res["provider_health"]["chittorgarh"]["state"] == "PARTIAL"
    assert res["provider_health"]["chittorgarh"]["stale_active_ipo_count"] == 1
    assert res["provider_health"]["chittorgarh"]["fresh_active_ipo_count"] == 1
    assert "chittorgarh_observation_stale" in res["explicit_abstention_reasons"]["stale ipo"]
    assert res["current_policy_eligibility"]["eligible_prediction_windows"]["stale ipo"] == []
    assert res["current_policy_eligibility"]["ready_for_forecasting"] is False


def test_scenario_08_bse_only_ipo_absent_from_nse(tmp_path: Path):
    res = _eval(
        tmp_path,
        nse_entry=_provider_entry("nse", active_rows=[_fresh_row("alpha tech")]),
        cg_entry=_provider_entry("chittorgarh", active_rows=[_fresh_row("alpha tech"), _fresh_row("bse sme co")]),
        ipos=[
            _live_ipo("alpha tech"),
            _live_ipo("bse sme co", market="IN_SME", exchange="BSE", sources=["chittorgarh"]),
        ],
    )
    cov = res["source_coverage_by_ipo"]["bse sme co"]
    assert cov["exchange"] == "BSE"
    assert cov["market"] == "IN_SME"
    assert cov["providers_present"] == ["chittorgarh"]
    assert cov["missing_providers"] == ["nse"]


def test_scenario_09_sme_ipo_missing_category_data(tmp_path: Path):
    res = _eval(
        tmp_path,
        nse_entry=_provider_entry("nse", active_rows=[_fresh_row("sme co")]),
        cg_entry=_provider_entry("chittorgarh", active_rows=[_fresh_row("sme co")]),
        ipos=[_live_ipo("sme co", market="IN_SME", exchange="NSE", include_splits=False)],
    )
    fc = res["feature_coverage_by_ipo"]["sme co"]
    assert fc["has_sub_total"] is True
    assert fc["has_category_splits"] is False


def test_scenario_10_conflicting_subscription_categories(tmp_path: Path):
    nse_row = _live_ipo("conflict co", exchange="NSE", sub_source="nse", include_splits=False, sources=["nse"])
    cg_row = _live_ipo("conflict co", exchange="BSE", sub_source="chittorgarh", include_splits=True, sources=["chittorgarh"])
    merged = merge_mod.merge_sources([nse_row], [cg_row], failures={}, today=date(2026, 12, 14))
    assert merged[0].sub["sub_total"].source == "nse"
    assert merged[0].sub["sub_qib"].source == "chittorgarh"
    res = _eval(
        tmp_path,
        nse_entry=_provider_entry("nse", active_rows=[_fresh_row("conflict co")]),
        cg_entry=_provider_entry("chittorgarh", status="stale_data", active_rows=[_fresh_row("conflict co", ts=STALE_TS, stale=True)]),
        ipos=[_live_ipo("conflict co", sub_source="nse", include_splits=False)],
    )
    assert "missing_category_splits" in res["explicit_abstention_reasons"]["conflict co"]
    assert "incompatible_subscription_semantics" in res["explicit_abstention_reasons"]["conflict co"]


def test_scenario_11_conflicting_timestamps(tmp_path: Path):
    res = _eval(
        tmp_path,
        nse_entry=_provider_entry("nse", active_rows=[_fresh_row("alpha tech")]),
        cg_entry=_provider_entry("chittorgarh", active_rows=[_fresh_row("alpha tech")]),
        ipos=[_live_ipo("alpha tech")],
        timestamp_conflicts=[{"ipo_id": "alpha tech", "detail": "non_monotonic_day_order"}],
    )
    assert "timestamp_conflict" in res["explicit_abstention_reasons"]["alpha tech"]
    assert res["current_policy_eligibility"]["eligible_ipo_count"] == 0
    assert res["hypothetical_eligibility"]["scenarios"]["nse_first_mainboard_new_experiment"]["would_cover_ipo_count"] == 0


def test_scenario_12_missing_source_timestamps(tmp_path: Path):
    res = _eval(
        tmp_path,
        nse_entry=_provider_entry("nse", status="incomplete_response", active_rows=[_fresh_row("alpha tech", ts=None, missing_ts=True)], missing_ts=1),
        cg_entry=_provider_entry("chittorgarh", active_rows=[_fresh_row("alpha tech")]),
        ipos=[_live_ipo("alpha tech", sub_ts=None)],
    )
    assert res["provider_health"]["nse"]["state"] == "PARTIAL"
    assert "nse_missing_source_timestamp" in res["explicit_abstention_reasons"]["alpha tech"]
    assert res["current_policy_eligibility"]["eligible_ipo_count"] == 0


def test_scenario_13_incorrect_company_aliases_quarantined(tmp_path: Path):
    res = _eval(
        tmp_path,
        nse_entry=_provider_entry("nse", active_rows=[_fresh_row("alpha tech")]),
        cg_entry=_provider_entry("chittorgarh", active_rows=[_fresh_row("alpha tech")]),
        ipos=[_live_ipo("alpha tech")],
        quarantined_aliases=[{"left_id": "alpha tech", "right_id": "alpha technologies", "reason": "ambiguous"}],
    )
    assert "alias_quarantine" in res["explicit_abstention_reasons"]["alpha tech"]
    assert res["current_policy_eligibility"]["eligible_ipo_count"] == 0
    assert res["hypothetical_eligibility"]["scenarios"]["nse_first_mainboard_new_experiment"]["would_cover_ipo_count"] == 0


def test_scenario_14_partial_provider_parser_failure(tmp_path: Path):
    res = _eval(
        tmp_path,
        nse_entry=_provider_entry("nse", active_rows=[_fresh_row("alpha tech")]),
        cg_entry=_provider_entry("chittorgarh", status="incomplete_response", active_rows=[_fresh_row("alpha tech")], parser_failures=1, skipped_pages=1),
        ipos=[_live_ipo("alpha tech")],
    )
    assert res["provider_health"]["chittorgarh"]["state"] == "PARTIAL"
    assert res["operational_mode"] == "MODE_C_OBSERVATION_ONLY"
    assert res["current_policy_eligibility"]["ready_for_forecasting"] is False

    unreadable = PR.classify_provider_state(
        _provider_entry("chittorgarh", status="unsupported_schema", parser_compatible=False, parser_failures=1)
    )
    assert unreadable["state"] == "SCHEMA_INCOMPATIBLE"


def test_scenario_15_fresh_provider_data_missing_required_features(tmp_path: Path):
    res = _eval(
        tmp_path,
        nse_entry=_provider_entry("nse", active_rows=[_fresh_row("alpha tech")]),
        cg_entry=_provider_entry("chittorgarh", active_rows=[_fresh_row("alpha tech")]),
        ipos=[_live_ipo("alpha tech", lot_size=None, issue_size_m=None, price_low=None, price_high=None, listing_date=None)],
    )
    missing = res["missing_required_features"]["alpha tech"]
    for feat in ("log_issue_size_m", "lot_size", "log_price_ref", "price_band_width_pct", "listing_month"):
        assert feat in missing
    reasons = res["explicit_abstention_reasons"]["alpha tech"]
    assert "missing_lot_size" in reasons
    assert "missing_issue_size_m" in reasons
    assert "missing_price_band" in reasons
    assert res["current_policy_eligibility"]["eligible_ipo_count"] == 0


def test_scenario_16_historical_cache_available_but_expired_or_stale(tmp_path: Path):
    res = _eval(
        tmp_path,
        nse_entry=_provider_entry("nse", active_rows=[_fresh_row("alpha tech")]),
        cg_entry=_provider_entry("chittorgarh", active_rows=[_fresh_row("alpha tech")]),
        ipos=[_live_ipo("alpha tech")],
        expired=True,
    )
    assert res["provider_verification_expired"] is True
    assert res["provider_health"]["nse"]["state"] == "UNKNOWN"
    assert res["provider_health"]["chittorgarh"]["state"] == "UNKNOWN"
    assert res["operational_mode"] == "MODE_D_ABSTENTION"
    assert res["current_policy_eligibility"]["eligible_ipo_count"] == 0


def test_scenario_17_duplicate_observations(tmp_path: Path):
    res = _eval(
        tmp_path,
        nse_entry=_provider_entry("nse", active_rows=[_fresh_row("alpha tech")]),
        cg_entry=_provider_entry("chittorgarh", active_rows=[_fresh_row("alpha tech")]),
        ipos=[_live_ipo("alpha tech")],
        duplicate_conflicts=[{"ipo_id": "alpha tech", "day": 1}],
    )
    assert "duplicate_observation_conflict" in res["explicit_abstention_reasons"]["alpha tech"]
    assert res["current_policy_eligibility"]["eligible_ipo_count"] == 0


def test_scenario_18_closed_ipo_cannot_mask_active_staleness(tmp_path: Path):
    res = _eval(
        tmp_path,
        nse_entry=_provider_entry("nse", active_rows=[_fresh_row("open co")], closed_count=5),
        cg_entry=_provider_entry("chittorgarh", status="stale_data", active_rows=[_fresh_row("open co", ts=STALE_TS, stale=True)], closed_count=5),
        ipos=[
            _live_ipo("open co", status="open"),
            _live_ipo("closed co", status="closed", open_date=date(2026, 12, 5), close_date=date(2026, 12, 9), listing_date=date(2026, 12, 12)),
        ],
    )
    assert "issue_not_active_bidding" in res["explicit_abstention_reasons"]["closed co"]
    assert "chittorgarh_observation_stale" in res["explicit_abstention_reasons"]["open co"]
    assert res["current_policy_eligibility"]["eligible_prediction_windows"]["open co"] == []
    assert res["current_policy_eligibility"]["eligible_prediction_windows"]["closed co"] == []


def test_scenario_19_future_timestamps(tmp_path: Path):
    res = _eval(
        tmp_path,
        nse_entry=_provider_entry("nse", status="incomplete_response", active_rows=[_fresh_row("alpha tech", ts=FUTURE_TS)], future_ts=1),
        cg_entry=_provider_entry("chittorgarh", active_rows=[_fresh_row("alpha tech")]),
        ipos=[_live_ipo("alpha tech")],
    )
    assert res["provider_health"]["nse"]["state"] == "PARTIAL"
    assert res["current_policy_eligibility"]["eligible_ipo_count"] == 0


def test_scenario_20_source_recovery_after_outage(tmp_path: Path):
    during_outage = _eval(
        tmp_path,
        nse_entry=_provider_entry("nse", active_rows=[_fresh_row("alpha tech")]),
        cg_entry=_provider_entry("chittorgarh", status="temporarily_unavailable", connectivity_ok=False),
        ipos=[_live_ipo("alpha tech", sub_source="nse")],
    )
    recovered = _eval(
        tmp_path,
        nse_entry=_provider_entry("nse", active_rows=[_fresh_row("alpha tech")]),
        cg_entry=_provider_entry("chittorgarh", active_rows=[_fresh_row("alpha tech")]),
        ipos=[_live_ipo("alpha tech", sub_source="chittorgarh")],
    )
    assert during_outage["operational_mode"] == "MODE_C_OBSERVATION_ONLY"
    assert during_outage["current_policy_eligibility"]["eligible_ipo_count"] == 0
    assert recovered["operational_mode"] == "MODE_A_FULL_COVERAGE"
    assert recovered["current_policy_eligibility"]["eligible_ipo_count"] == 1


def test_scenario_21_equivalent_values_incompatible_denominators(tmp_path: Path):
    assert PR.SOURCE_SEMANTIC_COMPATIBILITY["nse_single_exchange_sub"]["compatible_with_07d1"] is False
    res = _eval(
        tmp_path,
        nse_entry=_provider_entry("nse", active_rows=[_fresh_row("alpha tech")]),
        cg_entry=_provider_entry("chittorgarh", active_rows=[_fresh_row("alpha tech")]),
        # NSE single-exchange sub passed even when CG row was not incorporated
        ipos=[_live_ipo("alpha tech", sub_source="nse", sources=["nse"])],
    )
    assert "incompatible_subscription_semantics" in res["explicit_abstention_reasons"]["alpha tech"]
    assert res["current_policy_eligibility"]["eligible_ipo_count"] == 0


def test_scenario_22_unverified_alternative_provider_semantics(tmp_path: Path):
    bse_spec = PR.SOURCE_SEMANTIC_COMPATIBILITY["bse_public_issue_sub"]
    assert bse_spec["compatible_with_07d1"] is False
    assert bse_spec["status"] == "unverified"


def test_scenario_23_market_index_data_missing(tmp_path: Path):
    res = _eval(
        tmp_path,
        nse_entry=_provider_entry("nse", active_rows=[_fresh_row("alpha tech")]),
        cg_entry=_provider_entry("chittorgarh", active_rows=[_fresh_row("alpha tech")]),
        ipos=[_live_ipo("alpha tech")],
        index_complete=False,
        index_rows=0,
    )
    assert res["provider_health"]["market_indices"]["state"] == "UNAVAILABLE"
    assert "missing_market_index_history" in res["explicit_abstention_reasons"]["alpha tech"]
    assert "idx_ret_5d" in res["missing_required_features"]["alpha tech"]
    assert res["current_policy_eligibility"]["eligible_ipo_count"] == 0


def test_scenario_24_active_experiment_policy_incompatibility(tmp_path: Path):
    res = _eval(
        tmp_path,
        nse_entry=_provider_entry("nse", active_rows=[_fresh_row("alpha tech")]),
        cg_entry=_provider_entry("chittorgarh", active_rows=[_fresh_row("alpha tech")]),
        ipos=[_live_ipo("alpha tech")],
        experiment_policy={"compatible": False},
    )
    assert res["operational_mode"] == "MODE_D_ABSTENTION"
    assert "experiment_protocol_incompatible" in res["explicit_abstention_reasons"]["alpha tech"]
    assert res["current_policy_eligibility"]["ready_for_forecasting"] is False


def test_cli_providers_capabilities_readonly_zero_network_and_preserves_storage(tmp_path: Path, monkeypatch):
    import httpx

    def _forbid_network(*args, **kwargs):
        raise AssertionError("network calls are strictly forbidden in providers capabilities")

    monkeypatch.setattr(httpx, "get", _forbid_network)
    monkeypatch.setattr(httpx.Client, "request", _forbid_network)

    cfg = tmp_path / "priv"
    lc = cfg / "live-cache"
    lc.mkdir(parents=True)
    pv_path = lc / "provider_verification.json"
    pv_payload = {
        "verified_at_utc": NOW_UTC.isoformat(),
        "expires_at_utc": datetime(2026, 12, 15, 6, 30, 0, tzinfo=timezone.utc).isoformat(),
        "providers": {
            "nse": _provider_entry("nse", active_rows=[_fresh_row("alpha tech")]),
            "chittorgarh": _provider_entry("chittorgarh", status="stale_data", active_rows=[_fresh_row("alpha tech", ts=STALE_TS, stale=True)]),
        },
    }
    pv_path.write_text(json.dumps(pv_payload), encoding="utf-8")
    before_sha = hashlib.sha256(pv_path.read_bytes()).hexdigest()

    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "research",
            "providers",
            "capabilities",
            "--config-dir",
            str(cfg),
            "--live-cache-dir",
            str(lc),
            "--state-db",
            str(cfg / "state.sqlite"),
            "--indices-parquet",
            str(tmp_path / "missing_indices.parquet"),
            "--bundle-dir",
            str(tmp_path / "missing_bundle"),
            "--json",
        ],
    )
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert data["read_only"] is True
    assert data["mutated"] is False
    assert data["network_calls"] == 0
    assert data["experiment_activated"] is False
    assert data["prediction_emitted"] is False
    assert data["active_policy_version"] == PR.ACTIVE_POLICY_VERSION
    assert data["provider_health"]["nse"]["state"] == "HEALTHY"
    assert data["provider_health"]["chittorgarh"]["state"] == "STALE"
    assert data["hypothetical_eligibility"]["applies_to_live_operation"] is False
    assert data["current_policy_eligibility"]["eligible_ipo_count"] == 0
    after_sha = hashlib.sha256(pv_path.read_bytes()).hexdigest()
    assert after_sha == before_sha
