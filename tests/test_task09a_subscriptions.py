"""Task 09A.3 tests — point-in-time exchange subscription features, windows, trajectories, and consolidation.

Covers Scenarios 15-27 strictly offline in `tmp_path` with zero network calls or real store access.
"""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

import pytest

from ipo_radar.data.exchange_native.contracts import (
    PROHIBITED_FEATURE_TOKENS,
    CanonicalIPOIdentity,
    SourceObservationRecord,
    IST,
    UTC,
)
from ipo_radar.data.exchange_native.subscriptions import (
    PREDICTION_WINDOWS,
    compute_subscription_features,
    consolidate_exchange_observations,
    consolidate_exchange_series,
    resolve_prediction_windows,
    select_asof_observations,
    trading_hours_between,
)
from ipo_radar.live import observation_store as store


@pytest.mark.parametrize("mode,expected", [
    ("live_http", "verified_exchange_timestamped"),
    ("injected_provider", "historical_timestamp_unknown"),
    ("unknown", "historical_timestamp_unknown"),
    ("local_import", "local_operator_import"),
    ("synthetic_fixture", "synthetic_fixture"),
])
def test_store_row_evidence_requires_live_acquisition(mode, expected):
    from ipo_radar.data.exchange_native.subscriptions import coerce_observation_record
    from ipo_radar.data.exchange_native.coverage import _is_genuine_exchange_obs

    row = dict(provider="nse", ipo_id="store-id", category="sub_total", value=1.0,
               semantic_scope="nse_single_exchange", acquisition_mode=mode,
               source_time="2026-12-14T10:00:00+00:00",
               observed_at_utc="2026-12-14T10:01:00+00:00")
    obs = coerce_observation_record(row)
    assert obs.evidence_class == expected
    assert obs.source_time_utc == row["source_time"]
    assert obs.available_at_utc == row["observed_at_utc"]
    assert _is_genuine_exchange_obs(obs) is (mode == "live_http")


def test_live_store_row_scope_does_not_gain_verified_status():
    from ipo_radar.data.exchange_native.subscriptions import coerce_observation_record
    obs = coerce_observation_record(dict(provider="nse", acquisition_mode="live_http",
                                         semantic_scope="consolidated"))
    assert obs.evidence_class == "historical_timestamp_unknown"


def _obs(
    obs_id: str,
    *,
    ipo_id: str = "IPO_TEST",
    provider: str = "nse",
    exchange: str = "NSE",
    scope: str = "nse_single_exchange",
    category: str = "qib",
    value: float | None = 1.0,
    source_time_utc: str = "2026-01-05T11:30:00+00:00",
    available_at_utc: str = "2026-01-05T11:31:00+00:00",
    publication_time_utc: str | None = None,
    collected_at_utc: str | None = None,
    revision_time_utc: str | None = None,
    event_kind: str = "observation",
    quantity_bid: int | None = None,
    quantity_offered: int | None = None,
    denominator_scope: str = "same_issue",
    anchor_scope: str = "excluded",
) -> SourceObservationRecord:
    return SourceObservationRecord(
        observation_id=obs_id,
        canonical_ipo_id=ipo_id,
        provider=provider,
        exchange=exchange,
        semantic_scope=scope,
        acquisition_mode="verified_exchange_snapshot",
        category=category,
        value=value,
        unit="x",
        quantity_bid=quantity_bid,
        quantity_offered=quantity_offered,
        denominator_scope=denominator_scope,
        anchor_scope=anchor_scope,
        consolidation_scope=scope,
        source_time_utc=source_time_utc,
        publication_time_utc=publication_time_utc,
        collected_at_utc=collected_at_utc,
        available_at_utc=available_at_utc,
        revision_time_utc=revision_time_utc,
        event_kind=event_kind,
        evidence_class="verified_exchange_timestamped",
    )


def _verified_identity(ipo_id: str = "IPO_TEST") -> CanonicalIPOIdentity:
    return CanonicalIPOIdentity(
        canonical_ipo_id=ipo_id,
        issuer_id=f"ISS_{ipo_id}",
        security_id=f"SEC_{ipo_id}",
        event_id=f"EVT_{ipo_id}",
        resolution_state="verified",
        exchanges=("NSE", "BSE"),
    )


def test_resolve_prediction_windows_handles_1_2_3_and_5_day_and_holidays():
    # 1-day shortened issue
    w1 = resolve_prediction_windows(
        date(2026, 1, 5), date(2026, 1, 5), date(2026, 1, 8), canonical_ipo_id="IPO_1D"
    )
    assert tuple(w1.keys()) == PREDICTION_WINDOWS
    assert w1["pre_open"].available and w1["opening_day"].available
    assert w1["day1"].available and not w1["day2"].available
    assert w1["day2"].skip_reason == "shortened_issue_closed_on_day1"
    assert w1["closing_intraday"].available and w1["closing_intraday"].session_date_ist == "2026-01-05"
    assert w1["closing_intraday"].cutoff_ist.endswith("14:00:00+05:30")
    assert w1["close"].session_date_ist == "2026-01-05"
    assert w1["close"].bidding_days == 1

    # 2-day issue
    w2 = resolve_prediction_windows(
        date(2026, 1, 5), date(2026, 1, 6), date(2026, 1, 9), canonical_ipo_id="IPO_2D"
    )
    assert w2["day2"].available and w2["day2"].session_date_ist == "2026-01-06"
    assert w2["closing_intraday"].session_date_ist == "2026-01-06"
    assert w2["close"].bidding_days == 2

    # 5-day extended issue skipping weekend + midweek holiday
    w5 = resolve_prediction_windows(
        date(2026, 3, 2),
        date(2026, 3, 9),
        date(2026, 3, 12),
        canonical_ipo_id="IPO_5D",
        holidays=(date(2026, 3, 3),),
    )
    assert w5["day1"].session_date_ist == "2026-03-02"
    assert w5["day2"].session_date_ist == "2026-03-04"  # skips Mar 3 holiday
    assert w5["closing_intraday"].session_date_ist == "2026-03-09"
    assert w5["close"].bidding_days == 5

    # Special weekend trading session
    ws = resolve_prediction_windows(
        date(2026, 11, 6),
        date(2026, 11, 9),
        date(2026, 11, 12),
        canonical_ipo_id="IPO_SPEC",
        special_trading_days=(date(2026, 11, 8),),
    )
    assert ws["day2"].session_date_ist == "2026-11-08"
    assert ws["close"].bidding_days == 3


def test_trading_hours_between_respects_sessions_and_holidays():
    # Mon Mar 2 14:00 IST -> Wed Mar 4 14:00 IST with Tue Mar 3 holiday = 3h + 0h + 4h = 7h
    t1 = datetime(2026, 3, 2, 14, 0, tzinfo=IST)
    t2 = datetime(2026, 3, 4, 14, 0, tzinfo=IST)
    assert trading_hours_between(t1, t2, holidays=(date(2026, 3, 3),)) == pytest.approx(7.0)
    # Overnight after close to before next open = 0 trading hours
    after_close = datetime(2026, 3, 2, 17, 15, tzinfo=IST)
    before_open = datetime(2026, 3, 4, 9, 45, tzinfo=IST)
    assert trading_hours_between(after_close, before_open, holidays=(date(2026, 3, 3),)) == 0.0


def test_scenario_15_valid_zero_subscription_preserved_vs_missing():
    obs = [
        _obs("o_qib", category="qib", value=0.0, source_time_utc="2026-01-05T14:00:00+05:30", available_at_utc="2026-01-05T14:02:00+05:30"),
        _obs("o_ret", category="retail", value=0.0, source_time_utc="2026-01-05T14:00:00+05:30", available_at_utc="2026-01-05T14:02:00+05:30"),
    ]
    bundle = compute_subscription_features(
        obs,
        cutoff_utc="2026-01-05T17:30:00+05:30",
        canonical_ipo_id="IPO_TEST",
        window="day1",
        open_date=date(2026, 1, 5),
        close_date=date(2026, 1, 7),
    )
    assert bundle.features["sub_nse_single_exchange_qib"] == 0.0
    assert bundle.provenance["sub_nse_single_exchange_qib"].eligible is True
    assert bundle.provenance["sub_nse_single_exchange_qib"].missing_reason is None
    assert bundle.features["sub_nse_single_exchange_retail"] == 0.0
    # Zero retail denominator must not divide by zero
    assert bundle.features["qib_retail_ratio"] is None
    assert bundle.provenance["qib_retail_ratio"].missing_reason == "zero_retail_denominator"
    # Unobserved category stays None (not 0.0)
    assert bundle.features["sub_nse_single_exchange_nii"] is None


def test_scenario_16_missing_category_does_not_fill_zero():
    obs = [
        _obs("o_qib", category="qib", value=4.5, source_time_utc="2026-01-05T14:00:00+05:30", available_at_utc="2026-01-05T14:02:00+05:30"),
        _obs("o_tot", category="total", value=2.1, source_time_utc="2026-01-05T14:00:00+05:30", available_at_utc="2026-01-05T14:02:00+05:30"),
    ]
    bundle = compute_subscription_features(
        obs,
        cutoff_utc="2026-01-05T17:30:00+05:30",
        canonical_ipo_id="IPO_TEST",
        window="day1",
        open_date=date(2026, 1, 5),
        close_date=date(2026, 1, 7),
    )
    assert bundle.features["sub_nse_single_exchange_qib"] == 4.5
    assert bundle.features["sub_nse_single_exchange_retail"] is None
    assert bundle.provenance["sub_nse_single_exchange_retail"].eligible is False
    assert bundle.provenance["sub_nse_single_exchange_retail"].missing_reason == "missing_category_observation"
    assert bundle.features["obs_category_coverage_ratio"] == pytest.approx(0.5)
    assert bundle.features["qib_retail_ratio"] is None
    assert bundle.features["institutional_share"] is None
    assert bundle.features["category_hhi"] is None


def test_scenario_17_missing_denominator_blocks_consolidation():
    ident = _verified_identity()
    nse = _obs(
        "n1", provider="nse", exchange="NSE", scope="nse_single_exchange",
        category="qib", value=2.0, quantity_bid=2_000_000, quantity_offered=None,
        denominator_scope="same_issue", anchor_scope="excluded",
    )
    bse = _obs(
        "b1", provider="bse", exchange="BSE", scope="bse_exchange_only",
        category="qib", value=1.0, quantity_bid=1_000_000, quantity_offered=1_000_000,
        denominator_scope="same_issue", anchor_scope="excluded",
    )
    res = consolidate_exchange_observations(
        nse, bse, identity=ident, non_overlapping_bid_pools=True, consolidation_verified=True
    )
    assert res.consolidated is None
    assert not res.eligible
    assert res.missing_reason == "missing_denominator"


def test_scenario_18_different_denominator_semantics_and_no_raw_multiple_addition():
    ident = _verified_identity()
    # 1. Same-issue denominator: both quote full 1,000,000 tranche -> (2M + 1M) / 1M = 3.0x
    nse_same = _obs(
        "n_same", provider="nse", exchange="NSE", scope="nse_single_exchange",
        category="qib", value=2.0, quantity_bid=2_000_000, quantity_offered=1_000_000,
        denominator_scope="same_issue", anchor_scope="excluded",
        source_time_utc="2026-01-05T15:00:00+05:30", available_at_utc="2026-01-05T15:01:00+05:30",
    )
    bse_same = _obs(
        "b_same", provider="bse", exchange="BSE", scope="bse_exchange_only",
        category="qib", value=1.0, quantity_bid=1_000_000, quantity_offered=1_000_000,
        denominator_scope="same_issue", anchor_scope="excluded",
        source_time_utc="2026-01-05T15:10:00+05:30", available_at_utc="2026-01-05T15:12:00+05:30",
    )
    res_same = consolidate_exchange_observations(
        nse_same, bse_same, identity=ident, non_overlapping_bid_pools=True, consolidation_verified=True
    )
    assert res_same.eligible and res_same.consolidated is not None
    assert res_same.denominator_semantics == "same_issue"
    assert res_same.consolidated.quantity_bid == 3_000_000
    assert res_same.consolidated.quantity_offered == 1_000_000
    assert res_same.consolidated.value == pytest.approx(3.0)

    # 2. Disjoint reserve denominators: NSE offered 800k (bid 1.6M = 2.0x), BSE offered 200k (bid 200k = 1.0x)
    # Adding raw multiples would wrongly give 3.0x; true consolidated is (1.6M + 0.2M) / (0.8M + 0.2M) = 1.8x!
    nse_disjoint = _obs(
        "n_disj", provider="nse", exchange="NSE", scope="nse_single_exchange",
        category="qib", value=2.0, quantity_bid=1_600_000, quantity_offered=800_000,
        denominator_scope="nse_book", anchor_scope="excluded",
        source_time_utc="2026-01-05T15:00:00+05:30", available_at_utc="2026-01-05T15:01:00+05:30",
    )
    bse_disjoint = _obs(
        "b_disj", provider="bse", exchange="BSE", scope="bse_exchange_only",
        category="qib", value=1.0, quantity_bid=200_000, quantity_offered=200_000,
        denominator_scope="bse_book", anchor_scope="excluded",
        source_time_utc="2026-01-05T15:10:00+05:30", available_at_utc="2026-01-05T15:12:00+05:30",
    )
    res_disjoint = consolidate_exchange_observations(
        nse_disjoint, bse_disjoint, identity=ident, non_overlapping_bid_pools=True, consolidation_verified=True
    )
    assert res_disjoint.eligible and res_disjoint.consolidated is not None
    assert res_disjoint.denominator_semantics == "disjoint_reserve"
    assert res_disjoint.consolidated.quantity_offered == 1_000_000
    assert res_disjoint.consolidated.value == pytest.approx(1.8)

    # 3. Mismatched denominator semantics -> rejected
    res_mismatch = consolidate_exchange_observations(
        nse_same, bse_disjoint, identity=ident, non_overlapping_bid_pools=True, consolidation_verified=True
    )
    assert res_mismatch.consolidated is None
    assert res_mismatch.missing_reason == "different_denominator_semantics"

    # 4. Claimed same_issue with unequal offered shares -> rejected
    bse_bad_same = _obs(
        "b_bad", provider="bse", exchange="BSE", scope="bse_exchange_only",
        category="qib", value=1.0, quantity_bid=500_000, quantity_offered=500_000,
        denominator_scope="same_issue", anchor_scope="excluded",
        source_time_utc="2026-01-05T15:10:00+05:30", available_at_utc="2026-01-05T15:12:00+05:30",
    )
    res_bad_same = consolidate_exchange_observations(
        nse_same, bse_bad_same, identity=ident, non_overlapping_bid_pools=True, consolidation_verified=True
    )
    assert res_bad_same.consolidated is None
    assert res_bad_same.missing_reason == "same_issue_denominator_mismatch"


def test_scenario_19_consolidated_vs_exchange_specific_isolation():
    ident = _verified_identity()
    nse = _obs(
        "n1", provider="nse", exchange="NSE", scope="nse_single_exchange",
        category="qib", value=2.0, quantity_bid=2_000_000, quantity_offered=1_000_000,
        denominator_scope="same_issue", anchor_scope="excluded",
        source_time_utc="2026-01-05T14:00:00+05:30", available_at_utc="2026-01-05T14:01:00+05:30",
    )
    bse = _obs(
        "b1", provider="bse", exchange="BSE", scope="bse_exchange_only",
        category="qib", value=1.0, quantity_bid=1_000_000, quantity_offered=1_000_000,
        denominator_scope="same_issue", anchor_scope="included",  # inconsistent anchor!
        source_time_utc="2026-01-05T14:05:00+05:30", available_at_utc="2026-01-05T14:06:00+05:30",
    )
    res_anchor = consolidate_exchange_observations(
        nse, bse, identity=ident, non_overlapping_bid_pools=True, consolidation_verified=True
    )
    assert res_anchor.consolidated is None
    assert res_anchor.missing_reason == "inconsistent_or_unknown_anchor_scope"

    # >30m time diff also blocked
    bse_late_ts = _obs(
        "b2", provider="bse", exchange="BSE", scope="bse_exchange_only",
        category="qib", value=1.0, quantity_bid=1_000_000, quantity_offered=1_000_000,
        denominator_scope="same_issue", anchor_scope="excluded",
        source_time_utc="2026-01-05T14:45:00+05:30", available_at_utc="2026-01-05T14:46:00+05:30",
    )
    res_time = consolidate_exchange_observations(
        nse, bse_late_ts, identity=ident, non_overlapping_bid_pools=True, consolidation_verified=True
    )
    assert res_time.consolidated is None
    assert res_time.missing_reason == "time_diff_exceeds_limit"

    # When consolidation fails, exchange-specific scopes remain intact and separate
    bundle = compute_subscription_features(
        [nse, bse],
        cutoff_utc="2026-01-05T17:30:00+05:30",
        canonical_ipo_id="IPO_TEST",
        window="day1",
    )
    assert bundle.features["sub_nse_single_exchange_qib"] == 2.0
    assert bundle.features["sub_bse_exchange_only_qib"] == 1.0
    assert bundle.features["sub_consolidated_qib"] is None
    assert bundle.trajectory_scope is None  # refuses to mix unconsolidated scopes automatically
    assert bundle.provenance["delta_sub_qib"].missing_reason == "multiple_unconsolidated_scopes"


def test_scenario_20_duplicate_source_time_deduplicated():
    obs = [
        _obs("d1", category="qib", value=3.2, source_time_utc="2026-01-05T14:00:00+05:30", available_at_utc="2026-01-05T14:01:00+05:30"),
        _obs("d2", category="qib", value=3.2, source_time_utc="2026-01-05T14:00:00+05:30", available_at_utc="2026-01-05T14:05:00+05:30"),
    ]
    bundle = compute_subscription_features(
        obs,
        cutoff_utc="2026-01-05T17:30:00+05:30",
        canonical_ipo_id="IPO_TEST",
        window="day1",
    )
    assert bundle.selection.duplicate_count == 1
    assert bundle.features["obs_valid_count"] == 1
    assert bundle.features["delta_sub_qib"] is None
    assert bundle.features["velocity_per_trading_hour_qib"] is None


def test_scenario_21_same_time_correction_strictly_respects_revision_cutoff():
    t_src = "2026-01-05T14:00:00+05:30"
    obs = [
        _obs(
            "orig", category="qib", value=2.0,
            source_time_utc=t_src,
            available_at_utc="2026-01-05T14:01:00+05:30",
            event_kind="observation",
        ),
        _obs(
            "corr1", category="qib", value=2.75,
            source_time_utc=t_src,
            available_at_utc="2026-01-05T16:00:00+05:30",
            revision_time_utc="2026-01-05T16:00:00+05:30",
            event_kind="correction",
        ),
    ]
    # Before revision_time_utc: original value 2.0 only; correction MUST NOT leak backward
    b_before = compute_subscription_features(
        obs, cutoff_utc="2026-01-05T15:00:00+05:30", canonical_ipo_id="IPO_TEST", window="opening_day"
    )
    assert b_before.features["sub_nse_single_exchange_qib"] == 2.0
    assert b_before.selection.excluded_future_count == 1
    assert b_before.selection.rejection_counts["late_or_future_available_at"] == 1

    # At/after revision_time_utc: correction wins
    b_after = compute_subscription_features(
        obs, cutoff_utc="2026-01-05T17:30:00+05:30", canonical_ipo_id="IPO_TEST", window="day1"
    )
    assert b_after.features["sub_nse_single_exchange_qib"] == 2.75
    assert b_after.selection.revision_resolved_count == 1
    assert b_after.features["obs_valid_count"] == 1


def test_scenario_22_late_arrival_excluded_before_available_at_then_included():
    late_d1 = _obs(
        "late_d1",
        category="qib",
        value=1.5,
        source_time_utc="2026-01-05T16:30:00+05:30",
        available_at_utc="2026-01-06T10:15:00+05:30",
        event_kind="late_arrival",
    )
    d2_obs = _obs(
        "d2",
        category="qib",
        value=4.0,
        source_time_utc="2026-01-06T16:30:00+05:30",
        available_at_utc="2026-01-06T16:32:00+05:30",
    )
    windows = resolve_prediction_windows(
        date(2026, 1, 5), date(2026, 1, 7), date(2026, 1, 10), canonical_ipo_id="IPO_TEST"
    )
    # At Day-1 cutoff (17:30 IST), late_d1 is NOT available yet
    b_d1 = compute_subscription_features(
        [late_d1, d2_obs],
        cutoff_utc=windows["day1"].cutoff_utc,
        canonical_ipo_id="IPO_TEST",
        window="day1",
        open_date=date(2026, 1, 5),
        close_date=date(2026, 1, 7),
    )
    assert b_d1.features["sub_nse_single_exchange_qib"] is None
    assert b_d1.features["d1_sub_qib"] is None
    assert b_d1.selection.excluded_future_count == 2

    # At Day-2 cutoff (17:30 IST), late_d1 IS available and reconstructs Day-1 -> Day-2 change
    b_d2 = compute_subscription_features(
        [late_d1, d2_obs],
        cutoff_utc=windows["day2"].cutoff_utc,
        canonical_ipo_id="IPO_TEST",
        window="day2",
        open_date=date(2026, 1, 5),
        close_date=date(2026, 1, 7),
    )
    assert b_d2.features["d1_sub_qib"] == 1.5
    assert b_d2.features["d1_to_d2_change_qib"] == pytest.approx(2.5)


def test_scenario_23_future_observation_and_causal_clock_violations_rejected():
    cutoff = "2026-01-05T14:00:00+05:30"
    obs = [
        _obs("fut_src", source_time_utc="2026-01-05T14:05:00+05:30", available_at_utc="2026-01-05T14:06:00+05:30"),
        _obs("fut_pub", source_time_utc="2026-01-05T13:50:00+05:30", publication_time_utc="2026-01-05T14:05:00+05:30", available_at_utc="2026-01-05T13:55:00+05:30"),
        _obs("fut_col", source_time_utc="2026-01-05T13:50:00+05:30", collected_at_utc="2026-01-05T14:05:00+05:30", available_at_utc="2026-01-05T13:55:00+05:30"),
        _obs("fut_rev", source_time_utc="2026-01-05T13:50:00+05:30", revision_time_utc="2026-01-05T14:05:00+05:30", available_at_utc="2026-01-05T13:55:00+05:30"),
        _obs("src_after_avail", source_time_utc="2026-01-05T13:55:00+05:30", available_at_utc="2026-01-05T13:50:00+05:30"),
    ]
    sel = select_asof_observations(obs, cutoff_utc=cutoff)
    assert len(sel.observations) == 0
    assert sel.excluded_future_count == 5
    assert sel.rejection_counts["source_after_available"] == 1


def test_scenario_24_insufficient_trajectory_observations_gates_velocity_and_accel():
    # 1 observation -> delta, velocity, accel all None
    o1 = _obs("o1", category="qib", value=1.0, quantity_bid=100_000, quantity_offered=100_000,
              source_time_utc="2026-01-05T11:00:00+05:30", available_at_utc="2026-01-05T11:01:00+05:30")
    b1 = compute_subscription_features([o1], cutoff_utc="2026-01-05T17:30:00+05:30", canonical_ipo_id="IPO_TEST", window="day1",
                                       open_date=date(2026, 1, 5), close_date=date(2026, 1, 7))
    assert b1.features["delta_sub_qib"] is None
    assert b1.features["velocity_per_trading_hour_qib"] is None
    assert b1.features["accel_per_trading_hour2_qib"] is None

    # 2 observations -> delta & velocity populated, accel MUST be None
    o2 = _obs("o2", category="qib", value=3.0, quantity_bid=300_000, quantity_offered=100_000,
              source_time_utc="2026-01-05T13:00:00+05:30", available_at_utc="2026-01-05T13:01:00+05:30")
    b2 = compute_subscription_features([o1, o2], cutoff_utc="2026-01-05T17:30:00+05:30", canonical_ipo_id="IPO_TEST", window="day1",
                                       open_date=date(2026, 1, 5), close_date=date(2026, 1, 7))
    assert b2.features["delta_sub_qib"] == pytest.approx(2.0)
    assert b2.features["bid_qty_change_qib"] == 200_000
    assert b2.features["velocity_per_trading_hour_qib"] == pytest.approx(1.0)
    assert b2.features["accel_per_trading_hour2_qib"] is None
    assert b2.provenance["accel_per_trading_hour2_qib"].missing_reason == "insufficient_observations_lt_3"

    # 3 observations spanning 2 non-zero trading-hour intervals -> accel populated
    # v1 = (3 - 1)/2 = 1.0/hr; o3 at 16:00 (dt2 = 3h, val = 9.0 -> v2 = (9 - 3)/3 = 2.0/hr)
    # accel = (2.0 - 1.0) / (0.5 * (2 + 3)) = 1.0 / 2.5 = 0.4 / hr^2
    o3 = _obs("o3", category="qib", value=9.0, quantity_bid=900_000, quantity_offered=100_000,
              source_time_utc="2026-01-05T16:00:00+05:30", available_at_utc="2026-01-05T16:01:00+05:30")
    b3 = compute_subscription_features([o1, o2, o3], cutoff_utc="2026-01-05T17:30:00+05:30", canonical_ipo_id="IPO_TEST", window="day1",
                                       open_date=date(2026, 1, 5), close_date=date(2026, 1, 7))
    assert b3.features["accel_per_trading_hour2_qib"] == pytest.approx(0.4)


def test_scenario_25_decreasing_demand_withdrawals_not_clipped():
    d1 = _obs("d1", category="nii", value=4.0, quantity_bid=400_000, quantity_offered=100_000,
              source_time_utc="2026-01-05T16:00:00+05:30", available_at_utc="2026-01-05T16:01:00+05:30")
    d2 = _obs("d2", category="nii", value=2.6, quantity_bid=260_000, quantity_offered=100_000,
              source_time_utc="2026-01-06T16:00:00+05:30", available_at_utc="2026-01-06T16:01:00+05:30")
    bundle = compute_subscription_features(
        [d1, d2],
        cutoff_utc="2026-01-06T17:30:00+05:30",
        canonical_ipo_id="IPO_TEST",
        window="day2",
        open_date=date(2026, 1, 5),
        close_date=date(2026, 1, 7),
    )
    assert bundle.features["delta_sub_nii"] == pytest.approx(-1.4)
    assert bundle.features["bid_qty_change_nii"] == -140_000
    assert bundle.features["velocity_per_trading_hour_nii"] == pytest.approx(-1.4 / 7.0)
    assert bundle.features["d1_to_d2_change_nii"] == pytest.approx(-1.4)


def test_scenario_26_conflicting_observations_fail_closed():
    obs = [
        _obs("c1", category="retail", value=1.8, source_time_utc="2026-01-05T14:00:00+05:30", available_at_utc="2026-01-05T14:01:00+05:30"),
        _obs("c2", category="retail", value=3.4, source_time_utc="2026-01-05T14:00:00+05:30", available_at_utc="2026-01-05T14:02:00+05:30"),
    ]
    bundle = compute_subscription_features(
        obs,
        cutoff_utc="2026-01-05T17:30:00+05:30",
        canonical_ipo_id="IPO_TEST",
        window="day1",
    )
    assert ("nse_single_exchange", "retail") in bundle.selection.conflicted_scope_categories
    assert bundle.features["sub_nse_single_exchange_retail"] is None
    assert bundle.provenance["sub_nse_single_exchange_retail"].eligible is False
    assert bundle.provenance["sub_nse_single_exchange_retail"].missing_reason == "conflicting_observations"


def test_scenario_27_different_timezone_offsets_for_one_instant():
    # 2026-01-05 14:30:00+05:30 == 2026-01-05 09:00:00+00:00 == 2026-01-05 09:00:00Z == 2026-01-05 04:00:00-05:00
    obs_ist = _obs(
        "tz_ist", category="qib", value=5.0,
        source_time_utc="2026-01-05T14:30:00+05:30",
        available_at_utc="2026-01-05T14:31:00+05:30",
    )
    obs_utc = _obs(
        "tz_utc", category="qib", value=5.0,
        source_time_utc="2026-01-05T09:00:00Z",
        available_at_utc="2026-01-05T09:02:00+00:00",
    )
    obs_est_corr = _obs(
        "tz_corr", category="qib", value=5.4,
        source_time_utc="2026-01-05T04:00:00-05:00",
        available_at_utc="2026-01-05T09:30:00+00:00",
        revision_time_utc="2026-01-05T15:00:00+05:30",
        event_kind="correction",
    )
    # Deduplication across IST and Z
    sel_dup = select_asof_observations([obs_ist, obs_utc], cutoff_utc="2026-01-05T09:10:00Z")
    assert len(sel_dup.observations) == 1
    assert sel_dup.duplicate_count == 1

    # Same-time correction written in -05:00 matches IST/+00:00 instant cleanly
    sel_corr = select_asof_observations([obs_ist, obs_utc, obs_est_corr], cutoff_utc="2026-01-05T09:35:00Z")
    assert len(sel_corr.observations) == 1
    assert sel_corr.observations[0].value == pytest.approx(5.4)


def test_full_trajectory_closing_day_final_hour_composition_and_provenance_audit():
    # 3-day IPO Jan 5, 6, 7 2026
    open_d, close_d, list_d = date(2026, 1, 5), date(2026, 1, 7), date(2026, 1, 12)
    obs = [
        _obs("q1", category="qib", value=1.0, quantity_bid=100_000, quantity_offered=100_000,
             source_time_utc="2026-01-05T16:30:00+05:30", available_at_utc="2026-01-05T16:31:00+05:30"),
        _obs("q2", category="qib", value=2.5, quantity_bid=250_000, quantity_offered=100_000,
             source_time_utc="2026-01-06T16:30:00+05:30", available_at_utc="2026-01-06T16:31:00+05:30"),
        _obs("q3_16", category="qib", value=5.0, quantity_bid=500_000, quantity_offered=100_000,
             source_time_utc="2026-01-07T16:00:00+05:30", available_at_utc="2026-01-07T16:01:00+05:30"),
        _obs("q3_17", category="qib", value=8.5, quantity_bid=850_000, quantity_offered=100_000,
             source_time_utc="2026-01-07T17:00:00+05:30", available_at_utc="2026-01-07T17:01:00+05:30"),
        _obs("n3", category="nii", value=3.0, quantity_bid=90_000, quantity_offered=30_000,
             source_time_utc="2026-01-07T17:00:00+05:30", available_at_utc="2026-01-07T17:01:00+05:30"),
        _obs("r3", category="retail", value=2.0, quantity_bid=60_000, quantity_offered=30_000,
             source_time_utc="2026-01-07T17:00:00+05:30", available_at_utc="2026-01-07T17:01:00+05:30"),
    ]
    bundle = compute_subscription_features(
        obs,
        cutoff_utc="2026-01-07T18:00:00+05:30",
        canonical_ipo_id="IPO_TEST",
        window="close",
        open_date=open_d,
        close_date=close_d,
        listing_date=list_d,
    )
    assert bundle.features["d1_sub_qib"] == pytest.approx(1.0)
    assert bundle.features["d1_to_d2_change_qib"] == pytest.approx(1.5)
    assert bundle.features["closing_day_change_qib"] == pytest.approx(6.0)
    assert bundle.features["final_hour_change_qib"] == pytest.approx(3.5)
    assert bundle.features["qib_retail_ratio"] == pytest.approx(4.25)
    # Bid quantities at close: QIB=850k, NII=90k, Retail=60k -> total=1,000k -> shares: 0.85, 0.09, 0.06
    assert bundle.features["institutional_share"] == pytest.approx(0.85)
    assert bundle.features["category_hhi"] == pytest.approx(0.85**2 + 0.09**2 + 0.06**2)
    assert bundle.features["remaining_trading_hours_until_close"] == 0.0

    # Provenance & anti-leakage contract checks
    for fname, fval in bundle.features.items():
        low = fname.lower()
        assert not any(tok in low for tok in PROHIBITED_FEATURE_TOKENS), f"prohibited token in {fname}"
        prov = bundle.provenance[fname]
        assert prov.value == fval
        if prov.first_available_utc is not None:
            assert prov.first_available_utc <= bundle.cutoff_utc


def test_observation_store_and_series_consolidation_offline(tmp_path, live_isolation):
    db = tmp_path / "observation_store.sqlite"
    ident = _verified_identity("IPO_STORE")
    store.record_provider_cycle(
        provider="nse",
        fetch_id="f_nse_1",
        observed_at=datetime(2026, 1, 5, 14, 5, tzinfo=IST),
        rows=[{
            "ipo_id": "IPO_STORE",
            "exchange": "NSE",
            "category": "sub_qib",
            "value": 2.0,
            "quantity_bid": 200_000,
            "quantity_offered": 100_000,
            "denominator_scope": "same_issue",
            "anchor_scope": "excluded",
            "source_time": "2026-01-05T14:00:00+05:30",
        }],
        semantic_scope="nse_single_exchange",
        db_path=db,
    )
    store.record_provider_cycle(
        provider="bse",
        fetch_id="f_bse_1",
        observed_at=datetime(2026, 1, 5, 14, 15, tzinfo=IST),
        rows=[{
            "ipo_id": "IPO_STORE",
            "exchange": "BSE",
            "category": "qib",
            "value": 0.5,
            "quantity_bid": 50_000,
            "quantity_offered": 100_000,
            "denominator_scope": "same_issue",
            "anchor_scope": "excluded",
            "source_time": "2026-01-05T14:10:00+05:30",
        }],
        semantic_scope="bse_exchange_only",
        db_path=db,
    )
    raw_rows = store.history(db_path=db, ipo_id="IPO_STORE")
    cons_records, cons_results = consolidate_exchange_series(
        raw_rows,
        identity=ident,
        non_overlapping_bid_pools=True,
        consolidation_verified=True,
    )
    assert len(cons_records) == 1
    assert cons_results[0].eligible
    assert cons_records[0].value == pytest.approx(2.5)
    bundle = compute_subscription_features(
        [*raw_rows, *cons_records],
        cutoff_utc="2026-01-05T17:30:00+05:30",
        canonical_ipo_id="IPO_STORE",
        window="day1",
    )
    assert bundle.features["sub_nse_single_exchange_qib"] == pytest.approx(2.0)
    assert bundle.features["sub_bse_exchange_only_qib"] == pytest.approx(0.5)
    assert bundle.features["sub_consolidated_qib"] == pytest.approx(2.5)
