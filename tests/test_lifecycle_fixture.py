"""Regression and contract checks for the reusable synthetic IPO lifecycle fixture."""
from __future__ import annotations

from datetime import date, datetime, timezone

import numpy as np
import pytest

from ipo_radar.live import merge, snapshots
from ipo_radar.model import features as F
from ipo_radar.schema import ALL_COLS, DATE_COLS, ID_COLS
from lifecycle_fixture import (
    lifecycle_context,
    lifecycle_history_row,
    lifecycle_live_ipo,
    lifecycle_sequence,
    load_lifecycle,
)

pytestmark = pytest.mark.usefixtures("live_isolation")


def test_lifecycle_fixture_covers_all_statuses_and_key_edge_cases(lifecycle_data, lifecycle_events):
    statuses = [merge.derive_status(ipo, date.fromisoformat(ev["today"])) for ev, ipo in lifecycle_events]
    assert statuses == [ev["expected_status"] for ev, _ in lifecycle_events]
    assert {"upcoming", "open", "closed", "allotment", "listing_today", "listed"} <= set(statuses)

    by_phase = {ev["phase"]: ipo for ev, ipo in lifecycle_events}
    # True zero: QIB explicitly reports 0.0x at Day 1 open and Day 1 close.
    assert by_phase["day1_open"].sub["sub_qib"].value == 0.0
    assert by_phase["day1_eod"].sub["sub_qib"].value == 0.0
    # Missing categories: never coerced to 0.0 and absent by default.
    for cat in lifecycle_data["missing_categories"]:
        assert cat not in by_phase["day1_open"].sub
        assert cat not in by_phase["close"].sub
    # Revised bids: upward on Day 1 retail, downward on Day 2 NII (1.80 -> 1.65).
    assert by_phase["day1_open"].sub["sub_retail"].value < by_phase["day1_eod"].sub["sub_retail"].value
    assert by_phase["day2_midday"].sub["sub_nii"].value == pytest.approx(1.8)
    assert by_phase["day2_eod"].sub["sub_nii"].value == pytest.approx(1.65)
    # Final issue price and listing OHLC appear only at/after their respective stages.
    assert by_phase["close"].issue_price is None
    assert by_phase["post_close"].issue_price == pytest.approx(250.0)
    assert by_phase["listing_today"].listing == {}
    assert by_phase["listed"].listing["open"] == pytest.approx(295.0)


def test_explicit_missing_sourced_keeps_none_and_is_not_stored_as_zero(tmp_path):
    seq = lifecycle_sequence(include_missing_sourced=True)
    day1_open = next(ipo for ev, ipo in seq if ev["phase"] == "day1_open")
    assert day1_open.sub["sub_employee"].value is None
    assert day1_open.sub["sub_qib"].value == 0.0

    db = tmp_path / "missing_vs_zero.sqlite"
    snapshots.record(
        [day1_open],
        day=date(2026, 11, 9),
        taken_at=datetime(2026, 11, 9, 5, 0, tzinfo=timezone.utc),
        db_path=db,
    )
    day_figs = snapshots.day_figures([day1_open], db_path=db)[day1_open.ipo_id]
    assert day_figs[1]["sub_qib"] == 0.0
    assert "sub_employee" not in day_figs[1]


def test_lifecycle_replay_is_deterministic_across_two_runs(tmp_path, lifecycle_data, lifecycle_events):
    expected_days = {int(k): v for k, v in lifecycle_data["expected_outcomes"]["day_figures_after_close"].items()}

    replays = []
    for idx in (1, 2):
        db = tmp_path / f"replay_{idx}.sqlite"
        for ev, ipo in lifecycle_events:
            if not ev.get("record_snapshot"):
                continue
            snapshots.record(
                [ipo],
                day=date.fromisoformat(ev["today"]),
                taken_at=datetime.fromisoformat(ev["observed_at_utc"]),
                db_path=db,
            )
        reconstructed = snapshots.day_figures([lifecycle_events[-1][1]], db_path=db)[lifecycle_data["issue"]["ipo_id"]]
        replays.append(reconstructed)

    assert replays[0] == replays[1] == expected_days
    assert replays[0][1]["sub_qib"] == 0.0
    assert replays[0][2]["sub_nii"] == pytest.approx(1.65)


def test_lifecycle_json_round_trip_and_feature_row_preserve_zero_and_missing():
    for phase in ("announcement", "day1_open", "day1_eod", "day2_eod", "close", "listed"):
        ipo = lifecycle_live_ipo(phase, include_missing_sourced=True)
        restored = merge.from_json(merge.to_json([ipo]))
        assert restored == [ipo]

    day1 = lifecycle_live_ipo("day1_eod", include_missing_sourced=True)
    raw_day1 = F.live_raw_row(day1, lifecycle_context("pre_open"))
    assert raw_day1["sub_qib"] == 0.0
    assert raw_day1["sub_qib_d1"] == 0.0
    assert np.isnan(raw_day1["sub_employee"])
    assert not any("gmp" in k for k in raw_day1)


def test_lifecycle_history_row_matches_schema_and_listing_return(lifecycle_history_df):
    data = load_lifecycle()
    outcomes = data["expected_outcomes"]
    assert list(lifecycle_history_df.columns) == ALL_COLS
    assert len(lifecycle_history_df) == 1
    for col in ID_COLS:
        assert str(lifecycle_history_df[col].dtype) == "string", col
    for col in DATE_COLS:
        assert lifecycle_history_df[col].dtype == np.dtype("datetime64[ns]"), col

    row = lifecycle_history_df.iloc[0]
    expected_open_gain = 100.0 * (outcomes["listing_open_price"] / outcomes["final_offer_price"] - 1.0)
    assert row["list_open_gain_pct"] == pytest.approx(expected_open_gain)
    assert row["sub_qib_d1"] == 0.0
    assert row["sub_nii_d2"] == pytest.approx(1.65)
    assert np.isnan(row["sub_employee"])
    assert np.isnan(row["sub_shareholder"])
    assert not any("gmp" in col for col in ALL_COLS)


def test_unknown_lifecycle_phase_raises_key_error():
    with pytest.raises(KeyError, match="unknown lifecycle phase"):
        lifecycle_live_ipo("nonexistent_phase")
