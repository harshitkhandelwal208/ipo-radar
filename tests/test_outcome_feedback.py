"""The model and the baseline must learn about a new outcome at the same instant."""
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from ipo_radar.model import baselines, features, walkforward


def test_history_respects_availability_and_tracks_only_known_revisions():
    known = datetime(2026, 12, 8, 10, tzinfo=timezone.utc)
    hist = pd.DataFrame({
        "market": ["IN_MAIN"] * 6,
        "ipo_id": [f"IN_MAIN:{i}" for i in range(6)],
        "listing_date": pd.date_range("2026-12-01", periods=6),
        "list_open_gain_pct": [0, 1, 2, 3, 4, 95],
        "_outcome_id": [None] * 5 + ["revision1"],
        "_outcome_available_utc": [None] * 5 + [known.isoformat()],
    })
    target = pd.DataFrame({"market": ["IN_MAIN"], "ipo_id": ["IN_MAIN:TARGET"]})

    def measure(at):
        resolution = baselines.resolve_causal_baseline(
            hist, segment="IN_MAIN", prediction_cutoff_utc=at, baseline_id="B1")
        regime = features.compute_historical_regime(target, hist, "close", as_of_utc=at)
        return resolution, regime.loc[0, "hist_ipo_ret_mean_5"]

    before, mean = measure(known)
    assert before.n_segment_eligible == 5 and before.value == 2 and mean == 2
    assert not before.outcome_event_ids
    later = known + timedelta(microseconds=1)
    after, mean = measure(later)
    assert after.value == 2.5 and mean == 21
    assert dict(after.outcome_event_ids) == {"IN_MAIN:5": "revision1"}
    hist.loc[5, "_outcome_id"] = "revision2"
    assert measure(known)[0].history_hash == before.history_hash
    assert measure(later)[0].history_hash != after.history_hash


@pytest.mark.parametrize("stamp", [None, "invalid", "2026-12-05T10:00:00", pd.NaT])
def test_unknown_prospective_time_never_defaults_to_scheduled_listing(stamp):
    frame = pd.DataFrame([{"listing_date": "2026-12-05", "_outcome_id": "event",
                           "_outcome_available_utc": stamp}])
    assert walkforward.outcome_timestamps_utc(frame) == [None]
    assert features.outcome_timestamps_utc(frame.drop(columns="_outcome_available_utc")) == [None]


def test_experiment_counts_include_missed_windows_without_other_issues(tmp_path):
    from test_task08c import _setup_workspace
    ws = _setup_workspace(tmp_path)
    for name in ("MISSED", "UNRELATED"):
        ws["ostore"].register_ipo(canonical_ipo_id=f"IN_MAIN:{name}", company_name=name,
                                  market_segment="IN_MAIN", issue_exchange="NSE", symbol=name,
                                  scheduled_listing_date="2026-12-08")
    ws["led"].record_eligibility_event(
        experiment_id="EXP_08C_MAIN", canonical_ipo_id="IN_MAIN:MISSED", company_name="MISSED",
        market_segment="IN_MAIN", requested_stage="close", eligibility_status="missed_prediction_window")
    result = ws["ostore"].build_reconciliation_diagnostics(experiment_id="EXP_08C_MAIN")
    assert result["total_registered_ipos"] == 1
    counts = result["denominator_accounting"]
    assert counts["universe_total"] == counts["missed_prediction_windows"] == 1
    assert counts["committed_forecasts_total"] == counts["linked_primary_paired"] == 0
    assert counts["unresolved_or_pending_universe"] == 1


def test_as_of_inspection_hides_future_revisions_and_quarantine(tmp_path):
    from test_outcomes import NOW, CID, observation, setup_store
    from ipo_radar.live import outcomes as O
    store = setup_store(tmp_path)
    first = store.reconcile_observations([observation()], now_utc=NOW).event
    history = O.list_outcome_history_readonly(store.db_path, CID, as_of_utc=NOW)
    conflict = store.reconcile_observations([observation(px_open=122)], now_utc=NOW+timedelta(minutes=1))
    later = NOW + timedelta(hours=1)
    revision = store.revise_outcome([observation(px_open=123)], canonical_ipo_id=CID,
                                    supersedes_outcome_id=first.outcome_id,
                                    revision_reason="correction", now_utc=later).event
    for ident in (revision.outcome_id, conflict.quarantine.quarantine_id):
        assert O.get_outcome_readonly(store.db_path, ident, as_of_utc=NOW) is None
    assert O.list_outcome_history_readonly(store.db_path, CID, as_of_utc=NOW) == history
    assert store.build_causal_baseline_history_frame(as_of_utc=later)["_outcome_id"].tolist() == [first.outcome_id]
    after = store.build_causal_baseline_history_frame(as_of_utc=later + timedelta(seconds=1))
    assert after["_outcome_id"].tolist() == [revision.outcome_id]


def test_readonly_status_fails_closed_for_invalid_storage(tmp_path):
    from ipo_radar.live import outcomes as O
    db = tmp_path / "bad.sqlite"
    db.write_bytes(b"invalid database")
    for inspect in (O.summarize_reconciliation_readonly, O.OutcomeStore.inspect_readonly):
        result = inspect(db)
        assert not result["verified"] and result["errors"]
    assert db.read_bytes() == b"invalid database"
