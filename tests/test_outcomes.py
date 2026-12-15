"""Adversarial offline checks for immutable outcome reconciliation."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import sqlite3

import pytest

from ipo_radar.live import outcomes as O, outcome_sources as S

NOW = datetime(2026, 12, 8, 6, tzinfo=timezone.utc)
CID = "IN_MAIN:SYNTHETIC"


def setup_store(tmp_path):
    store = O.OutcomeStore(tmp_path / "ledger.sqlite")
    store.register_ipo(canonical_ipo_id=CID, company_name="Synthetic Ltd", issue_exchange="NSE,BSE", symbol="SYNTH", scheduled_listing_date="2026-12-08", now_utc=NOW-timedelta(days=7))
    return store


def observation(**overrides):
    fields = dict(provider="nse", canonical_ipo_id=CID, exchange="NSE", issue_exchange="NSE,BSE", listing_date="2026-12-08", final_issue_price=100, px_open=120, source_published_utc=NOW-timedelta(minutes=30), observed_at_utc=NOW-timedelta(minutes=29), timestamp_provenance="exchange_timestamp")
    fields.update(overrides)
    return S.normalize_outcome_observation(**fields)


def test_concurrent_initial_and_revision_compare_and_swap(tmp_path):
    store = setup_store(tmp_path)
    with ThreadPoolExecutor(max_workers=4) as pool:
        initial = list(pool.map(lambda _: store.reconcile_observations([observation()], now_utc=NOW), range(4)))
    assert sum(r.created for r in initial) == 1
    original = initial[0].event
    def revise(price):
        try:
            return store.revise_outcome([observation(px_open=price)], canonical_ipo_id=CID, supersedes_outcome_id=original.outcome_id, revision_reason="official correction", now_utc=NOW+timedelta(hours=1))
        except O.OutcomeRevisionError:
            return None
    with ThreadPoolExecutor(max_workers=2) as pool:
        revisions = list(pool.map(revise, [121, 122]))
    assert sum(r is not None for r in revisions) == 1
    history = store.list_outcome_history(CID)
    assert [r.revision_seq for r in history] == [1, 2]
    assert store.get_outcome(CID, as_of_utc=NOW).outcome_id == original.outcome_id
    assert store.verify_integrity()["verified"]


def test_review_failure_rolls_back_every_candidate_row(tmp_path):
    store = setup_store(tmp_path)
    first = store.reconcile_observations([observation()], now_utc=NOW)
    conflict = store.reconcile_observations([observation(px_open=130)], now_utc=NOW)
    q = conflict.quarantine
    before = store.verify_integrity()["counts"]
    with pytest.raises(O.OutcomeError, match="failed validation"):
        store.resolve_quarantine(q.quarantine_id, decision="APPROVE", reviewer="synthetic reviewer", resolution_reason="invalid correction", corrected_observations=[observation(px_open=None)], now_utc=NOW)
    assert store.verify_integrity()["counts"] == before
    assert store.get_outcome(CID).outcome_id == first.event.outcome_id
    result = store.resolve_quarantine(q.quarantine_id, decision="APPROVE", reviewer="synthetic reviewer", resolution_reason="official correction", corrected_observations=[observation(px_open=125)], now_utc=NOW+timedelta(hours=1))
    assert result.resulting_outcome_id == store.get_outcome(CID).outcome_id
    assert store.verify_integrity()["verified"]


@pytest.mark.parametrize("provenance", ["unknown", "invented", "multi_source", ""])
def test_untrusted_provenance_always_quarantines(tmp_path, provenance):
    store = setup_store(tmp_path)
    result = store.reconcile_observations([observation(timestamp_provenance=provenance)], now_utc=NOW)
    assert result.quarantine.quarantine_code == "UNKNOWN_TIMESTAMP_PROVENANCE"
    assert store.get_outcome(CID) is None


def test_target_identity_cannot_override_source_identity(tmp_path):
    store = setup_store(tmp_path)
    result = store.reconcile_observations([observation(canonical_ipo_id="IN_MAIN:OTHER")], hint_canonical_ipo_id=CID, now_utc=NOW)
    assert result.status == "quarantined"
    assert store.get_outcome(CID) is None


def test_direct_dataclass_cannot_bypass_numeric_and_currency_validation(tmp_path):
    store = setup_store(tmp_path)
    raw = observation().to_dict()
    raw.update(currency="USD", quality_flags=())
    result = store.reconcile_observations([S.NormalizedOutcomeObservation(**raw)], now_utc=NOW)
    assert result.quarantine.quarantine_code == "INVALID_CURRENCY_OR_UNIT"


def test_full_sql_column_parity_and_trigger_removal_detected(tmp_path):
    store = setup_store(tmp_path)
    store.reconcile_observations([observation()], now_utc=NOW)
    with sqlite3.connect(store.db_path) as conn:
        conn.execute(f"DROP TRIGGER {O.OUTCOME_EVENTS_TABLE}_no_update")
        conn.execute(f"UPDATE {O.OUTCOME_EVENTS_TABLE} SET outcome_available_utc='2099-01-01T00:00:00+00:00'")
    result = O.OutcomeStore.inspect_readonly(store.db_path)
    assert not result["verified"]
    assert any("outcome_available_utc:column_payload_mismatch" in e for e in result["errors"])
    assert any("missing_immutability_trigger" in e for e in result["errors"])


def test_secondary_exchange_cannot_backdate_primary_availability(tmp_path):
    store = setup_store(tmp_path)
    early = NOW-timedelta(hours=1)
    result = store.reconcile_observations([
        observation(),
        observation(provider="bse", exchange="BSE", px_open=125, source_published_utc=early, observed_at_utc=early+timedelta(minutes=1)),
    ], now_utc=NOW)
    assert result.event.outcome_available_utc == (NOW-timedelta(minutes=30)).isoformat()
    assert result.event.px_open == 120


def test_future_evidence_and_backdated_revision_rejected(tmp_path):
    store = setup_store(tmp_path)
    future = store.reconcile_observations([observation(observed_at_utc=NOW+timedelta(hours=1))], now_utc=NOW)
    assert future.quarantine.quarantine_code == "UNKNOWN_TIMESTAMP_PROVENANCE"
    accepted = store.reconcile_observations([observation()], now_utc=NOW)
    with pytest.raises(O.OutcomeRevisionError, match="before the event"):
        store.revise_outcome([observation(px_open=125)], canonical_ipo_id=CID, supersedes_outcome_id=accepted.event.outcome_id, revision_reason="backdated correction", now_utc=NOW-timedelta(minutes=1))


def test_readonly_active_wal_sees_committed_uncheckpointed_event(tmp_path):
    store = setup_store(tmp_path)
    keeper = sqlite3.connect(store.db_path)
    keeper.execute("PRAGMA journal_mode=WAL")
    keeper.execute("PRAGMA wal_autocheckpoint=0")
    store.reconcile_observations([observation()], now_utc=NOW)
    try:
        assert O.get_outcome_readonly(store.db_path, CID)["event"]["open_gain_pct"] == 20
    finally:
        keeper.close()


def test_secondary_fallback_remains_outside_primary_evaluation(tmp_path):
    store = setup_store(tmp_path)
    result = store.reconcile_observations([observation(provider="bse", exchange="BSE")], allow_unverified_secondary_fallback=True, now_utc=NOW)
    assert result.event.selected_exchange == "BSE_fallback"
    assert not result.event.primary_eval_eligible


def test_explicit_availability_cannot_precede_listing_session(tmp_path):
    store = setup_store(tmp_path)
    result = store.reconcile_observations([observation(actual_outcome_available_utc=NOW-timedelta(days=1))], now_utc=NOW)
    assert result.quarantine.quarantine_code == "OUTCOME_BEFORE_PREDICTION"
