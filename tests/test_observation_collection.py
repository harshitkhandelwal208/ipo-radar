"""Offline observation collection, with no production database or network."""
from datetime import datetime, timedelta, timezone
import multiprocessing

import pytest

from ipo_radar.live import observations as O, observation_store as store
from ipo_radar.live.collection import LiveCollectionDisabledError
from ipo_radar.live.runtime import SchedulerRuntimeLock, RuntimeLockError, lock_file_path
from ipo_radar.schema import LiveIPO, Sourced

NOW = datetime(2026, 12, 14, 8, tzinfo=timezone.utc)


def ipo(provider="nse", *, stamp=NOW, value=0.0, unit="x"):
    return LiveIPO("sample issue", "IN_MAIN", "Sample Limited", exchange="NSE",
                   exchange_id="SAMPLE", sub={"sub_total": Sourced(
                       value, provider, NOW, source_timestamp=stamp, unit=unit)})


def test_exact_category_timestamp_zero_identity_and_scopes():
    row = ipo()
    row.sub["sub_qib"] = Sourced(2, "nse", NOW, unit="x")
    rows, coverage = O.prepare_provider_rows("nse", [row], observed_at=NOW)
    assert len(rows) == 1
    assert rows[0]["value"] == 0
    assert rows[0]["ipo_id"] == "sample issue"
    assert rows[0]["semantic_scope"] == "nse_single_exchange"
    assert rows[0]["source_time"] == NOW
    assert rows[0]["stable_identity"]["exchange_id"] == "SAMPLE"
    assert rows[0]["anchor_scope"] == "unknown"
    assert coverage["rejection_reasons"]["missing_source_timestamp"] == 1
    assert coverage["rejection_reasons"]["missing_value"] == 6


@pytest.mark.parametrize("stamp,reason", [
    (NOW - timedelta(days=2), "stale_source_timestamp"),
    (NOW + timedelta(seconds=1), "future_source_timestamp"),
    (NOW.replace(tzinfo=None), "invalid_source_timestamp"),
    (None, "missing_source_timestamp"),
])
def test_reject_timestamp_without_fetch_or_sibling_fallback(stamp, reason):
    rows, coverage = O.prepare_provider_rows("nse", [ipo(stamp=stamp)], observed_at=NOW)
    assert rows == []
    assert coverage["rejection_reasons"][reason] == 1


@pytest.mark.parametrize("value,unit,reason", [
    (None, "x", "missing_value"), (float("nan"), "x", "invalid_value"),
    (1.0, "shares", "unsupported_unit"),
])
def test_invalid_value_and_unit(value, unit, reason):
    rows, coverage = O.prepare_provider_rows("nse", [ipo(value=value, unit=unit)], observed_at=NOW)
    assert not rows
    assert coverage["rejection_reasons"][reason] >= 1


def test_independent_failure_and_bse_only_coverage(tmp_path, monkeypatch):
    calls = []
    def record(**kw):
        calls.append(kw)
        return {"inserted_rows": len(kw["rows"])}
    monkeypatch.setattr(store, "record_provider_cycle", record)
    def unavailable():
        raise RuntimeError("provider unavailable")
    bse = ipo("chittorgarh")
    bse.exchange = "BSE"
    bse.market = "IN_SME"
    result = O.collect_observations(config_dir=tmp_path, db_path=tmp_path / "obs.sqlite",
                                    providers={"nse": unavailable, "chittorgarh": lambda: [bse]}, now_utc=NOW)
    assert len(calls) == 2
    assert not calls[0]["rows"]
    assert calls[0]["coverage_details"]["fetch_failed"]
    assert calls[1]["rows"][0]["semantic_scope"] == "consolidated"
    assert result["inserted_rows"] == 1
    assert result["coverage"]["chittorgarh"]["segments"]["BSE_ONLY"] == 1
    assert result["forecasts_emitted"] == 0


def test_default_is_offline_and_does_not_fetch(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "record_provider_cycle", lambda **_: pytest.fail("unexpected persistence"))
    monkeypatch.setattr(O.nse, "fetch", lambda **_: pytest.fail("unexpected network"))
    with pytest.raises(LiveCollectionDisabledError):
        O.collect_observations(config_dir=tmp_path)
    assert not list(tmp_path.iterdir())


def _try_other_worker(path, queue):
    try:
        with SchedulerRuntimeLock(path):
            queue.put("acquired")
    except RuntimeLockError:
        queue.put("blocked")


def test_cross_process_primary_poll_exclusion_and_stable_inode(tmp_path):
    path = lock_file_path(tmp_path)
    ctx = multiprocessing.get_context("spawn")
    queue = ctx.Queue()
    with SchedulerRuntimeLock(path):
        inode = path.stat().st_ino
        process = ctx.Process(target=_try_other_worker, args=(path, queue))
        process.start()
        process.join(5)
        assert process.exitcode == 0
        assert queue.get(timeout=1) == "blocked"
    with SchedulerRuntimeLock(path):
        assert path.stat().st_ino == inode


def test_collector_lock_prevents_fetch(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "record_provider_cycle", lambda **_: pytest.fail("unexpected persistence"))
    with SchedulerRuntimeLock(lock_file_path(tmp_path)):
        with pytest.raises(RuntimeLockError):
            O.collect_observations(config_dir=tmp_path, now_utc=NOW,
                                   providers={"nse": lambda: pytest.fail("poll overlapped primary")})


def test_real_isolated_storage_post_fetch_availability_and_dedup(tmp_path):
    from ipo_radar.live import observation_store as store
    current = [NOW]
    def fetch():
        current[0] += timedelta(seconds=5)
        return [ipo()]
    first = O.collect_observations(config_dir=tmp_path, providers={"nse": fetch}, clock=lambda: current[0])
    second = O.collect_observations(config_dir=tmp_path, providers={"nse": fetch}, clock=lambda: current[0])
    db = tmp_path / "observation_store.sqlite"
    saved = store.history(db_path=db)
    assert first["inserted_rows"] == 1
    assert second["inserted_rows"] == 0
    assert len(saved) == 1
    assert datetime.fromisoformat(saved[0]["available_at_utc"]) == NOW + timedelta(seconds=5)
    assert saved[0]["value"] == 0
    assert len(store.coverage(db_path=db)) == 2
    assert second["coverage"]["nse"]["segments"]["IN_MAIN"] == 1


def test_real_http_counter_uses_mock_transport_only(tmp_path, monkeypatch):
    import httpx
    def fake_fetch(*, client, today):
        client.get("https://fixture.invalid/one")
        client.get("https://fixture.invalid/two")
        return [ipo()]
    monkeypatch.setattr(O._http, "make_client", lambda: httpx.Client(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json={}))))
    monkeypatch.setattr(O.nse, "fetch", fake_fetch)
    monkeypatch.setattr(O.nse, "last_fetch_stats", lambda: {})
    result = O.collect_observations(live=True, provider="nse", config_dir=tmp_path, now_utc=NOW)
    assert result["network_calls"] == 2
    assert result["attempted_requests"] == 1


def test_stale_closed_rows_do_not_change_active_provider_health(tmp_path):
    closed = ipo(stamp=NOW - timedelta(days=3))
    closed.status = "closed"
    result = O.collect_observations(config_dir=tmp_path, now_utc=NOW, providers={"nse": lambda: [closed]})
    assert result["providers"]["nse"]["state"] == "HEALTHY"
    assert result["stale_observations"] == 1
    assert result["observations_inserted"] == 0
