"""Task 05 backend hardening tests: contracts, retries/429/timeouts, concurrency, stale cache,
ambiguous aliases, restart alert dedupe, model fallback states, redaction and CLI-vs-GUI parity.

Every check runs offline using temporary directories, fake clocks/sleeps and httpx.MockTransport.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timezone
import json
from pathlib import Path
import threading
import time

import httpx
import pytest
from typer.testing import CliRunner

from cli_helpers import Recorder, tonbo
from conftest import fixture_bytes, fixture_text
from ipo_radar import config
from ipo_radar.alerts import daemon
from ipo_radar.alerts.engine import IST
from ipo_radar.alerts.state import State
from ipo_radar.cli import backend
from ipo_radar.cli.app import app
from ipo_radar.errors import SourceError
from ipo_radar.live import _http, chittorgarh, merge, nse, snapshots
from ipo_radar.redact import redact_diagnostic
from ipo_radar.schema import CONTRACT_VERSION, LiveIPO, Sourced, validate_contract

pytestmark = pytest.mark.usefixtures("live_isolation")

NOW = datetime(2026, 10, 15, 12, 0, tzinfo=IST)
TODAY = date(2026, 10, 15)


def _ipo(company: str, *, source: str = "nse", symbol: str = "", market: str = "IN_MAIN",
         open_date: date | None = TODAY, close_date: date | None = date(2026, 10, 17),
         total: float | None = 2.0) -> LiveIPO:
    sub = {"sub_total": Sourced(total, source, NOW, unit="x")} if total is not None else {}
    return LiveIPO(
        ipo_id=company.lower().replace(" ltd", "").strip(),
        market=market,
        company=company,
        symbol=symbol,
        open_date=open_date,
        close_date=close_date,
        price_low=100.0,
        price_high=110.0,
        lot_size=10,
        issue_size_m=1000.0,
        sub=sub,
        sources=[source],
    )


# ---- bounded HTTP retries, 429 Retry-After, timeouts & redaction -----------------------------------
def test_http_retries_429_respects_and_clamps_retry_after(monkeypatch):
    sleeps: list[float] = []
    attempts = {"n": 0}
    monkeypatch.setattr(_http, "MAX_RETRY_AFTER_S", 5.0)
    monkeypatch.setattr(_http, "_sleep", sleeps.append)

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        if attempts["n"] == 1:
            return httpx.Response(429, headers={"Retry-After": "120"}, text="slow down")
        if attempts["n"] == 2:
            return httpx.Response(429, headers={"Retry-After": "1.5"}, text="still busy")
        return httpx.Response(200, content=b'{"ok": true}')

    with _http.make_client(transport=httpx.MockTransport(handler), timeout=999.0) as client:
        assert client.timeout.read == _http.MAX_TIMEOUT_S
        body = _http.get(client, "https://example.test/api?token=secret123", "testsrc", retries=2)

    assert json.loads(body) == {"ok": True}
    assert attempts["n"] == 3
    assert sleeps == [5.0, 1.5]


def test_http_retries_timeout_and_redacts_secret_query_on_exhaustion(monkeypatch):
    sleeps: list[float] = []
    attempts = {"n": 0}
    monkeypatch.setattr(_http, "RETRY_BACKOFF_S", 0.25)
    monkeypatch.setattr(_http, "_sleep", sleeps.append)

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        raise httpx.ReadTimeout("timed out", request=request)

    with _http.make_client(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(SourceError) as exc_info:
            _http.get(client, "https://api.example.test/bot12345:ABCXYZ/send?token=topsecret", "testsrc", retries=2)

    assert attempts["n"] == 3
    assert sleeps == [0.25, 0.5]
    msg = str(exc_info.value)
    assert "timeout fetching" in msg
    assert "12345:ABCXYZ" not in msg
    assert "topsecret" not in msg
    assert "[REDACTED]" in msg


def test_http_404_not_retried_and_parse_retry_after_http_date():
    attempts = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        return httpx.Response(404, text="missing")

    with _http.make_client(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(_http.HTTPStatusError, match="HTTP 404"):
            _http.get(client, "https://example.test/missing", "testsrc", retries=2)
    assert attempts["n"] == 1

    ref = datetime(2026, 10, 15, 12, 0, 0, tzinfo=timezone.utc)
    assert _http.parse_retry_after("Thu, 15 Oct 2026 12:00:03 GMT", now=ref) == 3.0


def test_malformed_adapter_payload_increments_parser_failures():
    def bad_nse_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/market-data/all-upcoming-issues-ipo":
            return httpx.Response(200, text="<html>cookie ok</html>")
        return httpx.Response(200, text="<html>blocked JSON</html>")

    with _http.make_client(transport=httpx.MockTransport(bad_nse_handler)) as client:
        with pytest.raises(SourceError, match="did not return JSON"):
            nse.fetch(client, today=TODAY)
    assert nse.last_fetch_stats()["parser_failures"] >= 1

    def bad_cg_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path in chittorgarh.LIST_PAGES:
            return httpx.Response(200, text='<a href="/ipo/broken-co-ipo/99/">Broken Co</a>')
        return httpx.Response(200, text="<html><h1>Broken Co IPO</h1><p>no IPO Date table</p></html>")

    with _http.make_client(transport=httpx.MockTransport(bad_cg_handler)) as client:
        with pytest.raises(SourceError, match="all 1 IPO pages failed"):
            chittorgarh.fetch(client)
    assert chittorgarh.last_fetch_stats()["parser_failures"] >= 1


# ---- ambiguous alias quarantine & provenance -------------------------------------------------------
def test_ambiguous_alias_keeps_companies_separate_and_records_diagnostic():
    e1 = _ipo("Acme Green Energy Ltd", source="nse", symbol="ACMEEN", market="IN_MAIN", open_date=TODAY, total=4.1)
    e2 = _ipo("Acme Green Power Ltd", source="nse", symbol="ACMEPW", market="IN_MAIN", open_date=TODAY, total=1.8)
    cg_ambig = _ipo("Acme Green", source="chittorgarh", symbol="", market="IN_MAIN", open_date=TODAY, total=9.9)

    merged, quarantined = merge.merge_sources_with_diagnostics([e1, e2], [cg_ambig], failures={}, today=TODAY, now=NOW)
    assert len(merged) == 3  # both NSE companies and the ambiguous Chittorgarh row stay separate
    assert len(quarantined) == 1
    q = quarantined[0]
    assert q.candidate_company == "Acme Green"
    assert len(q.matching_targets) == 2
    assert any("ambiguous alias quarantined" in w for rec in merged for w in rec.warnings)
    # Neither NSE target silently received Chittorgarh's 9.9x figure or corrupted its own total
    assert {r.sub["sub_total"].value for r in merged} == {4.1, 1.8, 9.9}


def test_nse_exact_key_collision_with_differing_symbols_is_quarantined():
    a = _ipo("Alpha Tech Ltd", source="nse", symbol="ALPHAA")
    b = _ipo("Alpha Tech Ltd", source="nse", symbol="ALPHAB")
    merged, quarantined = merge.merge_sources_with_diagnostics([a, b], [], failures={}, today=TODAY, now=NOW)
    assert len(merged) == 2
    assert len({m.ipo_id for m in merged}) == 2
    assert len(quarantined) == 1
    assert quarantined[0].reason.startswith("exact company_key collision")


# ---- coordinated single-writer refresh, atomic cache & stale fallback ------------------------------
def test_concurrent_refresh_coalesces_to_single_fetch(monkeypatch):
    gate = threading.Event()
    calls = {"nse": 0, "cg": 0}
    lock = threading.Lock()

    def slow_nse():
        with lock:
            calls["nse"] += 1
        gate.wait(timeout=2.0)
        return [_ipo("Concurrent Co", symbol="CONC")]

    def slow_cg():
        with lock:
            calls["cg"] += 1
        return [_ipo("Concurrent Co", source="chittorgarh")]

    monkeypatch.setattr(merge.nse, "fetch", slow_nse)
    monkeypatch.setattr(merge.chittorgarh, "fetch", slow_cg)

    def worker():
        return merge.fetch_state(use_cache=True, ttl_seconds=120)

    with ThreadPoolExecutor(max_workers=5) as pool:
        futures = [pool.submit(worker) for _ in range(5)]
        time.sleep(0.05)
        gate.set()
        results = [f.result(timeout=5.0) for f in futures]

    assert calls == {"nse": 1, "cg": 1}
    assert all(len(r.ipos) == 1 and r.ipos[0].symbol == "CONC" for r in results)
    modes = {r.cache_status.mode for r in results}
    assert "refresh" in modes
    leftover_tmps = list(config.LIVE_CACHE.glob("*.tmp"))
    assert leftover_tmps == []


def test_merge_loads_without_fcntl_and_uses_msvcrt_locking(monkeypatch, tmp_path):
    """Simulate native Windows where fcntl is absent and msvcrt provides byte-range locking."""
    import importlib
    import sys
    import types

    calls: list[tuple[int, int]] = []
    attempts = {"lock": 0}
    fake_msvcrt = types.ModuleType("msvcrt")
    fake_msvcrt.LK_NBLCK = 2  # type: ignore[attr-defined]
    fake_msvcrt.LK_UNLCK = 0  # type: ignore[attr-defined]

    def fake_locking(fd: int, mode: int, nbytes: int) -> None:
        calls.append((mode, nbytes))
        if mode == fake_msvcrt.LK_NBLCK:
            attempts["lock"] += 1
            if attempts["lock"] == 1:
                raise OSError("temporarily locked by another process")

    fake_msvcrt.locking = fake_locking  # type: ignore[attr-defined]

    try:
        with monkeypatch.context() as mp:
            mp.setitem(sys.modules, "fcntl", None)
            mp.setitem(sys.modules, "msvcrt", fake_msvcrt)
            reloaded = importlib.reload(merge)
            assert reloaded.fcntl is None
            assert reloaded.msvcrt is fake_msvcrt
            lock_path = tmp_path / "cache" / ".refresh.lock"
            mp.setattr(config, "LIVE_CACHE", tmp_path / "cache")
            with reloaded._refresh_guard():
                assert lock_path.exists()
                assert lock_path.stat().st_size >= 1
            assert calls == [(2, 1), (2, 1), (0, 1)]
    finally:
        importlib.reload(merge)


def test_refresh_guard_holds_real_posix_flock(tmp_path, monkeypatch):
    """On POSIX, _refresh_guard holds an OS-level exclusive flock that blocks independent descriptors."""
    fcntl_mod = pytest.importorskip("fcntl")
    cache_dir = tmp_path / "cache"
    monkeypatch.setattr(config, "LIVE_CACHE", cache_dir)
    lock_path = cache_dir / ".refresh.lock"

    with merge._refresh_guard():
        with lock_path.open("a+b") as other_fd:
            with pytest.raises(BlockingIOError):
                fcntl_mod.flock(other_fd.fileno(), fcntl_mod.LOCK_EX | fcntl_mod.LOCK_NB)

    with lock_path.open("a+b") as other_fd:
        fcntl_mod.flock(other_fd.fileno(), fcntl_mod.LOCK_EX | fcntl_mod.LOCK_NB)
        fcntl_mod.flock(other_fd.fileno(), fcntl_mod.LOCK_UN)


def test_partial_outage_and_total_outage_preserve_stale_cache_with_age(monkeypatch):
    good = _ipo("Durable Co", symbol="DURABLE", total=3.2)
    monkeypatch.setattr(merge.nse, "fetch", lambda: [good])
    monkeypatch.setattr(merge.chittorgarh, "fetch", lambda: [_ipo("Durable Co", source="chittorgarh", total=3.1)])

    live_state = merge.fetch_state(use_cache=False, ttl_seconds=120)
    assert live_state.cache_status.stale is False
    assert live_state.cache_status.mode == "refresh"
    assert (config.LIVE_CACHE / "merged.json").exists()

    # Partial outage: NSE fails, Chittorgarh returns data -> keeps partial rows without corrupting clean cache
    monkeypatch.setattr(merge.nse, "fetch", lambda: (_ for _ in ()).throw(SourceError("HTTP 503")))
    partial_state = merge.fetch_state(use_cache=False, ttl_seconds=120)
    assert partial_state.cache_status.state == "partial"
    assert any("nse unavailable" in w for w in partial_state.ipos[0].warnings)

    # Total outage on forced refresh -> falls back to last valid cached snapshot with explicit stale flag
    monkeypatch.setattr(merge.chittorgarh, "fetch", lambda: (_ for _ in ()).throw(SourceError("timeout")))
    stale_res = backend.load_live(refresh=True)
    assert stale_res.error is None
    assert stale_res.cache.stale is True
    assert stale_res.cache.mode == "stale_fallback"
    assert stale_res.cache.age_seconds is not None and stale_res.cache.age_seconds >= 0.0
    assert "timeout" in (stale_res.cache.stale_reason or "")
    assert len(stale_res.ipos) == 1 and stale_res.ipos[0].symbol == "DURABLE"
    assert any("stale cache fallback" in w for w in stale_res.ipos[0].warnings)


# ---- alert side-effect separation & restart replay dedupe ------------------------------------------
def test_read_views_never_send_alerts_and_restart_replay_emits_no_duplicates(tmp_path, monkeypatch):
    cfg_file = tmp_path / "cfg" / "config.toml"
    monkeypatch.setattr(config, "CONFIG_FILE", cfg_file)
    monkeypatch.setattr(config, "MODELS", tmp_path / "models")
    monkeypatch.setattr(config, "PROCESSED", tmp_path / "processed")
    monkeypatch.setattr(config, "IPOS_PARQUET", tmp_path / "processed" / "ipos.parquet")
    monkeypatch.setattr(config, "INDICES_PARQUET", tmp_path / "processed" / "indices.parquet")

    issue = tonbo()
    issue.open_date = TODAY
    issue.close_date = TODAY
    issue.sub["sub_total"] = Sourced(5.5, "nse", NOW, unit="x")
    merge._write_cache([issue], fetched_at=NOW)
    snapshots.record([issue], day=TODAY, taken_at=NOW, fetch_id="f1")

    rec = Recorder()
    monkeypatch.setattr(backend, "notifiers", lambda: [rec])

    # Run cycle once (initial alerts delivered and saved into SQLite STATE_DB)
    first_run = daemon.run_once(lambda: [issue], lambda _: None, notifiers=[rec], cfg={"alerts": {}}, now=NOW)
    sent_count = sum(1 for r in first_run.results if r.status == "sent")
    assert sent_count >= 1

    # Simulated process restart: fresh State connection + replayed refresh over same data emits zero new alerts
    fresh_state = State(config.STATE_DB)
    try:
        second_run = daemon.run_once(
            lambda: [issue], lambda _: None, notifiers=[rec], state=fresh_state, cfg={"alerts": {}}, now=NOW
        )
    finally:
        fresh_state.close()
    assert second_run.alerts == []
    assert len(rec.sent) == sent_count

    # Every read-only CLI command never invokes alert dispatch or alters sent count
    monkeypatch.setattr(backend, "check_sources", lambda: [])
    runner = CliRunner()
    for args in (
        ["fetch", "--no-alerts", "--cached", "--json"],
        ["live", "--json"],
        ["show", "tonbo", "--json"],
        ["timeline", "tonbo", "--json"],
        ["model", "--json"],
        ["doctor", "--json"],
    ):
        res = runner.invoke(app, args, catch_exceptions=False)
        if args[0] == "doctor":
            assert res.exit_code in (0, 1)
        else:
            assert res.exit_code == 0, (args, res.output)
    assert len(rec.sent) == sent_count


# ---- model availability, redaction & v2 contract validation ----------------------------------------
def test_model_status_handles_missing_and_incompatible_bundles(tmp_path, monkeypatch):
    from ipo_radar.model import ModelNotTrained
    import sys
    import types

    def missing():
        raise backend.ModelUnavailable(backend.NOT_TRAINED)

    with monkeypatch.context() as mp:
        mp.setattr(backend, "predictor", missing)
        _, st_missing = backend.model_status()
        assert st_missing.available is False and st_missing.status == "missing"

    def incompat():
        raise backend.ModelUnavailable("incompatible bundle: legacy gmp feature detected")

    with monkeypatch.context() as mp:
        mp.setattr(backend, "predictor", incompat)
        _, st_incompat = backend.model_status()
        assert st_incompat.available is False and st_incompat.status == "incompatible"

    # Real backend.predictor() preserves FileNotFoundError subclass incompatibility details & memoizes failure
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    (models_dir / "bundle.joblib").write_bytes(b"placeholder")
    monkeypatch.setattr(config, "MODELS", models_dir)
    backend._MODEL_FAIL_CACHE.clear()
    load_calls = {"n": 0}
    fake_mod = types.ModuleType("ipo_radar.model.predict")

    def fake_load():
        load_calls["n"] += 1
        raise ModelNotTrained("the saved model references retired GMP design settings: run `ipo train`")

    fake_mod.load_model = fake_load  # type: ignore[attr-defined]
    fake_mod.predict = lambda ipo: None  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ipo_radar.model.predict", fake_mod)

    _, st_real_1 = backend.model_status()
    _, st_real_2 = backend.model_status()
    assert st_real_1.status == "incompatible"
    assert st_real_2.status == "incompatible"
    assert "retired GMP" in (st_real_1.reason or "")
    assert load_calls["n"] == 1


def test_diagnostics_redact_tokens_and_home_paths(tmp_path, monkeypatch):
    cfg = tmp_path / "cfg" / "config.toml"
    cfg.parent.mkdir(parents=True)
    cfg.write_text(
        '[alerts]\nntfy_topic = "ipo-radar-secret-topic-999"\n'
        'telegram_bot_token = "987654:secretBotToken"\ntelegram_chat_id = "123456"\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(config, "CONFIG_FILE", cfg)
    home_sample = f"{Path.home()}/private/secret.txt"
    raw = (
        f"POST https://api.telegram.org/bot987654:secretBotToken/sendMessage "
        f"Bearer myHeaderSecret https://ntfy.sh/ipo-radar-secret-topic-999?auth=abc99 {home_sample}"
    )
    clean = redact_diagnostic(raw)
    assert "secretBotToken" not in clean
    assert "myHeaderSecret" not in clean
    assert "ipo-radar-secret-topic-999" not in clean
    assert "abc99" not in clean
    assert str(Path.home()) not in clean
    assert "token" not in clean.lower()


def test_cli_contracts_validate_across_all_endpoints(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CONFIG_FILE", tmp_path / "cfg" / "config.toml")
    monkeypatch.setattr(config, "MODELS", tmp_path / "models")
    monkeypatch.setattr(config, "PROCESSED", tmp_path / "processed")
    monkeypatch.setattr(config, "IPOS_PARQUET", tmp_path / "processed" / "ipos.parquet")
    monkeypatch.setattr(config, "INDICES_PARQUET", tmp_path / "processed" / "indices.parquet")

    issue = tonbo()
    issue.provenance = {"market": "nse", "sub.sub_total": "nse"}
    merge._write_cache([issue], fetched_at=NOW, source_metrics={"nse": {"ok": True, "latency_ms": 11.2, "row_count": 1, "parser_failures": 0}})
    snapshots.record([issue], day=TODAY, taken_at=NOW, fetch_id="f-contract")
    monkeypatch.setattr(backend, "check_sources", lambda: [])

    runner = CliRunner()
    live_payload = json.loads(runner.invoke(app, ["live", "--json"]).output)
    assert validate_contract(live_payload, "list") == []
    assert live_payload["contract_version"] == CONTRACT_VERSION

    show_payload = json.loads(runner.invoke(app, ["show", "tonbo", "--json"]).output)
    assert validate_contract(show_payload, "detail") == []
    assert show_payload["provenance"]["market"] == "nse"

    tl_payload = json.loads(runner.invoke(app, ["timeline", "tonbo", "--json"]).output)
    assert validate_contract(tl_payload, "timeline") == []
    assert tl_payload["reading_count"] >= 1
    assert tl_payload["readings"][0]["unit"] == "x"

    model_payload = json.loads(runner.invoke(app, ["model", "--json"]).output)
    assert validate_contract(model_payload, "model") == []

    doc_payload = json.loads(runner.invoke(app, ["doctor", "--json"]).output)
    assert validate_contract(doc_payload, "health") == []
    assert doc_payload["diagnostics"]["snapshots"]["rows"] >= 1
