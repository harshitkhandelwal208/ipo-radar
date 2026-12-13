"""Merge rules with synthetic LiveIPOs: disagreement, missing sources, status, cache and JSON round trip."""
from datetime import date, datetime, timedelta, timezone

import pytest

from ipo_radar import config
from ipo_radar.errors import SourceError
from ipo_radar.live import merge
from ipo_radar.live.keys import company_key
from ipo_radar.schema import LiveIPO, Sourced

pytestmark = pytest.mark.usefixtures("live_isolation")
NOW = datetime(2026, 10, 15, 12, 0, tzinfo=timezone.utc)
TODAY = date(2026, 10, 15)
D15 = date(2026, 10, 15)


def ipo(name, source="nse", **kw) -> LiveIPO:
    base = dict(ipo_id=company_key(name), market="IN_MAIN", company=name, sources=[source])
    base.update(kw)
    return LiveIPO(**base)


def sub(value, source="nse", at=NOW, note=""):
    return Sourced(value, source, at, note)


# ---- status ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("today, expected", [
    (date(2026, 10, 12), "upcoming"),
    (date(2026, 10, 13), "open"),          # open day
    (date(2026, 10, 15), "open"),          # close day is still open
    (date(2026, 10, 16), "closed"),
    (date(2026, 10, 19), "allotment"),     # allotment date reached, listing not yet
    (date(2026, 10, 21), "listing_today"),
    (date(2026, 10, 22), "listed"),
])
def test_status_is_derived_from_dates_with_patched_today(monkeypatch, today, expected):
    monkeypatch.setattr(merge, "_today", lambda: today)
    issue = ipo("Demo Ltd", open_date=date(2026, 10, 13), close_date=date(2026, 10, 15),
                allotment_date=date(2026, 10, 19), listing_date=date(2026, 10, 21))
    assert merge.derive_status(issue, merge._today()) == expected


def test_status_without_allotment_date_stays_closed_until_listing():
    issue = ipo("Demo Ltd", open_date=date(2026, 10, 13), close_date=date(2026, 10, 15),
                listing_date=date(2026, 10, 21))
    assert merge.derive_status(issue, date(2026, 10, 19)) == "closed"


def test_status_unknown_without_open_date():
    assert merge.derive_status(ipo("Demo Ltd"), TODAY) == "unknown"


# ---- matching -------------------------------------------------------------------------------------
def test_same_company_across_sources_is_one_record():
    nse_rows = [ipo("Zetwerk Manufacturing Businesses Limited", symbol="ZETWERK",
                    open_date=date(2026, 10, 15), sub={"sub_total": sub(0.01)})]
    cg_rows = [ipo("Zetwerk Manufacturing Business", source="chittorgarh", open_date=date(2026, 10, 15),
                   sub={"sub_total": sub(0.01, "chittorgarh")})]
    out = merge.merge_sources(nse_rows, cg_rows, failures={}, today=TODAY, now=NOW)
    assert len(out) == 1 and out[0].sources == ["nse", "chittorgarh"]


def test_different_companies_with_a_shared_prefix_are_not_merged():
    out = merge.merge_sources([ipo("Tata Motors Limited")],
                              [ipo("Tata Motors Finance Limited", source="chittorgarh")],
                              failures={}, today=TODAY, now=NOW)
    assert len(out) == 2


def test_symbol_match_when_names_differ_entirely():
    nse_rows = [ipo("Alpha Widgets Limited", symbol="ALPW")]
    cg_rows = [ipo("Completely Different Name", source="chittorgarh", symbol="ALPW")]
    out = merge.merge_sources(nse_rows, cg_rows, failures={}, today=TODAY, now=NOW)
    assert len(out) == 1


# ---- subscription and fields ----------------------------------------------------------------------
def test_exchange_value_wins_and_chittorgarh_fills_gaps():
    nse_rows = [ipo("Demo Ltd", sub={"sub_qib": sub(1.0), "sub_total": sub(10.0)})]
    cg_rows = [ipo("Demo Ltd", source="chittorgarh",
                   sub={"sub_qib": sub(1.02, "chittorgarh"), "sub_nii": sub(3.3, "chittorgarh"),
                        "sub_total": sub(10.2, "chittorgarh")})]
    rec = merge.merge_sources(nse_rows, cg_rows, failures={}, today=TODAY, now=NOW)[0]
    assert rec.sub["sub_qib"].source == "nse" and rec.sub["sub_qib"].value == 1.0
    assert rec.sub["sub_nii"].source == "chittorgarh" and rec.sub["sub_nii"].value == 3.3
    assert rec.warnings == []  # 1.0 vs 1.02 and 10 vs 10.2 are within 5%


def test_disagreement_over_five_percent_is_a_warning_and_keeps_exchange_value():
    nse_rows = [ipo("Demo Ltd", sub={"sub_total": sub(10.0)})]
    cg_rows = [ipo("Demo Ltd", source="chittorgarh", sub={"sub_total": sub(12.0, "chittorgarh", note="snapshot X")})]
    rec = merge.merge_sources(nse_rows, cg_rows, failures={}, today=TODAY, now=NOW)[0]
    assert rec.sub["sub_total"].value == 10.0
    assert rec.warnings == ["subscription sources differ: total 10x (nse) vs 12x (chittorgarh)"]


def test_zero_and_zero_do_not_warn():
    nse_rows = [ipo("Demo Ltd", sub={"sub_qib": sub(0.0)})]
    cg_rows = [ipo("Demo Ltd", source="chittorgarh", sub={"sub_qib": sub(0.0, "chittorgarh")})]
    assert merge.merge_sources(nse_rows, cg_rows, failures={}, today=TODAY, now=NOW)[0].warnings == []


def test_date_and_price_disagreements_are_warnings_not_overwrites():
    nse_rows = [ipo("Demo Ltd", open_date=date(2026, 10, 13), price_high=271.0)]
    cg_rows = [ipo("Demo Ltd", source="chittorgarh", open_date=date(2026, 10, 14), price_high=270.0)]
    rec = merge.merge_sources(nse_rows, cg_rows, failures={}, today=TODAY, now=NOW)[0]
    assert rec.open_date == date(2026, 10, 13) and rec.price_high == 271.0
    assert any("open_date disagree" in w for w in rec.warnings)
    assert any("price_high disagree" in w for w in rec.warnings)


def test_chittorgarh_only_issue_keeps_its_own_subscription_without_warning():
    cg_rows = [ipo("Solo Ltd", source="chittorgarh", sub={"sub_nii": sub(2.0, "chittorgarh")})]
    rec = merge.merge_sources([], cg_rows, failures={}, today=TODAY, now=NOW)[0]
    assert rec.sub["sub_nii"].source == "chittorgarh" and rec.warnings == []


# ---- source failures ------------------------------------------------------------------------------
def test_failed_nse_warns_on_every_ipo_and_its_fields_stay_missing():
    cg_rows = [ipo("A One Ltd", source="chittorgarh"), ipo("B Two Ltd", source="chittorgarh")]
    out = merge.merge_sources([], cg_rows, failures={"nse": "HTTP 403 for x"}, today=TODAY, now=NOW)
    assert len(out) == 2
    for rec in out:
        assert "nse unavailable: HTTP 403 for x" in rec.warnings
        assert not any(k.startswith("sub_") and rec.sub[k].source == "nse" for k in rec.sub)


def test_failed_chittorgarh_warns_on_every_ipo():
    nse_rows = [ipo("A One Ltd", sub={"sub_total": sub(3.0)})]
    out = merge.merge_sources(nse_rows, [], failures={"chittorgarh": "timeout"}, today=TODAY, now=NOW)
    assert "chittorgarh unavailable: timeout" in out[0].warnings
    assert out[0].sub["sub_total"].value == 3.0


# ---- fetch_all: caching, failures, legacy cache invalidation ------------------------------------------
def _patch_sources(monkeypatch, nse_fn, cg_fn):
    calls = {"nse": 0, "cg": 0}

    def counted(name, fn):
        def wrapper(*a, **k):
            calls[name] += 1
            return fn()
        return wrapper

    monkeypatch.setattr(merge.nse, "fetch", counted("nse", nse_fn))
    monkeypatch.setattr(merge.chittorgarh, "fetch", counted("cg", cg_fn))
    monkeypatch.setattr(merge, "_today", lambda: TODAY)
    return calls


def test_fetch_all_caches_and_serves_from_cache_within_ttl(monkeypatch):
    calls = _patch_sources(monkeypatch, lambda: [ipo("Demo Ltd", symbol="DEMO")], lambda: [])
    first = merge.fetch_all(use_cache=True, ttl_seconds=120)
    second = merge.fetch_all(use_cache=True, ttl_seconds=120)
    assert calls == {"nse": 1, "cg": 1} and first == second
    assert (config.LIVE_CACHE / "merged.json").exists()


def test_use_cache_false_forces_refresh(monkeypatch):
    calls = _patch_sources(monkeypatch, lambda: [ipo("Demo Ltd")], lambda: [])
    merge.fetch_all(use_cache=True)
    merge.fetch_all(use_cache=False)
    assert calls == {"nse": 2, "cg": 2}


def test_expired_cache_is_refetched(monkeypatch):
    calls = _patch_sources(monkeypatch, lambda: [ipo("Demo Ltd")], lambda: [])
    merge.fetch_all(use_cache=True)
    merge.fetch_all(use_cache=True, ttl_seconds=0)
    assert calls["nse"] == 2


def test_corrupt_cache_is_ignored(monkeypatch):
    calls = _patch_sources(monkeypatch, lambda: [ipo("Demo Ltd")], lambda: [])
    config.LIVE_CACHE.mkdir(parents=True)
    (config.LIVE_CACHE / "merged.json").write_text("{not json")
    assert merge.fetch_all(use_cache=True)
    assert calls["nse"] == 1


def test_legacy_unversioned_and_old_version_caches_are_invalidated(monkeypatch):
    import json

    calls = _patch_sources(monkeypatch, lambda: [ipo("Demo Ltd")], lambda: [])
    config.LIVE_CACHE.mkdir(parents=True)
    legacy_payload = [{"ipo_id": "stale", "company": "Old Co", "gmp": {"gmp": {"value": 99}}, "gmp_history": []}]
    (config.LIVE_CACHE / "merged.json").write_text(json.dumps(legacy_payload), encoding="utf-8")
    out1 = merge.fetch_all(use_cache=True, ttl_seconds=120)
    assert calls["nse"] == 1 and out1[0].company == "Demo Ltd"

    v1_payload = {"schema_version": 1, "ipos": legacy_payload}
    (config.LIVE_CACHE / "merged.json").write_text(json.dumps(v1_payload), encoding="utf-8")
    out2 = merge.fetch_all(use_cache=True, ttl_seconds=120)
    assert calls["nse"] == 2 and out2[0].company == "Demo Ltd"


def test_both_exchange_and_chittorgarh_failing_raises(monkeypatch):
    def fail():
        raise SourceError("boom")
    _patch_sources(monkeypatch, fail, fail)
    with pytest.raises(SourceError, match="no IPO data"):
        merge.fetch_all(use_cache=False)


def test_one_source_failing_still_returns_and_is_not_cached(monkeypatch):
    def fail():
        raise SourceError("HTTP 500")
    _patch_sources(monkeypatch, fail, lambda: [ipo("Demo Ltd", source="chittorgarh")])
    rows = merge.fetch_all(use_cache=True)
    assert rows and "nse unavailable: HTTP 500" in rows[0].warnings
    assert not (config.LIVE_CACHE / "merged.json").exists()


# ---- JSON cache round trip ------------------------------------------------------------------------
def test_json_round_trip_is_lossless_for_a_fully_populated_record():
    import json

    issue = LiveIPO(
        ipo_id="demo", market="IN_SME", company="Demo Ltd", symbol="DEMO", status="open",
        open_date=date(2026, 10, 13), close_date=date(2026, 10, 15), allotment_date=None,
        listing_date=date(2026, 10, 21), price_low=100.0, price_high=110.0, lot_size=1200,
        issue_size_m=42.5, fresh_issue_pct=100.0,
        sub={"sub_total": sub(2.5, "nse", NOW, "updateTime x"), "sub_qib": sub(0.0, "chittorgarh", None)},
        sub_by_day={1: {"sub_total": 0.4}, 3: {"sub_total": 2.5, "sub_qib": 1.1}},
        listing={"open": 120.0}, warnings=["w1"], sources=["nse", "chittorgarh"],
    )
    text = merge.to_json([issue])
    raw = json.loads(text)
    assert raw["schema_version"] == merge.CACHE_SCHEMA_VERSION
    back = merge.from_json(text)
    assert back == [issue]
    assert isinstance(back[0].sub_by_day[1], dict) and 1 in back[0].sub_by_day  # int keys restored


def test_from_json_ignores_legacy_gmp_fields_on_import():
    import json

    payload = {
        "schema_version": merge.CACHE_SCHEMA_VERSION,
        "ipos": [{
            "ipo_id": "demo", "market": "IN_MAIN", "company": "Demo Ltd",
            "gmp": {"gmp": {"value": 55.0, "source": "gmp", "fetched_at": None, "note": ""}},
            "gmp_history": [[NOW.isoformat(), 55.0, "a"]],
            "sub": {}, "sub_by_day": {}, "listing": {}, "warnings": [], "sources": ["nse"],
        }],
    }
    back = merge.from_json(json.dumps(payload))
    assert len(back) == 1 and back[0].ipo_id == "demo"
    assert not hasattr(back[0], "gmp") and not hasattr(back[0], "gmp_history")


def test_market_and_day_wise_snapshot_come_from_chittorgarh_when_nse_lacks_them():
    nse_rows = [ipo("Demo Ltd", market="")]
    cg_rows = [ipo("Demo Ltd", source="chittorgarh", market="IN_SME", sub_by_day={1: {"sub_total": 0.5}})]
    rec = merge.merge_sources(nse_rows, cg_rows, failures={}, today=TODAY, now=NOW)[0]
    assert rec.market == "IN_SME" and rec.sub_by_day == {1: {"sub_total": 0.5}}
    assert "market unknown" not in " ".join(rec.warnings)


def test_missing_subscription_values_are_skipped_not_compared():
    nse_rows = [ipo("Demo Ltd", sub={"sub_nii": sub(None)})]
    cg_rows = [ipo("Demo Ltd", source="chittorgarh", sub={"sub_nii": sub(3.0, "chittorgarh")})]
    rec = merge.merge_sources(nse_rows, cg_rows, failures={}, today=TODAY, now=NOW)[0]
    assert rec.sub["sub_nii"].value is None and rec.warnings == []


def test_same_company_twice_in_the_exchange_feed_is_one_record():
    rows = [ipo("Demo Ltd", symbol="DEMO", sub={"sub_total": sub(2.0)}),
            ipo("Demo Ltd", symbol="DEMO", sub={"sub_total": sub(2.0)})]
    assert len(merge.merge_sources(rows, [], failures={}, today=TODAY, now=NOW)) == 1


# ---- subscription warnings: one per IPO, named categories, sampling rule ------------------------------
def _rec_pair(nse_subs, cg_subs, *, status_open=False, nse_at=None, cg_at=None):
    """An NSE record with NSE subs and a Chittorgarh row with its own subs, sampled at the given times."""
    nse_rows = [ipo("Demo Ltd", open_date=date(2026, 10, 13), close_date=date(2026, 10, 19),
                    sub={k: sub(v, "nse", nse_at or NOW) for k, v in nse_subs.items()})]
    cg_rows = [ipo("Demo Ltd", source="chittorgarh", open_date=date(2026, 10, 13), close_date=date(2026, 10, 19),
                   sub={k: sub(v, "chittorgarh", cg_at or NOW) for k, v in cg_subs.items()})]
    today = date(2026, 10, 15) if status_open else date(2026, 10, 25)
    return merge.merge_sources(nse_rows, cg_rows, failures={}, today=today, now=NOW)[0]


def test_one_warning_per_ipo_names_at_most_three_categories_and_counts_the_rest():
    nse_subs = {"sub_qib": 1.0, "sub_nii": 2.0, "sub_bnii": 3.0, "sub_snii": 4.0, "sub_retail": 1.2, "sub_total": 9.0}
    cg_subs = {"sub_qib": 2.0, "sub_nii": 4.0, "sub_bnii": 6.0, "sub_snii": 8.0, "sub_retail": 1.9, "sub_total": 18.0}
    rec = _rec_pair(nse_subs, cg_subs)
    subs = [w for w in rec.warnings if w.startswith("subscription")]
    assert len(subs) == 1
    # named in schema order (SUB_COLS): QIB, NII, sNII; the other three are counted
    assert subs[0] == ("subscription sources differ: QIB 1x (nse) vs 2x (chittorgarh), "
                       "NII 2x (nse) vs 4x (chittorgarh), sNII 4x (nse) vs 8x (chittorgarh) and 3 more categories")


def test_small_absolute_differences_are_not_reported_even_when_relatively_large():
    rec = _rec_pair({"sub_qib": 0.01}, {"sub_qib": 0.04})  # 300% relative, but only 0.03x
    assert not any(w.startswith("subscription") for w in rec.warnings)


def test_mismatch_sampled_apart_while_the_issue_is_open_is_suppressed():
    rec = _rec_pair({"sub_retail": 1.2}, {"sub_retail": 1.9},
                    status_open=True, nse_at=NOW, cg_at=NOW + timedelta(minutes=30))
    assert not any(w.startswith("subscription") for w in rec.warnings)


def test_same_moment_mismatch_while_open_is_kept():
    rec = _rec_pair({"sub_retail": 1.2}, {"sub_retail": 1.9},
                    status_open=True, nse_at=NOW, cg_at=NOW + timedelta(minutes=4))
    assert any(w == "subscription sources differ: retail 1.2x (nse) vs 1.9x (chittorgarh)" for w in rec.warnings)


def test_mismatch_after_close_is_kept_even_if_sampled_apart():
    rec = _rec_pair({"sub_retail": 1.2}, {"sub_retail": 1.9},
                    status_open=False, nse_at=NOW, cg_at=NOW + timedelta(hours=3))
    assert any(w.startswith("subscription sources differ: retail") for w in rec.warnings)


def test_issue_price_comes_from_chittorgarh_when_nse_has_none_and_warns_on_disagreement():
    nse_rows = [ipo("Demo Ltd")]
    cg_rows = [ipo("Demo Ltd", source="chittorgarh", issue_price=271.0, price_high=271.0)]
    rec = merge.merge_sources(nse_rows, cg_rows, failures={}, today=TODAY, now=NOW)[0]
    assert rec.issue_price == 271.0 and rec.warnings == []
    nse_rows = [ipo("Demo Ltd", issue_price=270.0)]
    rec = merge.merge_sources(nse_rows, cg_rows, failures={}, today=TODAY, now=NOW)[0]
    assert rec.issue_price == 270.0 and any("issue_price disagree" in w for w in rec.warnings)


# ---- snapshot coverage integrity on provider outages ------------------------------------------------
def test_total_failure_records_both_provider_failures_and_preserves_cache_and_cause(monkeypatch):
    from ipo_radar.live import snapshots

    # Seed valid cached data first.
    _patch_sources(monkeypatch, lambda: [ipo("Cached Co", symbol="CACHED")], lambda: [])
    cached = merge.fetch_all(use_cache=True, ttl_seconds=120)
    assert len(cached) == 1
    cache_file = config.LIVE_CACHE / "merged.json"
    cached_bytes = cache_file.read_bytes()

    nse_err = SourceError("NSE 503 outage")
    cg_err = SourceError("Chittorgarh timeout")

    def fail_nse():
        raise nse_err

    def fail_cg():
        raise cg_err

    _patch_sources(monkeypatch, fail_nse, fail_cg)

    with pytest.raises(SourceError, match="no IPO data: nse: NSE 503 outage; chittorgarh: Chittorgarh timeout") as exc_info:
        merge.fetch_all(use_cache=False)
    assert exc_info.value.__cause__ in (nse_err, cg_err)
    assert cache_file.read_bytes() == cached_bytes  # valid cached data not destroyed

    cov = snapshots.read_coverage()
    failed_sources = {r["source"]: r["reason"] for r in cov if r["status"] == "failed"}
    assert failed_sources == {"nse": "NSE 503 outage", "chittorgarh": "Chittorgarh timeout"}


def test_repeated_failures_partial_failure_and_recovery_record_coverage(monkeypatch):
    from ipo_radar.live import snapshots

    def fail_nse():
        raise SourceError("NSE down")

    def fail_cg():
        raise SourceError("CG down")

    _patch_sources(monkeypatch, fail_nse, fail_cg)
    for _ in range(2):
        with pytest.raises(SourceError, match="no IPO data"):
            merge.fetch_all(use_cache=False)

    cov_after_two = snapshots.read_coverage()
    assert len([r for r in cov_after_two if r["status"] == "failed"]) == 4  # 2 providers x 2 runs
    assert len({r["fetch_id"] for r in cov_after_two}) == 2

    # Partial failure: NSE still fails, Chittorgarh recovers -> records NSE failure + issue coverage
    _patch_sources(
        monkeypatch,
        fail_nse,
        lambda: [ipo("Recover Co", source="chittorgarh", open_date=TODAY, close_date=TODAY, sub={"sub_total": sub(1.5, "chittorgarh")})],
    )
    partial = merge.fetch_all(use_cache=False)
    assert len(partial) == 1 and "nse unavailable: NSE down" in partial[0].warnings

    # Full recovery: both succeed -> records captured coverage and refreshes cache
    _patch_sources(
        monkeypatch,
        lambda: [ipo("Recover Co", source="nse", open_date=TODAY, close_date=TODAY, sub={"sub_total": sub(2.0, "nse")})],
        lambda: [ipo("Recover Co", source="chittorgarh", open_date=TODAY, close_date=TODAY, sub={"sub_total": sub(2.0, "chittorgarh")})],
    )
    recovered = merge.fetch_all(use_cache=False)
    assert len(recovered) == 1 and recovered[0].warnings == []
    assert (config.LIVE_CACHE / "merged.json").exists()

    cov_final = snapshots.read_coverage()
    assert len([r for r in cov_final if r["status"] == "failed"]) == 5  # 4 total + 1 partial
    assert any(r["ipo_id"] == company_key("Recover Co") and r["status"] == "captured" for r in cov_final)


def test_coverage_recording_failure_cannot_hide_original_provider_error(monkeypatch):
    from ipo_radar.live import snapshots

    def fail_nse():
        raise SourceError("primary NSE failure")

    def fail_cg():
        raise SourceError("primary CG failure")

    def broken_cov(*args, **kwargs):
        raise RuntimeError("sqlite disk full")

    _patch_sources(monkeypatch, fail_nse, fail_cg)
    monkeypatch.setattr(snapshots, "record_fetch_coverage", broken_cov)

    with pytest.raises(SourceError, match="no IPO data: nse: primary NSE failure; chittorgarh: primary CG failure") as exc_info:
        merge.fetch_all(use_cache=False)
    notes = getattr(exc_info.value, "__notes__", [])
    assert any("coverage recording failed" in n for n in notes)
