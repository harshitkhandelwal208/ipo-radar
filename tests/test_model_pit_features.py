"""Task 06 regression tests: cutoffs, registry, leakage prevention, replay parity, and segment isolation."""
from __future__ import annotations

import dataclasses
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from ipo_radar.live import snapshots
from ipo_radar.model import ModelNotTrained
from ipo_radar.model import cutoffs, feature_report, features as F, predict as P, registry, walkforward as W
from ipo_radar.model.bundle import Bundle, StageModels
from ipo_radar.schema import ALL_COLS, LiveIPO, Sourced
from lifecycle_fixture import (
    lifecycle_context,
    lifecycle_history_row,
    lifecycle_live_ipo,
    lifecycle_sequence,
    load_lifecycle,
)
from model_synth import make_indices, make_ipos


# ---- 1. Prediction Cutoff Engine -------------------------------------------------------------------
def test_cutoff_engine_handles_holidays_extended_shortened_coincident_and_unknown():
    # Normal 3-day Tue-Thu schedule (2026-11-10..12), listing Tue 2026-11-17
    normal = cutoffs.compute_issue_cutoffs(date(2026, 11, 10), date(2026, 11, 12), date(2026, 11, 17))
    assert normal["pre_open"].cutoff_ist == datetime(2026, 11, 10, 9, 45, tzinfo=cutoffs.IST)
    assert normal["pre_open"].cutoff_utc == datetime(2026, 11, 10, 4, 15, tzinfo=cutoffs.UTC)
    assert normal["day1"].session_date_ist == date(2026, 11, 10)
    assert normal["day2"].session_date_ist == date(2026, 11, 11)
    assert normal["close"].session_date_ist == date(2026, 11, 12)
    assert normal["close"].elapsed_sessions_since_prev == 1.0
    assert normal["pre_listing"].cutoff_ist == datetime(2026, 11, 17, 9, 0, tzinfo=cutoffs.IST)
    assert all(pt.available and not pt.coincident_with for pt in normal.values())

    # Holiday on Wed 2026-11-11 pushes Day 2 to Thu 2026-11-12 and Day 3 (close) to Fri 2026-11-13
    hol = cutoffs.compute_issue_cutoffs(
        date(2026, 11, 10), date(2026, 11, 13), date(2026, 11, 18), holidays=[date(2026, 11, 11)]
    )
    assert hol["day1"].session_date_ist == date(2026, 11, 10)
    assert hol["day2"].session_date_ist == date(2026, 11, 12)
    assert hol["close"].session_date_ist == date(2026, 11, 13)
    assert hol["close"].provenance == "holiday_adjusted"
    assert hol["close"].bidding_days == 3

    # Extended 5-day bidding (Mon-Fri): elapsed_sessions_since_prev at close = 3.0
    ext = cutoffs.compute_issue_cutoffs(date(2026, 11, 9), date(2026, 11, 13), date(2026, 11, 18))
    assert ext["close"].bidding_days == 5
    assert ext["close"].elapsed_sessions_since_prev == 3.0

    # Shortened 2-day bidding: day2 and close are coincident on 2026-11-10
    short2 = cutoffs.compute_issue_cutoffs(date(2026, 11, 9), date(2026, 11, 10), date(2026, 11, 13))
    assert short2["day2"].available and "close" in short2["day2"].coincident_with
    assert "day2" in short2["close"].coincident_with
    assert short2["close"].elapsed_sessions_since_prev is None

    # Shortened 1-day bidding: day2 skipped, day1 and close coincident
    short1 = cutoffs.compute_issue_cutoffs(date(2026, 11, 9), date(2026, 11, 9), date(2026, 11, 12))
    assert short1["day2"].skipped and not short1["day2"].available
    assert short1["day2"].skip_reason == "shortened_issue_closed_on_day1"
    assert "close" in short1["day1"].coincident_with

    # Unknown schedule provenance
    unk = cutoffs.compute_issue_cutoffs(None, None, date(2026, 11, 16), timestamp_provenance="legacy_unknown")
    assert unk["pre_open"].skipped and unk["pre_open"].provenance == "legacy_unknown"
    assert unk["day1"].skipped and unk["day2"].skipped and unk["close"].skipped
    assert unk["pre_listing"].available and unk["pre_listing"].provenance == "legacy_unknown"

    # Coincident close and pre_listing
    coinc = cutoffs.compute_issue_cutoffs(date(2026, 11, 9), date(2026, 11, 11), date(2026, 11, 11))
    assert "pre_listing" in coinc["close"].coincident_with
    assert "close" in coinc["pre_listing"].coincident_with


# ---- 2. Future subscription, target, market, and late revision leakage ----------------------------
def test_changing_future_subscription_totals_cannot_change_earlier_features():
    base = make_ipos(n_per_year=30, years=range(2021, 2024), seed=12)
    vocab = F.fit_vocab(base)
    target_idx = len(base) // 2
    target_open = base.loc[target_idx, "open_date"]
    future_mask = (base.index == target_idx)
    if pd.notna(target_open):
        future_mask = future_mask | (base["listing_date"] >= target_open)

    mutated = base.copy()
    for col in ("sub_qib", "sub_nii", "sub_snii", "sub_bnii", "sub_retail", "sub_employee", "sub_shareholder",
                "sub_total", "sub_qib_d2", "sub_nii_d2", "sub_retail_d2", "sub_total_d2", "sub_total_d3",
                "issue_price", "idx_ret_issue_window"):
        mutated.loc[future_mask, col] = mutated.loc[future_mask, col].fillna(1.0) * 100.0 + 50.0

    exp_a = F.asof_expand(base, history=base)
    exp_b = F.asof_expand(mutated, history=mutated)
    for stage in ("pre_open", "day1"):
        xa = F.design(exp_a[exp_a["as_of"] == stage].iloc[[target_idx]], stage, vocab)
        xb = F.design(exp_b[exp_b["as_of"] == stage].iloc[[target_idx]], stage, vocab)
        pd.testing.assert_frame_equal(xa, xb)

    # Also verify day2 is invariant to close-only changes on the target IPO and future IPOs
    mut_close = base.copy()
    for col in ("sub_qib", "sub_nii", "sub_retail", "sub_total", "issue_price", "idx_ret_issue_window"):
        mut_close.loc[future_mask, col] = mut_close.loc[future_mask, col].fillna(1.0) * 50.0 + 25.0
    exp_c = F.asof_expand(mut_close, history=mut_close)
    xa2 = F.design(exp_a[exp_a["as_of"] == "day2"].iloc[[target_idx]], "day2", vocab)
    xc2 = F.design(exp_c[exp_c["as_of"] == "day2"].iloc[[target_idx]], "day2", vocab)
    pd.testing.assert_frame_equal(xa2, xc2)


def test_changing_listing_outcomes_cannot_change_that_ipos_prediction_features():
    df = make_ipos(n_per_year=40, years=range(2020, 2024), seed=7)
    idx = make_indices("2019-01-01", "2024-12-31", seed=3)
    vocab = F.fit_vocab(df)
    target_idx = len(df) // 2
    target_id = df.loc[target_idx, "ipo_id"]
    target_open = df.loc[target_idx, "open_date"]
    target_list = df.loc[target_idx, "listing_date"]

    mutated = df.copy()
    # Mutate target IPO's own outcome AND all later IPO outcomes
    self_or_later = (mutated["ipo_id"] == target_id) | (mutated["listing_date"] >= target_list)
    if pd.notna(target_open):
        self_or_later = self_or_later | (mutated["listing_date"] >= target_open)
    mutated.loc[self_or_later, "list_open_gain_pct"] = -88.0
    mutated.loc[self_or_later, "list_close_gain_pct"] = 999.0

    for stage in F.CUTOFF_STAGES:
        row_a = F.build_features(df.iloc[[target_idx]], stage, vocab, history=df, indices=idx)
        row_b = F.build_features(mutated.iloc[[target_idx]], stage, vocab, history=mutated, indices=idx)
        pd.testing.assert_frame_equal(row_a, row_b)


def test_future_market_data_cannot_alter_historical_features():
    df = make_ipos(n_per_year=20, years=(2022, 2023), seed=4)
    df = df[df["open_date"].notna()].head(10).reset_index(drop=True)
    idx = make_indices("2021-01-01", "2024-01-31", seed=5)
    vocab = F.fit_vocab(df)

    cutoff_day = pd.Timestamp(df["open_date"].max())
    mutated_idx = idx.copy()
    mutated_idx.loc[mutated_idx["date"] >= cutoff_day, "close"] *= 5.0

    # Filter to rows opening on or before cutoff_day (strictly before future mutation)
    target = df[df["open_date"] <= cutoff_day].copy()
    for stage in ("pre_open", "day1", "day2"):
        xa = F.build_features(target, stage, vocab, indices=idx)
        xb = F.build_features(target, stage, vocab, indices=mutated_idx)
        pd.testing.assert_frame_equal(xa, xb)


def test_late_revisions_cannot_contaminate_earlier_snapshots(tmp_path: Path):
    db = tmp_path / "state.sqlite"
    issue = load_lifecycle()["issue"]
    od = date.fromisoformat(issue["open_date"])
    cd = date.fromisoformat(issue["close_date"])
    ld = date.fromisoformat(issue["listing_date"])
    vocab = F.Vocab(sectors=("Industrial Machinery",), exchanges=("NSE",))

    t_d1_eod = datetime(2026, 11, 9, 12, 0, tzinfo=timezone.utc)   # 17:30 IST Day 1
    t_d2_eod = datetime(2026, 11, 10, 12, 0, tzinfo=timezone.utc)  # 17:30 IST Day 2
    t_late_corr = datetime(2026, 11, 11, 6, 0, tzinfo=timezone.utc)  # Day 3 morning correction for Day 1

    def _live_at(vals: dict[str, float], ts: datetime) -> LiveIPO:
        return LiveIPO(
            ipo_id=issue["ipo_id"], market=issue["market"], company=issue["company"], symbol=issue["symbol"],
            exchange="NSE", status="open", open_date=od, close_date=cd, listing_date=ld,
            price_low=issue["price_low"], price_high=issue["price_high"], lot_size=issue["lot_size"],
            issue_size_m=issue["issue_size_m"], fresh_issue_pct=issue["fresh_issue_pct"],
            sub={k: Sourced(v, "nse", ts, source_timestamp=ts) for k, v in vals.items()},
            sources=["nse"],
        )

    snapshots.record([_live_at({"sub_qib": 0.5, "sub_retail": 1.0, "sub_total": 0.8}, t_d1_eod)],
                     day=date(2026, 11, 9), taken_at=t_d1_eod, fetch_id="f1", db_path=db)
    snapshots.record([_live_at({"sub_qib": 2.0, "sub_retail": 3.0, "sub_total": 2.5}, t_d2_eod)],
                     day=date(2026, 11, 10), taken_at=t_d2_eod, fetch_id="f2", db_path=db)

    events_before = snapshots.read_events(ipo_ids=[issue["ipo_id"]], db_path=db)
    d1_before, _ = F.replay_to_row(
        ipo_id=issue["ipo_id"], market=issue["market"], company=issue["company"],
        events=events_before, stage="day1", vocab=vocab, as_of_utc=t_d1_eod,
        open_date=od, close_date=cd, listing_date=ld,
        price_low=issue["price_low"], price_high=issue["price_high"],
        lot_size=issue["lot_size"], issue_size_m=issue["issue_size_m"], fresh_issue_pct=issue["fresh_issue_pct"],
    )
    d2_before, _ = F.replay_to_row(
        ipo_id=issue["ipo_id"], market=issue["market"], company=issue["company"],
        events=events_before, stage="day2", vocab=vocab, as_of_utc=t_d2_eod,
        open_date=od, close_date=cd, listing_date=ld,
        price_low=issue["price_low"], price_high=issue["price_high"],
        lot_size=issue["lot_size"], issue_size_m=issue["issue_size_m"], fresh_issue_pct=issue["fresh_issue_pct"],
    )

    # Inject a late correction targeting Day 1 (session_date_ist = 2026-11-09) but observed on Day 3
    snapshots.record(
        [_live_at({"sub_qib": 99.0, "sub_retail": 99.0, "sub_total": 99.0}, t_late_corr)],
        day=date(2026, 11, 9), taken_at=t_late_corr, fetch_id="f3-corr", revision_id="corr-1",
        event_kind="late_arrival", source_times={(issue["ipo_id"], "sub_total"): t_d1_eod}, db_path=db,
    )
    events_after = snapshots.read_events(ipo_ids=[issue["ipo_id"]], db_path=db)
    d1_after, q1 = F.replay_to_row(
        ipo_id=issue["ipo_id"], market=issue["market"], company=issue["company"],
        events=events_after, stage="day1", vocab=vocab, as_of_utc=t_d1_eod,
        open_date=od, close_date=cd, listing_date=ld,
        price_low=issue["price_low"], price_high=issue["price_high"],
        lot_size=issue["lot_size"], issue_size_m=issue["issue_size_m"], fresh_issue_pct=issue["fresh_issue_pct"],
    )
    d2_after, q2 = F.replay_to_row(
        ipo_id=issue["ipo_id"], market=issue["market"], company=issue["company"],
        events=events_after, stage="day2", vocab=vocab, as_of_utc=t_d2_eod,
        open_date=od, close_date=cd, listing_date=ld,
        price_low=issue["price_low"], price_high=issue["price_high"],
        lot_size=issue["lot_size"], issue_size_m=issue["issue_size_m"], fresh_issue_pct=issue["fresh_issue_pct"],
    )
    pd.testing.assert_frame_equal(d1_before, d1_after)
    pd.testing.assert_frame_equal(d2_before, d2_after)
    assert q1.future_or_late_excluded > 0 and q2.future_or_late_excluded > 0


# ---- 3. Zero vs unknown & deferred feature blocking -----------------------------------------------
def test_unknown_readings_remain_distinguishable_from_zero():
    vocab = F.Vocab(sectors=("Industrial Machinery",), exchanges=("NSE",))
    live = lifecycle_live_ipo("day1_eod", include_missing_sourced=True)
    # In day1_eod: sub_qib is 0.0 (true zero), sub_employee is None (missing)
    row = F.live_to_row(live, "day1", vocab, context=lifecycle_context("pre_open"))
    assert row["log_sub_qib_d1"].iloc[0] == pytest.approx(0.0)
    assert row["missing_sub_qib_d1_flag"].iloc[0] == 0.0
    assert np.isnan(row["ratio_retail_qib_d1"].iloc[0])  # never divide by 0
    assert row["qib_vs_total_d1"].iloc[0] == pytest.approx(-np.log1p(0.48))

    # Close stage with true 0.0 vs missing sub_employee
    live_zero = dataclasses.replace(
        lifecycle_live_ipo("close"),
        sub={
            "sub_qib": Sourced(0.0, "nse"),
            "sub_retail": Sourced(1.5, "nse"),
            "sub_total": Sourced(0.8, "nse"),
        },
    )
    row_c = F.live_to_row(live_zero, "close", vocab, context=lifecycle_context("close"))
    assert row_c["log_sub_qib"].iloc[0] == pytest.approx(0.0)
    assert row_c["missing_sub_qib_flag"].iloc[0] == 0.0
    assert np.isnan(row_c["log_sub_employee"].iloc[0])
    assert np.isnan(row_c["log_sub_nii"].iloc[0])
    assert row_c["missing_sub_nii_flag"].iloc[0] == 1.0


def test_unsupported_deferred_features_remain_unavailable():
    deferred = {s.name for s in registry.deferred_features()}
    assert {
        "pe_issue", "roe", "roce", "debt_equity", "revenue_growth_pct", "pat_margin_pct",
        "is_loss_making", "anchor_pct", "n_underwriters", "log_mcap_issue_usd_m",
        "intraday_velocity_total", "intraday_velocity_qib", "sector_ret_20d",
        "final_price_vs_band_pct", "source_age_hours", "is_stale_data_flag",
    } <= deferred

    for stage in F.STAGES:
        active = set(F.stage_features(stage))
        assert active.isdisjoint(deferred)
        for bad in deferred:
            with pytest.raises(registry.FeatureEligibilityError):
                registry.validate_stage_eligibility(stage, [bad])
    # Also ensure future-stage feature cannot pass earlier stage gate
    with pytest.raises(registry.FeatureEligibilityError, match="future-stage leakage"):
        registry.validate_stage_eligibility("pre_open", ["log_sub_total"])
    with pytest.raises(registry.FeatureEligibilityError, match="future-stage leakage"):
        registry.validate_stage_eligibility("day1", ["log_sub_total_d2"])


# ---- 4. Historical replay vs live inference vs training parity ------------------------------------
def test_historical_replay_matches_live_inference_and_training(tmp_path: Path):
    db = tmp_path / "state.sqlite"
    data = load_lifecycle()
    issue = data["issue"]
    od = date.fromisoformat(issue["open_date"])
    cd = date.fromisoformat(issue["close_date"])
    ld = date.fromisoformat(issue["listing_date"])
    vocab = F.Vocab(sectors=(issue["sector"],), exchanges=(issue["exchange"],))

    for ev, live_snap in lifecycle_sequence():
        if not ev.get("record_snapshot"):
            continue
        obs = datetime.fromisoformat(ev["observed_at_utc"]).astimezone(timezone.utc)
        snapshots.record([live_snap], day=date.fromisoformat(ev["today"]), taken_at=obs, fetch_id=ev["event_id"], db_path=db)

    all_events = snapshots.read_events(ipo_ids=[issue["ipo_id"]], db_path=db)
    idx_df = make_indices("2026-01-01", "2026-11-30", seed=21)
    hist_row = lifecycle_history_row()
    # Live feeds do not carry sector, so compare on live-equivalent historical row (sector=None).
    hist_live_equiv = hist_row.copy()
    hist_live_equiv["sector"] = None
    expanded = F.asof_expand(hist_live_equiv, indices=idx_df)

    phase_checks = [
        ("announcement", "pre_open", "pre_open"),
        ("day1_eod", "day1", "pre_open"),
        ("day2_eod", "day2", "pre_open"),
        ("close", "close", "close"),
    ]
    for phase, stage, ctx_stage in phase_checks:
        ev = next(e for e in data["events"] if e["phase"] == phase)
        as_of_utc = datetime.fromisoformat(ev["observed_at_utc"]).astimezone(timezone.utc)
        ctx = lifecycle_context(ctx_stage)

        live_obj = dataclasses.replace(lifecycle_live_ipo(phase), exchange=issue["exchange"])
        live_vec = F.live_to_row(live_obj, stage, vocab, context=ctx, indices=idx_df)
        replay_vec, _ = F.replay_to_row(
            ipo_id=issue["ipo_id"], market=issue["market"], company=issue["company"],
            symbol=issue["symbol"], exchange=issue["exchange"],
            events=all_events, stage=stage, vocab=vocab, as_of_utc=as_of_utc, context=ctx,
            indices=idx_df,
            open_date=od, close_date=cd, listing_date=ld,
            price_low=issue["price_low"], price_high=issue["price_high"],
            lot_size=issue["lot_size"], issue_size_m=issue["issue_size_m"], fresh_issue_pct=issue["fresh_issue_pct"],
        )
        train_vec = F.design(expanded[expanded["as_of"] == stage], stage, vocab)

        pd.testing.assert_frame_equal(live_vec.reset_index(drop=True), replay_vec.reset_index(drop=True))
        # Compare all columns except timestamp_reliability (0.4 schedule-only historical vs 0.7 observed_only live)
        cols_shared = [c for c in train_vec.columns if c != "timestamp_reliability"]
        pd.testing.assert_frame_equal(
            train_vec[cols_shared].reset_index(drop=True),
            replay_vec[cols_shared].reset_index(drop=True),
        )


# ---- 5. SME / Mainboard isolation, duplicate guard, vocab isolation, schema rejection -------------
def test_sme_and_mainboard_histories_remain_isolated():
    base = make_ipos(n_per_year=40, years=(2021, 2022, 2023), seed=19)
    vocab = F.fit_vocab(base)

    # Pick an IN_MAIN row in 2023 and mutate all IN_SME historical returns/subscriptions
    target_main = base[(base["market"] == "IN_MAIN") & (base["listing_date"].dt.year == 2023)].iloc[[0]]
    target_sme = base[(base["market"] == "IN_SME") & (base["listing_date"].dt.year == 2023)].iloc[[0]]

    sme_mutated = base.copy()
    sme_mutated.loc[sme_mutated["market"] == "IN_SME", "list_open_gain_pct"] = -95.0
    sme_mutated.loc[sme_mutated["market"] == "IN_SME", "sub_total"] = 999.0

    main_mutated = base.copy()
    main_mutated.loc[main_mutated["market"] == "IN_MAIN", "list_open_gain_pct"] = 450.0
    main_mutated.loc[main_mutated["market"] == "IN_MAIN", "sub_total"] = 999.0

    pd.testing.assert_frame_equal(
        F.design(target_main, "pre_open", vocab, history=base),
        F.design(target_main, "pre_open", vocab, history=sme_mutated),
    )
    pd.testing.assert_frame_equal(
        F.design(target_sme, "pre_open", vocab, history=base),
        F.design(target_sme, "pre_open", vocab, history=main_mutated),
    )


def test_duplicate_ipo_ids_cannot_leak_across_folds_or_double_count_regime():
    tr = pd.DataFrame({"ipo_id": ["IN_MAIN:20220101:ACME"], "market": ["IN_MAIN"]})
    te = pd.DataFrame({
        "ipo_id": ["IN_MAIN:20220101:ACME#2", "IN_MAIN:20230101:OTHER"],
        "market": ["IN_MAIN", "IN_MAIN"],
    })
    filtered = W.filter_duplicate_fold_rows(tr, te)
    assert list(filtered["ipo_id"]) == ["IN_MAIN:20230101:OTHER"]

    # Historical regime deduplicates canonical IDs so '#2' does not double-count.
    rows = []
    for k in range(5):
        rows.append({
            "ipo_id": f"IN_MAIN:2023010{k+1}:CO{k}",
            "market": "IN_MAIN",
            "open_date": pd.Timestamp(f"2023-01-0{k+1}"),
            "close_date": pd.Timestamp(f"2023-01-0{k+3}"),
            "listing_date": pd.Timestamp(f"2023-01-0{k+5}") if k < 4 else pd.Timestamp("2023-01-09"),
            "list_open_gain_pct": 10.0 * (k + 1),
            "sub_total": 5.0,
        })
    # Add duplicate #2 of CO0 with huge outlier gain
    dup = dict(rows[0], ipo_id="IN_MAIN:20230101:CO0#2", list_open_gain_pct=999.0)
    hist_clean = pd.DataFrame(rows)
    hist_dup = pd.DataFrame([*rows, dup])
    target = pd.DataFrame([{
        "ipo_id": "IN_MAIN:20230201:TARGET",
        "market": "IN_MAIN",
        "open_date": pd.Timestamp("2023-02-01"),
        "close_date": pd.Timestamp("2023-02-03"),
        "listing_date": pd.Timestamp("2023-02-08"),
    }])
    r_clean = F.compute_historical_regime(target, hist_clean, "pre_open")
    r_dup = F.compute_historical_regime(target, hist_dup, "pre_open")
    pd.testing.assert_frame_equal(r_clean, r_dup)


def test_incompatible_feature_schema_version_bundle_is_rejected(tmp_path: Path):
    st = StageModels(
        stage="pre_open",
        features=F.stage_features("pre_open"),
        q10=None, q50=None, q90=None, close_q50=None, clf=None, iso=None,  # type: ignore[arg-type]
        n_open=100, n_close=0, n_by_market={"IN_MAIN": 100}, core={}, ranges={}, conf={},
    )
    bad = Bundle(
        version="old-schema", trained_at="now", n_rows=100, stages={"pre_open": st},
        vocab=F.Vocab(sectors=(), exchanges=()), seed=7, feature_schema_version="2025.01-v1",
    )
    joblib.dump(bad, tmp_path / "bundle.joblib")
    with pytest.raises(ModelNotTrained, match="incompatible feature schema version"):
        P.load_model(tmp_path)


def test_tune_fold_matrices_fit_vocab_only_on_training_fold():
    from ipo_radar.model import tune

    df = make_ipos(n_per_year=60, years=(2020, 2021, 2022), seed=8)
    raw = F.asof_expand(df, history=df)
    rows = raw[raw["as_of"] == "pre_open"].reset_index(drop=True)
    folds = [(np.arange(0, 100), np.arange(100, len(rows)))]
    mut = rows.copy()
    mut.loc[100:, "sector"] = "FutureOnlySectorXYZ"
    fd_a = tune._fold_matrices(pd.DataFrame(index=rows.index), rows, folds)
    fd_b = tune._fold_matrices(pd.DataFrame(index=mut.index), mut, folds)
    assert list(fd_a[0][0]["sector"].cat.categories) == list(fd_b[0][0]["sector"].cat.categories)
    assert "FutureOnlySectorXYZ" not in list(fd_b[0][0]["sector"].cat.categories)


def test_feature_report_generates_without_claims(tmp_path: Path):
    df = make_ipos(n_per_year=30, years=(2021, 2022), seed=15)
    idx = make_indices("2020-06-01", "2023-03-01", seed=15)
    out = tmp_path / "FEATURE_REPORT.md"
    path, summary = feature_report.generate_feature_report(df=df, indices=idx, out_path=out)
    text = path.read_text(encoding="utf-8")
    assert summary["implemented_count"] == len(F.stage_features("close"))
    assert summary["deferred_count"] == len(registry.deferred_features())
    assert "Deferred Candidate Features" in text
    assert "No predictive performance or model improvement claims are made here" in text


def test_snapshot_replay_pre_listing_parity_and_predict_reuse(tmp_path: Path):
    db = tmp_path / "state_prelisting.sqlite"
    data = load_lifecycle()
    issue = data["issue"]
    od = date.fromisoformat(issue["open_date"])
    cd = date.fromisoformat(issue["close_date"])
    ld = date.fromisoformat(issue["listing_date"])
    vocab = F.Vocab(sectors=(issue["sector"],), exchanges=(issue["exchange"],))

    for ev, live_snap in lifecycle_sequence():
        if not ev.get("record_snapshot"):
            continue
        obs = datetime.fromisoformat(ev["observed_at_utc"]).astimezone(timezone.utc)
        snapshots.record([live_snap], day=date.fromisoformat(ev["today"]), taken_at=obs, fetch_id=ev["event_id"], db_path=db)

    all_events = snapshots.read_events(ipo_ids=[issue["ipo_id"]], db_path=db)
    idx_df = make_indices("2026-01-01", "2026-11-30", seed=21)
    ev_close = next(e for e in data["events"] if e["phase"] == "close")
    as_of_utc = datetime.fromisoformat(ev_close["observed_at_utc"]).astimezone(timezone.utc)
    ctx = lifecycle_context("close")
    live_obj = dataclasses.replace(lifecycle_live_ipo("close"), exchange=issue["exchange"], status="listing_today")

    live_vec = F.live_to_row(live_obj, "pre_listing", vocab, context=ctx, indices=idx_df, as_of_utc=as_of_utc)
    replay_vec, _ = F.replay_to_row(
        ipo_id=issue["ipo_id"], market=issue["market"], company=issue["company"],
        symbol=issue["symbol"], exchange=issue["exchange"],
        events=all_events, stage="pre_listing", vocab=vocab, as_of_utc=as_of_utc, context=ctx,
        indices=idx_df, open_date=od, close_date=cd, listing_date=ld,
        price_low=issue["price_low"], price_high=issue["price_high"],
        lot_size=issue["lot_size"], issue_size_m=issue["issue_size_m"], fresh_issue_pct=issue["fresh_issue_pct"],
    )
    pd.testing.assert_frame_equal(live_vec.reset_index(drop=True), replay_vec.reset_index(drop=True))
    assert list(replay_vec.columns) == F.cutoff_stage_features("pre_listing") == F.stage_features("close")
