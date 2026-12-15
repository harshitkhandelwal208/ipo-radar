"""Task 07A regression tests: baseline models, causal rolling cutoffs, block bootstrap, regime slices, and reports."""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ipo_radar import config
from ipo_radar.model import baselines as BL
from ipo_radar.model import eligibility
from ipo_radar.model import features as F
from model_synth import make_indices, make_ipos


def test_directional_accuracy_tie_rule_is_strict():
    y = np.array([10.0, -5.0, 0.0, 12.0, 0.0])
    p_zero = np.zeros(5)
    # Zero predictions match only exact 0.0 outcomes
    assert BL.directional_correct(p_zero, y).tolist() == [0.0, 0.0, 1.0, 0.0, 1.0]
    p_mix = np.array([1.0, -1.0, 1.0, -1.0, 0.0])
    assert BL.directional_correct(p_mix, y).tolist() == [1.0, 1.0, 0.0, 0.0, 1.0]


def test_listing_week_block_bootstrap_enforces_minimums_and_clusters():
    rng = np.random.default_rng(1)
    # Too few rows
    assert BL.listing_week_block_bootstrap_ci(np.ones(20), pd.date_range("2024-01-01", periods=20, freq="W"), rng) is None
    # Enough rows (40) but only 4 distinct listing weeks (< 10)
    few_weeks = np.repeat(pd.date_range("2024-01-01", periods=4, freq="W"), 10)
    assert BL.listing_week_block_bootstrap_ci(np.ones(40), few_weeks, rng) is None
    # 60 rows across 15 weeks with clear negative diff -> CI strictly below zero
    dates = np.repeat(pd.date_range("2024-01-01", periods=15, freq="W"), 4)
    diff = rng.normal(-4.0, 0.5, 60)
    ci = BL.listing_week_block_bootstrap_ci(diff, dates, rng)
    assert ci is not None and ci[2] < 0.0


def test_rolling_baselines_respect_cutoff_and_missing_schedule_fallback():
    df = make_ipos(n_per_year=30, years=range(2019, 2024), seed=21)
    ind = df[df["market"] == "IN_MAIN"].copy().reset_index(drop=True)
    te = ind[ind["listing_date"].dt.year == 2023].sort_values("open_date").head(8).copy()
    hist = ind[ind["list_open_gain_pct"].notna()].copy()

    # Mutate future outcomes strictly on or after latest test open_date -> all 8 rolling predictions unchanged
    latest_open = pd.to_datetime(te["open_date"]).max()
    hist_mut = hist.copy()
    hist_mut.loc[pd.to_datetime(hist_mut["listing_date"]) >= latest_open, "list_open_gain_pct"] = 999.0

    p_a, _, _, c_a = BL._rolling_predictions(te, hist, "pre_open", 10, 5.0, -5.0, 20.0)
    p_b, _, _, c_b = BL._rolling_predictions(te, hist_mut, "pre_open", 10, 5.0, -5.0, 20.0)
    np.testing.assert_allclose(p_a, p_b)
    assert c_a["used_rolling"] > 0 and c_a == c_b

    # Earliest row alone is also invariant when mutating everything >= earliest open_date
    earliest_open = pd.to_datetime(te["open_date"]).min()
    hist_mut_early = hist.copy()
    hist_mut_early.loc[pd.to_datetime(hist_mut_early["listing_date"]) >= earliest_open, "list_open_gain_pct"] = 999.0
    p_e, _, _, _ = BL._rolling_predictions(te.iloc[[0]], hist_mut_early, "pre_open", 10, 5.0, -5.0, 20.0)
    assert p_e[0] == pytest.approx(p_a[0])

    # Missing schedule dates must fall back cleanly to B1 (not reconstruct or guess cutoff)
    te_missing = te.head(3).copy()
    te_missing["open_date"] = pd.NaT
    p_m, q10_m, q90_m, c_m = BL._rolling_predictions(te_missing, hist, "pre_open", 10, 7.5, -2.0, 18.0)
    assert np.all(p_m == 7.5)
    assert np.all(q10_m == -2.0) and np.all(q90_m == 18.0)
    assert c_m["fallback_missing_cutoff"] == 3


def test_baselines_isolate_segments_match_n_and_tag_pre_listing_reuse():
    df = make_ipos(n_per_year=50, years=range(2019, 2027), seed=42)
    idx = make_indices("2018-01-01", "2026-12-31", seed=42)

    sme_mut = df.copy()
    sme_mut.loc[sme_mut["market"] == "IN_SME", "list_open_gain_pct"] = -80.0
    sme_mut.loc[sme_mut["market"] == "IN_SME", "sub_total"] = 500.0

    res_a = BL.run_baseline_benchmark(df, indices=idx, years=(2022, 2023, 2024, 2025, 2026), include_challenger_pooled_india=False)
    res_b = BL.run_baseline_benchmark(sme_mut, indices=idx, years=(2022, 2023, 2024, 2025, 2026), include_challenger_pooled_india=False)

    pa = res_a["paired_predictions"]
    pb = res_b["paired_predictions"]
    assert not pa.empty

    # IN_MAIN predictions must be bit-for-bit invariant to IN_SME mutations
    main_a = pa[pa["scope"] == "IN_MAIN"].sort_values(["stage", "ipo_id", "baseline"]).reset_index(drop=True)
    main_b = pb[pb["scope"] == "IN_MAIN"].sort_values(["stage", "ipo_id", "baseline"]).reset_index(drop=True)
    pd.testing.assert_series_equal(main_a["pred"], main_b["pred"])

    # Identical sample size across all baselines B0..B6 within each (scope, stage)
    agg = pd.DataFrame(res_a["aggregate_metrics"])
    for (_, _), grp in agg.groupby(["scope", "stage"]):
        assert grp["n"].nunique() == 1

    # pre_listing explicitly reuses close without modifying values
    pl = pa[(pa["scope"] == "IN_MAIN") & (pa["stage"] == "pre_listing")].sort_values(["ipo_id", "baseline"]).reset_index(drop=True)
    cl = pa[(pa["scope"] == "IN_MAIN") & (pa["stage"] == "close")].sort_values(["ipo_id", "baseline"]).reset_index(drop=True)
    assert (pl["reused_from"] == "close").all()
    assert (cl["reused_from"] == "").all()
    np.testing.assert_allclose(pl["pred"].to_numpy(), cl["pred"].to_numpy())


def test_ridge_preprocessing_uses_training_fold_only():
    df = make_ipos(n_per_year=40, years=(2020, 2021, 2022), seed=9)
    ind = df[df["market"] == "IN_MAIN"].copy().reset_index(drop=True)
    tr = ind[ind["listing_date"].dt.year < 2022].copy()
    te = ind[ind["listing_date"].dt.year == 2022].copy()
    vocab = F.fit_vocab(tr)

    # Mutate all targets and a second test row's features -> prediction on row 0 must not depend on test row 1
    te_mut = te.copy()
    te_mut.iloc[1:, te_mut.columns.get_loc("issue_size_m")] = 1e9
    te_mut.iloc[1:, te_mut.columns.get_loc("list_open_gain_pct")] = -99.0

    p1, _, _, _ = BL._fit_predict_ridge(tr, te, "pre_open", vocab, 0.0, -5.0, 15.0)
    p2, _, _, _ = BL._fit_predict_ridge(tr, te_mut, "pre_open", vocab, 0.0, -5.0, 15.0)
    assert p1[0] == pytest.approx(p2[0], abs=1e-9)


def test_save_artifacts_refuses_production_models_dir_and_writes_reports(tmp_path: Path):
    df = make_ipos(n_per_year=40, years=(2020, 2021, 2022, 2023), seed=13)
    idx = make_indices("2019-01-01", "2024-06-30", seed=13)

    cov_path, elig, cov = eligibility.write_feature_coverage_report(
        df, indices=idx, out_path=tmp_path / "FEATURE_COVERAGE_REPORT.md"
    )
    res = BL.run_baseline_benchmark(df, indices=idx, years=(2022, 2023))
    rep_path = BL.write_baseline_report(res, out_path=tmp_path / "BASELINE_MODEL_REPORT.md")

    with pytest.raises(ValueError, match="config.MODELS"):
        BL.save_artifacts(res, elig, cov, config.MODELS)

    art = BL.save_artifacts(res, elig, cov, tmp_path / "scratch")
    assert cov_path.is_file() and rep_path.is_file()
    assert art["paired_predictions"].is_file() and art["run_manifest"].is_file()
    manifest = json.loads(art["run_manifest"].read_text(encoding="utf-8"))
    assert manifest["feature_schema_version"] == F.FEATURE_SCHEMA_VERSION
    assert manifest["source_fingerprint"]["src_tree_sha256"]
    rep_text = rep_path.read_text(encoding="utf-8")
    assert "pre_listing (reused close)" in rep_text
    assert "pre_open (reused close)" not in rep_text
    assert "Dataset Eligibility Summary" in cov_path.read_text(encoding="utf-8")


def _cross_year_fixture(seed: int = 33) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Synthetic dataset with Dec-opening/closing Jan-listing test IPOs and late-Dec training outcomes."""
    base = make_ipos(n_per_year=35, years=(2020, 2021, 2022), seed=seed)
    # Keep only IN_SME rows cleanly prior to 2022-12-20, then inject controlled Dec 2022 + Jan 2023 rows
    sme = base[(base["market"] == "IN_SME") & (pd.to_datetime(base["listing_date"]) < pd.Timestamp("2022-12-20"))].copy()
    idx = make_indices("2019-01-01", "2024-06-30", seed=seed)
    template = sme.iloc[-1].to_dict()

    def _row(oid: str, od: str | None, cd: str | None, ld: str, gain: float, sector: str = "Technology", sub: float = 12.0):
        r = dict(template)
        r.update({
            "ipo_id": oid,
            "market": "IN_SME",
            "company": oid,
            "open_date": pd.Timestamp(od) if od else pd.NaT,
            "close_date": pd.Timestamp(cd) if cd else pd.NaT,
            "listing_date": pd.Timestamp(ld),
            "list_open_gain_pct": float(gain),
            "sector": sector,
            "sub_total": float(sub),
            "sub_total_d1": float(sub * 0.2),
            "sub_total_d2": float(sub * 0.5),
            "sub_qib": float(sub * 0.8),
            "sub_retail": float(sub * 1.1),
        })
        return r

    extra = pd.DataFrame([
        # Prior outcome completed Dec 15 (< Dec 21)
        _row("IN_SME:20221215:PRIOR_OK", "2022-12-01", "2022-12-05", "2022-12-15", 14.0),
        # Late Dec outcomes unavailable at Dec 21/23/28 cutoffs
        _row("IN_SME:20221229:LATE_A", "2022-12-19", "2022-12-21", "2022-12-29", 18.0),
        _row("IN_SME:20221230:LATE_B", "2022-12-22", "2022-12-24", "2022-12-30", 22.0),
        # Target 1 (Dec close 2022-12-23 -> Jan list 2023-01-03, like IN_SME:871)
        _row("IN_SME:20230103:DEC_CLOSE", "2022-12-21", "2022-12-23", "2023-01-03", 35.0, sub=25.0),
        # Target 2 (Dec open 2022-12-28 -> Jan list 2023-01-05)
        _row("IN_SME:20230105:DEC_OPEN", "2022-12-28", "2022-12-30", "2023-01-05", 28.0, sub=18.0),
    ])
    full = pd.concat([sme, extra], ignore_index=True)
    return full, idx


def test_cross_year_dec_open_and_close_jan_listing_have_zero_leakage():
    from ipo_radar.model import design as D, walkforward as W

    df_a, idx = _cross_year_fixture(seed=33)
    # Add an extra Jan-2023 test outcome so DEC_OPEN at close (2022-12-30 18:00 IST) is also tested against 2023+ mutations
    jan_future = dict(df_a.iloc[-1].to_dict(), ipo_id="IN_SME:20230106:JAN_FUT", open_date=pd.Timestamp("2023-01-02"), close_date=pd.Timestamp("2023-01-04"), listing_date=pd.Timestamp("2023-01-06"), list_open_gain_pct=15.0)
    df_a = pd.concat([df_a, pd.DataFrame([jan_future])], ignore_index=True)

    df_b = df_a.copy()
    # Mutate late-Dec 2022 outcomes (Dec 29 & Dec 30) & vocab occurring AFTER DEC_CLOSE (Dec 23) and DEC_OPEN pre_open/day1 (Dec 28)
    late_mask = df_b["ipo_id"].isin(["IN_SME:20221229:LATE_A", "IN_SME:20221230:LATE_B"])
    df_b.loc[late_mask, "list_open_gain_pct"] = 950.0
    df_b.loc[late_mask, "sector"] = "FutureMutatedSectorABC"
    df_b.loc[late_mask, "sub_total"] = 800.0
    # Also mutate a Jan 2023 outcome occurring after DEC_OPEN close (2022-12-30 18:00 IST)
    jan_mask = df_b["ipo_id"] == "IN_SME:20230106:JAN_FUT"
    df_b.loc[jan_mask, "list_open_gain_pct"] = 777.0

    res_a = BL.run_baseline_benchmark(df_a, indices=idx, years=(2023,), include_challenger_pooled_india=False)
    res_b = BL.run_baseline_benchmark(df_b, indices=idx, years=(2023,), include_challenger_pooled_india=False)

    pa = res_a["paired_predictions"]
    pb = res_b["paired_predictions"]

    # DEC_CLOSE (close 2022-12-23 -> list 2023-01-03): all 5 stages invariant to Dec 29/30 & Jan mutations
    dc_a = pa[pa["ipo_id"] == "IN_SME:20230103:DEC_CLOSE"].sort_values(["stage", "baseline"]).reset_index(drop=True)
    dc_b = pb[pb["ipo_id"] == "IN_SME:20230103:DEC_CLOSE"].sort_values(["stage", "baseline"]).reset_index(drop=True)
    pd.testing.assert_series_equal(dc_a["pred"], dc_b["pred"])

    # DEC_OPEN (open 2022-12-28 -> list 2023-01-05): pre_open & day1 (Dec 28) invariant to Dec 29/30 & Jan mutations
    do_a = pa[(pa["ipo_id"] == "IN_SME:20230105:DEC_OPEN") & (pa["stage"].isin(["pre_open", "day1"]))].sort_values(["stage", "baseline"]).reset_index(drop=True)
    do_b = pb[(pb["ipo_id"] == "IN_SME:20230105:DEC_OPEN") & (pb["stage"].isin(["pre_open", "day1"]))].sort_values(["stage", "baseline"]).reset_index(drop=True)
    pd.testing.assert_series_equal(do_a["pred"], do_b["pred"])

    # Leakage audit catches both confirmed cross-year patterns on legacy split
    audit_pre = [a for a in res_a["leakage_audit"] if a["market"] == "IN_SME" and a["year"] == 2023 and a["stage"] == "pre_open"][0]
    audit_close = [a for a in res_a["leakage_audit"] if a["market"] == "IN_SME" and a["year"] == 2023 and a["stage"] == "close"][0]
    assert audit_pre["n_legacy_leaked_ipos"] >= 2
    assert audit_close["n_legacy_leaked_ipos"] >= 1

    # Walkforward run_walk conservative fold boundary also blocks late-Dec 2022 outcomes from entering 2023 training
    spec = D.DEFAULT_DESIGN
    rec_a, _ = W.run_walk(df_a[df_a["listing_date"].notna()].reset_index(drop=True), spec, [2023], [7], quick=True, indices=idx)
    rec_b, _ = W.run_walk(df_b[df_b["listing_date"].notna()].reset_index(drop=True), spec, [2023], [7], quick=True, indices=idx)
    assert not rec_a.empty
    ra = rec_a.sort_values(["stage", "ipo_id"]).reset_index(drop=True)
    rb = rec_b.sort_values(["stage", "ipo_id"]).reset_index(drop=True)
    np.testing.assert_allclose(ra["med_open"].to_numpy(), rb["med_open"].to_numpy())


def test_same_day_outcome_and_exact_cutoff_timestamp_equality():
    from datetime import datetime, timezone
    from ipo_radar.model import cutoffs, walkforward as W

    # Exact timestamp equality must be excluded (strict '<') while 1s earlier is included
    cpt = cutoffs.ist_to_utc(date(2022, 12, 30), cutoffs.PRE_OPEN_TIME_IST)[1]
    utcs = [
        datetime(2022, 12, 30, 4, 14, 59, tzinfo=timezone.utc),  # 1s before 09:45 IST -> included
        cpt,                                                     # exact equality -> excluded
        cutoffs.ist_to_utc(date(2022, 12, 30), cutoffs.LISTING_OPEN_TIME_IST)[1],  # same day 10:00 IST > 09:45 IST -> excluded
        None,
    ]
    assert W.strict_pit_train_mask(utcs, cpt).tolist() == [True, False, False, False]

    # End-to-end same-day pre_open benchmark invariance (listing_date == open_date on 2022-12-30)
    df_a, idx = _cross_year_fixture(seed=35)
    same_day = dict(df_a.iloc[-1].to_dict())
    same_day.update({
        "ipo_id": "IN_SME:20230109:OPEN_DEC30",
        "open_date": pd.Timestamp("2022-12-30"),
        "close_date": pd.Timestamp("2023-01-02"),
        "listing_date": pd.Timestamp("2023-01-09"),
        "list_open_gain_pct": 19.0,
    })
    df_a = pd.concat([df_a, pd.DataFrame([same_day])], ignore_index=True)
    df_b = df_a.copy()
    # Mutate outcome listing on Dec 30 10:00 IST (> Dec 30 09:45 IST pre_open)
    df_b.loc[df_b["ipo_id"] == "IN_SME:20221230:LATE_B", "list_open_gain_pct"] = -90.0

    pa = BL.run_baseline_benchmark(df_a, indices=idx, years=(2023,), include_challenger_pooled_india=False)["paired_predictions"]
    pb = BL.run_baseline_benchmark(df_b, indices=idx, years=(2023,), include_challenger_pooled_india=False)["paired_predictions"]
    sub_a = pa[(pa["ipo_id"] == "IN_SME:20230109:OPEN_DEC30") & (pa["stage"] == "pre_open")].sort_values("baseline")
    sub_b = pb[(pb["ipo_id"] == "IN_SME:20230109:OPEN_DEC30") & (pb["stage"] == "pre_open")].sort_values("baseline")
    assert not sub_a.empty
    np.testing.assert_allclose(sub_a["pred"].to_numpy(), sub_b["pred"].to_numpy())


def test_unknown_cutoff_and_missing_schedule_are_excluded_from_strict_pit(tmp_path: Path):
    df, idx = _cross_year_fixture(seed=37)
    unk = dict(df.iloc[-1].to_dict())
    unk.update({
        "ipo_id": "IN_SME:20230210:UNKNOWN_SCHED",
        "open_date": pd.NaT,
        "close_date": pd.NaT,
        "listing_date": pd.Timestamp("2023-02-10"),
        "list_open_gain_pct": 50.0,
    })
    df = pd.concat([df, pd.DataFrame([unk])], ignore_index=True)

    res = BL.run_baseline_benchmark(df, indices=idx, years=(2023,), include_challenger_pooled_india=False)
    pa = res["paired_predictions"]
    up = res["unknown_cutoff_predictions"]
    assert "IN_SME:20230210:UNKNOWN_SCHED" not in set(pa["ipo_id"])
    assert "IN_SME:20230210:UNKNOWN_SCHED" in set(up["ipo_id"])

    # _expanding_causal_predictions also rejects unknown cutoffs cleanly without guessing dates
    _, _, _, _, exp_counts = BL._expanding_causal_predictions(df[df["ipo_id"] == "IN_SME:20230210:UNKNOWN_SCHED"], df, "pre_open")
    assert exp_counts["fallback_missing_cutoff"] == 1

    rep = BL.write_baseline_report(res, out_path=tmp_path / "BASELINE_MODEL_REPORT.md").read_text(encoding="utf-8")
    assert "Unknown-Cutoff Excluded Segment" in rep
    assert "Before-and-After Benchmark Reconciliation" in rep


def test_duplicate_canonical_ids_cannot_leak_or_double_count_in_strict_pit():
    df_a, idx = _cross_year_fixture(seed=41)
    # Add '#2' duplicate alias of PRIOR_OK (listed 2022-12-15) into historical pool and #3 into Jan 2023 test fold
    prior = dict(df_a[df_a["ipo_id"] == "IN_SME:20221215:PRIOR_OK"].iloc[0].to_dict())
    dup_hist = dict(prior, ipo_id="IN_SME:20221215:PRIOR_OK#2", list_open_gain_pct=888.0)
    dup_test = dict(
        prior,
        ipo_id="IN_SME:20221215:PRIOR_OK#3",
        open_date=pd.Timestamp("2023-01-03"),
        close_date=pd.Timestamp("2023-01-05"),
        listing_date=pd.Timestamp("2023-01-12"),
        list_open_gain_pct=777.0,
    )
    df_dup = pd.concat([df_a, pd.DataFrame([dup_hist, dup_test])], ignore_index=True)

    res_a = BL.run_baseline_benchmark(df_a, indices=idx, years=(2023,), include_challenger_pooled_india=False)
    res_dup = BL.run_baseline_benchmark(df_dup, indices=idx, years=(2023,), include_challenger_pooled_india=False)

    pa = res_a["paired_predictions"].sort_values(["stage", "ipo_id", "baseline"]).reset_index(drop=True)
    pd_ = res_dup["paired_predictions"].sort_values(["stage", "ipo_id", "baseline"]).reset_index(drop=True)
    # Duplicate #3 test row must be filtered out and #2 historical row must not alter B1..B5 medians/means
    assert "IN_SME:20221215:PRIOR_OK#3" not in set(pd_["ipo_id"])
    for bid in ("B0", "B1", "B2", "B3", "B4", "B5"):
        np.testing.assert_allclose(pa[pa["baseline"] == bid]["pred"].to_numpy(), pd_[pd_["baseline"] == bid]["pred"].to_numpy())
