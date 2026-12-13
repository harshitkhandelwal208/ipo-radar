"""Task 04 regression tests: label reconstruction, rounding, exchange selection, flat verification,
quarantine separation, aggregate audit reproducibility, sensitivity, and unresolved counts."""
from __future__ import annotations

import json
import shutil
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ipo_radar.data import build as B
from ipo_radar.data import india as I
from ipo_radar.data import india_sources as KS
from ipo_radar.data import label_audit as LA
from ipo_radar.model import train as model_train
from ipo_radar.schema import ALL_COLS
from model_synth import make_ipos

FIX = Path(__file__).parent / "fixtures" / "india"
FIXK = FIX / "kaggle"
AS_OF = date(2026, 10, 15)


def _canon_row(**overrides) -> dict:
    base = {c: np.nan for c in KS.CANON}
    for c in ("sub_qib", "sub_nii", "sub_snii", "sub_bnii", "sub_retail", "sub_employee", "sub_shareholder", "sub_total"):
        base[c] = np.nan
    base.update({
        "src": "hf",
        "name": "synth test",
        "nkey": "synth test",
        "sym": "SYNTHTEST",
        "market": "IN_MAIN",
        "listing": pd.Timestamp("2025-06-15"),
        "open_dt": pd.Timestamp("2025-06-09"),
        "close_dt": pd.Timestamp("2025-06-11"),
        "issue_price": 100.0,
        "issue_cr": 500.0,
        "lot": 15.0,
        "exchange": "BSE,NSE",
        "px_open": 100.0,
        "px_high": 110.0,
        "px_low": 98.0,
        "px_close": 105.0,
        "px_exchange": "NSE",
        "url": "https://example.invalid/synth",
    })
    base.update(overrides)
    return base


def _rec_with_hf_cols(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    for col in I.HF_ONLY:
        if col not in df.columns:
            df[col] = None
    for idx, r in enumerate(rows):
        if r.get("src") == "hf" and pd.isna(df.loc[idx, "ipo_id"]):
            df.loc[idx, "ipo_id"] = f"{r['market']}:900{idx}"
        if pd.isna(df.loc[idx, "company"]):
            df.loc[idx, "company"] = f"{r['name']} Ltd"
    return df


def _run_rec_pipeline(rows: list[dict], *, as_of: date = AS_OF) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    stats: dict[str, int] = {}
    rec = _rec_with_hf_cols(rows)
    ent = I._link(rec)
    frame = I._entity_frame(rec, ent, as_of, stats)
    frame = I._universe(frame, as_of, stats)
    I._targets(frame, stats)
    frame["_final_ipo_id"] = I._assign_unique_ids(frame)
    audit, quarantine = I._extract_audit_and_quarantine(frame)
    out = I._finalize(frame)
    out.attrs["label_status"] = {
        str(r.ipo_id): [str(r.open_label_status), str(r.open_label_reason)]
        for r in audit.itertuples(index=False)
    }
    out.attrs["secondary_exchange_excluded"] = int(stats.get("secondary_exchange_price_excluded", 0))
    return out, audit, quarantine, stats


# ---- reconstruction & rounding ------------------------------------------------------------------------

def test_reconstruct_opening_return_handles_rounding_ticks_and_bad_inputs():
    # Exact flat open across float-sensitive values must yield exact 0.0.
    for val in (60.0, 63.3, 14.3, 247.0):
        g, cat = LA.reconstruct_opening_return(val, val)
        assert g == 0.0 and cat == "flat"

    # Sub-0.01% price tick must NOT round down to fake 0.0%.
    g_pos, cat_pos = LA.reconstruct_opening_return(1000.04, 1000.00)
    assert cat_pos == "nonzero" and g_pos == pytest.approx(0.004)
    g_neg, cat_neg = LA.reconstruct_opening_return(999.96, 1000.00)
    assert cat_neg == "nonzero" and g_neg == pytest.approx(-0.004)

    # Floating decimal exactness: 100.05 / 100.00 - 1 = 0.05 without drift.
    g_tick, _ = LA.reconstruct_opening_return(100.05, 100.00)
    assert g_tick == pytest.approx(0.05, abs=1e-12)

    # Invalid denominator vs missing price vs impossible < -100% return.
    assert LA.reconstruct_opening_return(100.0, 0.0) == (None, LA.STATUS_INVALID_DENOMINATOR)
    assert LA.reconstruct_opening_return(100.0, -5.0) == (None, LA.STATUS_INVALID_DENOMINATOR)
    assert LA.reconstruct_opening_return(100.0, None) == (None, LA.STATUS_INVALID_DENOMINATOR)
    assert LA.reconstruct_opening_return(0.0, 100.0) == (None, LA.STATUS_MISSING_PRICE)
    assert LA.reconstruct_opening_return(-1.0, 100.0) == (None, LA.STATUS_MISSING_PRICE)
    assert LA.reconstruct_opening_return(np.nan, 100.0) == (None, LA.STATUS_MISSING_PRICE)


def test_exchange_selection_priority_and_tolerance_rounding_boundary():
    assert LA.select_primary_exchange("BSE, NSE") == ("NSE", "issue_exchange_priority")
    assert LA.select_primary_exchange("BSE SME") == ("BSE", "issue_exchange_priority")
    assert LA.select_primary_exchange(None, ["BSE"]) == ("BSE", "candidate_unique")
    assert LA.select_primary_exchange(None, ["NSE", "BSE"]) == ("", "exchange_conflict")

    # 0.5% agreement threshold boundary on px_open: exact 0.5% keeps, 0.51% disputes.
    stats_ok: dict[str, dict[str, int]] = {}
    val_ok, disp_ok, _ = I._resolve_checked("px_open", [("hf", 100.0), ("rohan", 100.5)], stats_ok)
    assert val_ok == 100.0 and disp_ok is False
    val_bad, disp_bad, _ = I._resolve_checked("px_open", [("hf", 100.0), ("rohan", 100.52)], stats_ok)
    assert val_bad is None and disp_bad is True


# ---- exchange conflicts ------------------------------------------------------------------------------

def test_explicit_nse_vs_bse_quotes_follow_nse_priority_without_false_dispute():
    rows = [
        _canon_row(src="hf", px_exchange="NSE", exchange="BSE,NSE", px_open=112.5, px_close=135.0, issue_price=60.0),
        _canon_row(src="rohan", px_exchange="BSE", exchange="BSE,NSE", px_open=115.35, px_close=138.4, issue_price=60.0),
    ]
    out, audit, quarantine, stats = _run_rec_pipeline(rows)
    assert stats["secondary_exchange_price_excluded"] >= 1
    assert out.loc[0, "list_open_gain_pct"] == pytest.approx((112.5 / 60.0 - 1) * 100)
    assert audit.loc[0, "selected_exchange"] == "NSE"
    assert audit.loc[0, "open_label_status"] == LA.STATUS_VALID_NONZERO
    assert quarantine.empty


def test_conflicting_issue_exchange_or_ambiguous_venue_quarantines_disputed_row():
    rows = [
        # Case A: conflicting issue exchange ('NSE' vs 'BSE') and differing opening prices.
        _canon_row(
            src="hf", name="exch dispute", nkey="exch dispute", sym="EXCHDISP",
            exchange="NSE", px_exchange="NSE", px_open=120.0, issue_price=100.0,
        ),
        _canon_row(
            src="rohan", name="exch dispute", nkey="exch dispute", sym="EXCHDISP",
            exchange="BSE", px_exchange="BSE", px_open=125.0, issue_price=100.0,
        ),
        # Case B: dual-listed issue where an unlabelled MoneyControl feed conflicts with NSE.
        _canon_row(
            src="hf", name="unlabelled conflict", nkey="unlabelled conflict", sym="UNLAB",
            listing=pd.Timestamp("2025-06-20"), exchange="BSE,NSE", px_exchange="NSE",
            px_open=112.5, issue_price=60.0,
        ),
        _canon_row(
            src="balabaskar", name="unlabelled conflict", nkey="unlabelled conflict", sym="UNLAB",
            listing=pd.Timestamp("2025-06-20"), exchange=None, px_exchange="",
            px_open=115.35, issue_price=60.0,
        ),
        # Case C: issue_price denominator disagreement (> 0.5%).
        _canon_row(
            src="hf", name="offer conflict", nkey="offer conflict", sym="OFFERDISP",
            listing=pd.Timestamp("2025-06-25"), exchange="NSE", px_exchange="NSE",
            px_open=150.0, issue_price=100.0,
        ),
        _canon_row(
            src="rohan", name="offer conflict", nkey="offer conflict", sym="OFFERDISP",
            listing=pd.Timestamp("2025-06-25"), exchange="NSE", px_exchange="NSE",
            px_open=150.0, issue_price=105.0,
        ),
    ]
    out, audit, quarantine, _ = _run_rec_pipeline(rows)
    assert out["list_open_gain_pct"].isna().all()
    assert list(audit["open_label_status"]) == [LA.STATUS_DISPUTED, LA.STATUS_DISPUTED, LA.STATUS_DISPUTED]
    assert set(audit["open_label_reason"]) == {"exchange_conflict", "price_conflict", "issue_price_conflict"}
    assert len(quarantine) == 3
    assert quarantine["candidate_open_gain_pct"].notna().all()


# ---- all label categories + sensitivity + reproducibility --------------------------------------------

def test_all_categories_and_build_all_reproducibility_plus_sensitivity(tmp_path):
    rows = [
        # 1. Valid non-zero
        _canon_row(src="hf", name="alpha nonzero", nkey="alpha nonzero", sym="ALPHA",
                   listing=pd.Timestamp("2024-03-01"), issue_price=100.0, px_open=115.0, px_close=120.0),
        # 2. Verified flat (multi-source NSE corroboration with active intraday OHLC)
        _canon_row(src="hf", name="beta flat", nkey="beta flat", sym="BETA",
                   listing=pd.Timestamp("2024-04-01"), issue_price=200.0, px_open=200.0, px_high=220.0, px_low=195.0, px_close=210.0),
        _canon_row(src="rohan", name="beta flat", nkey="beta flat", sym="BETA",
                   listing=pd.Timestamp("2024-04-01"), issue_price=200.0, px_open=200.0, px_high=np.nan, px_low=np.nan, px_close=210.0),
        # 3. Suspected placeholder zero (uncorroborated single-source rohan with no intraday OHLC)
        _canon_row(src="rohan", name="gamma placeholder", nkey="gamma placeholder", sym="GAMMA",
                   listing=pd.Timestamp("2025-01-15"), issue_price=150.0, px_open=150.0, px_high=np.nan, px_low=np.nan, px_close=158.0,
                   exchange="NSE", px_exchange="NSE"),
        # 4. Missing open price (raw 0 price was already masked -> missing_price)
        _canon_row(src="hf", name="delta missing", nkey="delta missing", sym="DELTA",
                   listing=pd.Timestamp("2025-02-15"), issue_price=100.0, px_open=np.nan, px_high=np.nan, px_low=np.nan, px_close=110.0),
        # 5. Invalid denominator (missing issue_price)
        _canon_row(src="hf", name="epsilon denom", nkey="epsilon denom", sym="EPSILON",
                   listing=pd.Timestamp("2025-03-15"), issue_price=np.nan, px_open=125.0, px_close=130.0),
        # 6. Disputed price conflict (two NSE sources differ)
        _canon_row(src="hf", name="zeta conflict", nkey="zeta conflict", sym="ZETA",
                   listing=pd.Timestamp("2025-04-15"), issue_price=100.0, px_open=110.0, px_close=112.0),
        _canon_row(src="rohan", name="zeta conflict", nkey="zeta conflict", sym="ZETA",
                   listing=pd.Timestamp("2025-04-15"), issue_price=100.0, px_open=125.0, px_close=112.0),
    ]
    india_df, india_audit, india_quarantine, _ = _run_rec_pipeline(rows)

    # Duplicate ipo_id injected alongside clean synthetic global rows to test build_frame & build_all end-to-end.
    global_df = make_ipos(n_per_year=3, years=[2024, 2025], seed=11)
    global_df = global_df[global_df["market"] == "US"].copy()
    # Add one duplicate row and one unverified zero in global.
    dup = global_df.iloc[[0]].copy()
    dup["sub_total"] = np.nan
    global_df.iloc[0, global_df.columns.get_loc("list_open_gain_pct")] = 0.0  # unverified US 0 -> placeholder
    global_df = pd.concat([global_df, dup], ignore_index=True)

    run_dirs = []
    for run_no in (1, 2):
        pdir = tmp_path / f"run_{run_no}"
        pdir.mkdir()
        india_df.to_parquet(pdir / "india.parquet", index=False)
        india_audit.to_parquet(pdir / "india_label_audit.parquet", index=False)
        india_quarantine.to_parquet(pdir / "india_label_quarantine.parquet", index=False)
        global_df.to_parquet(pdir / "global.parquet", index=False)
        out = B.build_all(processed=pdir)
        run_dirs.append(pdir)
        built = pd.read_parquet(out)
        by_id = built.set_index("ipo_id")

        # Verified flat retained while placeholder, invalid denominator, missing price, and disputed are NaN!
        flat_id = india_df.loc[india_df["company"] == "beta flat Ltd", "ipo_id"].iloc[0]
        assert by_id.loc[flat_id, "list_open_gain_pct"] == 0.0
        nz_id = india_df.loc[india_df["company"] == "alpha nonzero Ltd", "ipo_id"].iloc[0]
        assert by_id.loc[nz_id, "list_open_gain_pct"] == pytest.approx(15.0)
        for q_id in india_quarantine["ipo_id"]:
            assert np.isnan(by_id.loc[q_id, "list_open_gain_pct"])

        audit_json = json.loads((pdir / "label_audit.json").read_text(encoding="utf-8"))
        q_written = pd.read_parquet(pdir / "label_quarantine.parquet")
        assert audit_json["summary_before_after"]["after_open_verified_flat"] == 1
        assert audit_json["summary_before_after"]["duplicates_dropped"] == 1
        st = audit_json["summary_before_after"]["status_counts"]
        assert st[LA.STATUS_VALID_NONZERO] >= 1
        assert st[LA.STATUS_VERIFIED_FLAT] == 1
        assert st[LA.STATUS_PLACEHOLDER_ZERO] == 2  # 1 IN_MAIN placeholder + 1 unverified US zero
        assert st[LA.STATUS_MISSING_PRICE] >= 1
        assert st[LA.STATUS_INVALID_DENOMINATOR] == 1
        assert st[LA.STATUS_DISPUTED] == 1
        assert len(q_written) == 3  # 1 placeholder IN_MAIN + 1 disputed IN_MAIN + 1 placeholder US
        assert (pdir / "LABEL_AUDIT.md").is_file()

        # Sensitivity separates strict-0-blanked (loses verified 0) vs primary clean vs with disputed!
        sens_in = audit_json["sensitivity"]["by_segment"]["IN_MAIN"]
        assert sens_in["primary_clean"]["n"] == 2
        assert sens_in["strict_zero_blanked"]["n"] == 1
        assert sens_in["with_disputed_and_unverified"]["n"] == 4

    # Two runs produce identical audit counts and identical table bytes.
    a1 = json.loads((run_dirs[0] / "label_audit.json").read_text(encoding="utf-8"))
    a2 = json.loads((run_dirs[1] / "label_audit.json").read_text(encoding="utf-8"))
    a1.pop("generated_at_utc")
    a2.pop("generated_at_utc")
    assert a1 == a2
    pd.testing.assert_frame_equal(
        pd.read_parquet(run_dirs[0] / "ipos.parquet"),
        pd.read_parquet(run_dirs[1] / "ipos.parquet"),
    )


def test_disputed_rows_stay_out_of_primary_training_and_unresolved_is_honest(tmp_path):
    # Fixture build includes IN_MAIN:356 (disputed) and verified flat IN_MAIN:433/15/138.
    res = I.build_india_with_audit(FIX, FIXK, as_of=AS_OF)
    by_id = res.frame.set_index("ipo_id")
    assert np.isnan(by_id.loc["IN_MAIN:356", "list_open_gain_pct"])
    assert by_id.loc["IN_MAIN:433", "list_open_gain_pct"] == 0.0
    assert "IN_MAIN:356" in set(res.quarantine["ipo_id"])

    # Training uses only non-null primary clean targets; disputed IN_MAIN:356 is excluded automatically.
    synth = make_ipos(n_per_year=30, years=range(2020, 2025), seed=7)
    train_df = pd.concat([res.frame, synth], ignore_index=True)
    # Only verify training target eligibility count aligns with non-disputed non-null targets.
    assert train_df.loc[train_df["ipo_id"] == "IN_MAIN:356", "list_open_gain_pct"].isna().all()
    out_dir = tmp_path / "models"
    rep = model_train.train(train_df, out_dir=out_dir, quick=True)
    assert rep.n_rows == len(train_df)

    # Processed-only audit with missing raw downloads marks multi-source/OHLC exact-0s as unresolved, not verified.
    sample = make_ipos(n_per_year=5, years=[2025], seed=5)
    sample.loc[sample.index[0], "market"] = "IN_MAIN"
    sample.loc[sample.index[0], "source"] = "hf+rohan"
    sample.loc[sample.index[0], "list_open_gain_pct"] = 0.0
    sample.loc[sample.index[0], "list_high_gain_pct"] = 5.0
    sample.loc[sample.index[1], "market"] = "IN_SME"
    sample.loc[sample.index[1], "source"] = "aman_sme"
    sample.loc[sample.index[1], "list_open_gain_pct"] = 0.0
    p = tmp_path / "ipos.parquet"
    sample.to_parquet(p, index=False)

    audit, audit_df, q_df = LA.audit_processed_ipos(p, raw_india_available=False)
    assert audit["summary_before_after"]["after_open_verified_flat"] == 0
    assert audit["summary_before_after"]["status_counts"][LA.STATUS_UNRESOLVED] == 1
    assert audit["summary_before_after"]["status_counts"][LA.STATUS_PLACEHOLDER_ZERO] == 1
    assert len(q_df) == 2


def test_materialize_audited_dataset_and_reject_unaudited_or_disputed_inputs(tmp_path, monkeypatch):
    from ipo_radar import config
    from ipo_radar.model import evaluate as model_eval
    from ipo_radar.model import experiments as model_exp
    from ipo_radar.model import kaggle as model_kaggle
    from ipo_radar.model import search as model_search
    from ipo_radar.model import tune as model_tune
    from model_synth import make_indices

    # 1. Build synthetic source table with legacy GMP column, placeholder zero, and valid rows (arbitrary row count).
    base = make_ipos(n_per_year=25, years=range(2020, 2026), seed=19)
    base["gmp_last"] = 12.0
    base.loc[base.index[0], "market"] = "US"
    base.loc[base.index[0], "source"] = "kaggle:thedevastator"
    base.loc[base.index[0], "list_open_gain_pct"] = 0.0  # suspected placeholder zero
    src_path = tmp_path / "raw_processed" / "ipos.parquet"
    src_path.parent.mkdir(parents=True)
    base.to_parquet(src_path, index=False)
    orig_bytes = src_path.read_bytes()

    # 2. Unaudited Parquet and GMP-containing DataFrame are rejected across train/eval/search/Kaggle.
    monkeypatch.setattr(config, "IPOS_PARQUET", src_path)
    monkeypatch.setattr(config, "INDICES_PARQUET", tmp_path / "raw_processed" / "indices.parquet")
    make_indices().to_parquet(config.INDICES_PARQUET, index=False)
    monkeypatch.setattr(config, "MODELS", tmp_path / "models")

    with pytest.raises(LA.TrainingInputError, match="retired GMP"):
        LA.load_training_parquet(src_path)
    with pytest.raises(LA.TrainingInputError, match="retired GMP"):
        model_train.train(base, out_dir=tmp_path / "m_bad", quick=True)
    with pytest.raises(LA.TrainingInputError, match="retired GMP"):
        model_tune.search(base, n_trials=1, seed=1)
    with pytest.raises(LA.TrainingInputError, match="retired GMP"):
        model_search.search(base, n_trials=1, seed=1)
    with pytest.raises(LA.TrainingInputError, match="retired GMP"):
        model_exp.run(base, quick=True, out=tmp_path / "exp.json")
    with pytest.raises(LA.TrainingInputError, match="retired GMP"):
        model_eval.evaluate(base, out_path=tmp_path / "rep.md")
    with pytest.raises(Exception, match="retired GMP"):
        model_kaggle.run_train(dry_run=True)

    # Parquet without audit metadata (even without GMP columns) is rejected as unaudited.
    no_meta = tmp_path / "no_meta.parquet"
    make_ipos(n_per_year=25, years=range(2020, 2025), seed=3).to_parquet(no_meta, index=False)
    with pytest.raises(LA.TrainingInputError, match="unaudited"):
        LA.load_training_parquet(no_meta)

    # 3. Materialize versioned audited dataset; original src_path stays untouched; placeholder excluded.
    out_dir = tmp_path / "audited"
    manifest = LA.materialize_audited_dataset(src_path, out_dir, raw_india_available=False)
    assert src_path.read_bytes() == orig_bytes
    audited_pq = out_dir / LA.AUDITED_IPOS_FILENAME
    assert audited_pq.is_file()
    assert manifest["audit_policy_version"] == LA.AUDIT_POLICY_VERSION
    assert manifest["dataset_schema_version"] == LA.DATASET_SCHEMA_VERSION
    assert manifest["row_count"] == len(base)

    loaded = LA.load_training_parquet(audited_pq)
    assert "gmp_last" not in loaded.columns
    assert np.isnan(loaded.set_index("ipo_id").loc[base.loc[base.index[0], "ipo_id"], "list_open_gain_pct"])

    # Local train/tune/eval succeed on the consistent audited Parquet without hardcoded row-count assumptions.
    monkeypatch.setattr(config, "IPOS_PARQUET", audited_pq)
    rep = model_train.train(out_dir=config.MODELS, quick=True)
    assert rep.n_rows == len(base)
    eval_res = model_eval.evaluate(out_path=tmp_path / "MODEL_REPORT.md")
    assert eval_res.data_hash == manifest["data_hash"]

    # 4. Disputed / quarantined labels injected with non-null list_open_gain_pct are rejected before training.
    disputed_df = loaded.copy()
    disputed_df["_open_label_status"] = LA.STATUS_VALID_NONZERO
    disputed_df.loc[disputed_df.index[1], "_open_label_status"] = LA.STATUS_DISPUTED
    disputed_df.loc[disputed_df.index[1], "list_open_gain_pct"] = 42.0
    with pytest.raises(LA.TrainingInputError, match="disputed/placeholder/unresolved"):
        model_train.train(disputed_df, out_dir=tmp_path / "m_disp", quick=True)
    with pytest.raises(LA.TrainingInputError, match="disputed/placeholder/unresolved"):
        model_tune.search(disputed_df, n_trials=1, seed=1)

    # 5. Verified genuine flat zeros survive write_audited_training_parquet (never blindly blanked to NaN).
    india_res = I.build_india_with_audit(FIX, FIXK, as_of=AS_OF)
    synth_clean = make_ipos(n_per_year=25, years=range(2020, 2025), seed=9)
    combined = pd.concat([india_res.frame, synth_clean], ignore_index=True)
    verified_dir = tmp_path / "verified_out"
    v_manifest = LA.write_audited_training_parquet(
        combined,
        verified_dir / LA.AUDITED_IPOS_FILENAME,
        quarantine_df=india_res.quarantine,
        raw_inputs_available=True,
        manifest_path=verified_dir / LA.DATASET_MANIFEST_FILENAME,
    )
    assert v_manifest["verified_flat_count"] >= 3
    v_loaded = LA.load_training_parquet(verified_dir / LA.AUDITED_IPOS_FILENAME)
    v_by_id = v_loaded.set_index("ipo_id")
    assert v_by_id.loc["IN_MAIN:433", "list_open_gain_pct"] == 0.0
    assert np.isnan(v_by_id.loc["IN_MAIN:356", "list_open_gain_pct"])
