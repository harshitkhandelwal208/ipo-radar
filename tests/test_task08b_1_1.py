"""Task 08B.1.1 regression tests: PIT market context parity, silent-failure elimination,
forecast/commit timestamp integrity, temporal deadline boundaries, private storage init &
POSIX/non-POSIX permission safety, and operational readiness transitions.
"""
from __future__ import annotations

import json
import math
import os
import socket
import sqlite3
import stat
import threading
import time
from contextlib import closing
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from ipo_radar import config
from ipo_radar.cli.app import app
from ipo_radar.data import context as ctx_mod, label_audit as LA
from ipo_radar.live import (
    collection as CL,
    forecast_ledger as FL,
    readiness as RD,
    shadow_scheduler as SS,
    simulation as SIM,
    snapshots,
    storage as ST,
)
from ipo_radar.model import cutoffs, features as F, prospective as PR, research_bundle_07d as RB7, scheduler as MS
from ipo_radar.schema import LiveIPO, Sourced

runner = CliRunner()


def _make_known_indices(
    end_date: date = date(2026, 10, 15),
    *,
    days: int = 90,
    drift: float = 0.0025,
    vix_base: float = 15.25,
) -> pd.DataFrame:
    dates = pd.bdate_range(end=end_date, periods=days)
    rows: list[dict[str, Any]] = []
    px = 20000.0
    for i, d in enumerate(dates):
        # Strictly deterministic varying returns so vol_20d, ret_5d/10d/20d, and dd_60d are distinct & finite
        step = drift + (0.0012 if i % 2 == 0 else -0.0005)
        px = px * (1.0 + step)
        rows.append({"date": d, "symbol": "NIFTY50", "close": round(px, 6)})
        rows.append({"date": d, "symbol": "INDIAVIX", "close": round(vix_base + 0.05 * (i % 7), 4)})
    return pd.DataFrame(rows)


def _setup_active_bundle_and_env(
    tmp_path: Path,
    *,
    exp_id: str = "EXP_REM_1",
    busy_timeout_ms: int = 5000,
    ledger_sleep_fn=None,
) -> tuple[FL.ProspectiveLedgerStore, SS.SchedulerStateStore, RB7.ResearchCandidateBundle, Path, pd.DataFrame, Path]:
    hist_df, base_idx = SIM._make_synthetic_history_and_indices(date(2026, 12, 7))
    bdir = SIM._build_lightweight_synthetic_bundle(tmp_path / "bundle", hist_df, base_idx)
    bundle = RB7.load_and_validate_research_bundle(bdir)

    rdb = tmp_path / "research.sqlite"
    sch_db = tmp_path / "scheduler.sqlite"
    sdb = tmp_path / "state.sqlite"
    snapshots.migrate(sdb)

    ledger = FL.ProspectiveLedgerStore(rdb, sleep_fn=ledger_sleep_fn, busy_timeout_ms=busy_timeout_ms)
    sch_store = SS.SchedulerStateStore(sch_db, busy_timeout_ms=busy_timeout_ms)
    exp = PR.build_experiment_from_bundle(
        bundle,
        experiment_id=exp_id,
        name=f"Experiment {exp_id}",
        dataset_sha256="sim_dataset",
        created_at_utc=SIM._ist_utc(date(2026, 12, 1), 8, 0),
    )
    ledger.register_experiment(exp)
    ledger.transition_experiment_status(exp_id, "FROZEN", reason="freeze")
    ledger.transition_experiment_status(
        exp_id,
        "ACTIVE",
        reason="activate",
        now_utc=SIM._ist_utc(date(2026, 12, 1), 8, 5),
    )
    return ledger, sch_store, bundle, bdir, hist_df, sdb


# ---- 1. Market Context Parity, Leakage, Timing & API Safety ----------------

def test_market_context_matches_analytical_calculations_and_training_parity(monkeypatch):
    def _deny_net(*args, **kwargs):
        raise AssertionError("network call prohibited during PIT market context evaluation")

    monkeypatch.setattr(socket, "create_connection", _deny_net)

    open_d = date(2026, 10, 12)   # Monday
    close_d = date(2026, 10, 14)  # Wednesday
    list_d = date(2026, 10, 19)
    idx = _make_known_indices(end_date=date(2026, 10, 20), days=95)

    # Analytical expectation over NIFTY50 / INDIAVIX closes strictly BEFORE open_date (<= 2026-10-09 Fri)
    nifty = idx.loc[(idx["symbol"] == "NIFTY50") & (idx["date"] < pd.Timestamp(open_d))].sort_values("date")
    vix = idx.loc[(idx["symbol"] == "INDIAVIX") & (idx["date"] < pd.Timestamp(open_d))].sort_values("date")
    c = nifty["close"].to_numpy(float)
    exp_ret5 = (c[-1] / c[-6] - 1.0) * 100.0
    exp_ret10 = (c[-1] / c[-11] - 1.0) * 100.0
    exp_ret20 = (c[-1] / c[-21] - 1.0) * 100.0
    exp_vol20 = float(np.std(np.diff(np.log(c))[-20:], ddof=1) * np.sqrt(252) * 100.0)
    exp_dd60 = (c[-1] / np.max(c[-60:]) - 1.0) * 100.0
    exp_vix = float(vix["close"].iloc[-1])

    # Shared PIT context at close cutoff (Oct 14 15:00 IST) & pre_open cutoff (Oct 12 09:00 IST)
    for cutoff in (SIM._ist_utc(open_d, 9, 0), SIM._ist_utc(close_d, 15, 0)):
        pit = ctx_mod.point_in_time_context("IN_MAIN", indices=idx, cutoff_utc=cutoff, open_date=open_d)
        assert pit["stale"] is False and pit["status"] == "ok"
        assert pit["context_as_of"] == date(2026, 10, 9)
        assert pit["idx_ret_5d"] == pytest.approx(exp_ret5)
        assert pit["idx_ret_10d"] == pytest.approx(exp_ret10)
        assert pit["idx_ret_20d"] == pytest.approx(exp_ret20)
        assert pit["idx_vol_20d"] == pytest.approx(exp_vol20)
        assert pit["idx_drawdown_60d"] == pytest.approx(exp_dd60)
        assert pit["vix_level"] == pytest.approx(exp_vix)

    # Compare directly against training add_context + compute_extended_market_features + asof_expand!
    from ipo_radar.schema import ALL_COLS
    hist_row = pd.DataFrame([{
        "ipo_id": "IN_MAIN:PARITY",
        "market": "IN_MAIN",
        "company": "Parity Co",
        "open_date": pd.Timestamp(open_d),
        "close_date": pd.Timestamp(close_d),
        "listing_date": pd.Timestamp(list_d),
        "price_low": 100.0,
        "price_high": 110.0,
        "lot_size": 100,
        "issue_size_m": 2500.0,
        "fresh_issue_pct": 80.0,
        "sub_total": 10.0,
        "sub_qib": 12.0,
        "sub_nii": 8.0,
        "sub_retail": 6.0,
    }]).reindex(columns=ALL_COLS)
    with_ctx = ctx_mod.add_context(hist_row, idx)
    with_ext = ctx_mod.compute_extended_market_features(with_ctx, idx, date_col="open_date")
    for col in ("idx_ret_5d", "idx_ret_20d", "idx_vol_20d", "vix_level"):
        assert pit[col] == pytest.approx(float(with_ctx[col].iloc[0]))
    for col in ("idx_ret_10d", "idx_drawdown_60d"):
        assert pit[col] == pytest.approx(float(with_ext[col].iloc[0]))

    # Compare ShadowScheduler._compute_context + F.live_to_row vs training F.design!
    hist_for_vocab = SIM._make_synthetic_history_and_indices(date(2026, 10, 1))[0]
    vocab = F.fit_vocab(hist_for_vocab)
    train_mat = F.design(with_ctx.assign(idx_ret_10d=with_ext["idx_ret_10d"], idx_drawdown_60d=with_ext["idx_drawdown_60d"]), "close", vocab, indices=idx)

    live_co = LiveIPO(
        ipo_id="IN_MAIN:PARITY", market="IN_MAIN", company="Parity Co", exchange="NSE",
        open_date=open_d, close_date=close_d, listing_date=list_d,
        price_low=100.0, price_high=110.0, lot_size=100, issue_size_m=2500.0, fresh_issue_pct=80.0,
        sub={
            "sub_total": Sourced(10.0, "nse", SIM._ist_utc(close_d, 14, 55)),
            "sub_qib": Sourced(12.0, "nse", SIM._ist_utc(close_d, 14, 55)),
            "sub_nii": Sourced(8.0, "nse", SIM._ist_utc(close_d, 14, 55)),
            "sub_retail": Sourced(6.0, "nse", SIM._ist_utc(close_d, 14, 55)),
        },
    )
    sched_ctx = {k: pit[k] for k in ctx_mod.EXTENDED_CONTEXT_COLS if pd.notna(pit[k])}
    live_mat = F.live_to_row(
        live_co, "close", vocab, sched_ctx,
        indices=pit["filtered_indices"], as_of_utc=SIM._ist_utc(close_d, 15, 0),
    )
    for col in ("idx_ret_5d", "idx_ret_10d", "idx_ret_20d", "idx_vol_20d", "idx_drawdown_60d", "vix_level"):
        assert float(live_mat[col].iloc[0]) == pytest.approx(float(train_mat[col].iloc[0]))


def test_market_context_future_exclusion_incomplete_sessions_unknown_timestamps_stale_and_fallbacks():
    open_d = date(2026, 10, 12)
    base = _make_known_indices(end_date=date(2026, 10, 15), days=90)
    cutoff_early = SIM._ist_utc(date(2026, 10, 8), 15, 0)  # Thursday 15:00 IST (< 15:30 close!)

    # 1. Incomplete same-day session (Oct 8 before 15:30 IST) and future sessions (> Oct 8) excluded
    res_before_close = ctx_mod.point_in_time_context("IN_MAIN", indices=base, cutoff_utc=cutoff_early)
    assert res_before_close["context_as_of"] == date(2026, 10, 7)

    # After 15:30 IST close on Oct 8 -> Oct 8 session IS available
    cutoff_after_close = SIM._ist_utc(date(2026, 10, 8), 15, 35)
    res_after_close = ctx_mod.point_in_time_context("IN_MAIN", indices=base, cutoff_utc=cutoff_after_close)
    assert res_after_close["context_as_of"] == date(2026, 10, 8)

    # 2. Mutating future rows strictly after cutoff cannot alter earlier context values
    shocked = base.copy()
    fut_m = pd.to_datetime(shocked["date"]) >= pd.Timestamp("2026-10-08")
    shocked.loc[fut_m & (shocked["symbol"] == "NIFTY50"), "close"] = 99999.0
    shocked.loc[fut_m & (shocked["symbol"] == "INDIAVIX"), "close"] = 85.0
    res_shocked = ctx_mod.point_in_time_context("IN_MAIN", indices=shocked, cutoff_utc=cutoff_early)
    for col in ("idx_ret_5d", "idx_ret_10d", "idx_ret_20d", "idx_vol_20d", "idx_drawdown_60d", "vix_level"):
        assert res_shocked[col] == pytest.approx(res_before_close[col])

    # 3. Unknown / tz-naive non-midnight / unparseable timestamps remain strictly ineligible
    bad_ts_rows = pd.DataFrame([
        {"date": None, "symbol": "NIFTY50", "close": 50000.0},
        {"date": "unknown", "symbol": "NIFTY50", "close": 50000.0},
        {"date": "2026-10-07 14:10:00", "symbol": "NIFTY50", "close": 50000.0},  # naive non-midnight
        {"date": pd.Timestamp("2026-10-07 15:00:00+05:30"), "symbol": "NIFTY50", "close": 50000.0},
    ])
    only_bad = ctx_mod.point_in_time_context("IN_MAIN", indices=bad_ts_rows, cutoff_utc=SIM._ist_utc(date(2026, 10, 7), 15, 10))
    assert only_bad["stale"] is True and only_bad["context_as_of"] is None
    assert math.isnan(only_bad["idx_ret_5d"])

    # Explicit available_at_utc column with None / naive stays ineligible too
    with_exp_col = base.copy()
    with_exp_col["available_at_utc"] = None
    res_unk_exp = ctx_mod.point_in_time_context("IN_MAIN", indices=with_exp_col, cutoff_utc=SIM._ist_utc(open_d, 9, 0))
    assert res_unk_exp["stale"] is True and res_unk_exp["context_as_of"] is None

    # 4. Stale benchmark detected cleanly (> 5 weekdays old)
    truncated = base.loc[pd.to_datetime(base["date"]) <= pd.Timestamp("2026-09-25")].copy()
    res_stale = ctx_mod.point_in_time_context("IN_MAIN", indices=truncated, cutoff_utc=SIM._ist_utc(open_d, 9, 0), open_date=open_d)
    assert res_stale["stale"] is True and res_stale["status"] == "stale_market_data"
    assert math.isnan(res_stale["idx_ret_20d"])

    # 5. Empty history & missing dataframe -> explicit fallback
    res_empty = ctx_mod.point_in_time_context("IN_MAIN", indices=base.iloc[0:0], cutoff_utc=SIM._ist_utc(open_d, 9, 0))
    assert res_empty["stale"] is True and res_empty["status"] == "empty_market_history"
    res_none = ctx_mod.point_in_time_context("IN_MAIN", indices=None, cutoff_utc=SIM._ist_utc(open_d, 9, 0))
    assert res_none["stale"] is True and res_none["status"] == "missing_market_data"


def test_scheduler_invalid_feature_api_fails_visibly_not_silent_missing_data(tmp_path: Path, monkeypatch):
    ledger, sch_store, bundle, bdir, hist_df, sdb = _setup_active_bundle_and_env(tmp_path)
    idx_df = _make_known_indices(end_date=date(2026, 12, 20))
    open_d, close_d, list_d = date(2026, 12, 7), date(2026, 12, 9), date(2026, 12, 14)
    cutoff = SIM._ist_utc(close_d, 18, 0)
    obs_ts = cutoff - timedelta(minutes=5)
    ipo = LiveIPO(
        ipo_id="IN_MAIN:API_FAIL", market="IN_MAIN", company="API Fail Co", exchange="NSE",
        open_date=open_d, close_date=close_d, listing_date=list_d,
        price_low=100.0, price_high=110.0, lot_size=135, issue_size_m=5000.0, fresh_issue_pct=80.0,
        status="open",
        sub={
            "sub_total": Sourced(10.0, "nse", obs_ts, source_timestamp=obs_ts),
            "sub_qib": Sourced(12.0, "nse", obs_ts, source_timestamp=obs_ts),
            "sub_nii": Sourced(9.0, "nse", obs_ts, source_timestamp=obs_ts),
            "sub_retail": Sourced(8.0, "nse", obs_ts, source_timestamp=obs_ts),
        },
    )
    snapshots.record([ipo], day=close_d, taken_at=obs_ts, db_path=sdb, fetch_id="f1", source_times={(ipo.ipo_id, "nse"): obs_ts})
    clk = SIM.VirtualClock(cutoff + timedelta(seconds=30))
    sched = SS.ShadowScheduler(
        ledger_store=ledger, scheduler_store=sch_store, bundle_dir=bdir,
        history_df=hist_df, indices_df=idx_df, clock=clk,
        collection=CL.CollectionOrchestrator([], cfg=CL.CollectionConfig(state_db=sdb, cache_path=tmp_path / "c.json")),
    )

    # Break data.context API with AttributeError -> direct call raises SchedulerInternalError, NEVER returns ({}, True)!
    def _boom_attr(*args, **kwargs):
        raise AttributeError("module 'ipo_radar.data.context' has no attribute 'point_in_time_context'")

    monkeypatch.setattr(ctx_mod, "point_in_time_context", _boom_attr)
    with pytest.raises(SS.SchedulerInternalError) as exc_info:
        sched._compute_context(cutoff, open_date=open_d, market="IN_MAIN")
    assert exc_info.value.diagnostic["failure_category"] == "programming_error"
    assert exc_info.value.diagnostic["inference_skipped"] is True
    assert exc_info.value.diagnostic["fallback_used"] is False

    # And run_cycle MUST surface visible diagnostic, release lease, record zero silent forecasts, and block healthy readiness!
    out = sched.run_cycle(experiment_ids=["EXP_REM_1"], seed_ipos=[ipo])
    assert out["telemetry"]["internal_errors_count"] == 1
    assert out["diagnostics"][0]["failure_category"] == "programming_error"
    assert out["diagnostics"][0]["component"] == "shadow_scheduler.market_context"
    assert out["diagnostics"][0]["experiment_id"] == "EXP_REM_1"
    assert out["diagnostics"][0]["stage"] == "close"
    assert out["diagnostics"][0]["inference_skipped"] is True
    assert out["diagnostics"][0]["fallback_used"] is False
    assert ledger.get_forecast(
        experiment_id="EXP_REM_1", canonical_ipo_id="IN_MAIN:API_FAIL", market_segment="IN_MAIN", requested_stage="close",
    ) is None

    monkeypatch.undo()
    rd = RD.evaluate_readiness(
        research_db=ledger.db_path, state_db=sdb, scheduler_db=sch_store.db_path,
        bundle_dir=bdir, ipos_path=config.IPOS_PARQUET if config.IPOS_PARQUET.is_file() else tmp_path / "missing.pq",
        config_file=tmp_path / "none.toml",
    )
    assert rd["ready_for_offline_simulation"] is False
    assert rd["ready_for_shadow_logging"] is False
    assert [c for c in rd["checks"] if c["id"] == "scheduler_configured"][0]["ok"] is False


def test_e2e_valid_market_context_reaches_real_research_candidate_feature_row(tmp_path: Path):
    ledger, sch_store, bundle, bdir, hist_df, sdb = _setup_active_bundle_and_env(tmp_path)
    open_d, close_d, list_d = date(2026, 12, 7), date(2026, 12, 9), date(2026, 12, 14)
    cutoff = SIM._ist_utc(close_d, 18, 0)
    obs_ts = cutoff - timedelta(minutes=5)
    ipo = LiveIPO(
        ipo_id="IN_MAIN:E2E_CTX", market="IN_MAIN", company="E2E Context Co", exchange="NSE",
        open_date=open_d, close_date=close_d, listing_date=list_d,
        price_low=100.0, price_high=110.0, lot_size=135, issue_size_m=5000.0, fresh_issue_pct=80.0,
        status="open",
        sub={
            "sub_total": Sourced(10.0, "nse", obs_ts, source_timestamp=obs_ts),
            "sub_qib": Sourced(12.0, "nse", obs_ts, source_timestamp=obs_ts),
            "sub_nii": Sourced(9.0, "nse", obs_ts, source_timestamp=obs_ts),
            "sub_retail": Sourced(8.0, "nse", obs_ts, source_timestamp=obs_ts),
        },
    )
    snapshots.record([ipo], day=close_d, taken_at=obs_ts, db_path=sdb, fetch_id="f_e2e", source_times={(ipo.ipo_id, "nse"): obs_ts})
    idx_bull = _make_known_indices(end_date=date(2026, 12, 10), days=90, drift=0.006, vix_base=11.0)
    idx_bear = _make_known_indices(end_date=date(2026, 12, 10), days=90, drift=-0.007, vix_base=34.0)

    captured_rows: list[pd.DataFrame] = []
    orig_live_to_row = F.live_to_row

    def _spy_live_to_row(*args, **kwargs):
        res = orig_live_to_row(*args, **kwargs)
        captured_rows.append(res.copy())
        return res

    # Run Bull vs Bear directly through ShadowScheduler -> ResearchCandidateBundle (no context mocks!)
    clk = SIM.VirtualClock(cutoff + timedelta(seconds=45))
    col = CL.CollectionOrchestrator([], cfg=CL.CollectionConfig(state_db=sdb, cache_path=tmp_path / "c.json", skip_when_no_active_ipo=False), clock=clk)

    import unittest.mock as mock
    with mock.patch.object(F, "live_to_row", side_effect=_spy_live_to_row):
        sched_bull = SS.ShadowScheduler(
            ledger_store=ledger, scheduler_store=sch_store, collection=col, bundle_dir=bdir,
            history_df=hist_df, indices_df=idx_bull, clock=clk,
        )
        out_bull = sched_bull.run_cycle(experiment_ids=["EXP_REM_1"], seed_ipos=[ipo])

        exp2 = PR.build_experiment_from_bundle(
            bundle, experiment_id="EXP_REM_2", name="Bear Exp", dataset_sha256="sim_dataset",
            created_at_utc=SIM._ist_utc(date(2026, 12, 1), 8, 0),
        )
        ledger.register_experiment(exp2)
        ledger.transition_experiment_status("EXP_REM_2", "FROZEN")
        ledger.transition_experiment_status("EXP_REM_2", "ACTIVE", now_utc=SIM._ist_utc(date(2026, 12, 1), 8, 5))

        sched_bear = SS.ShadowScheduler(
            ledger_store=ledger, scheduler_store=SS.SchedulerStateStore(tmp_path / "sch2.sqlite"),
            collection=col, bundle_dir=bdir, history_df=hist_df, indices_df=idx_bear, clock=clk,
        )
        out_bear = sched_bear.run_cycle(experiment_ids=["EXP_REM_2"], seed_ipos=[ipo])

    assert len(captured_rows) == 2
    row_bull, row_bear = captured_rows
    for col_name in ("idx_ret_5d", "idx_ret_10d", "idx_ret_20d", "idx_vol_20d", "idx_drawdown_60d", "vix_level"):
        assert math.isfinite(float(row_bull[col_name].iloc[0]))
        assert math.isfinite(float(row_bear[col_name].iloc[0]))
    assert float(row_bull["idx_ret_20d"].iloc[0]) > 0.0 and float(row_bear["idx_ret_20d"].iloc[0]) < 0.0

    rec_bull = ledger.get_forecast(experiment_id="EXP_REM_1", canonical_ipo_id="IN_MAIN:E2E_CTX", market_segment="IN_MAIN", requested_stage="close")
    rec_bear = ledger.get_forecast(experiment_id="EXP_REM_2", canonical_ipo_id="IN_MAIN:E2E_CTX", market_segment="IN_MAIN", requested_stage="close")
    assert rec_bull is not None and rec_bear is not None
    assert rec_bull.data_freshness["market_context_stale_or_missing"] is False
    assert "market_context_stale_or_missing" not in rec_bull.missing_feature_indicators
    assert rec_bull.feature_input_hash != rec_bear.feature_input_hash
    committed_actions_bull = [a for a in out_bull["actions"] if a["stage"] == "close" and a["action"] == "committed"]
    committed_actions_bear = [a for a in out_bear["actions"] if a["stage"] == "close" and a["action"] == "committed"]
    assert len(committed_actions_bull) == 1 and len(committed_actions_bear) == 1


# ---- 2. Delay, Timestamp Integrity & Temporal Boundary Tests ---------------

def test_delay_phase_timestamps_exact_deadline_crossing_lock_contention_and_clock_jump(tmp_path: Path):
    open_d, close_d, list_d = date(2026, 12, 7), date(2026, 12, 9), date(2026, 12, 14)
    cutoff = SIM._ist_utc(close_d, 18, 0)
    late_dl = cutoff + timedelta(seconds=float(PR.TIMING_TOLERANCES["late_creation_tolerance_seconds"]))
    out_avail = cutoffs.listing_outcome_available_utc(list_d)
    assert out_avail is not None
    obs_ts = cutoff - timedelta(minutes=10)
    idx_df = _make_known_indices(end_date=date(2026, 12, 20))

    base_ipo = LiveIPO(
        ipo_id="IN_MAIN:DELAY_1", market="IN_MAIN", company="Delay Co", exchange="NSE",
        open_date=open_d, close_date=close_d, listing_date=list_d,
        price_low=100.0, price_high=110.0, lot_size=135, issue_size_m=5000.0, fresh_issue_pct=80.0,
    )

    # A) Slow provider + retry backoff + slow context + slow inference + SQLite lock contention:
    # Verify cycle_started <= provider_started < provider_completed < feature_done < forecast_generated < committed <= operation_completed
    clk_a = SIM.VirtualClock(cutoff + timedelta(seconds=10))
    lock_ready = threading.Event()
    rel_lock = threading.Event()
    lock_committed = threading.Event()

    def _sleep_commit_a(_: float) -> None:
        clk_a.advance(seconds=18)
        rel_lock.set()
        lock_committed.wait(timeout=2.0)

    ledger_a, sch_a, bundle_a, bdir_a, hist_a, sdb_a = _setup_active_bundle_and_env(
        tmp_path / "case_a", exp_id="EXP_A", busy_timeout_ms=10, ledger_sleep_fn=_sleep_commit_a,
    )
    attempts = {"n": 0}

    def _slow_flaky_fetch(_: datetime) -> list[LiveIPO]:
        attempts["n"] += 1
        if attempts["n"] == 1:
            clk_a.advance(seconds=12)
            raise CL.RateLimitedError("HTTP 429 simulated", retry_after_s=15.0)
        clk_a.advance(seconds=22)
        return [LiveIPO(**{**base_ipo.__dict__, "status": "open", "sub": {
            "sub_total": Sourced(11.0, "nse", obs_ts, source_timestamp=obs_ts),
            "sub_qib": Sourced(14.0, "nse", obs_ts, source_timestamp=obs_ts),
            "sub_nii": Sourced(9.0, "nse", obs_ts, source_timestamp=obs_ts),
            "sub_retail": Sourced(8.0, "nse", obs_ts, source_timestamp=obs_ts),
        }})]

    col_a = CL.CollectionOrchestrator(
        [CL.SyntheticDataProvider("nse", _slow_flaky_fetch, policy=CL.ProviderPolicy("nse", max_retries=2, base_backoff_s=1.0))],
        cfg=CL.CollectionConfig(state_db=sdb_a, cache_path=tmp_path / "case_a" / "c.json", skip_when_no_active_ipo=False),
        clock=clk_a, sleep_fn=lambda s: clk_a.advance(seconds=float(s)),
    )

    class _SlowFeatureScheduler(SS.ShadowScheduler):
        def _compute_context_detailed(self, *args, **kwargs):
            res = super()._compute_context_detailed(*args, **kwargs)
            clk_a.advance(seconds=14)
            return res

    import unittest.mock as mock
    orig_pt = RB7._predict_point_raw
    holder_holder: dict[str, threading.Thread | None] = {"th": None}

    def _hold_a() -> None:
        try:
            with closing(sqlite3.connect(ledger_a.db_path, timeout=10.0, isolation_level=None)) as c:
                c.execute("BEGIN IMMEDIATE")
                lock_ready.set()
                rel_lock.wait(timeout=3.0)
                c.execute("COMMIT")
        finally:
            lock_committed.set()

    def _slow_infer(*args, **kwargs):
        clk_a.advance(seconds=21)
        out = orig_pt(*args, **kwargs)
        if holder_holder["th"] is None:
            th = threading.Thread(target=_hold_a, daemon=True)
            holder_holder["th"] = th
            th.start()
            lock_ready.wait(timeout=2.0)
        return out

    try:
        with mock.patch.object(RB7, "_predict_point_raw", side_effect=_slow_infer):
            sched_a = _SlowFeatureScheduler(
                ledger_store=ledger_a, scheduler_store=sch_a, collection=col_a, bundle_dir=bdir_a,
                history_df=hist_a, indices_df=idx_df, clock=clk_a,
            )
            out_a = sched_a.run_cycle(experiment_ids=["EXP_A"], seed_ipos=[base_ipo], force_poll=True)
    finally:
        rel_lock.set()
        if holder_holder["th"] is not None:
            holder_holder["th"].join(timeout=5.0)

    act_a = [a for a in out_a["actions"] if a.get("action") == "committed"][0]
    ts = act_a["execution_timestamps"]
    rec_a = ledger_a.get_forecast(experiment_id="EXP_A", canonical_ipo_id="IN_MAIN:DELAY_1", market_segment="IN_MAIN", requested_stage="close")
    assert rec_a is not None
    assert rec_a.primary_eval_eligible is True and rec_a.eligibility_status == "forecast_generated"
    assert cutoffs.normalize_utc(ts["cycle_started_at_utc"]) <= cutoffs.normalize_utc(ts["provider_request_started_at_utc"])
    assert cutoffs.normalize_utc(ts["provider_request_started_at_utc"]) < cutoffs.normalize_utc(ts["provider_response_completed_at_utc"])
    assert cutoffs.normalize_utc(ts["provider_response_completed_at_utc"]) < cutoffs.normalize_utc(ts["feature_generation_completed_at_utc"])
    assert cutoffs.normalize_utc(ts["feature_generation_completed_at_utc"]) < cutoffs.normalize_utc(ts["forecast_generated_at_utc"])
    assert cutoffs.normalize_utc(ts["forecast_generated_at_utc"]) < cutoffs.normalize_utc(ts["ledger_persistence_write_attempted_at_utc"])
    assert cutoffs.normalize_utc(ts["ledger_persistence_write_attempted_at_utc"]) <= cutoffs.normalize_utc(ts["operation_completed_at_utc"])
    assert cutoffs.normalize_utc(rec_a.predicted_at_utc) != cutoffs.normalize_utc(ts["cycle_started_at_utc"])
    assert cutoffs.normalize_utc(rec_a.committed_at_utc) > cutoffs.normalize_utc(rec_a.predicted_at_utc)

    # B) Exact deadline equality (predicted_at == committed_at == late_dl) MUST still be valid_prospective
    ledger_b, sch_b, bundle_b, bdir_b, hist_b, sdb_b = _setup_active_bundle_and_env(tmp_path / "case_b", exp_id="EXP_B")
    snapshots.record([LiveIPO(**{**base_ipo.__dict__, "status": "open", "sub": {
        "sub_total": Sourced(11.0, "nse", obs_ts, source_timestamp=obs_ts),
        "sub_qib": Sourced(14.0, "nse", obs_ts, source_timestamp=obs_ts),
    }})], day=close_d, taken_at=obs_ts, db_path=sdb_b, fetch_id="f_eq", source_times={(base_ipo.ipo_id, "nse"): obs_ts})
    clk_eq = SIM.VirtualClock(late_dl)
    sched_eq = SS.ShadowScheduler(
        ledger_store=ledger_b, scheduler_store=sch_b, bundle=bundle_b, history_df=hist_b, indices_df=idx_df, clock=clk_eq,
        collection=CL.CollectionOrchestrator([], cfg=CL.CollectionConfig(state_db=sdb_b, cache_path=tmp_path / "case_b" / "c.json")),
    )
    sched_eq.run_cycle(experiment_ids=["EXP_B"], seed_ipos=[base_ipo])
    rec_eq = ledger_b.get_forecast(experiment_id="EXP_B", canonical_ipo_id="IN_MAIN:DELAY_1", market_segment="IN_MAIN", requested_stage="close")
    assert rec_eq is not None and rec_eq.primary_eval_eligible is True and rec_eq.temporal_status == "valid_prospective"

    # C) Inference starts BEFORE deadline (late_dl - 5s) but slow inference pushes creation +10s PAST deadline -> late_missed_window!
    ledger_c, sch_c, bundle_c, bdir_c, hist_c, sdb_c = _setup_active_bundle_and_env(tmp_path / "case_c", exp_id="EXP_C")
    snapshots.record([LiveIPO(**{**base_ipo.__dict__, "status": "open", "sub": {
        "sub_total": Sourced(11.0, "nse", obs_ts, source_timestamp=obs_ts),
        "sub_qib": Sourced(14.0, "nse", obs_ts, source_timestamp=obs_ts),
    }})], day=close_d, taken_at=obs_ts, db_path=sdb_c, fetch_id="f_late", source_times={(base_ipo.ipo_id, "nse"): obs_ts})
    clk_late = SIM.VirtualClock(late_dl - timedelta(seconds=5))

    def _cross_dl(*args, **kwargs):
        clk_late.advance(seconds=10)
        return orig_pt(*args, **kwargs)

    with mock.patch.object(RB7, "_predict_point_raw", side_effect=_cross_dl):
        sched_late = SS.ShadowScheduler(
            ledger_store=ledger_c, scheduler_store=sch_c, bundle=bundle_c, history_df=hist_c, indices_df=idx_df, clock=clk_late,
            collection=CL.CollectionOrchestrator([], cfg=CL.CollectionConfig(state_db=sdb_c, cache_path=tmp_path / "case_c" / "c.json")),
        )
        sched_late.run_cycle(experiment_ids=["EXP_C"], seed_ipos=[base_ipo])
    rec_late = ledger_c.get_forecast(experiment_id="EXP_C", canonical_ipo_id="IN_MAIN:DELAY_1", market_segment="IN_MAIN", requested_stage="close")
    assert rec_late is not None
    assert rec_late.primary_eval_eligible is False
    assert rec_late.eligibility_status == "missed_prediction_window"
    assert rec_late.temporal_status == "late_missed_window"

    # D) Forecast crossing outcome_available_utc during execution -> post_outcome_backfill (NOT primary evidence)
    ledger_d, sch_d, bundle_d, bdir_d, hist_d, sdb_d = _setup_active_bundle_and_env(tmp_path / "case_d", exp_id="EXP_D")
    snapshots.record([LiveIPO(**{**base_ipo.__dict__, "status": "open", "sub": {
        "sub_total": Sourced(11.0, "nse", obs_ts, source_timestamp=obs_ts),
    }})], day=close_d, taken_at=obs_ts, db_path=sdb_d, fetch_id="f_out", source_times={(base_ipo.ipo_id, "nse"): obs_ts})
    clk_out = SIM.VirtualClock(cutoff + timedelta(seconds=60))

    def _cross_out(*args, **kwargs):
        clk_out.set(out_avail)  # exact outcome_available_utc equality
        return orig_pt(*args, **kwargs)

    with mock.patch.object(RB7, "_predict_point_raw", side_effect=_cross_out):
        sched_out = SS.ShadowScheduler(
            ledger_store=ledger_d, scheduler_store=sch_d, bundle=bundle_d, history_df=hist_d, indices_df=idx_df, clock=clk_out,
            collection=CL.CollectionOrchestrator([], cfg=CL.CollectionConfig(state_db=sdb_d, cache_path=tmp_path / "case_d" / "c.json")),
        )
        sched_out.run_cycle(experiment_ids=["EXP_D"], seed_ipos=[base_ipo])
    rec_out = ledger_d.get_forecast(experiment_id="EXP_D", canonical_ipo_id="IN_MAIN:DELAY_1", market_segment="IN_MAIN", requested_stage="close")
    assert rec_out is not None
    assert rec_out.primary_eval_eligible is False
    assert rec_out.temporal_status == "post_outcome_backfill"
    assert rec_out.eligibility_status == "missed_prediction_window"
    cov_d = ledger_d.aggregate_coverage(experiment_id="EXP_D")
    assert cov_d["cells"][0]["universe_denominator"] == 1

    # E) Backwards clock jump > skew between prediction generation & persistence -> impossible_timestamp_ordering
    jump_ipo = LiveIPO(**{**base_ipo.__dict__, "ipo_id": "IN_MAIN:DELAY_JUMP", "company": "Delay Jump Co"})
    pred_clock_jump = RB7.predict_with_research_bundle(
        bundle_d, jump_ipo, requested_stage="close", context={"idx_ret_5d": 1.0}, history=hist_d,
        prediction_time_utc=cutoff + timedelta(seconds=300),
    )
    jump_clock = SIM.VirtualClock(cutoff + timedelta(seconds=60))  # 240s before prediction time!
    rec_jump, _ = ledger_d.record_shadow_prediction(
        experiment_id="EXP_D", prediction=pred_clock_jump,
        company_name="Delay Jump Co", open_date=open_d, close_date=close_d, listing_date=list_d,
        scheduled_cutoff_utc=cutoff, observation_available_utc=obs_ts, timestamp_provenance="source_and_observed",
        clock=jump_clock, enforce_commit_deadline=True,
    )
    assert rec_jump.primary_eval_eligible is False
    assert rec_jump.temporal_status == "impossible_timestamp_ordering"

    # F) Losing concurrent writer returns the original authoritative record verbatim + restart recovers mid-crash lease
    ledger_f, sch_f, bundle_f, bdir_f, hist_f, sdb_f = _setup_active_bundle_and_env(tmp_path / "case_f", exp_id="EXP_F")
    snapshots.record([LiveIPO(**{**base_ipo.__dict__, "status": "open", "sub": {
        "sub_total": Sourced(11.0, "nse", obs_ts, source_timestamp=obs_ts),
    }})], day=close_d, taken_at=obs_ts, db_path=sdb_f, fetch_id="f_conc", source_times={(base_ipo.ipo_id, "nse"): obs_ts})
    # Simulate crashed mid-prediction worker lease expired after TTL
    sch_f.acquire_window_lease(
        experiment_id="EXP_F", canonical_ipo_id="IN_MAIN:DELAY_1", market_segment="IN_MAIN", requested_stage="close",
        scheduled_cutoff_utc=cutoff, late_deadline_utc=late_dl, outcome_available_utc=out_avail,
        worker_id="crashed-worker", now_utc=cutoff + timedelta(seconds=5), lease_ttl_seconds=10.0,
    )
    clk_f = SIM.VirtualClock(cutoff + timedelta(seconds=30))
    sched_f1 = SS.ShadowScheduler(
        ledger_store=ledger_f, scheduler_store=sch_f, bundle=bundle_f, history_df=hist_f, indices_df=idx_df, clock=clk_f,
        collection=CL.CollectionOrchestrator([], cfg=CL.CollectionConfig(state_db=sdb_f, cache_path=tmp_path / "case_f" / "c.json")),
        worker_id="worker-1",
    )
    res_f1 = sched_f1.run_cycle(experiment_ids=["EXP_F"], seed_ipos=[base_ipo])
    assert res_f1["recovery"]["reclaimed_expired_leases"] == 1
    auth_rec = ledger_f.get_forecast(experiment_id="EXP_F", canonical_ipo_id="IN_MAIN:DELAY_1", market_segment="IN_MAIN", requested_stage="close")
    assert auth_rec is not None

    # Losing writer calling ledger directly with different point estimate gets original authoritative record identically
    pred_loser = RB7.predict_with_research_bundle(
        bundle_f, base_ipo, requested_stage="close", context={"idx_ret_5d": 1.0}, history=hist_f,
        prediction_time_utc=cutoff + timedelta(seconds=90),
    )
    loser_rec, created_loser = ledger_f.record_shadow_prediction(
        experiment_id="EXP_F", prediction=pred_loser,
        company_name="Delay Co", open_date=open_d, close_date=close_d, listing_date=list_d,
        scheduled_cutoff_utc=cutoff, observation_available_utc=obs_ts, timestamp_provenance="source_and_observed",
        committed_at_utc=cutoff + timedelta(seconds=91),
    )
    assert created_loser is False
    assert loser_rec.prediction_id == auth_rec.prediction_id
    assert loser_rec.predicted_at_utc == auth_rec.predicted_at_utc
    assert loser_rec.committed_at_utc == auth_rec.committed_at_utc


# ---- 3. Private Storage Init, Permission Repair, Safety & CLI --------------

def test_private_storage_inspect_init_dry_run_repair_symlinks_ownership_and_cli(tmp_path: Path):
    priv = tmp_path / "priv_cfg"
    priv.mkdir(parents=True)
    unrelated_dir = tmp_path / "unrelated_public"
    unrelated_dir.mkdir(parents=True)
    unrelated_file = unrelated_dir / "keep_mode.txt"
    unrelated_file.write_text("public", encoding="utf-8")
    nested_unrelated = priv / "unrelated_subdir"
    nested_unrelated.mkdir()
    nested_file = nested_unrelated / "keep.txt"
    nested_file.write_text("nested", encoding="utf-8")
    if os.name == "posix":
        os.chmod(priv, 0o755)
        os.chmod(unrelated_dir, 0o755)
        os.chmod(unrelated_file, 0o644)
        os.chmod(nested_unrelated, 0o755)
        os.chmod(nested_file, 0o644)

    # Pre-existing state.sqlite with snapshot rows & 0o644 mode
    sdb = priv / "state.sqlite"
    snap_ts = SIM._ist_utc(date(2026, 12, 9), 11, 0)
    sample_ipo = LiveIPO(
        ipo_id="IN_MAIN:STOR_1", market="IN_MAIN", company="Stor Co",
        open_date=date(2026, 12, 7), close_date=date(2026, 12, 9), status="open",
        sub={"sub_total": Sourced(4.2, "nse", snap_ts, source_timestamp=snap_ts)},
    )
    snapshots.record([sample_ipo], day=date(2026, 12, 9), taken_at=snap_ts, db_path=sdb, fetch_id="stor-f1")
    if os.name == "posix":
        os.chmod(sdb, 0o644)

    # Create explicit sidecar WAL/SHM + backup + config files at permissive mode
    wal_file = Path(f"{sdb}-wal")
    wal_file.write_bytes(b"")
    bak_dir = priv / "backups"
    bak_dir.mkdir()
    bak_sample = bak_dir / "old_bak.sqlite"
    bak_sample.write_bytes(b"dummy")
    if os.name == "posix":
        os.chmod(bak_dir, 0o755)
        os.chmod(wal_file, 0o644)
        os.chmod(bak_sample, 0o644)

    # 1. Read-only inspect CLI -> zero mutations
    res_insp = runner.invoke(app, ["research", "storage", "inspect", "--config-dir", str(priv), "--json"])
    assert res_insp.exit_code == 0, res_insp.output
    insp_data = json.loads(res_insp.output)
    assert insp_data["storage_initialized"] is False
    assert not (priv / "research_ledger.sqlite").exists()

    # 2. Dry-run init CLI -> zero mutations
    res_init_dry = runner.invoke(app, ["research", "storage", "init", "--dry-run", "--config-dir", str(priv), "--json"])
    assert res_init_dry.exit_code == 0, res_init_dry.output
    dry_init_data = json.loads(res_init_dry.output)
    assert dry_init_data["dry_run"] is True and dry_init_data["mutated"] is False
    assert not (priv / "research_ledger.sqlite").exists()

    # 3. Actual init CLI -> creates research_ledger & shadow_scheduler, preserves snapshots, verifies backup/restore
    res_init = runner.invoke(app, ["research", "storage", "init", "--config-dir", str(priv), "--json"])
    assert res_init.exit_code == 0, res_init.output
    init_data = json.loads(res_init.output)
    assert init_data["mutated"] is True and init_data["backup_restore_verified"] is True
    assert init_data["after"]["storage_initialized"] is True
    snap_events = snapshots.read_events(ipo_ids=["IN_MAIN:STOR_1"], db_path=sdb)
    assert len(snap_events) >= 1

    # 4. Dry-run repair-permissions -> zero chmod mutations!
    res_rep_dry = runner.invoke(app, ["research", "storage", "repair-permissions", "--dry-run", "--config-dir", str(priv), "--json"])
    assert res_rep_dry.exit_code == 0, res_rep_dry.output
    rep_dry_data = json.loads(res_rep_dry.output)
    assert rep_dry_data["mutated"] is False
    if os.name == "posix":
        assert stat.S_IMODE(sdb.stat().st_mode) == 0o644

    # 5. Live repair-permissions -> fixes managed dirs to 0700 and DBs/sidecars/backups to 0600, leaves unrelated untouched!
    res_rep = runner.invoke(app, ["research", "storage", "repair-permissions", "--config-dir", str(priv), "--json"])
    assert res_rep.exit_code == 0, res_rep.output
    rep_data = json.loads(res_rep.output)
    assert rep_data["after"]["permissions_ok"] is True
    if os.name == "posix":
        assert stat.S_IMODE(priv.stat().st_mode) == 0o700
        assert stat.S_IMODE(bak_dir.stat().st_mode) == 0o700
        assert stat.S_IMODE(sdb.stat().st_mode) == 0o600
        assert stat.S_IMODE(wal_file.stat().st_mode) == 0o600
        assert stat.S_IMODE(bak_sample.stat().st_mode) == 0o600
        # Non-recursive guarantee: unrelated sibling/nested files untouched!
        assert stat.S_IMODE(unrelated_dir.stat().st_mode) == 0o755
        assert stat.S_IMODE(unrelated_file.stat().st_mode) == 0o644
        assert stat.S_IMODE(nested_unrelated.stat().st_mode) == 0o755
        assert stat.S_IMODE(nested_file.stat().st_mode) == 0o644

    # 6. Preserves existing experiments on repeated init
    led = FL.ProspectiveLedgerStore(priv / "research_ledger.sqlite")
    hist_df, idx_df = SIM._make_synthetic_history_and_indices(date(2026, 12, 7))
    bdir = SIM._build_lightweight_synthetic_bundle(tmp_path / "b", hist_df, idx_df)
    bundle = RB7.load_and_validate_research_bundle(bdir)
    led.register_experiment(PR.build_experiment_from_bundle(bundle, experiment_id="KEEP_ME", name="Keep", dataset_sha256="x"))
    init_again = ST.init_storage(config_dir=priv)
    rdb_after = next(d for d in init_again["after"]["databases"] if d["label"] == "research_db")
    assert rdb_after["counts"]["experiments"] == 1
    assert len(led.list_experiments()) == 1

    # 7. Refuses overwriting existing corrupt DB
    bad_dir = tmp_path / "corrupt_cfg"
    bad_dir.mkdir()
    (bad_dir / "research_ledger.sqlite").write_bytes(b"NOT_SQLITE_HEADER")
    with pytest.raises(ST.StorageSafetyError, match="non-intact database"):
        ST.init_storage(config_dir=bad_dir)

    # 8. Refuses unsafe symlinks & foreign UID ownership
    sym_dir = tmp_path / "sym_cfg"
    sym_dir.mkdir()
    real_target = tmp_path / "target_file"
    real_target.write_text("x", encoding="utf-8")
    (sym_dir / "research_ledger.sqlite").symlink_to(real_target)
    with pytest.raises(ST.StorageSafetyError, match="unsafe symlink"):
        ST.repair_permissions(config_dir=sym_dir)

    if os.name == "posix":
        with pytest.raises(ST.StorageSafetyError, match="ownership conflict"):
            ST.repair_permissions(config_dir=priv, _getuid=lambda: os.getuid() + 12345)

    # 9. Documented non-POSIX advisory handling performs zero chmod and reports advisory note
    win_rep = ST.repair_permissions(config_dir=priv, _platform_name="nt")
    assert win_rep["posix_permissions_supported"] is False
    assert win_rep["platform"] == "non_posix_advisory"
    assert win_rep["advisory"] == "non_posix_acl_verification_required"
    assert win_rep["mutated"] is False

    # 10. Readiness CLI transition flow (initialized + 0600 + DRAFT -> FROZEN -> ACTIVE)
    from model_synth import make_ipos

    audit_pq = tmp_path / "audit_hist.parquet"
    LA.write_audited_training_parquet(make_ipos(n_per_year=8, years=[2024, 2025], seed=1), audit_pq)
    r_draft = runner.invoke(
        app,
        ["research", "readiness", "--config-dir", str(priv), "--bundle-dir", str(bdir), "--ipos-path", str(audit_pq), "--json"],
    )
    assert r_draft.exit_code == 0, r_draft.output
    rd_draft = json.loads(r_draft.output)
    assert rd_draft["ready_for_offline_simulation"] is True
    assert rd_draft["ready_for_experiment_registration"] is True
    assert rd_draft["ready_for_shadow_logging"] is False
    assert rd_draft["ready_for_live_collection"] is False
    assert rd_draft["operational_soak_complete"] is False

    led.transition_experiment_status("KEEP_ME", "FROZEN")
    led.transition_experiment_status("KEEP_ME", "ACTIVE")
    r_active = runner.invoke(
        app,
        ["research", "readiness", "--config-dir", str(priv), "--bundle-dir", str(bdir), "--ipos-path", str(audit_pq), "--json"],
    )
    assert r_active.exit_code == 0, r_active.output
    rd_active = json.loads(r_active.output)
    assert rd_active["ready_for_shadow_logging"] is True
    assert rd_active["ready_for_live_collection"] is False
    assert rd_active["operational_soak_complete"] is False
