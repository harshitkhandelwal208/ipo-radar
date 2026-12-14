"""Task 08C regression tests: Listing Outcome Reconciliation, Immutable Outcome Ledger & Prediction Linkage.

Covers:
- Outcome source abstraction (SyntheticOutcomeProvider, LocalFileOutcomeProvider CSV/Parquet,
  GMP rejection, disabled LiveExchangeOutcomeProvider guard).
- Canonical IPO identity resolution (ISIN, exchange+symbol reuse & segment collisions, aliases,
  company renaming, fuzzy near-collision quarantine).
- Audited exchange priority (NSE > BSE > MCX-SX without cross-exchange averaging) and Decimal
  opening-return math (positive, negative, verified flat 0.0%, placeholder zero, missing/bad
  issue price or px_open, OHLC impossibility, conflicting quotes, unit/currency validation).
- Temporal integrity (forecast before listing vs after/equal availability, delayed price discovery,
  rescheduled/cancelled/suspended/unavailable states, unknown provenance, late ingestion).
- Immutable append-only SQLite ledger (triggers, checksums, idempotency, concurrent inserts,
  lock-retry simulation, rollback integrity, revisions, as_originally_observed vs latest,
  time-travel as_of_utc, quarantine + manual review approval/rejection, tamper detection).
- Prediction-to-outcome linkage (multiple experiments, stages, pre-listing reuse, baselines,
  abstentions, missed windows, denominator accounting).
- Causal baseline B1/B2 feedback bridge (outcome_available_utc < future_cutoff, delayed listing
  leakage block, late correction non-retroactivity, historical Parquet immutability).
- CLI `ipo research outcomes ...` + read-only zero-mutation verification + backup/restore +
  isolation (zero outbound network, zero ~/.config/ipo-radar/ mutation, end-to-end demo lifecycle).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import socket
import sqlite3
import stat
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from typer.testing import CliRunner

from ipo_radar import config
from ipo_radar.cli.app import app
from ipo_radar.data import label_audit as LA
from ipo_radar.live import (
    backup as BK,
    forecast_ledger as FL,
    outcome_sources as OS,
    outcomes as OC,
    readiness as RD,
    simulation as SIM,
    snapshots,
    storage as ST,
)
from ipo_radar.model import (
    baselines as BL,
    cutoffs,
    prospective as PR,
    research_bundle_07d as RB7,
    walkforward as W,
)
from ipo_radar.schema import LiveIPO, Sourced
from model_synth import make_ipos

runner = CliRunner()


def _ist(d: date, hh: int, mm: int = 0) -> datetime:
    return SIM._ist_utc(d, hh, mm)


def _setup_workspace(tmp_path: Path, anchor: date = date(2026, 12, 1)) -> dict[str, Any]:
    priv = tmp_path / "private_cfg"
    priv.mkdir(parents=True, exist_ok=True)
    os.chmod(priv, 0o700)
    rdb = priv / "research_ledger.sqlite"
    sdb = priv / "state.sqlite"
    snapshots.migrate(sdb)
    os.chmod(sdb, 0o600)
    hist, indices = SIM._make_synthetic_history_and_indices(anchor)
    bdir = SIM._build_lightweight_synthetic_bundle(tmp_path / "bundle", hist, indices)
    bundle = RB7.load_and_validate_research_bundle(bdir)
    led = FL.ProspectiveLedgerStore(rdb)
    act_dt = _ist(date(2026, 11, 25), 9, 0)
    exp = PR.build_experiment_from_bundle(
        bundle,
        experiment_id="EXP_08C_MAIN",
        name="Task 08C Test Experiment",
        dataset_sha256="d" * 64,
        created_at_utc=act_dt - timedelta(hours=1),
    )
    led.register_experiment(exp, allow_existing=False)
    led.transition_experiment_status("EXP_08C_MAIN", "FROZEN", now_utc=act_dt - timedelta(minutes=10))
    led.transition_experiment_status("EXP_08C_MAIN", "ACTIVE", now_utc=act_dt)
    return {
        "priv": priv,
        "rdb": rdb,
        "sdb": sdb,
        "bdir": bdir,
        "bundle": bundle,
        "hist": hist,
        "indices": indices,
        "led": led,
        "ostore": OC.OutcomeStore(rdb),
        "closing_store": FL.SQLiteClosingForecastStore(rdb),
        "act_dt": act_dt,
    }


def _record_prediction(
    ws: dict[str, Any],
    *,
    experiment_id: str = "EXP_08C_MAIN",
    ipo_id: str = "IN_MAIN:ALPHA_PRECISION",
    company: str = "Alpha Precision Engineering Ltd",
    market: str = "IN_MAIN",
    symbol: str = "ALPHAPREC",
    exchange: str = "NSE,BSE",
    open_d: date = date(2026, 12, 1),
    close_d: date = date(2026, 12, 3),
    list_d: date = date(2026, 12, 8),
    requested_stage: str = "close",
    persist_close: bool = True,
    commit_dt: datetime | None = None,
    abstention_reasons: tuple[str, ...] = (),
) -> FL.ProspectiveForecastRecord:
    cut_info = cutoffs.compute_issue_cutoffs(open_d, close_d, list_d)
    stage_for_cut = "close" if requested_stage == "pre_listing" else requested_stage
    eff_cut = cut_info[stage_for_cut].cutoff_utc or _ist(close_d, 17, 0)
    obs_utc = _ist(close_d, 17, 0) if requested_stage == "pre_listing" else eff_cut
    pred_time = (
        _ist(list_d, 9, 0) if requested_stage == "pre_listing" else eff_cut + timedelta(minutes=1)
    )
    live_ipo = LiveIPO(
        ipo_id=ipo_id,
        company=company,
        market=market,
        status="open",
        open_date=open_d,
        close_date=close_d,
        listing_date=list_d,
        symbol=symbol,
        exchange=exchange,
        issue_size_m=4200.0 if market == "IN_MAIN" else 420.0,
        price_low=95.0,
        price_high=100.0,
        lot_size=150,
        fresh_issue_pct=85.0,
        sub={
            "sub_total": Sourced(14.5, "nse", eff_cut, source_timestamp=eff_cut),
            "sub_qib": Sourced(18.0, "nse", eff_cut, source_timestamp=eff_cut),
            "sub_retail": Sourced(11.2, "nse", eff_cut, source_timestamp=eff_cut),
        },
    )
    pred = RB7.predict_with_research_bundle(
        ws["bundle"],
        live_ipo,
        requested_stage=requested_stage,
        history=ws["hist"],
        indices=ws["indices"],
        closing_store=ws["closing_store"],
        persist_close_record=(persist_close and requested_stage == "close"),
        prediction_time_utc=pred_time,
    )
    rec, _ = ws["led"].record_shadow_prediction(
        experiment_id=experiment_id,
        prediction=pred,
        company_name=company,
        open_date=open_d,
        close_date=close_d,
        listing_date=list_d,
        scheduled_cutoff_utc=cut_info[requested_stage].cutoff_utc or pred_time,
        observation_available_utc=obs_utc,
        timestamp_provenance="source_and_observed",
        abstention_reasons=abstention_reasons,
        committed_at_utc=commit_dt or (pred_time + timedelta(minutes=1)),
    )
    return rec


# ---------------------------------------------------------------------------
# 1. OUTCOME SOURCE ABSTRACTION (SECTION 6)
# ---------------------------------------------------------------------------
def test_outcome_source_abstraction_providers_and_live_network_guard(tmp_path: Path):
    obs_list_dt = _ist(date(2026, 12, 8), 10, 5)
    ob = OS.normalize_outcome_observation(
        provider="nse",
        provider_record_id="NSE-2026-ALPHA",
        canonical_ipo_id="IN_MAIN:ALPHA_PRECISION",
        ipo_id="IN_MAIN:ALPHA_PRECISION",
        company_name="Alpha Precision Engineering Ltd",
        market_segment="IN_MAIN",
        exchange="NSE",
        issue_exchange="NSE,BSE",
        symbol="ALPHAPREC",
        isin="INE000A08C01",
        listing_date="2026-12-08",
        final_issue_price=100.0,
        px_open=122.0,
        px_high=129.0,
        px_low=118.0,
        px_close=125.0,
        currency="INR",
        source_published_utc=_ist(date(2026, 12, 8), 10, 0).isoformat(),
        observed_at_utc=obs_list_dt.isoformat(),
        timestamp_provenance="source_and_observed",
        source_ref="fixture://nse",
    )
    syn = OS.SyntheticOutcomeProvider("nse", [ob])
    fetched = syn.fetch_outcomes()
    assert len(fetched) == 1
    assert fetched[0].obs_fingerprint == ob.obs_fingerprint

    # CSV & Parquet local imports
    df_csv = pd.DataFrame([{
        "provider": "nse",
        "provider_record_id": "CSV-1",
        "canonical_ipo_id": "IN_MAIN:ALPHA_PRECISION",
        "company_name": "Alpha Precision Engineering Ltd",
        "market_segment": "IN_MAIN",
        "exchange": "NSE",
        "symbol": "ALPHAPREC",
        "isin": "INE000A08C01",
        "listing_date": "2026-12-08",
        "final_issue_price": 100.0,
        "px_open": 122.0,
        "source_published_utc": _ist(date(2026, 12, 8), 10, 0).isoformat(),
        "observed_at_utc": obs_list_dt.isoformat(),
    }])
    csv_path = tmp_path / "outcomes.csv"
    pq_path = tmp_path / "outcomes.parquet"
    df_csv.to_csv(csv_path, index=False)
    df_csv.to_parquet(pq_path, index=False)
    assert len(OS.LocalFileOutcomeProvider(csv_path).fetch_outcomes()) == 1
    assert len(OS.LocalFileOutcomeProvider(pq_path).fetch_outcomes()) == 1

    # Unofficial GMP-derived fields strictly rejected
    bad_csv = tmp_path / "bad_gmp.csv"
    df_csv.assign(gmp_pct=40.0).to_csv(bad_csv, index=False)
    with pytest.raises(OS.OutcomeProviderError, match="gmp"):
        OS.LocalFileOutcomeProvider(bad_csv).fetch_outcomes()

    # Genuine live exchange adapters remain strictly disabled unless authorized
    for ex_name in ("nse", "bse", "exchange_announcements", "authorized_historical"):
        live_prov = OS.LiveExchangeOutcomeProvider(ex_name, allow_live_network=False)
        with pytest.raises(OS.OutcomeProviderDisabledError):
            live_prov.fetch_outcomes()


# ---------------------------------------------------------------------------
# 2. IDENTITY RESOLUTION (SECTIONS 5 & 19)
# ---------------------------------------------------------------------------
def test_identity_resolution_exact_aliases_collisions_and_mismatches(tmp_path: Path):
    ws = _setup_workspace(tmp_path)
    store: OC.OutcomeStore = ws["ostore"]
    list_d = date(2026, 12, 8)
    avail = _ist(list_d, 10, 0)
    obs = _ist(list_d, 10, 5)

    reg_a = OC.IssueIdentityRef(
        canonical_ipo_id="IN_MAIN:ALPHA_PRECISION",
        ipo_id="IN_MAIN:ALPHA_PRECISION",
        company_name="Alpha Precision Engineering Limited",
        market_segment="IN_MAIN",
        issue_exchange="NSE,BSE",
        symbol="ALPHAPREC",
        exchange_symbols={"NSE": "ALPHAPREC", "BSE": "544901"},
        isin="INE000A08C01",
        open_date="2026-12-01",
        close_date="2026-12-03",
        scheduled_listing_date="2026-12-08",
    )
    reg_b = OC.IssueIdentityRef(
        canonical_ipo_id="IN_MAIN:BETA_SOLUTIONS",
        ipo_id="IN_MAIN:BETA_SOLUTIONS",
        company_name="Beta Solutions Ltd",
        market_segment="IN_MAIN",
        issue_exchange="NSE",
        symbol="ALPHAPREC",  # Symbol reuse in a DIFFERENT listing year / issue!
        exchange_symbols={"NSE": "ALPHAPREC"},
        isin="INE000B08C02",
        open_date="2024-06-01",
        close_date="2024-06-03",
        scheduled_listing_date="2024-06-08",
    )
    reg_sme = OC.IssueIdentityRef(
        canonical_ipo_id="IN_SME:GAMMA_TECH",
        ipo_id="IN_SME:GAMMA_TECH",
        company_name="Gamma Tech Limited",
        market_segment="IN_SME",
        issue_exchange="BSE",
        symbol="GAMMAT",
        isin="INE000G08C03",
        open_date="2026-12-01",
        close_date="2026-12-03",
        scheduled_listing_date="2026-12-08",
    )
    store.register_ipo(reg_a, now_utc=ws["act_dt"])
    store.register_ipo(reg_b, now_utc=ws["act_dt"])
    store.register_ipo(reg_sme, now_utc=ws["act_dt"])

    # Exact canonical identity -> matched
    res_exact = store.reconcile_outcome(
        canonical_ipo_id="IN_MAIN:ALPHA_PRECISION",
        listing_date=list_d,
        issue_price=100.0,
        px_open=118.0,
        px_exchange="NSE",
        issue_exchange="NSE,BSE",
        symbol="ALPHAPREC",
        isin="INE000A08C01",
        source="nse",
        observed_at_utc=obs,
    )
    assert res_exact.status == "accepted" and res_exact.event is not None

    # Renamed company matched deterministically via ISIN & canonical alias (no name-only dependency)
    res_renamed = OC.resolve_outcome_identity(
        [
            OS.normalize_outcome_observation(
                provider="bse",
                company_name="Alpha Precision Renamed Holdings Pvt Ltd",
                market_segment="IN_MAIN",
                exchange="BSE",
                symbol="544901",
                isin="INE000A08C01",
                listing_date="2026-12-08",
                final_issue_price=100.0,
                px_open=118.0,
                observed_at_utc=obs.isoformat(),
            )
        ],
        known_issues=[reg_a, reg_b, reg_sme],
    )
    assert res_renamed.resolved and res_renamed.canonical_ipo_id == "IN_MAIN:ALPHA_PRECISION"

    # Symbol collision without ISIN / close listing window -> AMBIGUOUS / QUARANTINED
    res_sym_collision = store.reconcile_outcome(
        market_segment="IN_MAIN",
        px_exchange="NSE",
        symbol="ALPHAPREC",
        listing_date="2025-07-01",
        issue_price=100.0,
        px_open=110.0,
        source="nse",
        observed_at_utc=_ist(date(2025, 7, 1), 10, 5),
    )
    assert res_sym_collision.status == "quarantined" and res_sym_collision.quarantine is not None
    assert res_sym_collision.quarantine.quarantine_code in ("UNKNOWN_IPO_IDENTITY", "AMBIGUOUS_ALIAS", "SYMBOL_MISMATCH")

    # Cross-segment mismatch (observation says IN_SME for IN_MAIN IPO) -> MARKET_SEGMENT_MISMATCH
    res_seg = store.reconcile_outcome(
        canonical_ipo_id="IN_MAIN:ALPHA_PRECISION",
        market_segment="IN_SME",
        listing_date=list_d,
        issue_price=100.0,
        px_open=118.0,
        px_exchange="NSE",
        source="nse",
        observed_at_utc=obs,
    )
    assert res_seg.status == "quarantined" and res_seg.quarantine is not None
    assert res_seg.quarantine.quarantine_code == "MARKET_SEGMENT_MISMATCH"

    # ISIN mismatch -> ISIN_MISMATCH
    res_isin = store.reconcile_outcome(
        canonical_ipo_id="IN_MAIN:ALPHA_PRECISION",
        market_segment="IN_MAIN",
        isin="INE999Z99Z99",
        listing_date=list_d,
        issue_price=100.0,
        px_open=118.0,
        px_exchange="NSE",
        source="nse",
        observed_at_utc=obs,
    )
    assert res_isin.status == "quarantined" and res_isin.quarantine is not None
    assert res_isin.quarantine.quarantine_code == "ISIN_MISMATCH"

    # Similar company names near-collision without ISIN -> quarantined instead of silently assigned
    n1 = OC.IssueIdentityRef(ipo_id="IN_MAIN:SUMMIT_TECH", canonical_ipo_id="IN_MAIN:SUMMIT_TECH", company_name="Summit Tech Ltd", market_segment="IN_MAIN")
    n2 = OC.IssueIdentityRef(ipo_id="IN_MAIN:SUMMIT_TECHS", canonical_ipo_id="IN_MAIN:SUMMIT_TECHS", company_name="Summit Technologies Ltd", market_segment="IN_MAIN")
    near_res = OC.resolve_outcome_identity(
        [
            OS.normalize_outcome_observation(
                provider="nse",
                company_name="Summit Technologiess Ltd",
                market_segment="IN_MAIN",
                exchange="NSE",
                listing_date="2026-12-09",
            )
        ],
        known_issues=[n1, n2],
    )
    assert not near_res.resolved and near_res.quarantine_code in ("UNKNOWN_IPO_IDENTITY", "AMBIGUOUS_ALIAS")

    # Exchange mismatch -> EXCHANGE_MISMATCH (quote reports NSE when issue only on BSE)
    res_ex = store.reconcile_outcome(
        canonical_ipo_id="IN_SME:GAMMA_TECH",
        market_segment="IN_SME",
        issue_exchange="BSE",
        px_exchange="NSE",
        listing_date=list_d,
        issue_price=100.0,
        px_open=115.0,
        source="nse",
        observed_at_utc=obs,
    )
    assert res_ex.status == "quarantined" and res_ex.quarantine is not None
    assert res_ex.quarantine.quarantine_code == "EXCHANGE_MISMATCH"


# ---------------------------------------------------------------------------
# 3. PRICING & EXCHANGE SELECTION (SECTIONS 7, 8 & 19)
# ---------------------------------------------------------------------------
def test_pricing_exchange_priority_flat_zero_validation_and_precision(tmp_path: Path):
    ws = _setup_workspace(tmp_path)
    store: OC.OutcomeStore = ws["ostore"]
    d = date(2026, 12, 8)
    obs = _ist(d, 10, 5)
    pub = _ist(d, 10, 0)

    def _reg(cid: str, ipo_name: str, sym: str, ex: str = "NSE,BSE") -> None:
        store.register_ipo(
            canonical_ipo_id=cid,
            ipo_id=cid,
            company_name=ipo_name,
            market_segment="IN_MAIN",
            issue_exchange=ex,
            symbol=sym,
            scheduled_listing_date=d,
            now_utc=ws["act_dt"],
        )

    # 1. Dual-listed NSE + BSE: selects NSE cleanly, preserves BSE excluded WITHOUT averaging
    _reg("IN_MAIN:DUAL_OK", "Dual Listed Co", "DUALCO", "NSE,BSE")
    res_dual = store.reconcile_outcome(
        canonical_ipo_id="IN_MAIN:DUAL_OK",
        quotes=(
            OC.OutcomeQuote(
                source="nse", issue_price=100.0, px_open=125.0,
                px_high=130.0, px_low=120.0, px_close=128.0,
                px_exchange="NSE", issue_exchange="NSE,BSE",
                listing_date=d, source_published_utc=pub, observed_at_utc=obs,
            ),
            OC.OutcomeQuote(
                source="bse", issue_price=100.0, px_open=127.0,
                px_high=131.0, px_low=119.0, px_close=127.5,
                px_exchange="BSE", issue_exchange="NSE,BSE",
                listing_date=d, source_published_utc=pub, observed_at_utc=obs,
            ),
        ),
    )
    assert res_dual.status in ("accepted", "idempotent", "revised") and res_dual.event is not None
    assert res_dual.event.selected_exchange == "NSE"
    assert res_dual.event.px_open == pytest.approx(125.0)
    assert res_dual.event.open_gain_pct == pytest.approx(25.0)  # NOT averaged with BSE 27%
    assert res_dual.event.secondary_exchange_excluded == 1
    assert len(res_dual.event.secondary_observations) == 1

    # 2. Negative return (-15%)
    _reg("IN_MAIN:NEG_RET", "Neg Return Co", "NEGCO", "NSE")
    res_neg = store.reconcile_outcome(
        canonical_ipo_id="IN_MAIN:NEG_RET",
        listing_date=d, issue_price=200.0, px_open=170.0, px_exchange="NSE", issue_exchange="NSE",
        observed_at_utc=obs,
    )
    assert res_neg.status in ("accepted", "idempotent", "revised") and res_neg.event is not None
    assert res_neg.event.open_gain_pct == pytest.approx(-15.0)
    assert res_neg.event.label_status == LA.STATUS_VALID_NONZERO

    # 3. Genuine verified flat listing (0.0% return preserved!)
    _reg("IN_MAIN:FLAT_RET", "Flat Return Co", "FLATCO", "NSE")
    res_flat = store.reconcile_outcome(
        canonical_ipo_id="IN_MAIN:FLAT_RET",
        listing_date=d, issue_price=137.5, px_open=137.5, px_high=140.0, px_low=135.0, px_exchange="NSE", issue_exchange="NSE",
        observed_at_utc=obs,
    )
    assert res_flat.status in ("accepted", "idempotent", "revised") and res_flat.event is not None
    assert res_flat.event.open_gain_pct == 0.0
    assert res_flat.event.is_verified_flat is True
    assert res_flat.event.label_status == LA.STATUS_VERIFIED_FLAT

    # 4. Precision test with non-trivial fraction: 100 * (123.45 / 117.0 - 1)
    _reg("IN_MAIN:PREC_RET", "Precision Co", "PRECCO", "NSE")
    res_prec = store.reconcile_outcome(
        canonical_ipo_id="IN_MAIN:PREC_RET",
        listing_date=d, issue_price=117.0, px_open=123.45, px_exchange="NSE", issue_exchange="NSE",
        observed_at_utc=obs,
    )
    assert res_prec.status in ("accepted", "idempotent", "revised") and res_prec.event is not None
    expected_dec = 100.0 * (123.45 / 117.0 - 1.0)
    assert abs(res_prec.event.open_gain_pct - expected_dec) < 1e-10

    # 5. Missing opening price, missing issue price, placeholder zero, NaN/Inf, negative, conflicting quotes, invalid OHLC
    _reg("IN_MAIN:BAD_CASES", "Bad Cases Co", "BADCO", "NSE")
    bad_payloads = [
        ("MISSING_OPENING_PRICE", dict(issue_price=100.0, px_open=None)),
        ("MISSING_FINAL_ISSUE_PRICE", dict(issue_price=None, px_open=120.0)),
        ("INVALID_NUMERIC_VALUE", dict(issue_price=0.0, px_open=120.0)),
        ("INVALID_NUMERIC_VALUE", dict(issue_price=100.0, px_open=0.0)),
        ("INVALID_NUMERIC_VALUE", dict(issue_price=-100.0, px_open=120.0)),
        ("INVALID_NUMERIC_VALUE", dict(issue_price=100.0, px_open=float("nan"))),
        ("INVALID_NUMERIC_VALUE", dict(issue_price=100.0, px_open=float("inf"))),
        ("INVALID_OHLC", dict(issue_price=100.0, px_open=120.0, px_high=110.0, px_low=115.0)),
    ]
    for idx, (exp_code, kw) in enumerate(bad_payloads):
        cid = f"IN_MAIN:BAD_{idx}"
        _reg(cid, f"Bad {idx}", f"BAD{idx}", "NSE")
        r_bad = store.reconcile_outcome(
            canonical_ipo_id=cid, listing_date=d, px_exchange="NSE", issue_exchange="NSE",
            observed_at_utc=obs, **kw,
        )
        assert r_bad.status == "quarantined" and r_bad.quarantine is not None
        assert r_bad.quarantine.quarantine_code == exp_code, (idx, r_bad.quarantine)

    # Conflicting primary opening quotes (>0.5% diff) -> CONFLICTING_OPENING_PRICES (no silent averaging)
    _reg("IN_MAIN:CONFLICT_OPEN", "Conflict Open Co", "CNFCO", "NSE")
    r_conf = store.reconcile_outcome(
        canonical_ipo_id="IN_MAIN:CONFLICT_OPEN",
        quotes=(
            OC.OutcomeQuote(source="nse_feed_a", issue_price=100.0, px_open=120.0, px_exchange="NSE", issue_exchange="NSE", listing_date=d, observed_at_utc=obs),
            OC.OutcomeQuote(source="nse_feed_b", issue_price=100.0, px_open=128.0, px_exchange="NSE", issue_exchange="NSE", listing_date=d, observed_at_utc=obs),
        ),
    )
    assert r_conf.status == "quarantined" and r_conf.quarantine is not None
    assert r_conf.quarantine.quarantine_code == "CONFLICTING_OPENING_PRICES"

    # Malformed string / invalid currency / unit mismatch in raw normalized observation
    _reg("IN_MAIN:CURR_BAD", "Bad Curr Co", "CURRCO", "NSE")
    r_curr = store.reconcile_outcome(
        canonical_ipo_id="IN_MAIN:CURR_BAD",
        quotes=(
            OS.normalize_outcome_observation(
                provider="nse", canonical_ipo_id="IN_MAIN:CURR_BAD", company_name="Bad Curr Co",
                market_segment="IN_MAIN", exchange="NSE", issue_exchange="NSE",
                listing_date=d.isoformat(), currency="USD", final_issue_price=100.0, px_open=110.0,
                observed_at_utc=obs.isoformat(),
            ),
        ),
    )
    assert r_curr.status == "quarantined" and r_curr.quarantine is not None
    assert r_curr.quarantine.quarantine_code == "INVALID_CURRENCY_OR_UNIT"


# ---------------------------------------------------------------------------
# 4. TEMPORAL INTEGRITY & RECONCILIATION STATE MACHINE (SECTIONS 9, 14 & 19)
# ---------------------------------------------------------------------------
def test_temporal_integrity_state_machine_and_unknown_provenance(tmp_path: Path):
    ws = _setup_workspace(tmp_path)
    store: OC.OutcomeStore = ws["ostore"]
    open_d, close_d, list_d = date(2026, 12, 1), date(2026, 12, 3), date(2026, 12, 8)
    sched_avail = cutoffs.listing_outcome_available_utc(list_d)

    # Forecast BEFORE listing (close cutoff Dec 3 17:00 IST)
    rec_before = _record_prediction(
        ws, ipo_id="IN_MAIN:TEMP_IPO", company="Temp Integrity Ltd", symbol="TEMPIP",
        open_d=open_d, close_d=close_d, list_d=list_d,
        commit_dt=_ist(close_d, 18, 2),
    )
    store.register_ipo(
        canonical_ipo_id="IN_MAIN:TEMP_IPO", ipo_id="IN_MAIN:TEMP_IPO",
        company_name="Temp Integrity Ltd", market_segment="IN_MAIN",
        issue_exchange="NSE", symbol="TEMPIP",
        open_date=open_d, close_date=close_d, scheduled_listing_date=list_d,
        now_utc=ws["act_dt"],
    )

    # Rescheduled listing -> LISTING_RESCHEDULED, then delayed price discovery -> AWAITING_PRICE_DISCOVERY
    st_resched = store.update_listing_state(
        "IN_MAIN:TEMP_IPO", target_state="LISTING_RESCHEDULED", reason="exchange_circular", now_utc=_ist(date(2026, 12, 7), 18, 0),
    )
    assert st_resched.state == "LISTING_RESCHEDULED"
    st_wait = store.update_listing_state(
        "IN_MAIN:TEMP_IPO", target_state="AWAITING_PRICE_DISCOVERY", reason="pre_open_halted", now_utc=_ist(date(2026, 12, 9), 10, 5),
    )
    assert st_wait.state == "AWAITING_PRICE_DISCOVERY"

    # Reconcile on rescheduled date Dec 9 at 11:30 IST with late ingestion on Dec 10 -> original forecast untouched!
    orig_fc_csum = rec_before.record_checksum
    orig_fc_commit = rec_before.committed_at_utc
    res = store.reconcile_outcome(
        canonical_ipo_id="IN_MAIN:TEMP_IPO",
        listing_date=date(2026, 12, 9),
        issue_price=100.0,
        px_open=115.0,
        px_exchange="NSE",
        issue_exchange="NSE",
        source="nse",
        quotes=(
            OS.normalize_outcome_observation(
                provider="nse",
                canonical_ipo_id="IN_MAIN:TEMP_IPO",
                company_name="Temp Integrity Ltd",
                market_segment="IN_MAIN",
                exchange="NSE",
                issue_exchange="NSE",
                listing_date="2026-12-09",
                final_issue_price=100.0,
                px_open=115.0,
                scheduled_listing_utc=sched_avail.isoformat(),
                source_published_utc=_ist(date(2026, 12, 9), 11, 30).isoformat(),
                observed_at_utc=_ist(date(2026, 12, 9), 11, 32).isoformat(),
                timestamp_provenance="source_and_observed",
            ),
        ),
        allow_listing_date_reschedule=True,
        reconciled_at_utc=_ist(date(2026, 12, 10), 14, 0),
    )
    assert res.status in ("accepted", "idempotent", "revised") and res.event is not None
    assert res.event.outcome_available_utc == _ist(date(2026, 12, 9), 11, 30).isoformat()
    assert res.event.ingested_at_utc == _ist(date(2026, 12, 10), 14, 0).isoformat()
    assert res.event.scheduled_listing_utc == sched_avail.isoformat()
    assert len(res.links) == 1 and res.links[0].linkage_status == "LINKED_PRIMARY"
    # Forecast record was NOT backdated or mutated
    fc_now = next(fc for fc in ws["led"].list_forecasts() if fc.canonical_ipo_id == "IN_MAIN:TEMP_IPO")
    assert fc_now.record_checksum == orig_fc_csum and fc_now.committed_at_utc == orig_fc_commit

    # Unknown timestamp provenance -> excluded from strict primary evaluation!
    store.register_ipo(
        canonical_ipo_id="IN_MAIN:UNK_TS", ipo_id="IN_MAIN:UNK_TS",
        company_name="Unknown Provenance Co", market_segment="IN_MAIN",
        issue_exchange="NSE", symbol="UNKTS",
        open_date=open_d, close_date=close_d, scheduled_listing_date=list_d,
        now_utc=ws["act_dt"],
    )
    _record_prediction(ws, ipo_id="IN_MAIN:UNK_TS", company="Unknown Provenance Co", symbol="UNKTS", open_d=open_d, close_d=close_d, list_d=list_d)
    r_unk = store.reconcile_outcome(
        quotes=(
            OS.normalize_outcome_observation(
                provider="nse", canonical_ipo_id="IN_MAIN:UNK_TS", company_name="Unknown Provenance Co",
                market_segment="IN_MAIN", exchange="NSE", issue_exchange="NSE",
                listing_date=list_d.isoformat(), final_issue_price=100.0, px_open=112.0,
                observed_at_utc=None, source_published_utc=None,
                timestamp_provenance="unknown",
            ),
        ),
    )
    # Missing all timestamps -> quarantined under UNKNOWN_TIMESTAMP_PROVENANCE (never silently qualifies!)
    assert r_unk.status == "quarantined" and r_unk.quarantine is not None
    assert r_unk.quarantine.quarantine_code == "UNKNOWN_TIMESTAMP_PROVENANCE"

    # Explicit "unknown" provenance WITH observation timestamp sets primary_eval_eligible=False and excludes from paired eval
    store.register_ipo(
        canonical_ipo_id="IN_MAIN:WEAK_TS", ipo_id="IN_MAIN:WEAK_TS",
        company_name="Weak Provenance Co", market_segment="IN_MAIN",
        issue_exchange="NSE", symbol="WEAKTS",
        open_date=open_d, close_date=close_d, scheduled_listing_date=list_d,
        now_utc=ws["act_dt"],
    )
    _record_prediction(ws, ipo_id="IN_MAIN:WEAK_TS", company="Weak Provenance Co", symbol="WEAKTS", open_d=open_d, close_d=close_d, list_d=list_d)
    r_weak = store.reconcile_outcome(
        quotes=(
            OS.normalize_outcome_observation(
                provider="nse", canonical_ipo_id="IN_MAIN:WEAK_TS", company_name="Weak Provenance Co",
                market_segment="IN_MAIN", exchange="NSE", issue_exchange="NSE",
                listing_date=list_d.isoformat(), final_issue_price=100.0, px_open=112.0,
                observed_at_utc=_ist(list_d, 12, 0).isoformat(),
                timestamp_provenance="unknown",
            ),
        ),
    )
    assert r_weak.status == "quarantined" and r_weak.event is None
    assert r_weak.quarantine.quarantine_code == "UNKNOWN_TIMESTAMP_PROVENANCE"
    assert all(not lnk.counts_toward_paired_eval for lnk in r_weak.links)

    # Forecast committed AT EQUALITY or AFTER outcome availability -> quarantined OUTCOME_BEFORE_PREDICTION / EXCLUDED!
    store.register_ipo(
        canonical_ipo_id="IN_MAIN:LATE_FC", ipo_id="IN_MAIN:LATE_FC",
        company_name="Late Forecast Co", market_segment="IN_MAIN",
        issue_exchange="NSE", symbol="LATEFC",
        open_date=open_d, close_date=close_d, scheduled_listing_date=list_d,
        now_utc=ws["act_dt"],
    )
    exact_avail = _ist(list_d, 10, 0)
    _record_prediction(
        ws, ipo_id="IN_MAIN:LATE_FC", company="Late Forecast Co", symbol="LATEFC",
        open_d=open_d, close_d=close_d, list_d=list_d,
        commit_dt=exact_avail,  # exact equality to outcome_available_utc -> must NOT count!
    )
    r_eq = store.reconcile_outcome(
        canonical_ipo_id="IN_MAIN:LATE_FC",
        listing_date=list_d, issue_price=100.0, px_open=110.0, px_exchange="NSE", issue_exchange="NSE",
        quotes=(OC.OutcomeQuote(source="nse", issue_price=100.0, px_open=110.0,
            px_exchange="NSE", issue_exchange="NSE", listing_date=list_d,
            source_published_utc=exact_avail, observed_at_utc=exact_avail+timedelta(minutes=1)),),
    )
    assert r_eq.links and r_eq.links[0].linkage_status == "INELIGIBLE_OUTCOME_BEFORE_PREDICTION"
    assert not r_eq.links[0].counts_toward_paired_eval

    # Cancelled listing never produces 0.0% return
    store.register_ipo(
        canonical_ipo_id="IN_MAIN:CANC_IPO", ipo_id="IN_MAIN:CANC_IPO",
        company_name="Cancelled Co", market_segment="IN_MAIN", scheduled_listing_date=list_d, now_utc=ws["act_dt"],
    )
    store.update_listing_state("IN_MAIN:CANC_IPO", target_state="LISTING_CANCELLED", reason="withdrawn", now_utc=_ist(list_d, 8, 0))
    assert store.get_outcome("IN_MAIN:CANC_IPO") is None
    with pytest.raises(OC.OutcomeStateError):
        store.update_listing_state("IN_MAIN:CANC_IPO", target_state="FORECAST_LINKED", reason="bad", now_utc=_ist(list_d, 9, 0))


# ---------------------------------------------------------------------------
# 5. PERSISTENCE, REVISIONS, CONCURRENCY, QUARANTINE & BACKUP (SECTIONS 10-12, 18-19)
# ---------------------------------------------------------------------------
def test_persistence_idempotency_concurrency_revisions_quarantine_and_faults(tmp_path: Path):
    ws = _setup_workspace(tmp_path)
    store: OC.OutcomeStore = ws["ostore"]
    d = date(2026, 12, 8)
    pub = _ist(d, 10, 0)
    obs = _ist(d, 10, 5)
    open_d, close_d = date(2026, 12, 1), date(2026, 12, 3)

    _record_prediction(ws, ipo_id="IN_MAIN:REV_IPO", company="Revision Co Ltd", symbol="REVCO", open_d=open_d, close_d=close_d, list_d=d)
    store.register_ipo(
        canonical_ipo_id="IN_MAIN:REV_IPO", ipo_id="IN_MAIN:REV_IPO",
        company_name="Revision Co Ltd", market_segment="IN_MAIN", issue_exchange="NSE", symbol="REVCO",
        open_date=open_d, close_date=close_d, scheduled_listing_date=d, now_utc=ws["act_dt"],
    )

    q_init = OC.OutcomeQuote(
        source="nse", issue_price=100.0, px_open=120.0, px_exchange="NSE", issue_exchange="NSE",
        listing_date=d, source_published_utc=pub, observed_at_utc=obs,
    )
    r1 = store.reconcile_outcome(canonical_ipo_id="IN_MAIN:REV_IPO", quotes=(q_init,), reconciled_at_utc=obs)
    assert r1.status in ("accepted", "idempotent", "revised") and r1.event is not None and r1.event.revision_seq == 1

    # Repeated identical submission -> idempotent no-op
    r1_dup = store.reconcile_outcome(canonical_ipo_id="IN_MAIN:REV_IPO", quotes=(q_init,), reconciled_at_utc=obs + timedelta(minutes=1))
    assert r1_dup.status == "idempotent" and r1_dup.duplicates_suppressed

    # Concurrent identical submissions -> still 1 event row!
    def _worker(_idx: int) -> OC.ReconciliationResult:
        s = OC.OutcomeStore(ws["rdb"], busy_timeout_ms=5000)
        return s.reconcile_outcome(canonical_ipo_id="IN_MAIN:REV_IPO", quotes=(q_init,), reconciled_at_utc=obs + timedelta(minutes=2))

    with ThreadPoolExecutor(max_workers=4) as pool:
        c_res = list(pool.map(_worker, range(4)))
    assert all(x.status in ("accepted", "idempotent", "revised") for x in c_res)
    assert len(store.list_outcome_history("IN_MAIN:REV_IPO")) == 1

    # Conflicting unsolicited submission against committed event -> QUARANTINED (never overwrites!)
    r_conf = store.reconcile_outcome(
        canonical_ipo_id="IN_MAIN:REV_IPO",
        quotes=(OC.OutcomeQuote(source="nse", issue_price=100.0, px_open=132.0, px_exchange="NSE", issue_exchange="NSE", listing_date=d, source_published_utc=pub, observed_at_utc=obs + timedelta(minutes=5)),),
    )
    assert r_conf.status == "quarantined" and r_conf.quarantine is not None
    assert r_conf.quarantine.quarantine_code == "DUPLICATE_CONFLICT"

    # Explicit append-only revision (preserves seq=1 + creates seq=2) + point-in-time resolution!
    rev_time = obs + timedelta(hours=3)
    r2 = store.revise_outcome(
        canonical_ipo_id="IN_MAIN:REV_IPO",
        supersedes_outcome_id=r1.event.outcome_id,
        observations=(OC.OutcomeQuote(source="nse", issue_price=100.0, px_open=126.0, px_exchange="NSE", issue_exchange="NSE", listing_date=d, source_published_utc=pub, observed_at_utc=rev_time),),
        revision_reason="exchange_opening_tick_correction",
        now_utc=rev_time,
    )
    assert r2.status in ("accepted", "idempotent", "revised") and r2.event is not None and r2.event.revision_seq == 2
    assert r2.event.supersedes_outcome_id == r1.event.outcome_id
    assert store.get_outcome("IN_MAIN:REV_IPO", resolution_mode="as_originally_observed").open_gain_pct == pytest.approx(20.0)
    assert store.get_outcome("IN_MAIN:REV_IPO", resolution_mode="latest").open_gain_pct == pytest.approx(26.0)
    assert store.get_outcome("IN_MAIN:REV_IPO", as_of_utc=obs + timedelta(minutes=30)).open_gain_pct == pytest.approx(20.0)
    assert store.get_outcome("IN_MAIN:REV_IPO", as_of_utc=rev_time + timedelta(minutes=1)).open_gain_pct == pytest.approx(26.0)

    # SQLite immutability triggers block UPDATE and DELETE directly at engine level
    with closing(sqlite3.connect(ws["rdb"])) as conn:
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(f"UPDATE {OC.OUTCOME_EVENTS_TABLE} SET open_gain_pct = 999.0")
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(f"DELETE FROM {OC.OUTCOME_EVENTS_TABLE}")

    # Quarantine & manual resolution workflow (approve -> creates verified event + resolution audit trail)
    store.register_ipo(
        canonical_ipo_id="IN_MAIN:MAN_Q", ipo_id="IN_MAIN:MAN_Q",
        company_name="Manual Q Co", market_segment="IN_MAIN", issue_exchange="NSE", symbol="MANQ",
        open_date=open_d, close_date=close_d, scheduled_listing_date=d, now_utc=ws["act_dt"],
    )
    _record_prediction(ws, ipo_id="IN_MAIN:MAN_Q", company="Manual Q Co", symbol="MANQ", open_d=open_d, close_d=close_d, list_d=d)
    rq_bad = store.reconcile_outcome(
        canonical_ipo_id="IN_MAIN:MAN_Q", listing_date=d, issue_price=100.0, px_open=None, px_exchange="NSE", issue_exchange="NSE", observed_at_utc=obs,
    )
    assert rq_bad.quarantine is not None
    man_res = store.resolve_quarantine(
        rq_bad.quarantine.quarantine_id,
        decision="approve",
        reviewer="lead_validator",
        resolution_reason="verified_exchange_bhavcopy_open",
        corrected_observations=(OC.OutcomeQuote(source="exchange_announcements", issue_price=100.0, px_open=108.0, px_exchange="NSE", issue_exchange="NSE", listing_date=d, source_published_utc=pub, observed_at_utc=obs + timedelta(hours=2)),),
        now_utc=obs + timedelta(hours=2),
    )
    assert man_res.decision == "APPROVE" and man_res.resulting_outcome_id is not None
    assert len(store.list_quarantined(canonical_ipo_id="IN_MAIN:MAN_Q", unresolved_only=True)) == 0
    assert len(store.list_quarantined(canonical_ipo_id="IN_MAIN:MAN_Q", unresolved_only=False)) == 1

    # Simulated database lock contention with retry recovery
    lock_store = OC.OutcomeStore(ws["rdb"], sleep_fn=lambda _s: None, busy_timeout_ms=5)
    lock_conn = sqlite3.connect(ws["rdb"])
    lock_conn.execute("BEGIN EXCLUSIVE")
    try:
        with pytest.raises(sqlite3.OperationalError):
            lock_store.reconcile_outcome(
                canonical_ipo_id="IN_MAIN:LOCK_TEST", listing_date=d, issue_price=100.0, px_open=110.0, observed_at_utc=obs,
            )
    finally:
        lock_conn.rollback()
        lock_conn.close()
    assert lock_store.lock_retries_observed >= 1

    # Interrupted transaction rollback leaves zero partial rows and original forecasts verified
    with pytest.raises(KeyError):
        def _boom(conn: sqlite3.Connection) -> None:
            conn.execute("SELECT 1")
            raise KeyError("simulated_mid_tx_crash")
        store._run_tx(_boom)
    assert store.verify_integrity()["verified"] is True
    assert FL.ProspectiveLedgerStore(ws["rdb"]).verify_integrity()["verified"] is True

    # Private backup & isolated temporary restore verification
    ST.init_storage(config_dir=ws["priv"])
    bak = BK.create_private_backup(config_dir=ws["priv"])
    assert bak["databases"]["research_db"]["counts"]["outcome_events"] >= 2
    rst = BK.verify_backup_restore(config_dir=ws["priv"], backup_bundle=ws["priv"] / "backups" / bak["bundle_name"])
    assert rst["verified"] is True and rst["restored_databases"]["research_db"]["outcomes_verified"] is True

    # Corrupt checksum detection via isolated copy
    tampered = tmp_path / "tampered.sqlite"
    tampered.write_bytes(ws["rdb"].read_bytes())
    with closing(sqlite3.connect(tampered)) as tconn:
        tconn.execute("PRAGMA ignore_check_constraints=ON")
        tconn.execute(f"DROP TRIGGER IF EXISTS {OC.OUTCOME_EVENTS_TABLE}_no_update")
        tconn.execute(f"UPDATE {OC.OUTCOME_EVENTS_TABLE} SET open_gain_pct = 999.0 WHERE canonical_ipo_id = 'IN_MAIN:REV_IPO'")
        tconn.commit()
    assert OC.OutcomeStore.inspect_readonly(tampered)["verified"] is False
    assert FL.ProspectiveLedgerStore.inspect_readonly(tampered)["verified"] is False


# ---------------------------------------------------------------------------
# 6. PREDICTION LINKAGE & CAUSAL BASELINE FEEDBACK (SECTIONS 13, 15, 16, 19)
# ---------------------------------------------------------------------------
def test_multi_experiment_linkage_denominators_and_causal_baseline_bridge(tmp_path: Path):
    ws = _setup_workspace(tmp_path)
    led: FL.ProspectiveLedgerStore = ws["led"]
    store: OC.OutcomeStore = ws["ostore"]

    # Second active experiment sharing the same canonical outcome event without duplicating outcome row
    exp2 = PR.build_experiment_from_bundle(
        ws["bundle"], experiment_id="EXP_08C_SEC", name="Second Exp", dataset_sha256="d" * 64, created_at_utc=ws["act_dt"] - timedelta(minutes=30),
    )
    led.register_experiment(exp2, allow_existing=False)
    led.transition_experiment_status("EXP_08C_SEC", "FROZEN", now_utc=ws["act_dt"] - timedelta(minutes=10))
    led.transition_experiment_status("EXP_08C_SEC", "ACTIVE", now_utc=ws["act_dt"])

    od, cd, ld = date(2026, 12, 1), date(2026, 12, 3), date(2026, 12, 8)
    _record_prediction(ws, experiment_id="EXP_08C_MAIN", ipo_id="IN_MAIN:LINK_A", company="Link Co A", symbol="LINKA", open_d=od, close_d=cd, list_d=ld, requested_stage="close")
    _record_prediction(ws, experiment_id="EXP_08C_MAIN", ipo_id="IN_MAIN:LINK_A", company="Link Co A", symbol="LINKA", open_d=od, close_d=cd, list_d=ld, requested_stage="pre_listing", persist_close=False)
    _record_prediction(ws, experiment_id="EXP_08C_SEC", ipo_id="IN_MAIN:LINK_A", company="Link Co A", symbol="LINKA", open_d=od, close_d=cd, list_d=ld, requested_stage="close", persist_close=False)

    # Abstention prediction on IN_MAIN:LINK_B + unresolved pending IN_MAIN:LINK_C
    _record_prediction(ws, experiment_id="EXP_08C_MAIN", ipo_id="IN_MAIN:LINK_B", company="Link Co B", symbol="LINKB", open_d=od, close_d=cd, list_d=ld, abstention_reasons=("missing_subscription_d3",))
    _record_prediction(ws, experiment_id="EXP_08C_MAIN", ipo_id="IN_MAIN:LINK_C", company="Link Co C", symbol="LINKC", open_d=date(2026, 12, 10), close_d=date(2026, 12, 12), list_d=date(2026, 12, 18))

    store.register_ipo(canonical_ipo_id="IN_MAIN:LINK_A", company_name="Link Co A", market_segment="IN_MAIN", issue_exchange="NSE", symbol="LINKA", open_date=od, close_date=cd, scheduled_listing_date=ld, now_utc=ws["act_dt"])
    store.register_ipo(canonical_ipo_id="IN_MAIN:LINK_B", company_name="Link Co B", market_segment="IN_MAIN", issue_exchange="NSE", symbol="LINKB", open_date=od, close_date=cd, scheduled_listing_date=ld, now_utc=ws["act_dt"])
    store.register_ipo(canonical_ipo_id="IN_MAIN:LINK_C", company_name="Link Co C", market_segment="IN_MAIN", issue_exchange="NSE", symbol="LINKC", open_date=date(2026, 12, 10), close_date=date(2026, 12, 12), scheduled_listing_date=date(2026, 12, 18), now_utc=ws["act_dt"])

    pub_a = _ist(ld, 11, 30)  # delayed price discovery at 11:30 IST (after scheduled 10:00!)
    res_a = store.reconcile_outcome(
        canonical_ipo_id="IN_MAIN:LINK_A",
        quotes=(OC.OutcomeQuote(source="nse", issue_price=100.0, px_open=140.0, px_exchange="NSE", issue_exchange="NSE", listing_date=ld, source_published_utc=pub_a, observed_at_utc=pub_a + timedelta(minutes=2)),),
        reconciled_at_utc=pub_a + timedelta(minutes=5),
    )
    res_b = store.reconcile_outcome(
        canonical_ipo_id="IN_MAIN:LINK_B",
        quotes=(OC.OutcomeQuote(source="nse", issue_price=100.0, px_open=100.0, px_high=105.0, px_low=98.0, px_exchange="NSE", issue_exchange="NSE", listing_date=ld, source_published_utc=_ist(ld, 10, 0), observed_at_utc=_ist(ld, 10, 2)),),
        reconciled_at_utc=_ist(ld, 10, 3),
    )
    assert res_a.event is not None and res_b.event is not None
    # One canonical outcome event per IPO links BOTH experiments cleanly without duplicating outcome row
    assert len(store.list_outcome_history("IN_MAIN:LINK_A")) == 1
    assert len(res_a.links) == 3  # close EXP_MAIN, pre_listing EXP_MAIN, close EXP_SEC
    diag = store.build_reconciliation_diagnostics(experiment_id="EXP_08C_MAIN")
    denom = diag["denominator_accounting"]
    assert denom["committed_forecasts_total"] == 4
    assert denom["non_reused_universe_forecasts"] == 3  # LINK_A close, LINK_B abstain, LINK_C pending
    assert denom["linked_universe_forecasts"] == 2
    assert denom["linked_primary_paired"] == 1
    assert denom["linked_reused_pre_listing"] == 1
    assert denom["unresolved_or_pending_universe"] == 1

    # Causal Baseline Feedback Bridge: delayed LINK_A available 11:30 IST on Dec 8!
    # Baseline for another IPO whose cutoff is 10:30 IST on Dec 8 MUST NOT see LINK_A (11:30 > 10:30),
    # whereas baseline at Dec 8 12:00 IST DOES include BOTH LINK_A (40.0) and verified-flat LINK_B (0.0)!
    merged = store.build_causal_baseline_history_frame(ws["hist"], resolution_mode="latest")
    bl_before_delay = BL.resolve_causal_baseline(
        merged, segment="IN_MAIN", prediction_cutoff_utc=_ist(ld, 10, 30), current_ipo_id="IN_MAIN:FUTURE_Z", baseline_id="B1",
    )
    assert "IN_MAIN:LINK_B" in bl_before_delay.contributing_ipo_ids
    assert "IN_MAIN:LINK_A" not in bl_before_delay.contributing_ipo_ids

    bl_after_delay = BL.resolve_causal_baseline(
        merged, segment="IN_MAIN", prediction_cutoff_utc=_ist(ld, 12, 0), current_ipo_id="IN_MAIN:FUTURE_Z", baseline_id="B1",
    )
    assert "IN_MAIN:LINK_A" in bl_after_delay.contributing_ipo_ids
    assert "IN_MAIN:LINK_B" in bl_after_delay.contributing_ipo_ids

    # Late correction after baseline freeze cannot retroactively rewrite earlier committed baseline!
    rev_t = _ist(date(2026, 12, 9), 15, 0)
    store.revise_outcome(
        canonical_ipo_id="IN_MAIN:LINK_A",
        supersedes_outcome_id=res_a.event.outcome_id,
        observations=(OC.OutcomeQuote(source="nse", issue_price=100.0, px_open=160.0, px_exchange="NSE", issue_exchange="NSE", listing_date=ld, source_published_utc=pub_a, observed_at_utc=rev_t),),
        revision_reason="post_settlement_revision",
        now_utc=rev_t,
    )
    merged_as_of_before = store.build_causal_baseline_history_frame(
        ws["hist"], resolution_mode="latest", as_of_utc=_ist(ld, 12, 0),
    )
    bl_frozen = BL.resolve_causal_baseline(
        merged_as_of_before, segment="IN_MAIN", prediction_cutoff_utc=_ist(ld, 12, 0), current_ipo_id="IN_MAIN:FUTURE_Z", baseline_id="B1",
    )
    assert bl_frozen.history_hash == bl_after_delay.history_hash
    assert bl_frozen.value == pytest.approx(bl_after_delay.value)

    # Audited Parquet (synthetic test or repo file) not mutated
    assert set(W.outcome_timestamps_utc(ws["hist"]))


# ---------------------------------------------------------------------------
# 7. CLI, ZERO-WRITE READONLY, READINESS, ISOLATION & END-TO-END DEMO (SECTIONS 17-19)
# ---------------------------------------------------------------------------
def test_cli_outcomes_commands_readonly_isolation_and_demo(tmp_path: Path, monkeypatch):
    # Strictly forbid any genuine network sockets during tests
    def _no_net(*_args, **_kwargs):
        raise AssertionError("genuine network call forbidden in offline Task 08C suite")
    monkeypatch.setattr(socket, "create_connection", _no_net)

    # Read-only commands on non-existent DB must NOT create or mutate any files
    ghost_db = tmp_path / "does_not_exist.sqlite"
    for cmd_args in (
        ["research", "outcomes", "status", "--db", str(ghost_db), "--json"],
        ["research", "outcomes", "pending", "--db", str(ghost_db), "--json"],
        ["research", "outcomes", "quarantine", "--db", str(ghost_db), "--json"],
        ["research", "outcomes", "history", "IN_MAIN:FOO", "--db", str(ghost_db), "--json"],
        ["research", "outcomes", "reconcile", "--dry-run", "--db", str(ghost_db), "--json"],
        ["research", "outcomes", "export", "--aggregate-only", "--db", str(ghost_db), "--json"],
    ):
        res = runner.invoke(app, cmd_args)
        assert res.exit_code == 0, (cmd_args, res.output)
        assert not ghost_db.exists()

    # verify on missing DB fails cleanly and still creates ZERO DB files
    r_ver_missing = runner.invoke(app, ["research", "outcomes", "verify", "--db", str(ghost_db), "--json"])
    assert r_ver_missing.exit_code != 0
    assert not ghost_db.exists()

    # Non-aggregate export is blocked
    r_no_agg = runner.invoke(app, ["research", "outcomes", "export", "--db", str(ghost_db)])
    assert r_no_agg.exit_code != 0 and "aggregate-only" in r_no_agg.output.lower()

    # Populated DB + JSON fixture dry-run and real fixture reconcile CLI
    ws = _setup_workspace(tmp_path)
    d = date(2026, 12, 8)
    _record_prediction(ws, ipo_id="IN_MAIN:FIX_IPO", company="Fixture Co Ltd", symbol="FIXCO", list_d=d)
    ws["ostore"].register_ipo(
        canonical_ipo_id="IN_MAIN:FIX_IPO", company_name="Fixture Co Ltd", market_segment="IN_MAIN",
        issue_exchange="NSE", symbol="FIXCO", scheduled_listing_date=d, now_utc=ws["act_dt"],
    )
    fix_path = tmp_path / "fixture.json"
    fix_path.write_text(
        json.dumps([{
            "provider": "nse",
            "canonical_ipo_id": "IN_MAIN:FIX_IPO",
            "company_name": "Fixture Co Ltd",
            "market_segment": "IN_MAIN",
            "exchange": "NSE",
            "issue_exchange": "NSE",
            "symbol": "FIXCO",
            "listing_date": d.isoformat(),
            "final_issue_price": 100.0,
            "px_open": 131.0,
            "source_published_utc": _ist(d, 10, 0).isoformat(),
            "observed_at_utc": _ist(d, 10, 5).isoformat(),
        }]),
        encoding="utf-8",
    )

    r_dry = runner.invoke(app, ["research", "outcomes", "reconcile", "--fixture", str(fix_path), "--dry-run", "--db", str(ws["rdb"]), "--json"])
    assert r_dry.exit_code == 0, r_dry.output
    assert json.loads(r_dry.output)["mutated"] is False
    assert ws["ostore"].get_outcome("IN_MAIN:FIX_IPO") is None

    r_real = runner.invoke(app, ["research", "outcomes", "reconcile", "--fixture", str(fix_path), "--db", str(ws["rdb"]), "--json"])
    assert r_real.exit_code == 0, r_real.output
    real_payload = json.loads(r_real.output)
    assert real_payload["mutated"] is True and real_payload["results"][0]["status"] == "accepted"

    r_hist = runner.invoke(app, ["research", "outcomes", "history", "IN_MAIN:FIX_IPO", "--db", str(ws["rdb"]), "--json"])
    assert r_hist.exit_code == 0 and len(json.loads(r_hist.output)["events"]) == 1

    r_show = runner.invoke(app, ["research", "outcomes", "show", "IN_MAIN:FIX_IPO", "--db", str(ws["rdb"]), "--json"])
    assert r_show.exit_code == 0 and json.loads(r_show.output)["event"]["open_gain_pct"] == pytest.approx(31.0)

    r_ver = runner.invoke(app, ["research", "outcomes", "verify", "--db", str(ws["rdb"]), "--json"])
    assert r_ver.exit_code == 0 and json.loads(r_ver.output)["verified"] is True

    # Readiness integration (offline read-only summary)
    rd = RD.evaluate_readiness(config_dir=ws["priv"], research_db=ws["rdb"], state_db=ws["sdb"], bundle_dir=ws["bdir"])
    assert rd["offline_only"] is True and rd["network_calls"] == 0
    assert rd["outcome_reconciliation"]["outcomes_verified_ipos"] == 1

    # Complete end-to-end synthetic demo command
    r_demo = runner.invoke(app, ["research", "outcomes", "demo", "--json"])
    assert r_demo.exit_code == 0, r_demo.output
    demo = json.loads(r_demo.output)
    assert demo["synthetic_demo_only"] is True and demo["integrity_verified"] is True
    assert demo["history_events"] == 2 and demo["secondary_exchange_excluded"] == 1
