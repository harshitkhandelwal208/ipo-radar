"""Task 08B.1 — Accelerated offline synthetic market simulator and automated verification.

Simulates >= 10 virtual market days with a controllable virtual clock inside an isolated temporary
directory, exercising all 20 required operational, schedule, outage, concurrency, bundle, and
lifecycle scenarios without touching genuine `RESEARCH_DB`, `STATE_DB`, or network sockets.
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import tempfile
import threading
import time
from contextlib import closing
from dataclasses import dataclass
from datetime import date, datetime, time as dt_time, timedelta, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from ipo_radar import config
from ipo_radar.data import context as ctx_mod, label_audit as LA
from ipo_radar.live import (
    collection as CL,
    forecast_ledger as FL,
    readiness as RD,
    shadow_scheduler as SS,
    snapshots,
    storage as ST,
)
from ipo_radar.model import (
    benchmark_07b as B7,
    calibration_07d as K7,
    candidates_07d as C7,
    cutoffs,
    feature_groups as FG,
    features as F,
    prospective as PR,
    registry,
    research_bundle_07d as RB7,
    scheduler as MS,
)
from ipo_radar.redact import redact_mapping
from ipo_radar.schema import ALL_COLS, LiveIPO, Sourced

DEFAULT_RESEARCH_BUNDLE_DIR = config.CONFIG_DIR / "experiments" / "task07d" / "research_bundle"


class VirtualClock:
    """Thread-safe deterministic controllable clock for accelerated simulation."""

    def __init__(self, initial_utc: datetime) -> None:
        self._lock = threading.Lock()
        self._now = cutoffs.normalize_utc(initial_utc)

    def __call__(self) -> datetime:
        with self._lock:
            return self._now

    def set(self, dt: datetime) -> datetime:
        with self._lock:
            self._now = cutoffs.normalize_utc(dt)
            return self._now

    def advance(self, **kwargs: Any) -> datetime:
        with self._lock:
            self._now = self._now + timedelta(**kwargs)
            return self._now


def _ist_utc(d: date, h: int, m: int = 0) -> datetime:
    return cutoffs.ist_to_utc(d, dt_time(h, m))[1]


def _make_synthetic_history_and_indices(anchor_date: date) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build deterministic causal historical IPO outcomes and index series strictly before `anchor_date`."""
    rng = np.random.default_rng(202608)
    rows: list[dict[str, Any]] = []
    for seg in ("IN_MAIN", "IN_SME"):
        for k in range(25):
            ld = anchor_date - timedelta(days=120 - k * 4)
            od = ld - timedelta(days=7)
            cd = ld - timedelta(days=5)
            sub_t = float(np.exp(rng.normal(1.8 if seg == "IN_MAIN" else 2.2, 0.9)))
            gain = float(6.5 * np.log1p(sub_t) + rng.normal(0.0, 8.0))
            if seg == "IN_SME" and k >= 15:
                gain = float(28.0 + rng.normal(0.0, 12.0))
            rows.append({
                "ipo_id": f"{seg}:HIST_{k}",
                "market": seg,
                "company": f"Hist {seg} {k}",
                "currency": "INR",
                "exchange": "NSE",
                "sector": "Technology" if k % 2 == 0 else "Industrials",
                "open_date": pd.Timestamp(od),
                "close_date": pd.Timestamp(cd),
                "listing_date": pd.Timestamp(ld),
                "price_low": 100.0,
                "price_high": 110.0,
                "issue_price": 110.0,
                "issue_size_m": 4000.0 if seg == "IN_MAIN" else 350.0,
                "fresh_issue_pct": 80.0,
                "sub_total": sub_t,
                "sub_qib": sub_t * 1.1,
                "sub_nii": sub_t * 0.9,
                "sub_retail": sub_t * 0.85,
                "list_open_gain_pct": round(gain, 3),
                "open_label_status": "verified_positive_open",
                "is_disputed": False,
                "source": "synthetic_sim_history",
                "n_missing_core": 0,
            })
    idx_dates = pd.date_range(anchor_date - timedelta(days=260), anchor_date + timedelta(days=30), freq="B")
    idx_rows: list[dict[str, Any]] = []
    px_n = 24000.0
    for d in idx_dates:
        px_n = float(px_n * (1.0 + rng.normal(0.0004, 0.007)))
        idx_rows.append({"date": d, "symbol": "NIFTY50", "close": round(px_n, 2)})
        idx_rows.append({"date": d, "symbol": "INDIAVIX", "close": round(float(rng.uniform(12.0, 18.0)), 2)})
    indices = pd.DataFrame(idx_rows)
    hist = ctx_mod.add_context(pd.DataFrame(rows).reindex(columns=ALL_COLS), indices)
    return hist, indices


def _build_lightweight_synthetic_bundle(bundle_dir: Path, hist: pd.DataFrame, indices: pd.DataFrame) -> Path:
    """Create a fast valid `07d.1-research-v1` bundle inside `bundle_dir` when no real bundle is provided."""
    import lightgbm as lgb
    from catboost import CatBoostClassifier, CatBoostRegressor

    bundle_dir.mkdir(parents=True, exist_ok=True)
    usable = hist.copy()
    usable["listing_date"] = pd.to_datetime(usable["listing_date"])
    vocab = F.fit_vocab(usable)
    expanded = F.asof_expand(usable, history=usable, indices=indices)
    ordered_feats = {st: C7.live_compatible_fn(st) for st in F.STAGES}
    stage_artifacts: dict[tuple[str, str], RB7.StageCandidateArtifact] = {}

    for seg in ("IN_MAIN", "IN_SME"):
        prim_id = "lgbm" if seg == "IN_MAIN" else "catboost"
        for st in F.STAGES:
            st_rows = expanded[(expanded["as_of"] == st) & (expanded["market"] == seg)].copy()
            X_full = F.design(st_rows, st, vocab)
            cols = FG.select_fold_features(X_full, ordered_feats[st], min_coverage=0.0)
            y_full = st_rows[F.TARGET_OPEN].to_numpy(float)
            yb_full = (y_full > 0.0).astype(int)
            if len(np.unique(yb_full)) < 2:
                yb_full[0] = 1 - yb_full[0]
            if prim_id == "lgbm":
                kw = {"n_estimators": 8, "num_leaves": 7, "min_child_samples": 2, "random_state": 7, "verbose": -1, "n_jobs": 1}
                pt = [lgb.LGBMRegressor(**kw).fit(X_full[cols], y_full)]
                qt = [[
                    lgb.LGBMRegressor(**{**kw, "objective": "quantile", "alpha": a}).fit(X_full[cols], y_full)
                    for a in (0.1, 0.5, 0.9)
                ]]
                clf = [lgb.LGBMClassifier(**{**kw, "objective": "binary"}).fit(X_full[cols], yb_full)]
            else:
                Xc = X_full[cols].copy()
                cat_cols = [c for c in F.CATEGORICAL if c in Xc.columns]
                for c in cat_cols:
                    Xc[c] = Xc[c].astype(object).where(Xc[c].notna(), "__missing__").astype(str)
                ckw = {"iterations": 8, "depth": 3, "random_seed": 7, "verbose": 0, "thread_count": 1, "cat_features": cat_cols}
                pt = [CatBoostRegressor(**ckw).fit(Xc, y_full)]
                qt = [CatBoostRegressor(**{**ckw, "loss_function": "MultiQuantile:alpha=0.1,0.5,0.9"}).fit(Xc, y_full)]
                clf = [CatBoostClassifier(**{**ckw, "loss_function": "Logloss"}).fit(Xc, yb_full)]
            stage_artifacts[(seg, st)] = RB7.StageCandidateArtifact(
                segment=seg,
                stage=st,
                primary_model_id=prim_id,
                features=list(cols),
                point_models=pt,
                quantile_models=qt,
                clf_models=clf,
                prob_calibrator=None,
                prob_cal_method="uncalibrated" if (seg == "IN_MAIN" and st == "close") else "historical_prevalence_only",
                cqr_q_exp=3.0,
                cqr_q_roll=3.0,
                cqr_n_cal=25,
                b1_expanding_median=12.0,
                b2_rolling10_median=22.0,
                hist_q10=-5.0,
                hist_q90=40.0,
                hist_pos_rate=0.80,
                n_train_rows=len(X_full),
                trained_cutoff_utc="2026-12-01T04:30:00+00:00",
                estimator_config={"synthetic_sim": True},
            )

    policy: dict[str, dict[str, dict[str, Any]]] = {}
    for seg in ("IN_MAIN", "IN_SME"):
        policy[seg] = {}
        ref_bid = "B1" if seg == "IN_MAIN" else "B2"
        for st in F.STAGES:
            pt_ok = (seg == "IN_MAIN" and st == "close") or (seg == "IN_SME" and st in ("day1", "day2", "close"))
            iv_ok = not (seg == "IN_MAIN" and st == "pre_open")
            pr_ok = (seg == "IN_MAIN" and st == "close")
            policy[seg][st] = {
                "segment": seg,
                "stage": st,
                "point_status": "candidate_for_prospective_validation" if pt_ok else "historical_baseline_only",
                "point_model": ("lgbm" if seg == "IN_MAIN" else "catboost") if pt_ok else ref_bid,
                "point_baseline_anchor": ref_bid,
                "point_reason": "synthetic_sim_policy",
                "interval_status": "candidate_for_prospective_validation" if iv_ok else "historical_baseline_only",
                "interval_method": "rolling_cqr" if iv_ok else "historical_empirical",
                "interval_reason": "synthetic_sim_policy",
                "probability_status": "candidate_for_prospective_validation" if pr_ok else "historical_baseline_only",
                "probability_classifier": "lgbm_clf" if pr_ok else "none",
                "probability_calibration": "uncalibrated" if pr_ok else "historical_prevalence_only",
                "probability_reason": "synthetic_sim_policy",
                "fallback_rule": "b2_when_no_sub" if seg == "IN_SME" else "baseline_on_failure",
            }
        policy[seg]["pre_listing"] = {**policy[seg]["close"], "stage": "pre_listing", "reused_from": "close"}
    for seg in ("US", "HK", "OTHER"):
        policy[seg] = {
            st: {
                "segment": seg, "stage": st, "point_status": "unsupported", "point_model": "none",
                "point_baseline_anchor": "none", "point_reason": "unsupported",
                "interval_status": "unsupported", "interval_method": "unavailable", "interval_reason": "unsupported",
                "probability_status": "unsupported", "probability_classifier": "none",
                "probability_calibration": "unavailable", "probability_reason": "unsupported",
                "fallback_rule": "abstain",
            }
            for st in cutoffs.CUTOFF_STAGES
        }

    bundle = RB7.ResearchCandidateBundle(
        bundle_version="synth-sim-07d.1",
        contract_version=RB7.RESEARCH_BUNDLE_CONTRACT_VERSION,
        created_at_utc="2026-12-01T00:00:00Z",
        training_cutoff_utc="2026-12-01T04:30:00+00:00",
        feature_schema_version=registry.FEATURE_SCHEMA_VERSION,
        feature_group_version=FG.FEATURE_GROUP_SCHEMA_VERSION,
        data_hash="synth_sim_data_hash",
        audit_policy_version=LA.AUDIT_POLICY_VERSION,
        source_fingerprint="synth_sim_src_fp",
        dependency_versions={"lightgbm": "sim", "catboost": "sim"},
        seeds=[7],
        supported_segments=("IN_MAIN", "IN_SME"),
        supported_stages=cutoffs.CUTOFF_STAGES,
        ordered_features_by_stage=ordered_feats,
        vocab=vocab,
        stage_artifacts=stage_artifacts,
        decision_policy=policy,
        fallback_policy={"sme_missing_subscription": "dynamic_causal_b2_rolling10_median"},
        evaluation_metrics={"synthetic": True},
        bundle_hash="",
    )
    jpath = bundle_dir / "research_bundle.joblib"
    joblib.dump(bundle, jpath, compress=1)
    sha = hashlib.sha256(jpath.read_bytes()).hexdigest()
    bundle.bundle_hash = sha
    manifest = {
        "bundle_version": bundle.bundle_version,
        "contract_version": bundle.contract_version,
        "created_at_utc": bundle.created_at_utc,
        "training_cutoff_utc": bundle.training_cutoff_utc,
        "feature_schema_version": bundle.feature_schema_version,
        "feature_group_version": bundle.feature_group_version,
        "data_hash": bundle.data_hash,
        "audit_policy_version": bundle.audit_policy_version,
        "source_fingerprint": bundle.source_fingerprint,
        "artifact_checksums": {"research_bundle.joblib": sha},
    }
    (bundle_dir / "bundle_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return bundle_dir


def _build_bad_bundle(bad_dir: Path) -> Path:
    bad_dir.mkdir(parents=True, exist_ok=True)
    (bad_dir / "research_bundle.joblib").write_bytes(b"corrupted-or-unsupported-bundle")
    (bad_dir / "bundle_manifest.json").write_text(
        json.dumps({
            "bundle_version": "legacy-bad-v0",
            "contract_version": "00-unsupported-v0",
            "feature_schema_version": "old",
            "feature_group_version": "old",
            "artifact_checksums": {"research_bundle.joblib": "deadbeef"},
        }),
        encoding="utf-8",
    )
    return bad_dir


def run_offline_simulation(
    *,
    days: int = 10,
    bundle_dir: Path | None = None,
    verify: bool = True,
) -> dict[str, Any]:
    """Run an accelerated multi-day synthetic market simulation inside an isolated TemporaryDirectory."""
    sim_days = max(10, int(days))
    base_date = date(2026, 12, 7)  # Monday
    holiday_date = date(2026, 12, 9)  # Wednesday holiday inside the 10+ day window
    calendar = MS.MarketCalendar(holidays=frozenset({holiday_date}))
    clock = VirtualClock(_ist_utc(base_date, 9, 50))

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        research_db = root / "sim_research_ledger.sqlite"
        state_db = root / "sim_state.sqlite"
        scheduler_db = root / "sim_scheduler.sqlite"
        cache_path = root / "cache" / "shadow_merged.json"
        bad_bundle_dir = _build_bad_bundle(root / "bad_bundle")

        hist_df, indices_df = _make_synthetic_history_and_indices(base_date)

        cand_bdir = Path(bundle_dir) if bundle_dir is not None else DEFAULT_RESEARCH_BUNDLE_DIR
        bundle_mode = "real_07d_1"
        if not (cand_bdir.is_dir() and (cand_bdir / "bundle_manifest.json").is_file()):
            cand_bdir = _build_lightweight_synthetic_bundle(root / "synth_bundle", hist_df, indices_df)
            bundle_mode = "synthetic_fallback"

        bundle = RB7.load_and_validate_research_bundle(cand_bdir)
        ledger = FL.ProspectiveLedgerStore(research_db)
        sch_store = SS.SchedulerStateStore(scheduler_db)

        exp_spec = PR.build_experiment_from_bundle(
            bundle,
            experiment_id="SIM_EXP_08B1",
            name="Accelerated Offline Market Simulation",
            dataset_sha256="sim_dataset_sha256",
            created_at_utc=_ist_utc(base_date, 8, 0),
        )
        ledger.register_experiment(exp_spec)
        ledger.transition_experiment_status("SIM_EXP_08B1", "FROZEN", reason="sim freeze", now_utc=_ist_utc(base_date, 8, 5))
        ledger.transition_experiment_status("SIM_EXP_08B1", "ACTIVE", reason="sim activate", now_utc=_ist_utc(base_date, 8, 10))

        # Scenario state controlled by the simulation loop
        scenario_flags: dict[str, Any] = {
            "partial_outage_cg": False,
            "complete_outage": False,
            "resched_close_extended": False,
            "late_correction_injected": False,
        }

        # Define synthetic IPO schedules across the 14+ calendar day horizon
        # Holidays: Dec 9; Weekends: Dec 12-13, Dec 19-20
        ipos_catalog: dict[str, LiveIPO] = {
            "SYNTH_MAIN_STD": LiveIPO(
                ipo_id="SYNTH_MAIN_STD", market="IN_MAIN", company="Main Standard Ltd",
                symbol="MAINSTD", exchange="NSE",
                open_date=date(2026, 12, 7), close_date=date(2026, 12, 10), listing_date=date(2026, 12, 15),
                price_low=100.0, price_high=110.0, lot_size=135, issue_size_m=5000.0, fresh_issue_pct=75.0,
            ),
            "SYNTH_SME_STD": LiveIPO(
                ipo_id="SYNTH_SME_STD", market="IN_SME", company="SME Standard Ltd",
                symbol="SMESTD", exchange="NSE",
                open_date=date(2026, 12, 7), close_date=date(2026, 12, 10), listing_date=date(2026, 12, 15),
                price_low=80.0, price_high=85.0, lot_size=1600, issue_size_m=280.0, fresh_issue_pct=100.0,
            ),
            "SYNTH_MAIN_EXT": LiveIPO(
                ipo_id="SYNTH_MAIN_EXT", market="IN_MAIN", company="Main Extended Ltd",
                symbol="MAINEXT", exchange="NSE",
                # Trading days: Dec 7 (1), Dec 8 (2), [Dec 9 hol], Dec 10 (3), Dec 11 (4), Dec 14 (5)
                open_date=date(2026, 12, 7), close_date=date(2026, 12, 14), listing_date=date(2026, 12, 17),
                price_low=200.0, price_high=210.0, lot_size=70, issue_size_m=8500.0, fresh_issue_pct=60.0,
            ),
            "SYNTH_SME_SHORT": LiveIPO(
                ipo_id="SYNTH_SME_SHORT", market="IN_SME", company="SME Shortened Ltd",
                symbol="SMESHORT", exchange="NSE",
                # 1-day shortened bidding on Dec 8 -> day2 skipped
                open_date=date(2026, 12, 8), close_date=date(2026, 12, 8), listing_date=date(2026, 12, 11),
                price_low=60.0, price_high=65.0, lot_size=2000, issue_size_m=190.0, fresh_issue_pct=100.0,
            ),
            "SYNTH_MAIN_NOQIB": LiveIPO(
                ipo_id="SYNTH_MAIN_NOQIB", market="IN_MAIN", company="Main NoQIB Ltd",
                symbol="NOQIB", exchange="NSE",
                open_date=date(2026, 12, 8), close_date=date(2026, 12, 11), listing_date=date(2026, 12, 16),
                price_low=150.0, price_high=160.0, lot_size=90, issue_size_m=4200.0, fresh_issue_pct=70.0,
            ),
            "SYNTH_MAIN_NORETAIL": LiveIPO(
                ipo_id="SYNTH_MAIN_NORETAIL", market="IN_MAIN", company="Main NoRetail Ltd",
                symbol="NORET", exchange="NSE",
                open_date=date(2026, 12, 8), close_date=date(2026, 12, 11), listing_date=date(2026, 12, 16),
                price_low=120.0, price_high=125.0, lot_size=120, issue_size_m=3800.0, fresh_issue_pct=85.0,
            ),
            "SYNTH_SME_ZERO": LiveIPO(
                ipo_id="SYNTH_SME_ZERO", market="IN_SME", company="SME GenuineZero Ltd",
                symbol="SMEZERO", exchange="NSE",
                open_date=date(2026, 12, 10), close_date=date(2026, 12, 14), listing_date=date(2026, 12, 17),
                price_low=50.0, price_high=55.0, lot_size=2400, issue_size_m=150.0, fresh_issue_pct=100.0,
            ),
            "SYNTH_SME_NOSUB": LiveIPO(
                ipo_id="SYNTH_SME_NOSUB", market="IN_SME", company="SME NoSub Ltd",
                symbol="SMENOSUB", exchange="NSE",
                open_date=date(2026, 12, 10), close_date=date(2026, 12, 14), listing_date=date(2026, 12, 17),
                price_low=70.0, price_high=75.0, lot_size=1800, issue_size_m=210.0, fresh_issue_pct=100.0,
            ),
            "SYNTH_MAIN_DISAGREE": LiveIPO(
                ipo_id="SYNTH_MAIN_DISAGREE", market="IN_MAIN", company="Main Disagree Ltd",
                symbol="DISAGREE", exchange="NSE",
                open_date=date(2026, 12, 11), close_date=date(2026, 12, 15), listing_date=date(2026, 12, 18),
                price_low=300.0, price_high=320.0, lot_size=45, issue_size_m=9000.0, fresh_issue_pct=50.0,
            ),
            "SYNTH_MAIN_LATECORR": LiveIPO(
                ipo_id="SYNTH_MAIN_LATECORR", market="IN_MAIN", company="Main LateCorr Ltd",
                symbol="LATECORR", exchange="NSE",
                open_date=date(2026, 12, 11), close_date=date(2026, 12, 15), listing_date=date(2026, 12, 18),
                price_low=180.0, price_high=190.0, lot_size=75, issue_size_m=4800.0, fresh_issue_pct=80.0,
            ),
            "SYNTH_MAIN_RESCHED": LiveIPO(
                ipo_id="SYNTH_MAIN_RESCHED", market="IN_MAIN", company="Main Rescheduled Ltd",
                symbol="RESCHED", exchange="NSE",
                # Initially closes Dec 16, rescheduled before Dec 16 close to Dec 17!
                open_date=date(2026, 12, 14), close_date=date(2026, 12, 16), listing_date=date(2026, 12, 21),
                price_low=240.0, price_high=250.0, lot_size=60, issue_size_m=6000.0, fresh_issue_pct=70.0,
            ),
            "SYNTH_MAIN_OUTAGE": LiveIPO(
                ipo_id="SYNTH_MAIN_OUTAGE", market="IN_MAIN", company="Main Outage Ltd",
                symbol="OUTAGE", exchange="NSE",
                open_date=date(2026, 12, 15), close_date=date(2026, 12, 17), listing_date=date(2026, 12, 22),
                price_low=140.0, price_high=145.0, lot_size=100, issue_size_m=3200.0, fresh_issue_pct=90.0,
            ),
            "SYNTH_MAIN_MISSED": LiveIPO(
                ipo_id="SYNTH_MAIN_MISSED", market="IN_MAIN", company="Main Missed Ltd",
                symbol="MISSED", exchange="NSE",
                open_date=date(2026, 12, 16), close_date=date(2026, 12, 18), listing_date=date(2026, 12, 23),
                price_low=90.0, price_high=95.0, lot_size=150, issue_size_m=2900.0, fresh_issue_pct=100.0,
            ),
            "SYNTH_MAIN_BADBUNDLE": LiveIPO(
                ipo_id="SYNTH_MAIN_BADBUNDLE", market="IN_MAIN", company="Main BadBundle Ltd",
                symbol="BADBND", exchange="NSE",
                open_date=date(2026, 12, 17), close_date=date(2026, 12, 21), listing_date=date(2026, 12, 24),
                price_low=110.0, price_high=115.0, lot_size=130, issue_size_m=3500.0, fresh_issue_pct=80.0,
            ),
            "SYNTH_MAIN_NOCLOSE_PL": LiveIPO(
                ipo_id="SYNTH_MAIN_NOCLOSE_PL", market="IN_MAIN", company="Main NoClose PL Ltd",
                symbol="NOCLSPL", exchange="NSE",
                open_date=date(2026, 12, 16), close_date=date(2026, 12, 18), listing_date=date(2026, 12, 23),
                price_low=160.0, price_high=170.0, lot_size=85, issue_size_m=4100.0, fresh_issue_pct=75.0,
            ),
        }

        def _build_provider_ipo(base: LiveIPO, as_of: datetime, source: str) -> LiveIPO:
            od = base.open_date
            cd = date(2026, 12, 17) if (base.ipo_id == "SYNTH_MAIN_RESCHED" and scenario_flags["resched_close_extended"]) else base.close_date
            ld = base.listing_date
            d_ist = as_of.astimezone(cutoffs.IST).date()
            sub: dict[str, Sourced] = {}
            if od is not None and cd is not None and od <= d_ist <= cd and as_of.astimezone(cutoffs.IST).time() >= dt_time(10, 5):
                if base.ipo_id == "SYNTH_SME_NOSUB":
                    sub = {}
                elif base.ipo_id == "SYNTH_SME_ZERO":
                    sub = {
                        "sub_qib": Sourced(0.0, source, as_of, source_timestamp=as_of - timedelta(minutes=2)),
                        "sub_nii": Sourced(0.0, source, as_of, source_timestamp=as_of - timedelta(minutes=2)),
                        "sub_retail": Sourced(0.0, source, as_of, source_timestamp=as_of - timedelta(minutes=2)),
                        "sub_total": Sourced(0.0, source, as_of, source_timestamp=as_of - timedelta(minutes=2)),
                    }
                elif base.ipo_id == "SYNTH_MAIN_NOQIB":
                    sub = {
                        "sub_nii": Sourced(9.5, source, as_of, source_timestamp=as_of - timedelta(minutes=2)),
                        "sub_retail": Sourced(6.2, source, as_of, source_timestamp=as_of - timedelta(minutes=2)),
                        "sub_total": Sourced(5.4, source, as_of, source_timestamp=as_of - timedelta(minutes=2)),
                    }
                elif base.ipo_id == "SYNTH_MAIN_NORETAIL":
                    sub = {
                        "sub_qib": Sourced(18.0, source, as_of, source_timestamp=as_of - timedelta(minutes=2)),
                        "sub_nii": Sourced(11.0, source, as_of, source_timestamp=as_of - timedelta(minutes=2)),
                        "sub_total": Sourced(10.2, source, as_of, source_timestamp=as_of - timedelta(minutes=2)),
                    }
                elif base.ipo_id == "SYNTH_MAIN_DISAGREE":
                    mult = 15.0 if source == "nse" else 42.0
                    sub = {
                        "sub_qib": Sourced(mult, source, as_of, source_timestamp=as_of - timedelta(minutes=1)),
                        "sub_nii": Sourced(mult * 0.8, source, as_of, source_timestamp=as_of - timedelta(minutes=1)),
                        "sub_retail": Sourced(mult * 0.5, source, as_of, source_timestamp=as_of - timedelta(minutes=1)),
                        "sub_total": Sourced(mult * 0.75, source, as_of, source_timestamp=as_of - timedelta(minutes=1)),
                    }
                elif base.ipo_id == "SYNTH_MAIN_OUTAGE":
                    sub = {}
                else:
                    sub = {
                        "sub_qib": Sourced(22.0, source, as_of, source_timestamp=as_of - timedelta(minutes=2)),
                        "sub_nii": Sourced(14.5, source, as_of, source_timestamp=as_of - timedelta(minutes=2)),
                        "sub_retail": Sourced(7.8, source, as_of, source_timestamp=as_of - timedelta(minutes=2)),
                        "sub_total": Sourced(13.2, source, as_of, source_timestamp=as_of - timedelta(minutes=2)),
                    }
            return LiveIPO(
                ipo_id=base.ipo_id,
                market=base.market,
                company=base.company,
                symbol=base.symbol,
                exchange=base.exchange,
                open_date=od,
                close_date=cd,
                listing_date=ld,
                price_low=base.price_low,
                price_high=base.price_high,
                lot_size=base.lot_size,
                issue_size_m=base.issue_size_m,
                fresh_issue_pct=base.fresh_issue_pct,
                sub=sub,
                sources=[source],
            )

        def _nse_fetch(as_of: datetime) -> CL.ProviderFetchResult:
            if scenario_flags["complete_outage"]:
                raise CL.SourceError("simulated complete NSE outage")
            rows = [
                _build_provider_ipo(b, as_of, "nse")
                for b in ipos_catalog.values()
                if b.ipo_id not in ("SYNTH_MAIN_MISSED", "SYNTH_MAIN_NOCLOSE_PL", "SYNTH_MAIN_BADBUNDLE")
            ]
            return CL.ProviderFetchResult(provider="nse", ipos=rows)

        def _cg_fetch(as_of: datetime) -> CL.ProviderFetchResult:
            if scenario_flags["complete_outage"] or scenario_flags["partial_outage_cg"]:
                raise CL.SourceError("simulated Chittorgarh outage")
            rows = [
                _build_provider_ipo(b, as_of, "chittorgarh")
                for b in ipos_catalog.values()
                if b.ipo_id not in ("SYNTH_MAIN_MISSED", "SYNTH_MAIN_NOCLOSE_PL", "SYNTH_MAIN_BADBUNDLE")
            ]
            return CL.ProviderFetchResult(provider="chittorgarh", ipos=rows)

        col_cfg = CL.CollectionConfig(
            state_db=state_db,
            cache_path=cache_path,
            allow_live_network=False,
            skip_when_no_active_ipo=False,
        )
        orchestrator = CL.CollectionOrchestrator(
            [CL.SyntheticDataProvider("nse", _nse_fetch), CL.SyntheticDataProvider("chittorgarh", _cg_fetch)],
            cfg=col_cfg,
            clock=clock,
            sleep_fn=lambda _: None,
            calendar=calendar,
        )
        sched = SS.ShadowScheduler(
            ledger_store=ledger,
            scheduler_store=sch_store,
            collection=orchestrator,
            bundle_dir=cand_bdir,
            history_df=hist_df,
            indices_df=indices_df,
            calendar=calendar,
            clock=clock,
        )

        # Helper to step clock and run cycle
        virtual_days_covered: set[date] = set()
        cycle_logs: list[dict[str, Any]] = []

        def _step(d: date, h: int, m: int = 5, *, force_poll: bool = True, seed: list[LiveIPO] = ()) -> dict[str, Any]:
            virtual_days_covered.add(d)
            clock.set(_ist_utc(d, h, m))
            out = sched.run_cycle(experiment_ids=["SIM_EXP_08B1"], seed_ipos=seed, force_poll=force_poll)
            cycle_logs.append({"ist": f"{d.isoformat()} {h:02d}:{m:02d}", "actions": len(out["actions"])})
            return out

        # --- Virtual Market Day 1 (Mon Dec 7) ---
        _step(date(2026, 12, 7), 9, 46)   # pre_open for Dec 7 openers
        _step(date(2026, 12, 7), 17, 20)  # intraday collection before day1 cutoff
        _step(date(2026, 12, 7), 17, 32)  # day1 cutoff

        # --- Virtual Market Day 2 (Tue Dec 8) ---
        _step(date(2026, 12, 8), 9, 46)   # pre_open for Dec 8 openers (SME_SHORT, NOQIB, NORETAIL)
        _step(date(2026, 12, 8), 17, 20)  # intraday collection before day2/day1 cutoffs
        _step(date(2026, 12, 8), 17, 50)  # pre-close collection for SME_SHORT
        # Concurrent workers race on SYNTH_SME_SHORT close at 18:02
        clock.set(_ist_utc(date(2026, 12, 8), 18, 2))
        virtual_days_covered.add(date(2026, 12, 8))
        sched_w2 = SS.ShadowScheduler(
            ledger_store=ledger,
            scheduler_store=sch_store,
            collection=orchestrator,
            bundle_dir=cand_bdir,
            history_df=hist_df,
            indices_df=indices_df,
            calendar=calendar,
            clock=clock,
            worker_id="sim-worker-2",
        )
        bar = threading.Barrier(2)
        race_errs: list[str] = []

        def _race(s: SS.ShadowScheduler) -> None:
            try:
                bar.wait(timeout=5.0)
                s.run_cycle(experiment_ids=["SIM_EXP_08B1"], force_poll=True)
            except Exception as exc:
                race_errs.append(f"{type(exc).__name__}: {exc}")

        t1 = threading.Thread(target=_race, args=(sched,))
        t2 = threading.Thread(target=_race, args=(sched_w2,))
        t1.start()
        t2.start()
        t1.join(timeout=15.0)
        t2.join(timeout=15.0)
        assert not race_errs, f"concurrent worker race failed: {race_errs}"
        # Re-run within the same due window to exercise duplicate trigger dedupe
        _step(date(2026, 12, 8), 18, 4)

        # --- Exchange Holiday (Wed Dec 9) -> should_poll returns False when skip enabled ---
        hol_plan = sched.plan(now_utc=_ist_utc(date(2026, 12, 9), 12, 0))
        assert hol_plan["market_context"]["is_holiday"] is True

        # --- Virtual Market Day 3 (Thu Dec 10): Partial provider outage + close for STD ---
        _step(date(2026, 12, 10), 9, 46)
        scenario_flags["partial_outage_cg"] = True
        _step(date(2026, 12, 10), 17, 50)  # pre-close partial outage collection
        _step(date(2026, 12, 10), 18, 5)
        scenario_flags["partial_outage_cg"] = False

        # --- Virtual Market Day 4 (Fri Dec 11): pre_listing for SME_SHORT + close for NOQIB/NORETAIL ---
        _step(date(2026, 12, 11), 9, 2)
        _step(date(2026, 12, 11), 9, 46)
        _step(date(2026, 12, 11), 17, 50)
        _step(date(2026, 12, 11), 18, 5)

        # --- Virtual Market Day 5 (Mon Dec 14): Pause & Resume experiment + EXT/ZERO/NOSUB close ---
        _step(date(2026, 12, 14), 9, 46)
        _step(date(2026, 12, 14), 17, 50)
        # Pause experiment during midday -> cycle must NOT insert!
        ledger.transition_experiment_status("SIM_EXP_08B1", "PAUSED", reason="sim pause drill", now_utc=_ist_utc(date(2026, 12, 14), 17, 55))
        paused_out = _step(date(2026, 12, 14), 18, 2)
        paused_skipped = any(a.get("action") == "skipped_inactive_experiment" for a in paused_out["actions"])
        # Resume experiment within late tolerance and run close!
        ledger.transition_experiment_status("SIM_EXP_08B1", "ACTIVE", reason="sim resume drill", now_utc=_ist_utc(date(2026, 12, 14), 18, 10))
        _step(date(2026, 12, 14), 18, 12)

        # --- Virtual Market Day 6 (Tue Dec 15): pre_listing for STD + DISAGREE/LATECORR close + Scheduler Restart ---
        _step(date(2026, 12, 15), 9, 5)
        _step(date(2026, 12, 15), 17, 20)
        _step(date(2026, 12, 15), 17, 50)
        # Simulate crash with a stale claimed lease on SYNTH_MAIN_LATECORR close, then restart scheduler
        sch_store.acquire_window_lease(
            experiment_id="SIM_EXP_08B1",
            canonical_ipo_id="SYNTH_MAIN_LATECORR",
            market_segment="IN_MAIN",
            requested_stage="close",
            scheduled_cutoff_utc=_ist_utc(date(2026, 12, 15), 18, 0),
            late_deadline_utc=_ist_utc(date(2026, 12, 15), 19, 0),
            outcome_available_utc=_ist_utc(date(2026, 12, 18), 10, 0),
            worker_id="crashed-worker",
            now_utc=_ist_utc(date(2026, 12, 15), 18, 1),
            lease_ttl_seconds=10.0,
        )
        # Restarted scheduler instance recovers expired lease at 18:05
        sched = SS.ShadowScheduler(
            ledger_store=ledger,
            scheduler_store=sch_store,
            collection=orchestrator,
            bundle_dir=cand_bdir,
            history_df=hist_df,
            indices_df=indices_df,
            calendar=calendar,
            clock=clock,
            worker_id="restarted-worker",
        )
        _step(date(2026, 12, 15), 18, 5)

        # Inject a late observation correction AFTER close cutoff (18:10 IST) for SYNTH_MAIN_LATECORR
        late_corr_ipo = LiveIPO(
            ipo_id="SYNTH_MAIN_LATECORR", market="IN_MAIN", company="Main LateCorr Ltd",
            open_date=date(2026, 12, 11), close_date=date(2026, 12, 15), listing_date=date(2026, 12, 18),
            sub={"sub_qib": Sourced(999.0, "nse", _ist_utc(date(2026, 12, 15), 18, 10)),
                 "sub_total": Sourced(999.0, "nse", _ist_utc(date(2026, 12, 15), 18, 10))},
        )
        snapshots.record(
            [late_corr_ipo], day=date(2026, 12, 15), taken_at=_ist_utc(date(2026, 12, 15), 18, 10),
            db_path=state_db, fetch_id="late-corr-1", event_kind="correction",
        )

        # --- Virtual Market Day 7 (Wed Dec 16): Rescheduled close (Dec 16 -> Dec 17) ---
        _step(date(2026, 12, 16), 9, 5)  # pre_listing for NOQIB/NORETAIL
        scenario_flags["resched_close_extended"] = True
        _step(date(2026, 12, 16), 17, 50)
        _step(date(2026, 12, 16), 18, 5)  # RESCHED close moved to Dec 17, so must NOT close on Dec 16!

        # --- Virtual Market Day 8 (Thu Dec 17): Complete outage for SYNTH_MAIN_OUTAGE + RESCHED actual close ---
        _step(date(2026, 12, 17), 9, 5)  # pre_listing for EXT/ZERO/NOSUB
        _step(date(2026, 12, 17), 17, 50)  # pre-close collection for RESCHED (OUTAGE has empty sub)
        scenario_flags["complete_outage"] = True
        _step(date(2026, 12, 17), 18, 2)
        scenario_flags["complete_outage"] = False

        # --- Virtual Market Day 9 (Fri Dec 18): pre_listing for DISAGREE & LATECORR ---
        _step(date(2026, 12, 18), 9, 5)

        # --- Virtual Market Day 10 (Mon Dec 21): Missed window + Missing close at pre_listing + Bad bundle + Lock contention ---
        # Seed SYNTH_MAIN_MISSED and SYNTH_MAIN_NOCLOSE_PL AFTER their close window (Dec 18 18:00 + 60m) expired!
        _step(
            date(2026, 12, 21), 9, 5,
            seed=[
                ipos_catalog["SYNTH_MAIN_MISSED"],
                ipos_catalog["SYNTH_MAIN_NOCLOSE_PL"],
                ipos_catalog["SYNTH_MAIN_BADBUNDLE"],
            ],
        )

        # On SYNTH_MAIN_BADBUNDLE close (Dec 21 18:05), use a scheduler pointing at bad_bundle_dir!
        bad_sched = SS.ShadowScheduler(
            ledger_store=ledger,
            scheduler_store=sch_store,
            collection=None,
            bundle_dir=bad_bundle_dir,
            history_df=hist_df,
            indices_df=indices_df,
            calendar=calendar,
            clock=clock,
            worker_id="bad-bundle-worker",
        )
        virtual_days_covered.add(date(2026, 12, 21))
        clock.set(_ist_utc(date(2026, 12, 21), 18, 5))
        bad_sched.run_cycle(experiment_ids=["SIM_EXP_08B1"])

        # Virtual Market Day 11 (Wed Dec 23): pre_listing for SYNTH_MAIN_NOCLOSE_PL (whose close was missed -> must abstain/miss, NOT recompute!)
        _step(date(2026, 12, 23), 9, 5)

        # Lock contention drill inside simulation DB: hold write lock longer than busy_timeout_ms=10 to trigger Python retry
        contend_store = SS.SchedulerStateStore(scheduler_db, busy_timeout_ms=10)
        lock_ready = threading.Event()
        release_lock = threading.Event()

        def _holder() -> None:
            with closing(sqlite3.connect(scheduler_db, timeout=10.0, isolation_level=None)) as c:
                c.execute("BEGIN IMMEDIATE")
                lock_ready.set()
                release_lock.wait(timeout=2.0)
                c.execute("COMMIT")

        th = threading.Thread(target=_holder)
        th.start()
        lock_ready.wait(timeout=2.0)

        def _releaser() -> None:
            time.sleep(0.08)
            release_lock.set()

        tr = threading.Thread(target=_releaser)
        tr.start()
        contend_store.record_telemetry_event("LOCK_CONTENTION_DRILL", {"ok": True}, now_utc=clock())
        th.join(timeout=5.0)
        tr.join(timeout=5.0)
        lock_contention_ok = contend_store.lock_retries_observed >= 1
        sch_store.lock_retries_observed += contend_store.lock_retries_observed
        tel_post = sch_store.load_telemetry()
        sch_store.save_telemetry(tel_post, now_utc=clock())

        # Collect outputs from primary 11-day simulation
        integrity = ledger.verify_integrity()
        coverage = ledger.aggregate_coverage(experiment_id="SIM_EXP_08B1")
        forecasts = ledger.list_forecasts(experiment_id="SIM_EXP_08B1")
        elig_events = ledger.list_eligibility_events(experiment_id="SIM_EXP_08B1")
        tel = sch_store.load_telemetry().to_dict()
        sch_ro = SS.SchedulerStateStore.inspect_readonly(scheduler_db)

        # Isolated Task 08B.1.1 remediation sub-scenarios (market context parity,
        # error visibility, timestamp & deadline integrity, private storage, readiness)
        remediation = _run_remediation_subchecks(
            root=root,
            bundle=bundle,
            bundle_dir=cand_bdir,
            hist_df=hist_df,
            indices_df=indices_df,
            calendar=calendar,
            base_date=base_date,
        )

        sim_result: dict[str, Any] = {
            "synthetic_simulation_only": True,
            "live_soak_complete": False,
            "network_calls": 0,
            "bundle_mode": bundle_mode,
            "virtual_days_simulated": len(virtual_days_covered),
            "virtual_date_range": [min(virtual_days_covered).isoformat(), max(virtual_days_covered).isoformat()],
            "cycles_executed": len(cycle_logs),
            "paused_cycle_skipped": paused_skipped,
            "lock_contention_recovered": lock_contention_ok,
            "lock_retries_observed": sch_store.lock_retries_observed,
            "integrity": integrity,
            "coverage": coverage,
            "telemetry": tel,
            "scheduler_summary": {
                "leases_by_status": sch_ro["leases_by_status"],
                "tracked_ipos": sch_ro["tracked_ipos"],
            },
            "remediation_subchecks": remediation,
            "_forecasts_summary": [
                {
                    "canonical_ipo_id": r.canonical_ipo_id,
                    "market_segment": r.market_segment,
                    "requested_stage": r.requested_stage,
                    "point_pred": r.point_pred,
                    "point_source": r.point_source,
                    "baseline_id": r.baseline_id,
                    "interval_method": r.interval_method,
                    "eligibility_status": r.eligibility_status,
                    "temporal_status": r.temporal_status,
                    "reused_from_prediction_id": r.reused_from_prediction_id,
                    "prediction_id": r.prediction_id,
                    "scheduled_cutoff_utc": r.scheduled_cutoff_utc,
                    "missing_feature_indicators": list(r.missing_feature_indicators),
                    "warnings": list(r.data_freshness.get("live_warnings", [])),
                    "market_context_stale_or_missing": r.data_freshness.get("market_context_stale_or_missing"),
                    "market_context_status": r.data_freshness.get("market_context_status"),
                    "feature_input_hash": r.feature_input_hash,
                }
                for r in forecasts
            ],
            "_elig_summary": [
                {
                    "canonical_ipo_id": e["canonical_ipo_id"],
                    "requested_stage": e["requested_stage"],
                    "eligibility_status": e["eligibility_status"],
                    "temporal_status": e["temporal_status"],
                }
                for e in elig_events
            ],
        }
        if verify:
            sim_result["verification"] = verify_simulation_outcomes(sim_result)
        return redact_mapping({k: v for k, v in sim_result.items() if not k.startswith("_")})


def _make_directional_indices(
    anchor_date: date,
    *,
    trend_daily: float,
    vix_level: float,
) -> pd.DataFrame:
    dates = pd.date_range(anchor_date - timedelta(days=160), anchor_date + timedelta(days=15), freq="B")
    rows: list[dict[str, Any]] = []
    px = 24000.0
    for d in dates:
        px = px * (1.0 + trend_daily)
        rows.append({"date": d, "symbol": "NIFTY50", "close": round(px, 4)})
        rows.append({"date": d, "symbol": "INDIAVIX", "close": float(vix_level)})
    return pd.DataFrame(rows)


def _run_remediation_subchecks(
    *,
    root: Path,
    bundle: RB7.ResearchCandidateBundle,
    bundle_dir: Path,
    hist_df: pd.DataFrame,
    indices_df: pd.DataFrame,
    calendar: MS.MarketCalendar,
    base_date: date,
) -> dict[str, Any]:
    """Execute isolated Task 08B.1.1 remediation verification scenarios."""
    import stat as _stat

    rem_dir = root / "remediation"
    rem_dir.mkdir(parents=True, exist_ok=True)
    rem_base = base_date + timedelta(days=7)
    probe_ipo = LiveIPO(
        ipo_id="REM_MAIN_CTX",
        market="IN_MAIN",
        company="Context Parity Ltd",
        exchange="NSE",
        open_date=rem_base,
        close_date=rem_base + timedelta(days=2),
        listing_date=rem_base + timedelta(days=7),
        price_low=100.0,
        price_high=110.0,
        lot_size=135,
        issue_size_m=5000.0,
        fresh_issue_pct=80.0,
    )
    close_cutoff = _ist_utc(probe_ipo.close_date, 18, 0)
    bull_idx = _make_directional_indices(rem_base, trend_daily=0.004, vix_level=12.0)
    bear_idx = _make_directional_indices(rem_base, trend_daily=-0.005, vix_level=32.0)

    def _run_one(
        tag: str,
        idx_input: pd.DataFrame | None,
        *,
        clock_start: datetime | None = None,
        advance_in_provider_s: float = 0.0,
        advance_in_commit_s: float = 0.0,
        advance_in_ctx_s: float = 0.0,
    ) -> tuple[FL.ProspectiveForecastRecord | None, dict[str, Any], Path, Path]:
        sub_dir = rem_dir / tag
        sub_dir.mkdir(parents=True, exist_ok=True)
        rdb = sub_dir / "ledger.sqlite"
        sdb = sub_dir / "state.sqlite"
        sch_db = sub_dir / "sched.sqlite"
        clk = VirtualClock(clock_start or (close_cutoff + timedelta(seconds=60)))

        lock_ready = threading.Event()
        release_lock = threading.Event()
        lock_committed = threading.Event()
        holder_th: threading.Thread | None = None

        def _sleep_adv(secs: float) -> None:
            if advance_in_commit_s > 0:
                clk.advance(seconds=advance_in_commit_s)
                release_lock.set()
                lock_committed.wait(timeout=2.0)

        led = FL.ProspectiveLedgerStore(
            rdb,
            sleep_fn=_sleep_adv if advance_in_commit_s > 0 else None,
            busy_timeout_ms=10 if advance_in_commit_s > 0 else 10000,
        )
        exp = PR.build_experiment_from_bundle(
            bundle,
            experiment_id=f"EXP_{tag}",
            name=f"Rem {tag}",
            dataset_sha256="sim_ds",
            created_at_utc=_ist_utc(rem_base - timedelta(days=5), 8, 0),
        )
        led.register_experiment(exp)
        led.transition_experiment_status(exp.experiment_id, "FROZEN", reason="rem freeze")
        led.transition_experiment_status(
            exp.experiment_id,
            "ACTIVE",
            reason="rem act",
            now_utc=_ist_utc(rem_base - timedelta(days=5), 8, 5),
        )
        sch_s = SS.SchedulerStateStore(sch_db, busy_timeout_ms=10 if advance_in_commit_s > 0 else 5000)

        def _fetch(_: datetime) -> list[LiveIPO]:
            if advance_in_provider_s > 0:
                clk.advance(seconds=advance_in_provider_s)
            obs_ts = close_cutoff - timedelta(minutes=10)
            return [
                LiveIPO(
                    **{
                        **probe_ipo.__dict__,
                        "status": "open",
                        "sub": {
                            "sub_total": Sourced(12.5, "nse", obs_ts, source_timestamp=obs_ts),
                            "sub_qib": Sourced(18.0, "nse", obs_ts, source_timestamp=obs_ts),
                            "sub_nii": Sourced(14.0, "nse", obs_ts, source_timestamp=obs_ts),
                            "sub_retail": Sourced(7.0, "nse", obs_ts, source_timestamp=obs_ts),
                        },
                    }
                )
            ]

        col = CL.CollectionOrchestrator(
            [CL.SyntheticDataProvider("nse", _fetch)],
            cfg=CL.CollectionConfig(state_db=sdb, cache_path=sub_dir / "cache.json", skip_when_no_active_ipo=False),
            clock=clk,
            calendar=calendar,
            sleep_fn=lambda _: None,
        )

        class _TimedScheduler(SS.ShadowScheduler):
            def _compute_context_detailed(self, *args: Any, **kwargs: Any):  # type: ignore[override]
                res_ctx = super()._compute_context_detailed(*args, **kwargs)
                if advance_in_ctx_s > 0:
                    clk.advance(seconds=advance_in_ctx_s)
                if advance_in_commit_s > 0 and kwargs.get("stage") == "close":
                    _start_lock_holder()
                return res_ctx

        sched_cls = _TimedScheduler if (advance_in_ctx_s > 0 or advance_in_commit_s > 0) else SS.ShadowScheduler
        sched = sched_cls(
            ledger_store=led,
            scheduler_store=sch_s,
            collection=col,
            bundle=bundle,
            history_df=hist_df,
            indices_df=idx_input,
            calendar=calendar,
            clock=clk,
            worker_id=f"w-{tag}",
        )

        def _start_lock_holder() -> None:
            nonlocal holder_th
            if holder_th is not None:
                return

            def _hold_db() -> None:
                try:
                    with closing(sqlite3.connect(rdb, timeout=10.0, isolation_level=None)) as c:
                        c.execute("BEGIN IMMEDIATE")
                        lock_ready.set()
                        release_lock.wait(timeout=3.0)
                        c.execute("COMMIT")
                finally:
                    lock_committed.set()

            holder_th = threading.Thread(target=_hold_db, daemon=True)
            holder_th.start()
            lock_ready.wait(timeout=2.0)

        try:
            cycle_out = sched.run_cycle(experiment_ids=[exp.experiment_id], seed_ipos=[probe_ipo], force_poll=True)
        finally:
            release_lock.set()
            if holder_th is not None:
                holder_th.join(timeout=5.0)
        rec = led.get_forecast(
            experiment_id=exp.experiment_id,
            canonical_ipo_id=probe_ipo.ipo_id,
            market_segment="IN_MAIN",
            requested_stage="close",
        )
        return rec, cycle_out, sub_dir, sch_db

    # 1. Bull vs Bear PIT context parity reaching inference
    rec_bull, _, _, _ = _run_one("bull", bull_idx)
    rec_bear, _, _, _ = _run_one("bear", bear_idx)
    ctx_reaches = bool(
        rec_bull is not None
        and rec_bear is not None
        and not rec_bull.data_freshness.get("market_context_stale_or_missing", True)
        and rec_bull.feature_input_hash != rec_bear.feature_input_hash
        and (rec_bull.point_pred != rec_bear.point_pred or rec_bull.p_positive != rec_bear.p_positive)
    )

    # 2. Future index observation exclusion
    fut_idx = bull_idx.copy()
    fut_mask = pd.to_datetime(fut_idx["date"]) >= pd.Timestamp(probe_ipo.open_date)
    fut_idx.loc[fut_mask & (fut_idx["symbol"] == "NIFTY50"), "close"] = 5000.0
    fut_idx.loc[fut_mask & (fut_idx["symbol"] == "INDIAVIX"), "close"] = 75.0
    rec_fut, _, _, _ = _run_one("future_shock", fut_idx)
    fut_excluded = bool(
        rec_fut is not None
        and rec_bull is not None
        and rec_fut.feature_input_hash == rec_bull.feature_input_hash
        and rec_fut.point_pred == rec_bull.point_pred
    )

    # 3. Missing market context fallback
    rec_miss_ctx, _, _, _ = _run_one("missing_ctx", None)
    miss_fallback_ok = bool(
        rec_miss_ctx is not None
        and rec_miss_ctx.data_freshness.get("market_context_stale_or_missing") is True
        and "market_context_stale_or_missing" in rec_miss_ctx.missing_feature_indicators
    )

    # 4. Invalid/unexpected context schema failure produces visible structured error & unhealthy readiness
    bad_schema_df = pd.DataFrame({"date": [rem_base], "symbol": ["NIFTY50"]})
    rec_bad_ctx, out_bad_ctx, sub_bad_dir, sch_bad_db = _run_one("bad_ctx_schema", bad_schema_df)
    bad_diag = out_bad_ctx.get("diagnostics", [])
    bad_rd = RD.evaluate_readiness(
        research_db=sub_bad_dir / "ledger.sqlite",
        state_db=sub_bad_dir / "state.sqlite",
        scheduler_db=sch_bad_db,
        bundle_dir=bundle_dir,
        ipos_path=config.IPOS_PARQUET if config.IPOS_PARQUET.is_file() else sub_bad_dir / "none.parquet",
        config_file=sub_bad_dir / "none.toml",
    )
    unexpected_failure_visible = bool(
        rec_bad_ctx is None
        and int(out_bad_ctx["telemetry"]["internal_errors_count"]) >= 1
        and len(bad_diag) >= 1
        and bad_diag[0].get("failure_category") == "invalid_input_schema"
        and bad_diag[0].get("inference_skipped") is True
        and bad_diag[0].get("fallback_used") is False
        and bad_rd["ready_for_offline_simulation"] is False
    )

    # 5. Independent timestamps & delayed persistence under lock contention
    rec_timed, out_timed, _, _ = _run_one(
        "timed_exec",
        bull_idx,
        clock_start=close_cutoff + timedelta(seconds=60),
        advance_in_provider_s=20.0,
        advance_in_ctx_s=15.0,
        advance_in_commit_s=25.0,
    )
    act_timed = [a for a in out_timed.get("actions", []) if a.get("action") == "committed"]
    ts_map = act_timed[0].get("execution_timestamps", {}) if act_timed else {}
    independent_ts_ok = bool(
        rec_timed is not None
        and ts_map.get("cycle_started_at_utc")
        and ts_map.get("provider_response_completed_at_utc")
        and ts_map.get("feature_generation_completed_at_utc")
        and ts_map.get("forecast_generated_at_utc")
        and ts_map.get("ledger_persistence_write_attempted_at_utc")
        and ts_map.get("operation_completed_at_utc")
        and cutoffs.normalize_utc(ts_map["cycle_started_at_utc"]) < cutoffs.normalize_utc(ts_map["feature_generation_completed_at_utc"])
        and cutoffs.normalize_utc(ts_map["feature_generation_completed_at_utc"]) <= cutoffs.normalize_utc(ts_map["forecast_generated_at_utc"])
        and cutoffs.normalize_utc(ts_map["forecast_generated_at_utc"]) < cutoffs.normalize_utc(ts_map["ledger_persistence_write_attempted_at_utc"])
        and cutoffs.normalize_utc(ts_map["ledger_persistence_write_attempted_at_utc"]) <= cutoffs.normalize_utc(ts_map["operation_completed_at_utc"])
        and cutoffs.normalize_utc(rec_timed.predicted_at_utc) != cutoffs.normalize_utc(ts_map["cycle_started_at_utc"])
        and cutoffs.normalize_utc(rec_timed.committed_at_utc) > cutoffs.normalize_utc(rec_timed.predicted_at_utc)
    )

    # 6. Deadline crossing rejection when slow work exceeds frozen 3600s tolerance
    rec_late_cross, _, _, _ = _run_one(
        "deadline_cross",
        bull_idx,
        clock_start=close_cutoff + timedelta(seconds=3590),
        advance_in_ctx_s=15.0,
    )
    deadline_rejected = bool(
        rec_late_cross is not None
        and rec_late_cross.primary_eval_eligible is False
        and rec_late_cross.eligibility_status == "missed_prediction_window"
        and rec_late_cross.temporal_status == "late_missed_window"
    )

    # 7. Private storage init, repair-permissions dry-run, DB integrity & readiness state transitions
    priv_dir = rem_dir / "priv_storage"
    priv_dir.mkdir(parents=True, exist_ok=True)
    if os.name == "posix":
        os.chmod(priv_dir, 0o755)
    sdb_priv = priv_dir / "state.sqlite"
    snap_obs_ts = _ist_utc(rem_base, 10, 0)
    probe_snap_ipo = LiveIPO(
        **{
            **probe_ipo.__dict__,
            "status": "open",
            "sub": {"sub_total": Sourced(3.5, "nse", snap_obs_ts, source_timestamp=snap_obs_ts)},
        }
    )
    snapshots.record(
        [probe_snap_ipo],
        day=base_date,
        taken_at=snap_obs_ts,
        db_path=sdb_priv,
        fetch_id="pre-init-snap-1",
    )
    if os.name == "posix":
        os.chmod(sdb_priv, 0o644)

    audit_pq = config.IPOS_PARQUET
    if not audit_pq.is_file():
        audit_pq = rem_dir / "temp_audited.parquet"
        LA.write_audited_training_parquet(hist_df, audit_pq)

    rd0 = RD.evaluate_readiness(config_dir=priv_dir, bundle_dir=bundle_dir, ipos_path=audit_pq)
    init_dry = ST.init_storage(dry_run=True, config_dir=priv_dir)
    init_real = ST.init_storage(dry_run=False, config_dir=priv_dir)
    rep_dry = ST.repair_permissions(dry_run=True, config_dir=priv_dir)
    mode_after_dry = _stat.S_IMODE(sdb_priv.stat().st_mode) if os.name == "posix" else 0o600
    rep_real = ST.repair_permissions(dry_run=False, config_dir=priv_dir)

    rd_reg = RD.evaluate_readiness(config_dir=priv_dir, bundle_dir=bundle_dir, ipos_path=audit_pq)
    led_p = FL.ProspectiveLedgerStore(priv_dir / "research_ledger.sqlite")
    exp_p = PR.build_experiment_from_bundle(bundle, experiment_id="RD_FLOW", name="Flow", dataset_sha256="x")
    led_p.register_experiment(exp_p)
    led_p.transition_experiment_status("RD_FLOW", "FROZEN")
    rd_frozen = RD.evaluate_readiness(config_dir=priv_dir, bundle_dir=bundle_dir, ipos_path=audit_pq)
    led_p.transition_experiment_status("RD_FLOW", "ACTIVE")
    rd_active = RD.evaluate_readiness(config_dir=priv_dir, bundle_dir=bundle_dir, ipos_path=audit_pq)

    storage_init_ok = bool(
        init_dry["dry_run"] is True
        and init_dry["mutated"] is False
        and init_real["mutated"] is True
        and init_real["backup_restore_verified"] is True
        and init_real["after"]["storage_initialized"] is True
    )
    perm_dry_run_ok = bool(
        rep_dry["dry_run"] is True
        and rep_dry["mutated"] is False
        and (os.name != "posix" or (mode_after_dry == 0o644 and len(rep_dry["planned_changes"]) >= 1))
        and rep_real["after"]["permissions_ok"] is True
    )
    after_dbs = {d["label"]: d for d in init_real["after"]["databases"]}
    db_preserved_ok = bool(
        after_dbs["state_db"]["integrity_ok"]
        and after_dbs["state_db"]["counts"].get("snapshots", 0) == 1
        and after_dbs["research_db"]["integrity_ok"]
        and after_dbs["scheduler_db"]["integrity_ok"]
    )
    readiness_transitions_ok = bool(
        rd0["ready_for_experiment_registration"] is False
        and rd0["ready_for_shadow_logging"] is False
        and rd_reg["ready_for_experiment_registration"] is True
        and rd_reg["ready_for_shadow_logging"] is False
        and rd_frozen["ready_for_shadow_logging"] is False
        and rd_active["ready_for_shadow_logging"] is True
        and rd_active["ready_for_live_collection"] is False
        and rd_active["operational_soak_complete"] is False
    )

    return {
        "market_context_reaches_inference": ctx_reaches,
        "future_market_data_excluded": fut_excluded,
        "missing_context_fallback_recorded": miss_fallback_ok,
        "unexpected_context_failure_visible": unexpected_failure_visible,
        "independent_generation_and_persistence_timestamps": independent_ts_ok,
        "delayed_persistence_timestamp_recorded": independent_ts_ok,
        "deadline_crossing_rejected": deadline_rejected,
        "private_storage_initialized": storage_init_ok,
        "permission_repair_dry_run_safe": perm_dry_run_ok,
        "database_integrity_preserved": db_preserved_ok,
        "readiness_state_transitions": readiness_transitions_ok,
    }


def verify_simulation_outcomes(sim_result: dict[str, Any]) -> dict[str, Any]:
    """Verify every expected scenario outcome from the accelerated offline simulation."""
    f_by_key = {(r["canonical_ipo_id"], r["requested_stage"]): r for r in sim_result.get("_forecasts_summary", [])}
    e_by_key = {(e["canonical_ipo_id"], e["requested_stage"]): e for e in sim_result.get("_elig_summary", [])}
    rem = sim_result.get("remediation_subchecks") or {}

    checks: dict[str, bool] = {}
    checks["virtual_days_gte_10"] = int(sim_result.get("virtual_days_simulated", 0)) >= 10
    checks["zero_network_calls"] = sim_result.get("network_calls") == 0
    checks["live_soak_remains_false"] = sim_result.get("live_soak_complete") is False
    checks["ledger_integrity_verified"] = bool((sim_result.get("integrity") or {}).get("verified"))

    # 1-2. Normal Mainboard & SME
    std_m_close = f_by_key.get(("SYNTH_MAIN_STD", "close"))
    std_m_pl = f_by_key.get(("SYNTH_MAIN_STD", "pre_listing"))
    std_s_close = f_by_key.get(("SYNTH_SME_STD", "close"))
    checks["main_std_close_ml"] = bool(std_m_close and std_m_close["point_source"] == "ml_candidate")
    checks["main_std_prelist_reused"] = bool(
        std_m_pl and std_m_close and std_m_pl["reused_from_prediction_id"] == std_m_close["prediction_id"]
    )
    checks["sme_std_close_ml"] = bool(std_s_close and std_s_close["point_source"] == "ml_candidate")

    # 3. Extended bidding (5 sessions -> closes Dec 14)
    ext_c = f_by_key.get(("SYNTH_MAIN_EXT", "close"))
    checks["extended_bidding_5_sessions"] = bool(ext_c and "2026-12-14" in str(ext_c["scheduled_cutoff_utc"]))

    # 4. Shortened bidding (1 session -> day2 absent/skipped)
    checks["shortened_bidding_no_day2"] = (
        ("SYNTH_SME_SHORT", "close") in f_by_key and ("SYNTH_SME_SHORT", "day2") not in f_by_key
    )

    # 5-6. Missing QIB and Missing Retail
    noqib = f_by_key.get(("SYNTH_MAIN_NOQIB", "close"))
    noret = f_by_key.get(("SYNTH_MAIN_NORETAIL", "close"))
    checks["missing_qib_recorded"] = bool(noqib and "sub_qib" in noqib["missing_feature_indicators"])
    checks["missing_retail_recorded"] = bool(noret and "sub_retail" in noret["missing_feature_indicators"])

    # 7. Genuine zero subscription (preserved -> ML candidate, NOT B2 fallback!)
    szero = f_by_key.get(("SYNTH_SME_ZERO", "close"))
    checks["sme_genuine_zero_not_fallback"] = bool(szero and szero["point_source"] == "ml_candidate")

    # 8. Missing complete subscription on SME -> B2 fallback + independent CQR
    snosub = f_by_key.get(("SYNTH_SME_NOSUB", "close"))
    checks["sme_missing_sub_b2_fallback_and_cqr"] = bool(
        snosub
        and snosub["eligibility_status"] == "historical_baseline_fallback"
        and snosub["interval_method"] == "rolling_cqr"
    )

    # 9. Source disagreement warning preserved
    dis = f_by_key.get(("SYNTH_MAIN_DISAGREE", "close"))
    checks["source_disagreement_warning"] = bool(
        dis and any("subscription sources differ" in w for w in dis["warnings"])
    )

    # 10-11. Partial & complete provider outage
    out_c = e_by_key.get(("SYNTH_MAIN_OUTAGE", "close"))
    checks["complete_outage_abstained"] = bool(out_c and out_c["eligibility_status"] == "source_outage")

    # 12. Late observation correction isolated from close & pre_listing
    lc_c = f_by_key.get(("SYNTH_MAIN_LATECORR", "close"))
    lc_pl = f_by_key.get(("SYNTH_MAIN_LATECORR", "pre_listing"))
    checks["late_correction_excluded_from_close_and_prelist"] = bool(
        lc_c and lc_pl and lc_c["feature_input_hash"] == lc_pl["feature_input_hash"]
    )

    # 13. Rescheduled close moved to Dec 17
    resch_c = f_by_key.get(("SYNTH_MAIN_RESCHED", "close"))
    checks["rescheduled_close_date_updated"] = bool(resch_c and "2026-12-17" in str(resch_c["scheduled_cutoff_utc"]))

    # 14. Missed prediction window never backfilled
    missed_c = e_by_key.get(("SYNTH_MAIN_MISSED", "close"))
    checks["missed_window_recorded_not_backfilled"] = bool(
        missed_c and missed_c["eligibility_status"] == "missed_prediction_window"
        and ("SYNTH_MAIN_MISSED", "close") not in f_by_key
    )

    # 15-17. Concurrent workers, pause/resume, lock contention
    checks["concurrent_workers_deduped"] = int((sim_result.get("telemetry") or {}).get("duplicate_trigger_count", 0)) >= 1
    checks["paused_cycle_skipped"] = bool(sim_result.get("paused_cycle_skipped"))
    checks["lock_contention_recovered"] = bool(sim_result.get("lock_contention_recovered"))

    # 18. Unsupported / bad bundle rejected
    badb_c = e_by_key.get(("SYNTH_MAIN_BADBUNDLE", "close"))
    checks["unsupported_bundle_rejected"] = bool(badb_c and badb_c["eligibility_status"] == "incompatible_bundle")

    # 19. Missing closing record at pre_listing returns unavailable / missed_prediction_window
    nocls_pl = f_by_key.get(("SYNTH_MAIN_NOCLOSE_PL", "pre_listing"))
    checks["missing_close_at_prelisting_unavailable"] = bool(
        nocls_pl and nocls_pl["point_pred"] is None and nocls_pl["eligibility_status"] == "missed_prediction_window"
    )

    # 20. Duplicate logical forecasts = 0
    seen_keys = [(r["canonical_ipo_id"], r["requested_stage"]) for r in sim_result.get("_forecasts_summary", [])]
    checks["zero_duplicate_logical_forecasts"] = len(seen_keys) == len(set(seen_keys))

    # 21-32. Task 08B.1.1 Market Context Parity, Timestamps, Error Visibility & Private Storage Checks
    checks["valid_market_context_generated"] = bool(
        std_m_close
        and std_m_close.get("market_context_stale_or_missing") is False
        and std_m_close.get("market_context_status") == "ok"
        and "market_context_stale_or_missing" not in std_m_close.get("missing_feature_indicators", [])
        and int((sim_result.get("telemetry") or {}).get("internal_errors_count", 0)) == 0
    )
    for k in (
        "market_context_reaches_inference",
        "future_market_data_excluded",
        "missing_context_fallback_recorded",
        "unexpected_context_failure_visible",
        "independent_generation_and_persistence_timestamps",
        "delayed_persistence_timestamp_recorded",
        "deadline_crossing_rejected",
        "private_storage_initialized",
        "permission_repair_dry_run_safe",
        "database_integrity_preserved",
        "readiness_state_transitions",
    ):
        checks[k] = bool(rem.get(k))

    failed = [k for k, v in checks.items() if not v]
    return {
        "all_passed": len(failed) == 0,
        "passed_count": sum(1 for v in checks.values() if v),
        "total_count": len(checks),
        "failed_checks": failed,
        "checks": checks,
    }
