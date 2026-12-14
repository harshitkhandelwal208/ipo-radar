"""Task 09A.5 regression & adversarial leakage/quality suite (Scenarios 38-46 + order-invariance).

All tests run strictly offline in `tmp_path` with zero network calls and zero writes
to `~/.config/ipo-radar/` or `data/processed/`.
"""
from __future__ import annotations

from datetime import date, datetime, timezone
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ipo_radar.data.context import point_in_time_context
from ipo_radar.data.exchange_native.contracts import (
    CODE_VERSION,
    SCHEMA_VERSION,
    CanonicalIPOIdentity,
    EligibilityDecision,
    FeatureProvenance,
    FilingEvidenceRecord,
    OutcomeLabel,
    PredictionCutoffSpec,
    QuarantineRecord,
    SourceObservationRecord,
    TrainingExample,
    deterministic_content_hash,
)
from ipo_radar.data.exchange_native.fundamentals import extract_structural_and_fundamental_features
from ipo_radar.data.exchange_native.leakage import audit_leakage
from ipo_radar.data.exchange_native.quality import audit_quality, audit_quality_with_quarantines
from ipo_radar.data.exchange_native.subscriptions import (
    compute_subscription_features,
    resolve_prediction_windows,
)
from ipo_radar.data.label_audit import (
    STATUS_DISPUTED,
    STATUS_PLACEHOLDER_ZERO,
    STATUS_VALID_NONZERO,
    STATUS_VERIFIED_FLAT,
)


def _make_identity(
    ipo_id: str = "ipo:IN_MAIN:alpha:0001",
    *,
    issuer_id: str = "issuer:alpha:0001",
    event_id: str = "evt:20260105:issue:0001",
    isin: str | None = "INE001A01011",
    issuer_name: str = "Alpha Tech Limited",
    market: str = "IN_MAIN",
    exchanges: tuple[str, ...] = ("NSE", "BSE"),
    open_date: str | None = "2026-01-05",
    close_date: str | None = "2026-01-07",
    listing_date: str | None = "2026-01-12",
    resolution_state: str = "verified",
    decision_timestamp: str | None = "2026-01-04T12:00:00+00:00",
) -> CanonicalIPOIdentity:
    return CanonicalIPOIdentity(
        canonical_ipo_id=ipo_id,
        issuer_id=issuer_id,
        security_id=f"sec:isin:{isin}" if isin else f"sec:unverified:{ipo_id}",
        event_id=event_id,
        isin=isin,
        issuer_name=issuer_name,
        normalized_legal_name=issuer_name.lower().replace(" limited", ""),
        open_date=open_date,
        close_date=close_date,
        listing_date=listing_date,
        market=market,
        exchanges=exchanges,
        resolution_state=resolution_state,
        decision_timestamp=decision_timestamp,
    )


def _make_outcome(
    ipo_id: str = "ipo:IN_MAIN:alpha:0001",
    *,
    open_gain: float | None = 15.0,
    close_gain: float | None = 12.0,
    high_gain: float | None = 22.0,
    low_gain: float | None = 8.0,
    status: str = STATUS_VALID_NONZERO,
    is_disputed: bool = False,
    is_quarantined: bool = False,
    outcome_available_utc: str | None = "2026-01-12T04:30:00+00:00",
) -> OutcomeLabel:
    return OutcomeLabel(
        canonical_ipo_id=ipo_id,
        list_open_gain_pct=open_gain,
        list_close_gain_pct=close_gain,
        list_high_gain_pct=high_gain,
        list_low_gain_pct=low_gain,
        open_label_status=status,
        open_label_reason="test_outcome",
        selected_exchange="NSE",
        is_disputed=is_disputed,
        is_quarantined=is_quarantined,
        outcome_available_utc=outcome_available_utc,
    )


def _make_clean_example(
    ipo_id: str = "ipo:IN_MAIN:alpha:0001",
    *,
    window: str = "close",
    open_date: str = "2026-01-05",
    close_date: str = "2026-01-07",
    listing_date: str = "2026-01-12",
    open_gain: float | None = 15.0,
    close_gain: float | None = 12.0,
    extra_features: dict | None = None,
    extra_prov: dict | None = None,
    diagnostics: dict | None = None,
    raw_evidence: dict | None = None,
    normalized_evidence: dict | None = None,
    eligible: bool = True,
    evidence_class: str = "verified_exchange_timestamped",
    identity: CanonicalIPOIdentity | None = None,
    outcome: OutcomeLabel | None = None,
) -> TrainingExample:
    ident = identity or _make_identity(
        ipo_id,
        open_date=open_date,
        close_date=close_date,
        listing_date=listing_date,
    )
    out = outcome or _make_outcome(
        ipo_id,
        open_gain=open_gain,
        close_gain=close_gain,
        outcome_available_utc=f"{listing_date}T04:30:00+00:00",
    )
    wins = resolve_prediction_windows(open_date, close_date, listing_date, canonical_ipo_id=ipo_id)
    cutoff = wins[window]
    cut_utc = cutoff.cutoff_utc or f"{close_date}T12:30:00+00:00"
    pre_open_avail = "2026-01-04T12:00:00+00:00"
    obs_avail = f"{open_date}T05:00:00+00:00"

    obs = SourceObservationRecord(
        observation_id=f"obs:{ipo_id}:{window}",
        canonical_ipo_id=ipo_id,
        provider="nse",
        exchange="NSE",
        semantic_scope="nse_single_exchange",
        acquisition_mode="verified_exchange_snapshot",
        category="total",
        value=8.5,
        denominator_scope="same_issue",
        anchor_scope="excluded",
        source_time_utc=obs_avail,
        available_at_utc=obs_avail,
        evidence_class=evidence_class,
    )
    features: dict = {
        "market": ident.market,
        "price_low": 100.0,
        "price_high": 110.0,
        "price_band_mid_proxy": 105.0,
        "lot_size": 135.0,
        "issue_size_m": 5000.0,
        "idx_ret_5d": 1.25,
    }
    if window != "pre_open":
        features["sub_nse_single_exchange_total"] = 8.5
    if extra_features:
        features.update(extra_features)

    prov: dict[str, FeatureProvenance] = {
        k: FeatureProvenance(
            feature_name=k,
            value=v,
            input_observation_ids=(obs.observation_id,) if k.startswith("sub_") else (),
            provider="nse" if k.startswith("sub_") else "sebi_rhp",
            exchange_scope="nse_single_exchange" if k.startswith("sub_") else ident.market,
            calculation_version=CODE_VERSION,
            cutoff_utc=cut_utc,
            first_available_utc=obs_avail if k.startswith("sub_") else pre_open_avail,
            formula=f"pit.{k}",
            eligible=True,
        )
        for k, v in features.items()
    }
    if extra_prov:
        prov.update(extra_prov)

    default_ev = {"observations": [obs]} if window != "pre_open" else {}

    return TrainingExample(
        canonical_ipo_id=ipo_id,
        variant="E_VERIFIED_CONSOLIDATED_EXCHANGE",
        window=window,
        cutoff=cutoff,
        identity=ident,
        raw_evidence=raw_evidence if raw_evidence is not None else default_ev,
        normalized_evidence=normalized_evidence if normalized_evidence is not None else default_ev,
        features=features,
        feature_provenance=prov,
        outcome=out,
        eligibility=EligibilityDecision(
            canonical_ipo_id=ipo_id,
            variant="E_VERIFIED_CONSOLIDATED_EXCHANGE",
            window=window,
            eligible=eligible,
            abstention_reasons=() if eligible else ("explicit_abstention",),
            evidence_class=evidence_class,
            cutoff_utc=cutoff.cutoff_utc,
        ),
        diagnostics=diagnostics or {"idx_last_date": "2026-01-02"},
    )


def _index_history() -> pd.DataFrame:
    dates = pd.bdate_range("2025-09-01", "2026-01-20")
    rows = []
    for i, d in enumerate(dates):
        rows.append({"date": d, "symbol": "NIFTY50", "close": 24000.0 + i * 10.0})
        rows.append({"date": d, "symbol": "INDIAVIX", "close": 13.5 + (i % 5) * 0.2})
    return pd.DataFrame(rows)


def test_scenario38_future_market_value_mutation_leaves_earlier_features_identical() -> None:
    """Scenario 38: mutating future market closes after cutoff leaves PIT features identical."""
    idx_base = _index_history()
    idx_mut = idx_base.copy()
    future_mask = pd.to_datetime(idx_mut["date"]) >= pd.Timestamp("2026-01-05")
    idx_mut.loc[future_mask & (idx_mut["symbol"] == "NIFTY50"), "close"] = 99999.0
    idx_mut.loc[future_mask & (idx_mut["symbol"] == "INDIAVIX"), "close"] = 85.0

    cutoff = datetime(2026, 1, 5, 4, 0, tzinfo=timezone.utc)  # 09:30 IST pre_open
    ctx_a = point_in_time_context("IN_MAIN", indices=idx_base, cutoff_utc=cutoff, open_date=date(2026, 1, 5))
    ctx_b = point_in_time_context("IN_MAIN", indices=idx_mut, cutoff_utc=cutoff, open_date=date(2026, 1, 5))

    for col in ("idx_ret_5d", "idx_ret_10d", "idx_ret_20d", "idx_vol_20d", "idx_drawdown_60d", "vix_level"):
        assert ctx_a[col] == ctx_b[col]
    assert ctx_a["context_as_of"] == date(2026, 1, 2)
    assert ctx_b["context_as_of"] == date(2026, 1, 2)

    ex = _make_clean_example(
        window="pre_open",
        extra_features={"idx_ret_5d": ctx_a["idx_ret_5d"], "vix_level": ctx_a["vix_level"]},
        diagnostics={"idx_last_date": ctx_a["context_as_of"].isoformat()},
    )
    res = audit_leakage([ex])
    assert res.passed is True
    assert res.temporal_violation_count == 0


def test_scenario39_future_listing_outcome_mutation_leaves_features_identical() -> None:
    """Scenario 39: mutating listing outcomes leaves subscription and fundamental features identical."""
    obs = [
        SourceObservationRecord(
            observation_id="obs1",
            canonical_ipo_id="ipo:IN_MAIN:alpha:0001",
            provider="nse",
            exchange="NSE",
            semantic_scope="nse_single_exchange",
            acquisition_mode="verified_exchange_snapshot",
            category="qib",
            value=4.2,
            denominator_scope="same_issue",
            anchor_scope="excluded",
            source_time_utc="2026-01-05T08:00:00+00:00",
            available_at_utc="2026-01-05T08:02:00+00:00",
            evidence_class="verified_exchange_timestamped",
        ),
        SourceObservationRecord(
            observation_id="obs2",
            canonical_ipo_id="ipo:IN_MAIN:alpha:0001",
            provider="nse",
            exchange="NSE",
            semantic_scope="nse_single_exchange",
            acquisition_mode="verified_exchange_snapshot",
            category="qib",
            value=11.8,
            denominator_scope="same_issue",
            anchor_scope="excluded",
            source_time_utc="2026-01-06T10:30:00+00:00",
            available_at_utc="2026-01-06T10:32:00+00:00",
            evidence_class="verified_exchange_timestamped",
        ),
    ]
    filing = FilingEvidenceRecord(
        filing_id="fil:alpha:rhp",
        canonical_ipo_id="ipo:IN_MAIN:alpha:0001",
        issuer_name="Alpha Tech Limited",
        filing_stage="red_herring",
        filing_type="RHP",
        published_at_utc="2026-01-01T10:00:00+00:00",
        available_at_utc="2026-01-01T10:05:00+00:00",
        source_url="https://example.invalid/rhp.pdf",
        manifest_sha256="a" * 64,
        pdf_sha256="b" * 64,
        terms={
            "price_band_low": {"value": 100.0, "unit": "INR", "page": 10},
            "price_band_high": {"value": 110.0, "unit": "INR", "page": 10},
            "issue_size": {"value": 500.0, "unit": "INR_crore", "page": 20},
            "lot_size": {"value": 135, "unit": "shares", "page": 12},
        },
        financials={},
        page_evidence={"price_band_low": 10, "price_band_high": 10, "issue_size": 20, "lot_size": 12},
        independently_verified=True,
        evidence_class="verified_preissue_filing",
    )

    wins = resolve_prediction_windows("2026-01-05", "2026-01-07", "2026-01-12", canonical_ipo_id="ipo:IN_MAIN:alpha:0001")
    d2_cut = wins["day2"].cutoff_utc
    assert d2_cut is not None

    sub_bundle = compute_subscription_features(
        obs,
        cutoff_utc=d2_cut,
        canonical_ipo_id="ipo:IN_MAIN:alpha:0001",
        window="day2",
        open_date="2026-01-05",
        close_date="2026-01-07",
        listing_date="2026-01-12",
    )
    fin_bundle = extract_structural_and_fundamental_features(
        filing,
        window="day2",
        market="IN_MAIN",
        cutoff_utc=d2_cut,
    )
    feats = {**sub_bundle.features, **fin_bundle.features}
    prov = {**sub_bundle.provenance, **fin_bundle.provenance}

    ex_pos = _make_clean_example(
        window="day2",
        open_gain=88.0,
        close_gain=70.0,
        extra_features=feats,
        extra_prov=prov,
        normalized_evidence={"observations": obs, "filings": [filing]},
    )
    ex_neg = _make_clean_example(
        window="day2",
        open_gain=-32.0,
        close_gain=-40.0,
        extra_features=feats,
        extra_prov=prov,
        normalized_evidence={"observations": obs, "filings": [filing]},
    )
    assert deterministic_content_hash(ex_pos.features) == deterministic_content_hash(ex_neg.features)
    assert audit_leakage([ex_pos]).passed is True
    assert audit_leakage([ex_neg]).passed is True


def test_scenario40_final_subscription_and_issue_price_in_pre_close_rejected() -> None:
    """Scenario 40: final subscription and issue_price in pre-close windows are rejected."""
    for pre_win in ("pre_open", "opening_day", "day1", "day2", "closing_intraday"):
        ex_sub = _make_clean_example(window=pre_win, extra_features={"sub_total": 45.2})
        res_sub = audit_leakage([ex_sub])
        assert res_sub.passed is False
        assert res_sub.temporal_violation_count >= 1
        assert any(v["code"] == "final_subscription_in_pre_close_window" for v in res_sub.violations)

        ex_px = _make_clean_example(window=pre_win, extra_features={"issue_price": 110.0})
        res_px = audit_leakage([ex_px])
        assert res_px.passed is False
        assert res_px.temporal_violation_count >= 1
        assert any(v["code"] == "issue_price_in_pre_close_window" for v in res_px.violations)

    # Specifically verify final_hour_change_* is rejected in closing_intraday (14:00 IST)
    ex_ci = _make_clean_example(window="closing_intraday", extra_features={"final_hour_change_total": 12.0})
    res_ci = audit_leakage([ex_ci])
    assert res_ci.passed is False
    assert any(v["code"] == "final_hour_change_in_closing_intraday" for v in res_ci.violations)


def test_scenario41_same_ipo_across_folds_and_post_cutoff_fold_outcome_rejected() -> None:
    """Scenario 41: splitting windows of the same IPO across train/test folds or post-cutoff outcomes is rejected."""
    ex_d1 = _make_clean_example(ipo_id="ipo:IN_MAIN:shared:01", window="day1")
    ex_cl = _make_clean_example(ipo_id="ipo:IN_MAIN:shared:01", window="close")
    res_overlap = audit_leakage(
        [ex_d1, ex_cl],
        fold_assignments=["train", "test"],
    )
    assert res_overlap.passed is False
    assert any(v["code"] == "cross_fold_ipo_overlap" for v in res_overlap.violations)

    # Train row whose outcome_available_utc >= fold_cutoff_utc
    ex_train = _make_clean_example(
        ipo_id="ipo:IN_MAIN:future_train:02",
        window="close",
        open_date="2026-01-05",
        close_date="2026-01-07",
        listing_date="2026-01-12",
        diagnostics={
            "idx_last_date": "2026-01-02",
            "fold": "train",
            "fold_cutoff_utc": "2026-01-12T04:00:00+00:00",  # before 10:00 IST (04:30 UTC) listing outcome
        },
    )
    res_fold_cut = audit_leakage([ex_train])
    assert res_fold_cut.passed is False
    assert any(v["code"] == "outcome_unavailable_at_fold_cutoff" for v in res_fold_cut.violations)


def test_scenario42_same_day_label_and_rolling_future_outcome_leakage_rejected() -> None:
    """Scenario 42: same-day index close, idx_ret_issue_window, and future peer outcomes in rolling features fail."""
    # 1. Same-day index close leakage: idx_last_date == open_date
    ex_idx = _make_clean_example(
        window="pre_open",
        open_date="2026-01-05",
        diagnostics={"idx_last_date": "2026-01-05"},
    )
    res_idx = audit_leakage([ex_idx])
    assert res_idx.passed is False
    assert any(v["code"] == "same_day_or_future_index_context" for v in res_idx.violations)

    # 2. idx_ret_issue_window leaked into features
    ex_win_ret = _make_clean_example(window="day1", extra_features={"idx_ret_issue_window": 2.4})
    res_win_ret = audit_leakage([ex_win_ret])
    assert res_win_ret.passed is False
    assert "idx_ret_issue_window" in res_win_ret.prohibited_columns_detected
    assert res_win_ret.temporal_violation_count >= 1

    # 3. Future peer IPO outcome inside rolling contextual feature
    ex_roll = _make_clean_example(
        window="close",  # cutoff is 2026-01-07T12:30:00Z
        extra_features={"rolling_sector_mean": 25.0},
        diagnostics={
            "idx_last_date": "2026-01-02",
            "peer_outcomes": [
                {"canonical_ipo_id": "ipo:IN_MAIN:peer_future:99", "listing_date": "2026-01-10"},
            ],
        },
    )
    res_roll = audit_leakage([ex_roll])
    assert res_roll.passed is False
    assert any(v["code"] == "future_ipo_outcome_in_rolling_feature" for v in res_roll.violations)


def test_scenario43_hidden_target_alias_caught_via_numeric_and_lineage_audit() -> None:
    """Scenario 43: disguised target alias caught via numeric correlation/equality, rank check, and lineage."""
    n = 6
    gains = [-12.0, -2.5, 4.0, 18.5, 42.0, 110.0]
    df = pd.DataFrame({
        "price_band_mid_proxy": [100.0, 120.0, 95.0, 210.0, 150.0, 80.0],
        "alpha_secret_feat": [2.0 * g + 3.0 for g in gains],  # linear transform of list_open_gain_pct
        "beta_rank_alias": pd.Series(gains).rank().tolist(),
    })
    labels = pd.DataFrame({
        "canonical_ipo_id": [f"ipo:IN_MAIN:t{i}" for i in range(n)],
        "window": ["close"] * n,
        "cutoff_utc": ["2026-01-07T12:30:00+00:00"] * n,
        "list_open_gain_pct": gains,
        "list_close_gain_pct": [g - 2.0 for g in gains],
    })

    res_num = audit_leakage(df, label_frame=labels)
    assert res_num.passed is False
    assert res_num.target_violation_count >= 2
    codes = {v["code"] for v in res_num.violations}
    assert "near_identity_target_correlation" in codes
    assert "exact_target_rank_alias" in codes

    # Also enforce explicit allowlist rejection on unknown columns
    res_allow = audit_leakage(
        df[["price_band_mid_proxy", "alpha_secret_feat"]],
        allowed_features={"price_band_mid_proxy"},
        label_frame=labels,
    )
    assert res_allow.passed is False
    assert "alpha_secret_feat" in res_allow.prohibited_columns_detected
    assert any(v["code"] == "unapproved_feature_not_in_allowlist" for v in res_allow.violations)

    # Lineage inspection catches disguised formula referencing px_open / list_open_gain_pct
    ex_lin = _make_clean_example(
        window="close",
        extra_features={"alpha_secret_feat": 115.0},
        extra_prov={
            "alpha_secret_feat": FeatureProvenance(
                feature_name="alpha_secret_feat",
                value=115.0,
                provider="internal",
                cutoff_utc="2026-01-07T12:30:00+00:00",
                first_available_utc="2026-01-07T08:00:00+00:00",
                formula="100 * (px_open / issue_price - 1)",
                eligible=True,
            )
        },
    )
    res_lin = audit_leakage([ex_lin])
    assert res_lin.passed is False
    assert res_lin.lineage_violation_count >= 1
    assert any(v["code"] == "prohibited_source_in_formula" for v in res_lin.violations)


def test_scenario44_retired_gmp_feature_aliases_caught() -> None:
    """Scenario 44: retired GMP feature aliases are caught in column names, formulas, and providers."""
    for alias in ("gmp_pct", "grey_market_premium", "kostak_inr", "subject_to_sauda_val"):
        ex = _make_clean_example(window="close", extra_features={alias: 25.0})
        res = audit_leakage([ex])
        assert res.passed is False
        assert alias in res.prohibited_columns_detected
        assert res.target_violation_count >= 1

    # Also caught if disguised as a benign name whose FeatureProvenance references grey_market
    ex_lin = _make_clean_example(
        window="close",
        extra_features={"informal_sentiment_score": 18.0},
        extra_prov={
            "informal_sentiment_score": FeatureProvenance(
                feature_name="informal_sentiment_score",
                value=18.0,
                provider="grey_market_tracker",
                cutoff_utc="2026-01-07T12:30:00+00:00",
                first_available_utc="2026-01-07T08:00:00+00:00",
                formula="unofficial_premium / price_high",
                eligible=True,
            )
        },
    )
    res_lin = audit_leakage([ex_lin])
    assert res_lin.passed is False
    assert res_lin.lineage_violation_count >= 2


def test_scenario45_future_observation_and_correction_blocked() -> None:
    """Scenario 45: late availability, post-cutoff revision_time_utc, and future identity decision blocked."""
    # Day1 cutoff is 2026-01-05T12:30:00Z
    late_obs = SourceObservationRecord(
        observation_id="obs_late",
        canonical_ipo_id="ipo:IN_MAIN:alpha:0001",
        provider="nse",
        exchange="NSE",
        semantic_scope="nse_single_exchange",
        acquisition_mode="verified_exchange_snapshot",
        category="qib",
        value=9.0,
        denominator_scope="same_issue",
        anchor_scope="excluded",
        source_time_utc="2026-01-05T11:00:00+00:00",
        available_at_utc="2026-01-05T13:00:00+00:00",  # 30 mins AFTER day1 cutoff!
        revision_time_utc="2026-01-06T09:00:00+00:00",  # post-cutoff revision!
        evidence_class="verified_exchange_timestamped",
    )
    ex = _make_clean_example(
        window="day1",
        extra_features={"sub_nse_single_exchange_qib": 9.0},
        extra_prov={
            "sub_nse_single_exchange_qib": FeatureProvenance(
                feature_name="sub_nse_single_exchange_qib",
                value=9.0,
                input_observation_ids=("obs_late",),
                provider="nse",
                exchange_scope="nse_single_exchange",
                cutoff_utc="2026-01-05T12:30:00+00:00",
                first_available_utc="2026-01-05T11:00:00+00:00",  # backdated to source_time!
                formula="latest valid PIT observation value",
                eligible=True,
            )
        },
        raw_evidence={"observations": [late_obs]},
        normalized_evidence={"observations": [late_obs]},
    )
    res = audit_leakage([ex])
    assert res.passed is False
    codes = {v["code"] for v in res.violations}
    assert "evidence_after_cutoff" in codes
    assert "post_cutoff_revision_used" in codes
    assert "late_availability_backdated_in_provenance" in codes

    # Also block post-cutoff identity decision_timestamp
    fut_ident = _make_identity(decision_timestamp="2026-01-10T00:00:00+00:00")
    ex_id = _make_clean_example(window="day1", identity=fut_ident)
    res_id = audit_leakage([ex_id])
    assert res_id.passed is False
    assert any(v["code"] == "identity_decision_after_cutoff" for v in res_id.violations)


def test_scenario46_no_pre_cutoff_evidence_and_quality_integrity_checks() -> None:
    """Scenario 46: IPO with no pre-cutoff evidence marked ineligible; quality detects integrity failures & preserves valid extremes."""
    # 1. IPO with no pre-cutoff evidence falsely marked eligible=True -> quality fails & quarantines
    no_ev_ident = _make_identity("ipo:IN_MAIN:empty:001", open_date=None, close_date=None, listing_date=None)
    ex_false_elig = TrainingExample(
        canonical_ipo_id="ipo:IN_MAIN:empty:001",
        variant="E_VERIFIED_CONSOLIDATED_EXCHANGE",
        window="pre_open",
        cutoff=PredictionCutoffSpec("ipo:IN_MAIN:empty:001", "pre_open", None, None, None, None, False, "missing_dates"),
        identity=no_ev_ident,
        raw_evidence={},
        normalized_evidence={},
        features={},
        feature_provenance={},
        outcome=_make_outcome("ipo:IN_MAIN:empty:001", open_gain=None, close_gain=None),
        eligibility=EligibilityDecision("ipo:IN_MAIN:empty:001", "E_VERIFIED_CONSOLIDATED_EXCHANGE", "pre_open", True, (), "verified_exchange_timestamped"),
    )
    q_fail, new_quars = audit_quality_with_quarantines([ex_false_elig])
    assert q_fail.eligible is False
    assert "eligible_row_without_pre_cutoff_evidence" in q_fail.failed_checks
    assert "ipo:IN_MAIN:empty:001::pre_open" in q_fail.invalid_example_ids
    assert any(q.reason_code == "NO_PRE_CUTOFF_EVIDENCE" for q in new_quars)

    # 2. Properly abstaining (eligible=False) + valid clean examples with extreme returns & verified_flat 0.0 -> passes & preserves extremes!
    ex_abst = TrainingExample(
        canonical_ipo_id="ipo:IN_MAIN:empty:001",
        variant="E_VERIFIED_CONSOLIDATED_EXCHANGE",
        window="pre_open",
        cutoff=PredictionCutoffSpec("ipo:IN_MAIN:empty:001", "pre_open", None, None, None, None, False, "missing_dates"),
        identity=no_ev_ident,
        raw_evidence={},
        normalized_evidence={},
        features={},
        feature_provenance={},
        outcome=_make_outcome("ipo:IN_MAIN:empty:001", open_gain=None, close_gain=None),
        eligibility=EligibilityDecision("ipo:IN_MAIN:empty:001", "E_VERIFIED_CONSOLIDATED_EXCHANGE", "pre_open", False, ("no_pre_cutoff_evidence",), "verified_exchange_timestamped"),
    )
    ex_extreme = _make_clean_example(
        "ipo:IN_SME:rocket:002",
        window="close",
        open_gain=320.0,
        close_gain=340.0,
        identity=_make_identity("ipo:IN_SME:rocket:002", issuer_name="Rocket SME Limited", market="IN_SME", isin="INE002A01019", event_id="evt:rocket"),
        outcome=_make_outcome("ipo:IN_SME:rocket:002", open_gain=320.0, close_gain=340.0, high_gain=360.0, low_gain=290.0),
    )
    ex_flat = _make_clean_example(
        "ipo:IN_MAIN:flat:003",
        window="close",
        open_gain=0.0,
        close_gain=1.5,
        identity=_make_identity("ipo:IN_MAIN:flat:003", issuer_name="Flat Mainboard Limited", market="IN_MAIN", isin="INE003A01017", event_id="evt:flat"),
        outcome=_make_outcome("ipo:IN_MAIN:flat:003", open_gain=0.0, close_gain=1.5, high_gain=3.0, low_gain=-1.0, status=STATUS_VERIFIED_FLAT),
    )
    q_ok = audit_quality([ex_abst, ex_extreme, ex_flat])
    assert q_ok.eligible is True
    assert q_ok.statistical_diagnostics["outlier_and_extreme_counts"]["extremes_stripped"] is False
    assert q_ok.statistical_diagnostics["outlier_and_extreme_counts"]["open_gain_gt_200_pct"] == 1
    assert q_ok.statistical_diagnostics["target_summary"]["list_open_gain_pct"]["max"] == 320.0
    assert q_ok.statistical_diagnostics["zero_value_counts"]["verified_flat_open_zeros"] == 1


def test_quality_catches_duplicates_uncollapsed_exchanges_timelines_inf_and_disputed_leaks() -> None:
    """Additional population integrity checks: duplicates, uncollapsed NSE/BSE, timelines, inf, disputed label leaks."""
    ex_a = _make_clean_example("ipo:IN_MAIN:dup:01", window="close")
    ex_b = _make_clean_example("ipo:IN_MAIN:dup:01", window="close")
    # Uncollapsed NSE/BSE sharing ISIN under different canonical_ipo_ids
    ex_nse = _make_clean_example(
        "ipo:IN_MAIN:dual_nse",
        window="close",
        identity=_make_identity("ipo:IN_MAIN:dual_nse", isin="INE999A01011", event_id="evt:dual:nse", exchanges=("NSE",)),
        outcome=_make_outcome("ipo:IN_MAIN:dual_nse"),
    )
    ex_bse = _make_clean_example(
        "ipo:IN_MAIN:dual_bse",
        window="close",
        identity=_make_identity("ipo:IN_MAIN:dual_bse", isin="INE999A01011", event_id="evt:dual:bse", exchanges=("BSE",)),
        outcome=_make_outcome("ipo:IN_MAIN:dual_bse"),
    )
    # Impossible timeline + inf + nonpositive denominator + disputed leak
    ex_bad = _make_clean_example(
        "ipo:IN_MAIN:bad:01",
        window="close",
        open_date="2026-01-10",
        close_date="2026-01-05",
        listing_date="2026-01-03",
        extra_features={"lot_size": -10.0, "sub_nse_single_exchange_qib": float("inf")},
        identity=_make_identity("ipo:IN_MAIN:bad:01", isin="INE888A01012", event_id="evt:bad", open_date="2026-01-10", close_date="2026-01-05", listing_date="2026-01-03"),
        outcome=_make_outcome("ipo:IN_MAIN:bad:01", open_gain=0.0, status=STATUS_PLACEHOLDER_ZERO, is_disputed=True, is_quarantined=True),
    )

    q_res = audit_quality([ex_a, ex_b, ex_nse, ex_bse, ex_bad])
    assert q_res.eligible is False
    for expected in (
        "duplicate_ipo_window",
        "uncollapsed_exchange_duplicates",
        "impossible_timeline",
        "non_finite_inf_values",
        "nonpositive_denominators",
        "quarantined_or_disputed_label_leak",
    ):
        assert expected in q_res.failed_checks

    # Multi-window false independence check via DataFrame.attrs
    df_multi = pd.DataFrame([
        {"canonical_ipo_id": "ipo:1", "window": "pre_open", "market": "IN_MAIN", "price_low": 100.0},
        {"canonical_ipo_id": "ipo:1", "window": "day1", "market": "IN_MAIN", "price_low": 100.0},
        {"canonical_ipo_id": "ipo:1", "window": "close", "market": "IN_MAIN", "price_low": 100.0},
    ])
    df_multi.attrs["claimed_unique_ipos"] = 3
    q_multi = audit_quality(df_multi)
    assert q_multi.eligible is False
    assert "multi_window_false_independence" in q_multi.failed_checks
    assert q_multi.statistical_diagnostics["population_counts"]["multi_window_inflation_ratio"] == 3.0


def test_dataset_order_invariance_quality_and_leakage() -> None:
    """Shuffling rows leaves audit_quality and audit_leakage metrics and hashes invariant."""
    ex1 = _make_clean_example(
        "ipo:IN_MAIN:ord1",
        window="close",
        open_gain=12.5,
        close_gain=10.0,
        identity=_make_identity("ipo:IN_MAIN:ord1", issuer_name="Order One Limited", isin="INE111A01011", event_id="evt:ord1"),
        outcome=_make_outcome("ipo:IN_MAIN:ord1", open_gain=12.5, close_gain=10.0),
    )
    ex2 = _make_clean_example(
        "ipo:IN_SME:ord2",
        window="day1",
        open_gain=-5.0,
        close_gain=-8.0,
        identity=_make_identity("ipo:IN_SME:ord2", issuer_name="Order Two SME Limited", market="IN_SME", isin="INE222A01012", event_id="evt:ord2"),
        outcome=_make_outcome("ipo:IN_SME:ord2", open_gain=-5.0, close_gain=-8.0),
    )
    ex3 = _make_clean_example(
        "ipo:IN_MAIN:ord3",
        window="pre_open",
        open_gain=55.0,
        close_gain=48.0,
        extra_features={"sub_total": 19.0},  # intentional leak
        identity=_make_identity("ipo:IN_MAIN:ord3", issuer_name="Order Three Limited", isin="INE333A01013", event_id="evt:ord3"),
        outcome=_make_outcome("ipo:IN_MAIN:ord3", open_gain=55.0, close_gain=48.0),
    )
    ex4 = _make_clean_example(
        "ipo:IN_SME:ord4",
        window="close",
        open_gain=None,
        close_gain=2.0,
        identity=_make_identity("ipo:IN_SME:ord4", issuer_name="Order Four SME Limited", market="IN_SME", isin="INE444A01014", event_id="evt:ord4"),
        outcome=_make_outcome("ipo:IN_SME:ord4", open_gain=None, close_gain=2.0, status=STATUS_DISPUTED, is_disputed=True, is_quarantined=True),
        eligible=False,
        evidence_class="quarantined",
    )

    fwd = [ex1, ex2, ex3, ex4]
    rev = [ex4, ex3, ex2, ex1]

    q_fwd = audit_quality(fwd)
    q_rev = audit_quality(rev)
    assert q_fwd.to_dict() == q_rev.to_dict()
    assert deterministic_content_hash(q_fwd.to_dict()) == deterministic_content_hash(q_rev.to_dict())

    l_fwd = audit_leakage(fwd)
    l_rev = audit_leakage(rev)
    assert l_fwd.passed == l_rev.passed is False
    assert l_fwd.passed_checks == l_rev.passed_checks
    assert l_fwd.prohibited_columns_detected == l_rev.prohibited_columns_detected
    assert l_fwd.temporal_violation_count == l_rev.temporal_violation_count
    assert l_fwd.target_violation_count == l_rev.target_violation_count
    assert l_fwd.lineage_violation_count == l_rev.lineage_violation_count


def test_quality_conflicting_outcomes_unknown_semantics_and_missingness_breakdowns() -> None:
    """Quality audit detects conflicting/duplicate outcomes, unknown semantics, and computes granular missingness."""
    ex1 = _make_clean_example(
        "ipo:IN_MAIN:c1",
        window="close",
        open_gain=10.0,
        identity=_make_identity("ipo:IN_MAIN:c1", issuer_name="Conflict One Ltd", isin="INE501A01011", event_id="evt:c1"),
        outcome=_make_outcome("ipo:IN_MAIN:c1", open_gain=10.0),
    )
    ex2 = _make_clean_example(
        "ipo:IN_SME:c2",
        window="day1",
        open_gain=20.0,
        extra_features={"lot_size": None},
        identity=_make_identity("ipo:IN_SME:c2", issuer_name="Unknown Sem SME Ltd", market="IN_SME", isin="INE502A01012", event_id="evt:c2"),
        outcome=_make_outcome("ipo:IN_SME:c2", open_gain=20.0),
        evidence_class="unknown_legacy_class",
    )
    conflicting_outcomes = [
        _make_outcome("ipo:IN_MAIN:c1", open_gain=10.0),
        _make_outcome("ipo:IN_MAIN:c1", open_gain=18.0),
    ]
    q_res = audit_quality([ex1, ex2], outcomes=conflicting_outcomes)
    assert q_res.eligible is False
    assert "conflicting_outcome_sources" in q_res.failed_checks
    assert "unknown_source_semantics" in q_res.failed_checks
    assert "IN_MAIN" in q_res.missingness_summary["by_market"]
    assert "IN_SME" in q_res.missingness_summary["by_market"]
    assert "close" in q_res.missingness_summary["by_window"]
    assert "day1" in q_res.missingness_summary["by_window"]
    assert "2026" in q_res.missingness_summary["by_year"]
    assert q_res.missingness_summary["by_feature"]["lot_size"]["missing_count"] == 1


def test_leakage_blocks_label_diagnostic_columns_and_px_open_alias_in_dataframe() -> None:
    """Predictor DataFrame containing LABEL_COLUMNS, DIAGNOSTIC_COLUMNS, or px_open aliases fails closed."""
    gains = [-10.0, 5.0, 25.0, 60.0]
    issue_px = [100.0, 120.0, 80.0, 200.0]
    px_open = [px * (1.0 + g / 100.0) for px, g in zip(issue_px, gains)]
    df = pd.DataFrame({
        "canonical_ipo_id": [f"ipo:{i}" for i in range(4)],
        "list_open_gain_pct": gains,
        "hidden_open_px_copy": px_open,
        "price_band_mid_proxy": issue_px,
    })
    labels = pd.DataFrame({
        "canonical_ipo_id": [f"ipo:{i}" for i in range(4)],
        "window": ["close"] * 4,
        "cutoff_utc": ["2026-01-07T12:30:00+00:00"] * 4,
        "issue_price": issue_px,
        "list_open_gain_pct": gains,
    })
    res = audit_leakage(df, label_frame=labels)
    assert res.passed is False
    assert "canonical_ipo_id" in res.prohibited_columns_detected
    assert "list_open_gain_pct" in res.prohibited_columns_detected
    assert any(v["code"] == "exact_target_alias" and v["feature"] == "hidden_open_px_copy" for v in res.violations)

