"""Offline Task 09A.6 tests for coverage evaluation, chronological splits, and training readiness.

All tests run strictly offline in `tmp_path` without touching `~/.config/ipo-radar/`,
`data/processed/`, or making network calls.
"""
from __future__ import annotations

import json
import sqlite3
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest

from ipo_radar.data.exchange_native.contracts import (
    DATASET_VARIANTS,
    READINESS_STATES,
    CanonicalIPOIdentity,
    DatasetQualityResult,
    FilingEvidenceRecord,
    HistoricalIssueRecord,
    LeakageAuditResult,
    OutcomeLabel,
    SourceObservationRecord,
)
from ipo_radar.data.exchange_native.coverage import (
    build_chronological_splits,
    evaluate_all_variants,
    evaluate_variant_coverage,
    extract_variant_split_records,
)
from ipo_radar.data.exchange_native.readiness import (
    assess_all_variants,
    assess_training_readiness,
)
from ipo_radar.live import filing_import, observation_store, snapshots


def _make_indices(start: str = "2020-01-01", end: str = "2026-06-30") -> pd.DataFrame:
    dates = pd.bdate_range(start, end)
    rows = []
    for idx, d in enumerate(dates):
        rows.append({"date": d, "symbol": "NIFTY50", "close": 18000.0 + idx * 2.0})
        rows.append({"date": d, "symbol": "INDIAVIX", "close": 14.0 + (idx % 5) * 0.2})
    return pd.DataFrame(rows)


def _make_identity(
    cid: str,
    *,
    market: str = "IN_MAIN",
    open_date: str = "2024-05-06",
    close_date: str = "2024-05-08",
    listing_date: str = "2024-05-13",
    resolution_state: str = "verified",
    exchanges: tuple[str, ...] = ("NSE", "BSE"),
    record_ids: tuple[str, ...] | None = None,
) -> CanonicalIPOIdentity:
    return CanonicalIPOIdentity(
        canonical_ipo_id=cid,
        issuer_id=f"issuer:{cid}",
        security_id=f"sec:{cid}",
        event_id=f"evt:{cid}",
        isin=f"INE{abs(hash(cid)) % 1000000000:09d}"[:12],
        nse_symbol=f"SYM{cid[-4:].upper()}",
        issuer_name=f"Issuer {cid} Limited",
        normalized_legal_name=f"issuer {cid}",
        open_date=open_date,
        close_date=close_date,
        listing_date=listing_date,
        market=market,
        exchanges=exchanges,
        resolution_state=resolution_state,
        mapping_method="isin_match" if resolution_state == "verified" else "single_name_date",
        evidence={"record_ids": list(record_ids or (cid,))},
        confidence="high" if resolution_state == "verified" else "medium",
    )


def _make_outcome(
    cid: str,
    *,
    gain: float | None = 12.5,
    listing_date: str = "2024-05-13",
    status: str = "valid_nonzero",
    is_quarantined: bool = False,
    is_disputed: bool = False,
) -> OutcomeLabel:
    return OutcomeLabel(
        canonical_ipo_id=cid,
        list_open_gain_pct=gain,
        list_close_gain_pct=gain,
        list_high_gain_pct=gain,
        list_low_gain_pct=gain,
        open_label_status=status,
        open_label_reason=status,
        selected_exchange="NSE",
        is_disputed=is_disputed,
        is_quarantined=is_quarantined,
        outcome_available_utc=f"{listing_date}T04:30:00+00:00",
    )


def test_scenario60_insufficient_evidence_blocks_readiness(tmp_path: Path, live_isolation) -> None:
    """Scenario 60: empty, label-missing, quality-failed, and leakage-failed inputs stay strictly blocked."""
    empty_indices = _make_indices("2024-01-01", "2024-06-30")
    reports = evaluate_all_variants(
        reconstructed={"historical_records": [], "outcome_labels": [], "quarantine_records": []},
        identities=[],
        observations=[],
        filings=[],
        indices=empty_indices,
    )
    assert set(reports) == set(DATASET_VARIANTS)
    decisions = assess_all_variants(reports)
    for variant in DATASET_VARIANTS:
        assert reports[variant].eligible_unique_ipos == 0
        assert decisions[variant].ready_for_benchmarking is False
        assert decisions[variant].readiness_state in READINESS_STATES
        assert decisions[variant].readiness_state in ("UNAVAILABLE", "INSUFFICIENT_SOURCE_EVIDENCE")
        assert len(decisions[variant].recommended_acquisitions) >= 1

    # Source-ready NSE observation without outcome label -> INSUFFICIENT_LABEL_COVERAGE
    ident = _make_identity("ipo:IN_MAIN:nolabel:001")
    obs = SourceObservationRecord(
        observation_id="obs-1",
        canonical_ipo_id=ident.canonical_ipo_id,
        provider="nse",
        exchange="NSE",
        semantic_scope="nse_single_exchange",
        acquisition_mode="live_api",
        category="total",
        value=3.4,
        source_time_utc="2024-05-06T09:00:00+00:00",
        available_at_utc="2024-05-06T09:01:00+00:00",
        evidence_class="verified_exchange_timestamped",
        segment="IN_MAIN",
    )
    rep_nolabel = evaluate_variant_coverage(
        "C_NSE_NATIVE",
        reconstructed={"historical_records": [], "outcome_labels": []},
        identities=[ident],
        observations=[obs],
        indices=empty_indices,
    )
    assert rep_nolabel.eligible_unique_ipos == 0
    assert rep_nolabel.outcome_counts["missing"] == 1
    dec_nolabel = assess_training_readiness("C_NSE_NATIVE", rep_nolabel)
    assert dec_nolabel.readiness_state == "INSUFFICIENT_LABEL_COVERAGE"
    assert dec_nolabel.ready_for_benchmarking is False

    # Leakage and data integrity gates override even high sample counts
    high_cov = evaluate_variant_coverage(
        "A_STRUCTURAL_BASELINE",
        reconstructed={"historical_records": [], "outcome_labels": []},
        identities=[],
        indices=empty_indices,
    )
    leak_fail = LeakageAuditResult(
        schema_version="09a-exchange-native-v1",
        passed=False,
        passed_checks=(),
        violations=({"code": "FUTURE_TIMESTAMP"},),
        prohibited_columns_detected=("gmp",),
        temporal_violation_count=1,
        target_violation_count=0,
        lineage_violation_count=0,
    )
    qual_fail = DatasetQualityResult(
        schema_version="09a-exchange-native-v1",
        passed_checks=(),
        failed_checks=("DUPLICATE_CANONICAL_ID",),
        warning_checks=(),
        quarantine_counts={},
        invalid_example_ids=("ipo-1",),
        missingness_summary={},
        statistical_diagnostics={},
        eligible=False,
    )
    assert assess_training_readiness("A_STRUCTURAL_BASELINE", high_cov, leakage_result=leak_fail).readiness_state == "BLOCKED_BY_LEAKAGE"
    assert assess_training_readiness("A_STRUCTURAL_BASELINE", high_cov, quality_result=qual_fail).readiness_state == "BLOCKED_BY_DATA_INTEGRITY"


def test_scenario61_synthetic_fixtures_excluded(tmp_path: Path, live_isolation) -> None:
    """Scenario 61: synthetic_fixture observations, filings, and records are strictly excluded."""
    indices = _make_indices("2024-01-01", "2024-06-30")
    ident = _make_identity("ipo:IN_MAIN:synth:001")
    syn_hist = HistoricalIssueRecord(
        canonical_ipo_id=ident.canonical_ipo_id,
        source="fixture",
        source_dataset="synthetic.parquet",
        market="IN_MAIN",
        exchange="NSE",
        selected_exchange="NSE",
        open_date="2024-05-06",
        close_date="2024-05-08",
        listing_date="2024-05-13",
        evidence_class="synthetic_fixture",
        first_available_utc="2024-05-06T04:00:00+00:00",
        file_sha256="deadbeef",
        raw_fields={"issue_size_m": 1000.0, "lot_size": 15.0, "issue_price": 100.0},
    )
    syn_obs = SourceObservationRecord(
        observation_id="syn-obs-1",
        canonical_ipo_id=ident.canonical_ipo_id,
        provider="nse",
        exchange="NSE",
        semantic_scope="nse_single_exchange",
        acquisition_mode="synthetic_fixture",
        category="total",
        value=5.5,
        source_time_utc="2024-05-06T09:00:00+00:00",
        available_at_utc="2024-05-06T09:01:00+00:00",
        evidence_class="synthetic_fixture",
        segment="IN_MAIN",
    )
    syn_filing = FilingEvidenceRecord(
        filing_id="syn-f-1",
        canonical_ipo_id=ident.canonical_ipo_id,
        issuer_name="Synthetic Issuer",
        filing_stage="RHP",
        filing_type="RHP",
        published_at_utc="2024-05-01T00:00:00+00:00",
        available_at_utc="2024-05-01T00:00:00+00:00",
        source_url="https://example.invalid/rhp.pdf",
        manifest_sha256="abc",
        pdf_sha256="def",
        evidence_class="synthetic_fixture",
        transcription_mode="synthetic_fixture",
        financials={
            "reporting_period": "FY24",
            "statement_date": "2024-03-31",
            "period_months": 12,
            "basis": "consolidated",
            "audited": True,
            "source_document": "RHP",
            "page": 10,
            "revenue": {"value": 500.0, "unit": "INR_millions", "page": 10},
        },
    )
    reports = evaluate_all_variants(
        reconstructed={"historical_records": [syn_hist], "outcome_labels": [_make_outcome(ident.canonical_ipo_id)]},
        identities=[ident],
        observations=[syn_obs],
        filings=[syn_filing],
        indices=indices,
    )
    for variant, rep in reports.items():
        assert rep.eligible_unique_ipos == 0, f"{variant} leaked synthetic fixture"
        assert any("synthetic_fixture" in n for n in rep.notes)


def test_scenario63_historical_final_only_excluded_from_early_windows(tmp_path: Path, live_isolation) -> None:
    """Scenario 63: historical_final_only and legacy_unknown rows never enter early PIT windows or C/D/E/F."""
    indices = _make_indices("2024-01-01", "2024-06-30")
    ident = _make_identity("ipo:IN_MAIN:histonly:001")
    hist_rec = HistoricalIssueRecord(
        canonical_ipo_id=ident.canonical_ipo_id,
        source="chittorgarh",
        source_dataset="ipos.audited-v2.parquet",
        market="IN_MAIN",
        exchange="NSE",
        selected_exchange="NSE",
        open_date="2024-05-06",
        close_date="2024-05-08",
        listing_date="2024-05-13",
        evidence_class="historical_final_only",
        first_available_utc="2026-12-12T07:34:08+00:00",
        file_sha256="abc123",
        raw_fields={"issue_size_m": 1500.0, "lot_size": 20.0, "issue_price": 120.0, "sub_total": 10.0},
    )
    # Legacy snapshot in state.sqlite with provider="nse" but timestamp_provenance="legacy_unknown"
    cfg = tmp_path / "cfg"
    cfg.mkdir()
    conn = sqlite3.connect(cfg / "state.sqlite")
    conn.execute(
        f"""CREATE TABLE {snapshots.TABLE} (
            ipo_id TEXT, day TEXT, taken_at TEXT, category TEXT, value REAL,
            source TEXT, exchange TEXT, provider TEXT, observed_at_utc TEXT,
            session_date_ist TEXT, timestamp_provenance TEXT, event_kind TEXT
        )"""
    )
    conn.execute(
        f"INSERT INTO {snapshots.TABLE} VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            ident.canonical_ipo_id,
            "2024-05-06",
            "2024-05-06T09:00:00+00:00",
            "total",
            2.1,
            "nse",
            "NSE",
            "nse",
            "2024-05-06T09:00:00+00:00",
            "2024-05-06",
            "legacy_unknown",
            "legacy",
        ),
    )
    conn.commit()
    conn.close()

    hist_final_obs = SourceObservationRecord(
        observation_id="hist-obs-1",
        canonical_ipo_id=ident.canonical_ipo_id,
        provider="nse",
        exchange="NSE",
        semantic_scope="nse_single_exchange",
        acquisition_mode="historical_archive",
        category="total",
        value=10.0,
        source_time_utc="2026-12-12T07:34:08+00:00",
        available_at_utc="2026-12-12T07:34:08+00:00",
        evidence_class="historical_final_only",
        segment="IN_MAIN",
    )

    reports = evaluate_all_variants(
        reconstructed={"historical_records": [hist_rec], "outcome_labels": [_make_outcome(ident.canonical_ipo_id)]},
        identities=[ident],
        observations=[hist_final_obs],
        config_dir=cfg,
        indices=indices,
    )
    for v in ("C_NSE_NATIVE", "D_BSE_NATIVE", "E_VERIFIED_CONSOLIDATED_EXCHANGE", "F_SUBSCRIPTION_TRAJECTORY"):
        assert reports[v].eligible_unique_ipos == 0
        for early_win in ("opening_day", "day1", "day2", "closing_intraday"):
            assert reports[v].coverage_by_window[early_win] == 0
    # A_STRUCTURAL_BASELINE still works with zero subscription dependence
    assert reports["A_STRUCTURAL_BASELINE"].eligible_unique_ipos == 1


def test_scenario64_mixed_market_separation_and_non_india_exclusion(tmp_path: Path, live_isolation) -> None:
    """Scenario 64: IN_MAIN and IN_SME are strictly separated; US/HK/OTHER deals are excluded."""
    indices = _make_indices("2022-01-01", "2025-12-31")
    hist_records = []
    outcomes = []
    idents = []

    # 35 IN_MAIN across 2023-2024, 35 IN_SME across 2023-2024, 10 US rows
    for idx in range(35):
        yr = 2023 if idx < 20 else 2024
        m_day = (idx % 9) + 1
        od = f"{yr}-0{m_day}-06"
        cd = f"{yr}-0{m_day}-08"
        ld = f"{yr}-0{m_day}-13"
        for mkt in ("IN_MAIN", "IN_SME"):
            cid = f"ipo:{mkt}:co_{idx:02d}"
            idents.append(_make_identity(cid, market=mkt, open_date=od, close_date=cd, listing_date=ld))
            hist_records.append(
                HistoricalIssueRecord(
                    canonical_ipo_id=cid,
                    source="audited_parquet",
                    source_dataset="ipos.audited-v2.parquet",
                    market=mkt,
                    exchange="NSE",
                    selected_exchange="NSE",
                    open_date=od,
                    close_date=cd,
                    listing_date=ld,
                    evidence_class="historical_final_only",
                    first_available_utc="2026-12-12T07:34:08+00:00",
                    file_sha256="sha",
                    raw_fields={"issue_size_m": 500.0 + idx, "lot_size": 15.0, "issue_price": 100.0},
                )
            )
            gain = 15.0 if idx % 3 != 0 else -8.0
            outcomes.append(_make_outcome(cid, gain=gain, listing_date=ld))

    for idx in range(10):
        us_id = f"us_deal_{idx}"
        hist_records.append(
            HistoricalIssueRecord(
                canonical_ipo_id=us_id,
                source="kaggle",
                source_dataset="ipos.audited-v2.parquet",
                market="US",
                exchange="NASDAQ",
                selected_exchange=None,
                open_date="2024-03-04",
                close_date="2024-03-06",
                listing_date="2024-03-07",
                evidence_class="historical_final_only",
                first_available_utc="2026-12-12T07:34:08+00:00",
                file_sha256="sha",
                raw_fields={"issue_size_m": 500.0, "lot_size": 100.0, "issue_price": 20.0},
            )
        )
        outcomes.append(_make_outcome(us_id, gain=25.0, listing_date="2024-03-07"))

    rep_a = evaluate_variant_coverage(
        "A_STRUCTURAL_BASELINE",
        reconstructed={"historical_records": hist_records, "outcome_labels": outcomes},
        identities=idents,
        indices=indices,
    )
    assert rep_a.total_unique_ipos == 70
    assert rep_a.eligible_unique_ipos == 70
    assert rep_a.mainboard_eligible == 35
    assert rep_a.sme_eligible == 35
    assert any("non-India" in n for n in rep_a.notes)

    split_recs = extract_variant_split_records(
        "A_STRUCTURAL_BASELINE",
        reconstructed={"historical_records": hist_records, "outcome_labels": outcomes},
        identities=idents,
        indices=indices,
    )
    folds = build_chronological_splits(split_recs, min_train_events=20, step_by="year")
    assert len(folds) == 2
    assert {f["market"] for f in folds} == {"IN_MAIN", "IN_SME"}
    for f in folds:
        assert all(cid.startswith(f"ipo:{f['market']}:") for cid in f["train_ids"])
        assert all(cid.startswith(f"ipo:{f['market']}:") for cid in f["test_ids"])
        assert set(f["train_ids"]).isdisjoint(set(f["test_ids"]))


def test_scenario65_missing_semantics_prevent_consolidation(tmp_path: Path, live_isolation) -> None:
    """Scenario 65: missing consolidation semantics block E_VERIFIED_CONSOLIDATED_EXCHANGE; verified semantics unlock it."""
    indices = _make_indices("2024-01-01", "2024-06-30")
    ident = _make_identity("ipo:IN_MAIN:cons:001", resolution_state="verified")
    outcome = _make_outcome(ident.canonical_ipo_id)

    nse_unverified = SourceObservationRecord(
        observation_id="nse-1",
        canonical_ipo_id=ident.canonical_ipo_id,
        provider="nse",
        exchange="NSE",
        semantic_scope="nse_single_exchange",
        acquisition_mode="live_api",
        category="total",
        value=2.0,
        quantity_bid=2_000_000,
        quantity_offered=1_000_000,
        denominator_scope="unknown",
        anchor_scope="unknown",
        source_time_utc="2024-05-06T09:00:00+00:00",
        available_at_utc="2024-05-06T09:01:00+00:00",
        evidence_class="verified_exchange_timestamped",
        segment="IN_MAIN",
        provenance={},
    )
    bse_unverified = SourceObservationRecord(
        observation_id="bse-1",
        canonical_ipo_id=ident.canonical_ipo_id,
        provider="bse",
        exchange="BSE",
        semantic_scope="bse_exchange_only",
        acquisition_mode="live_api",
        category="total",
        value=1.5,
        quantity_bid=1_500_000,
        quantity_offered=1_000_000,
        denominator_scope="unknown",
        anchor_scope="unknown",
        source_time_utc="2024-05-06T09:05:00+00:00",
        available_at_utc="2024-05-06T09:06:00+00:00",
        evidence_class="verified_exchange_timestamped",
        segment="IN_MAIN",
        provenance={},
    )

    rep_blocked = evaluate_variant_coverage(
        "E_VERIFIED_CONSOLIDATED_EXCHANGE",
        reconstructed={"historical_records": [], "outcome_labels": [outcome]},
        identities=[ident],
        observations=[nse_unverified, bse_unverified],
        indices=indices,
    )
    assert rep_blocked.semantics_established is False
    assert rep_blocked.eligible_unique_ipos == 0
    dec_blocked = assess_training_readiness("E_VERIFIED_CONSOLIDATED_EXCHANGE", rep_blocked)
    assert dec_blocked.readiness_state == "INSUFFICIENT_SOURCE_EVIDENCE"
    assert dec_blocked.ready_for_benchmarking is False

    # Now supply verified non-overlapping pools & denominator/anchor semantics
    prov_ok = {"non_overlapping_bid_pools": True, "consolidation_verified": True}
    nse_ok = SourceObservationRecord(
        **{**nse_unverified.to_dict(), "denominator_scope": "same_issue", "anchor_scope": "ex_anchor", "provenance": prov_ok}
    )
    bse_ok = SourceObservationRecord(
        **{**bse_unverified.to_dict(), "denominator_scope": "same_issue", "anchor_scope": "ex_anchor", "provenance": prov_ok}
    )
    rep_ok = evaluate_variant_coverage(
        "E_VERIFIED_CONSOLIDATED_EXCHANGE",
        reconstructed={"historical_records": [], "outcome_labels": [outcome]},
        identities=[ident],
        observations=[nse_ok, bse_ok],
        indices=indices,
    )
    assert rep_ok.semantics_established is True
    assert rep_ok.eligible_unique_ipos == 1


def test_unique_ipo_deduplication_across_repeated_snapshots(tmp_path: Path, live_isolation) -> None:
    """Repeated snapshot rows (12 snapshots across windows/categories) must count as 1 unique IPO event."""
    indices = _make_indices("2024-01-01", "2024-06-30")
    ident = _make_identity("ipo:IN_MAIN:dedup:001", resolution_state="verified")
    outcome = _make_outcome(ident.canonical_ipo_id, gain=22.0)

    repeated_obs = []
    for day_offset, cat in [
        (0, "total"),
        (0, "qib"),
        (0, "nii"),
        (0, "retail"),
        (1, "total"),
        (1, "qib"),
        (1, "nii"),
        (1, "retail"),
        (2, "total"),
        (2, "qib"),
        (2, "nii"),
        (2, "retail"),
    ]:
        ts = f"2024-05-0{6 + day_offset}T08:30:00+00:00"
        repeated_obs.append(
            SourceObservationRecord(
                observation_id=f"obs-{day_offset}-{cat}",
                canonical_ipo_id=ident.canonical_ipo_id,
                provider="nse",
                exchange="NSE",
                semantic_scope="nse_single_exchange",
                acquisition_mode="live_api",
                category=cat,
                value=float(day_offset + 1),
                source_time_utc=ts,
                available_at_utc=ts,
                evidence_class="verified_exchange_timestamped",
                segment="IN_MAIN",
            )
        )

    rep_c = evaluate_variant_coverage(
        "C_NSE_NATIVE",
        reconstructed={"historical_records": [], "outcome_labels": [outcome]},
        identities=[ident],
        observations=repeated_obs,
        indices=indices,
    )
    assert rep_c.eligible_unique_ipos == 1
    assert rep_c.independent_listing_events == 1
    assert rep_c.effective_sample_size == 1

    rep_f = evaluate_variant_coverage(
        "F_SUBSCRIPTION_TRAJECTORY",
        reconstructed={"historical_records": [], "outcome_labels": [outcome]},
        identities=[ident],
        observations=repeated_obs,
        indices=indices,
    )
    assert rep_f.eligible_unique_ipos == 1
    assert rep_f.independent_listing_events == 1
    assert rep_f.coverage_by_window["day1"] == 1
    assert rep_f.coverage_by_window["day2"] == 1
    assert rep_f.coverage_by_window["close"] == 1


def test_chronological_splits_strict_pit_and_zero_cross_fold_overlap(tmp_path: Path, live_isolation) -> None:
    """Strict PIT enforcement: outcome_available_utc < fold_cutoff_utc (equality rejected) & zero ID overlap."""
    records = []
    # Train pool in 2023 (5 events)
    for i in range(5):
        records.append({
            "canonical_ipo_id": f"ipo_2023_{i}",
            "market": "IN_MAIN",
            "cutoff_utc": f"2023-06-0{i+1}T04:15:00+00:00",
            "outcome_available_utc": f"2023-06-1{i+1}T04:30:00+00:00",
            "eligible": True,
        })
    # Boundary event whose outcome_available_utc == 2024 fold_cutoff_utc (MUST NOT enter 2024 train!)
    records.append({
        "canonical_ipo_id": "ipo_boundary_eq",
        "market": "IN_MAIN",
        "cutoff_utc": "2023-12-26T04:15:00+00:00",
        "outcome_available_utc": "2024-01-10T04:15:00+00:00",
        "eligible": True,
    })
    # Multi-window snapshot entries for the same 2024 test IPO (must deduplicate to 1 event)
    records.append({
        "canonical_ipo_id": "ipo_2024_test",
        "market": "IN_MAIN",
        "window": "pre_open",
        "cutoff_utc": "2024-01-10T04:15:00+00:00",
        "outcome_available_utc": "2024-01-17T04:30:00+00:00",
        "eligible": True,
    })
    records.append({
        "canonical_ipo_id": "ipo_2024_test",
        "market": "IN_MAIN",
        "window": "close",
        "cutoff_utc": "2024-01-12T12:30:00+00:00",
        "outcome_available_utc": "2024-01-17T04:30:00+00:00",
        "eligible": True,
    })

    folds = build_chronological_splits(records, min_train_events=5, step_by="year")
    assert len(folds) == 1
    fold = folds[0]
    assert fold["market"] == "IN_MAIN"
    assert fold["period"] == "2024"
    assert fold["train_count"] == 5
    assert "ipo_boundary_eq" not in fold["train_ids"]
    assert fold["test_ids"] == ("ipo_2024_test",)
    assert fold["train_latest_outcome_utc"] < fold["fold_cutoff_utc"]
    assert set(fold["train_ids"]).isdisjoint(set(fold["test_ids"]))


def test_threshold_sensitivity_and_sqlite_store_integration(tmp_path: Path, live_isolation) -> None:
    """Verify n>=30 vs n>=100 vs >=2 years sensitivity and isolated SQLite observation/filing stores."""
    # Sensitivity across 45 events in 2 years (passes n>=30 & >=2yr, fails n>=100 -> LIMITED_SAMPLE_SIZE)
    indices = _make_indices("2022-10-01", "2025-12-31")
    hist = []
    outs = []
    idents = []
    for i in range(45):
        yr = 2023 if i < 22 else 2024
        mo = (i % 9) + 1
        cid = f"ipo:IN_MAIN:sens_{i:02d}"
        od, cd, ld = f"{yr}-0{mo}-06", f"{yr}-0{mo}-08", f"{yr}-0{mo}-13"
        idents.append(_make_identity(cid, market="IN_MAIN", open_date=od, close_date=cd, listing_date=ld))
        hist.append(
            HistoricalIssueRecord(
                canonical_ipo_id=cid,
                source="audited_parquet",
                source_dataset="tmp.parquet",
                market="IN_MAIN",
                exchange="NSE",
                selected_exchange="NSE",
                open_date=od,
                close_date=cd,
                listing_date=ld,
                evidence_class="historical_final_only",
                first_available_utc="2026-12-12T07:34:08+00:00",
                file_sha256="sha",
                raw_fields={"issue_size_m": 800.0, "lot_size": 15.0, "issue_price": 100.0},
            )
        )
        outs.append(_make_outcome(cid, gain=10.0 if i % 2 == 0 else -5.0, listing_date=ld))

    rep_45 = evaluate_variant_coverage(
        "A_STRUCTURAL_BASELINE",
        reconstructed={"historical_records": hist, "outcome_labels": outs},
        identities=idents,
        indices=indices,
    )
    dec_45 = assess_training_readiness("A_STRUCTURAL_BASELINE", rep_45)
    assert dec_45.readiness_state == "LIMITED_SAMPLE_SIZE"
    assert dec_45.ready_for_benchmarking is False
    assert dec_45.proposed_criteria["is_physical_law"] is False
    assert any("n >= 30 unique IPOs): PASS" in s for s in dec_45.sensitivity_notes)
    assert any("n >= 100 unique IPOs): FAIL" in s for s in dec_45.sensitivity_notes)

    # Single-year check (45 events all in 2024 -> INSUFFICIENT_TEMPORAL_COVERAGE)
    hist_1yr = [
        HistoricalIssueRecord(**{**r.to_dict(), "open_date": "2024-05-06", "close_date": "2024-05-08", "listing_date": "2024-05-13"})
        for r in hist
    ]
    outs_1yr = [
        OutcomeLabel(**{**o.to_dict(), "outcome_available_utc": "2024-05-13T04:30:00+00:00"})
        for o in outs
    ]
    idents_1yr = [
        CanonicalIPOIdentity(**{**idn.to_dict(), "open_date": "2024-05-06", "close_date": "2024-05-08", "listing_date": "2024-05-13"})
        for idn in idents
    ]
    rep_1yr = evaluate_variant_coverage(
        "A_STRUCTURAL_BASELINE",
        reconstructed={"historical_records": hist_1yr, "outcome_labels": outs_1yr},
        identities=idents_1yr,
        indices=indices,
    )
    dec_1yr = assess_training_readiness("A_STRUCTURAL_BASELINE", rep_1yr)
    assert dec_1yr.readiness_state == "INSUFFICIENT_TEMPORAL_COVERAGE"

    # Isolated tmp_path SQLite filing_import.sqlite check for G_FUNDAMENTAL_MARKET_CONTEXT
    cfg = tmp_path / "isolated_cfg"
    cfg.mkdir()
    f_db = cfg / filing_import.DB_NAME
    f_conn = sqlite3.connect(f_db)
    f_conn.execute("CREATE TABLE filings (ipo_id TEXT, revision INTEGER, record_json TEXT)")
    filing_payload = {
        "filing_id": "f-001",
        "ipo_id": idents[0].canonical_ipo_id,
        "issuer_name": idents[0].issuer_name,
        "filing_stage": "RHP",
        "filing_type": "RHP",
        "published_at": "2023-01-01T00:00:00+00:00",
        "available_at": "2023-01-01T00:00:00+00:00",
        "source_url": "https://example.invalid/rhp.pdf",
        "sha256": "abc",
        "revision": 1,
        "pdf_contents_independently_verified": True,
        "issue_terms": {
            "open_date": {"value": "2023-01-06", "page": 1},
            "close_date": {"value": "2023-01-08", "page": 1},
            "listing_date": {"value": "2023-01-13", "page": 1},
        },
        "financials": {
            "reporting_period": "FY22",
            "statement_date": "2022-03-31",
            "period_months": 12,
            "basis": "consolidated",
            "audited": True,
            "source_document": "RHP",
            "page": 120,
            "revenue": {"value": 1200.0, "unit": "INR_millions", "page": 120},
            "pat": {"value": 150.0, "unit": "INR_millions", "page": 120},
        },
    }
    f_conn.execute("INSERT INTO filings VALUES (?, ?, ?)", (idents[0].canonical_ipo_id, 1, json.dumps(filing_payload)))
    f_conn.commit()
    f_conn.close()

    rep_g = evaluate_variant_coverage(
        "G_FUNDAMENTAL_MARKET_CONTEXT",
        reconstructed={"historical_records": [], "outcome_labels": [outs[0]]},
        identities=[idents[0]],
        config_dir=cfg,
        indices=indices,
    )
    assert rep_g.eligible_unique_ipos == 1
    assert rep_g.feature_completeness["revenue"] == 1.0
    assert rep_g.feature_completeness["idx_ret_20d"] == 1.0


def test_verified_flat_and_bse_native_observation_store(tmp_path: Path, live_isolation) -> None:
    """Verify verified_flat outcomes, D_BSE_NATIVE isolation, and tmp_path observation_store.sqlite loading."""
    indices = _make_indices("2024-01-01", "2024-06-30")
    ident = _make_identity("ipo:IN_SME:bse_flat:001", market="IN_SME", exchanges=("BSE",), resolution_state="verified")
    flat_out = _make_outcome(ident.canonical_ipo_id, gain=0.0, status="verified_flat")

    cfg = tmp_path / "obs_cfg"
    cfg.mkdir()
    obs_db = cfg / "observation_store.sqlite"
    observation_store.record_provider_cycle(
        provider="bse",
        fetch_id="bse-fetch-1",
        observed_at=datetime(2024, 5, 6, 9, 1, tzinfo=timezone.utc),
        rows=[
            {
                "ipo_id": ident.canonical_ipo_id,
                "exchange": "BSE",
                "semantic_scope": "bse_exchange_only",
                "acquisition_mode": "live_http",
                "category": "total",
                "value": 2.4,
                "source_time": "2024-05-06T09:00:00+00:00",
                "segment": "IN_SME",
            }
        ],
        db_path=obs_db,
        semantic_scope="bse_exchange_only",
    )

    rep_d = evaluate_variant_coverage(
        "D_BSE_NATIVE",
        reconstructed={"historical_records": [], "outcome_labels": [flat_out]},
        identities=[ident],
        config_dir=cfg,
        indices=indices,
    )
    assert rep_d.eligible_unique_ipos == 1
    assert rep_d.sme_eligible == 1
    assert rep_d.mainboard_eligible == 0
    assert rep_d.outcome_counts["verified_flat"] == 1
    assert rep_d.outcome_counts["positive"] == 0
    assert rep_d.outcome_counts["negative"] == 0

    rep_c = evaluate_variant_coverage(
        "C_NSE_NATIVE",
        reconstructed={"historical_records": [], "outcome_labels": [flat_out]},
        identities=[ident],
        config_dir=cfg,
        indices=indices,
    )
    assert rep_c.eligible_unique_ipos == 0

