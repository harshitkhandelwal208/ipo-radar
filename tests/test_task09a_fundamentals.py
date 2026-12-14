"""Tests for Task 09A.4 prospectus and fundamental features (Scenarios 28-37)."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import pytest

from ipo_radar.data.exchange_native.contracts import FeatureProvenance, FilingEvidenceRecord
from ipo_radar.data.exchange_native.fundamentals import (
    FinancialValidationError,
    build_historical_metadata_filing,
    coerce_filing_record,
    extract_structural_and_fundamental_features,
    normalize_financial_block,
    normalize_monetary_amount,
    normalize_percentage_value,
    select_point_in_time_filing,
)
from ipo_radar.live import filing_import


def _valid_financial_block(**overrides) -> dict:
    base = {
        "reporting_period": "FY2025",
        "statement_date": "2025-03-31",
        "period_months": 12,
        "basis": "consolidated",
        "audited": True,
        "source_document": "RHP",
        "page": 210,
        "unit": "INR_crore",
        "eps_basis": "diluted",
        "metrics": {
            "revenue": {"value": 100.0, "unit": "INR_crore", "page": 210},
            "prior_revenue": {"value": 80.0, "unit": "INR_crore", "reporting_period": "FY2024", "period_months": 12, "page": 210},
            "pat": {"value": 15.0, "unit": "INR_crore", "page": 210},
            "prior_pat": {"value": 10.0, "unit": "INR_crore", "reporting_period": "FY2024", "period_months": 12, "page": 210},
            "ebitda": {"value": 24.0, "unit": "INR_crore", "page": 211},
            "ebit": {"value": 20.0, "unit": "INR_crore", "page": 211},
            "ocf": {"value": 18.0, "unit": "INR_crore", "page": 212},
            "net_worth": {"value": 75.0, "unit": "INR_crore", "page": 213},
            "total_assets": {"value": 150.0, "unit": "INR_crore", "page": 213},
            "borrowings": {"value": 30.0, "unit": "INR_crore", "page": 213},
            "capital_employed": {"value": 105.0, "unit": "INR_crore", "page": 213},
            "eps": {"value": 10.0, "unit": "INR", "eps_basis": "diluted", "page": 214},
            "promoter_holding_pre_pct": {"value": 0.72, "unit": "fraction", "page": 65},
        },
    }
    base.update(overrides)
    return base


def _make_filing(
    *,
    filing_id: str,
    filing_type: str,
    filing_stage: str,
    published_at_utc: str,
    available_at_utc: str,
    terms: dict | None = None,
    financials: dict | None = None,
    page_evidence: dict | None = None,
    revision: int = 1,
) -> FilingEvidenceRecord:
    default_terms = {
        "price_band_low": {"value": 100.0, "unit": "INR", "page": 12},
        "price_band_high": {"value": 110.0, "unit": "INR", "page": 12},
        "issue_size": {"value": 500.0, "unit": "INR_crore", "page": 35},
        "fresh_issue": {"value": 400.0, "unit": "INR_crore", "page": 35},
        "offer_for_sale": {"value": 100.0, "unit": "INR_crore", "page": 35},
        "lot_size": {"value": 135, "unit": "shares", "page": 14},
        "face_value": {"value": 10.0, "unit": "INR", "page": 12},
        "qib_allocation_pct": {"value": 50.0, "unit": "percent", "page": 40},
        "nii_allocation_pct": {"value": 15.0, "unit": "percent", "page": 40},
        "retail_allocation_pct": {"value": 35.0, "unit": "percent", "page": 40},
        "listing_exchange": {"value": "NSE+BSE", "unit": "text", "page": 1},
        "issue_type": {"value": "book_built", "unit": "text", "page": 1},
        "industry": {"value": "Industrials", "unit": "text", "page": 88},
    }
    used_terms = default_terms if terms is None else terms
    used_pages = page_evidence if page_evidence is not None else {
        k: v["page"] for k, v in used_terms.items() if isinstance(v, dict) and isinstance(v.get("page"), int)
    }
    return FilingEvidenceRecord(
        filing_id=filing_id,
        canonical_ipo_id="IN_MAIN:EXAMPLE",
        issuer_name="Example Industries Limited",
        filing_stage=filing_stage,
        filing_type=filing_type,
        published_at_utc=published_at_utc,
        available_at_utc=available_at_utc,
        source_url="https://www.sebi.gov.in/filings/example.pdf",
        manifest_sha256="a" * 64,
        pdf_sha256="b" * 64,
        revision=revision,
        terms=used_terms,
        financials={} if financials is None else financials,
        page_evidence=used_pages,
    )


# Scenario 28: Draft vs final filing + strict pre-close issue_price prohibition
def test_scenario_28_draft_vs_final_filing_and_pre_close_proxy() -> None:
    drhp = _make_filing(
        filing_id="f_drhp",
        filing_type="DRHP",
        filing_stage="draft",
        published_at_utc="2026-11-01T10:00:00+00:00",
        available_at_utc="2026-11-01T12:00:00+00:00",
        terms={
            "fresh_issue": {"value": 350.0, "unit": "INR_crore", "page": 20},
            "face_value": {"value": 10.0, "unit": "INR", "page": 10},
        },
        financials=_valid_financial_block(source_document="DRHP"),
    )
    rhp = _make_filing(
        filing_id="f_rhp",
        filing_type="RHP",
        filing_stage="red_herring",
        published_at_utc="2026-12-10T10:00:00+00:00",
        available_at_utc="2026-12-10T12:00:00+00:00",
        financials=_valid_financial_block(source_document="RHP"),
    )
    final_prospectus = _make_filing(
        filing_id="f_final",
        filing_type="PROSPECTUS",
        filing_stage="final",
        published_at_utc="2026-12-18T14:00:00+00:00",
        available_at_utc="2026-12-18T15:00:00+00:00",
        terms={
            **_make_filing(
                filing_id="tmp", filing_type="RHP", filing_stage="red_herring",
                published_at_utc="2026-12-10T10:00:00+00:00", available_at_utc="2026-12-10T12:00:00+00:00"
            ).terms,
            "issue_price": {"value": 110.0, "unit": "INR", "page": 1},
        },
        financials=_valid_financial_block(source_document="PROSPECTUS"),
    )

    # At pre_open (2026-12-15T04:15:00Z), final_prospectus is post-cutoff -> excluded; RHP selected
    pre_open_sel = select_point_in_time_filing(
        [drhp, rhp, final_prospectus],
        cutoff_utc="2026-12-15T04:15:00+00:00",
    )
    assert pre_open_sel.eligible is True
    assert pre_open_sel.selected is not None
    assert pre_open_sel.selected.filing_id == "f_rhp"
    assert pre_open_sel.future_excluded_count == 1

    # Even if a filing carrying issue_price is inspected at pre_open/opening_day/day1/day2, issue_price is forbidden
    for win in ("pre_open", "opening_day", "day1", "day2"):
        feats = extract_structural_and_fundamental_features(
            final_prospectus,
            window=win,
            market="IN_MAIN",
            pre_issue_shares=15_000_000,
        )
        assert feats.price_reference_kind == "price_band_mid_proxy"
        assert feats.features["issue_price"] is None
        assert feats.provenance["issue_price"].missing_reason == "forbidden_before_close"
        assert feats.provenance["issue_price"].eligible is False
        assert feats.features["price_band_mid_proxy"] == pytest.approx(105.0)
        assert feats.features["pe_ratio"] == pytest.approx(10.5)  # 105 / 10, NOT 110 / 10

    # At pre_listing (2026-12-22T03:30:00Z), final_prospectus IS available and issue_price IS allowed
    pre_list_sel = select_point_in_time_filing(
        [drhp, rhp, final_prospectus],
        cutoff_utc="2026-12-22T03:30:00+00:00",
    )
    assert pre_list_sel.selected is not None
    assert pre_list_sel.selected.filing_id == "f_final"
    post_feats = extract_structural_and_fundamental_features(
        pre_list_sel.selected,
        window="pre_listing",
        market="IN_MAIN",
        pre_issue_shares=15_000_000,
    )
    assert post_feats.price_reference_kind == "issue_price"
    assert post_feats.features["issue_price"] == pytest.approx(110.0)
    assert post_feats.features["pe_ratio"] == pytest.approx(11.0)
    assert all(isinstance(p, FeatureProvenance) for p in post_feats.provenance.values())


# Scenario 29: Addendum after cutoff
def test_scenario_29_addendum_after_cutoff() -> None:
    rhp = _make_filing(
        filing_id="f_rhp",
        filing_type="RHP",
        filing_stage="red_herring",
        published_at_utc="2026-12-10T10:00:00+00:00",
        available_at_utc="2026-12-10T12:00:00+00:00",
        financials=_valid_financial_block(),
    )
    addendum = _make_filing(
        filing_id="f_addendum",
        filing_type="ADDENDUM",
        filing_stage="amendment",
        published_at_utc="2026-12-15T11:00:00+00:00",
        available_at_utc="2026-12-15T13:00:00+00:00",
        terms={
            "price_band_low": {"value": 115.0, "unit": "INR", "page": 2},
            "price_band_high": {"value": 125.0, "unit": "INR", "page": 2},
        },
    )

    # At pre_open (before addendum), addendum must NOT leak
    sel_before = select_point_in_time_filing([rhp, addendum], cutoff_utc="2026-12-15T04:15:00+00:00")
    assert sel_before.selected is not None
    assert sel_before.selected.filing_id == "f_rhp"
    assert sel_before.future_excluded_count == 1
    feats_before = extract_structural_and_fundamental_features(sel_before.selected, window="pre_open", market="IN_MAIN")
    assert feats_before.features["price_band_mid_proxy"] == pytest.approx(105.0)

    # Between published_at (11:00) and available_at (13:00), addendum still not available -> excluded
    sel_mid = select_point_in_time_filing([rhp, addendum], cutoff_utc="2026-12-15T12:00:00+00:00")
    assert sel_mid.selected is not None
    assert sel_mid.selected.filing_id == "f_rhp"

    # After available_at (13:00), addendum overlays price band while preserving unamended RHP terms & financials
    sel_after = select_point_in_time_filing([rhp, addendum], cutoff_utc="2026-12-16T12:00:00+00:00")
    assert sel_after.selected is not None
    assert sel_after.applied_filing_ids == ("f_rhp", "f_addendum")
    feats_after = extract_structural_and_fundamental_features(sel_after.selected, window="day2", market="IN_MAIN")
    assert feats_after.features["price_band_mid_proxy"] == pytest.approx(120.0)
    assert feats_after.features["issue_size_m"] == pytest.approx(5000.0)
    assert feats_after.features["revenue_m"] == pytest.approx(1000.0)


# Scenario 30: Financial period mismatch & partial period anti-annualization
def test_scenario_30_financial_period_mismatch_and_no_silent_annualization() -> None:
    # 1. Partial 6M period (H1_FY26): valid partial metrics allowed, but NO silent annualization for PE/ROE/ROCE/SizeToRev
    partial_fin = {
        "reporting_period": "H1_FY26",
        "statement_date": "2025-09-30",
        "period_months": 6,
        "basis": "consolidated",
        "audited": False,
        "source_document": "RHP",
        "page": 220,
        "unit": "INR_crore",
        "eps_basis": "basic",
        "metrics": {
            "revenue": {"value": 60.0, "unit": "INR_crore", "page": 220},
            "pat": {"value": 9.0, "unit": "INR_crore", "page": 220},
            "ebitda": {"value": 15.0, "unit": "INR_crore", "page": 220},
            "net_worth": {"value": 80.0, "unit": "INR_crore", "page": 221},
            "eps": {"value": 4.5, "unit": "INR", "eps_basis": "basic", "page": 222},
        },
    }
    norm_partial = normalize_financial_block(partial_fin)
    assert norm_partial.valid is True
    assert norm_partial.is_partial_period is True
    assert norm_partial.period_months == 6

    partial_filing = _make_filing(
        filing_id="f_partial",
        filing_type="RHP",
        filing_stage="red_herring",
        published_at_utc="2026-12-10T10:00:00+00:00",
        available_at_utc="2026-12-10T12:00:00+00:00",
        financials=partial_fin,
    )
    feats_partial = extract_structural_and_fundamental_features(
        partial_filing, window="pre_open", market="IN_MAIN", pre_issue_shares=20_000_000
    )
    assert feats_partial.features["revenue_m"] == pytest.approx(600.0)  # not silently doubled to 1200!
    assert feats_partial.features["ebitda_margin_pct"] == pytest.approx(25.0)
    assert feats_partial.features["pe_ratio"] is None
    assert feats_partial.provenance["pe_ratio"].missing_reason == "partial_period_no_silent_annualization"
    assert feats_partial.features["roe_pct"] is None
    assert feats_partial.features["size_to_revenue"] is None

    # 2. Explicit annualization flag is refused
    annualized_block = dict(partial_fin, annualized=True)
    assert normalize_financial_block(annualized_block).valid is False
    assert "silent_annualization_refused" in normalize_financial_block(annualized_block).rejection_reasons

    # 3. Contradictory reporting_period vs period_months (FY2025 with 6 months)
    bad_period = _valid_financial_block(period_months=6)
    norm_bad = normalize_financial_block(bad_period)
    assert norm_bad.valid is False
    assert "reporting_period_months_mismatch" in norm_bad.rejection_reasons

    # 4. Mixing periods across numerator/denominator (PAT from H1_FY26 mixed into FY2025 block)
    mixed_metrics = _valid_financial_block()
    mixed_metrics["metrics"] = dict(mixed_metrics["metrics"])
    mixed_metrics["metrics"]["pat"] = {"value": 8.0, "unit": "INR_crore", "reporting_period": "H1_FY26", "period_months": 6, "page": 210}
    norm_mixed = normalize_financial_block(mixed_metrics)
    assert norm_mixed.valid is False
    assert "period_mismatch" in norm_mixed.rejection_reasons

    # 5. Mixing consolidated and standalone bases
    mixed_basis = _valid_financial_block()
    mixed_basis["metrics"] = dict(mixed_basis["metrics"])
    mixed_basis["metrics"]["net_worth"] = {"value": 75.0, "unit": "INR_crore", "basis": "standalone", "page": 213}
    norm_basis = normalize_financial_block(mixed_basis)
    assert norm_basis.valid is False
    assert "basis_mismatch" in norm_basis.rejection_reasons


# Scenario 31: INR / INR_lakh / INR_crore conversion & filing_import v1 backward compatibility
def test_scenario_31_unit_conversions_and_v1_filing_import_compat(tmp_path: Path) -> None:
    assert normalize_monetary_amount(100, "INR_lakh", target_unit="INR_millions") == pytest.approx(10.0)
    assert normalize_monetary_amount(10, "INR_crore", target_unit="INR_millions") == pytest.approx(100.0)
    assert normalize_monetary_amount(5_000_000, "INR", target_unit="INR_millions") == pytest.approx(5.0)
    assert normalize_monetary_amount(2.5, "INR_lakh", target_unit="INR") == pytest.approx(250_000.0)
    assert normalize_percentage_value(0.245, "fraction") == pytest.approx(24.5)
    assert normalize_percentage_value(24.5, "percent") == pytest.approx(24.5)

    # Mixed units inside one financial block normalize cleanly
    mixed_units_fin = _valid_financial_block()
    mixed_units_fin["metrics"] = {
        "revenue": {"value": 5000.0, "unit": "INR_lakh", "page": 210},        # 500 INR_millions
        "pat": {"value": 5.0, "unit": "INR_crore", "page": 210},              # 50 INR_millions
        "net_worth": {"value": 250_000_000.0, "unit": "INR", "page": 213},    # 250 INR_millions
        "eps": {"value": 5.0, "unit": "INR", "eps_basis": "basic", "page": 214},
    }
    norm = normalize_financial_block(mixed_units_fin)
    assert norm.valid is True
    assert norm.metrics["revenue"]["value"] == pytest.approx(500.0)
    assert norm.metrics["pat"]["value"] == pytest.approx(50.0)
    assert norm.metrics["net_worth"]["value"] == pytest.approx(250.0)

    # Round-trip backward compatibility with Task 08G.4 filing_import.py (manifest schema v1 in tmp_path)
    cfg = tmp_path / "cfg"
    cfg.mkdir(mode=0o700)
    pdf_path = tmp_path / "example-rhp.pdf"
    pdf_bytes = b"%PDF-1.4\n1 0 obj\n<<>>\nendobj\n%%EOF\n"
    pdf_path.write_bytes(pdf_bytes)
    manifest = {
        "schema_version": 1,
        "ipo_id": "IN_SME:COMPAT1",
        "issuer_name": "Compat SME Limited",
        "filing_type": "RHP",
        "source_url": "https://www.bseindia.com/sme/compat-rhp.pdf",
        "pdf_path": "example-rhp.pdf",
        "sha256": hashlib.sha256(pdf_bytes).hexdigest(),
        "published_at": "2026-12-01T10:00:00+05:30",
        "issue_terms": {
            "price_band_low": {"value": 90, "unit": "INR", "page": 1},
            "price_band_high": {"value": 96, "unit": "INR", "page": 1},
            "issue_size": {"value": 48, "unit": "INR_crore", "page": 5},
            "fresh_issue": {"value": 48, "unit": "INR_crore", "page": 5},
            "lot_size": {"value": 1200, "unit": "shares", "page": 6},
        },
    }
    manifest_path = tmp_path / "example-rhp.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    imp = filing_import.import_filing(manifest_path, config_dir=cfg, apply=True)
    assert imp["status"] == "imported"
    hist = filing_import.filing_history(config_dir=cfg, ipo_id="IN_SME:COMPAT1")
    assert hist["count"] == 1

    sel = select_point_in_time_filing(hist["records"], cutoff_utc="2026-12-20T00:00:00+00:00")
    assert sel.eligible is True
    assert sel.selected is not None
    v1_feats = extract_structural_and_fundamental_features(sel.selected, window="pre_open", market="IN_SME")
    assert v1_feats.normalized_financials.present is False
    assert v1_feats.normalized_financials.valid is True
    assert v1_feats.features["issue_size_m"] == pytest.approx(480.0)
    assert v1_feats.features["ofs_m"] == pytest.approx(0.0)
    assert v1_feats.features["min_application_inr"] == pytest.approx(1200 * 96.0)
    assert v1_feats.features["pe_ratio"] is None


# Scenario 32: Negative EPS / loss-making firms
def test_scenario_32_negative_eps_loss_making_never_positive_pe() -> None:
    loss_fin = _valid_financial_block()
    loss_fin["metrics"] = {
        "revenue": {"value": 80.0, "unit": "INR_crore", "page": 210},
        "pat": {"value": -12.0, "unit": "INR_crore", "page": 210},
        "eps": {"value": -4.0, "unit": "INR", "eps_basis": "diluted", "page": 214},
        "net_worth": {"value": 50.0, "unit": "INR_crore", "page": 213},
    }
    filing = _make_filing(
        filing_id="f_loss",
        filing_type="RHP",
        filing_stage="red_herring",
        published_at_utc="2026-12-10T10:00:00+00:00",
        available_at_utc="2026-12-10T12:00:00+00:00",
        financials=loss_fin,
    )
    feats = extract_structural_and_fundamental_features(
        filing, window="pre_open", market="IN_MAIN", pre_issue_shares=30_000_000
    )
    assert feats.features["is_loss_making"] == 1.0
    assert feats.features["pe_ratio"] is None
    assert feats.provenance["pe_ratio"].missing_reason == "loss_making_or_non_positive_earnings"
    assert feats.provenance["pe_ratio"].eligible is False
    assert feats.features["ocf_to_pat"] is None


# Scenario 33: Zero denominators safely rejected to None
def test_scenario_33_zero_denominators_rejected_to_none() -> None:
    zero_fin = _valid_financial_block()
    zero_fin["metrics"] = {
        "revenue": {"value": 0.0, "unit": "INR_crore", "page": 210},
        "pat": {"value": 0.0, "unit": "INR_crore", "page": 210},
        "ebitda": {"value": 10.0, "unit": "INR_crore", "page": 211},
        "ebit": {"value": 8.0, "unit": "INR_crore", "page": 211},
        "ocf": {"value": 5.0, "unit": "INR_crore", "page": 212},
        "net_worth": {"value": 0.0, "unit": "INR_crore", "page": 213},
        "borrowings": {"value": 20.0, "unit": "INR_crore", "page": 213},
        "capital_employed": {"value": 0.0, "unit": "INR_crore", "page": 213},
        "eps": {"value": 0.0, "unit": "INR", "eps_basis": "basic", "page": 214},
    }
    filing = _make_filing(
        filing_id="f_zero",
        filing_type="RHP",
        filing_stage="red_herring",
        published_at_utc="2026-12-10T10:00:00+00:00",
        available_at_utc="2026-12-10T12:00:00+00:00",
        financials=zero_fin,
    )
    feats = extract_structural_and_fundamental_features(
        filing, window="pre_open", market="IN_MAIN", pre_issue_shares=10_000_000
    )
    for ratio_name in (
        "pe_ratio",
        "pb_ratio",
        "size_to_revenue",
        "size_to_net_worth",
        "ebitda_margin_pct",
        "pat_margin_pct",
        "roe_pct",
        "roce_pct",
        "debt_to_equity",
        "ocf_to_pat",
    ):
        assert feats.features[ratio_name] is None
        assert feats.provenance[ratio_name].missing_reason is not None
        assert feats.provenance[ratio_name].eligible is False
    for val in feats.features.values():
        if isinstance(val, float):
            assert math.isfinite(val)


# Scenario 34: Pre vs post share counts
def test_scenario_34_pre_vs_post_share_counts() -> None:
    filing = _make_filing(
        filing_id="f_shares",
        filing_type="RHP",
        filing_stage="red_herring",
        published_at_utc="2026-12-10T10:00:00+00:00",
        available_at_utc="2026-12-10T12:00:00+00:00",
        terms={
            "price_band_low": {"value": 100.0, "unit": "INR", "page": 12},
            "price_band_high": {"value": 100.0, "unit": "INR", "page": 12},
            "issue_size": {"value": 200.0, "unit": "INR_crore", "page": 35},
            "fresh_issue": {"value": 100.0, "unit": "INR_crore", "page": 35},
            "offer_for_sale": {"value": 100.0, "unit": "INR_crore", "page": 35},
        },
        financials=_valid_financial_block(),
    )
    # 1. Both pre (90M) and post (100M) given explicitly
    feats_both = extract_structural_and_fundamental_features(
        filing, window="pre_open", market="IN_MAIN",
        pre_issue_shares=90_000_000, post_issue_shares=100_000_000,
    )
    assert feats_both.features["mcap_m"] == pytest.approx(10_000.0)
    assert feats_both.features["post_issue_dilution_pct"] == pytest.approx(10.0)
    assert feats_both.features["pb_ratio"] == pytest.approx(9_000.0 / 750.0)

    # 2. Only pre_issue_shares (90M) + fresh_issue (100 Cr @ 100 INR = 10M shares) -> derives 100M post
    feats_derived = extract_structural_and_fundamental_features(
        filing, window="pre_open", market="IN_MAIN", pre_issue_shares=90_000_000,
    )
    assert feats_derived.features["mcap_m"] == pytest.approx(10_000.0)
    assert feats_derived.features["post_issue_dilution_pct"] == pytest.approx(10.0)

    # 3. Missing fresh_issue and post_issue_shares -> mcap_m refuses to use pre_issue_shares!
    no_fresh = _make_filing(
        filing_id="f_no_fresh",
        filing_type="RHP",
        filing_stage="red_herring",
        published_at_utc="2026-12-10T10:00:00+00:00",
        available_at_utc="2026-12-10T12:00:00+00:00",
        terms={
            "price_band_low": {"value": 100.0, "unit": "INR", "page": 12},
            "price_band_high": {"value": 100.0, "unit": "INR", "page": 12},
            "issue_size": {"value": 200.0, "unit": "INR_crore", "page": 35},
        },
    )
    feats_no_post = extract_structural_and_fundamental_features(
        no_fresh, window="pre_open", market="IN_MAIN", pre_issue_shares=90_000_000,
    )
    assert feats_no_post.features["mcap_m"] is None
    assert feats_no_post.provenance["mcap_m"].missing_reason == "missing_post_issue_shares"


# Scenario 35: Missing page evidence & historical retrospective fallback gating
def test_scenario_35_missing_page_evidence_and_historical_fallback() -> None:
    unverified_pages = _make_filing(
        filing_id="f_nopage",
        filing_type="RHP",
        filing_stage="red_herring",
        published_at_utc="2026-12-10T10:00:00+00:00",
        available_at_utc="2026-12-10T12:00:00+00:00",
        terms={"issue_size": {"value": 500.0, "unit": "INR_crore"}},
        page_evidence={},
    )
    sel = select_point_in_time_filing([unverified_pages], cutoff_utc="2026-12-15T00:00:00+00:00", require_page_evidence=True)
    assert sel.eligible is False
    assert sel.selected is None
    assert sel.status == "refused_missing_page_evidence"
    assert "missing_page_evidence" in sel.reasons

    # Untagged historical metadata must be refused even with allow_historical_fallback=True
    untagged_hist = _make_filing(
        filing_id="f_hist_untagged",
        filing_type="HISTORICAL_METADATA",
        filing_stage="historical_metadata",
        published_at_utc="2024-01-01T00:00:00+00:00",
        available_at_utc="2024-01-01T00:00:00+00:00",
        terms={"issue_size": 5000.0},
        page_evidence={},
    )
    sel_untagged = select_point_in_time_filing(
        [untagged_hist], cutoff_utc="2026-12-15T00:00:00+00:00", allow_historical_fallback=True
    )
    assert sel_untagged.eligible is False
    assert sel_untagged.rejected_filings[0]["reason"] == "untagged_historical_metadata"

    # Explicitly tagged retrospective fallback succeeds ONLY when allow_historical_fallback=True
    retro = build_historical_metadata_filing(
        canonical_ipo_id="IN_MAIN:HIST1",
        issuer_name="Historic Co Ltd",
        terms={"issue_size": {"value": 300.0, "unit": "INR_crore"}},
        evidence_class="historical_final_only",
    )
    assert select_point_in_time_filing([retro], cutoff_utc="2026-12-15T00:00:00+00:00", allow_historical_fallback=False).eligible is False
    sel_retro = select_point_in_time_filing([retro], cutoff_utc="2026-12-15T00:00:00+00:00", allow_historical_fallback=True)
    assert sel_retro.eligible is True
    assert sel_retro.is_retrospective_fallback is True


# Scenario 36: Unsupported financial definitions
def test_scenario_36_unsupported_financial_definition() -> None:
    bad_metric = _valid_financial_block()
    bad_metric["metrics"] = {"adjusted_proforma_ebitda": {"value": 50.0, "unit": "INR_crore", "page": 210}}
    norm1 = normalize_financial_block(bad_metric)
    assert norm1.valid is False
    assert "unsupported_financial_definition" in norm1.rejection_reasons

    bad_basis = _valid_financial_block(basis="proforma_carveout")
    norm2 = normalize_financial_block(bad_basis)
    assert norm2.valid is False
    assert "unsupported_basis" in norm2.rejection_reasons

    bad_eps = _valid_financial_block(eps_basis="cash_eps")
    norm3 = normalize_financial_block(bad_eps)
    assert norm3.valid is False
    assert "unsupported_eps_basis" in norm3.rejection_reasons

    bad_std = _valid_financial_block(accounting_standard="NON_GAAP_CUSTOM")
    norm4 = normalize_financial_block(bad_std)
    assert norm4.valid is False
    assert "unsupported_financial_definition" in norm4.rejection_reasons

    with pytest.raises(FinancialValidationError):
        normalize_monetary_amount(100.0, "USD_approx")


# Scenario 37: Future filing revision & conflicting terms at identical stage/timestamp without later addendum
def test_scenario_37_future_revision_and_conflicting_terms_without_addendum() -> None:
    rhp_a = _make_filing(
        filing_id="f_rhp_a",
        filing_type="RHP",
        filing_stage="red_herring",
        published_at_utc="2026-12-10T10:00:00+00:00",
        available_at_utc="2026-12-10T12:00:00+00:00",
        terms={"issue_size": {"value": 500.0, "unit": "INR_crore", "page": 35}},
    )
    rhp_b_conflict = _make_filing(
        filing_id="f_rhp_b",
        filing_type="RHP",
        filing_stage="red_herring",
        published_at_utc="2026-12-10T10:00:00+00:00",
        available_at_utc="2026-12-10T12:05:00+00:00",
        terms={"issue_size": {"value": 550.0, "unit": "INR_crore", "page": 35}},
        revision=2,
    )
    future_addendum = _make_filing(
        filing_id="f_add_resolve",
        filing_type="ADDENDUM",
        filing_stage="amendment",
        published_at_utc="2026-12-16T10:00:00+00:00",
        available_at_utc="2026-12-16T11:00:00+00:00",
        terms={"issue_size": {"value": 525.0, "unit": "INR_crore", "page": 2}},
    )

    # Before future_addendum is available, identical stage/timestamp conflict MUST be refused
    sel_conflict = select_point_in_time_filing(
        [rhp_a, rhp_b_conflict, future_addendum],
        cutoff_utc="2026-12-15T04:15:00+00:00",
    )
    assert sel_conflict.eligible is False
    assert sel_conflict.selected is None
    assert sel_conflict.status == "refused_conflicting_filings"
    assert "conflicting_terms_at_identical_stage_timestamp" in sel_conflict.reasons
    assert sel_conflict.conflicts[0]["term"] == "issue_size"
    assert sel_conflict.future_excluded_count == 1

    # Once future_addendum IS available before cutoff, the conflict is resolved
    sel_resolved = select_point_in_time_filing(
        [rhp_a, rhp_b_conflict, future_addendum],
        cutoff_utc="2026-12-16T12:00:00+00:00",
    )
    assert sel_resolved.eligible is True
    assert sel_resolved.selected is not None
    feats = extract_structural_and_fundamental_features(sel_resolved.selected, window="day1", market="IN_MAIN")
    assert feats.features["issue_size_m"] == pytest.approx(5250.0)


def test_complete_feature_extraction_and_flat_schema_edge_cases() -> None:
    rhp = _make_filing(
        filing_id="f_full",
        filing_type="RHP",
        filing_stage="red_herring",
        published_at_utc="2026-12-10T10:00:00+00:00",
        available_at_utc="2026-12-10T12:00:00+00:00",
        financials=_valid_financial_block(),
    )
    feats = extract_structural_and_fundamental_features(
        rhp,
        window="pre_open",
        market="IN_MAIN",
        pre_issue_shares=15_000_000,
        cutoff_utc="2026-12-15T04:15:00+00:00",
    )
    expected_keys = {
        "issue_size_m", "fresh_issue_m", "ofs_m", "fresh_issue_pct", "ofs_pct",
        "price_low", "price_high", "price_midpoint", "price_band_mid_proxy", "price_band_width_pct",
        "issue_price", "lot_size", "min_application_inr", "face_value", "shares_offered",
        "qib_shares", "nii_shares", "retail_shares",
        "qib_allocation_pct", "nii_allocation_pct", "retail_allocation_pct",
        "market", "listing_exchange", "issue_type", "industry",
        "revenue_m", "revenue_growth_pct", "pat_m", "pat_growth_pct",
        "ebitda_m", "ebitda_margin_pct", "pat_margin_pct",
        "roe_pct", "roce_pct", "debt_to_equity", "net_worth_m",
        "eps_inr", "eps_basis", "ocf_m", "ocf_to_pat",
        "total_assets_m", "borrowings_m", "promoter_holding_pre_pct", "post_issue_dilution_pct",
        "is_loss_making", "pe_ratio", "pb_ratio", "mcap_m", "size_to_revenue", "size_to_net_worth",
    }
    assert expected_keys <= set(feats.features.keys())
    assert set(feats.features.keys()) == set(feats.provenance.keys())
    assert feats.features["fresh_issue_pct"] == pytest.approx(80.0)
    assert feats.features["ofs_pct"] == pytest.approx(20.0)
    assert feats.features["price_band_width_pct"] == pytest.approx(10.0)
    assert feats.features["revenue_growth_pct"] == pytest.approx(25.0)
    assert feats.features["pat_growth_pct"] == pytest.approx(50.0)
    assert feats.features["ebitda_margin_pct"] == pytest.approx(24.0)
    assert feats.features["pat_margin_pct"] == pytest.approx(15.0)
    assert feats.features["roe_pct"] == pytest.approx(20.0)
    assert feats.features["roce_pct"] == pytest.approx(20.0 / 105.0 * 100.0)
    assert feats.features["debt_to_equity"] == pytest.approx(0.4)
    assert feats.features["ocf_to_pat"] == pytest.approx(1.2)
    assert feats.features["promoter_holding_pre_pct"] == pytest.approx(72.0)
    assert feats.features["size_to_revenue"] == pytest.approx(5.0)
    assert feats.features["size_to_net_worth"] == pytest.approx(5000.0 / 750.0)
    assert feats.features["qib_allocation_pct"] == pytest.approx(50.0)
    assert feats.features["qib_shares"] is not None

    # 9M_FY26 flat schema + non-bool audited rejection
    flat_9m = {
        "reporting_period": "9M_FY26",
        "statement_date": "2025-12-31",
        "period_months": 9,
        "basis": "standalone",
        "audited": False,
        "source_document": "RHP",
        "page": 195,
        "unit": "INR_lakh",
        "revenue": 9000.0,
        "pat": 900.0,
    }
    norm_9m = normalize_financial_block(flat_9m)
    assert norm_9m.valid is True
    assert norm_9m.is_partial_period is True
    assert norm_9m.metrics["revenue"]["value"] == pytest.approx(900.0)

    bad_audited = dict(flat_9m, audited="yes")
    norm_bad_aud = normalize_financial_block(bad_audited)
    assert norm_bad_aud.valid is False
    assert "invalid_audited_flag" in norm_bad_aud.rejection_reasons

