"""Task 09A.2 regression suite (Scenarios 7-14) for deterministic IPO identity reconciliation."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ipo_radar.data.exchange_native.contracts import IDENTITY_STATES
from ipo_radar.data.exchange_native.identity import (
    core_brand_key,
    normalize_legal_name,
    reconcile_identities,
)
from ipo_radar.live import chittorgarh as cg

pytestmark = pytest.mark.usefixtures("live_isolation")


def test_scenario_07_verified_cross_exchange_reconciliation() -> None:
    """Dual-listed Mainboard records with matching ISIN reconcile to one verified identity."""
    records = [
        {
            "record_id": "nse_1",
            "source": "nse",
            "exchange": "NSE",
            "market": "IN_MAIN",
            "isin": "INE041A01016",
            "cin": "L74999KA2012PLC065432",
            "nse_symbol": "TONBO",
            "nse_issue_id": "NSE-2026-TONBO",
            "issuer_name": "Tonbo Imaging India Limited",
            "open_date": "2026-10-15",
            "close_date": "2026-10-19",
            "listing_date": "2026-10-22",
            "available_at_utc": "2026-10-15T04:30:00+00:00",
        },
        {
            "record_id": "bse_1",
            "source": "bse",
            "exchange": "BSE",
            "market": "IN_MAIN",
            "isin": "INE041A01016",
            "bse_code": "544801",
            "bse_issue_id": "BSE-2026-544801",
            "issuer_name": "TONBO IMAGING INDIA LTD",
            "open_date": "2026-10-15",
            "close_date": "2026-10-19",
            "listing_date": "2026-10-22",
            "available_at_utc": "2026-10-15T04:45:00+00:00",
        },
    ]

    identities, quarantines, summary = reconcile_identities(records)
    assert len(identities) == 1
    assert quarantines == []
    ident = identities[0]
    assert ident.resolution_state == "verified"
    assert ident.mapping_method == "isin"
    assert ident.isin == "INE041A01016"
    assert ident.cin == "L74999KA2012PLC065432"
    assert ident.nse_symbol == "TONBO"
    assert ident.bse_code == "544801"
    assert ident.exchanges == ("BSE", "NSE")
    assert ident.exchange_issue_ids == {
        "BSE_CODE": "544801",
        "BSE_ISSUE_ID": "BSE-2026-544801",
        "NSE_ISSUE_ID": "NSE-2026-TONBO",
        "NSE_SYMBOL": "TONBO",
    }
    assert ident.issuer_id.startswith("issuer:cin:")
    assert ident.security_id == "sec:isin:INE041A01016"
    assert ident.event_id.startswith("evt:20261015:")
    assert summary["duplicate_records_collapsed"] == 1


def test_scenario_08_ambiguous_issuer_names_never_silently_verified() -> None:
    """Fuzzy/similar names without corroborating identifier must never become verified."""
    # 8a: Morphological/descriptor variant without corroborating ID or explicit alias.
    fuzzy_records = [
        {
            "record_id": "cg_1",
            "source": "chittorgarh",
            "market": "IN_MAIN",
            "issuer_name": "Zetwerk Manufacturing Business",
            "open_date": "2026-10-15",
            "close_date": "2026-10-19",
        },
        {
            "record_id": "cg_2",
            "source": "operator_import",
            "market": "IN_MAIN",
            "issuer_name": "Zetwerk Manufacturing Businesses",
            "open_date": "2026-10-15",
            "close_date": "2026-10-19",
        },
    ]
    ids_a, quars_a, _ = reconcile_identities(fuzzy_records, known_aliases=[])
    assert len(ids_a) == 1
    assert ids_a[0].resolution_state == "ambiguous"
    assert ids_a[0].resolution_state != "verified"
    assert quars_a == []

    # 8b: 1-to-many name collision on the same open date with distinct exchange symbols -> quarantined ambiguity.
    collision_records = [
        {
            "record_id": "nse_a",
            "source": "nse",
            "exchange": "NSE",
            "market": "IN_MAIN",
            "nse_symbol": "SAHAJMED",
            "issuer_name": "Sahajanand Medical Technologies Limited",
            "open_date": "2026-10-15",
        },
        {
            "record_id": "nse_b",
            "source": "nse",
            "exchange": "NSE",
            "market": "IN_MAIN",
            "nse_symbol": "SAHAJDEV",
            "issuer_name": "Sahajanand Medical Devices Limited",
            "open_date": "2026-10-15",
        },
        {
            "record_id": "cg_ambig",
            "source": "chittorgarh",
            "market": "IN_MAIN",
            "issuer_name": "Sahajanand Medical",
            "open_date": "2026-10-15",
        },
    ]
    ids_b, quars_b, _ = reconcile_identities(collision_records, known_aliases=[])
    assert len(ids_b) == 3
    by_rec = {i.evidence["record_ids"][0]: i for i in ids_b}
    assert by_rec["cg_ambig"].resolution_state == "ambiguous"
    assert by_rec["cg_ambig"].quarantine_reason == "ambiguous_name_collision"
    assert len(quars_b) == 1
    assert quars_b[0].reason_code == "ambiguous_name_collision"

    # 8c: Undated fuzzy names without IDs must remain separate & ambiguous, never verified.
    undated = [
        {"record_id": "u1", "source": "chittorgarh", "issuer_name": "Atomberg Technologies"},
        {"record_id": "u2", "source": "nse", "exchange": "NSE", "nse_symbol": "ATOMBERG", "issuer_name": "ATOMBERG"},
    ]
    ids_c, _, _ = reconcile_identities(undated, known_aliases=[])
    assert len(ids_c) == 2
    assert all(i.resolution_state == "ambiguous" for i in ids_c)


def test_scenario_09_conflicting_isin_market_and_dates_quarantined() -> None:
    """Conflicting ISINs, segments, or dates collapse duplicates and emit QuarantineRecords."""
    # 9a: Same NSE symbol + window but conflicting ISINs.
    isin_conflict = [
        {
            "record_id": "r_nse",
            "source": "nse",
            "exchange": "NSE",
            "market": "IN_MAIN",
            "nse_symbol": "ACMEIND",
            "isin": "INE111A01011",
            "issuer_name": "Acme Industries Limited",
            "open_date": "2026-10-15",
            "listing_date": "2026-10-22",
        },
        {
            "record_id": "r_bse",
            "source": "bse",
            "exchange": "BSE",
            "market": "IN_MAIN",
            "nse_symbol": "ACMEIND",
            "isin": "INE222B01022",
            "issuer_name": "Acme Industries Limited",
            "open_date": "2026-10-15",
            "listing_date": "2026-10-22",
        },
    ]
    ids_i, quars_i, sum_i = reconcile_identities(isin_conflict)
    assert len(ids_i) == 1
    assert ids_i[0].resolution_state == "conflicting"
    assert ids_i[0].isin is None
    assert ids_i[0].quarantine_reason == "conflicting_isin"
    assert sum_i["duplicate_records_collapsed"] == 1
    assert len(quars_i) == 1
    assert quars_i[0].reason_code == "conflicting_isin"

    # 9b: Matching ISIN with conflicting market segment & unflagged conflicting open_date.
    seg_date_conflict = [
        {
            "record_id": "s1",
            "source": "nse",
            "exchange": "NSE",
            "market": "IN_MAIN",
            "isin": "INE333C01033",
            "nse_symbol": "CONFLCO",
            "issuer_name": "Conflict Co Limited",
            "open_date": "2026-10-15",
            "listing_date": "2026-10-22",
        },
        {
            "record_id": "s2",
            "source": "chittorgarh",
            "exchange": "BSE",
            "market": "IN_SME",
            "isin": "INE333C01033",
            "issuer_name": "Conflict Co Limited",
            "open_date": "2026-10-17",
            "listing_date": "2026-10-24",
        },
    ]
    ids_s, quars_s, _ = reconcile_identities(seg_date_conflict)
    assert len(ids_s) == 1
    assert ids_s[0].resolution_state == "conflicting"
    assert len(quars_s) == 1
    assert quars_s[0].reason_code in {"conflicting_market", "conflicting_dates"}


def test_scenario_10_reused_symbol_across_years_and_issuers() -> None:
    """Reused NSE symbol across different issuers and years must never link issuer/security/event."""
    records = [
        {
            "record_id": "alpha_2016",
            "source": "nse",
            "exchange": "NSE",
            "market": "IN_MAIN",
            "isin": "INE101A01019",
            "nse_symbol": "ALPHA",
            "issuer_name": "Alpha Textiles Limited",
            "open_date": "2016-05-10",
            "listing_date": "2016-05-20",
        },
        {
            "record_id": "alpha_2025",
            "source": "nse",
            "exchange": "NSE",
            "market": "IN_MAIN",
            "isin": "INE909Z01025",
            "nse_symbol": "ALPHA",
            "issuer_name": "Alpha Finserv Limited",
            "open_date": "2025-08-12",
            "listing_date": "2025-08-22",
        },
    ]
    identities, quarantines, summary = reconcile_identities(records)
    assert quarantines == []
    assert len(identities) == 2
    a, b = identities
    assert a.issuer_id != b.issuer_id
    assert a.security_id != b.security_id
    assert a.event_id != b.event_id
    assert a.canonical_ipo_id != b.canonical_ipo_id
    assert a.resolution_state == "verified"
    assert b.resolution_state == "verified"
    assert a.evidence["reused_symbol_detected"] is True
    assert b.evidence["reused_symbol_detected"] is True
    assert summary["reused_symbol_count"] == 1
    assert summary["reused_symbols"] == ["NSE:ALPHA"]


def test_scenario_11_same_issuer_multiple_events_withdrawn_and_postponed() -> None:
    """Same issuer across IPO+FPO and withdrawn+relisted stays distinct events; postponed stays one event."""
    # 11a: IPO in 2020 + FPO in 2022 share issuer_id & security_id but keep distinct event_ids.
    ipo_fpo = [
        {
            "record_id": "dj_2020",
            "source": "nse",
            "exchange": "NSE",
            "market": "IN_SME",
            "isin": "INE0B1K01014",
            "nse_symbol": "DJML",
            "issuer_name": "DJ Mediaprint & Logistics Ltd IPO",
            "open_date": "2020-03-26",
            "listing_date": "2020-04-13",
        },
        {
            "record_id": "dj_2022",
            "source": "nse",
            "exchange": "NSE",
            "market": "IN_SME",
            "isin": "INE0B1K01014",
            "nse_symbol": "DJML",
            "issuer_name": "DJ Mediaprint & Logistics Limited FPO",
            "open_date": "2022-01-18",
            "listing_date": "2022-01-31",
        },
    ]
    ids_fpo, quars_fpo, sum_fpo = reconcile_identities(ipo_fpo)
    assert quarantines_empty(quars_fpo)
    assert len(ids_fpo) == 2
    assert ids_fpo[0].issuer_id == ids_fpo[1].issuer_id
    assert ids_fpo[0].security_id == ids_fpo[1].security_id == "sec:isin:INE0B1K01014"
    assert ids_fpo[0].event_id != ids_fpo[1].event_id
    assert ids_fpo[0].canonical_ipo_id != ids_fpo[1].canonical_ipo_id
    assert sum_fpo["multi_event_issuer_count"] == 1

    # 11b: Withdrawn offering + later relisting -> 2 events under 1 issuer.
    withdrawn_relisted = [
        {
            "record_id": "w1",
            "source": "nse",
            "exchange": "NSE",
            "market": "IN_MAIN",
            "isin": "INE555C01018",
            "nse_symbol": "ACMEINF",
            "issuer_name": "Acme Infra Limited",
            "open_date": "2025-06-10",
            "status": "withdrawn",
        },
        {
            "record_id": "r1",
            "source": "nse",
            "exchange": "NSE",
            "market": "IN_MAIN",
            "isin": "INE555C01018",
            "nse_symbol": "ACMEINF",
            "issuer_name": "Acme Infra Limited",
            "open_date": "2025-11-12",
            "listing_date": "2025-11-20",
            "status": "listed",
        },
    ]
    ids_wr, quars_wr, sum_wr = reconcile_identities(withdrawn_relisted)
    assert quars_wr == []
    assert len(ids_wr) == 2
    assert ids_wr[0].issuer_id == ids_wr[1].issuer_id
    assert ids_wr[0].event_id != ids_wr[1].event_id
    assert ids_wr[0].evidence["withdrawn_detected"] is True
    assert ids_wr[1].evidence["withdrawn_detected"] is False
    assert sum_wr["multi_event_issuer_count"] == 1

    # 11c: Postponed/changed dates (within 45 days, marked postponed) -> 1 event using revised dates.
    postponed = [
        {
            "record_id": "p_orig",
            "source": "nse",
            "exchange": "NSE",
            "market": "IN_MAIN",
            "isin": "INE777E01012",
            "nse_symbol": "POSTCO",
            "issuer_name": "Postpone Co Limited",
            "open_date": "2026-10-05",
            "close_date": "2026-10-07",
            "status": "postponed",
            "available_at_utc": "2026-10-04T09:00:00+00:00",
        },
        {
            "record_id": "p_rev",
            "source": "nse",
            "exchange": "NSE",
            "market": "IN_MAIN",
            "isin": "INE777E01012",
            "nse_symbol": "POSTCO",
            "issuer_name": "Postpone Co Limited",
            "open_date": "2026-10-19",
            "close_date": "2026-10-21",
            "listing_date": "2026-10-26",
            "status": "listed",
            "available_at_utc": "2026-10-18T09:00:00+00:00",
        },
    ]
    ids_p, quars_p, _ = reconcile_identities(postponed)
    assert quars_p == []
    assert len(ids_p) == 1
    assert ids_p[0].resolution_state == "verified"
    assert ids_p[0].mapping_method == "isin_postponed_window"
    assert ids_p[0].open_date == "2026-10-19"
    assert ids_p[0].listing_date == "2026-10-26"
    assert ids_p[0].evidence["postponed_detected"] is True
    assert len(ids_p[0].evidence["schedule_history"]) == 2


def quarantines_empty(items: list) -> bool:
    return len(items) == 0


def test_scenario_12_bse_only_sme_and_nse_only_sme() -> None:
    """BSE-only SME (Govindah Nutrition) and NSE-only SME resolve cleanly with single-exchange scope."""
    records = [
        {
            "record_id": "bse_gov",
            "source": "bse",
            "exchange": "BSE",
            "market": "IN_SME",
            "bse_code": "544901",
            "isin": "INE888D01019",
            "issuer_name": "Govindah Nutrition Limited",
            "open_date": "2026-12-11",
            "close_date": "2026-12-15",
            "listing_date": "2026-12-18",
        },
        {
            "record_id": "cg_gov",
            "source": "chittorgarh",
            "exchange": "BSE",
            "market": "IN_SME",
            "issuer_name": "Govindah Nutrition",
            "open_date": "2026-12-11",
            "close_date": "2026-12-15",
            "listing_date": "2026-12-18",
        },
        {
            "record_id": "nse_sme",
            "source": "nse",
            "exchange": "NSE",
            "market": "IN_SME",
            "nse_symbol": "RAVITA",
            "isin": "INE999F01015",
            "issuer_name": "Ravita Engineering Services Limited",
            "open_date": "2026-10-14",
            "close_date": "2026-10-16",
            "listing_date": "2026-10-21",
        },
    ]
    identities, quarantines, summary = reconcile_identities(records)
    assert quarantines == []
    assert len(identities) == 2
    by_name = {i.normalized_legal_name: i for i in identities}

    gov = by_name["govindah nutrition"]
    assert gov.market == "IN_SME"
    assert gov.exchanges == ("BSE",)
    assert gov.bse_code == "544901"
    assert gov.nse_symbol is None
    assert gov.exchange_issue_ids == {"BSE_CODE": "544901"}
    assert gov.resolution_state == "verified"

    rav = by_name["ravita engineering services"]
    assert rav.market == "IN_SME"
    assert rav.exchanges == ("NSE",)
    assert rav.nse_symbol == "RAVITA"
    assert rav.bse_code is None
    assert rav.resolution_state == "verified"
    assert summary["duplicate_records_collapsed"] == 1


def test_scenario_13_duplicate_nse_bse_event_prevention_and_fixture_parity() -> None:
    """Dual-listed Mainboard IPO across NSE, BSE, and Chittorgarh yields exactly one event."""
    records = [
        {
            "record_id": "nse_atom",
            "source": "nse",
            "exchange": "NSE",
            "market": "IN_MAIN",
            "isin": "INE123X01011",
            "nse_symbol": "ATOMBERG",
            "issuer_name": "Atomberg Technologies Limited",
            "open_date": "2026-12-11",
            "close_date": "2026-12-15",
            "listing_date": "2026-12-18",
        },
        {
            "record_id": "bse_atom",
            "source": "bse",
            "exchange": "BSE",
            "market": "IN_MAIN",
            "isin": "INE123X01011",
            "bse_code": "544950",
            "issuer_name": "Atomberg Technologies Ltd",
            "open_date": "2026-12-11",
            "close_date": "2026-12-15",
            "listing_date": "2026-12-18",
        },
        {
            "record_id": "cg_atom",
            "source": "chittorgarh",
            "exchange": "BSE,NSE",
            "market": "IN_MAIN",
            "issuer_name": "Atomberg Technologies",
            "open_date": "2026-12-11",
            "close_date": "2026-12-15",
            "listing_date": "2026-12-18",
        },
    ]
    ids, quars, summary = reconcile_identities(records)
    assert quars == []
    assert len(ids) == 1
    assert summary["duplicate_records_collapsed"] == 2
    assert ids[0].exchanges == ("BSE", "NSE")
    assert ids[0].evidence["merged_record_count"] == 3

    # Also verify cached repo fixtures reconcile deterministically with zero duplicates.
    fixtures_dir = Path(__file__).resolve().parent / "fixtures" / "live"
    fixture_recs = []
    for html_path in sorted(fixtures_dir.glob("chittorgarh_*.html")):
        if "list" in html_path.name:
            continue
        parsed = cg.parse_detail(html_path.read_text())
        fixture_recs.append({
            "record_id": html_path.name,
            "source": "chittorgarh",
            "company": parsed.company,
            "symbol": parsed.symbol,
            "market": parsed.market,
            "exchange": parsed.exchange,
            "open_date": parsed.open_date,
            "close_date": parsed.close_date,
            "listing_date": parsed.listing_date,
        })
    for json_name in ("nse_ipo_current_issue.json", "nse_all_upcoming_ipo.json"):
        rows = json.loads((fixtures_dir / json_name).read_text())
        for idx, row in enumerate(rows):
            fixture_recs.append({
                "record_id": f"{json_name}:{idx}",
                "source": "nse",
                "exchange": "NSE",
                "company": row.get("companyName"),
                "symbol": row.get("symbol"),
                "series": row.get("series"),
                "open_date": row.get("issueStartDate"),
                "close_date": row.get("issueEndDate"),
            })
    fx_ids, fx_quars, fx_sum = reconcile_identities(fixture_recs)
    assert fx_quars == []
    assert fx_sum["duplicate_records_collapsed"] >= 8
    assert len({i.canonical_ipo_id for i in fx_ids}) == len(fx_ids)
    assert len({(i.issuer_id, i.event_id) for i in fx_ids}) == len(fx_ids)


def test_scenario_14_later_alias_correction_respects_as_of_utc() -> None:
    """Alias and correction records strictly after as_of_utc must not alter earlier cutoffs."""
    records = [
        {
            "record_id": "nse_oyo",
            "source": "nse",
            "exchange": "NSE",
            "market": "IN_MAIN",
            "nse_symbol": "PRISMOYO",
            "issuer_name": "Oravel Stays Limited",
            "open_date": "2026-12-11",
            "close_date": "2026-12-15",
            "available_at_utc": "2026-12-11T04:30:00+00:00",
        },
        {
            "record_id": "cg_oyo",
            "source": "chittorgarh",
            "exchange": "BSE,NSE",
            "market": "IN_MAIN",
            "issuer_name": "OYO",
            "open_date": "2026-12-11",
            "close_date": "2026-12-15",
            "available_at_utc": "2026-12-11T05:00:00+00:00",
        },
        {
            "record_id": "future_filing",
            "source": "exchange_filing",
            "exchange": "NSE",
            "market": "IN_MAIN",
            "isin": "INE999O01010",
            "nse_symbol": "PRISMOYO",
            "issuer_name": "Oravel Stays Limited",
            "open_date": "2026-12-11",
            "available_at_utc": "2026-12-16T00:00:00+00:00",
        },
    ]
    aliases = [
        {
            "rule_id": "oyo_alias_v1",
            "alias": "OYO",
            "canonical_name": "Oravel Stays Limited",
            "nse_symbol": "PRISMOYO",
            "market": "IN_MAIN",
            "available_at_utc": "2026-12-15T00:00:00+00:00",
        }
    ]

    # Cutoff before 2026-12-15: neither the alias correction nor the 2026-12-16 filing exists yet.
    early_ids, _, early_sum = reconcile_identities(
        records,
        known_aliases=aliases,
        as_of_utc="2026-12-12T12:00:00+00:00",
    )
    assert early_sum["filtered_future_aliases"] == 1
    assert early_sum["filtered_future_records"] == 1
    assert early_sum["active_alias_count"] == 0
    assert len(early_ids) == 2

    # Cutoff at 2026-12-15T00:00:00Z: alias correction is active, future_filing still excluded.
    mid_ids, _, mid_sum = reconcile_identities(
        records,
        known_aliases=aliases,
        as_of_utc="2026-12-15T00:00:00+00:00",
    )
    assert mid_sum["filtered_future_aliases"] == 0
    assert mid_sum["filtered_future_records"] == 1
    assert mid_sum["active_alias_count"] == 1
    assert len(mid_ids) == 1
    assert mid_ids[0].resolution_state == "verified"
    assert mid_ids[0].mapping_method == "documented_alias_with_id"
    assert mid_ids[0].isin is None

    # Cutoff at 2026-12-16T00:00:00Z: filing ISIN is now also visible.
    late_ids, _, late_sum = reconcile_identities(
        records,
        known_aliases=aliases,
        as_of_utc="2026-12-16T00:00:00+00:00",
    )
    assert late_sum["filtered_future_records"] == 0
    assert len(late_ids) == 1
    assert late_ids[0].isin == "INE999O01010"
    assert late_ids[0].security_id == "sec:isin:INE999O01010"

    # Naive timestamps must be rejected fail-closed.
    with pytest.raises(ValueError, match="timezone-aware"):
        reconcile_identities(records, as_of_utc="2026-12-15T00:00:00")


def test_order_invariance_and_normalization_helpers() -> None:
    """Reconcile output and content hash are invariant to input order; states are valid."""
    assert normalize_legal_name("Oravel Stays (OYO) Pvt. Ltd. IPO") == "oravel stays oyo"
    assert core_brand_key("Zetwerk Manufacturing Businesses Limited") == core_brand_key(
        "Zetwerk Manufacturing Business Ltd"
    )

    records = [
        {
            "record_id": "a1",
            "source": "nse",
            "exchange": "NSE",
            "market": "IN_MAIN",
            "isin": "INE001A01036",
            "nse_symbol": "FIRST",
            "issuer_name": "First Co Limited",
            "open_date": "2026-10-01",
            "listing_date": "2026-10-08",
        },
        {
            "record_id": "a2",
            "source": "bse",
            "exchange": "BSE",
            "market": "IN_MAIN",
            "isin": "INE001A01036",
            "bse_code": "544001",
            "issuer_name": "First Co Ltd",
            "open_date": "2026-10-01",
            "listing_date": "2026-10-08",
        },
        {
            "record_id": "b1",
            "source": "chittorgarh",
            "exchange": "BSE",
            "market": "IN_SME",
            "issuer_name": "Second SME Limited",
            "open_date": "2026-10-02",
        },
    ]
    ids_fwd, q_fwd, sum_fwd = reconcile_identities(records)
    ids_rev, q_rev, sum_rev = reconcile_identities(list(reversed(records)))
    assert ids_fwd == ids_rev
    assert q_fwd == q_rev
    assert sum_fwd["content_hash"] == sum_rev["content_hash"]
    assert all(i.resolution_state in IDENTITY_STATES for i in ids_fwd)
