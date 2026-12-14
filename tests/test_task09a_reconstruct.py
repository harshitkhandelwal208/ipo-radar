"""Offline Task 09A.1 tests for historical inventory and evidence reconstruction.

All tests run strictly offline in `tmp_path` without touching `~/.config/ipo-radar/`,
`data/processed/`, or making network calls.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ipo_radar.data.exchange_native.contracts import (
    EVIDENCE_CLASSES,
    deterministic_content_hash,
)
from ipo_radar.data.exchange_native.inventory import inventory_historical_sources
from ipo_radar.data.exchange_native.reconstruct import reconstruct_historical_evidence
from ipo_radar.data.label_audit import (
    STATUS_DISPUTED,
    STATUS_DUPLICATE,
    STATUS_INVALID_DENOMINATOR,
    STATUS_MISSING_PRICE,
    STATUS_PLACEHOLDER_ZERO,
    STATUS_UNRESOLVED,
    STATUS_VALID_NONZERO,
    STATUS_VERIFIED_FLAT,
    TrainingInputError,
    sha256_file,
)
from ipo_radar.live import filing_import, observation_store, snapshots


def _base_row(**overrides) -> dict:
    row = {
        "ipo_id": "in_test_001",
        "market": "IN_MAIN",
        "country": "IN",
        "exchange": "BSE,NSE",
        "company": "Test Alpha Limited",
        "symbol": "TESTALPHA",
        "sector": "Technology",
        "open_date": pd.Timestamp("2025-05-05"),
        "close_date": pd.Timestamp("2025-05-07"),
        "listing_date": pd.Timestamp("2025-05-12"),
        "currency": "INR",
        "price_low": 95.0,
        "price_high": 100.0,
        "issue_price": 100.0,
        "lot_size": 150.0,
        "issue_size_m": 2500.0,
        "fresh_issue_pct": 80.0,
        "ofs_pct": 20.0,
        "sub_qib": 12.5,
        "sub_nii": 8.0,
        "sub_retail": 4.5,
        "sub_total": 8.2,
        "list_open_gain_pct": 14.5,
        "list_high_gain_pct": 20.0,
        "list_low_gain_pct": 10.0,
        "list_close_gain_pct": 12.0,
        "open_label_status": STATUS_VALID_NONZERO,
        "open_label_reason": "nonzero_open_gain",
        "is_disputed": False,
        "source": "hf+rohan",
        "source_url": "https://example.invalid/ipo",
    }
    row.update(overrides)
    return row


def _write_parquet(rows: list[dict], path: Path) -> Path:
    df = pd.DataFrame(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return path


def test_scenario1_valid_audited_accepted_and_non_india_separated(tmp_path: Path, live_isolation) -> None:
    """Scenario 1: valid audited India rows accepted, primary exchange NSE selected, US/HK/OTHER separated."""
    pq_path = _write_parquet(
        [
            _base_row(ipo_id="in_main_pos", market="IN_MAIN", exchange="BSE,NSE", list_open_gain_pct=18.25),
            _base_row(
                ipo_id="in_sme_neg",
                market="IN_SME",
                exchange="BSE",
                list_open_gain_pct=-12.5,
                list_close_gain_pct=-15.0,
                sub_total_d1=1.2,
            ),
            _base_row(ipo_id="us_deal", market="US", country="US", exchange="NASDAQ", list_open_gain_pct=25.0),
            _base_row(ipo_id="hk_deal", market="HK", country="HK", exchange="HKEX", list_open_gain_pct=5.0),
            _base_row(
                ipo_id="id_deal",
                market="OTHER",
                country="ID",
                exchange="IDX",
                list_open_gain_pct=np.nan,
                open_label_status=STATUS_MISSING_PRICE,
            ),
        ],
        tmp_path / "processed" / "ipos.audited-v2.parquet",
    )

    res = reconstruct_historical_evidence(
        audited_parquet=pq_path,
        config_dir=tmp_path / "cfg",
        raw_dir=tmp_path / "raw",
    )

    assert res["read_only"] is True
    assert res["network_calls"] == 0
    assert len(res["historical_records"]) == 2
    assert len(res["outcome_labels"]) == 2
    assert len(res["quarantine_records"]) == 0

    rec_by_id = {r.canonical_ipo_id: r for r in res["historical_records"]}
    lbl_by_id = {o.canonical_ipo_id: o for o in res["outcome_labels"]}

    assert rec_by_id["in_main_pos"].selected_exchange == "NSE"
    assert rec_by_id["in_main_pos"].evidence_class == "historical_final_only"
    assert rec_by_id["in_sme_neg"].selected_exchange == "BSE"
    # Day-wise sub without capture timestamp -> historical_timestamp_unknown, never backdated
    assert rec_by_id["in_sme_neg"].evidence_class == "historical_timestamp_unknown"
    assert rec_by_id["in_sme_neg"].first_available_utc is None

    assert lbl_by_id["in_main_pos"].list_open_gain_pct == pytest.approx(18.25)
    assert lbl_by_id["in_sme_neg"].list_open_gain_pct == pytest.approx(-12.5)
    assert lbl_by_id["in_main_pos"].is_quarantined is False
    assert lbl_by_id["in_main_pos"].outcome_available_utc == "2025-05-12T04:30:00+00:00"

    assert set(res["non_india_summary"]) == {"HK", "OTHER", "US"}
    assert res["reconciliation"]["total_global_rows"] == 5
    assert res["reconciliation"]["global_clean_open_labels"] == 4
    assert res["reconciliation"]["india_rows"] == 2
    assert res["reconciliation"]["india_clean_open_labels"] == 2
    assert res["reconciliation"]["non_india_rows"] == 3
    assert res["reconciliation"]["non_india_clean_open_labels"] == 2

    # All contracts hash cleanly without NaN/Inf
    for item in res["historical_records"] + res["outcome_labels"]:
        assert len(deterministic_content_hash(item)) == 64


def test_scenario2_retired_gmp_rejected(tmp_path: Path, live_isolation) -> None:
    """Scenario 2: any retired GMP column triggers fail-closed rejection."""
    pq_path = _write_parquet(
        [_base_row(ipo_id="in_gmp", gmp_open=42.0)],
        tmp_path / "processed" / "with_gmp.parquet",
    )
    with pytest.raises(TrainingInputError, match="retired GMP"):
        reconstruct_historical_evidence(
            audited_parquet=pq_path,
            config_dir=tmp_path / "cfg",
            raw_dir=tmp_path / "raw",
        )


def test_scenario3_unresolved_and_placeholder_zero_excluded(tmp_path: Path, live_isolation) -> None:
    """Scenario 3: unresolved/placeholder/unverified zeros are excluded (None) and quarantined."""
    pq_path = _write_parquet(
        [
            _base_row(
                ipo_id="in_unres_zero",
                list_open_gain_pct=0.0,
                open_label_status=STATUS_UNRESOLVED,
                open_label_reason="unresolved_in_main_raw_unavailable",
            ),
            _base_row(
                ipo_id="in_plac_zero",
                market="IN_SME",
                list_open_gain_pct=0.0,
                open_label_status=STATUS_PLACEHOLDER_ZERO,
                open_label_reason="suspected_placeholder_aman_sme_single_source",
            ),
            _base_row(
                ipo_id="in_unverified_raw_zero",
                list_open_gain_pct=0.0,
                open_label_status="",
                open_label_reason="",
            ),
        ],
        tmp_path / "processed" / "zeros.parquet",
    )

    res = reconstruct_historical_evidence(
        audited_parquet=pq_path,
        config_dir=tmp_path / "cfg",
        raw_dir=tmp_path / "raw",
    )

    lbls = {o.canonical_ipo_id: o for o in res["outcome_labels"]}
    recs = {r.canonical_ipo_id: r for r in res["historical_records"]}
    assert len(res["quarantine_records"]) == 3
    for iid in ("in_unres_zero", "in_plac_zero", "in_unverified_raw_zero"):
        assert lbls[iid].list_open_gain_pct is None
        assert lbls[iid].is_quarantined is True
        assert recs[iid].evidence_class == "quarantined"
    assert res["reconciliation"]["india_clean_open_labels"] == 0


def test_scenario4_verified_flat_zero_preserved(tmp_path: Path, live_isolation) -> None:
    """Scenario 4: verified flat listing (`verified_flat`, open == offer > 0) preserves 0.0%."""
    pq_path = _write_parquet(
        [
            _base_row(
                ipo_id="in_flat_ok",
                issue_price=120.0,
                list_open_gain_pct=0.0,
                list_close_gain_pct=2.5,
                open_label_status=STATUS_VERIFIED_FLAT,
                open_label_reason="primary_exchange_ohlc_flat",
                is_disputed=False,
            )
        ],
        tmp_path / "processed" / "flat.parquet",
    )

    res = reconstruct_historical_evidence(
        audited_parquet=pq_path,
        config_dir=tmp_path / "cfg",
        raw_dir=tmp_path / "raw",
    )

    lbl = res["outcome_labels"][0]
    assert lbl.list_open_gain_pct == 0.0
    assert lbl.open_label_status == STATUS_VERIFIED_FLAT
    assert lbl.is_quarantined is False
    assert lbl.is_disputed is False
    assert res["reconciliation"]["india_verified_flat_labels"] == 1
    assert res["reconciliation"]["india_clean_open_labels"] == 1


def test_scenario5_missing_labels_remain_none_never_zero(tmp_path: Path, live_isolation) -> None:
    """Scenario 5: missing open/close labels and invalid denominators stay None (never turned into 0.0)."""
    pq_path = _write_parquet(
        [
            _base_row(
                ipo_id="in_missing_lbl",
                issue_price=100.0,
                list_open_gain_pct=np.nan,
                list_close_gain_pct=np.nan,
                list_high_gain_pct=np.nan,
                list_low_gain_pct=np.nan,
                open_label_status=STATUS_MISSING_PRICE,
                open_label_reason="missing_listing_open",
            ),
            _base_row(
                ipo_id="in_bad_denom",
                issue_price=0.0,
                list_open_gain_pct=12.0,
                list_close_gain_pct=15.0,
                open_label_status="",
            ),
        ],
        tmp_path / "processed" / "missing.parquet",
    )

    res = reconstruct_historical_evidence(
        audited_parquet=pq_path,
        config_dir=tmp_path / "cfg",
        raw_dir=tmp_path / "raw",
    )

    lbls = {o.canonical_ipo_id: o for o in res["outcome_labels"]}
    assert lbls["in_missing_lbl"].list_open_gain_pct is None
    assert lbls["in_missing_lbl"].list_close_gain_pct is None
    assert lbls["in_missing_lbl"].open_label_status == STATUS_MISSING_PRICE
    assert lbls["in_missing_lbl"].is_quarantined is False

    assert lbls["in_bad_denom"].list_open_gain_pct is None
    assert lbls["in_bad_denom"].list_close_gain_pct is None
    assert lbls["in_bad_denom"].open_label_status == STATUS_INVALID_DENOMINATOR


def test_scenario6_conflicting_outcomes_quarantined(tmp_path: Path, live_isolation) -> None:
    """Scenario 6: disputed flags, impossible gains, quarantine-table entries, and duplicate conflicts quarantine."""
    pq_path = _write_parquet(
        [
            _base_row(
                ipo_id="in_disputed_flag",
                list_open_gain_pct=15.0,
                open_label_status=STATUS_DISPUTED,
                open_label_reason="nse_vs_bse_disagree",
                is_disputed=True,
            ),
            _base_row(
                ipo_id="in_impossible",
                list_open_gain_pct=-120.0,
                open_label_status="",
                is_disputed=False,
            ),
            _base_row(
                ipo_id="in_dup_conflict",
                list_open_gain_pct=10.0,
                open_label_status=STATUS_VALID_NONZERO,
            ),
            _base_row(
                ipo_id="in_dup_conflict",
                list_open_gain_pct=30.0,
                open_label_status=STATUS_VALID_NONZERO,
            ),
            _base_row(
                ipo_id="in_in_qtable",
                list_open_gain_pct=5.0,
                open_label_status="",
            ),
        ],
        tmp_path / "processed" / "conflicts.parquet",
    )
    q_path = _write_parquet(
        [
            {
                "ipo_id": "in_in_qtable",
                "market": "IN_MAIN",
                "listing_date": pd.Timestamp("2025-05-12"),
                "exchange": "NSE",
                "selected_exchange": "NSE",
                "open_label_status": STATUS_DISPUTED,
                "open_label_reason": "cross_source_open_conflict",
                "issue_price": 100.0,
                "px_open": 105.0,
                "reconstructed_open_gain_pct": np.nan,
                "candidate_open_gain_pct": 5.0,
                "candidate_values": "{}",
                "source": "hf",
            }
        ],
        tmp_path / "processed" / "label_quarantine.parquet",
    )

    res = reconstruct_historical_evidence(
        audited_parquet=pq_path,
        quarantine_parquet=q_path,
        config_dir=tmp_path / "cfg",
        raw_dir=tmp_path / "raw",
    )

    lbls = {o.canonical_ipo_id: o for o in res["outcome_labels"]}
    q_by_id = {q.canonical_ipo_id: q for q in res["quarantine_records"]}

    assert len(res["historical_records"]) == 4
    assert len(res["quarantine_records"]) == 4
    for iid in ("in_disputed_flag", "in_impossible", "in_dup_conflict", "in_in_qtable"):
        assert lbls[iid].list_open_gain_pct is None
        assert lbls[iid].is_quarantined is True
        assert lbls[iid].is_disputed is True
        assert iid in q_by_id
        assert len(deterministic_content_hash(q_by_id[iid])) == 64
    assert lbls["in_dup_conflict"].open_label_status == STATUS_DUPLICATE


def test_inventory_does_not_count_injected_or_unknown_as_genuine(tmp_path: Path) -> None:
    from ipo_radar.data.exchange_native.inventory import _inspect_sqlite_stores

    for mode in ("live_http", "injected_provider", "unknown"):
        observation_store.record_provider_cycle(
            provider="nse", fetch_id=mode,
            observed_at=datetime(2026, 12, 14, 10, 1, tzinfo=timezone.utc),
            rows=[dict(ipo_id="private-test", category="sub_total", value=1.0,
                       source_time="2026-12-14T10:00:00+00:00",
                       semantic_scope="nse_single_exchange", acquisition_mode=mode)],
            db_path=tmp_path / "observation_store.sqlite")
    info = _inspect_sqlite_stores(tmp_path)["observation_store.sqlite"]
    assert info["observation_rows"] == 3
    assert info["genuine_timestamped_observations"] == 1
    assert info["genuine_timestamped_pre_cutoff_observations"] == 0
    assert info["pre_cutoff_assessment_reason"] == "unavailable_without_issue_prediction_cutoffs"


def test_readonly_sqlite_inventory_evidence_classes_and_non_backdating(tmp_path: Path, live_isolation) -> None:
    """Verify read-only SQLite inspection, inventory metrics, evidence classes, and as_of_utc filtering."""
    proc_dir = tmp_path / "processed"
    raw_dir = tmp_path / "raw"
    cfg_dir = tmp_path / "cfg"
    cfg_dir.mkdir(parents=True, mode=0o700)

    # 1. Processed parquets + manifest
    pq_path = _write_parquet(
        [_base_row(ipo_id="in_hist_01", open_date=pd.Timestamp("2025-05-05"), close_date=pd.Timestamp("2025-05-07"))],
        proc_dir / "ipos.audited-v2.parquet",
    )
    (proc_dir / "dataset_manifest.json").write_text(
        json.dumps({"manifest_version": 1, "audit_policy_version": "task04.1-v2", "row_count": 1}),
        encoding="utf-8",
    )

    # 2. Raw dirs (including retired GMP dir)
    (raw_dir / "nse").mkdir(parents=True)
    (raw_dir / "nse" / "bid-TEST.json").write_text('{"data": []}', encoding="utf-8")
    (raw_dir / "chittorgarh").mkdir(parents=True)
    (raw_dir / "chittorgarh" / "ipo_test_1.html").write_text("<html></html>", encoding="utf-8")
    (raw_dir / "gmp" / "investorgain").mkdir(parents=True)
    (raw_dir / "gmp" / "investorgain" / "20261102T070000Z.html").write_text("<html>gmp</html>", encoding="utf-8")

    # 3. Backups dir
    bak_dir = cfg_dir / "backups"
    bak_dir.mkdir(parents=True)
    (bak_dir / "state.sqlite.bak").write_bytes(b"backup-bytes")

    # 4. state.sqlite with legacy_unknown row
    state_db = cfg_dir / "state.sqlite"
    with sqlite3.connect(state_db) as conn:
        conn.execute(
            f"""CREATE TABLE {snapshots.TABLE} (
                ipo_id TEXT, day TEXT, taken_at TEXT, category TEXT, value REAL, source TEXT,
                exchange TEXT, provider TEXT, observed_at_utc TEXT, session_date_ist TEXT,
                timestamp_provenance TEXT, event_kind TEXT
            )"""
        )
        conn.execute(
            f"""INSERT INTO {snapshots.TABLE} VALUES (
                'in_hist_01', '2025-05-05', '2026-11-02T07:00:00+00:00', 'sub_total', 3.5, 'chittorgarh',
                'NSE', 'chittorgarh', '2026-11-02T07:00:00+00:00', '2025-05-05', 'legacy_unknown', 'legacy'
            )"""
        )
        conn.commit()

    # 5. observation_store.sqlite with NSE & Chittorgarh timestamped observations
    obs_db = cfg_dir / "observation_store.sqlite"
    observation_store.record_provider_cycle(
        provider="nse",
        fetch_id="fetch-nse-1",
        observed_at=datetime(2025, 5, 6, 12, 5, tzinfo=timezone.utc),
        rows=[
            {
                "ipo_id": "in_hist_01",
                "category": "sub_total",
                "value": 4.2,
                "source_time": datetime(2025, 5, 6, 12, 0, tzinfo=timezone.utc),
                "semantic_scope": "nse_single_exchange",
                "exchange": "NSE",
                "segment": "IN_MAIN",
                "acquisition_mode": "live_http",
            }
        ],
        db_path=obs_db,
    )
    observation_store.record_provider_cycle(
        provider="chittorgarh",
        fetch_id="fetch-chit-1",
        observed_at=datetime(2025, 5, 7, 12, 5, tzinfo=timezone.utc),
        rows=[
            {
                "ipo_id": "in_hist_01",
                "category": "sub_qib",
                "value": 9.1,
                "source_time": datetime(2025, 5, 7, 12, 0, tzinfo=timezone.utc),
                "semantic_scope": "consolidated",
                "exchange": "BSE,NSE",
                "segment": "IN_MAIN",
                "acquisition_mode": "live_http",
            }
        ],
        db_path=obs_db,
    )

    # 6. filing_import.sqlite with local operator import (received_at > published_at)
    pdf_bytes = b"%PDF-1.4\n%test\n%%EOF\n"
    pdf_path = tmp_path / "rhp.pdf"
    pdf_path.write_bytes(pdf_bytes)
    manifest_path = tmp_path / "rhp.manifest.json"
    manifest_path.write_text(
        json.dumps({
            "schema_version": 1,
            "ipo_id": "in_hist_01",
            "issuer_name": "Test Alpha Limited",
            "filing_type": "RHP",
            "source_url": "https://example.org/rhp.pdf",
            "pdf_path": "rhp.pdf",
            "sha256": hashlib.sha256(pdf_bytes).hexdigest(),
            "published_at": "2025-05-01T10:00:00+00:00",
            "issue_terms": {"issue_size": {"value": 250.0, "unit": "INR_crore", "page": 12}},
        }),
        encoding="utf-8",
    )
    filing_import.import_filing(manifest_path, config_dir=cfg_dir, apply=True)

    # Record pre-inspection hashes/mtimes to prove zero mutation and zero WAL sidecars
    pre_hashes = {
        db.name: sha256_file(db)
        for db in (state_db, obs_db, cfg_dir / filing_import.DB_NAME)
    }

    inv = inventory_historical_sources(processed_dir=proc_dir, raw_dir=raw_dir, config_dir=cfg_dir)
    assert inv["read_only"] is True
    assert inv["network_calls"] == 0
    assert inv["raw_sources"]["gmp"]["excluded_historical_artifact"] is True
    assert inv["raw_sources"]["gmp"]["file_count"] == 1
    assert inv["raw_sources"]["nse"]["file_count"] == 1
    assert inv["raw_sources"]["chittorgarh"]["file_count"] == 1
    assert inv["backups"]["file_count"] == 1
    assert inv["sqlite_stores"]["state.sqlite"]["genuine_timestamped_pre_cutoff_observations"] == 0
    assert inv["sqlite_stores"]["state.sqlite"]["provenance_counts"] == {"legacy_unknown": 1}
    assert inv["sqlite_stores"]["observation_store.sqlite"]["genuine_timestamped_observations"] == 2
    assert inv["sqlite_stores"]["observation_store.sqlite"]["genuine_timestamped_pre_cutoff_observations"] == 0
    assert inv["sqlite_stores"]["observation_store.sqlite"]["pre_cutoff_assessment_reason"] == "unavailable_without_issue_prediction_cutoffs"
    assert inv["sqlite_stores"][filing_import.DB_NAME]["filing_revisions"] == 1
    assert inv["india_usability_summary"]["genuine_timestamped_observations"] == 2
    assert inv["india_usability_summary"]["genuine_timestamped_pre_cutoff_observations"] == 0

    # Verify zero sidecars created and files byte-identical after inspection
    for db_name, pre_sha in pre_hashes.items():
        db_file = cfg_dir / db_name
        assert sha256_file(db_file) == pre_sha
        assert not Path(f"{db_file}-wal").exists()
        assert not Path(f"{db_file}-shm").exists()

    # Reconstruct full vs as_of_utc before listing & before later observations
    rec_full = reconstruct_historical_evidence(
        audited_parquet=pq_path, config_dir=cfg_dir, raw_dir=raw_dir
    )
    supp_classes = {r.evidence_class for r in rec_full["supplemental_evidence_records"]}
    assert supp_classes == {
        "legacy_unknown",
        "verified_exchange_timestamped",
        "verified_consolidated_timestamped",
        "local_operator_import",
    }
    for r in rec_full["supplemental_evidence_records"]:
        assert r.evidence_class in EVIDENCE_CLASSES

    # Non-backdating check: legacy_unknown keeps 2026-11-02 (NOT 2025-05-05),
    # observation_store keeps observed_at_utc (12:05, NOT source_time 12:00),
    # filing_import keeps >= received_at (NOT published_at 2025-05-01).
    by_ds = {(r.source_dataset, r.source): r for r in rec_full["supplemental_evidence_records"]}
    assert by_ds[("state.sqlite", "chittorgarh")].first_available_utc.startswith("2026-11-02")
    assert by_ds[("observation_store.sqlite", "nse")].first_available_utc == "2025-05-06T12:05:00+00:00"
    assert by_ds[("observation_store.sqlite", "chittorgarh")].first_available_utc == "2025-05-07T12:05:00+00:00"
    assert by_ds[(filing_import.DB_NAME, "local_filing_import")].first_available_utc > "2025-05-01T10:00:00+00:00"

    # Strict as_of_utc cutoff test: at 2025-05-06T13:00Z, only NSE obs is visible and listing outcome is masked!
    rec_asof = reconstruct_historical_evidence(
        audited_parquet=pq_path,
        config_dir=cfg_dir,
        raw_dir=raw_dir,
        as_of_utc="2025-05-06T13:00:00+00:00",
    )
    assert len(rec_asof["supplemental_evidence_records"]) == 1
    assert rec_asof["supplemental_evidence_records"][0].evidence_class == "verified_exchange_timestamped"
    assert rec_asof["outcome_labels"][0].list_open_gain_pct is None
    assert rec_asof["outcome_labels"][0].list_close_gain_pct is None
    assert rec_asof["outcome_labels"][0].open_label_reason == "not_yet_available_as_of"
