"""Task 09A.7 — Materialization, manifest integrity, determinism, and CLI tests (Scenarios 47-65).

Strictly offline and isolated inside `tmp_path` (`live_isolation`). Zero network calls,
zero mutation of genuine private storage or protected repository artifacts.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from ipo_radar.cli.app import app
from ipo_radar.data.exchange_native import manifest as MF, materialize as MZ
from ipo_radar.data.exchange_native.contracts import (
    HistoricalIssueRecord,
    OutcomeLabel,
    QuarantineRecord,
    SourceObservationRecord,
)
from ipo_radar.data.label_audit import AUDIT_POLICY_VERSION, sha256_file

pytestmark = pytest.mark.usefixtures("live_isolation")


def _sample_reconstructed(*, reverse: bool = False, include_synthetic: bool = False) -> dict:
    rec_a = HistoricalIssueRecord(
        canonical_ipo_id="alpha tech",
        source="hf",
        source_dataset="test_hist",
        market="IN_MAIN",
        exchange="BSE,NSE",
        selected_exchange="NSE",
        open_date="2025-02-10",
        close_date="2025-02-12",
        listing_date="2025-02-17",
        evidence_class="historical_timestamp_unknown",
        first_available_utc="2026-12-12T07:34:08+00:00",
        file_sha256="abc123",
        raw_fields={
            "company": "Alpha Tech Limited",
            "symbol": "ALPHA",
            "price_low": 95.0,
            "price_high": 100.0,
            "lot_size": 15.0,
            "issue_size_m": 4500.0,
            "fresh_issue_pct": 80.0,
            "sub_total": 12.5,
        },
    )
    rec_b = HistoricalIssueRecord(
        canonical_ipo_id="beta sme",
        source="aman_sme",
        source_dataset="test_hist",
        market="IN_SME",
        exchange="BSE",
        selected_exchange="BSE",
        open_date="2025-03-03",
        close_date="2025-03-05",
        listing_date="2025-03-10",
        evidence_class="historical_final_only",
        first_available_utc="2026-12-12T07:34:08+00:00",
        file_sha256="abc123",
        raw_fields={
            "company": "Beta SME Limited",
            "price_low": 50.0,
            "price_high": 55.0,
            "lot_size": 1200.0,
            "issue_size_m": 250.0,
            "fresh_issue_pct": 100.0,
            "sub_total": 8.0,
        },
    )
    records = [rec_b, rec_a] if reverse else [rec_a, rec_b]
    if include_synthetic:
        records.append(
            HistoricalIssueRecord(
                canonical_ipo_id="fake synth ipo",
                source="test",
                source_dataset="synthetic",
                market="IN_MAIN",
                exchange="NSE",
                selected_exchange="NSE",
                open_date="2025-04-01",
                close_date="2025-04-03",
                listing_date="2025-04-08",
                evidence_class="synthetic_fixture",
                first_available_utc="2025-04-01T00:00:00+00:00",
                file_sha256="000",
                raw_fields={"company": "Fake Synth IPO", "issue_size_m": 100.0, "lot_size": 10.0},
            )
        )
    labels = [
        OutcomeLabel(
            canonical_ipo_id="alpha tech",
            list_open_gain_pct=15.0,
            list_close_gain_pct=18.0,
            list_high_gain_pct=20.0,
            list_low_gain_pct=10.0,
            open_label_status="valid_nonzero",
            open_label_reason="nonzero_open_gain",
            selected_exchange="NSE",
            is_disputed=False,
            is_quarantined=False,
            outcome_available_utc="2025-02-17T04:30:00+00:00",
        ),
        OutcomeLabel(
            canonical_ipo_id="beta sme",
            list_open_gain_pct=0.0,
            list_close_gain_pct=2.0,
            list_high_gain_pct=4.0,
            list_low_gain_pct=-1.0,
            open_label_status="verified_flat",
            open_label_reason="verified_flat_open",
            selected_exchange="BSE",
            is_disputed=False,
            is_quarantined=False,
            outcome_available_utc="2025-03-10T04:30:00+00:00",
        ),
    ]
    if include_synthetic:
        labels.append(
            OutcomeLabel(
                canonical_ipo_id="fake synth ipo",
                list_open_gain_pct=50.0,
                list_close_gain_pct=55.0,
                list_high_gain_pct=60.0,
                list_low_gain_pct=45.0,
                open_label_status="valid_nonzero",
                open_label_reason="synthetic",
                selected_exchange="NSE",
                is_disputed=False,
                is_quarantined=False,
                outcome_available_utc="2025-04-08T04:30:00+00:00",
            )
        )
    quar = [
        QuarantineRecord(
            record_id="q:bad_row",
            canonical_ipo_id="bad_zero_ipo",
            scope="historical_label",
            reason_code="placeholder_zero",
            detail="Excluded unverified zero",
            source="aman_sme",
            quarantined_at_utc="2026-12-12T07:34:08+00:00",
        )
    ]
    return {
        "schema_version": "09a-exchange-native-v1",
        "dataset_version": "exchange-native-v1",
        "audit_policy_version": AUDIT_POLICY_VERSION,
        "historical_records": records,
        "outcome_labels": labels,
        "quarantine_records": quar,
        "source_fingerprints": {"sample": "abc123"},
        "reconciliation": {"india_rows": len(records), "india_clean_open_labels": len(labels)},
    }


def _mini_indices_parquet(tmp_path: Path) -> Path:
    dates = pd.bdate_range("2024-11-01", "2025-04-01")
    rows = []
    for sym, base in (("NIFTY50", 24000.0), ("INDIAVIX", 14.0)):
        for i, d in enumerate(dates):
            rows.append({"date": d, "symbol": sym, "close": base + (i * 2.5 if sym == "NIFTY50" else 0.01 * (i % 5))})
    p = tmp_path / "indices.parquet"
    pd.DataFrame(rows).to_parquet(p, index=False)
    return p


def test_scenarios_47_to_59_build_determinism_verification_and_guards(tmp_path: Path, monkeypatch):
    cfg = tmp_path / "cfg"
    cfg.mkdir(mode=0o700)
    idx_pq = _mini_indices_parquet(tmp_path)
    out_root = tmp_path / "runs"

    # 47 & 48 & 52-54: deterministic repeated build, input-order independence, missing/empty sqlite stores
    r1 = MZ.build_candidate_dataset(
        variant="A_STRUCTURAL_BASELINE",
        config_dir=cfg,
        indices_parquet=idx_pq,
        reconstructed_override=_sample_reconstructed(reverse=False),
        write=True,
        output_dir=out_root,
    )
    r2 = MZ.build_candidate_dataset(
        variant="A_STRUCTURAL_BASELINE",
        config_dir=cfg,
        indices_parquet=idx_pq,
        reconstructed_override=_sample_reconstructed(reverse=True),
        write=True,
        output_dir=out_root,
    )
    assert r1["content_hash"] == r2["content_hash"]
    assert r1["protected_artifacts_modified"] is False
    run_dir = Path(r2["run_dir"])
    assert (run_dir / "dataset_manifest.json").is_file()
    assert r2["verification"]["verified"] is True

    # Legacy outcome IDs remain provenance; all tabular layers share canonical join keys.
    join_keys = ["canonical_ipo_id", "window", "cutoff_utc"]
    labels_df = pd.read_parquet(run_dir / "labels.parquet")
    dataset_df = pd.read_parquet(run_dir / "dataset.parquet")
    features_df = pd.read_parquet(run_dir / "features.parquet")
    assert set(labels_df["source_ipo_id"]) == {"alpha tech", "beta sme"}
    assert (labels_df["canonical_ipo_id"] != labels_df["source_ipo_id"]).all()
    label_keys = set(labels_df[join_keys].itertuples(index=False, name=None))
    assert label_keys == set(dataset_df[join_keys].itertuples(index=False, name=None))
    assert label_keys == set(features_df[join_keys].itertuples(index=False, name=None))

    # 59: quarantine reproducibility
    q_df = pd.read_parquet(run_dir / "quarantine.parquet")
    assert "bad_zero_ipo" in set(q_df["canonical_ipo_id"])

    # 50: interrupted write preserves existing verified run and cleans staging
    before_sha = sha256_file(run_dir / "dataset_manifest.json")

    def _boom(*args, **kwargs):
        raise OSError("simulated disk interruption")

    monkeypatch.setattr(os, "replace", _boom)
    with pytest.raises(OSError, match="simulated disk interruption"):
        MZ.build_candidate_dataset(
            variant="A_STRUCTURAL_BASELINE",
            config_dir=cfg,
            indices_parquet=idx_pq,
            reconstructed_override=_sample_reconstructed(),
            write=True,
            output_dir=out_root,
        )
    monkeypatch.undo()
    assert (run_dir / "dataset_manifest.json").is_file()
    assert sha256_file(run_dir / "dataset_manifest.json") == before_sha
    assert not any(p.name.startswith(".staging-") for p in out_root.iterdir())

    # 49: artifact checksum mismatch detected fail-closed
    bad_dir = tmp_path / "bad_checksum_run"
    bad_dir.mkdir()
    for p in run_dir.iterdir():
        (bad_dir / p.name).write_bytes(p.read_bytes())
    (bad_dir / "features.parquet").write_bytes(b"corrupted")
    v_bad = MF.verify_run_artifacts(bad_dir)
    assert v_bad["verified"] is False
    assert "checksum_mismatch:features.parquet" in v_bad["issues"]

    # 51 & 57: corrupted manifest / invalid dataset version
    (bad_dir / "dataset_manifest.json").write_text("{not_json", encoding="utf-8")
    v_corrupt = MF.verify_run_artifacts(bad_dir)
    assert v_corrupt["verified"] is False
    assert any("corrupted_manifest_json" in x for x in v_corrupt["issues"])

    # Restore valid files then mutate dataset_version -> rejected
    for p in run_dir.iterdir():
        (bad_dir / p.name).write_bytes(p.read_bytes())
    man = json.loads((bad_dir / "dataset_manifest.json").read_text())
    man["dataset_version"] = "invalid-version-0"
    (bad_dir / "dataset_manifest.json").write_text(json.dumps(man), encoding="utf-8")
    v_ver = MF.verify_run_artifacts(bad_dir)
    assert v_ver["verified"] is False
    assert "invalid_dataset_version:invalid-version-0" in v_ver["issues"]

    # 56 & 58: protected destination refused, unsupported market refused
    with pytest.raises(ValueError, match="protected path"):
        MZ.build_candidate_dataset(
            variant="A_STRUCTURAL_BASELINE",
            config_dir=cfg,
            indices_parquet=idx_pq,
            reconstructed_override=_sample_reconstructed(),
            write=True,
            output_dir="data/processed",
        )
    with pytest.raises(ValueError, match="Unsupported market segment"):
        MZ.build_candidate_dataset(
            variant="A_STRUCTURAL_BASELINE",
            market="US",
            config_dir=cfg,
            reconstructed_override=_sample_reconstructed(),
        )


def test_scenarios_60_to_65_synthetic_rejection_insufficient_evidence_and_windows(tmp_path: Path):
    cfg = tmp_path / "cfg"
    cfg.mkdir(mode=0o700)
    idx_pq = _mini_indices_parquet(tmp_path)

    # 61: synthetic fixtures never enter genuine dataset rows
    synth_obs = SourceObservationRecord(
        observation_id="syn1",
        canonical_ipo_id="alpha tech",
        provider="nse",
        exchange="NSE",
        semantic_scope="nse_single_exchange",
        acquisition_mode="synthetic_fixture",
        category="sub_total",
        value=9.5,
        source_time_utc="2025-02-10T06:00:00+00:00",
        available_at_utc="2025-02-10T06:01:00+00:00",
        evidence_class="synthetic_fixture",
        provenance={"is_synthetic": True},
    )
    res_syn = MZ.build_candidate_dataset(
        variant="C_NSE_NATIVE",
        window="day1",
        config_dir=cfg,
        indices_parquet=idx_pq,
        reconstructed_override=_sample_reconstructed(include_synthetic=True),
        observations=[synth_obs],
        write=True,
        output_dir=tmp_path / "runs",
    )
    ds = pd.read_parquet(Path(res_syn["run_dir"]) / "dataset.parquet")
    assert "fake synth ipo" not in set(ds["canonical_ipo_id"])
    assert res_syn["eligible_unique_ipos"] == 0
    # 60: insufficient evidence returns unavailable/blocked readiness
    assert res_syn["training_readiness"] in ("UNAVAILABLE", "INSUFFICIENT_SOURCE_EVIDENCE", "LIMITED_SAMPLE_SIZE")
    # 64: mixed market coverage cleanly distinguishes IN_MAIN and IN_SME
    assert set(ds["market"]) == {"IN_MAIN", "IN_SME"}

    # 63: historical final-only excluded from early windows
    elig = pd.read_parquet(Path(res_syn["run_dir"]) / "eligibility.parquet")
    assert all(not bool(x) for x in elig["eligible"])


def test_cli_dataset_all_commands_readonly_and_build_isolated(tmp_path: Path):
    runner = CliRunner()
    cfg = tmp_path / "cli_cfg"
    cfg.mkdir(mode=0o700)
    out = tmp_path / "cli_runs"

    # Build isolated small dataset directly via write=True on tmp output, then test verify & manifest
    idx_pq = _mini_indices_parquet(tmp_path)
    built = MZ.build_candidate_dataset(
        variant="A_STRUCTURAL_BASELINE",
        config_dir=cfg,
        indices_parquet=idx_pq,
        reconstructed_override=_sample_reconstructed(),
        write=True,
        output_dir=out,
    )
    run_dir = Path(built["run_dir"])

    # Scenario 55: Read-only CLI commands never create or write files
    empty_cfg = tmp_path / "empty_cfg"
    empty_cfg.mkdir(mode=0o700)
    for sub in ("inventory", "verify", "manifest"):
        args = ["research", "dataset", sub, "--config-dir", str(empty_cfg), "--json"]
        if sub in ("verify", "manifest"):
            args += ["--run-dir", str(run_dir)]
        res = runner.invoke(app, args)
        assert res.exit_code == 0, (sub, res.output)
        payload = json.loads(res.output)
        assert payload["network_calls"] == 0
        assert payload["mutated"] is False
        assert payload["protected_artifacts_modified"] is False
        assert payload["promotion_decision"] == "none"
    assert list(empty_cfg.iterdir()) == []


def test_variant_a_b_leakage_provenance_not_bypassed_and_archival_distinguished(tmp_path: Path, monkeypatch):
    from ipo_radar.data.exchange_native.contracts import FeatureProvenance, TrainingExample
    from ipo_radar.data.exchange_native.leakage import audit_leakage

    cfg = tmp_path / "cfg"
    cfg.mkdir(mode=0o700)
    idx_pq = _mini_indices_parquet(tmp_path)

    captured_examples: list[TrainingExample] = []
    orig_audit_leakage = MZ.audit_leakage

    def _spy_audit_leakage(examples_arg, **kwargs):
        captured_examples.extend(examples_arg)
        return orig_audit_leakage(examples_arg, **kwargs)

    monkeypatch.setattr(MZ, "audit_leakage", _spy_audit_leakage)
    built_a = MZ.build_candidate_dataset(
        variant="A_STRUCTURAL_BASELINE",
        config_dir=cfg,
        indices_parquet=idx_pq,
        reconstructed_override=_sample_reconstructed(),
        write=False,
    )
    monkeypatch.undo()

    assert built_a["leakage_status"] == "PASS"
    assert built_a["leakage_report"]["passed"] is True
    # Archival rows retain unknown source availability distinction rather than claiming verified pre-cutoff
    assert "temporal_causality_with_unverified_archival_metadata" in built_a["leakage_report"]["passed_checks"]
    assert "verified_precutoff_temporal_causality" not in built_a["leakage_report"]["passed_checks"]

    # Market index provenance on Variant A preserves exact pre-cutoff context_as_of timestamp (never cleared)
    assert len(captured_examples) >= 1
    for ex in captured_examples:
        assert ex.feature_provenance["idx_ret_5d"].first_available_utc is not None
        struct_prov = ex.feature_provenance["issue_size_m"]
        assert struct_prov.first_available_utc is None
        assert "local_materialization_utc=2026-12-12" in struct_prov.formula

    # Now construct Variant A and Variant B TrainingExamples where a genuine observation/feature arrives AFTER cutoff:
    # must NEVER bypass audit_leakage!
    ex_late = TrainingExample(
        canonical_ipo_id="ipo:IN_MAIN:late_test",
        variant="A_STRUCTURAL_BASELINE",
        window="pre_open",
        cutoff=MZ.resolve_prediction_windows("2025-02-10", "2025-02-12", "2025-02-17", canonical_ipo_id="late_test")["pre_open"],
        identity=captured_examples[0].identity,
        raw_evidence={"source": "nse"},
        normalized_evidence={"open_date": "2025-02-10"},
        features={"issue_size_m": 4500.0},
        feature_provenance={
            "issue_size_m": FeatureProvenance(
                feature_name="issue_size_m",
                value=4500.0,
                provider="nse",
                exchange_scope="NSE",
                calculation_version="v1",
                cutoff_utc="2025-02-10T04:15:00+00:00",
                first_available_utc="2025-02-10T06:00:00+00:00",  # AFTER pre_open cutoff!
                formula="issue_size_m",
                eligible=True,
            )
        },
        outcome=_sample_reconstructed()["outcome_labels"][0],
        eligibility=MZ.EligibilityDecision(
            canonical_ipo_id="ipo:IN_MAIN:late_test",
            variant="A_STRUCTURAL_BASELINE",
            window="pre_open",
            eligible=True,
            evidence_class="verified_exchange_timestamped",
            cutoff_utc="2025-02-10T04:15:00+00:00",
        ),
        diagnostics={"evidence_class": "verified_exchange_timestamped"},
    )
    res_late_a = audit_leakage([ex_late], allowed_features={"issue_size_m"}, strict=True)
    assert res_late_a.passed is False
    assert any(v["code"] == "feature_available_after_cutoff" for v in res_late_a.violations)

    ex_late_b = TrainingExample(
        canonical_ipo_id=ex_late.canonical_ipo_id,
        variant="B_EXISTING_CONSOLIDATED_BENCHMARK",
        window="close",
        cutoff=MZ.resolve_prediction_windows("2025-02-10", "2025-02-12", "2025-02-17", canonical_ipo_id="late_test")["close"],
        identity=ex_late.identity,
        raw_evidence={"source": "nse"},
        normalized_evidence={"open_date": "2025-02-10"},
        features={"sub_total": 12.5},
        feature_provenance={
            "sub_total": FeatureProvenance(
                feature_name="sub_total",
                value=12.5,
                provider="chittorgarh",
                exchange_scope="NSE+BSE",
                calculation_version="v1",
                cutoff_utc="2025-02-12T10:30:00+00:00",
                first_available_utc="2025-02-13T04:00:00+00:00",  # AFTER close cutoff!
                formula="sub_total",
                eligible=True,
            )
        },
        outcome=ex_late.outcome,
        eligibility=ex_late.eligibility,
        diagnostics={"evidence_class": "verified_consolidated_timestamped"},
    )
    res_late_b = audit_leakage([ex_late_b], allowed_features={"sub_total"}, strict=True)
    assert res_late_b.passed is False
    assert any(v["code"] == "feature_available_after_cutoff" for v in res_late_b.violations)

    # Unknown historical availability cannot qualify when verified pre-cutoff timestamps are required
    ex_arch = TrainingExample(
        canonical_ipo_id="ipo:IN_MAIN:arch_test",
        variant="C_NSE_NATIVE",
        window="pre_open",
        cutoff=ex_late.cutoff,
        identity=ex_late.identity,
        raw_evidence={},
        normalized_evidence={},
        features={"issue_size_m": 4500.0},
        feature_provenance={
            "issue_size_m": FeatureProvenance(
                feature_name="issue_size_m",
                value=4500.0,
                provider="hf",
                exchange_scope="NSE",
                calculation_version="v1",
                cutoff_utc="2025-02-10T04:15:00+00:00",
                first_available_utc=None,
                formula="issue_size_m",
                eligible=True,
            )
        },
        outcome=ex_late.outcome,
        eligibility=ex_late.eligibility,
        diagnostics={
            "evidence_class": "historical_timestamp_unknown",
            "historical_availability_status": "unknown_historical_availability",
        },
    )
    res_req = audit_leakage([ex_arch], allowed_features={"issue_size_m"}, strict=True, require_verified_timestamps=True)
    assert res_req.passed is False
    assert any(v["code"] == "unknown_historical_availability_not_verified_pre_cutoff" for v in res_req.violations)


def test_prepared_index_context_matches_uncached_reference_and_progress_stderr(tmp_path: Path, capsys):
    import math
    from datetime import date
    from ipo_radar.data.context import point_in_time_context, prepare_point_in_time_index_cache

    dates = list(pd.bdate_range("2024-11-01", "2025-03-20"))
    rows = []
    for sym, base in (("NIFTY50", 24000.0), ("INDIAVIX", 14.0)):
        for i, d in enumerate(dates):
            close_val = base + i * 3.0 if sym == "NIFTY50" else 13.0 + (i % 7) * 0.25
            # Include an invalid close both before and after test cutoffs to verify stats parity
            if d.date() == date(2025, 1, 15) and sym == "NIFTY50":
                close_val = float("nan")
            if d.date() == date(2025, 3, 12) and sym == "NIFTY50":
                close_val = -5.0
            rows.append({"date": d, "symbol": sym, "close": close_val})
    df = pd.DataFrame(rows)
    holidays = {date(2025, 1, 20), date(2025, 3, 10)}  # one before cutoff, one after cutoff
    cache = prepare_point_in_time_index_cache(df, holidays=holidays)

    for open_str, cutoff_dt in (
        ("2025-02-10", datetime(2025, 2, 10, 4, 15, tzinfo=timezone.utc)),
        ("2025-03-03", datetime(2025, 3, 3, 4, 15, tzinfo=timezone.utc)),
    ):
        ref = point_in_time_context(
            "IN_MAIN", indices=df, cutoff_utc=cutoff_dt, open_date=open_str, holidays=holidays, include_filtered_df=False
        )
        fast = point_in_time_context(
            "IN_MAIN",
            indices=df,
            cutoff_utc=cutoff_dt,
            open_date=open_str,
            holidays=holidays,
            prepared_cache=cache,
            include_filtered_df=False,
        )
        assert ref["status"] == fast["status"]
        assert ref["context_as_of"] == fast["context_as_of"]
        assert ref["filter_stats"] == fast["filter_stats"]
        assert ref["context_notes"] == fast["context_notes"]
        for k in ("idx_ret_5d", "idx_ret_10d", "idx_ret_20d", "idx_vol_20d", "idx_drawdown_60d", "vix_level"):
            rv, fv = ref[k], fast[k]
            if math.isnan(rv):
                assert math.isnan(fv)
            else:
                assert fv == pytest.approx(rv, rel=1e-12, abs=1e-12)

    # Progress reporting writes to stderr only without polluting stdout
    cfg = tmp_path / "prog_cfg"
    cfg.mkdir(mode=0o700)
    idx_pq = _mini_indices_parquet(tmp_path)
    capsys.readouterr()
    built = MZ.build_candidate_dataset(
        variant="A_STRUCTURAL_BASELINE",
        config_dir=cfg,
        indices_parquet=idx_pq,
        reconstructed_override=_sample_reconstructed(),
        write=False,
        progress=True,
    )
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "stage=readiness" in captured.err
    assert isinstance(built["performance"], dict) and built["performance"]["timings_seconds"]["total_s"] >= 0.0
