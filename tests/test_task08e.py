"""Task 08E regression tests: Checkpoint Review & Governance Dispositions.

Covers:
- Missing/uninitialized research ledger returns structured `unavailable` without creating files (exit 2).
- Existing `monitor verify` exit 1 on missing ledger preserved.
- Empty cohort produces `insufficient_evidence` review with `promotion_decision='none'` and clear non-claim text.
- Populated synthetic ledger produces deterministic checkpoint review preserving source hashes & baseline-history status.
- Missing baseline history stays explicitly `unavailable_without_baseline_history` (never silently inferred).
- Valid governance dispositions recorded cleanly, reflected on subsequent checkpoint review & `disposition list`.
- Idempotent replay returns existing record without duplication; explicit idempotency key conflict rejected.
- Invalid dispositions, empty reviewer, and missing required reason for `rejected`/`override_*` rejected (exit 1).
- Secret and user-home path redaction across reviewer notes, reasons, and CLI output.
- Dispositions never activate experiments, promote models, or alter forecasts/outcomes/artifacts.
- Contract validators, CLI `--dry-run`, `--strict`, `--out` 0600 guards, backup/restore, and tamper detection.
"""
from __future__ import annotations

import hashlib
import json
import socket
import sqlite3
from contextlib import closing
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from typer.testing import CliRunner

from ipo_radar import config
from ipo_radar.cli.app import app
from ipo_radar.live import (
    backup as BK,
    forecast_ledger as FL,
    governance as GOV,
    monitoring as MON,
    outcomes as OC,
    simulation as SIM,
    storage as ST,
)
from ipo_radar.model import (
    baselines as BL,
    cutoffs,
    features as F,
    prospective as PR,
    prospective_governance as PG,
    research_bundle_07d as RB7,
)

runner = CliRunner()


@pytest.fixture(autouse=True)
def _offline_isolated(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    def _no_network(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("network calls are strictly forbidden in Task 08E")

    monkeypatch.setattr(socket, "create_connection", _no_network)
    monkeypatch.setattr(socket.socket, "connect", _no_network)
    priv = tmp_path / "isolated_real_cfg"
    monkeypatch.setattr(config, "CONFIG_DIR", priv)
    monkeypatch.setattr(config, "CONFIG_FILE", priv / "config.toml")
    monkeypatch.setattr(config, "RESEARCH_DB", priv / "research_ledger.sqlite")
    monkeypatch.setattr(config, "STATE_DB", priv / "state.sqlite")
    monkeypatch.setattr(config, "SCHEDULER_DB", priv / "shadow_scheduler.sqlite")


def _snapshot_tree(root: Path) -> dict[str, tuple[bytes, int, int]]:
    if not root.exists():
        return {}
    return {
        str(p.relative_to(root)): (p.read_bytes(), p.stat().st_mtime_ns, p.stat().st_mode)
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def _strict_json_loads(raw: str) -> Any:
    def _reject(val: str) -> Any:
        raise ValueError(f"Non-standard JSON constant {val!r} is forbidden")

    return json.loads(raw, parse_constant=_reject)


def _ist(d: date, hh: int, mm: int = 0) -> datetime:
    return SIM._ist_utc(d, hh, mm)


def _register_experiment(
    led: FL.ProspectiveLedgerStore,
    *,
    experiment_id: str = "EXP_08E_TEST",
    target_status: str = "ACTIVE",
    created_at: datetime | None = None,
) -> PR.ProspectiveExperiment:
    cdt = created_at or datetime(2026, 5, 1, 0, 0, tzinfo=timezone.utc)
    payload = dict(
        experiment_id=experiment_id,
        name=f"Governance Test {experiment_id}",
        protocol_version=PR.PROTOCOL_VERSION_08A,
        bundle_version="synth-07d.1",
        bundle_sha256="a" * 64,
        dataset_sha256="b" * 64,
        feature_schema_version=F.FEATURE_SCHEMA_VERSION,
        feature_registry_hash=PR.compute_feature_registry_hash(),
        preprocessing_config_hash=PR.compute_preprocessing_config_hash(),
        calibration_config_hash=PR.compute_calibration_config_hash(None),
        ordered_feature_schema_hash=PR.compute_ordered_feature_schema_hash({st: F.stage_features(st) for st in F.STAGES}),
        baseline_policy_version=PR.BASELINE_POLICY_VERSION,
        fallback_policy_version=PR.FALLBACK_POLICY_VERSION,
        source_fingerprint="synth-src-08e",
        created_at_utc=cdt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        activated_at_utc=None,
        planned_review_date="2027-06-30",
        planned_sample_reviews=(50, 82, 166),
        min_eligible_sample_size=50,
        primary_segment="IN_MAIN",
        primary_stage="close",
        secondary_hypotheses=PR.DEFAULT_SECONDARY_HYPOTHESES,
        acceptance_criteria=dict(PR.DEFAULT_ACCEPTANCE_CRITERIA),
        power_analysis=PR.compute_prospective_power_analysis(),
        status="DRAFT",
    )
    exp = PR.ProspectiveExperiment(**payload, protocol_checksum=PR.compute_protocol_checksum(payload))
    reg = led.register_experiment(exp, allow_existing=False)
    if target_status == "DRAFT":
        return reg
    frz = led.transition_experiment_status(experiment_id, "FROZEN", now_utc=cdt + timedelta(minutes=5))
    if target_status == "FROZEN":
        return frz
    return led.transition_experiment_status(experiment_id, target_status, now_utc=cdt + timedelta(minutes=10))


def _populate_cohort(
    db: Path,
    *,
    experiment_id: str,
    n_ipos: int,
    with_history: bool = True,
) -> pd.DataFrame | None:
    led = FL.ProspectiveLedgerStore(db)
    closing_store = FL.SQLiteClosingForecastStore(db)
    ostore = OC.OutcomeStore(db)
    _register_experiment(led, experiment_id=experiment_id, target_status="ACTIVE")

    hist_df: pd.DataFrame | None = None
    if with_history:
        hist_rows = []
        for i in range(30):
            ld_h = date(2025, 1, 6) + timedelta(days=7 * i)
            hist_rows.append({
                "ipo_id": f"IN_MAIN:HIST_{i:02d}",
                "market": "IN_MAIN",
                "country": "IN",
                "exchange": "NSE",
                "company": f"Hist Co {i}",
                "symbol": f"HIST{i:02d}",
                "listing_date": pd.Timestamp(ld_h),
                "currency": "INR",
                "issue_price": 100.0,
                "list_open_gain_pct": float(-8.0 + (i % 6) * 7.0),
                "open_label_status": "verified_nonzero",
                "is_disputed": False,
                "source": "historical_audit",
                "n_missing_core": 0,
            })
        hist_df = pd.DataFrame(hist_rows)

    for idx in range(n_ipos):
        wk = idx // 2
        od = date(2026, 6, 1) + timedelta(days=7 * wk)
        cd = od + timedelta(days=2)
        ld = cd + timedelta(days=4)
        cid = f"IN_MAIN:GOV_{idx:02d}"
        sym = f"GOV{idx:02d}"
        cut_utc = cutoffs.compute_issue_cutoffs(od, cd, ld)["close"].cutoff_utc
        if hist_df is not None:
            b_res = BL.resolve_causal_baseline(
                hist_df, segment="IN_MAIN", prediction_cutoff_utc=cut_utc, current_ipo_id=cid, baseline_id="B1",
            )
            b_val = b_res.value
            b_hash = b_res.history_hash
        else:
            b_val = 10.0
            b_hash = "unmatched_synth_hash"
        actual_gain = 18.0 if idx % 3 != 0 else -6.0
        pt_pred = actual_gain + (1.5 if idx % 2 == 0 else -1.0)
        p_pos = 0.80 if idx % 3 != 0 else 0.30
        crec = RB7.make_closing_forecast_record(
            canonical_ipo_id=cid,
            ipo_id=cid,
            market="IN_MAIN",
            source_stage="close",
            predicted_at_utc=(cut_utc + timedelta(minutes=1)).isoformat(),
            prediction_cutoff_utc=cut_utc.isoformat(),
            feature_input_hash=hashlib.sha256(cid.encode()).hexdigest()[:24],
            bundle_version="synth-07d.1",
            bundle_hash="a" * 64,
            point_pred=pt_pred,
            point_source="ml_candidate",
            interval_p10=pt_pred - 12.0,
            interval_p90=pt_pred + 12.0,
            interval_method="rolling_cqr",
            p_positive=p_pos,
            prob_source="ml_uncalibrated",
            baseline_pred=b_val,
            baseline_id="B1",
            baseline_history_hash=b_hash,
            fallback_reasons=[],
            missing_inputs=[],
            warnings=[],
            decision_status={"point": "candidate_for_prospective_validation", "interval": "candidate_for_prospective_validation", "probability": "candidate_for_prospective_validation"},
            data_availability={"has_issue_schedule": True, "has_any_sub": True},
        )
        pred = RB7.ResearchPrediction(
            ipo_id=cid,
            market="IN_MAIN",
            requested_stage="close",
            source_stage="close",
            source_cutoff_utc=cut_utc.isoformat(),
            is_reused_estimate=False,
            point_pred=pt_pred,
            point_source="ml_candidate",
            interval_p10=pt_pred - 12.0,
            interval_p90=pt_pred + 12.0,
            interval_method="rolling_cqr",
            p_positive=p_pos,
            prob_source="ml_uncalibrated",
            fallback_reasons=[],
            missing_inputs=[],
            warnings=[],
            decision_status={"point": "candidate_for_prospective_validation", "interval": "candidate_for_prospective_validation", "probability": "candidate_for_prospective_validation"},
            bundle_version="synth-07d.1",
            latency_ms=1.0,
            predicted_at_utc=(cut_utc + timedelta(minutes=1)).isoformat(),
            feature_input_hash=hashlib.sha256(cid.encode()).hexdigest()[:24],
            bundle_hash="a" * 64,
            baseline_pred=b_val,
            baseline_id="B1",
            baseline_history_hash=b_hash,
            closing_record=crec,
            private_baseline_provenance={"n_segment_eligible": 30, "contributing_ipo_ids": ["IN_MAIN:HIST_00"], "baseline_cutoff_utc": cut_utc.isoformat()},
        )
        led.record_shadow_prediction(
            experiment_id=experiment_id,
            prediction=pred,
            company_name=f"Gov Synthetic {idx}",
            open_date=od,
            close_date=cd,
            listing_date=ld,
            scheduled_cutoff_utc=cut_utc,
            observation_available_utc=cut_utc - timedelta(minutes=5),
            timestamp_provenance="source_and_observed",
            committed_at_utc=cut_utc + timedelta(minutes=2),
        )
        ostore.register_ipo(
            canonical_ipo_id=cid, ipo_id=cid, company_name=f"Gov Synthetic {idx}",
            market_segment="IN_MAIN", issue_exchange="NSE", symbol=sym,
            open_date=od, close_date=cd, scheduled_listing_date=ld, now_utc=_ist(od, 9, 0),
        )
        avail_dt = _ist(ld, 10, 0)
        ostore.reconcile_outcome(
            canonical_ipo_id=cid, company_name=f"Gov Synthetic {idx}", market_segment="IN_MAIN",
            symbol=sym, issue_exchange="NSE", px_exchange="NSE", source="nse", listing_date=ld,
            issue_price=100.0, px_open=100.0 + actual_gain, px_high=130.0, px_low=85.0, px_close=102.0 + actual_gain,
            observed_at_utc=avail_dt + timedelta(minutes=2), reconciled_at_utc=avail_dt + timedelta(minutes=5),
        )
    return hist_df


def test_missing_and_uninitialized_storage_remains_untouched(tmp_path: Path) -> None:
    """Missing or uninitialized storage yields structured `unavailable` (exit 2) without creating files."""
    missing_db = tmp_path / "missing_dir" / "research_ledger.sqlite"
    before = _snapshot_tree(tmp_path)

    rev = GOV.build_checkpoint_review(missing_db)
    PG.validate_checkpoint_review_contract(rev)
    assert rev["exists"] is False
    assert rev["review_state"] == "unavailable"
    assert rev["promotion_decision"] == "none"
    assert "missing_research_ledger" in rev["missing_evidence"]
    assert "no cohort evaluation or performance claims can be made" in rev["cohort_claim_statement"]

    disp_res = GOV.record_governance_disposition(
        missing_db, experiment_id="EXP_NONE", disposition="blocked_pending_evidence", reviewer="ops",
    )
    PG.validate_disposition_response_contract(disp_res)
    assert disp_res["exists"] is False and disp_res["recorded"] is False and disp_res["status"] == "unavailable"
    assert "missing_research_ledger" in disp_res["reason_codes"]

    list_res = GOV.list_dispositions_readonly(missing_db)
    assert list_res["exists"] is False and list_res["status"] == "unavailable"

    # CLI exit codes: review -> 2, disposition list -> 2, disposition record -> 2, verify -> 1
    c_rev = runner.invoke(app, ["research", "monitor", "review", "--db", str(missing_db), "--json"])
    assert c_rev.exit_code == 2
    assert _strict_json_loads(c_rev.output)["review_state"] == "unavailable"

    c_lst = runner.invoke(app, ["research", "monitor", "disposition", "list", "--db", str(missing_db), "--json"])
    assert c_lst.exit_code == 2
    assert _strict_json_loads(c_lst.output)["status"] == "unavailable"

    c_rec = runner.invoke(
        app,
        [
            "research", "monitor", "disposition", "record",
            "--db", str(missing_db), "--experiment-id", "EXP_NONE",
            "--disposition", "blocked_pending_evidence", "--reviewer", "ops", "--json",
        ],
    )
    assert c_rec.exit_code == 2
    assert _strict_json_loads(c_rec.output)["status"] == "unavailable"

    c_ver = runner.invoke(app, ["research", "monitor", "verify", "--db", str(missing_db), "--json"])
    assert c_ver.exit_code == 1
    assert _snapshot_tree(tmp_path) == before

    # v1-only uninitialized DB (has closing_forecast_ledger, lacks v2 prospective_experiments)
    v1_db = tmp_path / "v1_only.sqlite"
    with closing(sqlite3.connect(v1_db)) as conn:
        FL._ensure_v1_table(conn)
    v1_before = v1_db.read_bytes()
    v1_disp = GOV.record_governance_disposition(
        v1_db, experiment_id="EXP_V1", disposition="blocked_pending_evidence", reviewer="ops",
    )
    assert v1_disp["status"] == "unavailable" and v1_disp["recorded"] is False
    assert "uninitialized_research_ledger" in v1_disp["reason_codes"]
    assert v1_db.read_bytes() == v1_before


def test_empty_cohort_review_and_missing_baseline_history_explicit(tmp_path: Path) -> None:
    """Empty cohort produces insufficient_evidence with no promotion; missing baseline history stays unavailable."""
    db_empty = tmp_path / "empty_cohort" / "research_ledger.sqlite"
    led = FL.ProspectiveLedgerStore(db_empty)
    OC.OutcomeStore(db_empty)
    _register_experiment(led, experiment_id="EXP_EMPTY_08E", target_status="DRAFT")
    before = _snapshot_tree(db_empty.parent)

    rev_empty = GOV.build_checkpoint_review(db_empty, experiment_id="EXP_EMPTY_08E")
    PG.validate_checkpoint_review_contract(rev_empty)
    assert rev_empty["exists"] is True
    assert rev_empty["integrity_verified"] is True
    assert rev_empty["review_state"] == "insufficient_evidence"
    assert rev_empty["promotion_decision"] == "none"
    assert rev_empty["evidence_sufficient_for_performance_claims"] is False
    assert "cannot support model-performance claims" in rev_empty["cohort_claim_statement"]
    assert "empty_cohort" in rev_empty["missing_evidence"]
    assert "no_completed_evaluation_pairs" in rev_empty["missing_evidence"]
    assert rev_empty["source_hashes"][0]["bundle_sha256"] == "a" * 64
    assert rev_empty["source_hashes"][0]["source_fingerprint"] == "synth-src-08e"
    assert _snapshot_tree(db_empty.parent) == before

    # CLI exit 0 normally, exit 2 under --strict
    c_norm = runner.invoke(
        app, ["research", "monitor", "review", "--db", str(db_empty), "--experiment-id", "EXP_EMPTY_08E", "--json"]
    )
    assert c_norm.exit_code == 0, c_norm.output
    c_strict = runner.invoke(
        app, ["research", "monitor", "review", "--db", str(db_empty), "--experiment-id", "EXP_EMPTY_08E", "--strict", "--json"]
    )
    assert c_strict.exit_code == 2

    # Populated cohort WITHOUT matching baseline history -> comparator explicitly unavailable, never inferred!
    db_nobh = tmp_path / "no_bh" / "research_ledger.sqlite"
    _populate_cohort(db_nobh, experiment_id="EXP_NO_BH", n_ipos=16, with_history=False)
    rev_nobh = GOV.build_checkpoint_review(db_nobh, experiment_id="EXP_NO_BH", include_historical_comparator=True)
    PG.validate_checkpoint_review_contract(rev_nobh)
    assert rev_nobh["review_state"] == "reviewable"
    assert rev_nobh["baseline_history_status"] == "unavailable_without_baseline_history"
    assert "missing_baseline_history_comparator" in rev_nobh["missing_evidence"]
    assert rev_nobh["promotion_decision"] == "none"


def test_deterministic_review_dispositions_idempotency_redaction_and_non_promotion(tmp_path: Path) -> None:
    """Test deterministic review, valid dispositions, idempotency/conflict, validation errors, redaction,
    non-activation/non-promotion, backup/restore, and tamper detection."""
    db = tmp_path / "priv" / "research_ledger.sqlite"
    ST.init_storage(config_dir=tmp_path / "priv")
    hist_df = _populate_cohort(db, experiment_id="EXP_GOV_OK", n_ipos=16, with_history=True)
    led = FL.ProspectiveLedgerStore(db)
    # Register an extra FROZEN experiment to verify dispositions never activate FROZEN experiments
    _register_experiment(led, experiment_id="EXP_STAY_FROZEN", target_status="FROZEN")

    # Configure a secret in isolated config.toml to verify redact_diagnostic strips configured secrets too
    config.CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
    config.CONFIG_FILE.write_text('[alerts]\nntfy_topic = "my_private_topic_xyz"\n', encoding="utf-8")

    # Snapshot production bundle checksum before governance operations
    prod_bundle_before = hashlib.sha256(Path("models/bundle.joblib").read_bytes()).hexdigest()

    # Deterministic checkpoint review
    rev_a = GOV.build_checkpoint_review(db, experiment_id="EXP_GOV_OK", history_df=hist_df)
    rev_b = GOV.build_checkpoint_review(db, experiment_id="EXP_GOV_OK", history_df=hist_df)
    PG.validate_checkpoint_review_contract(rev_a)
    assert rev_a["review_state"] == "reviewable"
    assert rev_a["baseline_history_status"] == "hash_verified_causal_history"
    assert "causal_baseline_history_hash_verified" in rev_a["available_evidence"]
    assert "below_protocol_operational_sample" in rev_a["missing_evidence"]
    assert rev_a["checkpoint_digest"] == rev_b["checkpoint_digest"]
    assert rev_a["promotion_decision"] == "none"

    # Dry-run preview does not mutate DB
    before_bytes = db.read_bytes()
    dry = GOV.record_governance_disposition(
        db,
        experiment_id="EXP_GOV_OK",
        disposition="accepted_for_continued_observation",
        reviewer="lead_reviewer",
        reason="Interim 16-IPO cohort looks coherent; continue shadow capture.",
        history_df=hist_df,
        dry_run=True,
    )
    assert dry["dry_run"] is True and dry["mutated"] is False and dry["recorded"] is False
    assert db.read_bytes() == before_bytes

    # Record disposition with untrusted secret + home path in notes
    raw_notes = (
        "Checked /home/alice/private/report.json and https://api.telegram.org/bot998877:SECRET_BOT/sendMessage "
        "with Bearer topsecret_bearer_token_99 and ?token=qsecret123 and my_private_topic_xyz"
    )
    rec1 = GOV.record_governance_disposition(
        db,
        experiment_id="EXP_GOV_OK",
        disposition="accepted_for_continued_observation",
        reviewer="lead_reviewer",
        reason="Continue observation under Task 08D monitoring.",
        notes=raw_notes,
        history_df=hist_df,
    )
    PG.validate_disposition_response_contract(rec1)
    assert rec1["recorded"] is True and rec1["idempotent_replay"] is False
    drec = rec1["disposition_record"]
    assert drec["disposition_seq"] == 1
    assert drec["promotion_decision"] == "none"
    blob_rec1 = json.dumps(rec1)
    for forbidden in ("/home/alice", "998877:SECRET_BOT", "topsecret_bearer_token_99", "qsecret123", "my_private_topic_xyz"):
        assert forbidden not in blob_rec1

    # Subsequent review shows latest_disposition!
    rev_after = GOV.build_checkpoint_review(db, experiment_id="EXP_GOV_OK", history_df=hist_df)
    assert rev_after["disposition_count"] == 1
    assert rev_after["latest_disposition"]["disposition_id"] == drec["disposition_id"]
    assert rev_after["latest_disposition"]["disposition"] == "accepted_for_continued_observation"

    # Repeated identical request -> idempotent replay (no duplicate row)
    rec1_replay = GOV.record_governance_disposition(
        db,
        experiment_id="EXP_GOV_OK",
        disposition="accepted_for_continued_observation",
        reviewer="lead_reviewer",
        reason="Continue observation under Task 08D monitoring.",
        notes=raw_notes,
        history_df=hist_df,
    )
    assert rec1_replay["recorded"] is False and rec1_replay["idempotent_replay"] is True
    assert rec1_replay["disposition_record"]["disposition_id"] == drec["disposition_id"]
    assert GOV.list_dispositions_readonly(db, experiment_id="EXP_GOV_OK")["count"] == 1

    # Explicit idempotency key conflict rejected
    rec_explicit = GOV.record_governance_disposition(
        db,
        experiment_id="EXP_GOV_OK",
        disposition="blocked_pending_evidence",
        reviewer="lead_reviewer",
        reason="Waiting for 50 samples",
        history_df=hist_df,
        idempotency_key="manual-key-1",
    )
    assert rec_explicit["recorded"] is True and rec_explicit["disposition_record"]["disposition_seq"] == 2
    with pytest.raises(PG.GovernanceIdempotencyConflictError):
        GOV.record_governance_disposition(
            db,
            experiment_id="EXP_GOV_OK",
            disposition="rejected",
            reviewer="lead_reviewer",
            reason="Changed my mind on same key",
            history_df=hist_df,
            idempotency_key="manual-key-1",
        )

    # Dispositions on FROZEN experiment never activate it; invalid/missing-reason rejected via CLI
    r_bad_disp = runner.invoke(
        app,
        [
            "research", "monitor", "disposition", "record",
            "--db", str(db), "--experiment-id", "EXP_STAY_FROZEN",
            "--disposition", "promote_to_production", "--reviewer", "ops", "--json",
        ],
    )
    assert r_bad_disp.exit_code == 1

    for req_disp in ("rejected", "override_for_continued_observation"):
        r_no_rsn = runner.invoke(
            app,
            [
                "research", "monitor", "disposition", "record",
                "--db", str(db), "--experiment-id", "EXP_STAY_FROZEN",
                "--disposition", req_disp, "--reviewer", "ops", "--json",
            ],
        )
        assert r_no_rsn.exit_code == 1

    r_frozen_ok = runner.invoke(
        app,
        [
            "research", "monitor", "disposition", "record",
            "--db", str(db), "--experiment-id", "EXP_STAY_FROZEN",
            "--disposition", "rejected", "--reviewer", "ops",
            "--reason", "Experiment remains unactivated and rejected for promotion.",
            "--json",
        ],
    )
    assert r_frozen_ok.exit_code == 0, r_frozen_ok.output
    assert led.get_experiment("EXP_STAY_FROZEN").status == "FROZEN"
    assert led.get_experiment("EXP_GOV_OK").status == "ACTIVE"
    assert hashlib.sha256(Path("models/bundle.joblib").read_bytes()).hexdigest() == prod_bundle_before

    # CLI list & review --out 0600 export
    out_rev = tmp_path / "exports" / "review.json"
    c_rev_out = runner.invoke(
        app,
        ["research", "monitor", "review", "--db", str(db), "--experiment-id", "EXP_GOV_OK", "--out", str(out_rev), "--json"],
    )
    assert c_rev_out.exit_code == 0, c_rev_out.output
    assert out_rev.stat().st_mode & 0o777 == 0o600
    c_list = runner.invoke(
        app, ["research", "monitor", "disposition", "list", "--db", str(db), "--experiment-id", "EXP_GOV_OK", "--json"]
    )
    assert c_list.exit_code == 0, c_list.output
    assert _strict_json_loads(c_list.output)["count"] == 2

    # Backup & isolated restore includes governance tables and verifies cleanly
    bak = BK.create_private_backup(config_dir=tmp_path / "priv")
    assert bak["databases"]["research_db"]["counts"]["governance_dispositions"] == 3
    assert bak["databases"]["research_db"]["counts"]["governance_audit"] == 3
    rst = BK.verify_backup_restore(
        config_dir=tmp_path / "priv",
        backup_bundle=(tmp_path / "priv" / "backups" / bak["bundle_name"]),
    )
    assert rst["verified"] is True

    # Tampering with governance_dispositions is caught by verify_monitoring_integrity & disposition list
    tampered = tmp_path / "tampered_gov.sqlite"
    tampered.write_bytes(db.read_bytes())
    with closing(sqlite3.connect(tampered)) as conn:
        conn.execute(f"DROP TRIGGER IF EXISTS {GOV.GOVERNANCE_DISPOSITIONS_TABLE}_no_update")
        conn.execute(f"UPDATE {GOV.GOVERNANCE_DISPOSITIONS_TABLE} SET disposition = 'rejected' WHERE disposition_seq = 1")
        conn.commit()
    ver_t = MON.verify_monitoring_integrity(tampered)
    assert ver_t["verified"] is False
    assert ver_t.get("governance_checksums_ok") is False
    assert runner.invoke(app, ["research", "monitor", "review", "--db", str(tampered), "--json"]).exit_code == 1
    assert runner.invoke(app, ["research", "monitor", "disposition", "list", "--db", str(tampered), "--json"]).exit_code == 1

    # Plain CLI mode works cleanly on valid DB
    assert runner.invoke(app, ["research", "monitor", "review", "--db", str(db), "--plain"]).exit_code == 0
    assert runner.invoke(app, ["research", "monitor", "disposition", "list", "--db", str(db), "--plain"]).exit_code == 0

    # Contract validators reject violated promotion/activation invariants
    bad_rev = dict(rev_after)
    bad_rev["promotion_decision"] = "promoted"
    with pytest.raises(PG.ContractValidationError):
        PG.validate_checkpoint_review_contract(bad_rev)

    bad_disp = dict(rec1)
    bad_disp["governance"] = {"promotion_decision": "promoted", "experiment_activation_performed": True}
    with pytest.raises(PG.ContractValidationError):
        PG.validate_disposition_response_contract(bad_disp)

