"""Task 08E — Pure checkpoint review builder, governance disposition rules, and contract validators.

Stays strictly free of database, network, live-state, or alert dependencies so `ipo_radar.model` remains pure.
Never activates experiments, alters forecasts or outcomes, or promotes model weights.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from typing import Any

from ipo_radar.model import prospective_metrics as PM

GOVERNANCE_CONTRACT_VERSION = "08e-prospective-governance-v1"

GOVERNANCE_DISPOSITIONS: tuple[str, ...] = (
    "accepted_for_continued_observation",
    "blocked_pending_evidence",
    "rejected",
    "override_for_continued_observation",
)

REASON_REQUIRED_DISPOSITIONS: frozenset[str] = frozenset({
    "rejected",
    "override_for_continued_observation",
})

REVIEW_STATES: tuple[str, ...] = (
    "unavailable",
    "insufficient_evidence",
    "reviewable",
)

MIN_REASON_LENGTH = 3


class GovernanceError(RuntimeError):
    """Base error for prospective governance and checkpoint review."""


class GovernanceValidationError(GovernanceError):
    """Raised on invalid disposition, missing required reason, or missing reviewer identity."""


class GovernanceIdempotencyConflictError(GovernanceError):
    """Raised when an explicit idempotency key is reused with different disposition details."""


class ContractValidationError(GovernanceError):
    """Raised when a serialized checkpoint review or disposition payload violates its contract."""


def validate_disposition_input(
    disposition: str,
    *,
    reviewer: str,
    reason: str = "",
    notes: str = "",
) -> tuple[str, str, str, str]:
    """Validate governance disposition type, reviewer identity, and mandatory reason rules."""
    disp = str(disposition or "").strip()
    if disp not in GOVERNANCE_DISPOSITIONS:
        raise GovernanceValidationError(
            f"invalid governance disposition {disposition!r}; allowed={list(GOVERNANCE_DISPOSITIONS)}"
        )
    rev = str(reviewer or "").strip()
    if not rev:
        raise GovernanceValidationError("governance disposition requires a non-empty reviewer identity")
    rsn = str(reason or "").strip()
    if disp in REASON_REQUIRED_DISPOSITIONS and len(rsn) < MIN_REASON_LENGTH:
        raise GovernanceValidationError(
            f"governance disposition {disp!r} requires a documented reason (at least {MIN_REASON_LENGTH} characters)"
        )
    nts = str(notes or "").strip()
    return disp, rev, rsn, nts


def _compute_checkpoint_digest(payload: Mapping[str, Any]) -> str:
    """Compute deterministic SHA-256 over analytical checkpoint review fields."""
    canonical = {
        "contract_version": payload["contract_version"],
        "report_version": payload["report_version"],
        "as_of_utc": payload["as_of_utc"],
        "as_of_mode": payload["as_of_mode"],
        "outcome_revision_mode": payload["outcome_revision_mode"],
        "exists": payload["exists"],
        "integrity_verified": payload["integrity_verified"],
        "report_status": payload["report_status"],
        "review_state": payload["review_state"],
        "evidence_sufficient_for_performance_claims": payload["evidence_sufficient_for_performance_claims"],
        "promotion_decision": payload["promotion_decision"],
        "filters": payload["filters"],
        "cohort_counts": payload["cohort_counts"],
        "baseline_history_status": payload["baseline_history_status"],
        "source_hashes": payload["source_hashes"],
        "available_evidence": payload["available_evidence"],
        "missing_evidence": payload["missing_evidence"],
        "experiments": payload["experiments"],
    }
    blob = json.dumps(canonical, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _summarize_experiment_evidence(er: Mapping[str, Any]) -> dict[str, Any]:
    """Build deterministic per-experiment checkpoint summary from a monitoring experiment entry."""
    ds = er["denominator_summary"]
    rs = er["reused_pre_listing_summary"]
    elig_w = int(ds["eligible_windows"])
    comp_pairs = int(ds["completed_evaluation_pairs"])
    cov_pct = ds.get("fallback_inclusive_coverage_pct")
    bh_status = str(er.get("baseline_history_status") or "empty")

    avail: list[str] = [
        "ledger_database_present",
        "ledger_and_outcome_integrity_verified",
        "experiment_registered",
    ]
    missing: list[str] = []

    if elig_w == 0:
        missing.append("empty_cohort")
    else:
        avail.append("non_empty_eligible_cohort")

    if cov_pct is None:
        missing.append("prediction_coverage_unavailable")
    elif float(cov_pct) >= 90.0:
        avail.append("prediction_coverage_ge_90_pct")
    else:
        missing.append("prediction_coverage_below_90_pct")

    if comp_pairs == 0:
        missing.append("no_completed_evaluation_pairs")
    else:
        avail.append("completed_evaluation_pairs_present")

    if int(ds["pending_outcomes"]) > 0:
        missing.append("pending_outcomes_present")
    elif elig_w > 0:
        avail.append("no_pending_outcomes")

    if int(ds["quarantined_outcomes"]) > 0 or int(ds["unresolved_quarantine_records"]) > 0:
        missing.append("unresolved_quarantines_present")
    elif elig_w > 0:
        avail.append("no_unresolved_quarantines")

    non_reused_cells = [c for c in er.get("cells", []) if not c.get("is_reused_only")]
    prim_cells = [
        c for c in non_reused_cells
        if c["market_segment"] == er.get("primary_segment") and c["stage"] == er.get("primary_stage")
    ]
    eval_cells = prim_cells or non_reused_cells

    max_cell_n = max((int(c["denominator"]["completed_evaluation_pairs"]) for c in eval_cells), default=0)
    max_cell_weeks = max((int(c["protocol_look_progress"]["independent_listing_weeks"]) for c in eval_cells), default=0)
    any_desc = any(c["point_evaluation"]["fallback_inclusive"]["sufficient_for_descriptive"] for c in non_reused_cells)
    any_ci = any(c["point_evaluation"]["fallback_inclusive"]["sufficient_for_ci"] for c in non_reused_cells)
    any_op = any(c["protocol_look_progress"]["protocol_operational_sample_met"] for c in eval_cells)
    planned_reviews = [int(x) for x in er.get("planned_sample_reviews", (50, 82, 166))]
    conf_target = max(planned_reviews) if planned_reviews else 166
    any_conf = any(
        int(c["denominator"]["completed_evaluation_pairs"]) >= conf_target
        and int(c["protocol_look_progress"]["independent_listing_weeks"]) >= 70
        for c in eval_cells
    )

    if any_desc:
        avail.append("descriptive_sample_floor_met")
    else:
        missing.append("below_descriptive_sample_floor")

    if any_ci:
        avail.append("ci_sample_and_week_floor_met")
    else:
        if max_cell_n < PM.MIN_CI_ROWS:
            missing.append("below_ci_sample_floor")
        if max_cell_weeks < PM.MIN_CI_WEEKS:
            missing.append("below_ci_week_floor")

    min_proto_n = int(er.get("min_eligible_sample_size", PM.MIN_PROTOCOL_SAMPLE))
    if any_op:
        avail.append("protocol_operational_sample_met")
    else:
        if max_cell_n < min_proto_n:
            missing.append("below_protocol_operational_sample")
        if max_cell_weeks < PM.MIN_PROTOCOL_WEEKS:
            missing.append("below_protocol_week_floor")

    if any_conf:
        avail.append("confirmatory_horizon_met")
    else:
        missing.append("confirmatory_horizon_not_reached")

    if comp_pairs > 0:
        avail.append("point_baseline_comparator_available")
        if bh_status == "hash_verified_causal_history":
            avail.append("causal_baseline_history_hash_verified")
        elif bh_status == "partial_hash_verified_causal_history":
            missing.append("causal_baseline_history_partial")
        elif bh_status == "comparator_disabled":
            missing.append("baseline_history_comparator_disabled")
        else:
            missing.append("missing_baseline_history_comparator")
    else:
        missing.append("point_baseline_comparator_unavailable")

    exp_state = "reviewable" if any_desc else "insufficient_evidence"
    source_hashes = dict(er.get("source_hashes") or {})
    if not source_hashes:
        source_hashes = {
            "bundle_version": er.get("bundle_version"),
            "protocol_version": er.get("protocol_version"),
        }

    cells_summary = [
        {
            "market_segment": c["market_segment"],
            "stage": c["stage"],
            "is_reused_only": bool(c.get("is_reused_only")),
            "eligible_windows": 0 if c.get("is_reused_only") else int(c["denominator"]["eligible_windows"]),
            "completed_evaluation_pairs": 0 if c.get("is_reused_only") else int(c["denominator"]["completed_evaluation_pairs"]),
            "point_status": None if c.get("is_reused_only") else c["point_evaluation"]["fallback_inclusive"]["status"],
            "interval_status": None if c.get("is_reused_only") else c["interval_evaluation"]["status"],
            "probability_status": None if c.get("is_reused_only") else c["probability_evaluation"]["status"],
            "comparator_status": None if c.get("is_reused_only") else c["interval_evaluation"]["comparator_status"],
            "sample_maturity": None if c.get("is_reused_only") else c["protocol_look_progress"]["sample_maturity"],
        }
        for c in er.get("cells", [])
    ]

    return {
        "experiment_id": er["experiment_id"],
        "name": er["name"],
        "experiment_status": er["status"],
        "protocol_version": er["protocol_version"],
        "bundle_version": er["bundle_version"],
        "primary_segment": er["primary_segment"],
        "primary_stage": er["primary_stage"],
        "planned_review_date": er["planned_review_date"],
        "min_eligible_sample_size": min_proto_n,
        "source_hashes": source_hashes,
        "baseline_history_status": bh_status,
        "review_state": exp_state,
        "promotion_decision": "none",
        "eligible_windows": elig_w,
        "generated_forecasts": int(ds["generated_forecasts"]),
        "direct_model_forecasts": int(ds["direct_model_forecasts"]),
        "baseline_fallbacks": int(ds["baseline_fallbacks"]),
        "abstentions": int(ds["abstentions"]),
        "missed_windows": int(ds["missed_windows"]),
        "pending_outcomes": int(ds["pending_outcomes"]),
        "quarantined_outcomes": int(ds["quarantined_outcomes"]),
        "completed_evaluation_pairs": comp_pairs,
        "reused_pre_listing_records": int(rs["reused_pre_listing_records"]),
        "available_evidence": list(dict.fromkeys(avail)),
        "missing_evidence": list(dict.fromkeys(missing)),
        "cells_summary": cells_summary,
    }


def build_checkpoint_review_from_report(
    report: Mapping[str, Any],
    *,
    experiment_id: str | None = None,
) -> dict[str, Any]:
    """Deterministically transform a `build_monitoring_report` output into a checkpoint review."""
    filters = dict(report.get("filters") or {})
    eff_exp_id = experiment_id if experiment_id is not None else filters.get("experiment_id")
    as_of_utc = filters.get("as_of_utc")
    checkpoint_time = as_of_utc or report.get("generated_at_utc")
    exists = bool(report.get("exists"))
    integrity_ok = bool(report.get("integrity_verified"))
    exp_found = bool(report.get("experiment_found", True))
    ds = dict(report.get("overall_denominator_summary") or {})
    rs = dict(report.get("overall_reused_pre_listing_summary") or {})

    cohort_counts = {
        "experiments_count": len(report.get("experiments", [])),
        "eligible_windows": int(ds.get("eligible_windows", 0)),
        "generated_forecasts": int(ds.get("generated_forecasts", 0)),
        "direct_model_forecasts": int(ds.get("direct_model_forecasts", 0)),
        "baseline_fallbacks": int(ds.get("baseline_fallbacks", 0)),
        "abstentions": int(ds.get("abstentions", 0)),
        "missed_windows": int(ds.get("missed_windows", 0)),
        "pending_outcomes": int(ds.get("pending_outcomes", 0)),
        "quarantined_outcomes": int(ds.get("quarantined_outcomes", 0)),
        "completed_evaluation_pairs": int(ds.get("completed_evaluation_pairs", 0)),
        "reused_pre_listing_records": int(rs.get("reused_pre_listing_records", 0)),
    }

    bh_status = str(report.get("baseline_history_status") or "empty")

    if not exists or not integrity_ok or (eff_exp_id is not None and not exp_found):
        avail: list[str] = []
        missing: list[str] = []
        if not exists:
            missing.append("missing_research_ledger")
        else:
            avail.append("ledger_database_present")
            if not integrity_ok:
                missing.append("integrity_verification_failed")
            else:
                avail.append("ledger_and_outcome_integrity_verified")
            if eff_exp_id is not None and not exp_found:
                missing.append("experiment_not_found")
        missing.append("no_completed_evaluation_pairs")
        out: dict[str, Any] = {
            "contract_version": GOVERNANCE_CONTRACT_VERSION,
            "report_version": str(report.get("report_version") or ""),
            "generated_at_utc": report.get("generated_at_utc"),
            "checkpoint_time_utc": checkpoint_time,
            "as_of_utc": as_of_utc,
            "as_of_mode": str(filters.get("as_of_mode") or "unbounded_current"),
            "outcome_revision_mode": str(filters.get("outcome_revision_mode") or "latest"),
            "exists": exists,
            "integrity_verified": integrity_ok,
            "experiment_found": False if (not exists or (eff_exp_id is not None and not exp_found)) else True,
            "report_status": str(report.get("status") or "unavailable"),
            "review_state": "unavailable",
            "evidence_sufficient_for_performance_claims": False,
            "promotion_decision": "none",
            "cohort_claim_statement": (
                "Monitoring storage or target experiment is unavailable; no cohort evaluation or performance claims can be made."
            ),
            "filters": filters,
            "cohort_counts": cohort_counts,
            "baseline_history_status": bh_status,
            "source_hashes": [],
            "available_evidence": avail,
            "missing_evidence": missing,
            "errors": list(report.get("errors") or []),
            "experiments": [],
            "governance": {
                "governance_only": True,
                "promotion_decision": "none",
                "experiment_activation_performed": False,
                "model_weights_modified": False,
                "live_collection_performed": False,
                "network_calls": 0,
                "read_only": True,
            },
        }
        out["checkpoint_digest"] = _compute_checkpoint_digest(out)
        return PM.sanitize_json_numbers(out)

    exp_reviews = [_summarize_experiment_evidence(er) for er in report.get("experiments", [])]
    if not exp_reviews:
        overall_avail = ["ledger_database_present", "ledger_and_outcome_integrity_verified"]
        overall_missing = ["no_registered_experiments", "empty_cohort", "no_completed_evaluation_pairs"]
        review_state = "insufficient_evidence"
    else:
        overall_avail = list(dict.fromkeys(code for er in exp_reviews for code in er["available_evidence"]))
        overall_missing = list(dict.fromkeys(code for er in exp_reviews for code in er["missing_evidence"]))
        review_state = "reviewable" if any(er["review_state"] == "reviewable" for er in exp_reviews) else "insufficient_evidence"

    source_hashes = [
        {
            "experiment_id": er["experiment_id"],
            **er["source_hashes"],
        }
        for er in exp_reviews
    ]

    all_conf_met = bool(exp_reviews) and all("confirmatory_horizon_met" in er["available_evidence"] for er in exp_reviews)
    if review_state == "insufficient_evidence":
        claim_stmt = "Empty or incomplete cohort cannot support model-performance claims or production promotion."
    elif all_conf_met:
        claim_stmt = "Confirmatory sample horizon reached in monitoring; formal release promotion remains outside Task 08E governance."
    else:
        claim_stmt = "Descriptive prospective evidence is reviewable for checkpoint governance; incomplete confirmatory horizons cannot support model-performance claims or production promotion."

    out = {
        "contract_version": GOVERNANCE_CONTRACT_VERSION,
        "report_version": str(report.get("report_version") or ""),
        "generated_at_utc": report.get("generated_at_utc"),
        "checkpoint_time_utc": checkpoint_time,
        "as_of_utc": as_of_utc,
        "as_of_mode": str(filters.get("as_of_mode") or "unbounded_current"),
        "outcome_revision_mode": str(filters.get("outcome_revision_mode") or "latest"),
        "exists": True,
        "integrity_verified": True,
        "experiment_found": exp_found,
        "report_status": str(report.get("status") or ""),
        "review_state": review_state,
        "evidence_sufficient_for_performance_claims": False,
        "promotion_decision": "none",
        "cohort_claim_statement": claim_stmt,
        "filters": filters,
        "cohort_counts": cohort_counts,
        "baseline_history_status": bh_status,
        "source_hashes": source_hashes,
        "available_evidence": overall_avail,
        "missing_evidence": overall_missing,
        "errors": list(report.get("errors") or []),
        "experiments": exp_reviews,
        "governance": {
            "governance_only": True,
            "promotion_decision": "none",
            "experiment_activation_performed": False,
            "model_weights_modified": False,
            "live_collection_performed": False,
            "network_calls": 0,
            "read_only": True,
        },
    }
    out["checkpoint_digest"] = _compute_checkpoint_digest(out)
    return PM.sanitize_json_numbers(out)


def validate_checkpoint_review_contract(payload: Mapping[str, Any]) -> None:
    """Validate emitted Task 08E checkpoint review JSON contract and safety invariants."""
    required_keys = (
        "contract_version",
        "report_version",
        "checkpoint_time_utc",
        "as_of_mode",
        "outcome_revision_mode",
        "exists",
        "integrity_verified",
        "report_status",
        "review_state",
        "evidence_sufficient_for_performance_claims",
        "promotion_decision",
        "cohort_claim_statement",
        "filters",
        "cohort_counts",
        "baseline_history_status",
        "source_hashes",
        "available_evidence",
        "missing_evidence",
        "experiments",
        "governance",
        "checkpoint_digest",
    )
    missing = [k for k in required_keys if k not in payload]
    if missing:
        raise ContractValidationError(f"checkpoint review missing required keys: {missing}")
    if payload["contract_version"] != GOVERNANCE_CONTRACT_VERSION:
        raise ContractValidationError(f"unexpected contract_version: {payload['contract_version']!r}")
    if payload["review_state"] not in REVIEW_STATES:
        raise ContractValidationError(f"invalid review_state: {payload['review_state']!r}")
    if payload["promotion_decision"] != "none":
        raise ContractValidationError("checkpoint review must never set a model promotion decision")
    if payload["evidence_sufficient_for_performance_claims"] is not False:
        raise ContractValidationError("Task 08E governance review cannot declare performance claims sufficient")
    gov = payload["governance"]
    if gov.get("promotion_decision") != "none" or gov.get("experiment_activation_performed") is not False:
        raise ContractValidationError("governance safety invariants violated")
    if payload["review_state"] in ("unavailable", "insufficient_evidence") and not payload["missing_evidence"]:
        raise ContractValidationError("unavailable or insufficient_evidence review must report missing_evidence codes")


def validate_disposition_response_contract(payload: Mapping[str, Any]) -> None:
    """Validate emitted Task 08E governance disposition response contract."""
    required_keys = (
        "contract_version",
        "status",
        "exists",
        "recorded",
        "idempotent_replay",
        "governance",
    )
    missing = [k for k in required_keys if k not in payload]
    if missing:
        raise ContractValidationError(f"disposition response missing required keys: {missing}")
    if payload["contract_version"] != GOVERNANCE_CONTRACT_VERSION:
        raise ContractValidationError(f"unexpected contract_version: {payload['contract_version']!r}")
    gov = payload["governance"]
    if gov.get("promotion_decision") != "none" or gov.get("experiment_activation_performed") is not False:
        raise ContractValidationError("disposition response violated non-promotion/non-activation invariant")
    rec = payload.get("disposition_record")
    if rec is not None:
        if rec.get("disposition") not in GOVERNANCE_DISPOSITIONS:
            raise ContractValidationError(f"invalid disposition in record: {rec.get('disposition')!r}")
        if rec.get("promotion_decision") != "none":
            raise ContractValidationError("disposition record promotion_decision must be 'none'")
