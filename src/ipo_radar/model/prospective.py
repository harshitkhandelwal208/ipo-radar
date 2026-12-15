"""Task 08A — Pure offline prospective experiment protocol, lifecycle, power analysis, and temporal integrity rules.

This module intentionally stays free of database, network, or alert dependencies so `ipo_radar.model` remains pure.
SQLite persistence and append-only event storage are isolated cleanly outside the model package.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta, timezone
from typing import Any

from ipo_radar.model import (
    calibration_07d as K7,
    candidates_07d as C7,
    cutoffs,
    feature_groups as FG,
    features as F,
    registry,
    research_bundle_07d as RB7,
)

PROTOCOL_VERSION_08A = "08a-prospective-protocol-v1"
BASELINE_POLICY_VERSION = "causal-b1-b2-lt-cutoff-v2"
FALLBACK_POLICY_VERSION = "07d.1-independent-fallback-v1"

EXPERIMENT_STATUSES: tuple[str, ...] = (
    "DRAFT",
    "FROZEN",
    "ACTIVE",
    "PAUSED",
    "COMPLETED",
    "INVALIDATED",
    "ARCHIVED",
)

ALLOWED_STATUS_TRANSITIONS: dict[str, frozenset[str]] = {
    "DRAFT": frozenset({"FROZEN", "INVALIDATED", "ARCHIVED"}),
    "FROZEN": frozenset({"ACTIVE", "PAUSED", "INVALIDATED", "ARCHIVED"}),
    "ACTIVE": frozenset({"PAUSED", "COMPLETED", "INVALIDATED"}),
    "PAUSED": frozenset({"ACTIVE", "COMPLETED", "INVALIDATED", "ARCHIVED"}),
    "COMPLETED": frozenset({"ARCHIVED", "INVALIDATED"}),
    "INVALIDATED": frozenset({"ARCHIVED"}),
    "ARCHIVED": frozenset(),
}

ELIGIBILITY_STATES: tuple[str, ...] = (
    "forecast_generated",
    "historical_baseline_fallback",
    "model_abstained",
    "missing_schedule",
    "missing_subscription_data",
    "source_outage",
    "stale_input",
    "incompatible_bundle",
    "missed_prediction_window",
    "invalid_data",
    "unsupported_segment",
    "ineligible_historical_observation",
)

TIMING_TOLERANCES: dict[str, float] = {
    "early_creation_tolerance_seconds": 1800.0,   # max 30m before scheduled stage cutoff
    "late_creation_tolerance_seconds": 3600.0,    # max 60m after scheduled stage cutoff (never >= outcome_available_utc)
    "commit_clock_skew_seconds": 5.0,             # committed_at >= created_at (small skew grace if needed, strict default 0.0)
}


class ExperimentError(RuntimeError):
    """Base error for prospective experiment registry and temporal validation failures."""


class ExperimentFrozenError(ExperimentError):
    """Raised when attempting to mutate immutable protocol fields on a FROZEN/ACTIVE/beyond experiment."""


class InvalidTransitionError(ExperimentError):
    """Raised on an illegal experiment lifecycle state transition."""


class ExperimentNotActiveError(ExperimentError):
    """Raised when attempting genuine prospective forecast insertion on a non-ACTIVE or pre-activation experiment."""


class ProtocolMismatchError(ExperimentError):
    """Raised when bundle, feature schema, baseline, or calibration config disagrees with the frozen protocol."""


def validate_status_transition(current_status: str, target_status: str) -> None:
    """Enforce allowed experiment state transitions (`DRAFT` -> `FROZEN` -> `ACTIVE` -> ...)."""
    if current_status not in EXPERIMENT_STATUSES:
        raise InvalidTransitionError(f"unknown current status {current_status!r}")
    if target_status not in EXPERIMENT_STATUSES:
        raise InvalidTransitionError(f"unknown target status {target_status!r}")
    allowed = ALLOWED_STATUS_TRANSITIONS[current_status]
    if target_status not in allowed:
        raise InvalidTransitionError(
            f"illegal experiment status transition {current_status!r} -> {target_status!r}; allowed={sorted(allowed)}"
        )


def compute_feature_registry_hash() -> str:
    """Deterministic SHA-256 over the full feature registry definition and stage raw schema."""
    specs = {
        k: {
            "family": v.family,
            "group": v.importance_group,
            "dtype": v.dtype,
            "earliest": v.earliest_availability,
            "permitted": list(v.permitted_stages),
            "missing_policy": v.missing_policy,
            "status": v.status,
        }
        for k, v in sorted(registry.FEATURE_REGISTRY.items())
    }
    payload = {
        "feature_schema_version": registry.FEATURE_SCHEMA_VERSION,
        "stage_raw": {k: list(v) for k, v in sorted(F.STAGE_RAW.items())},
        "specs": specs,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()[:24]


def compute_ordered_feature_schema_hash(ordered_features_by_stage: Mapping[str, Sequence[str]]) -> str:
    """Deterministic SHA-256 over exact stage-ordered model feature lists."""
    payload = {str(k): list(v) for k, v in sorted(ordered_features_by_stage.items())}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()[:24]


def compute_preprocessing_config_hash() -> str:
    """Deterministic SHA-256 over feature groups, live-excluded columns, and preprocessing transforms."""
    payload = {
        "feature_group_schema_version": FG.FEATURE_GROUP_SCHEMA_VERSION,
        "live_excluded": sorted(FG.LIVE_EXCLUDED_FEATURES.keys()),
        "categoricals": list(F.CATEGORICAL),
        "sector_top_n": F.SECTOR_TOP_N,
        "target_open": F.TARGET_OPEN,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()[:24]


def compute_calibration_config_hash(decision_policy: Mapping[str, Any] | None = None) -> str:
    """Deterministic SHA-256 over CQR conformal and probability calibration settings."""
    payload = {
        "nominal_alpha": K7.NOMINAL_ALPHA,
        "rolling_cal_window": K7.ROLLING_CAL_WINDOW,
        "min_cal_resid": K7.MIN_CAL_RESID,
        "min_clf_cal_points": K7.MIN_CLF_CAL_POINTS,
        "ece_bins": K7.ECE_BINS,
        "decision_policy_summary": {
            seg: {
                st: {
                    "point_status": pol.get("point_status"),
                    "interval_status": pol.get("interval_status"),
                    "interval_method": pol.get("interval_method"),
                    "probability_status": pol.get("probability_status"),
                    "probability_calibration": pol.get("probability_calibration"),
                }
                for st, pol in sorted((st_map or {}).items())
            }
            for seg, st_map in sorted((decision_policy or {}).items())
        },
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()[:24]


def compute_prospective_power_analysis() -> dict[str, Any]:
    """Development-based statistical power and sample-size estimates accounting for listing-week clustering.

    Uses Task 07D 5-seed OOF paired MAE difference statistics (2022–2026* India strict PIT evaluation).
    Demonstrates explicitly that `n=50` does NOT automatically achieve 80% statistical power.
    """
    z_sum_sq = (1.959963984540054 + 0.8416212335729143) ** 2  # ~7.8489 for alpha=0.05 (two-sided), power=0.80

    # Empirical Task 07D development cohort figures (measured across 2022-2026* strict PIT folds)
    specs = {
        "IN_MAIN_close_lgbm_vs_b1": {
            "dev_n_ipos": 341,
            "dev_n_weeks": 144,
            "avg_ipos_per_week": 2.37,
            "dev_ref_mae_pp": 20.41,
            "dev_ml_mae_pp": 15.89,
            "dev_obs_diff_pp": -4.52,
            "dev_sd_obs_pp": 14.62,
            "dev_sd_week_mean_pp": 13.44,
            "historical_annual_listings_2024_2025": [134, 154],
        },
        "IN_SME_close_catboost_vs_b2": {
            "dev_n_ipos": 386,
            "dev_n_weeks": 131,
            "avg_ipos_per_week": 2.95,
            "dev_ref_mae_pp": 38.35,
            "dev_ml_mae_pp": 32.84,
            "dev_obs_diff_pp": -5.52,
            "dev_sd_obs_pp": 26.32,
            "dev_sd_week_mean_pp": 17.34,
            "historical_annual_listings_2024_2025": [250, 270],
        },
    }

    out: dict[str, Any] = {}
    for key, s in specs.items():
        tgt_5pct = 0.05 * s["dev_ref_mae_pp"]
        obs_eff = abs(s["dev_obs_diff_pp"])
        n_5pct_naive = math.ceil(z_sum_sq * (s["dev_sd_obs_pp"] ** 2) / (tgt_5pct ** 2))
        wks_5pct = math.ceil(z_sum_sq * (s["dev_sd_week_mean_pp"] ** 2) / (tgt_5pct ** 2))
        n_obs_naive = math.ceil(z_sum_sq * (s["dev_sd_obs_pp"] ** 2) / (obs_eff ** 2))
        wks_obs = math.ceil(z_sum_sq * (s["dev_sd_week_mean_pp"] ** 2) / (obs_eff ** 2))
        ipos_clustered_obs = math.ceil(wks_obs * s["avg_ipos_per_week"])
        # Approximate power of n=50 unclustered IPOs at observed effect size: Phi(|d|*sqrt(50)/sd - 1.96)
        se_50 = s["dev_sd_obs_pp"] / math.sqrt(50.0)
        z_50 = obs_eff / se_50 - 1.959963984540054
        power_at_50 = 0.5 * (1.0 + math.erf(z_50 / math.sqrt(2.0)))

        out[key] = {
            **s,
            "min_5pct_rel_diff_pp": round(-tgt_5pct, 3),
            "power_at_n50_obs_effect": round(power_at_50, 3),
            "required_n_naive_at_obs_effect_80pct": n_obs_naive,
            "required_weeks_clustered_at_obs_effect_80pct": wks_obs,
            "required_ipos_clustered_at_obs_effect_80pct": ipos_clustered_obs,
            "required_n_naive_at_5pct_floor_80pct": n_5pct_naive,
            "required_weeks_clustered_at_5pct_floor_80pct": wks_5pct,
            "sufficient_power_at_50": False,
        }
    return out


DEFAULT_ACCEPTANCE_CRITERIA: dict[str, Any] = {
    "min_eligible_sample_size": 50,
    "recommended_confirmatory_ipos_in_main": 166,
    "recommended_confirmatory_weeks_in_main": 70,
    "min_independent_weeks": 20,
    "min_prediction_coverage_pct": 90.0,
    "min_relative_mae_improvement_pct": 5.0,
    "paired_95_ci_upper_bound_lt": 0.0,
    "interval_nominal_coverage_pct": 80.0,
    "interval_target_band_pct": [75.0, 85.0],
    "interval_require_beat_historical_score": True,
    "probability_require_beat_causal_prevalence_brier": True,
    "probability_min_roc_auc": 0.60,
    "require_zero_unresolved_leakage": True,
    "require_zero_critical_integrity_failures": True,
    "prevent_repeated_peeking_fixed_boundaries": True,
}

DEFAULT_SECONDARY_HYPOTHESES: tuple[dict[str, Any], ...] = (
    {
        "id": "H_SEC_SME_CLOSE",
        "segment": "IN_SME",
        "stage": "close",
        "candidate": "CatBoost (5-seed, untuned) + dynamic causal B2 missing-subscription fallback",
        "comparator": "Causal B2 rolling-10 median",
        "metric": "fallback_inclusive_mae_and_direct_ml_mae",
        "notes": "Evaluate both direct ML coverage and fallback-inclusive MAE; monitor recent sparse-subscription shift.",
    },
    {
        "id": "H_SEC_SME_EARLY",
        "segment": "IN_SME",
        "stage": "day1/day2",
        "candidate": "CatBoost (5-seed, untuned) + dynamic causal B2 fallback",
        "comparator": "Causal B2 rolling-10 median",
        "metric": "mae_and_directional_accuracy",
        "notes": "Exploratory intraday SME demand tracking subject to 90% eligibility coverage check.",
    },
    {
        "id": "H_SEC_INTERVALS",
        "segment": "IN_MAIN & IN_SME",
        "stage": "qualified CQR stages (IN_MAIN day1/day2/close; IN_SME pre_open/day1/day2/close)",
        "candidate": "Rolling-50 CQR (anchored on quantile q50)",
        "comparator": "Causal historical empirical [q10, q90]",
        "metric": "empirical_coverage_75_85_width_and_winkler_interval_score",
        "notes": "Qualified independently of point baseline fallback; monitor IN_SME sub-present vs sub-missing coverage.",
    },
    {
        "id": "H_SEC_PROBABILITY",
        "segment": "IN_MAIN",
        "stage": "close",
        "candidate": "LGBMClassifier (uncalibrated, AUC >= 0.60)",
        "comparator": "Causal historical positive-listing prevalence",
        "metric": "brier_score_log_loss_ece_and_roc_auc",
        "notes": "Evaluated independently; all other cells remain on historical_prevalence_only.",
    },
)


@dataclass(frozen=True)
class ProspectiveExperiment:
    """Pre-registered prospective validation experiment specification with immutable protocol checksum."""

    experiment_id: str
    name: str
    protocol_version: str
    bundle_version: str
    bundle_sha256: str
    dataset_sha256: str
    feature_schema_version: str
    feature_registry_hash: str
    preprocessing_config_hash: str
    calibration_config_hash: str
    ordered_feature_schema_hash: str
    baseline_policy_version: str
    fallback_policy_version: str
    source_fingerprint: str
    created_at_utc: str
    activated_at_utc: str | None
    planned_review_date: str
    planned_sample_reviews: tuple[int, ...]
    min_eligible_sample_size: int
    primary_segment: str
    primary_stage: str
    secondary_hypotheses: tuple[dict[str, Any], ...]
    acceptance_criteria: dict[str, Any]
    power_analysis: dict[str, Any]
    status: str = "DRAFT"
    protocol_checksum: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _protocol_immutable_payload(exp: Mapping[str, Any]) -> dict[str, Any]:
    """Canonical payload covering ONLY immutable protocol attributes (excludes operational status/activation)."""
    return {
        "experiment_id": str(exp["experiment_id"]),
        "name": str(exp["name"]),
        "protocol_version": str(exp["protocol_version"]),
        "bundle_version": str(exp["bundle_version"]),
        "bundle_sha256": str(exp["bundle_sha256"]),
        "dataset_sha256": str(exp["dataset_sha256"]),
        "feature_schema_version": str(exp["feature_schema_version"]),
        "feature_registry_hash": str(exp["feature_registry_hash"]),
        "preprocessing_config_hash": str(exp["preprocessing_config_hash"]),
        "calibration_config_hash": str(exp["calibration_config_hash"]),
        "ordered_feature_schema_hash": str(exp["ordered_feature_schema_hash"]),
        "baseline_policy_version": str(exp["baseline_policy_version"]),
        "fallback_policy_version": str(exp["fallback_policy_version"]),
        "source_fingerprint": str(exp["source_fingerprint"]),
        "created_at_utc": str(exp["created_at_utc"]),
        "planned_review_date": str(exp["planned_review_date"]),
        "planned_sample_reviews": [int(x) for x in exp["planned_sample_reviews"]],
        "min_eligible_sample_size": int(exp["min_eligible_sample_size"]),
        "primary_segment": str(exp["primary_segment"]),
        "primary_stage": str(exp["primary_stage"]),
        "secondary_hypotheses": list(exp["secondary_hypotheses"]),
        "acceptance_criteria": dict(exp["acceptance_criteria"]),
        "power_analysis": dict(exp["power_analysis"]),
    }


def compute_protocol_checksum(exp: ProspectiveExperiment | Mapping[str, Any]) -> str:
    raw = asdict(exp) if isinstance(exp, ProspectiveExperiment) else dict(exp)
    payload = _protocol_immutable_payload(raw)
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def verify_experiment_integrity(exp: ProspectiveExperiment | Mapping[str, Any]) -> ProspectiveExperiment:
    """Validate status, protocol schema, and SHA-256 protocol checksum."""
    raw = asdict(exp) if isinstance(exp, ProspectiveExperiment) else dict(exp)
    status = str(raw.get("status") or "")
    if status not in EXPERIMENT_STATUSES:
        raise ExperimentError(f"invalid experiment status {status!r}")
    if int(raw.get("min_eligible_sample_size", 0)) < 50:
        raise ExperimentError("min_eligible_sample_size must be at least 50")
    payload = _protocol_immutable_payload(raw)
    expected = compute_protocol_checksum(payload)
    got = str(raw.get("protocol_checksum") or "")
    if not got or not hmac.compare_digest(expected, got):
        raise ExperimentError("corrupt or tampered experiment protocol: protocol_checksum mismatch")
    return ProspectiveExperiment(
        **payload,
        planned_sample_reviews_unused=None,  # type: ignore[call-arg]
    ) if False else ProspectiveExperiment(
        experiment_id=payload["experiment_id"],
        name=payload["name"],
        protocol_version=payload["protocol_version"],
        bundle_version=payload["bundle_version"],
        bundle_sha256=payload["bundle_sha256"],
        dataset_sha256=payload["dataset_sha256"],
        feature_schema_version=payload["feature_schema_version"],
        feature_registry_hash=payload["feature_registry_hash"],
        preprocessing_config_hash=payload["preprocessing_config_hash"],
        calibration_config_hash=payload["calibration_config_hash"],
        ordered_feature_schema_hash=payload["ordered_feature_schema_hash"],
        baseline_policy_version=payload["baseline_policy_version"],
        fallback_policy_version=payload["fallback_policy_version"],
        source_fingerprint=payload["source_fingerprint"],
        created_at_utc=payload["created_at_utc"],
        activated_at_utc=raw.get("activated_at_utc"),
        planned_review_date=payload["planned_review_date"],
        planned_sample_reviews=tuple(payload["planned_sample_reviews"]),
        min_eligible_sample_size=payload["min_eligible_sample_size"],
        primary_segment=payload["primary_segment"],
        primary_stage=payload["primary_stage"],
        secondary_hypotheses=tuple(payload["secondary_hypotheses"]),
        acceptance_criteria=payload["acceptance_criteria"],
        power_analysis=payload["power_analysis"],
        status=status,
        protocol_checksum=got,
    )


def validate_experiment_protocol_config(exp: ProspectiveExperiment) -> list[str]:
    """Verify frozen protocol policy versions and schema/preprocessing hashes match current runtime definitions."""
    errors: list[str] = []
    if exp.protocol_version != PROTOCOL_VERSION_08A:
        errors.append(f"protocol_version_mismatch:{exp.protocol_version}!={PROTOCOL_VERSION_08A}")
    if exp.baseline_policy_version != BASELINE_POLICY_VERSION:
        errors.append(f"baseline_policy_mismatch:{exp.baseline_policy_version}!={BASELINE_POLICY_VERSION}")
    if exp.fallback_policy_version != FALLBACK_POLICY_VERSION:
        errors.append(f"fallback_policy_mismatch:{exp.fallback_policy_version}!={FALLBACK_POLICY_VERSION}")
    if exp.feature_schema_version != registry.FEATURE_SCHEMA_VERSION:
        errors.append(f"feature_schema_version_mismatch:{exp.feature_schema_version}!={registry.FEATURE_SCHEMA_VERSION}")
    expected_reg = compute_feature_registry_hash()
    if not hmac.compare_digest(exp.feature_registry_hash, expected_reg):
        errors.append("feature_registry_hash_mismatch")
    expected_prep = compute_preprocessing_config_hash()
    if not hmac.compare_digest(exp.preprocessing_config_hash, expected_prep):
        errors.append("preprocessing_config_hash_mismatch")
    return errors


def validate_experiment_for_forecast(
    exp: ProspectiveExperiment | Mapping[str, Any],
    *,
    forecast_created_at_utc: datetime | str,
    bundle_version: str | None = None,
    bundle_hash: str | None = None,
    feature_schema_version: str | None = None,
    ordered_feature_schema_hash: str | None = None,
    calibration_config_hash: str | None = None,
    baseline_policy_version: str | None = None,
    fallback_policy_version: str | None = None,
    source_fingerprint: str | None = None,
    verify_runtime_protocol: bool = True,
) -> ProspectiveExperiment:
    """Enforce ACTIVE lifecycle status, activation timestamp ordering, frozen protocol, and bundle fingerprint."""
    verified = verify_experiment_integrity(exp)
    if verified.status != "ACTIVE":
        raise ExperimentNotActiveError(
            f"experiment {verified.experiment_id!r} has status {verified.status!r}; genuine forecast insertion requires ACTIVE"
        )
    if not verified.activated_at_utc:
        raise ExperimentNotActiveError(
            f"experiment {verified.experiment_id!r} is ACTIVE without activated_at_utc"
        )
    activated_dt = cutoffs.normalize_utc(verified.activated_at_utc)
    created_dt = cutoffs.normalize_utc(forecast_created_at_utc)
    if created_dt < activated_dt:
        raise ExperimentNotActiveError(
            f"forecast generated at {created_dt.isoformat()} precedes experiment activation at {activated_dt.isoformat()}"
        )

    if verify_runtime_protocol:
        proto_errors = validate_experiment_protocol_config(verified)
        if proto_errors:
            raise ProtocolMismatchError(
                f"experiment {verified.experiment_id!r} protocol mismatch: {', '.join(proto_errors)}"
            )

    if bundle_version is not None and str(bundle_version) != verified.bundle_version:
        raise ProtocolMismatchError(
            f"bundle_version mismatch: got {bundle_version!r}, expected {verified.bundle_version!r}"
        )
    if verified.bundle_sha256 != "unpacked" and bundle_hash is not None:
        got_bh = str(bundle_hash)
        if not got_bh or not hmac.compare_digest(got_bh, verified.bundle_sha256):
            raise ProtocolMismatchError(
                f"bundle_sha256 mismatch for experiment {verified.experiment_id!r}"
            )
    if feature_schema_version and str(feature_schema_version) != verified.feature_schema_version:
        raise ProtocolMismatchError(
            f"feature_schema_version mismatch: got {feature_schema_version!r}, expected {verified.feature_schema_version!r}"
        )
    if ordered_feature_schema_hash and not hmac.compare_digest(
        str(ordered_feature_schema_hash), verified.ordered_feature_schema_hash
    ):
        raise ProtocolMismatchError("ordered_feature_schema_hash mismatch against frozen experiment")
    if calibration_config_hash and not hmac.compare_digest(
        str(calibration_config_hash), verified.calibration_config_hash
    ):
        raise ProtocolMismatchError("calibration_config_hash mismatch against frozen experiment")
    if baseline_policy_version and str(baseline_policy_version) != verified.baseline_policy_version:
        raise ProtocolMismatchError(
            f"baseline_policy_version mismatch: got {baseline_policy_version!r}, expected {verified.baseline_policy_version!r}"
        )
    if fallback_policy_version and str(fallback_policy_version) != verified.fallback_policy_version:
        raise ProtocolMismatchError(
            f"fallback_policy_version mismatch: got {fallback_policy_version!r}, expected {verified.fallback_policy_version!r}"
        )
    if source_fingerprint and str(source_fingerprint) != verified.source_fingerprint:
        raise ProtocolMismatchError("source_fingerprint mismatch against frozen experiment")

    return verified


def build_experiment_from_bundle(
    bundle: RB7.ResearchCandidateBundle,
    *,
    experiment_id: str,
    name: str,
    dataset_sha256: str,
    planned_review_date: str = "2027-06-30",
    planned_sample_reviews: Sequence[int] = (50, 82, 166),
    min_eligible_sample_size: int = 50,
    created_at_utc: datetime | None = None,
) -> ProspectiveExperiment:
    """Construct a DRAFT prospective experiment specification anchored to a verified Task 07D.1 bundle."""
    if min_eligible_sample_size < 50:
        raise ValueError("min_eligible_sample_size must be >= 50")
    dt = cutoffs.normalize_utc(created_at_utc) if created_at_utc is not None else datetime.now(timezone.utc)
    created_iso = dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    fields = dict(
        experiment_id=str(experiment_id),
        name=str(name),
        protocol_version=PROTOCOL_VERSION_08A,
        bundle_version=bundle.bundle_version,
        bundle_sha256=bundle.bundle_hash or "unpacked",
        dataset_sha256=str(dataset_sha256),
        feature_schema_version=bundle.feature_schema_version,
        feature_registry_hash=compute_feature_registry_hash(),
        preprocessing_config_hash=compute_preprocessing_config_hash(),
        calibration_config_hash=compute_calibration_config_hash(bundle.decision_policy),
        ordered_feature_schema_hash=compute_ordered_feature_schema_hash(bundle.ordered_features_by_stage),
        baseline_policy_version=BASELINE_POLICY_VERSION,
        fallback_policy_version=FALLBACK_POLICY_VERSION,
        source_fingerprint=bundle.source_fingerprint,
        created_at_utc=created_iso,
        activated_at_utc=None,
        planned_review_date=str(planned_review_date),
        planned_sample_reviews=tuple(int(x) for x in planned_sample_reviews),
        min_eligible_sample_size=int(min_eligible_sample_size),
        primary_segment="IN_MAIN",
        primary_stage="close",
        secondary_hypotheses=DEFAULT_SECONDARY_HYPOTHESES,
        acceptance_criteria=dict(DEFAULT_ACCEPTANCE_CRITERIA, min_eligible_sample_size=int(min_eligible_sample_size)),
        power_analysis=compute_prospective_power_analysis(),
        status="DRAFT",
    )
    csum = compute_protocol_checksum(fields)
    return ProspectiveExperiment(**fields, protocol_checksum=csum)


@dataclass(frozen=True)
class TemporalValidationResult:
    """Explicit temporal audit outcome distinguishing creation, cutoff, observation, commit, and outcome times."""

    temporal_status: str                   # valid_prospective | post_outcome_backfill | post_cutoff_observation | impossible_timestamp_ordering | late_missed_window | early_before_window | unknown_timestamp_provenance | missing_mandatory_schedule
    primary_eval_eligible: bool
    suggested_eligibility_status: str | None
    scheduled_cutoff_utc: str | None
    observation_available_utc: str | None
    forecast_created_at_utc: str
    forecast_committed_at_utc: str
    outcome_available_utc: str | None
    session_ist: str | None
    reasons: tuple[str, ...] = ()


def validate_forecast_temporal_integrity(
    *,
    requested_stage: str,
    open_date: date | None,
    close_date: date | None,
    listing_date: date | None,
    scheduled_cutoff_utc: datetime | str | None,
    observation_available_utc: datetime | str | None,
    forecast_created_at_utc: datetime | str,
    forecast_committed_at_utc: datetime | str | None = None,
    outcome_available_utc: datetime | str | None = None,
    timestamp_provenance: str | None = None,
    is_reused_pre_listing: bool = False,
    tolerances: Mapping[str, float] | None = None,
    enforce_commit_deadline: bool = False,
) -> TemporalValidationResult:
    """Verify strict UTC chronological ordering and IST market session bounds before evaluation."""
    tol = dict(TIMING_TOLERANCES)
    if tolerances:
        tol.update(tolerances)

    created_dt = cutoffs.normalize_utc(forecast_created_at_utc)
    committed_dt = cutoffs.normalize_utc(forecast_committed_at_utc) if forecast_committed_at_utc is not None else created_dt
    sched_dt = cutoffs.normalize_utc(scheduled_cutoff_utc) if scheduled_cutoff_utc is not None else None
    obs_dt = cutoffs.normalize_utc(observation_available_utc) if observation_available_utc is not None else None
    out_dt = (
        cutoffs.normalize_utc(outcome_available_utc)
        if outcome_available_utc is not None
        else cutoffs.listing_outcome_available_utc(listing_date)
    )

    session_ist = None
    if sched_dt is not None:
        session_ist = sched_dt.astimezone(cutoffs.IST).strftime("%Y-%m-%d %H:%M IST")

    reasons: list[str] = []

    # 1. Impossible timestamp ordering
    if committed_dt < created_dt - timedelta(seconds=float(tol["commit_clock_skew_seconds"])):
        reasons.append("committed_before_created")
    if open_date is not None and close_date is not None and close_date < open_date:
        reasons.append("close_before_open")
    if close_date is not None and listing_date is not None and listing_date < close_date:
        reasons.append("listing_before_close")
    if sched_dt is not None and out_dt is not None and out_dt < sched_dt:
        reasons.append("outcome_before_scheduled_cutoff")
    if reasons:
        return TemporalValidationResult(
            temporal_status="impossible_timestamp_ordering",
            primary_eval_eligible=False,
            suggested_eligibility_status="invalid_data",
            scheduled_cutoff_utc=sched_dt.isoformat() if sched_dt else None,
            observation_available_utc=obs_dt.isoformat() if obs_dt else None,
            forecast_created_at_utc=created_dt.isoformat(),
            forecast_committed_at_utc=committed_dt.isoformat(),
            outcome_available_utc=out_dt.isoformat() if out_dt else None,
            session_ist=session_ist,
            reasons=tuple(reasons),
        )

    # 2. Post-outcome backfill or exact outcome-time equality (MUST exclude created >= outcome_available
    #    and, when persistence-time deadlines are enforced, committed >= outcome_available)
    created_post_out = out_dt is not None and created_dt >= out_dt
    committed_post_out = enforce_commit_deadline and out_dt is not None and committed_dt >= out_dt
    if created_post_out or committed_post_out:
        if created_post_out:
            reasons.append("forecast_created_at_or_after_outcome_available_utc")
        if committed_post_out:
            reasons.append("forecast_committed_at_or_after_outcome_available_utc")
        return TemporalValidationResult(
            temporal_status="post_outcome_backfill",
            primary_eval_eligible=False,
            suggested_eligibility_status="missed_prediction_window",
            scheduled_cutoff_utc=sched_dt.isoformat() if sched_dt else None,
            observation_available_utc=obs_dt.isoformat() if obs_dt else None,
            forecast_created_at_utc=created_dt.isoformat(),
            forecast_committed_at_utc=committed_dt.isoformat(),
            outcome_available_utc=out_dt.isoformat() if out_dt else None,
            session_ist=session_ist,
            reasons=tuple(reasons),
        )

    # 3. Unknown timestamp provenance or missing mandatory scheduling evidence
    if timestamp_provenance in ("unknown_schedule", "legacy_unknown"):
        return TemporalValidationResult(
            temporal_status="unknown_timestamp_provenance",
            primary_eval_eligible=False,
            suggested_eligibility_status="ineligible_historical_observation",
            scheduled_cutoff_utc=sched_dt.isoformat() if sched_dt else None,
            observation_available_utc=obs_dt.isoformat() if obs_dt else None,
            forecast_created_at_utc=created_dt.isoformat(),
            forecast_committed_at_utc=committed_dt.isoformat(),
            outcome_available_utc=out_dt.isoformat() if out_dt else None,
            session_ist=session_ist,
            reasons=(f"timestamp_provenance:{timestamp_provenance}",),
        )

    if sched_dt is None or open_date is None or close_date is None:
        return TemporalValidationResult(
            temporal_status="missing_mandatory_schedule",
            primary_eval_eligible=False,
            suggested_eligibility_status="missing_schedule",
            scheduled_cutoff_utc=sched_dt.isoformat() if sched_dt else None,
            observation_available_utc=obs_dt.isoformat() if obs_dt else None,
            forecast_created_at_utc=created_dt.isoformat(),
            forecast_committed_at_utc=committed_dt.isoformat(),
            outcome_available_utc=out_dt.isoformat() if out_dt else None,
            session_ist=session_ist,
            reasons=("missing_mandatory_schedule",),
        )

    # 4. Observation observed strictly after declared stage cutoff
    if obs_dt is not None and obs_dt > sched_dt:
        return TemporalValidationResult(
            temporal_status="post_cutoff_observation",
            primary_eval_eligible=False,
            suggested_eligibility_status="ineligible_historical_observation",
            scheduled_cutoff_utc=sched_dt.isoformat(),
            observation_available_utc=obs_dt.isoformat(),
            forecast_created_at_utc=created_dt.isoformat(),
            forecast_committed_at_utc=committed_dt.isoformat(),
            outcome_available_utc=out_dt.isoformat() if out_dt else None,
            session_ist=session_ist,
            reasons=("observation_available_after_scheduled_cutoff",),
        )

    # 5. Late / missed operational prediction window (non-reused stages)
    if not is_reused_pre_listing and requested_stage != "pre_listing":
        late_bound = sched_dt + timedelta(seconds=float(tol["late_creation_tolerance_seconds"]))
        early_bound = sched_dt - timedelta(seconds=float(tol["early_creation_tolerance_seconds"]))
        created_late = created_dt > late_bound
        committed_late = enforce_commit_deadline and committed_dt > late_bound
        if created_late or committed_late:
            late_reasons: list[str] = []
            if created_late:
                late_reasons.append("forecast_created_past_late_tolerance_window")
            if committed_late:
                late_reasons.append("forecast_committed_past_late_tolerance_window")
            return TemporalValidationResult(
                temporal_status="late_missed_window",
                primary_eval_eligible=False,
                suggested_eligibility_status="missed_prediction_window",
                scheduled_cutoff_utc=sched_dt.isoformat(),
                observation_available_utc=obs_dt.isoformat() if obs_dt else None,
                forecast_created_at_utc=created_dt.isoformat(),
                forecast_committed_at_utc=committed_dt.isoformat(),
                outcome_available_utc=out_dt.isoformat() if out_dt else None,
                session_ist=session_ist,
                reasons=tuple(late_reasons),
            )
        if created_dt < early_bound:
            return TemporalValidationResult(
                temporal_status="early_before_window",
                primary_eval_eligible=False,
                suggested_eligibility_status="missed_prediction_window",
                scheduled_cutoff_utc=sched_dt.isoformat(),
                observation_available_utc=obs_dt.isoformat() if obs_dt else None,
                forecast_created_at_utc=created_dt.isoformat(),
                forecast_committed_at_utc=committed_dt.isoformat(),
                outcome_available_utc=out_dt.isoformat() if out_dt else None,
                session_ist=session_ist,
                reasons=("forecast_created_before_stage_window",),
            )

    return TemporalValidationResult(
        temporal_status="valid_prospective",
        primary_eval_eligible=True,
        suggested_eligibility_status=None,
        scheduled_cutoff_utc=sched_dt.isoformat(),
        observation_available_utc=obs_dt.isoformat() if obs_dt else None,
        forecast_created_at_utc=created_dt.isoformat(),
        forecast_committed_at_utc=committed_dt.isoformat(),
        outcome_available_utc=out_dt.isoformat() if out_dt else None,
        session_ist=session_ist,
        reasons=(),
    )


def classify_forecast_eligibility(
    prediction: RB7.ResearchPrediction,
    temporal: TemporalValidationResult,
    *,
    source_outage: bool = False,
    incompatible_bundle: bool = False,
) -> tuple[str, dict[str, bool]]:
    """Classify prediction + temporal state into exact 12-state eligibility taxonomy and denominator flags."""
    if incompatible_bundle:
        status = "incompatible_bundle"
    elif source_outage:
        status = "source_outage"
    elif prediction.point_source == "unsupported":
        status = "unsupported_segment"
    elif temporal.suggested_eligibility_status is not None:
        status = temporal.suggested_eligibility_status
    elif "missing_closing_forecast_record" in prediction.fallback_reasons or "corrupt_closing_forecast_record" in prediction.fallback_reasons:
        status = "missed_prediction_window" if "missing_closing_forecast_record" in prediction.fallback_reasons else "invalid_data"
    elif "missing_issue_schedule" in prediction.fallback_reasons and prediction.point_pred is None:
        status = "missing_schedule"
    elif "stale_subscription_observations" in prediction.warnings or "subscription_stale" in prediction.missing_inputs:
        status = "stale_input"
    elif prediction.point_source in ("historical_baseline_fallback", "reused_historical_baseline_fallback"):
        if "missing_core_subscription_b2_fallback" in prediction.fallback_reasons and prediction.point_pred is None:
            status = "missing_subscription_data"
        else:
            status = "historical_baseline_fallback"
    elif prediction.point_pred is None or prediction.point_source == "unavailable":
        if "missing_core_subscription_b2_fallback" in prediction.fallback_reasons:
            status = "missing_subscription_data"
        elif any("historical" in r or "insufficient" in r for r in prediction.fallback_reasons):
            status = "ineligible_historical_observation"
        else:
            status = "model_abstained"
    elif prediction.point_source in ("historical_baseline_policy", "reused_historical_baseline_policy"):
        status = "historical_baseline_fallback"
    else:
        status = "forecast_generated"

    is_reused = bool(prediction.is_reused_estimate)
    primary_elig = bool(temporal.primary_eval_eligible and status in ("forecast_generated", "historical_baseline_fallback") and not is_reused)
    direct_ml = bool(primary_elig and status == "forecast_generated")
    fallback_incl = bool(primary_elig and status in ("forecast_generated", "historical_baseline_fallback"))
    abstained = status not in ("forecast_generated", "historical_baseline_fallback")

    return status, {
        "counts_toward_universe": not is_reused,
        "primary_eval_eligible": primary_elig,
        "direct_ml_eligible": direct_ml,
        "fallback_inclusive_eligible": fallback_incl,
        "abstained": abstained,
        "is_reused_pre_listing": is_reused,
    }
