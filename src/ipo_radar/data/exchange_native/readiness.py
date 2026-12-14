"""Task 09A.6 fail-closed training readiness assessment for all 7 dataset variants.

Evaluates `CoverageReport` alongside optional `DatasetQualityResult`, `LeakageAuditResult`,
and chronological walk-forward folds to produce explicit `TrainingReadinessDecision`
verdicts using `READINESS_STATES`. Research sample thresholds are transparently labeled
as `proposed_criteria` (pragmatic heuristics, not physical laws) with sensitivity notes.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from ipo_radar.data.exchange_native.contracts import (
    DATASET_VARIANTS,
    READINESS_STATES,
    CoverageReport,
    DatasetQualityResult,
    LeakageAuditResult,
    TrainingReadinessDecision,
)

EXPLORATORY_MIN_UNIQUE_IPOS = 30
RECOMMENDED_MIN_UNIQUE_IPOS = 100
RECOMMENDED_MIN_PER_SEGMENT_IPOS = 30
MIN_CHRONOLOGICAL_TEST_YEARS = 2
MIN_DISTINCT_OUTCOMES_PER_CLASS = 5

_VARIANT_ACQUISITIONS: dict[str, tuple[str, ...]] = {
    "A_STRUCTURAL_BASELINE": (
        "Import RHP/DRHP filings via filing_import.sqlite to raise pre-issue price_band and fresh_issue_pct completeness from partial historical coverage toward 100%.",
        "Collect verified post-2025 listing open outcomes and NSE/BSE scrip/ISIN mappings for recent/upcoming IPOs.",
    ),
    "B_EXISTING_CONSOLIDATED_BENCHMARK": (
        "Retain solely as an experimental consolidated historical reference (07d.1-research-v1); do not promote as exchange-native PIT evidence.",
        "Acquire live/imported NSE, BSE, and statutory RHP records to replace static historical_final_only and historical_timestamp_unknown rows.",
    ),
    "C_NSE_NATIVE": (
        "Capture and persist genuine NSE bid-book / subscription snapshots into observation_store.sqlite with explicit source_time_utc, available_at_utc, and pre-issue schedule metadata.",
        "Reconcile NSE symbols and ISINs via CanonicalIPOIdentity and link clean audited primary-exchange listing outcomes.",
    ),
    "D_BSE_NATIVE": (
        "Ingest verified BSE public-issue bid/subscription exports via bse_import / observation_store.sqlite with provider='bse', scrip codes, and explicit source_time_utc <= available_at_utc.",
        "Prioritize BSE-only SME offerings and dual-listed issues paired with audited listing open prices.",
    ),
    "E_VERIFIED_CONSOLIDATED_EXCHANGE": (
        "Verify non_overlapping_bid_pools, denominator_scope, and anchor_scope across simultaneous NSE and BSE observations before enabling consolidation.",
        "Confirm verified identity resolution (ISIN/CIN/exchange IDs) on every dual-listed IPO prior to cross-exchange aggregation.",
    ),
    "F_SUBSCRIPTION_TRAJECTORY": (
        "Collect multi-window timestamped observations spanning >=2 distinct causal cutoffs (e.g., opening_day, day1, day2, closing_intraday, close) per IPO.",
        "Ensure intraday capture cadence preserves exact source_time_utc without backdating historical final-only summaries.",
    ),
    "G_FUNDAMENTAL_MARKET_CONTEXT": (
        "Import statutory RHP/DRHP financial statements into filing_import.sqlite with explicit reporting_period, statement_date, period_months, basis, monetary unit, and page evidence.",
        "Pair pre-issue filing availability timestamps with clean listing outcomes and continuous NIFTY50/INDIAVIX history.",
    ),
}


def _proposed_criteria_dict() -> dict[str, Any]:
    return {
        "label": "proposed_research_criteria_not_physical_law",
        "is_physical_law": False,
        "exploratory_min_unique_ipos": EXPLORATORY_MIN_UNIQUE_IPOS,
        "recommended_min_unique_ipos": RECOMMENDED_MIN_UNIQUE_IPOS,
        "recommended_min_per_segment_ipos": RECOMMENDED_MIN_PER_SEGMENT_IPOS,
        "min_chronological_test_years": MIN_CHRONOLOGICAL_TEST_YEARS,
        "min_distinct_outcomes_per_class": MIN_DISTINCT_OUTCOMES_PER_CLASS,
        "require_verified_semantics": True,
        "require_zero_leakage": True,
        "require_quality_eligible": True,
    }


def _build_sensitivity_notes(
    report: CoverageReport,
    *,
    distinct_years: int,
    fold_count: int | None,
) -> tuple[str, ...]:
    n = report.eligible_unique_ipos
    notes: list[str] = [
        "Proposed research criteria are pragmatic engineering heuristics, not physical laws.",
        f"Exploratory sample check (n >= {EXPLORATORY_MIN_UNIQUE_IPOS} unique IPOs): {'PASS' if n >= EXPLORATORY_MIN_UNIQUE_IPOS else 'FAIL'} (observed n={n}).",
        f"Benchmark sample check (n >= {RECOMMENDED_MIN_UNIQUE_IPOS} unique IPOs): {'PASS' if n >= RECOMMENDED_MIN_UNIQUE_IPOS else 'FAIL'} (observed n={n}).",
        f"Segment depth check (IN_MAIN >= {RECOMMENDED_MIN_PER_SEGMENT_IPOS} / IN_SME >= {RECOMMENDED_MIN_PER_SEGMENT_IPOS}): IN_MAIN={report.mainboard_eligible}, IN_SME={report.sme_eligible}.",
        f"Temporal depth check (>= {MIN_CHRONOLOGICAL_TEST_YEARS} distinct years): {'PASS' if distinct_years >= MIN_CHRONOLOGICAL_TEST_YEARS else 'FAIL'} (observed years={distinct_years}"
        + (f", chronological_folds={fold_count}" if fold_count is not None else "")
        + ").",
    ]
    if report.variant == "A_STRUCTURAL_BASELINE" and n > 0:
        pb = report.feature_completeness.get("price_band")
        fr = report.feature_completeness.get("fresh_issue_pct")
        notes.append(
            f"Structural field trade-off: relaxing price_band ({pb:.1%}) and fresh_issue_pct ({fr:.1%}) "
            f"requirements retains n={n} events with issue_size_m + lot_size + price_ref + PIT market context."
            if pb is not None and fr is not None
            else f"Observed structural completeness at n={n}."
        )
    return tuple(notes)


def assess_training_readiness(
    variant: str,
    coverage_report: CoverageReport,
    *,
    quality_result: DatasetQualityResult | None = None,
    leakage_result: LeakageAuditResult | None = None,
    chronological_folds: Sequence[Mapping[str, Any]] | None = None,
) -> TrainingReadinessDecision:
    """Assess training readiness for one dataset variant strictly and fail-closed."""
    if variant not in DATASET_VARIANTS:
        raise ValueError(f"Unknown dataset variant {variant!r}; expected one of {DATASET_VARIANTS}")
    if coverage_report.variant != variant:
        raise ValueError(
            f"CoverageReport.variant={coverage_report.variant!r} does not match requested variant {variant!r}"
        )

    criteria = _proposed_criteria_dict()
    distinct_years = sum(1 for y, cnt in coverage_report.coverage_by_year.items() if y != "unknown" and cnt > 0)
    fold_count = len(chronological_folds) if chronological_folds is not None else None
    sensitivity = _build_sensitivity_notes(coverage_report, distinct_years=distinct_years, fold_count=fold_count)
    acquisitions = _VARIANT_ACQUISITIONS.get(variant, ())

    # 1. Fail-closed leakage gate
    if leakage_result is not None and not leakage_result.passed:
        codes = ["LEAKAGE_AUDIT_FAILED"]
        if leakage_result.temporal_violation_count > 0:
            codes.append(f"TEMPORAL_VIOLATIONS:{leakage_result.temporal_violation_count}")
        if leakage_result.target_violation_count > 0:
            codes.append(f"TARGET_VIOLATIONS:{leakage_result.target_violation_count}")
        if leakage_result.prohibited_columns_detected:
            codes.append("PROHIBITED_COLUMNS_DETECTED")
        decision = TrainingReadinessDecision(
            variant=variant,
            readiness_state="BLOCKED_BY_LEAKAGE",
            ready_for_benchmarking=False,
            blocker_reason_codes=tuple(codes),
            proposed_criteria=criteria,
            sensitivity_notes=sensitivity,
            recommended_acquisitions=acquisitions,
        )
        assert decision.readiness_state in READINESS_STATES
        return decision

    # 2. Fail-closed data integrity gate
    if quality_result is not None and not quality_result.eligible:
        codes = ["DATA_QUALITY_FAILED", *[f"CHECK_FAILED:{c}" for c in quality_result.failed_checks]]
        decision = TrainingReadinessDecision(
            variant=variant,
            readiness_state="BLOCKED_BY_DATA_INTEGRITY",
            ready_for_benchmarking=False,
            blocker_reason_codes=tuple(codes),
            proposed_criteria=criteria,
            sensitivity_notes=sensitivity,
            recommended_acquisitions=acquisitions,
        )
        assert decision.readiness_state in READINESS_STATES
        return decision

    n_elig = coverage_report.eligible_unique_ipos
    missing_lbl = int(coverage_report.outcome_counts.get("missing", 0))
    source_missing_labels = any(n.startswith("source_evidence_present_labels_missing:") for n in coverage_report.notes)

    # 3. Zero eligible events: classify UNAVAILABLE vs INSUFFICIENT_SOURCE_EVIDENCE vs INSUFFICIENT_LABEL_COVERAGE
    if n_elig == 0:
        if source_missing_labels:
            state = "INSUFFICIENT_LABEL_COVERAGE"
            codes = ("SOURCE_EVIDENCE_PRESENT_LABELS_MISSING", f"MISSING_OUTCOMES:{missing_lbl}")
        elif not coverage_report.semantics_established:
            state = "INSUFFICIENT_SOURCE_EVIDENCE"
            codes = ("SEMANTICS_NOT_ESTABLISHED", "NO_VERIFIED_ELIGIBLE_EVENTS")
        elif coverage_report.total_unique_ipos == 0:
            state = "UNAVAILABLE"
            codes = ("NO_ELIGIBLE_EVENTS", "NO_SOURCE_RECORDS")
        elif variant in (
            "C_NSE_NATIVE",
            "D_BSE_NATIVE",
            "E_VERIFIED_CONSOLIDATED_EXCHANGE",
            "F_SUBSCRIPTION_TRAJECTORY",
            "G_FUNDAMENTAL_MARKET_CONTEXT",
        ):
            state = "UNAVAILABLE"
            codes = ("NO_VERIFIED_VARIANT_SOURCE_EVIDENCE", f"ELIGIBLE_COUNT:{n_elig}")
        else:
            state = "INSUFFICIENT_SOURCE_EVIDENCE"
            codes = ("NO_ELIGIBLE_EVENTS",)

        decision = TrainingReadinessDecision(
            variant=variant,
            readiness_state=state,
            ready_for_benchmarking=False,
            blocker_reason_codes=codes,
            proposed_criteria=criteria,
            sensitivity_notes=sensitivity,
            recommended_acquisitions=acquisitions,
        )
        assert decision.readiness_state in READINESS_STATES
        return decision

    # 4. Semantics gate when >0 events exist
    if not coverage_report.semantics_established:
        decision = TrainingReadinessDecision(
            variant=variant,
            readiness_state="INSUFFICIENT_SOURCE_EVIDENCE",
            ready_for_benchmarking=False,
            blocker_reason_codes=("SEMANTICS_NOT_ESTABLISHED",),
            proposed_criteria=criteria,
            sensitivity_notes=sensitivity,
            recommended_acquisitions=acquisitions,
        )
        assert decision.readiness_state in READINESS_STATES
        return decision

    # 5. Outcome label balance & coverage gate
    pos_cnt = int(coverage_report.outcome_counts.get("positive", 0))
    neg_cnt = int(coverage_report.outcome_counts.get("negative", 0))
    if n_elig >= EXPLORATORY_MIN_UNIQUE_IPOS and (
        pos_cnt < MIN_DISTINCT_OUTCOMES_PER_CLASS or neg_cnt < MIN_DISTINCT_OUTCOMES_PER_CLASS
    ):
        decision = TrainingReadinessDecision(
            variant=variant,
            readiness_state="INSUFFICIENT_LABEL_COVERAGE",
            ready_for_benchmarking=False,
            blocker_reason_codes=(
                "OUTCOME_CLASS_IMBALANCE_OR_COLLAPSE",
                f"POSITIVE:{pos_cnt}",
                f"NEGATIVE:{neg_cnt}",
            ),
            proposed_criteria=criteria,
            sensitivity_notes=sensitivity,
            recommended_acquisitions=acquisitions,
        )
        assert decision.readiness_state in READINESS_STATES
        return decision

    # 6. Sample size & temporal depth gates
    if n_elig < EXPLORATORY_MIN_UNIQUE_IPOS:
        decision = TrainingReadinessDecision(
            variant=variant,
            readiness_state="LIMITED_SAMPLE_SIZE",
            ready_for_benchmarking=False,
            blocker_reason_codes=(f"BELOW_EXPLORATORY_MIN_N:{n_elig}<{EXPLORATORY_MIN_UNIQUE_IPOS}",),
            proposed_criteria=criteria,
            sensitivity_notes=sensitivity,
            recommended_acquisitions=acquisitions,
        )
        assert decision.readiness_state in READINESS_STATES
        return decision

    if distinct_years < MIN_CHRONOLOGICAL_TEST_YEARS or (
        fold_count is not None and fold_count < MIN_CHRONOLOGICAL_TEST_YEARS
    ):
        codes_t: list[str] = []
        if distinct_years < MIN_CHRONOLOGICAL_TEST_YEARS:
            codes_t.append(f"INSUFFICIENT_YEARS:{distinct_years}<{MIN_CHRONOLOGICAL_TEST_YEARS}")
        if fold_count is not None and fold_count < MIN_CHRONOLOGICAL_TEST_YEARS:
            codes_t.append(f"INSUFFICIENT_CHRONOLOGICAL_FOLDS:{fold_count}<{MIN_CHRONOLOGICAL_TEST_YEARS}")
        decision = TrainingReadinessDecision(
            variant=variant,
            readiness_state="INSUFFICIENT_TEMPORAL_COVERAGE",
            ready_for_benchmarking=False,
            blocker_reason_codes=tuple(codes_t),
            proposed_criteria=criteria,
            sensitivity_notes=sensitivity,
            recommended_acquisitions=acquisitions,
        )
        assert decision.readiness_state in READINESS_STATES
        return decision

    if n_elig < RECOMMENDED_MIN_UNIQUE_IPOS or max(
        coverage_report.mainboard_eligible, coverage_report.sme_eligible
    ) < RECOMMENDED_MIN_PER_SEGMENT_IPOS:
        decision = TrainingReadinessDecision(
            variant=variant,
            readiness_state="LIMITED_SAMPLE_SIZE",
            ready_for_benchmarking=False,
            blocker_reason_codes=(
                f"BELOW_RECOMMENDED_MIN_N:{n_elig}<{RECOMMENDED_MIN_UNIQUE_IPOS}",
            ),
            proposed_criteria=criteria,
            sensitivity_notes=sensitivity,
            recommended_acquisitions=acquisitions,
        )
        assert decision.readiness_state in READINESS_STATES
        return decision

    # 7. Ready verdicts (never weakening requirements)
    if variant == "B_EXISTING_CONSOLIDATED_BENCHMARK":
        decision = TrainingReadinessDecision(
            variant=variant,
            readiness_state="READY_FOR_EXPERIMENTAL_BENCHMARKING",
            ready_for_benchmarking=True,
            blocker_reason_codes=(
                "REFERENCE_ONLY_NOT_EXCHANGE_NATIVE",
                "STATIC_POST_HOC_ARCHIVE",
                "RAW_INPUTS_UNAVAILABLE",
            ),
            proposed_criteria=criteria,
            sensitivity_notes=sensitivity,
            recommended_acquisitions=acquisitions,
        )
    elif variant == "A_STRUCTURAL_BASELINE":
        decision = TrainingReadinessDecision(
            variant=variant,
            readiness_state="READY_FOR_BASELINE_RESEARCH",
            ready_for_benchmarking=True,
            blocker_reason_codes=(),
            proposed_criteria=criteria,
            sensitivity_notes=sensitivity,
            recommended_acquisitions=acquisitions,
        )
    else:
        decision = TrainingReadinessDecision(
            variant=variant,
            readiness_state="READY_FOR_EXPERIMENTAL_BENCHMARKING",
            ready_for_benchmarking=True,
            blocker_reason_codes=(),
            proposed_criteria=criteria,
            sensitivity_notes=sensitivity,
            recommended_acquisitions=acquisitions,
        )

    assert decision.readiness_state in READINESS_STATES
    return decision


def assess_all_variants(
    coverage_reports: Mapping[str, CoverageReport],
    *,
    quality_results: DatasetQualityResult | Mapping[str, DatasetQualityResult] | None = None,
    leakage_results: LeakageAuditResult | Mapping[str, LeakageAuditResult] | None = None,
    chronological_folds_by_variant: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
) -> dict[str, TrainingReadinessDecision]:
    """Assess readiness across all candidate variants present in `DATASET_VARIANTS`."""
    decisions: dict[str, TrainingReadinessDecision] = {}
    for variant in DATASET_VARIANTS:
        if variant not in coverage_reports:
            continue
        q_res = (
            quality_results.get(variant)
            if isinstance(quality_results, Mapping)
            else quality_results
        )
        l_res = (
            leakage_results.get(variant)
            if isinstance(leakage_results, Mapping)
            else leakage_results
        )
        folds = (
            chronological_folds_by_variant.get(variant)
            if chronological_folds_by_variant is not None
            else None
        )
        decisions[variant] = assess_training_readiness(
            variant,
            coverage_reports[variant],
            quality_result=q_res,
            leakage_result=l_res,
            chronological_folds=folds,
        )
    return decisions


__all__ = [
    "EXPLORATORY_MIN_UNIQUE_IPOS",
    "MIN_CHRONOLOGICAL_TEST_YEARS",
    "MIN_DISTINCT_OUTCOMES_PER_CLASS",
    "RECOMMENDED_MIN_PER_SEGMENT_IPOS",
    "RECOMMENDED_MIN_UNIQUE_IPOS",
    "assess_all_variants",
    "assess_training_readiness",
]
