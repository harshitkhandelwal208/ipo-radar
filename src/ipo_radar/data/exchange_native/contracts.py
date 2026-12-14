"""Shared Task 09A typed contracts, vocabularies, strict allowlists, and deterministic hashing.

All workstreams (`09A.1` through `09A.7`) build against these contracts so raw evidence,
normalized records, derived features, outcome labels, and audit diagnostics stay strictly
separated and protected from look-ahead or target leakage.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Mapping
from zoneinfo import ZoneInfo

DATASET_VERSION = "exchange-native-v1"
SCHEMA_VERSION = "09a-exchange-native-v1"
CODE_VERSION = "task-09a-v1"
IST = ZoneInfo("Asia/Kolkata")
UTC = timezone.utc

VALID_MARKETS: tuple[str, ...] = ("IN_MAIN", "IN_SME")
VALID_EXCHANGES: tuple[str, ...] = ("NSE", "BSE", "MCX-SX")

EVIDENCE_CLASSES: tuple[str, ...] = (
    "verified_exchange_timestamped",
    "verified_consolidated_timestamped",
    "verified_preissue_filing",
    "historical_final_only",
    "historical_timestamp_unknown",
    "legacy_unknown",
    "local_operator_import",
    "synthetic_fixture",
    "quarantined",
)

DATASET_VARIANTS: tuple[str, ...] = (
    "A_STRUCTURAL_BASELINE",
    "B_EXISTING_CONSOLIDATED_BENCHMARK",
    "C_NSE_NATIVE",
    "D_BSE_NATIVE",
    "E_VERIFIED_CONSOLIDATED_EXCHANGE",
    "F_SUBSCRIPTION_TRAJECTORY",
    "G_FUNDAMENTAL_MARKET_CONTEXT",
)

IDENTITY_STATES: tuple[str, ...] = (
    "verified",
    "candidate",
    "ambiguous",
    "conflicting",
    "unmatched",
    "quarantined",
)

READINESS_STATES: tuple[str, ...] = (
    "READY_FOR_BASELINE_RESEARCH",
    "READY_FOR_EXPERIMENTAL_BENCHMARKING",
    "LIMITED_SAMPLE_SIZE",
    "INSUFFICIENT_TEMPORAL_COVERAGE",
    "INSUFFICIENT_SOURCE_EVIDENCE",
    "INSUFFICIENT_LABEL_COVERAGE",
    "BLOCKED_BY_DATA_INTEGRITY",
    "BLOCKED_BY_LEAKAGE",
    "UNAVAILABLE",
)

TASK_STATES: tuple[str, ...] = (
    "ENGINEERING COMPLETE — BASELINE RESEARCH READY",
    "ENGINEERING COMPLETE — PARTIAL DATASET READINESS",
    "ENGINEERING COMPLETE — DATA ACQUISITION REQUIRED",
    "BLOCKED — DATA INTEGRITY FAILURE",
)

# Strictly separated column layers — labels and diagnostics may never enter predictor matrices.
LABEL_COLUMNS: frozenset[str] = frozenset({
    "list_open_gain_pct",
    "list_high_gain_pct",
    "list_low_gain_pct",
    "list_close_gain_pct",
    "open_label_status",
    "open_label_reason",
    "px_open",
    "px_close",
    "px_high",
    "px_low",
    "reconstructed_open_gain_pct",
    "label_positive",
    "outcome_available_utc",
    "outcome_verified",
    "is_disputed",
    "is_quarantined",
})

DIAGNOSTIC_COLUMNS: frozenset[str] = frozenset({
    "canonical_ipo_id",
    "issuer_id",
    "security_id",
    "event_id",
    "window",
    "cutoff_utc",
    "cutoff_ist",
    "evidence_class",
    "source",
    "source_url",
    "file_sha256",
    "resolution_state",
    "eligible",
    "abstention_reasons",
    "quarantine_reason",
    "provenance_json",
    "n_missing_core",
})

PROHIBITED_FEATURE_TOKENS: tuple[str, ...] = (
    "gmp",
    "grey_market",
    "list_open",
    "list_close",
    "list_high",
    "list_low",
    "listing_gain",
    "open_gain",
    "close_gain",
    "px_open",
    "px_close",
    "px_high",
    "px_low",
    "post_listing",
    "outcome",
    "disputed",
    "quarantined",
    "label_rank",
    "target",
    "idx_ret_issue_window",
)


def canonical_json(obj: Any) -> str:
    """Deterministic compact JSON serializer rejecting NaN/Inf."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def deterministic_content_hash(payload: Any) -> str:
    """Return stable SHA-256 over canonical JSON payload (normalized floats/dates/collections)."""
    normalized = normalize_for_hash(payload)
    return hashlib.sha256(canonical_json(normalized).encode("utf-8")).hexdigest()


def normalize_for_hash(value: Any) -> Any:
    """Recursively normalize datetimes, dates, Paths, floats, and mappings for deterministic hashing."""
    if isinstance(value, datetime):
        dt = value if value.tzinfo is not None else value.replace(tzinfo=UTC)
        return dt.astimezone(UTC).isoformat(timespec="microseconds")
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        return round(value, 12)
    if isinstance(value, Mapping):
        return {str(k): normalize_for_hash(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if isinstance(value, (list, tuple)):
        return [normalize_for_hash(v) for v in value]
    if hasattr(value, "__dataclass_fields__"):
        return normalize_for_hash(asdict(value))
    return value


def ensure_aware_utc(ts: datetime | str | None, *, default_tz: ZoneInfo | None = None, name: str = "timestamp") -> datetime | None:
    """Parse or convert timestamp to timezone-aware UTC; reject ambiguous naive strings unless default_tz given."""
    if ts is None:
        return None
    if isinstance(ts, str):
        s = ts.strip()
        if not s:
            return None
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
    elif isinstance(ts, datetime):
        dt = ts
    else:
        raise TypeError(f"{name}: expected datetime/str, got {type(ts).__name__}")
    if dt.tzinfo is None or dt.utcoffset() is None:
        if default_tz is None:
            raise ValueError(f"{name} must be timezone-aware")
        dt = dt.replace(tzinfo=default_tz)
    return dt.astimezone(UTC)


def default_task09a_root(config_dir: Path | None = None) -> Path:
    """Resolve isolated private Task 09A artifact directory under `$IPO_RADAR_CONFIG/experiments/task09a`."""
    from ipo_radar import config

    base = Path(config_dir) if config_dir is not None else config.CONFIG_DIR
    return base / "experiments" / "task09a"


@dataclass(frozen=True)
class CanonicalIPOIdentity:
    """Separated issuer, security, IPO event, and exchange-issue identity record."""

    canonical_ipo_id: str
    issuer_id: str
    security_id: str
    event_id: str
    exchange_issue_ids: dict[str, str] = field(default_factory=dict)
    isin: str | None = None
    cin: str | None = None
    nse_symbol: str | None = None
    nse_issue_id: str | None = None
    bse_code: str | None = None
    bse_issue_id: str | None = None
    issuer_name: str = ""
    normalized_legal_name: str = ""
    alternate_names: tuple[str, ...] = ()
    open_date: str | None = None
    close_date: str | None = None
    listing_date: str | None = None
    market: str = "IN_MAIN"
    exchanges: tuple[str, ...] = ()
    resolution_state: str = "unmatched"
    mapping_method: str = "none"
    evidence: dict[str, Any] = field(default_factory=dict)
    confidence: str = "low"
    decision_timestamp: str | None = None
    mapping_version: str = CODE_VERSION
    quarantine_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class HistoricalIssueRecord:
    """Reconstructed historical record preserving evidence class and provenance."""

    canonical_ipo_id: str
    source: str
    source_dataset: str
    market: str
    exchange: str | None
    selected_exchange: str | None
    open_date: str | None
    close_date: str | None
    listing_date: str | None
    evidence_class: str
    first_available_utc: str | None
    file_sha256: str | None
    raw_fields: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SourceObservationRecord:
    """Provider/exchange-scoped subscription observation with explicit multi-clock provenance."""

    observation_id: str
    canonical_ipo_id: str
    provider: str
    exchange: str
    semantic_scope: str
    acquisition_mode: str
    category: str
    value: float | None
    unit: str = "x"
    quantity_bid: int | None = None
    quantity_offered: int | None = None
    denominator_scope: str = "unknown"
    anchor_scope: str = "unknown"
    consolidation_scope: str = "unknown"
    source_time_utc: str | None = None
    publication_time_utc: str | None = None
    collected_at_utc: str | None = None
    available_at_utc: str | None = None
    revision_time_utc: str | None = None
    event_kind: str = "observation"
    evidence_class: str = "historical_timestamp_unknown"
    segment: str | None = None
    provenance: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class FilingEvidenceRecord:
    """Immutable statutory filing term & financial evidence record."""

    filing_id: str
    canonical_ipo_id: str
    issuer_name: str
    filing_stage: str
    filing_type: str
    published_at_utc: str | None
    available_at_utc: str | None
    source_url: str | None
    manifest_sha256: str | None
    pdf_sha256: str | None
    revision: int = 1
    terms: dict[str, Any] = field(default_factory=dict)
    financials: dict[str, Any] = field(default_factory=dict)
    page_evidence: dict[str, int] = field(default_factory=dict)
    transcription_mode: str = "operator_transcribed"
    independently_verified: bool = False
    evidence_class: str = "local_operator_import"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class FeatureProvenance:
    """Lineage and availability trace for one derived model input feature."""

    feature_name: str
    value: float | str | bool | None
    input_observation_ids: tuple[str, ...] = ()
    provider: str = ""
    exchange_scope: str = ""
    calculation_version: str = CODE_VERSION
    cutoff_utc: str | None = None
    first_available_utc: str | None = None
    formula: str = ""
    missing_reason: str | None = None
    eligible: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PredictionCutoffSpec:
    """Resolved prediction cutoff in IST and UTC for one IPO window."""

    canonical_ipo_id: str
    window: str
    session_date_ist: str | None
    cutoff_ist: str | None
    cutoff_utc: str | None
    bidding_days: int | None
    available: bool
    skip_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class OutcomeLabel:
    """Audited listing outcome record (kept strictly separate from features)."""

    canonical_ipo_id: str
    list_open_gain_pct: float | None
    list_close_gain_pct: float | None
    list_high_gain_pct: float | None
    list_low_gain_pct: float | None
    open_label_status: str
    open_label_reason: str
    selected_exchange: str | None
    is_disputed: bool
    is_quarantined: bool
    outcome_available_utc: str | None
    label_source: str = "audited_parquet"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class EligibilityDecision:
    """Per-(IPO, variant, window) eligibility and explicit abstention verdict."""

    canonical_ipo_id: str
    variant: str
    window: str
    eligible: bool
    abstention_reasons: tuple[str, ...] = ()
    evidence_class: str = "unknown"
    cutoff_utc: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class QuarantineRecord:
    """Auditable record explaining why a candidate row, label, identity, or feature was quarantined."""

    record_id: str
    canonical_ipo_id: str
    scope: str
    reason_code: str
    detail: str
    source: str
    quarantined_at_utc: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TrainingExample:
    """Unified point-in-time record separating raw/normalized evidence, features, labels, and audit info."""

    canonical_ipo_id: str
    variant: str
    window: str
    cutoff: PredictionCutoffSpec
    identity: CanonicalIPOIdentity
    raw_evidence: dict[str, Any]
    normalized_evidence: dict[str, Any]
    features: dict[str, Any]
    feature_provenance: dict[str, FeatureProvenance]
    outcome: OutcomeLabel
    eligibility: EligibilityDecision
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DatasetQualityResult:
    """Machine-readable data integrity audit summary."""

    schema_version: str
    passed_checks: tuple[str, ...]
    failed_checks: tuple[str, ...]
    warning_checks: tuple[str, ...]
    quarantine_counts: dict[str, int]
    invalid_example_ids: tuple[str, ...]
    missingness_summary: dict[str, Any]
    statistical_diagnostics: dict[str, Any]
    eligible: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class LeakageAuditResult:
    """Machine-readable fail-closed leakage audit summary."""

    schema_version: str
    passed: bool
    passed_checks: tuple[str, ...]
    violations: tuple[dict[str, Any], ...]
    prohibited_columns_detected: tuple[str, ...]
    temporal_violation_count: int
    target_violation_count: int
    lineage_violation_count: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CoverageReport:
    """Variant-level coverage calculated strictly on unique IPO listing events."""

    variant: str
    semantics_established: bool
    total_unique_ipos: int
    eligible_unique_ipos: int
    mainboard_eligible: int
    sme_eligible: int
    earliest_date: str | None
    latest_date: str | None
    coverage_by_year: dict[str, int]
    coverage_by_window: dict[str, int]
    coverage_by_exchange: dict[str, int]
    outcome_counts: dict[str, int]
    feature_completeness: dict[str, float | None]
    quarantine_count: int
    effective_sample_size: int
    independent_listing_events: int
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TrainingReadinessDecision:
    """Explicit readiness decision per candidate dataset variant."""

    variant: str
    readiness_state: str
    ready_for_benchmarking: bool
    blocker_reason_codes: tuple[str, ...]
    proposed_criteria: dict[str, Any]
    sensitivity_notes: tuple[str, ...]
    recommended_acquisitions: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DatasetManifest:
    """Immutable manifest separating deterministic content hashes from run metadata."""

    schema_version: str
    dataset_version: str
    dataset_variant: str
    code_version: str
    config_fingerprint: str
    content_hash: str
    built_at_utc: str
    data_availability_cutoff_utc: str | None
    source_fingerprints: dict[str, str]
    input_row_counts: dict[str, int]
    output_row_counts: dict[str, int]
    feature_order: tuple[str, ...]
    evidence_class_counts: dict[str, int]
    artifact_checksums: dict[str, str]
    training_readiness_by_variant: dict[str, str]
    protected_artifacts_modified: bool = False
    promotion_decision: str = "none"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
