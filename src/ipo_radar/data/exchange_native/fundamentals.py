"""Point-in-time prospectus filing selection, financial normalization, and structural/fundamental features (Task 09A.4).

This module is strictly offline and backward-compatible with Task 08G.4 manifest v1 records
(`ipo_radar.live.filing_import`) as well as extended v2 financial blocks. All monetary flow/stock
features normalize cleanly to `INR_millions` (`1e6`) or `INR`, refuse silent annualization of
partial periods, refuse mixing periods or consolidation bases across ratios, forbid `issue_price`
before close, and refuse positive P/E ratios for loss-making firms.
"""
from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field
from datetime import date, datetime
from typing import Any

from ipo_radar.data.exchange_native.contracts import (
    CODE_VERSION,
    EVIDENCE_CLASSES,
    VALID_EXCHANGES,
    VALID_MARKETS,
    FeatureProvenance,
    FilingEvidenceRecord,
    ensure_aware_utc,
)

FILING_STAGE_MAP: dict[str, str] = {
    "DRHP": "draft",
    "RHP": "red_herring",
    "PROSPECTUS": "final",
    "ADDENDUM": "amendment",
    "HISTORICAL_METADATA": "historical_metadata",
    "draft": "draft",
    "red_herring": "red_herring",
    "final": "final",
    "amendment": "amendment",
    "historical_metadata": "historical_metadata",
}

STAGE_RANK: dict[str, int] = {
    "historical_metadata": 0,
    "draft": 1,
    "red_herring": 2,
    "final": 3,
    "amendment": 3,
}

RETROSPECTIVE_EVIDENCE_CLASSES: frozenset[str] = frozenset({
    "historical_final_only",
    "historical_timestamp_unknown",
})

PRE_CLOSE_WINDOWS: frozenset[str] = frozenset({"pre_open", "opening_day", "day1", "day2"})
POST_CLOSE_WINDOWS: frozenset[str] = frozenset({"close", "pre_listing"})
VALID_WINDOWS: frozenset[str] = PRE_CLOSE_WINDOWS | POST_CLOSE_WINDOWS

MONETARY_UNIT_TO_INR: dict[str, float] = {
    "INR": 1.0,
    "INR_lakh": 1e5,
    "INR_millions": 1e6,
    "INR_million": 1e6,
    "INR_crore": 1e7,
}

SHARE_UNIT_TO_SHARES: dict[str, float] = {
    "shares": 1.0,
    "shares_lakh": 1e5,
    "shares_millions": 1e6,
    "shares_million": 1e6,
    "shares_crore": 1e7,
}

PERCENT_UNITS: frozenset[str] = frozenset({"percent", "pct", "%"})
FRACTION_UNITS: frozenset[str] = frozenset({"fraction"})
RATIO_UNITS: frozenset[str] = frozenset({"ratio", "x", "times"})

ALLOWED_BASES: frozenset[str] = frozenset({"consolidated", "standalone"})
ALLOWED_EPS_BASES: frozenset[str] = frozenset({"basic", "diluted"})
ALLOWED_PERIOD_MONTHS: frozenset[int] = frozenset({3, 6, 9, 12})
ALLOWED_ACCOUNTING_STANDARDS: frozenset[str] = frozenset({"IND_AS", "IGAAP", "IFRS", "US_GAAP"})

MONETARY_FINANCIAL_METRICS: frozenset[str] = frozenset({
    "revenue",
    "pat",
    "ebitda",
    "ebit",
    "ocf",
    "net_worth",
    "total_assets",
    "borrowings",
    "capital_employed",
    "prior_revenue",
    "prior_pat",
})
PER_SHARE_FINANCIAL_METRICS: frozenset[str] = frozenset({"eps"})
PERCENT_FINANCIAL_METRICS: frozenset[str] = frozenset({
    "revenue_growth_pct",
    "pat_growth_pct",
    "ebitda_margin_pct",
    "pat_margin_pct",
    "roe_pct",
    "roce_pct",
    "promoter_holding_pre_pct",
})
RATIO_FINANCIAL_METRICS: frozenset[str] = frozenset({"debt_to_equity", "ocf_to_pat"})
ALLOWED_FINANCIAL_METRICS: frozenset[str] = (
    MONETARY_FINANCIAL_METRICS
    | PER_SHARE_FINANCIAL_METRICS
    | PERCENT_FINANCIAL_METRICS
    | RATIO_FINANCIAL_METRICS
)

FINANCIAL_METADATA_KEYS: frozenset[str] = frozenset({
    "schema_version",
    "reporting_period",
    "statement_date",
    "period_months",
    "basis",
    "audited",
    "source_document",
    "page",
    "unit",
    "percent_unit",
    "eps_basis",
    "accounting_standard",
    "annualized",
    "is_annualized",
    "metrics",
})

_REPORTING_PERIOD_RE = re.compile(
    r"^(?:(FY|CY)(\d{2,4})|(H[12]|Q[1-4]|3M|6M|9M)[_-]FY(\d{2,4}))$",
    re.IGNORECASE,
)


class FinancialValidationError(ValueError):
    """Raised when monetary units, period boundaries, or financial definitions are invalid."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class FilingSelectionResult:
    """Outcome of strict point-in-time statutory filing selection at a cutoff timestamp."""

    selected: FilingEvidenceRecord | None
    status: str
    eligible: bool
    reasons: tuple[str, ...] = ()
    eligible_filings: tuple[FilingEvidenceRecord, ...] = ()
    rejected_filings: tuple[dict[str, Any], ...] = ()
    conflicts: tuple[dict[str, Any], ...] = ()
    applied_filing_ids: tuple[str, ...] = ()
    future_excluded_count: int = 0
    is_retrospective_fallback: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class NormalizedFinancialBlock:
    """Normalized v2 financial statement block with period/basis/audit validation."""

    present: bool
    valid: bool
    reporting_period: str | None = None
    statement_date: str | None = None
    period_months: int | None = None
    is_partial_period: bool = False
    basis: str | None = None
    audited: bool | None = None
    source_document: str | None = None
    page: int | None = None
    eps_basis: str | None = None
    target_monetary_unit: str = "INR_millions"
    metrics: dict[str, dict[str, Any]] = field(default_factory=dict)
    rejection_reasons: tuple[str, ...] = ()
    rejected_metrics: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ExtractedFilingFeatures:
    """Derived structural, fundamental, and valuation features with per-feature provenance."""

    canonical_ipo_id: str
    filing_id: str
    window: str
    market: str
    price_reference_kind: str
    evidence_class: str
    is_retrospective: bool
    features: dict[str, Any]
    provenance: dict[str, FeatureProvenance]
    normalized_financials: NormalizedFinancialBlock
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _is_finite_number(value: Any) -> bool:
    return type(value) in {int, float} and math.isfinite(float(value))


def _is_positive_int(value: Any) -> bool:
    return type(value) is int and value > 0


def normalize_monetary_amount(
    value: Any,
    unit: str,
    *,
    target_unit: str = "INR_millions",
) -> float:
    """Convert an explicit INR / INR_lakh / INR_crore / INR_millions value into `target_unit`."""
    if not _is_finite_number(value):
        raise FinancialValidationError("invalid_numeric_value", f"expected finite number, got {value!r}")
    if unit not in MONETARY_UNIT_TO_INR:
        raise FinancialValidationError("unsupported_unit", f"unsupported monetary unit {unit!r}")
    if target_unit not in {"INR_millions", "INR"}:
        raise FinancialValidationError("unsupported_target_unit", f"unsupported target unit {target_unit!r}")
    inr_value = float(value) * MONETARY_UNIT_TO_INR[unit]
    return inr_value / 1e6 if target_unit == "INR_millions" else inr_value


def normalize_percentage_value(value: Any, unit: str) -> float:
    """Normalize `percent`/`pct`/`%` (0..100) or `fraction` (0..1) into percentage scale (0..100)."""
    if not _is_finite_number(value):
        raise FinancialValidationError("invalid_numeric_value", f"expected finite number, got {value!r}")
    if unit in PERCENT_UNITS:
        return float(value)
    if unit in FRACTION_UNITS:
        return float(value) * 100.0
    raise FinancialValidationError("unsupported_unit", f"unsupported percentage unit {unit!r}")


def normalize_share_count(value: Any, unit: str = "shares") -> float:
    """Normalize explicit share count units into raw share count."""
    if not _is_finite_number(value):
        raise FinancialValidationError("invalid_numeric_value", f"expected finite number, got {value!r}")
    if unit not in SHARE_UNIT_TO_SHARES:
        raise FinancialValidationError("unsupported_unit", f"unsupported share unit {unit!r}")
    return float(value) * SHARE_UNIT_TO_SHARES[unit]


def _parse_reporting_period(period: Any) -> tuple[str, int] | None:
    """Validate reporting period string and return `(canonical_label, expected_period_months)`."""
    if not isinstance(period, str):
        return None
    cleaned = period.strip().upper().replace("-", "_").replace(" ", "_")
    m = _REPORTING_PERIOD_RE.fullmatch(cleaned)
    if not m:
        return None
    full_prefix, full_yr, part_prefix, part_yr = m.groups()
    if full_prefix:
        return f"{full_prefix}{full_yr}", 12
    assert part_prefix is not None and part_yr is not None
    if part_prefix in {"H1", "H2", "6M"}:
        return f"{part_prefix}_FY{part_yr}", 6
    if part_prefix == "9M":
        return f"9M_FY{part_yr}", 9
    return f"{part_prefix}_FY{part_yr}", 3


def _extract_term_value_unit_page(
    term_name: str,
    raw_item: Any,
    page_evidence: Mapping[str, Any],
) -> tuple[Any, str | None, int | None, str | None]:
    """Parse either `{value, unit, page}` or scalar term entry; return `(value, unit, page, error)`."""
    ev_page = page_evidence.get(term_name)
    if isinstance(raw_item, Mapping):
        if "value" not in raw_item:
            return None, None, None, f"term {term_name!r} missing value"
        val = raw_item["value"]
        unit = raw_item.get("unit")
        page = raw_item.get("page", ev_page)
        if "page" in raw_item and term_name in page_evidence and raw_item["page"] != ev_page:
            return None, None, None, f"conflicting page evidence for {term_name!r}"
        return val, unit, page, None
    return raw_item, None, ev_page, None


def _is_retrospective_record(
    record: FilingEvidenceRecord,
    raw_mapping: Mapping[str, Any] | None = None,
) -> bool:
    if record.evidence_class in RETROSPECTIVE_EVIDENCE_CLASSES:
        return True
    if record.transcription_mode == "historical_metadata_retrospective":
        return True
    if raw_mapping is not None and bool(raw_mapping.get("is_retrospective") or raw_mapping.get("retrospective")):
        return True
    return False


def coerce_filing_record(raw: FilingEvidenceRecord | Mapping[str, Any]) -> FilingEvidenceRecord:
    """Convert a `FilingEvidenceRecord` or `filing_import` v1/v2 dict into a canonical `FilingEvidenceRecord`."""
    if isinstance(raw, FilingEvidenceRecord):
        stage = FILING_STAGE_MAP.get(raw.filing_stage) or FILING_STAGE_MAP.get(raw.filing_type)
        if stage is None:
            raise ValueError(f"unsupported filing_stage/filing_type: {raw.filing_stage!r}/{raw.filing_type!r}")
        return raw

    if not isinstance(raw, Mapping):
        raise TypeError(f"expected FilingEvidenceRecord or Mapping, got {type(raw).__name__}")

    raw_stage = raw.get("filing_stage") or raw.get("filing_type")
    stage = FILING_STAGE_MAP.get(str(raw_stage)) if raw_stage is not None else None
    if stage is None:
        raise ValueError(f"unsupported filing_stage/filing_type: {raw_stage!r}")

    filing_type = str(raw.get("filing_type") or {
        "draft": "DRHP",
        "red_herring": "RHP",
        "final": "PROSPECTUS",
        "amendment": "ADDENDUM",
        "historical_metadata": "HISTORICAL_METADATA",
    }[stage])

    ipo_id = str(raw.get("canonical_ipo_id") or raw.get("ipo_id") or "")
    issuer_name = str(raw.get("issuer_name") or "")
    manifest_sha = raw.get("manifest_sha256")
    pdf_sha = raw.get("pdf_sha256") or raw.get("sha256")
    revision = int(raw.get("revision", 1))
    filing_id = str(
        raw.get("filing_id")
        or (f"{ipo_id}:{filing_type}:rev{revision}:{manifest_sha[:12]}" if manifest_sha else f"{ipo_id}:{filing_type}:rev{revision}")
    )

    pub_raw = raw.get("published_at_utc") if "published_at_utc" in raw else raw.get("published_at")
    avail_raw = raw.get("available_at_utc") if "available_at_utc" in raw else raw.get("available_at")
    pub_dt = ensure_aware_utc(pub_raw, name="published_at_utc") if pub_raw is not None else None
    avail_dt = ensure_aware_utc(avail_raw, name="available_at_utc") if avail_raw is not None else None

    raw_terms = dict(raw.get("terms") if "terms" in raw else (raw.get("issue_terms") or {}))
    raw_page_ev = dict(raw.get("page_evidence") or {})
    merged_page_ev: dict[str, int] = {}
    for k, v in raw_page_ev.items():
        if _is_positive_int(v):
            merged_page_ev[str(k)] = v
    for k, item in raw_terms.items():
        if isinstance(item, Mapping) and _is_positive_int(item.get("page")):
            if str(k) not in merged_page_ev:
                merged_page_ev[str(k)] = int(item["page"])

    is_retro = bool(raw.get("is_retrospective") or raw.get("retrospective"))
    ev_class = str(
        raw.get("evidence_class")
        or ("historical_final_only" if (stage == "historical_metadata" and is_retro) else "local_operator_import")
    )
    if ev_class not in EVIDENCE_CLASSES:
        raise ValueError(f"invalid evidence_class: {ev_class!r}")

    transcription_mode = str(
        raw.get("transcription_mode")
        or raw.get("transcription")
        or ("historical_metadata_retrospective" if is_retro else "operator_transcribed")
    )
    independently_verified = bool(
        raw.get("independently_verified")
        if "independently_verified" in raw
        else raw.get("pdf_contents_independently_verified", False)
    )

    return FilingEvidenceRecord(
        filing_id=filing_id,
        canonical_ipo_id=ipo_id,
        issuer_name=issuer_name,
        filing_stage=stage,
        filing_type=filing_type,
        published_at_utc=pub_dt.isoformat(timespec="microseconds") if pub_dt is not None else None,
        available_at_utc=avail_dt.isoformat(timespec="microseconds") if avail_dt is not None else None,
        source_url=raw.get("source_url"),
        manifest_sha256=manifest_sha,
        pdf_sha256=pdf_sha,
        revision=revision,
        terms=raw_terms,
        financials=dict(raw.get("financials") or {}),
        page_evidence=merged_page_ev,
        transcription_mode=transcription_mode,
        independently_verified=independently_verified,
        evidence_class=ev_class,
    )


def build_historical_metadata_filing(
    *,
    canonical_ipo_id: str,
    issuer_name: str,
    terms: Mapping[str, Any],
    source_url: str | None = None,
    evidence_class: str = "historical_final_only",
    available_at_utc: datetime | str | None = None,
    published_at_utc: datetime | str | None = None,
    financials: Mapping[str, Any] | None = None,
) -> FilingEvidenceRecord:
    """Create an explicitly tagged retrospective historical metadata fallback record."""
    if evidence_class not in RETROSPECTIVE_EVIDENCE_CLASSES:
        raise ValueError(f"historical fallback evidence_class must be in {sorted(RETROSPECTIVE_EVIDENCE_CLASSES)}")
    pub_dt = ensure_aware_utc(published_at_utc, name="published_at_utc") if published_at_utc else None
    avail_dt = ensure_aware_utc(available_at_utc, name="available_at_utc") if available_at_utc else None
    return FilingEvidenceRecord(
        filing_id=f"{canonical_ipo_id}:HISTORICAL_METADATA",
        canonical_ipo_id=canonical_ipo_id,
        issuer_name=issuer_name,
        filing_stage="historical_metadata",
        filing_type="HISTORICAL_METADATA",
        published_at_utc=pub_dt.isoformat(timespec="microseconds") if pub_dt else None,
        available_at_utc=avail_dt.isoformat(timespec="microseconds") if avail_dt else None,
        source_url=source_url,
        manifest_sha256=None,
        pdf_sha256=None,
        revision=1,
        terms=dict(terms),
        financials=dict(financials or {}),
        page_evidence={},
        transcription_mode="historical_metadata_retrospective",
        independently_verified=False,
        evidence_class=evidence_class,
    )


def _canonical_term_for_conflict_check(term_name: str, raw_item: Any) -> Any:
    val = raw_item["value"] if isinstance(raw_item, Mapping) and "value" in raw_item else raw_item
    unit = raw_item.get("unit") if isinstance(raw_item, Mapping) else None
    if unit in MONETARY_UNIT_TO_INR and _is_finite_number(val):
        return round(normalize_monetary_amount(val, unit, target_unit="INR_millions"), 9)
    if unit in SHARE_UNIT_TO_SHARES and _is_finite_number(val):
        return round(normalize_share_count(val, unit), 6)
    if unit in PERCENT_UNITS | FRACTION_UNITS and _is_finite_number(val):
        return round(normalize_percentage_value(val, unit), 9)
    if _is_finite_number(val):
        return round(float(val), 9)
    return val


def _validate_page_evidence(record: FilingEvidenceRecord) -> str | None:
    """Validate page evidence for all terms and optional financial block."""
    for term_name, raw_item in record.terms.items():
        if str(term_name).startswith("_"):
            continue
        _, _, page, err = _extract_term_value_unit_page(str(term_name), raw_item, record.page_evidence)
        if err is not None:
            return err
        if not _is_positive_int(page):
            return f"missing or invalid page evidence for term {term_name!r}"
    if record.financials:
        norm = normalize_financial_block(record.financials, require_page_evidence=True)
        if not norm.valid and any("page_evidence" in r for r in norm.rejection_reasons):
            return "missing or invalid page evidence in financials block"
    return None


def _merge_filing_with_amendments(
    base: FilingEvidenceRecord,
    amendments: list[FilingEvidenceRecord],
) -> tuple[FilingEvidenceRecord, tuple[str, ...]]:
    """Overlay chronological amendments onto a base filing without mutating inputs."""
    if not amendments:
        return base, (base.filing_id,)
    merged_terms = dict(base.terms)
    merged_pages = dict(base.page_evidence)
    merged_financials = dict(base.financials)
    applied_ids = [base.filing_id]
    latest = base
    for amend in amendments:
        applied_ids.append(amend.filing_id)
        for k, v in amend.terms.items():
            merged_terms[k] = v
            if k in amend.page_evidence:
                merged_pages[k] = amend.page_evidence[k]
            elif isinstance(v, Mapping) and _is_positive_int(v.get("page")):
                merged_pages[k] = int(v["page"])
        if amend.financials:
            merged_financials.update(amend.financials)
        latest = amend

    merged = FilingEvidenceRecord(
        filing_id=latest.filing_id,
        canonical_ipo_id=base.canonical_ipo_id,
        issuer_name=base.issuer_name,
        filing_stage=latest.filing_stage,
        filing_type=latest.filing_type,
        published_at_utc=latest.published_at_utc,
        available_at_utc=latest.available_at_utc,
        source_url=latest.source_url or base.source_url,
        manifest_sha256=latest.manifest_sha256,
        pdf_sha256=latest.pdf_sha256,
        revision=latest.revision,
        terms=merged_terms,
        financials=merged_financials,
        page_evidence=merged_pages,
        transcription_mode=latest.transcription_mode,
        independently_verified=base.independently_verified and latest.independently_verified,
        evidence_class=latest.evidence_class,
    )
    return merged, tuple(applied_ids)


def select_point_in_time_filing(
    filings: Iterable[FilingEvidenceRecord | Mapping[str, Any]],
    *,
    cutoff_utc: datetime | str,
    require_page_evidence: bool = True,
    allow_historical_fallback: bool = False,
) -> FilingSelectionResult:
    """Select the latest verified filing/amendment available at or before `cutoff_utc`.

    - Strictly requires `published_at_utc <= cutoff_utc` and `available_at_utc <= cutoff_utc`.
    - Refuses missing page evidence when `require_page_evidence=True`.
    - Refuses conflicting term values at identical `(filing_stage, published_at_utc)` unless
      explicitly resolved by a later eligible addendum or higher-stage filing.
    - Historical metadata fallback is used only when explicitly tagged retrospective AND
      `allow_historical_fallback=True` when no verified pre-issue filing is eligible.
    """
    cutoff = ensure_aware_utc(cutoff_utc, name="cutoff_utc")
    if cutoff is None:
        raise ValueError("cutoff_utc is required")

    eligible_statutory: list[FilingEvidenceRecord] = []
    historical_candidates: list[FilingEvidenceRecord] = []
    rejected: list[dict[str, Any]] = []
    future_excluded_count = 0

    for idx, raw in enumerate(filings):
        raw_map = raw if isinstance(raw, Mapping) else None
        try:
            record = coerce_filing_record(raw)
        except (TypeError, ValueError) as exc:
            rejected.append({"index": idx, "filing_id": None, "reason": "invalid_filing_record", "detail": str(exc)})
            continue

        is_retro = _is_retrospective_record(record, raw_map)
        if record.filing_stage == "historical_metadata" or is_retro:
            if not is_retro:
                rejected.append({
                    "index": idx,
                    "filing_id": record.filing_id,
                    "reason": "untagged_historical_metadata",
                    "detail": "historical metadata must be explicitly tagged as retrospective",
                })
                continue
            avail_dt = ensure_aware_utc(record.available_at_utc, name="available_at_utc") if record.available_at_utc else None
            if avail_dt is not None and avail_dt > cutoff:
                future_excluded_count += 1
                rejected.append({
                    "index": idx,
                    "filing_id": record.filing_id,
                    "reason": "post_cutoff_filing",
                    "detail": f"available_at_utc {record.available_at_utc} > cutoff_utc {cutoff.isoformat()}",
                })
                continue
            historical_candidates.append(record)
            continue

        pub_dt = ensure_aware_utc(record.published_at_utc, name="published_at_utc") if record.published_at_utc else None
        avail_dt = ensure_aware_utc(record.available_at_utc, name="available_at_utc") if record.available_at_utc else None
        if pub_dt is None or avail_dt is None:
            rejected.append({
                "index": idx,
                "filing_id": record.filing_id,
                "reason": "missing_filing_timestamps",
                "detail": "both published_at_utc and available_at_utc are required",
            })
            continue

        if pub_dt > cutoff or avail_dt > cutoff:
            future_excluded_count += 1
            rejected.append({
                "index": idx,
                "filing_id": record.filing_id,
                "reason": "post_cutoff_filing",
                "detail": f"published_at_utc={record.published_at_utc}, available_at_utc={record.available_at_utc} > cutoff={cutoff.isoformat()}",
            })
            continue

        if require_page_evidence:
            page_err = _validate_page_evidence(record)
            if page_err is not None:
                rejected.append({
                    "index": idx,
                    "filing_id": record.filing_id,
                    "reason": "missing_page_evidence",
                    "detail": page_err,
                })
                continue

        eligible_statutory.append(record)

    if not eligible_statutory:
        if allow_historical_fallback and historical_candidates:
            selected_hist = historical_candidates[-1]
            return FilingSelectionResult(
                selected=selected_hist,
                status="retrospective_fallback",
                eligible=True,
                reasons=("historical_metadata_retrospective_fallback",),
                eligible_filings=tuple(historical_candidates),
                rejected_filings=tuple(rejected),
                applied_filing_ids=(selected_hist.filing_id,),
                future_excluded_count=future_excluded_count,
                is_retrospective_fallback=True,
            )

        rejection_reasons = tuple(dict.fromkeys(r["reason"] for r in rejected))
        if "missing_page_evidence" in rejection_reasons:
            return FilingSelectionResult(
                selected=None,
                status="refused_missing_page_evidence",
                eligible=False,
                reasons=("missing_page_evidence",),
                rejected_filings=tuple(rejected),
                future_excluded_count=future_excluded_count,
            )
        return FilingSelectionResult(
            selected=None,
            status="no_eligible_filing",
            eligible=False,
            reasons=rejection_reasons or ("no_eligible_filing_before_cutoff",),
            rejected_filings=tuple(rejected),
            future_excluded_count=future_excluded_count,
        )

    # Check conflicting term values at identical (filing_stage, published_at_utc) without later resolution.
    grouped: dict[tuple[str, datetime], list[FilingEvidenceRecord]] = {}
    for rec in eligible_statutory:
        pub_dt = ensure_aware_utc(rec.published_at_utc, name="published_at_utc")
        assert pub_dt is not None
        grouped.setdefault((rec.filing_stage, pub_dt), []).append(rec)

    conflicts: list[dict[str, Any]] = []
    for (stage, group_pub_dt), recs in grouped.items():
        if len(recs) < 2:
            continue
        all_term_keys = sorted({str(k) for r in recs for k in r.terms.keys() if not str(k).startswith("_")})
        for term_key in all_term_keys:
            values_by_fid: list[tuple[str, Any]] = []
            for r in recs:
                if term_key in r.terms:
                    values_by_fid.append((r.filing_id, _canonical_term_for_conflict_check(term_key, r.terms[term_key])))
            distinct_vals = {repr(v) for _, v in values_by_fid}
            if len(distinct_vals) <= 1:
                continue
            # Check if a later eligible addendum or higher-stage filing resolves this term before cutoff.
            resolved_later = False
            group_rank = STAGE_RANK[stage]
            for later in eligible_statutory:
                later_pub_dt = ensure_aware_utc(later.published_at_utc, name="published_at_utc")
                assert later_pub_dt is not None
                if later_pub_dt <= group_pub_dt:
                    continue
                is_resolving_stage = (
                    later.filing_stage == "amendment"
                    or (STAGE_RANK[later.filing_stage] > group_rank)
                )
                if is_resolving_stage and term_key in later.terms:
                    resolved_later = True
                    break
            if not resolved_later:
                conflicts.append({
                    "filing_stage": stage,
                    "published_at_utc": group_pub_dt.isoformat(timespec="microseconds"),
                    "term": term_key,
                    "conflicting_values": [{"filing_id": fid, "value": val} for fid, val in values_by_fid],
                })

    if conflicts:
        return FilingSelectionResult(
            selected=None,
            status="refused_conflicting_filings",
            eligible=False,
            reasons=("conflicting_terms_at_identical_stage_timestamp",),
            eligible_filings=tuple(eligible_statutory),
            rejected_filings=tuple(rejected),
            conflicts=tuple(conflicts),
            future_excluded_count=future_excluded_count,
        )

    def _sort_key(rec: FilingEvidenceRecord) -> tuple[int, datetime, datetime, int]:
        pub_dt = ensure_aware_utc(rec.published_at_utc, name="published_at_utc")
        avail_dt = ensure_aware_utc(rec.available_at_utc, name="available_at_utc")
        assert pub_dt is not None and avail_dt is not None
        return (STAGE_RANK[rec.filing_stage], pub_dt, avail_dt, rec.revision)

    base_filings = [r for r in eligible_statutory if r.filing_stage != "amendment"]
    amendments = [r for r in eligible_statutory if r.filing_stage == "amendment"]

    if base_filings:
        base = max(base_filings, key=_sort_key)
        base_pub = ensure_aware_utc(base.published_at_utc, name="published_at_utc")
        base_avail = ensure_aware_utc(base.available_at_utc, name="available_at_utc")
        assert base_pub is not None and base_avail is not None
        applicable_amendments = sorted(
            [
                a for a in amendments
                if (
                    ensure_aware_utc(a.published_at_utc, name="published_at_utc"),
                    ensure_aware_utc(a.available_at_utc, name="available_at_utc"),
                    a.revision,
                ) >= (base_pub, base_avail, base.revision)
            ],
            key=_sort_key,
        )
        selected_rec, applied_ids = _merge_filing_with_amendments(base, applicable_amendments)
    else:
        sorted_amends = sorted(amendments, key=_sort_key)
        selected_rec, applied_ids = _merge_filing_with_amendments(sorted_amends[0], sorted_amends[1:])

    return FilingSelectionResult(
        selected=selected_rec,
        status="selected",
        eligible=True,
        eligible_filings=tuple(eligible_statutory),
        rejected_filings=tuple(rejected),
        applied_filing_ids=applied_ids,
        future_excluded_count=future_excluded_count,
        is_retrospective_fallback=False,
    )


def normalize_financial_block(
    financials: Mapping[str, Any] | None,
    *,
    require_page_evidence: bool = True,
    target_monetary_unit: str = "INR_millions",
) -> NormalizedFinancialBlock:
    """Validate and normalize an optional v2 financial block into canonical units and metadata.

    - Empty or None input returns `present=False, valid=True` for v1 backward compatibility.
    - Normalizes `INR`, `INR_lakh` (`1e5`), `INR_crore` (`1e7`) to `INR_millions` (`1e6`) or `INR`.
    - Normalizes `percent`/`pct`/`%` vs `fraction` to percentage scale.
    - Refuses silent annualization of partial periods (`period_months` in `{3, 6, 9}`) and
      refuses mismatched reporting periods, consolidation bases, or unsupported definitions.
    """
    if target_monetary_unit not in {"INR_millions", "INR"}:
        raise FinancialValidationError("unsupported_target_unit", f"unsupported target_monetary_unit: {target_monetary_unit!r}")

    if not financials:
        return NormalizedFinancialBlock(
            present=False,
            valid=True,
            target_monetary_unit=target_monetary_unit,
        )

    if not isinstance(financials, Mapping):
        return NormalizedFinancialBlock(
            present=True,
            valid=False,
            target_monetary_unit=target_monetary_unit,
            rejection_reasons=("invalid_financial_block_type",),
        )

    reasons: list[str] = []
    rejected_metrics: dict[str, str] = {}

    if financials.get("annualized") is True or financials.get("is_annualized") is True:
        reasons.append("silent_annualization_refused")

    acct_std = financials.get("accounting_standard")
    if acct_std is not None and str(acct_std).upper() not in ALLOWED_ACCOUNTING_STANDARDS:
        reasons.append("unsupported_financial_definition")

    raw_period = financials.get("reporting_period")
    parsed_period = _parse_reporting_period(raw_period)
    if parsed_period is None:
        reasons.append("invalid_reporting_period")
        reporting_period = None
        expected_pm = None
    else:
        reporting_period, expected_pm = parsed_period

    raw_stmt_date = financials.get("statement_date")
    statement_date: str | None = None
    if not isinstance(raw_stmt_date, str):
        reasons.append("invalid_statement_date")
    else:
        try:
            statement_date = date.fromisoformat(raw_stmt_date.strip()).isoformat()
        except ValueError:
            reasons.append("invalid_statement_date")

    raw_pm = financials.get("period_months")
    period_months: int | None = raw_pm if type(raw_pm) is int and raw_pm in ALLOWED_PERIOD_MONTHS else None
    if period_months is None:
        reasons.append("invalid_period_months")
    elif expected_pm is not None and period_months != expected_pm:
        reasons.append("reporting_period_months_mismatch")

    raw_basis = financials.get("basis")
    basis: str | None = raw_basis.strip().lower() if isinstance(raw_basis, str) else None
    if basis not in ALLOWED_BASES:
        reasons.append("unsupported_basis")
        basis = None

    raw_audited = financials.get("audited")
    audited: bool | None = raw_audited if type(raw_audited) is bool else None
    if audited is None:
        reasons.append("invalid_audited_flag")

    raw_src = financials.get("source_document")
    source_document: str | None = raw_src.strip() if isinstance(raw_src, str) and raw_src.strip() else None
    if source_document is None:
        reasons.append("missing_source_document")

    raw_page = financials.get("page")
    block_page: int | None = int(raw_page) if _is_positive_int(raw_page) else None
    if raw_page is not None and block_page is None:
        reasons.append("invalid_page_evidence")

    raw_eps_basis = financials.get("eps_basis")
    eps_basis: str | None = None
    if raw_eps_basis is not None:
        cand_eps = str(raw_eps_basis).strip().lower()
        if cand_eps not in ALLOWED_EPS_BASES:
            reasons.append("unsupported_eps_basis")
        else:
            eps_basis = cand_eps

    default_unit = financials.get("unit")
    default_pct_unit = financials.get("percent_unit", "percent")

    # Collect metric entries from either `financials["metrics"]` or top-level keys outside metadata.
    raw_metrics: dict[str, Any] = {}
    if "metrics" in financials:
        if not isinstance(financials["metrics"], Mapping):
            reasons.append("invalid_metrics_mapping")
        else:
            for k, v in financials["metrics"].items():
                raw_metrics[str(k)] = v

    for k, v in financials.items():
        if k in FINANCIAL_METADATA_KEYS:
            continue
        if k in raw_metrics:
            reasons.append("duplicate_metric_definition")
            rejected_metrics[str(k)] = "duplicate_metric_definition"
            continue
        raw_metrics[str(k)] = v

    normalized_metrics: dict[str, dict[str, Any]] = {}
    for metric_name, item in raw_metrics.items():
        if metric_name not in ALLOWED_FINANCIAL_METRICS:
            reasons.append("unsupported_financial_definition")
            rejected_metrics[metric_name] = "unsupported_financial_definition"
            continue

        if isinstance(item, Mapping):
            if item.get("annualized") is True or item.get("is_annualized") is True:
                reasons.append("silent_annualization_refused")
                rejected_metrics[metric_name] = "silent_annualization_refused"
                continue
            if "value" not in item:
                reasons.append("invalid_metric_entry")
                rejected_metrics[metric_name] = "missing_value"
                continue
            val = item["value"]
            if val is None:
                continue
            m_unit = item.get("unit", default_unit if metric_name in MONETARY_FINANCIAL_METRICS else (
                "INR" if metric_name in PER_SHARE_FINANCIAL_METRICS else (
                    default_pct_unit if metric_name in PERCENT_FINANCIAL_METRICS else "ratio"
                )
            ))
            m_page = item.get("page", block_page)
            m_basis = str(item.get("basis", basis or "")).strip().lower() if (item.get("basis") or basis) else None
            m_period_raw = item.get("reporting_period", reporting_period)
            m_pm = item.get("period_months", period_months)
            m_audited = item.get("audited", audited)
            m_src = item.get("source_document", source_document)
            m_eps_basis = item.get("eps_basis", eps_basis)
        else:
            if item is None:
                continue
            val = item
            m_unit = default_unit if metric_name in MONETARY_FINANCIAL_METRICS else (
                "INR" if metric_name in PER_SHARE_FINANCIAL_METRICS else (
                    default_pct_unit if metric_name in PERCENT_FINANCIAL_METRICS else "ratio"
                )
            )
            m_page = block_page
            m_basis = basis
            m_period_raw = reporting_period
            m_pm = period_months
            m_audited = audited
            m_src = source_document
            m_eps_basis = eps_basis

        if require_page_evidence and not _is_positive_int(m_page):
            reasons.append("missing_page_evidence")
            rejected_metrics[metric_name] = "missing_page_evidence"
            continue

        if m_basis not in ALLOWED_BASES:
            reasons.append("unsupported_basis")
            rejected_metrics[metric_name] = "unsupported_basis"
            continue

        if basis is not None and m_basis != basis:
            reasons.append("basis_mismatch")
            rejected_metrics[metric_name] = "basis_mismatch"
            continue

        parsed_m_period = _parse_reporting_period(m_period_raw)
        if parsed_m_period is None or type(m_pm) is not int or m_pm not in ALLOWED_PERIOD_MONTHS or m_pm != parsed_m_period[1]:
            reasons.append("period_mismatch")
            rejected_metrics[metric_name] = "period_mismatch"
            continue

        m_period_label = parsed_m_period[0]
        is_prior = metric_name in {"prior_revenue", "prior_pat"}
        if not is_prior and reporting_period is not None and (m_period_label != reporting_period or m_pm != period_months):
            reasons.append("period_mismatch")
            rejected_metrics[metric_name] = "period_mismatch"
            continue
        if is_prior and (period_months is not None and m_pm != period_months):
            reasons.append("period_mismatch")
            rejected_metrics[metric_name] = "prior_period_months_mismatch"
            continue

        if metric_name == "eps":
            if m_eps_basis is None or str(m_eps_basis).strip().lower() not in ALLOWED_EPS_BASES:
                reasons.append("missing_or_unsupported_eps_basis")
                rejected_metrics[metric_name] = "missing_or_unsupported_eps_basis"
                continue
            m_eps_basis = str(m_eps_basis).strip().lower()
            eps_basis = eps_basis or m_eps_basis

        if not _is_finite_number(val):
            reasons.append("invalid_numeric_value")
            rejected_metrics[metric_name] = "invalid_numeric_value"
            continue

        try:
            if metric_name in MONETARY_FINANCIAL_METRICS:
                if not isinstance(m_unit, str):
                    raise FinancialValidationError("missing_unit", f"monetary metric {metric_name!r} requires explicit unit")
                norm_val = normalize_monetary_amount(val, m_unit, target_unit=target_monetary_unit)
                norm_unit = target_monetary_unit
            elif metric_name in PER_SHARE_FINANCIAL_METRICS:
                if m_unit not in {"INR", "INR_per_share"}:
                    raise FinancialValidationError("unsupported_unit", f"unsupported per-share unit {m_unit!r}")
                norm_val = float(val)
                norm_unit = "INR"
            elif metric_name in PERCENT_FINANCIAL_METRICS:
                if not isinstance(m_unit, str):
                    raise FinancialValidationError("unsupported_unit", f"missing percentage unit for {metric_name!r}")
                norm_val = normalize_percentage_value(val, m_unit)
                norm_unit = "percent"
            else:
                if m_unit not in RATIO_UNITS:
                    raise FinancialValidationError("unsupported_unit", f"unsupported ratio unit {m_unit!r}")
                norm_val = float(val)
                norm_unit = "ratio"
        except FinancialValidationError as exc:
            reasons.append(exc.code)
            rejected_metrics[metric_name] = exc.code
            continue

        normalized_metrics[metric_name] = {
            "value": norm_val,
            "unit": norm_unit,
            "reporting_period": m_period_label,
            "period_months": m_pm,
            "basis": m_basis,
            "audited": m_audited,
            "source_document": m_src,
            "page": int(m_page) if _is_positive_int(m_page) else None,
            **({"eps_basis": m_eps_basis} if metric_name == "eps" else {}),
        }

    if require_page_evidence and block_page is None and not normalized_metrics and raw_metrics:
        if "missing_page_evidence" not in reasons:
            reasons.append("missing_page_evidence")

    dedup_reasons = tuple(dict.fromkeys(reasons))
    return NormalizedFinancialBlock(
        present=True,
        valid=(len(dedup_reasons) == 0),
        reporting_period=reporting_period,
        statement_date=statement_date,
        period_months=period_months,
        is_partial_period=(period_months is not None and period_months != 12),
        basis=basis,
        audited=audited,
        source_document=source_document,
        page=block_page,
        eps_basis=eps_basis,
        target_monetary_unit=target_monetary_unit,
        metrics=normalized_metrics,
        rejection_reasons=dedup_reasons,
        rejected_metrics=rejected_metrics,
    )


def _extract_structural_terms(
    record: FilingEvidenceRecord,
    *,
    require_page_evidence: bool,
) -> tuple[dict[str, Any], dict[str, str], list[str]]:
    """Normalize structural issue terms into canonical units (`INR`, `INR_millions`, `shares`, `%`)."""
    out: dict[str, Any] = {}
    errors: dict[str, str] = {}
    warnings: list[str] = []

    monetary_term_map = {
        "issue_size": "issue_size_m",
        "fresh_issue": "fresh_issue_m",
        "offer_for_sale": "ofs_m",
    }
    price_terms = ("price_band_low", "price_band_high", "issue_price", "face_value")
    share_terms = ("lot_size", "shares_offered", "fresh_issue_shares", "qib_shares", "nii_shares", "retail_shares")
    pct_terms = ("qib_allocation_pct", "nii_allocation_pct", "retail_allocation_pct", "fresh_issue_pct", "ofs_pct")
    meta_terms = ("listing_exchange", "exchange", "issue_type", "industry", "sector")

    for term_name, raw_item in record.terms.items():
        if str(term_name).startswith("_"):
            continue
        val, unit, page, err = _extract_term_value_unit_page(str(term_name), raw_item, record.page_evidence)
        if err is not None:
            errors[str(term_name)] = err
            continue
        if require_page_evidence and not _is_positive_int(page):
            errors[str(term_name)] = "missing_page_evidence"
            continue
        if val is None:
            continue

        if term_name in monetary_term_map:
            target_key = monetary_term_map[term_name]
            u = unit or "INR"
            try:
                v = normalize_monetary_amount(val, u, target_unit="INR_millions")
            except FinancialValidationError as exc:
                errors[target_key] = exc.code
                continue
            if v < 0 or (term_name == "issue_size" and v <= 0):
                errors[target_key] = "non_positive_value"
                continue
            out[target_key] = v
        elif term_name in price_terms:
            u = unit or "INR"
            if u != "INR" or not _is_finite_number(val) or float(val) <= 0:
                errors[term_name] = "invalid_price_or_unit"
                continue
            out[term_name] = float(val)
        elif term_name in share_terms:
            u = unit or "shares"
            try:
                v = normalize_share_count(val, u)
            except FinancialValidationError as exc:
                errors[term_name] = exc.code
                continue
            if v <= 0:
                errors[term_name] = "non_positive_share_count"
                continue
            out[term_name] = v
        elif term_name in pct_terms:
            u = unit or "percent"
            try:
                v = normalize_percentage_value(val, u)
            except FinancialValidationError as exc:
                errors[term_name] = exc.code
                continue
            if not (0.0 <= v <= 100.0):
                errors[term_name] = "percentage_out_of_bounds"
                continue
            out[term_name] = v
        elif term_name in meta_terms:
            key = "listing_exchange" if term_name in {"listing_exchange", "exchange"} else (
                "industry" if term_name in {"industry", "sector"} else term_name
            )
            out[key] = str(val).strip()
        elif term_name in {"pre_issue_shares", "post_issue_shares"}:
            u = unit or "shares"
            try:
                v = normalize_share_count(val, u)
            except FinancialValidationError as exc:
                errors[term_name] = exc.code
                continue
            if v <= 0:
                errors[term_name] = "non_positive_share_count"
                continue
            out[term_name] = v

    # Map price_band_low/high -> price_low/price_high
    if "price_band_low" in out:
        out["price_low"] = out.pop("price_band_low")
    if "price_band_high" in out:
        out["price_high"] = out.pop("price_band_high")
    if "price_low" in out and "price_high" in out and out["price_low"] > out["price_high"]:
        warnings.append("invalid_price_band_order")
        errors["price_low"] = "price_low_exceeds_price_high"
        errors["price_high"] = "price_low_exceeds_price_high"
        out.pop("price_low")
        out.pop("price_high")

    return out, errors, warnings


def extract_structural_and_fundamental_features(
    filing: FilingEvidenceRecord | Mapping[str, Any],
    *,
    window: str,
    market: str,
    pre_issue_shares: float | int | None = None,
    post_issue_shares: float | int | None = None,
    cutoff_utc: datetime | str | None = None,
    require_page_evidence: bool = True,
) -> ExtractedFilingFeatures:
    """Extract structural, fundamental, and valuation features with strict leakage & denominator guards."""
    if window not in VALID_WINDOWS:
        raise ValueError(f"unsupported window {window!r}; expected one of {sorted(VALID_WINDOWS)}")
    if market not in VALID_MARKETS:
        raise ValueError(f"unsupported market {market!r}; expected one of {VALID_MARKETS}")

    raw_map = filing if isinstance(filing, Mapping) else None
    record = coerce_filing_record(filing)
    is_retro = _is_retrospective_record(record, raw_map)

    if cutoff_utc is not None:
        cutoff = ensure_aware_utc(cutoff_utc, name="cutoff_utc")
        assert cutoff is not None
        if not is_retro:
            pub_dt = ensure_aware_utc(record.published_at_utc, name="published_at_utc") if record.published_at_utc else None
            avail_dt = ensure_aware_utc(record.available_at_utc, name="available_at_utc") if record.available_at_utc else None
            if pub_dt is None or avail_dt is None or pub_dt > cutoff or avail_dt > cutoff:
                raise ValueError("filing timestamps missing or exceed cutoff_utc")

    cutoff_str = ensure_aware_utc(cutoff_utc, name="cutoff_utc").isoformat(timespec="microseconds") if cutoff_utc else None
    effective_page_req = require_page_evidence and not is_retro
    terms_norm, term_errors, warnings = _extract_structural_terms(record, require_page_evidence=effective_page_req)
    norm_fin = normalize_financial_block(record.financials, require_page_evidence=effective_page_req)
    if norm_fin.present and not norm_fin.valid:
        warnings.extend(norm_fin.rejection_reasons)

    # Resolve share counts carefully (never conflate pre_issue_shares with post_issue_shares)
    pre_shares: float | None = None
    post_shares: float | None = None
    if pre_issue_shares is not None:
        if not _is_finite_number(pre_issue_shares) or float(pre_issue_shares) <= 0:
            raise ValueError("pre_issue_shares must be positive finite")
        pre_shares = float(pre_issue_shares)
    elif "pre_issue_shares" in terms_norm:
        pre_shares = float(terms_norm["pre_issue_shares"])

    if post_issue_shares is not None:
        if not _is_finite_number(post_issue_shares) or float(post_issue_shares) <= 0:
            raise ValueError("post_issue_shares must be positive finite")
        post_shares = float(post_issue_shares)
    elif "post_issue_shares" in terms_norm:
        post_shares = float(terms_norm["post_issue_shares"])

    if pre_shares is not None and post_shares is not None and post_shares < pre_shares:
        warnings.append("post_issue_shares_less_than_pre_issue_shares")
        post_shares = None

    features: dict[str, Any] = {}
    provenance: dict[str, FeatureProvenance] = {}

    exchange_scope = str(terms_norm.get("listing_exchange") or market)
    provider_label = record.transcription_mode

    def _record_feat(
        name: str,
        value: float | str | bool | None,
        *,
        formula: str,
        missing_reason: str | None = None,
        eligible: bool | None = None,
    ) -> None:
        is_elig = (value is not None) if eligible is None else eligible
        features[name] = value
        provenance[name] = FeatureProvenance(
            feature_name=name,
            value=value,
            input_observation_ids=(record.filing_id,),
            provider=provider_label,
            exchange_scope=exchange_scope,
            calculation_version=CODE_VERSION,
            cutoff_utc=cutoff_str,
            first_available_utc=record.available_at_utc,
            formula=formula,
            missing_reason=None if is_elig else (missing_reason or "missing_source_value"),
            eligible=is_elig,
        )

    # ---- Price band & strict pre-close issue_price guard ----
    price_low = terms_norm.get("price_low")
    price_high = terms_norm.get("price_high")
    raw_issue_price = terms_norm.get("issue_price")

    _record_feat("price_low", price_low, formula="filing.terms.price_band_low [INR]", missing_reason=term_errors.get("price_low"))
    _record_feat("price_high", price_high, formula="filing.terms.price_band_high [INR]", missing_reason=term_errors.get("price_high"))

    if price_low is not None and price_high is not None and price_low > 0:
        midpoint = 0.5 * (price_low + price_high)
        band_width_pct = ((price_high - price_low) / price_low) * 100.0
    else:
        midpoint = None
        band_width_pct = None

    _record_feat("price_midpoint", midpoint, formula="0.5 * (price_low + price_high)")
    _record_feat("price_band_mid_proxy", midpoint, formula="0.5 * (price_low + price_high) [pre_close_proxy]")
    _record_feat("price_band_width_pct", band_width_pct, formula="((price_high - price_low) / price_low) * 100")

    if window in PRE_CLOSE_WINDOWS:
        # Strictly forbid issue_price before close
        _record_feat(
            "issue_price",
            None,
            formula="prohibited_before_close:use_price_band_mid_proxy",
            missing_reason="forbidden_before_close",
            eligible=False,
        )
        ref_price = midpoint
        price_ref_kind = "price_band_mid_proxy" if midpoint is not None else "missing"
    else:
        _record_feat(
            "issue_price",
            raw_issue_price,
            formula="filing.terms.issue_price [INR]",
            missing_reason=term_errors.get("issue_price"),
        )
        if raw_issue_price is not None:
            ref_price = raw_issue_price
            price_ref_kind = "issue_price"
        else:
            ref_price = midpoint
            price_ref_kind = "price_band_mid_proxy" if midpoint is not None else "missing"

    # ---- Structural issue sizes & splits ----
    issue_size_m = terms_norm.get("issue_size_m")
    fresh_issue_m = terms_norm.get("fresh_issue_m")
    ofs_m = terms_norm.get("ofs_m")
    if issue_size_m is None and fresh_issue_m is not None and ofs_m is not None:
        issue_size_m = fresh_issue_m + ofs_m
    if ofs_m is None and issue_size_m is not None and fresh_issue_m is not None and math.isclose(fresh_issue_m, issue_size_m, rel_tol=1e-6):
        ofs_m = 0.0
    if fresh_issue_m is None and issue_size_m is not None and ofs_m is not None and math.isclose(ofs_m, issue_size_m, rel_tol=1e-6):
        fresh_issue_m = 0.0

    fresh_pct = terms_norm.get("fresh_issue_pct")
    if fresh_pct is None and fresh_issue_m is not None and issue_size_m is not None and issue_size_m > 0:
        fresh_pct = (fresh_issue_m / issue_size_m) * 100.0
    ofs_pct = terms_norm.get("ofs_pct")
    if ofs_pct is None and ofs_m is not None and issue_size_m is not None and issue_size_m > 0:
        ofs_pct = (ofs_m / issue_size_m) * 100.0

    _record_feat("issue_size_m", issue_size_m, formula="issue_size [INR_millions]", missing_reason=term_errors.get("issue_size_m"))
    _record_feat("fresh_issue_m", fresh_issue_m, formula="fresh_issue [INR_millions]", missing_reason=term_errors.get("fresh_issue_m"))
    _record_feat("ofs_m", ofs_m, formula="offer_for_sale [INR_millions]", missing_reason=term_errors.get("ofs_m"))
    _record_feat("fresh_issue_pct", fresh_pct, formula="(fresh_issue_m / issue_size_m) * 100")
    _record_feat("ofs_pct", ofs_pct, formula="(ofs_m / issue_size_m) * 100")

    lot_size = terms_norm.get("lot_size")
    _record_feat("lot_size", lot_size, formula="filing.terms.lot_size [shares]", missing_reason=term_errors.get("lot_size"))

    min_app_price = price_high if price_high is not None else (raw_issue_price if window in POST_CLOSE_WINDOWS else None)
    min_app = lot_size * min_app_price if (lot_size is not None and lot_size > 0 and min_app_price is not None and min_app_price > 0) else None
    _record_feat("min_application_inr", min_app, formula="lot_size * price_high")
    _record_feat("face_value", terms_norm.get("face_value"), formula="filing.terms.face_value [INR]", missing_reason=term_errors.get("face_value"))

    shares_offered = terms_norm.get("shares_offered")
    shares_formula = "filing.terms.shares_offered [shares]"
    if shares_offered is None and issue_size_m is not None and issue_size_m > 0 and ref_price is not None and ref_price > 0:
        shares_offered = (issue_size_m * 1e6) / ref_price
        shares_formula = f"(issue_size_m * 1e6) / {price_ref_kind}"
    _record_feat("shares_offered", shares_offered, formula=shares_formula)

    # Category allocations
    for cat in ("qib", "nii", "retail"):
        cat_shares = terms_norm.get(f"{cat}_shares")
        cat_pct = terms_norm.get(f"{cat}_allocation_pct")
        if cat_pct is None and cat_shares is not None and shares_offered is not None and shares_offered > 0:
            cat_pct = (cat_shares / shares_offered) * 100.0
        elif cat_shares is None and cat_pct is not None and shares_offered is not None and shares_offered > 0:
            cat_shares = shares_offered * (cat_pct / 100.0)
        _record_feat(f"{cat}_shares", cat_shares, formula=f"{cat}_shares")
        _record_feat(f"{cat}_allocation_pct", cat_pct, formula=f"({cat}_shares / shares_offered) * 100")

    listing_ex = terms_norm.get("listing_exchange")
    if listing_ex is not None and not any(ex in listing_ex for ex in VALID_EXCHANGES):
        warnings.append("unrecognized_listing_exchange")
    _record_feat("market", market, formula="input.market")
    _record_feat("listing_exchange", listing_ex, formula="filing.terms.listing_exchange")
    _record_feat("issue_type", terms_norm.get("issue_type"), formula="filing.terms.issue_type")
    _record_feat("industry", terms_norm.get("industry"), formula="filing.terms.industry")

    # ---- Fundamentals (strictly gated on normalized block validity) ----
    fin_valid = norm_fin.present and norm_fin.valid
    fin_fail_reason = ";".join(norm_fin.rejection_reasons) if (norm_fin.present and not norm_fin.valid) else "no_financial_block"

    def _fin_metric(name: str) -> dict[str, Any] | None:
        if not fin_valid:
            return None
        return norm_fin.metrics.get(name)

    def _same_period_basis(m1: dict[str, Any] | None, m2: dict[str, Any] | None) -> bool:
        if m1 is None or m2 is None:
            return False
        return (
            m1["reporting_period"] == m2["reporting_period"]
            and m1["period_months"] == m2["period_months"]
            and m1["basis"] == m2["basis"]
        )

    rev_m_entry = _fin_metric("revenue")
    pat_m_entry = _fin_metric("pat")
    ebitda_m_entry = _fin_metric("ebitda")
    ebit_m_entry = _fin_metric("ebit")
    ocf_m_entry = _fin_metric("ocf")
    nw_m_entry = _fin_metric("net_worth")
    assets_m_entry = _fin_metric("total_assets")
    borrowings_m_entry = _fin_metric("borrowings")
    cap_emp_entry = _fin_metric("capital_employed")
    eps_entry = _fin_metric("eps")

    rev_m = rev_m_entry["value"] if rev_m_entry else None
    pat_m = pat_m_entry["value"] if pat_m_entry else None
    ebitda_m = ebitda_m_entry["value"] if ebitda_m_entry else None
    ocf_m = ocf_m_entry["value"] if ocf_m_entry else None
    nw_m = nw_m_entry["value"] if nw_m_entry else None
    assets_m = assets_m_entry["value"] if assets_m_entry else None
    borrowings_m = borrowings_m_entry["value"] if borrowings_m_entry else None
    eps_inr = eps_entry["value"] if eps_entry else None
    eps_basis = eps_entry.get("eps_basis") if eps_entry else (norm_fin.eps_basis if fin_valid else None)

    _record_feat("revenue_m", rev_m, formula="financials.revenue [INR_millions]", missing_reason=fin_fail_reason if not fin_valid else None)
    _record_feat("pat_m", pat_m, formula="financials.pat [INR_millions]", missing_reason=fin_fail_reason if not fin_valid else None)
    _record_feat("ebitda_m", ebitda_m, formula="financials.ebitda [INR_millions]", missing_reason=fin_fail_reason if not fin_valid else None)
    _record_feat("ocf_m", ocf_m, formula="financials.ocf [INR_millions]", missing_reason=fin_fail_reason if not fin_valid else None)
    _record_feat("net_worth_m", nw_m, formula="financials.net_worth [INR_millions]", missing_reason=fin_fail_reason if not fin_valid else None)
    _record_feat("total_assets_m", assets_m, formula="financials.total_assets [INR_millions]", missing_reason=fin_fail_reason if not fin_valid else None)
    _record_feat("borrowings_m", borrowings_m, formula="financials.borrowings [INR_millions]", missing_reason=fin_fail_reason if not fin_valid else None)
    _record_feat("eps_inr", eps_inr, formula=f"financials.eps [{eps_basis or 'unspecified'}]", missing_reason=fin_fail_reason if not fin_valid else None)
    _record_feat("eps_basis", eps_basis, formula="financials.eps_basis", missing_reason=fin_fail_reason if not fin_valid else None)

    # Growth rates (require matching period_months & basis when derived from prior_*)
    prior_rev_entry = _fin_metric("prior_revenue")
    rev_growth = _fin_metric("revenue_growth_pct")["value"] if _fin_metric("revenue_growth_pct") else None
    if rev_growth is None and rev_m_entry and prior_rev_entry:
        if rev_m_entry["period_months"] == prior_rev_entry["period_months"] and rev_m_entry["basis"] == prior_rev_entry["basis"]:
            if prior_rev_entry["value"] > 0:
                rev_growth = ((rev_m_entry["value"] - prior_rev_entry["value"]) / prior_rev_entry["value"]) * 100.0
    _record_feat("revenue_growth_pct", rev_growth, formula="((revenue_m - prior_revenue_m) / prior_revenue_m) * 100")

    prior_pat_entry = _fin_metric("prior_pat")
    pat_growth = _fin_metric("pat_growth_pct")["value"] if _fin_metric("pat_growth_pct") else None
    if pat_growth is None and pat_m_entry and prior_pat_entry:
        if pat_m_entry["period_months"] == prior_pat_entry["period_months"] and pat_m_entry["basis"] == prior_pat_entry["basis"]:
            if prior_pat_entry["value"] > 0:
                pat_growth = ((pat_m_entry["value"] - prior_pat_entry["value"]) / prior_pat_entry["value"]) * 100.0
    _record_feat("pat_growth_pct", pat_growth, formula="((pat_m - prior_pat_m) / prior_pat_m) * 100")

    # Margins (require matching period & basis and revenue > 0)
    ebitda_margin = _fin_metric("ebitda_margin_pct")["value"] if _fin_metric("ebitda_margin_pct") else None
    ebitda_margin_reason = None if fin_valid else fin_fail_reason
    if ebitda_margin is None and ebitda_m_entry and rev_m_entry:
        if not _same_period_basis(ebitda_m_entry, rev_m_entry):
            ebitda_margin_reason = "period_or_basis_mismatch"
        elif rev_m_entry["value"] <= 0:
            ebitda_margin_reason = "non_positive_revenue"
        else:
            ebitda_margin = (ebitda_m_entry["value"] / rev_m_entry["value"]) * 100.0
    _record_feat("ebitda_margin_pct", ebitda_margin, formula="(ebitda_m / revenue_m) * 100", missing_reason=ebitda_margin_reason)

    pat_margin = _fin_metric("pat_margin_pct")["value"] if _fin_metric("pat_margin_pct") else None
    pat_margin_reason = None if fin_valid else fin_fail_reason
    if pat_margin is None and pat_m_entry and rev_m_entry:
        if not _same_period_basis(pat_m_entry, rev_m_entry):
            pat_margin_reason = "period_or_basis_mismatch"
        elif rev_m_entry["value"] <= 0:
            pat_margin_reason = "non_positive_revenue"
        else:
            pat_margin = (pat_m_entry["value"] / rev_m_entry["value"]) * 100.0
    _record_feat("pat_margin_pct", pat_margin, formula="(pat_m / revenue_m) * 100", missing_reason=pat_margin_reason)

    # Annualized return metrics (ROE, ROCE — refuse partial period silent annualization!)
    is_full_year = fin_valid and (norm_fin.period_months == 12)
    roe_pct: float | None = None
    roe_reason: str | None = None if fin_valid else fin_fail_reason
    if fin_valid:
        if not is_full_year:
            roe_reason = "partial_period_no_silent_annualization"
        elif _fin_metric("roe_pct"):
            roe_pct = _fin_metric("roe_pct")["value"]  # type: ignore[index]
        elif pat_m_entry and nw_m_entry:
            if not _same_period_basis(pat_m_entry, nw_m_entry):
                roe_reason = "period_or_basis_mismatch"
            elif nw_m_entry["value"] <= 0:
                roe_reason = "non_positive_net_worth"
            else:
                roe_pct = (pat_m_entry["value"] / nw_m_entry["value"]) * 100.0
    _record_feat("roe_pct", roe_pct, formula="(pat_m / net_worth_m) * 100 [12m]", missing_reason=roe_reason)

    roce_pct: float | None = None
    roce_reason: str | None = None if fin_valid else fin_fail_reason
    if fin_valid:
        if not is_full_year:
            roce_reason = "partial_period_no_silent_annualization"
        elif _fin_metric("roce_pct"):
            roce_pct = _fin_metric("roce_pct")["value"]  # type: ignore[index]
        elif ebit_m_entry and cap_emp_entry:
            if not _same_period_basis(ebit_m_entry, cap_emp_entry):
                roce_reason = "period_or_basis_mismatch"
            elif cap_emp_entry["value"] <= 0:
                roce_reason = "non_positive_capital_employed"
            else:
                roce_pct = (ebit_m_entry["value"] / cap_emp_entry["value"]) * 100.0
    _record_feat("roce_pct", roce_pct, formula="(ebit_m / capital_employed_m) * 100 [12m]", missing_reason=roce_reason)

    # Leverage & cash conversion
    debt_to_equity = _fin_metric("debt_to_equity")["value"] if _fin_metric("debt_to_equity") else None
    dte_reason = None if fin_valid else fin_fail_reason
    if debt_to_equity is None and borrowings_m_entry and nw_m_entry:
        if not _same_period_basis(borrowings_m_entry, nw_m_entry):
            dte_reason = "period_or_basis_mismatch"
        elif nw_m_entry["value"] <= 0:
            dte_reason = "non_positive_net_worth"
        elif borrowings_m_entry["value"] < 0:
            dte_reason = "negative_borrowings"
        else:
            debt_to_equity = borrowings_m_entry["value"] / nw_m_entry["value"]
    _record_feat("debt_to_equity", debt_to_equity, formula="borrowings_m / net_worth_m", missing_reason=dte_reason)

    ocf_to_pat = _fin_metric("ocf_to_pat")["value"] if _fin_metric("ocf_to_pat") else None
    ocf_reason = None if fin_valid else fin_fail_reason
    if ocf_to_pat is not None and pat_m is not None and pat_m <= 0:
        ocf_to_pat = None
        ocf_reason = "non_positive_pat_denominator"
    elif ocf_to_pat is None and ocf_m_entry and pat_m_entry:
        if not _same_period_basis(ocf_m_entry, pat_m_entry):
            ocf_reason = "period_or_basis_mismatch"
        elif pat_m_entry["value"] <= 0:
            ocf_reason = "non_positive_pat_denominator"
        else:
            ocf_to_pat = ocf_m_entry["value"] / pat_m_entry["value"]
    _record_feat("ocf_to_pat", ocf_to_pat, formula="ocf_m / pat_m", missing_reason=ocf_reason)

    prom_pre = _fin_metric("promoter_holding_pre_pct")["value"] if _fin_metric("promoter_holding_pre_pct") else None
    _record_feat("promoter_holding_pre_pct", prom_pre, formula="financials.promoter_holding_pre_pct", missing_reason=fin_fail_reason if not fin_valid else None)

    # ---- Share count reconciliation (pre vs post issue shares) ----
    fresh_shares = terms_norm.get("fresh_issue_shares")
    if fresh_shares is None and fresh_issue_m is not None and ref_price is not None and ref_price > 0:
        fresh_shares = (fresh_issue_m * 1e6) / ref_price

    eff_post_shares = post_shares
    post_shares_formula = "post_issue_shares"
    if eff_post_shares is None and pre_shares is not None and fresh_shares is not None:
        eff_post_shares = pre_shares + fresh_shares
        post_shares_formula = "pre_issue_shares + fresh_issue_shares"

    eff_pre_shares = pre_shares
    if eff_pre_shares is None and post_shares is not None and fresh_shares is not None and fresh_shares <= post_shares:
        eff_pre_shares = post_shares - fresh_shares

    dilution_pct: float | None = None
    dilution_reason: str | None = None
    if eff_pre_shares is not None and eff_post_shares is not None and eff_post_shares > 0:
        dilution_pct = ((eff_post_shares - eff_pre_shares) / eff_post_shares) * 100.0
    elif fresh_shares is not None and eff_post_shares is not None and eff_post_shares > 0 and fresh_shares <= eff_post_shares:
        dilution_pct = (fresh_shares / eff_post_shares) * 100.0
    else:
        dilution_reason = "missing_pre_or_post_issue_shares"
    _record_feat("post_issue_dilution_pct", dilution_pct, formula="((post_issue_shares - pre_issue_shares) / post_issue_shares) * 100", missing_reason=dilution_reason)

    # ---- Valuations & strict loss-making / zero-denominator guards ----
    is_loss_making: float | None = None
    if (pat_m is not None and pat_m <= 0) or (eps_inr is not None and eps_inr <= 0):
        is_loss_making = 1.0
    elif (pat_m is not None and pat_m > 0) or (eps_inr is not None and eps_inr > 0):
        is_loss_making = 0.0
    _record_feat("is_loss_making", is_loss_making, formula="1.0 if (pat_m <= 0 or eps_inr <= 0) else 0.0", missing_reason=fin_fail_reason if not fin_valid else None)

    pe_ratio: float | None = None
    pe_reason: str | None = None if fin_valid else fin_fail_reason
    pe_formula = f"{price_ref_kind} / eps_inr"
    if fin_valid:
        if not is_full_year:
            pe_reason = "partial_period_no_silent_annualization"
        elif (pat_m is not None and pat_m <= 0) or (eps_inr is not None and eps_inr <= 0):
            pe_reason = "loss_making_or_non_positive_earnings"
        elif ref_price is None or ref_price <= 0:
            pe_reason = "missing_reference_price"
        elif eps_inr is not None and eps_inr > 0:
            pe_ratio = ref_price / eps_inr
        elif pat_m is not None and pat_m > 0 and eff_pre_shares is not None and eff_pre_shares > 0:
            pe_ratio = ((ref_price * eff_pre_shares) / 1e6) / pat_m
            pe_formula = f"(({price_ref_kind} * pre_issue_shares) / 1e6) / pat_m"
        else:
            pe_reason = "missing_eps_or_pre_issue_shares"
    _record_feat("pe_ratio", pe_ratio, formula=pe_formula, missing_reason=pe_reason)

    mcap_m: float | None = None
    mcap_reason: str | None = None
    if ref_price is None or ref_price <= 0:
        mcap_reason = "missing_reference_price"
    elif eff_post_shares is None or eff_post_shares <= 0:
        mcap_reason = "missing_post_issue_shares"
    else:
        mcap_m = (eff_post_shares * ref_price) / 1e6
    _record_feat("mcap_m", mcap_m, formula=f"({post_shares_formula} * {price_ref_kind}) / 1e6", missing_reason=mcap_reason)

    pb_ratio: float | None = None
    pb_reason: str | None = None if fin_valid else fin_fail_reason
    pb_formula = f"({price_ref_kind} * pre_issue_shares / 1e6) / net_worth_m"
    if fin_valid:
        if nw_m is None:
            pb_reason = "missing_net_worth"
        elif nw_m <= 0:
            pb_reason = "non_positive_net_worth"
        elif ref_price is None or ref_price <= 0:
            pb_reason = "missing_reference_price"
        elif eff_pre_shares is not None and eff_pre_shares > 0:
            pb_ratio = ((ref_price * eff_pre_shares) / 1e6) / nw_m
        elif mcap_m is not None and fresh_issue_m is not None and (nw_m + fresh_issue_m) > 0:
            pb_ratio = mcap_m / (nw_m + fresh_issue_m)
            pb_formula = "mcap_m / (net_worth_m + fresh_issue_m)"
        else:
            pb_reason = "missing_pre_issue_shares"
    _record_feat("pb_ratio", pb_ratio, formula=pb_formula, missing_reason=pb_reason)

    size_to_rev: float | None = None
    size_rev_reason: str | None = None if fin_valid else fin_fail_reason
    if fin_valid:
        if not is_full_year:
            size_rev_reason = "partial_period_no_silent_annualization"
        elif issue_size_m is None or issue_size_m <= 0:
            size_rev_reason = "missing_issue_size"
        elif rev_m is None:
            size_rev_reason = "missing_revenue"
        elif rev_m <= 0:
            size_rev_reason = "non_positive_revenue"
        else:
            size_to_rev = issue_size_m / rev_m
    _record_feat("size_to_revenue", size_to_rev, formula="issue_size_m / revenue_m [12m]", missing_reason=size_rev_reason)

    size_to_nw: float | None = None
    size_nw_reason: str | None = None if fin_valid else fin_fail_reason
    if fin_valid:
        if issue_size_m is None or issue_size_m <= 0:
            size_nw_reason = "missing_issue_size"
        elif nw_m is None:
            size_nw_reason = "missing_net_worth"
        elif nw_m <= 0:
            size_nw_reason = "non_positive_net_worth"
        else:
            size_to_nw = issue_size_m / nw_m
    _record_feat("size_to_net_worth", size_to_nw, formula="issue_size_m / net_worth_m", missing_reason=size_nw_reason)

    return ExtractedFilingFeatures(
        canonical_ipo_id=record.canonical_ipo_id,
        filing_id=record.filing_id,
        window=window,
        market=market,
        price_reference_kind=price_ref_kind,
        evidence_class=record.evidence_class,
        is_retrospective=is_retro,
        features=features,
        provenance=provenance,
        normalized_financials=norm_fin,
        warnings=tuple(dict.fromkeys(warnings)),
    )
