"""Task 08C — Listing Outcome Reconciliation, Immutable Outcome Ledger & Prediction Linkage.

Normalizes provider observations, resolves canonical IPO identity cleanly (ISIN, exchange
symbols, segment, issue windows, aliases), enforces historical audited exchange priority
(NSE > BSE > MCX-SX) and label verification (0.5% agreement tolerance, verified flat 0.0%,
OHLC sanity, Decimal return precision), stores append-only SHA-256 sealed outcome events,
quarantine records, manual review resolutions, and many-to-one prediction linkages without
ever modifying committed predictions or the historical audited dataset.
"""
from __future__ import annotations

import hmac
import json
import math
import sqlite3
import tempfile
import uuid
from collections.abc import Callable, Mapping, Sequence
from contextlib import closing
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ipo_radar import config
from ipo_radar.data import label_audit as LA
from ipo_radar.live import forecast_ledger as FL, keys, outcome_sources as OS
from ipo_radar.model import baselines as BL, cutoffs, features as F, prospective as PR
from ipo_radar.redact import redact_diagnostic, redact_mapping
from ipo_radar.schema import ALL_COLS

OUTCOME_SCHEMA_VERSION = 1
CALCULATION_POLICY_VERSION = "08c-outcome-v1"
PRICE_AGREEMENT_REL_TOL = 0.005

OUTCOME_MIGRATIONS_TABLE = "outcome_migrations"
OUTCOME_REGISTRY_TABLE = "outcome_ipo_registry"
OUTCOME_STATE_EVENTS_TABLE = "outcome_state_events"
OUTCOME_OBSERVATIONS_TABLE = "outcome_observations"
OUTCOME_EVENTS_TABLE = "listing_outcome_events"
OUTCOME_LINKS_TABLE = "prediction_outcome_links"
OUTCOME_QUARANTINE_TABLE = "listing_outcome_quarantine"
OUTCOME_QUARANTINE_RES_TABLE = "outcome_quarantine_resolutions"
OUTCOME_AUDIT_TABLE = "outcome_audit_events"

OUTCOME_ALL_TABLES = (
    OUTCOME_MIGRATIONS_TABLE,
    OUTCOME_REGISTRY_TABLE,
    OUTCOME_STATE_EVENTS_TABLE,
    OUTCOME_OBSERVATIONS_TABLE,
    OUTCOME_EVENTS_TABLE,
    OUTCOME_LINKS_TABLE,
    OUTCOME_QUARANTINE_TABLE,
    OUTCOME_QUARANTINE_RES_TABLE,
    OUTCOME_AUDIT_TABLE,
)

VALID_OUTCOME_LABEL_STATUSES = frozenset({
    LA.STATUS_VALID_NONZERO,
    LA.STATUS_VERIFIED_FLAT,
})

RECONCILIATION_STATES = (
    "AWAITING_LISTING",
    "LISTING_RESCHEDULED",
    "AWAITING_PRICE_DISCOVERY",
    "OUTCOME_OBSERVED",
    "OUTCOME_VERIFIED",
    "OUTCOME_QUARANTINED",
    "OUTCOME_REVISED",
    "FORECAST_LINKED",
    "LISTING_CANCELLED",
    "LISTING_SUSPENDED",
    "OUTCOME_UNAVAILABLE",
)

ALLOWED_RECONCILIATION_TRANSITIONS: dict[str, frozenset[str]] = {
    "AWAITING_LISTING": frozenset({
        "AWAITING_LISTING", "LISTING_RESCHEDULED", "AWAITING_PRICE_DISCOVERY",
        "OUTCOME_OBSERVED", "OUTCOME_VERIFIED", "OUTCOME_QUARANTINED",
        "LISTING_CANCELLED", "LISTING_SUSPENDED", "OUTCOME_UNAVAILABLE",
    }),
    "LISTING_RESCHEDULED": frozenset({
        "LISTING_RESCHEDULED", "AWAITING_PRICE_DISCOVERY", "OUTCOME_OBSERVED",
        "OUTCOME_VERIFIED", "OUTCOME_QUARANTINED", "LISTING_CANCELLED",
        "LISTING_SUSPENDED", "OUTCOME_UNAVAILABLE",
    }),
    "AWAITING_PRICE_DISCOVERY": frozenset({
        "AWAITING_PRICE_DISCOVERY", "LISTING_RESCHEDULED", "OUTCOME_OBSERVED",
        "OUTCOME_VERIFIED", "OUTCOME_QUARANTINED", "LISTING_CANCELLED",
        "LISTING_SUSPENDED", "OUTCOME_UNAVAILABLE",
    }),
    "OUTCOME_OBSERVED": frozenset({
        "OUTCOME_OBSERVED", "OUTCOME_VERIFIED", "OUTCOME_QUARANTINED",
        "AWAITING_PRICE_DISCOVERY", "LISTING_SUSPENDED", "OUTCOME_UNAVAILABLE",
    }),
    "OUTCOME_QUARANTINED": frozenset({
        "OUTCOME_QUARANTINED", "OUTCOME_VERIFIED", "OUTCOME_REVISED",
        "LISTING_CANCELLED", "LISTING_SUSPENDED", "OUTCOME_UNAVAILABLE",
    }),
    "OUTCOME_VERIFIED": frozenset({
        "OUTCOME_VERIFIED", "FORECAST_LINKED", "OUTCOME_REVISED",
        "OUTCOME_QUARANTINED", "LISTING_SUSPENDED",
    }),
    "FORECAST_LINKED": frozenset({
        "FORECAST_LINKED", "OUTCOME_REVISED", "OUTCOME_QUARANTINED",
    }),
    "OUTCOME_REVISED": frozenset({
        "OUTCOME_REVISED", "FORECAST_LINKED", "OUTCOME_QUARANTINED",
    }),
    "LISTING_SUSPENDED": frozenset({
        "LISTING_SUSPENDED", "AWAITING_PRICE_DISCOVERY", "LISTING_RESCHEDULED",
        "OUTCOME_OBSERVED", "OUTCOME_VERIFIED", "LISTING_CANCELLED", "OUTCOME_UNAVAILABLE",
    }),
    "LISTING_CANCELLED": frozenset({"LISTING_CANCELLED"}),
    "OUTCOME_UNAVAILABLE": frozenset({
        "OUTCOME_UNAVAILABLE", "LISTING_RESCHEDULED", "OUTCOME_OBSERVED",
        "OUTCOME_VERIFIED", "OUTCOME_QUARANTINED",
    }),
}

QUARANTINE_REASON_CODES = frozenset({
    "UNKNOWN_IPO_IDENTITY",
    "AMBIGUOUS_ALIAS",
    "EXCHANGE_MISMATCH",
    "MARKET_SEGMENT_MISMATCH",
    "SYMBOL_MISMATCH",
    "ISIN_MISMATCH",
    "MISSING_FINAL_ISSUE_PRICE",
    "MISSING_OPENING_PRICE",
    "INVALID_NUMERIC_VALUE",
    "INVALID_CURRENCY_OR_UNIT",
    "INVALID_OHLC",
    "PLACEHOLDER_ZERO",
    "CONFLICTING_OPENING_PRICES",
    "CONFLICTING_ISSUE_PRICES",
    "LISTING_DATE_MISMATCH",
    "UNKNOWN_TIMESTAMP_PROVENANCE",
    "OUTCOME_BEFORE_PREDICTION",
    "DUPLICATE_CONFLICT",
    "CORRUPT_FORECAST_RECORD",
    "UNVERIFIED_REVISION",
})

EXCHANGE_PRECEDENCE_FOR_OUTCOME = {
    "NSE": 0,
    "BSE": 1,
    "MCX-SX": 2,
}
_SOURCE_PRIORITY: dict[str, int] = {
    "nse": 0,
    "bse": 1,
    "exchange_announcements": 2,
    "authorized_historical": 3,
    "hf": 4,
    "chittorgarh": 5,
    "parquet_import": 6,
    "csv_import": 7,
    "synthetic": 8,
}
TRUSTED_AVAILABILITY_PROVENANCES = frozenset({
    "exchange_timestamp",
    "source_and_observed",
    "official_announcement",
    "validated_local_import",
    "synthetic",
    "observed_only",
})
INCOMPATIBLE_LINK_EXPERIMENT_STATUSES = frozenset({"DRAFT", "INVALIDATED"})


class OutcomeError(RuntimeError):
    """Base error for Task 08C outcome reconciliation."""


class OutcomeLinkageError(OutcomeError):
    """Raised when an explicit forecast linkage target does not exist or cannot be resolved."""


class OutcomeRevisionError(OutcomeError):
    """Raised on invalid, cyclical, unreasoned, or conflicting explicit outcome revision requests."""


class OutcomeStateError(OutcomeError):
    """Raised on invalid reconciliation state transitions."""


class OutcomeIntegrityError(OutcomeError):
    """Raised on SHA-256 checksum, SQL column parity, foreign key, or chain integrity violations."""


def validate_reconciliation_transition(current_state: str, target_state: str) -> None:
    if current_state not in RECONCILIATION_STATES:
        raise OutcomeStateError(f"unknown reconciliation state {current_state!r}")
    if target_state not in RECONCILIATION_STATES:
        raise OutcomeStateError(f"unknown target reconciliation state {target_state!r}")
    allowed = ALLOWED_RECONCILIATION_TRANSITIONS.get(current_state, frozenset())
    if target_state not in allowed:
        raise OutcomeStateError(f"invalid reconciliation transition {current_state!r} -> {target_state!r}")


def _utc_now(clock: Callable[[], datetime] | None = None, now_utc: datetime | None = None) -> datetime:
    if now_utc is not None:
        return cutoffs.normalize_utc(now_utc)
    if clock is not None:
        return cutoffs.normalize_utc(clock())
    return datetime.now(timezone.utc)


def _utc_iso(dt: datetime | None = None) -> str:
    return _utc_now(now_utc=dt).isoformat()


def _finite_pos(val: object) -> float | None:
    f = LA._finite_float(val)
    return f if (f is not None and f > 0.0) else None


def _rel_agree(a: float, b: float, tol: float = PRICE_AGREEMENT_REL_TOL) -> bool:
    scale = max(abs(a), abs(b))
    return scale == 0.0 or abs(a - b) <= tol * scale


def _all_pairwise_agree(values: Sequence[float], tol: float = PRICE_AGREEMENT_REL_TOL) -> bool:
    for i in range(len(values)):
        for j in range(i + 1, len(values)):
            if not _rel_agree(values[i], values[j], tol=tol):
                return False
    return True


def _quote_sort_key(obs: Mapping[str, Any], primary_ex: str) -> tuple[Any, ...]:
    ex = str(obs.get("exchange") or "")
    ex_rank = 0 if (primary_ex and ex == primary_ex) else (1 if ex == "" else 2)
    prov = str(obs.get("provider") or "").strip().lower()
    src_rank = _SOURCE_PRIORITY.get(prov, 20)
    return (
        ex_rank,
        src_rank,
        prov,
        ex,
        float(obs.get("final_issue_price") or 0.0),
        float(obs.get("px_open") or 0.0),
    )


# ---- Data Contracts ---------------------------------------------------------
@dataclass(frozen=True)
class IssueIdentityRef:
    """Canonical IPO identity metadata registered before or alongside outcome reconciliation."""

    canonical_ipo_id: str
    ipo_id: str
    company_name: str
    market_segment: str
    issue_exchange: str = ""
    symbol: str = ""
    exchange_symbols: dict[str, str] | None = None
    isin: str | None = None
    open_date: str | None = None
    close_date: str | None = None
    scheduled_listing_date: str | None = None
    final_issue_price: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class OutcomeQuote:
    """Convenience structured single-source outcome quote converted cleanly into NormalizedOutcomeObservation."""

    source: str
    issue_price: float | None
    px_open: float | None
    px_high: float | None = None
    px_low: float | None = None
    px_close: float | None = None
    px_exchange: str = ""
    issue_exchange: str = ""
    symbol: str = ""
    isin: str | None = None
    listing_date: date | str | None = None
    source_published_utc: datetime | str | None = None
    observed_at_utc: datetime | str | None = None
    actual_outcome_available_utc: datetime | str | None = None
    timestamp_provenance: str = "source_and_observed"
    currency: str = "INR"
    price_unit: str = "INR"
    listing_state_signal: str = "observed"
    canonical_ipo_id: str | None = None
    ipo_id: str | None = None
    company_name: str | None = None
    market_segment: str | None = None
    provider_record_id: str | None = None
    source_ref: str = ""


@dataclass(frozen=True)
class OutcomeSubmission:
    """Batch submission of source quotes targeting an IPO or committed `prediction_id`."""

    quotes: tuple[OutcomeQuote | OS.NormalizedOutcomeObservation, ...]
    prediction_id: str | None = None
    listing_date: date | str | None = None
    issue_exchange: str = ""
    canonical_ipo_id: str | None = None
    ipo_id: str | None = None
    company_name: str | None = None
    market_segment: str | None = None
    symbol: str = ""
    isin: str | None = None
    open_date: date | str | None = None
    close_date: date | str | None = None
    observed_at_utc: datetime | str | None = None
    idempotency_key: str | None = None
    allow_listing_date_reschedule: bool = False
    allow_unverified_secondary_fallback: bool = False


@dataclass(frozen=True)
class OutcomeRegistryRecord:
    """Immutable registered IPO identity record."""

    canonical_ipo_id: str
    ipo_id: str
    company_name: str
    market_segment: str
    issue_exchange: str
    symbol: str
    exchange_symbols: dict[str, str]
    isin: str | None
    open_date: str | None
    close_date: str | None
    scheduled_listing_date: str | None
    registered_at_utc: str
    record_checksum: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class OutcomeStateEvent:
    """Append-only state progression event for a tracked IPO in `RECONCILIATION_STATES`."""

    state_event_id: str
    canonical_ipo_id: str
    state_seq: int
    state: str
    previous_state: str | None
    reason: str
    effective_date: str | None
    recorded_at_utc: str
    details: dict[str, Any]
    record_checksum: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ListingOutcomeEvent:
    """Immutable canonical verified listing outcome event (or explicit revision), reusable across forecasts."""

    outcome_id: str
    canonical_ipo_id: str
    ipo_id: str
    company_name: str
    market_segment: str
    selected_exchange: str
    issue_exchange: str
    symbol: str
    isin: str | None
    revision_seq: int
    supersedes_outcome_id: str | None
    event_kind: str
    revision_reason: str | None
    idempotency_key: str
    content_hash: str
    listing_date: str
    scheduled_listing_utc: str
    outcome_available_utc: str
    provider_published_utc: str | None
    first_observed_utc: str | None
    observed_at_utc: str | None
    ingested_at_utc: str
    validated_at_utc: str
    committed_at_utc: str
    timestamp_provenance: str
    primary_eval_eligible: bool
    secondary_exchange_excluded: int
    secondary_observations: tuple[dict[str, Any], ...]
    issue_price: float
    px_open: float
    px_high: float | None
    px_low: float | None
    px_close: float | None
    currency: str
    open_gain_pct: float
    positive_listing: bool
    is_verified_flat: bool
    label_status: str
    label_reason: str
    calculation_policy_version: str
    sources: tuple[str, ...]
    observation_ids: tuple[str, ...]
    record_checksum: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PredictionOutcomeLink:
    """Immutable link connecting a committed forecast (`prediction_id`) to a canonical listing outcome event."""

    link_id: str
    prediction_id: str
    experiment_id: str
    canonical_ipo_id: str
    market_segment: str
    requested_stage: str
    outcome_id: str
    linked_revision_seq: int
    forecast_checksum: str
    outcome_checksum: str
    linkage_status: str
    temporal_eligible: bool
    counts_toward_eval_denominator: bool
    counts_toward_paired_eval: bool
    reasons: tuple[str, ...]
    linked_at_utc: str
    record_checksum: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class QuarantinedOutcomeRecord:
    """Immutable quarantine record preserving disputed, unverified, or conflicting candidate evidence."""

    quarantine_id: str
    canonical_ipo_id: str | None
    prediction_id: str | None
    experiment_id: str | None
    market_segment: str | None
    requested_stage: str | None
    quarantine_hash: str
    quarantine_status: str
    quarantine_reason: str
    quarantine_code: str
    existing_outcome_id: str | None
    listing_date: str | None
    selected_exchange: str | None
    issue_price: float | None
    px_open: float | None
    candidate_open_gain_pct: float | None
    quarantined_at_utc: str
    observation_ids: tuple[str, ...]
    candidate_details: dict[str, Any]
    record_checksum: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class QuarantineResolutionRecord:
    """Immutable manual review record preserving original quarantine row, decision, and audit trail."""

    resolution_id: str
    quarantine_id: str
    decision: str  # "APPROVE" | "REJECT" | "SUPERSEDE"
    reviewer: str
    resolution_reason: str
    resulting_outcome_id: str | None
    evidence_refs: tuple[str, ...]
    reviewed_at_utc: str
    record_checksum: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ReconciliationResult:
    """Structured result of canonical outcome reconciliation."""

    status: str  # "accepted" | "idempotent" | "revised" | "quarantined" | "state_updated"
    created: bool
    canonical_ipo_id: str | None
    reconciliation_state: str | None
    event: ListingOutcomeEvent | None = None
    quarantine: QuarantinedOutcomeRecord | None = None
    links: tuple[PredictionOutcomeLink, ...] = ()
    observation_ids: tuple[str, ...] = ()
    duplicates_suppressed: int = 0
    reasons: tuple[str, ...] = ()


# ---- Checksum Payload Builders & Verifiers ---------------------------------
def _registry_payload(rec: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "canonical_ipo_id": str(rec["canonical_ipo_id"]),
        "ipo_id": str(rec["ipo_id"]),
        "company_name": str(rec["company_name"]),
        "market_segment": str(rec["market_segment"]),
        "issue_exchange": str(rec.get("issue_exchange") or ""),
        "symbol": str(rec.get("symbol") or ""),
        "exchange_symbols": dict(sorted((rec.get("exchange_symbols") or {}).items())),
        "isin": rec.get("isin"),
        "open_date": rec.get("open_date"),
        "close_date": rec.get("close_date"),
        "scheduled_listing_date": rec.get("scheduled_listing_date"),
        "registered_at_utc": str(rec["registered_at_utc"]),
    }


def _state_event_payload(rec: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "state_event_id": str(rec["state_event_id"]),
        "canonical_ipo_id": str(rec["canonical_ipo_id"]),
        "state_seq": int(rec["state_seq"]),
        "state": str(rec["state"]),
        "previous_state": rec.get("previous_state"),
        "reason": str(rec["reason"]),
        "effective_date": rec.get("effective_date"),
        "recorded_at_utc": str(rec["recorded_at_utc"]),
        "details": dict(rec.get("details") or {}),
    }


def _observation_payload(rec: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "observation_id": str(rec["observation_id"]),
        "canonical_ipo_id": rec.get("canonical_ipo_id"),
        "provider": str(rec["provider"]),
        "provider_record_id": str(rec["provider_record_id"]),
        "exchange": str(rec.get("exchange") or ""),
        "symbol": str(rec.get("symbol") or ""),
        "isin": rec.get("isin"),
        "listing_date": rec.get("listing_date"),
        "final_issue_price": rec.get("final_issue_price"),
        "px_open": rec.get("px_open"),
        "px_high": rec.get("px_high"),
        "px_low": rec.get("px_low"),
        "px_close": rec.get("px_close"),
        "currency": str(rec.get("currency") or "INR"),
        "source_published_utc": rec.get("source_published_utc"),
        "observed_at_utc": rec.get("observed_at_utc"),
        "ingested_at_utc": str(rec["ingested_at_utc"]),
        "timestamp_provenance": str(rec.get("timestamp_provenance") or ""),
        "obs_fingerprint": str(rec["obs_fingerprint"]),
        "payload": dict(rec.get("payload") or {}),
    }


def _outcome_event_payload(rec: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "outcome_id": str(rec["outcome_id"]),
        "canonical_ipo_id": str(rec["canonical_ipo_id"]),
        "ipo_id": str(rec["ipo_id"]),
        "company_name": str(rec["company_name"]),
        "market_segment": str(rec["market_segment"]),
        "selected_exchange": str(rec["selected_exchange"]),
        "issue_exchange": str(rec.get("issue_exchange") or ""),
        "symbol": str(rec.get("symbol") or ""),
        "isin": rec.get("isin"),
        "revision_seq": int(rec["revision_seq"]),
        "supersedes_outcome_id": rec.get("supersedes_outcome_id"),
        "event_kind": str(rec["event_kind"]),
        "revision_reason": rec.get("revision_reason"),
        "idempotency_key": str(rec["idempotency_key"]),
        "content_hash": str(rec["content_hash"]),
        "listing_date": str(rec["listing_date"]),
        "scheduled_listing_utc": str(rec["scheduled_listing_utc"]),
        "outcome_available_utc": str(rec["outcome_available_utc"]),
        "provider_published_utc": rec.get("provider_published_utc"),
        "first_observed_utc": rec.get("first_observed_utc"),
        "observed_at_utc": rec.get("observed_at_utc"),
        "ingested_at_utc": str(rec["ingested_at_utc"]),
        "validated_at_utc": str(rec["validated_at_utc"]),
        "committed_at_utc": str(rec["committed_at_utc"]),
        "timestamp_provenance": str(rec["timestamp_provenance"]),
        "primary_eval_eligible": bool(rec["primary_eval_eligible"]),
        "secondary_exchange_excluded": int(rec["secondary_exchange_excluded"]),
        "secondary_observations": [dict(x) for x in rec.get("secondary_observations", ())],
        "issue_price": float(rec["issue_price"]),
        "px_open": float(rec["px_open"]),
        "px_high": None if rec.get("px_high") is None else float(rec["px_high"]),
        "px_low": None if rec.get("px_low") is None else float(rec["px_low"]),
        "px_close": None if rec.get("px_close") is None else float(rec["px_close"]),
        "currency": str(rec["currency"]),
        "open_gain_pct": float(rec["open_gain_pct"]),
        "positive_listing": bool(rec["positive_listing"]),
        "is_verified_flat": bool(rec["is_verified_flat"]),
        "label_status": str(rec["label_status"]),
        "label_reason": str(rec["label_reason"]),
        "calculation_policy_version": str(rec["calculation_policy_version"]),
        "sources": [str(s) for s in rec.get("sources", ())],
        "observation_ids": [str(o) for o in rec.get("observation_ids", ())],
    }


def _outcome_link_payload(rec: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "link_id": str(rec["link_id"]),
        "prediction_id": str(rec["prediction_id"]),
        "experiment_id": str(rec["experiment_id"]),
        "canonical_ipo_id": str(rec["canonical_ipo_id"]),
        "market_segment": str(rec["market_segment"]),
        "requested_stage": str(rec["requested_stage"]),
        "outcome_id": str(rec["outcome_id"]),
        "linked_revision_seq": int(rec["linked_revision_seq"]),
        "forecast_checksum": str(rec["forecast_checksum"]),
        "outcome_checksum": str(rec["outcome_checksum"]),
        "linkage_status": str(rec["linkage_status"]),
        "temporal_eligible": bool(rec["temporal_eligible"]),
        "counts_toward_eval_denominator": bool(rec["counts_toward_eval_denominator"]),
        "counts_toward_paired_eval": bool(rec["counts_toward_paired_eval"]),
        "reasons": [str(r) for r in rec.get("reasons", ())],
        "linked_at_utc": str(rec["linked_at_utc"]),
    }


def _quarantine_payload(rec: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "quarantine_id": str(rec["quarantine_id"]),
        "canonical_ipo_id": rec.get("canonical_ipo_id"),
        "prediction_id": rec.get("prediction_id"),
        "experiment_id": rec.get("experiment_id"),
        "market_segment": rec.get("market_segment"),
        "requested_stage": rec.get("requested_stage"),
        "quarantine_hash": str(rec["quarantine_hash"]),
        "quarantine_status": str(rec["quarantine_status"]),
        "quarantine_reason": str(rec["quarantine_reason"]),
        "quarantine_code": str(rec["quarantine_code"]),
        "existing_outcome_id": rec.get("existing_outcome_id"),
        "listing_date": rec.get("listing_date"),
        "selected_exchange": rec.get("selected_exchange"),
        "issue_price": None if rec.get("issue_price") is None else float(rec["issue_price"]),
        "px_open": None if rec.get("px_open") is None else float(rec["px_open"]),
        "candidate_open_gain_pct": (
            None if rec.get("candidate_open_gain_pct") is None else float(rec["candidate_open_gain_pct"])
        ),
        "quarantined_at_utc": str(rec["quarantined_at_utc"]),
        "observation_ids": [str(x) for x in rec.get("observation_ids", ())],
        "candidate_details": dict(rec.get("candidate_details", {})),
    }


def _quarantine_res_payload(rec: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "resolution_id": str(rec["resolution_id"]),
        "quarantine_id": str(rec["quarantine_id"]),
        "decision": str(rec["decision"]),
        "reviewer": str(rec["reviewer"]),
        "resolution_reason": str(rec["resolution_reason"]),
        "resulting_outcome_id": rec.get("resulting_outcome_id"),
        "evidence_refs": [str(e) for e in rec.get("evidence_refs", ())],
        "reviewed_at_utc": str(rec["reviewed_at_utc"]),
    }


def _verify_checksummed(raw: Mapping[str, Any], builder: Callable[[Mapping[str, Any]], dict[str, Any]], label: str) -> dict[str, Any]:
    payload = builder(raw)
    expected = FL._canon_checksum(payload)
    got = str(raw.get("record_checksum") or "")
    if not got or not hmac.compare_digest(expected, got):
        raise OutcomeIntegrityError(f"corrupt_{label}: record_checksum mismatch")
    return {**payload, "record_checksum": got}


def verify_registry_record_integrity(raw: OutcomeRegistryRecord | Mapping[str, Any]) -> OutcomeRegistryRecord:
    d = asdict(raw) if isinstance(raw, OutcomeRegistryRecord) else dict(raw)
    verified = _verify_checksummed(d, _registry_payload, "outcome_registry")
    return OutcomeRegistryRecord(**verified)


def verify_state_event_integrity(raw: OutcomeStateEvent | Mapping[str, Any]) -> OutcomeStateEvent:
    d = asdict(raw) if isinstance(raw, OutcomeStateEvent) else dict(raw)
    verified = _verify_checksummed(d, _state_event_payload, "outcome_state_event")
    if verified["state"] not in RECONCILIATION_STATES:
        raise OutcomeIntegrityError(f"corrupt_outcome_state_event: invalid state {verified['state']!r}")
    return OutcomeStateEvent(**verified)


def verify_observation_record_integrity(raw: Mapping[str, Any]) -> dict[str, Any]:
    return _verify_checksummed(dict(raw), _observation_payload, "outcome_observation")


def verify_outcome_event_integrity(raw: ListingOutcomeEvent | Mapping[str, Any]) -> ListingOutcomeEvent:
    d = asdict(raw) if isinstance(raw, ListingOutcomeEvent) else dict(raw)
    verified = _verify_checksummed(d, _outcome_event_payload, "outcome_event")
    for fk in ("issue_price", "px_open", "px_high", "px_low", "px_close", "open_gain_pct"):
        v = verified[fk]
        if v is not None and not math.isfinite(float(v)):
            raise OutcomeIntegrityError(f"corrupt_outcome_event: non-finite {fk}")
    if verified["issue_price"] <= 0.0 or verified["px_open"] <= 0.0:
        raise OutcomeIntegrityError("corrupt_outcome_event: non-positive price")
    if verified["open_gain_pct"] < -100.0:
        raise OutcomeIntegrityError("corrupt_outcome_event: open_gain_pct < -100")
    if verified["label_status"] not in VALID_OUTCOME_LABEL_STATUSES:
        raise OutcomeIntegrityError(f"corrupt_outcome_event: invalid label_status {verified['label_status']!r}")
    if verified["revision_seq"] < 1:
        raise OutcomeIntegrityError("corrupt_outcome_event: revision_seq < 1")
    return ListingOutcomeEvent(
        **{
            **verified,
            "secondary_observations": tuple(dict(x) for x in verified["secondary_observations"]),
            "sources": tuple(verified["sources"]),
            "observation_ids": tuple(verified["observation_ids"]),
        }
    )


def verify_outcome_link_integrity(raw: PredictionOutcomeLink | Mapping[str, Any]) -> PredictionOutcomeLink:
    d = asdict(raw) if isinstance(raw, PredictionOutcomeLink) else dict(raw)
    verified = _verify_checksummed(d, _outcome_link_payload, "outcome_link")
    return PredictionOutcomeLink(**{**verified, "reasons": tuple(verified["reasons"])})


def verify_quarantine_record_integrity(raw: QuarantinedOutcomeRecord | Mapping[str, Any]) -> QuarantinedOutcomeRecord:
    d = asdict(raw) if isinstance(raw, QuarantinedOutcomeRecord) else dict(raw)
    verified = _verify_checksummed(d, _quarantine_payload, "quarantine_record")
    for fk in ("issue_price", "px_open", "candidate_open_gain_pct"):
        v = verified[fk]
        if v is not None and not math.isfinite(float(v)):
            raise OutcomeIntegrityError(f"corrupt_quarantine_record: non-finite {fk}")
    return QuarantinedOutcomeRecord(**{**verified, "observation_ids": tuple(verified["observation_ids"])})


def verify_quarantine_resolution_integrity(
    raw: QuarantineResolutionRecord | Mapping[str, Any],
) -> QuarantineResolutionRecord:
    d = asdict(raw) if isinstance(raw, QuarantineResolutionRecord) else dict(raw)
    verified = _verify_checksummed(d, _quarantine_res_payload, "quarantine_resolution")
    return QuarantineResolutionRecord(**{**verified, "evidence_refs": tuple(verified["evidence_refs"])})


# ---- Canonical Identity Resolution & Validation Engine ----------------------
@dataclass(frozen=True)
class _IdentityResolution:
    resolved: bool
    canonical_ipo_id: str | None = None
    ref: IssueIdentityRef | None = None
    quarantine_code: str | None = None
    quarantine_reason: str | None = None
    notes: tuple[str, ...] = ()
    details: dict[str, Any] | None = None


def _identity_names_match(
    name_a: str,
    name_b: str,
    *,
    market_segment: str,
    open_a: date | None,
    open_b: date | None,
) -> bool:
    ka = keys.company_key(name_a)
    kb = keys.company_key(name_b)
    if not ka or not kb:
        return name_a.strip().lower() == name_b.strip().lower()
    if ka == kb:
        return True
    if open_a is not None and open_b is not None:
        return keys.same_company(
            ka, kb, market_a=market_segment, market_b=market_segment, open_a=open_a, open_b=open_b,
        )
    return False


def _obs_listing_date(observations: Sequence[OS.NormalizedOutcomeObservation]) -> tuple[date | None, str | None]:
    ld_strs = sorted({o.listing_date for o in observations if o.listing_date})
    if len(ld_strs) > 1:
        return None, "LISTING_DATE_MISMATCH"
    if not ld_strs:
        return None, None
    return cutoffs.coerce_date(ld_strs[0]), None


def _anchor_date(ref: IssueIdentityRef) -> date | None:
    return cutoffs.coerce_date(ref.scheduled_listing_date or ref.close_date or ref.open_date)


def _within_issue_window(obs_ld: date | None, ref: IssueIdentityRef, max_days: int = 120) -> bool:
    anc = _anchor_date(ref)
    if obs_ld is None or anc is None:
        return True
    return abs((obs_ld - anc).days) <= max_days


def resolve_outcome_identity(
    observations: Sequence[OS.NormalizedOutcomeObservation],
    known_issues: Sequence[IssueIdentityRef],
    *,
    hint_canonical_ipo_id: str | None = None,
) -> _IdentityResolution:
    """Resolve one IPO identity deterministically from canonical ID, ISIN, exchange+symbol, and alias rules."""
    if not observations:
        return _IdentityResolution(
            resolved=False, quarantine_code="MISSING_OPENING_PRICE", quarantine_reason="no_outcome_observations",
        )

    # 1. Cross-observation self-consistency checks
    cids = sorted({
        (F.canonical_ipo_id(x) or x.strip())
        for o in observations
        for x in (o.canonical_ipo_id, o.ipo_id)
        if x and x.strip()
    })
    if len(cids) > 1:
        return _IdentityResolution(
            resolved=False,
            quarantine_code="UNKNOWN_IPO_IDENTITY",
            quarantine_reason="conflicting_canonical_ids_across_observations",
            details={"canonical_ipo_ids": cids},
        )
    segs = sorted({o.market_segment for o in observations if o.market_segment})
    if len(segs) > 1:
        return _IdentityResolution(
            resolved=False,
            quarantine_code="MARKET_SEGMENT_MISMATCH",
            quarantine_reason="conflicting_market_segments_across_observations",
            details={"market_segments": segs},
        )
    isins = sorted({o.isin for o in observations if o.isin})
    if any("invalid_isin_format" in o.quality_flags for o in observations) or len(isins) > 1:
        return _IdentityResolution(
            resolved=False,
            quarantine_code="ISIN_MISMATCH",
            quarantine_reason="conflicting_or_invalid_isin",
            details={"isins": isins},
        )
    # Per-exchange symbols cannot disagree across observations
    seen_ex_syms: dict[str, set[str]] = {}
    all_bare_syms: set[str] = set()
    for o in observations:
        if o.exchange_symbols:
            for ex_k, s_v in o.exchange_symbols.items():
                seen_ex_syms.setdefault(ex_k, set()).add(s_v)
        if o.symbol:
            if o.exchange:
                seen_ex_syms.setdefault(o.exchange, set()).add(o.symbol)
            else:
                all_bare_syms.add(o.symbol)
    for ex_k, sset in seen_ex_syms.items():
        if len(sset) > 1:
            return _IdentityResolution(
                resolved=False,
                quarantine_code="SYMBOL_MISMATCH",
                quarantine_reason=f"conflicting_symbols_for_{ex_k}",
                details={"exchange": ex_k, "symbols": sorted(sset)},
            )
    if not seen_ex_syms and len(all_bare_syms) > 1:
        return _IdentityResolution(
            resolved=False,
            quarantine_code="SYMBOL_MISMATCH",
            quarantine_reason="conflicting_symbols_across_observations",
            details={"symbols": sorted(all_bare_syms)},
        )

    obs_ld, ld_err = _obs_listing_date(observations)
    if ld_err is not None:
        return _IdentityResolution(
            resolved=False,
            quarantine_code=ld_err,
            quarantine_reason="listing_date_conflict",
            details={"listing_dates": sorted({o.listing_date for o in observations if o.listing_date})},
        )

    hint_cid = F.canonical_ipo_id(hint_canonical_ipo_id) if hint_canonical_ipo_id else None
    if hint_cid and cids and hint_cid != cids[0]:
        return _IdentityResolution(
            resolved=False, quarantine_code="UNKNOWN_IPO_IDENTITY",
            quarantine_reason="explicit_target_conflicts_with_observation_identity",
        )
    eff_cid = hint_cid or (cids[0] if cids else None)
    obs_seg = segs[0] if segs else None
    obs_isin = isins[0] if isins else None
    obs_names = [o.company_name for o in observations if o.company_name]
    obs_od = cutoffs.coerce_date(next((o.open_date for o in observations if o.open_date), None))

    def _validate_candidate(ref: IssueIdentityRef) -> _IdentityResolution:
        notes: list[str] = []
        if obs_seg is not None and obs_seg != ref.market_segment:
            return _IdentityResolution(
                resolved=False,
                canonical_ipo_id=ref.canonical_ipo_id,
                quarantine_code="MARKET_SEGMENT_MISMATCH",
                quarantine_reason=f"market_segment_mismatch:{obs_seg}!={ref.market_segment}",
                details={"expected": ref.market_segment, "observed": obs_seg},
            )
        if obs_isin and ref.isin and obs_isin != ref.isin:
            return _IdentityResolution(
                resolved=False,
                canonical_ipo_id=ref.canonical_ipo_id,
                quarantine_code="ISIN_MISMATCH",
                quarantine_reason=f"isin_mismatch:{obs_isin}!={ref.isin}",
                details={"expected_isin": ref.isin, "observed_isin": obs_isin},
            )
        ref_syms = dict(ref.exchange_symbols or {})
        if ref.symbol and not ref_syms:
            for ex_t in LA.normalize_exchange_tokens(ref.issue_exchange):
                ref_syms[ex_t] = ref.symbol.upper()
        for ex_k, sset in seen_ex_syms.items():
            sym_obs = next(iter(sset))
            exp_sym = ref_syms.get(ex_k) or (ref.symbol.upper() if ref.symbol and ex_k in LA.normalize_exchange_tokens(ref.issue_exchange) else "")
            if exp_sym and sym_obs != exp_sym:
                return _IdentityResolution(
                    resolved=False,
                    canonical_ipo_id=ref.canonical_ipo_id,
                    quarantine_code="SYMBOL_MISMATCH",
                    quarantine_reason=f"symbol_mismatch:{ex_k}:{sym_obs}!={exp_sym}",
                    details={"exchange": ex_k, "expected_symbol": exp_sym, "observed_symbol": sym_obs},
                )
        if not seen_ex_syms and all_bare_syms and ref.symbol:
            b_sym = next(iter(all_bare_syms))
            known_syms = {ref.symbol.upper(), *(v.upper() for v in ref_syms.values())}
            if b_sym not in known_syms:
                return _IdentityResolution(
                    resolved=False,
                    canonical_ipo_id=ref.canonical_ipo_id,
                    quarantine_code="SYMBOL_MISMATCH",
                    quarantine_reason=f"symbol_mismatch:{b_sym}",
                    details={"expected_symbols": sorted(known_syms), "observed_symbol": b_sym},
                )
        if ref.issue_exchange:
            ref_toks = set(LA.normalize_exchange_tokens(ref.issue_exchange))
            for o in observations:
                if o.exchange and o.exchange not in ref_toks:
                    return _IdentityResolution(
                        resolved=False,
                        canonical_ipo_id=ref.canonical_ipo_id,
                        quarantine_code="EXCHANGE_MISMATCH",
                        quarantine_reason=f"quote_exchange_{o.exchange}_not_in_{ref.issue_exchange}",
                        details={"expected_exchange": ref.issue_exchange, "observed_exchange": o.exchange},
                    )
        ref_od = cutoffs.coerce_date(ref.open_date)
        strong_anchor = bool((eff_cid and eff_cid == ref.canonical_ipo_id) or (obs_isin and ref.isin and obs_isin == ref.isin))
        for nm in obs_names:
            if ref.company_name and not _identity_names_match(
                ref.company_name, nm, market_segment=ref.market_segment, open_a=ref_od, open_b=obs_od,
            ):
                if strong_anchor or seen_ex_syms:
                    notes.append("company_name_alias_or_rename")
                else:
                    return _IdentityResolution(
                        resolved=False,
                        canonical_ipo_id=ref.canonical_ipo_id,
                        quarantine_code="UNKNOWN_IPO_IDENTITY",
                        quarantine_reason="company_name_mismatch",
                        details={"expected_name": ref.company_name, "observed_name": nm},
                    )
        return _IdentityResolution(
            resolved=True, canonical_ipo_id=ref.canonical_ipo_id, ref=ref, notes=tuple(sorted(set(notes))),
        )

    # A. Direct canonical_ipo_id lookup
    if eff_cid:
        matches = [r for r in known_issues if r.canonical_ipo_id == eff_cid]
        if len(matches) == 1:
            return _validate_candidate(matches[0])
        if len(matches) > 1:
            return _IdentityResolution(
                resolved=False,
                canonical_ipo_id=eff_cid,
                quarantine_code="AMBIGUOUS_ALIAS",
                quarantine_reason="duplicate_registry_canonical_ids",
                details={"canonical_ipo_id": eff_cid},
            )
        return _IdentityResolution(
            resolved=False,
            canonical_ipo_id=eff_cid,
            quarantine_code="UNKNOWN_IPO_IDENTITY",
            quarantine_reason=f"unknown_canonical_ipo_id:{eff_cid}",
        )

    # B. Exact ISIN lookup
    if obs_isin:
        isin_hits = [r for r in known_issues if r.isin and r.isin == obs_isin]
        if len(isin_hits) == 1:
            return _validate_candidate(isin_hits[0])
        if len(isin_hits) > 1:
            return _IdentityResolution(
                resolved=False,
                quarantine_code="AMBIGUOUS_ALIAS",
                quarantine_reason=f"multiple_registry_matches_for_isin:{obs_isin}",
            )

    # C. Exchange + Symbol lookup with symbol-reuse and segment-collision guards
    obs_sym_pairs = {(ex_k, next(iter(sset))) for ex_k, sset in seen_ex_syms.items() if len(sset) == 1}
    obs_sym_only = {s for _, s in obs_sym_pairs} | all_bare_syms
    if obs_sym_only:
        sym_hits: list[IssueIdentityRef] = []
        wrong_epoch_hits: list[IssueIdentityRef] = []
        wrong_seg_hits: list[IssueIdentityRef] = []
        for r in known_issues:
            r_syms = {r.symbol.upper()} if r.symbol else set()
            if r.exchange_symbols:
                r_syms.update(v.upper() for v in r.exchange_symbols.values())
            exact_ex_hit = any(
                (r.exchange_symbols and ex_k in r.exchange_symbols and r.exchange_symbols[ex_k].upper() == sym_v)
                or (not r.exchange_symbols and sym_v in r_syms and (ex_k in LA.normalize_exchange_tokens(r.issue_exchange) or not r.issue_exchange))
                for ex_k, sym_v in obs_sym_pairs
            )
            bare_hit = bool(all_bare_syms & r_syms) and not obs_sym_pairs
            if not (exact_ex_hit or bare_hit):
                continue
            if obs_seg is not None and r.market_segment != obs_seg:
                wrong_seg_hits.append(r)
                continue
            if not _within_issue_window(obs_ld, r):
                wrong_epoch_hits.append(r)
                continue
            sym_hits.append(r)

        if len(sym_hits) == 1:
            return _validate_candidate(sym_hits[0])
        if len(sym_hits) > 1:
            return _IdentityResolution(
                resolved=False,
                quarantine_code="AMBIGUOUS_ALIAS",
                quarantine_reason="ambiguous_symbol_collision",
                details={"symbols": sorted(obs_sym_only), "candidates": [r.canonical_ipo_id for r in sym_hits]},
            )
        if wrong_seg_hits and not wrong_epoch_hits:
            return _IdentityResolution(
                resolved=False,
                canonical_ipo_id=wrong_seg_hits[0].canonical_ipo_id,
                quarantine_code="MARKET_SEGMENT_MISMATCH",
                quarantine_reason="cross_segment_symbol_collision",
                details={"observed_segment": obs_seg, "candidate_segments": sorted({r.market_segment for r in wrong_seg_hits})},
            )
        if wrong_epoch_hits:
            return _IdentityResolution(
                resolved=False,
                quarantine_code="SYMBOL_MISMATCH",
                quarantine_reason="symbol_reuse_outside_issue_window",
                details={"symbols": sorted(obs_sym_only), "obs_listing_date": obs_ld.isoformat() if obs_ld else None},
            )

    # D. Company name / same_company anchored strictly on (segment, date proximity)
    if obs_names:
        name_hits: list[IssueIdentityRef] = []
        seg_conflict_hits: list[IssueIdentityRef] = []
        target_name = obs_names[0]
        for r in known_issues:
            r_od = cutoffs.coerce_date(r.open_date)
            if obs_od is not None and r_od is not None:
                matched = _identity_names_match(
                    r.company_name, target_name, market_segment=r.market_segment, open_a=r_od, open_b=obs_od,
                )
            else:
                matched = (
                    bool(keys.company_key(r.company_name))
                    and keys.company_key(r.company_name) == keys.company_key(target_name)
                    and _within_issue_window(obs_ld, r, max_days=30)
                )
            if not matched:
                continue
            if obs_seg is not None and r.market_segment != obs_seg:
                seg_conflict_hits.append(r)
                continue
            name_hits.append(r)

        if len(name_hits) == 1:
            return _validate_candidate(name_hits[0])
        if len(name_hits) > 1:
            return _IdentityResolution(
                resolved=False,
                quarantine_code="AMBIGUOUS_ALIAS",
                quarantine_reason="ambiguous_company_name_match",
                details={"candidates": [r.canonical_ipo_id for r in name_hits]},
            )
        if seg_conflict_hits:
            return _IdentityResolution(
                resolved=False,
                canonical_ipo_id=seg_conflict_hits[0].canonical_ipo_id,
                quarantine_code="MARKET_SEGMENT_MISMATCH",
                quarantine_reason="cross_segment_company_name_collision",
            )

    return _IdentityResolution(
        resolved=False,
        quarantine_code="UNKNOWN_IPO_IDENTITY",
        quarantine_reason="no_matching_registered_ipo",
        details={"observed_names": obs_names, "observed_symbols": sorted(obs_sym_only)},
    )


@dataclass(frozen=True)
class _ValidatedOutcome:
    accepted: bool
    state_signal: str = "observed"  # "observed" | "cancelled" | "suspended" | "rescheduled" | "awaiting_price_discovery" | "unavailable"
    quarantine_code: str | None = None
    quarantine_status: str | None = None
    quarantine_reason: str | None = None
    listing_date: str | None = None
    scheduled_listing_utc: str | None = None
    outcome_available_utc: str | None = None
    provider_published_utc: str | None = None
    first_observed_utc: str | None = None
    observed_at_utc: str | None = None
    timestamp_provenance: str = "unknown_timestamp_provenance"
    primary_eval_eligible: bool = False
    issue_exchange: str = ""
    selected_exchange: str = ""
    secondary_exchange_excluded: int = 0
    secondary_observations: tuple[dict[str, Any], ...] = ()
    issue_price: float | None = None
    px_open: float | None = None
    px_high: float | None = None
    px_low: float | None = None
    px_close: float | None = None
    currency: str = "INR"
    open_gain_pct: float | None = None
    is_verified_flat: bool = False
    label_status: str | None = None
    label_reason: str | None = None
    sources: tuple[str, ...] = ()
    quotes: tuple[dict[str, Any], ...] = ()
    content_hash: str = ""
    candidate_details: dict[str, Any] | None = None


def validate_outcome_observations(
    ref: IssueIdentityRef,
    observations: Sequence[OS.NormalizedOutcomeObservation],
    *,
    allow_listing_date_reschedule: bool = False,
    allow_unverified_secondary_fallback: bool = False,
) -> _ValidatedOutcome:
    """Validate signals, currency/unit, exchange selection, OHLC prices, Decimal return, and temporal availability."""
    raw_list = [o.to_dict() for o in observations]
    all_flags = [fl for o in observations for fl in o.quality_flags]

    # 1. Explicit non-trading / waiting lifecycle signals (never manufacture 0.0% return)
    signals = {o.listing_state_signal for o in observations if o.listing_state_signal != "observed"}
    if signals:
        if len(signals) > 1:
            return _ValidatedOutcome(
                accepted=False,
                quarantine_code="DUPLICATE_CONFLICT",
                quarantine_status=LA.STATUS_DISPUTED,
                quarantine_reason="conflicting_listing_state_signals",
                candidate_details={"signals": sorted(signals), "quotes": raw_list},
            )
        sig = next(iter(signals))
        ld_iso = next((o.listing_date for o in observations if o.listing_date), None) or ref.scheduled_listing_date
        return _ValidatedOutcome(
            accepted=False,
            state_signal=sig,
            quarantine_code="MISSING_OPENING_PRICE" if sig == "unavailable" else None,
            quarantine_status=LA.STATUS_MISSING_PRICE if sig == "unavailable" else None,
            quarantine_reason=f"listing_signal_{sig}",
            listing_date=ld_iso,
            candidate_details={"signal": sig, "quotes": raw_list},
        )

    # 2. Malformed numeric / currency / unit / date / timestamp quality flags
    bad_num = [fl for fl in all_flags if fl.startswith("invalid_numeric:")]
    if bad_num:
        return _ValidatedOutcome(
            accepted=False,
            quarantine_code="INVALID_NUMERIC_VALUE",
            quarantine_status=LA.STATUS_DISPUTED,
            quarantine_reason=bad_num[0],
            candidate_details={"quality_flags": bad_num, "quotes": raw_list},
        )
    bad_cur = [fl for fl in all_flags if fl.startswith(("invalid_currency", "inconsistent_price_unit"))]
    if bad_cur:
        return _ValidatedOutcome(
            accepted=False,
            quarantine_code="INVALID_CURRENCY_OR_UNIT",
            quarantine_status=LA.STATUS_DISPUTED,
            quarantine_reason=bad_cur[0],
            candidate_details={"quality_flags": bad_cur, "quotes": raw_list},
        )
    bad_ts = [fl for fl in all_flags if fl.startswith(("invalid_timestamp:", "invalid_date:"))]
    if bad_ts:
        return _ValidatedOutcome(
            accepted=False,
            quarantine_code="UNKNOWN_TIMESTAMP_PROVENANCE" if bad_ts[0].startswith("invalid_timestamp") else "LISTING_DATE_MISMATCH",
            quarantine_status=LA.STATUS_DISPUTED,
            quarantine_reason=bad_ts[0],
            candidate_details={"quality_flags": bad_ts, "quotes": raw_list},
        )

    # 3. Listing date & issue window ordering
    obs_ld, ld_err = _obs_listing_date(observations)
    if ld_err is not None:
        return _ValidatedOutcome(
            accepted=False,
            quarantine_code="LISTING_DATE_MISMATCH",
            quarantine_status=LA.STATUS_DISPUTED,
            quarantine_reason="listing_date_conflict",
            candidate_details={"quotes": raw_list},
        )
    resolved_ld = obs_ld or cutoffs.coerce_date(ref.scheduled_listing_date)
    if resolved_ld is None:
        return _ValidatedOutcome(
            accepted=False,
            quarantine_code="LISTING_DATE_MISMATCH",
            quarantine_status=LA.STATUS_DISPUTED,
            quarantine_reason="missing_listing_date",
            candidate_details={"quotes": raw_list},
        )
    ref_close = cutoffs.coerce_date(ref.close_date)
    if ref_close is not None and resolved_ld < ref_close:
        return _ValidatedOutcome(
            accepted=False,
            quarantine_code="LISTING_DATE_MISMATCH",
            quarantine_status=LA.STATUS_DISPUTED,
            quarantine_reason="listing_before_close",
            listing_date=resolved_ld.isoformat(),
            candidate_details={"listing_date": resolved_ld.isoformat(), "close_date": ref_close.isoformat()},
        )
    sched_ld = cutoffs.coerce_date(ref.scheduled_listing_date)
    if sched_ld is not None and resolved_ld != sched_ld and not allow_listing_date_reschedule:
        return _ValidatedOutcome(
            accepted=False,
            quarantine_code="LISTING_DATE_MISMATCH",
            quarantine_status=LA.STATUS_DISPUTED,
            quarantine_reason=f"listing_date_mismatch:{resolved_ld.isoformat()}!={sched_ld.isoformat()}",
            listing_date=resolved_ld.isoformat(),
            candidate_details={"expected": sched_ld.isoformat(), "observed": resolved_ld.isoformat()},
        )

    # 4. Temporal provenance & availability calculation (UTC storage, IST calendar)
    prov_tags = {o.timestamp_provenance for o in observations}
    if any(p not in TRUSTED_AVAILABILITY_PROVENANCES for p in prov_tags):
        return _ValidatedOutcome(
            accepted=False,
            quarantine_code="UNKNOWN_TIMESTAMP_PROVENANCE",
            quarantine_status=LA.STATUS_UNRESOLVED,
            quarantine_reason="unknown_outcome_availability_provenance",
            listing_date=resolved_ld.isoformat(),
            candidate_details={"timestamp_provenances": sorted(prov_tags), "quotes": raw_list},
        )

    timing_exchange, _ = LA.select_primary_exchange(
        ref.issue_exchange or next((o.issue_exchange for o in observations if o.issue_exchange), ""),
        [o.exchange for o in observations if o.exchange],
    )
    timing_observations = [o for o in observations if o.exchange in (timing_exchange, "")] if timing_exchange else list(observations)
    if not timing_observations:
        timing_observations = list(observations)
    pub_times = [cutoffs.normalize_utc(o.source_published_utc) for o in timing_observations if o.source_published_utc]
    obs_times = [cutoffs.normalize_utc(o.observed_at_utc) for o in timing_observations if o.observed_at_utc]
    act_avail_times = [cutoffs.normalize_utc(o.actual_outcome_available_utc) for o in timing_observations if o.actual_outcome_available_utc]

    if not (pub_times or obs_times or act_avail_times):
        return _ValidatedOutcome(
            accepted=False,
            quarantine_code="UNKNOWN_TIMESTAMP_PROVENANCE",
            quarantine_status=LA.STATUS_UNRESOLVED,
            quarantine_reason="missing_outcome_observation_and_availability_timestamps",
            listing_date=resolved_ld.isoformat(),
            candidate_details={"quotes": raw_list},
        )

    sched_dt = cutoffs.normalize_utc(
        next((o.scheduled_listing_utc for o in observations if o.scheduled_listing_utc), None)
        or cutoffs.listing_outcome_available_utc(resolved_ld)
    )
    assert sched_dt is not None
    if act_avail_times:
        avail_dt = max(act_avail_times)
    elif pub_times:
        avail_dt = max(sched_dt, min(pub_times))
    else:
        avail_dt = max(sched_dt, min(obs_times))

    if avail_dt < cutoffs.listing_outcome_available_utc(resolved_ld):
        return _ValidatedOutcome(
            accepted=False, quarantine_code="OUTCOME_BEFORE_PREDICTION",
            quarantine_status=LA.STATUS_DISPUTED,
            quarantine_reason="outcome_available_before_listing_session",
            listing_date=resolved_ld.isoformat(),
            candidate_details={"quotes": raw_list},
        )

    # Outcome cannot become available strictly before its close cutoff
    if ref_close is not None:
        close_cutoff = cutoffs.compute_issue_cutoffs(cutoffs.coerce_date(ref.open_date), ref_close, resolved_ld)["close"].cutoff_utc
        if close_cutoff is not None and avail_dt <= close_cutoff:
            return _ValidatedOutcome(
                accepted=False,
                quarantine_code="OUTCOME_BEFORE_PREDICTION",
                quarantine_status=LA.STATUS_DISPUTED,
                quarantine_reason="outcome_available_not_after_close_cutoff",
                listing_date=resolved_ld.isoformat(),
                scheduled_listing_utc=sched_dt.isoformat(),
                outcome_available_utc=avail_dt.isoformat(),
                candidate_details={"quotes": raw_list},
            )

    if obs_times and max(obs_times) < avail_dt:
        return _ValidatedOutcome(
            accepted=False,
            quarantine_code="OUTCOME_BEFORE_PREDICTION",
            quarantine_status=LA.STATUS_DISPUTED,
            quarantine_reason="observed_before_outcome_available",
            listing_date=resolved_ld.isoformat(),
            scheduled_listing_utc=sched_dt.isoformat(),
            outcome_available_utc=avail_dt.isoformat(),
            first_observed_utc=min(obs_times).isoformat(),
            observed_at_utc=max(obs_times).isoformat(),
            candidate_details={"quotes": raw_list},
        )

    prov_published_iso = max(pub_times).isoformat() if pub_times else None
    first_obs_iso = min(obs_times).isoformat() if obs_times else None
    obs_iso = max(obs_times).isoformat() if obs_times else avail_dt.isoformat()
    tp_resolved = sorted(prov_tags)[0] if len(prov_tags) == 1 else "multi_source"

    # 5. Deterministic Exchange Selection (`LA.select_primary_exchange`)
    raw_iss_ex_set = {
        ",".join(LA.normalize_exchange_tokens(x))
        for x in [ref.issue_exchange, *(o.issue_exchange for o in observations)]
        if x and LA.normalize_exchange_tokens(x)
    }
    if len(raw_iss_ex_set) > 1:
        # Check subset consistency (e.g. "NSE,BSE" vs "NSE")
        superset = max(raw_iss_ex_set, key=len)
        sup_toks = set(superset.split(","))
        if any(not set(s.split(",")).issubset(sup_toks) for s in raw_iss_ex_set):
            return _ValidatedOutcome(
                accepted=False,
                quarantine_code="EXCHANGE_MISMATCH",
                quarantine_status=LA.STATUS_DISPUTED,
                quarantine_reason="conflicting_issue_exchange_declarations",
                listing_date=resolved_ld.isoformat(),
                scheduled_listing_utc=sched_dt.isoformat(),
                outcome_available_utc=avail_dt.isoformat(),
                candidate_details={"issue_exchanges": sorted(raw_iss_ex_set), "quotes": raw_list},
            )
        issue_ex = superset
    else:
        issue_ex = next(iter(raw_iss_ex_set), "")

    sel_ex, sel_rsn = LA.select_primary_exchange(
        issue_ex,
        [o.exchange for o in observations if o.exchange],
    )
    if sel_rsn == "exchange_conflict":
        return _ValidatedOutcome(
            accepted=False,
            quarantine_code="EXCHANGE_MISMATCH",
            quarantine_status=LA.STATUS_DISPUTED,
            quarantine_reason="exchange_conflict_unknown_issue_exchange",
            listing_date=resolved_ld.isoformat(),
            scheduled_listing_utc=sched_dt.isoformat(),
            outcome_available_utc=avail_dt.isoformat(),
            issue_exchange=issue_ex,
            candidate_details={"quotes": raw_list},
        )

    secondary_excluded = 0
    secondary_obs: list[dict[str, Any]] = []
    if sel_ex:
        primary_tagged = [o for o in observations if o.exchange == sel_ex]
        other_tagged = [o for o in observations if o.exchange and o.exchange != sel_ex]
        matching_or_unlabelled = [o for o in observations if o.exchange in (sel_ex, "")]
        if primary_tagged:
            secondary_excluded = len(other_tagged)
            secondary_obs = [o.to_dict() for o in other_tagged]
            used_obs = matching_or_unlabelled
            effective_ex = sel_ex
        elif matching_or_unlabelled:
            if other_tagged and not allow_unverified_secondary_fallback:
                secondary_obs = [o.to_dict() for o in other_tagged]
            used_obs = matching_or_unlabelled
            effective_ex = sel_ex
        else:
            # Dual-listed with NSE primary missing and ONLY BSE secondary present:
            secondary_obs = [o.to_dict() for o in other_tagged]
            if not allow_unverified_secondary_fallback:
                return _ValidatedOutcome(
                    accepted=False,
                    quarantine_code="EXCHANGE_MISMATCH",
                    quarantine_status=LA.STATUS_DISPUTED,
                    quarantine_reason=f"missing_primary_exchange_observation:{sel_ex}",
                    listing_date=resolved_ld.isoformat(),
                    scheduled_listing_utc=sched_dt.isoformat(),
                    outcome_available_utc=avail_dt.isoformat(),
                    issue_exchange=issue_ex,
                    selected_exchange=sel_ex,
                    secondary_observations=tuple(secondary_obs),
                    candidate_details={"quotes": raw_list, "secondary_observations": secondary_obs},
                )
            used_obs = other_tagged
            effective_ex = f"{other_tagged[0].exchange}_fallback"
    else:
        used_obs = list(observations)
        effective_ex = ""

    used_dicts = sorted((o.to_dict() for o in used_obs), key=lambda d: _quote_sort_key(d, sel_ex))

    # 6. Offer price denominator & reference price check (never band midpoint!)
    if any(d["final_issue_price"] is None or d["final_issue_price"] <= 0.0 for d in used_dicts):
        qcode = "INVALID_NUMERIC_VALUE" if any(d["final_issue_price"] is not None and d["final_issue_price"] <= 0.0 for d in used_dicts) else "MISSING_FINAL_ISSUE_PRICE"
        qstat = LA.STATUS_INVALID_DENOMINATOR
        return _ValidatedOutcome(
            accepted=False,
            quarantine_code=qcode,
            quarantine_status=qstat,
            quarantine_reason="missing_or_nonpositive_final_issue_price",
            listing_date=resolved_ld.isoformat(),
            scheduled_listing_utc=sched_dt.isoformat(),
            outcome_available_utc=avail_dt.isoformat(),
            provider_published_utc=prov_published_iso,
            first_observed_utc=first_obs_iso,
            observed_at_utc=obs_iso,
            timestamp_provenance=tp_resolved,
            issue_exchange=issue_ex,
            selected_exchange=effective_ex,
            secondary_observations=tuple(secondary_obs),
            candidate_details={"quotes": raw_list},
        )
    iss_vals = [float(d["final_issue_price"]) for d in used_dicts]
    if ref.final_issue_price is not None and ref.final_issue_price > 0.0:
        iss_vals_cmp = [float(ref.final_issue_price), *iss_vals]
    else:
        iss_vals_cmp = iss_vals
    if not _all_pairwise_agree(iss_vals_cmp):
        return _ValidatedOutcome(
            accepted=False,
            quarantine_code="CONFLICTING_ISSUE_PRICES",
            quarantine_status=LA.STATUS_DISPUTED,
            quarantine_reason="issue_price_conflict",
            listing_date=resolved_ld.isoformat(),
            scheduled_listing_utc=sched_dt.isoformat(),
            outcome_available_utc=avail_dt.isoformat(),
            issue_exchange=issue_ex,
            selected_exchange=effective_ex,
            secondary_observations=tuple(secondary_obs),
            candidate_details={"issue_price_candidates": iss_vals_cmp, "quotes": raw_list},
        )

    # 7. Opening price missing / conflict check (NEVER average primary quotes that disagree)
    if any(d["px_open"] is None or d["px_open"] <= 0.0 for d in used_dicts):
        qcode = "INVALID_NUMERIC_VALUE" if any(d["px_open"] is not None and d["px_open"] <= 0.0 for d in used_dicts) else "MISSING_OPENING_PRICE"
        return _ValidatedOutcome(
            accepted=False,
            quarantine_code=qcode,
            quarantine_status=LA.STATUS_MISSING_PRICE,
            quarantine_reason="missing_or_nonpositive_px_open",
            listing_date=resolved_ld.isoformat(),
            scheduled_listing_utc=sched_dt.isoformat(),
            outcome_available_utc=avail_dt.isoformat(),
            issue_exchange=issue_ex,
            selected_exchange=effective_ex,
            issue_price=iss_vals[0],
            secondary_observations=tuple(secondary_obs),
            candidate_details={"quotes": raw_list},
        )
    open_vals = [float(d["px_open"]) for d in used_dicts]
    if not _all_pairwise_agree(open_vals):
        cand_g, _ = LA.reconstruct_opening_return(open_vals[0], iss_vals[0])
        return _ValidatedOutcome(
            accepted=False,
            quarantine_code="CONFLICTING_OPENING_PRICES",
            quarantine_status=LA.STATUS_DISPUTED,
            quarantine_reason="conflicting_opening_prices",
            listing_date=resolved_ld.isoformat(),
            scheduled_listing_utc=sched_dt.isoformat(),
            outcome_available_utc=avail_dt.isoformat(),
            issue_exchange=issue_ex,
            selected_exchange=effective_ex,
            issue_price=iss_vals[0],
            px_open=open_vals[0],
            open_gain_pct=cand_g,
            secondary_observations=tuple(secondary_obs),
            candidate_details={"px_open_candidates": open_vals, "quotes": raw_list},
        )

    # 8. OHLC range sanity checks
    for d in used_dicts:
        po, ph, pl, pc = float(d["px_open"]), d["px_high"], d["px_low"], d["px_close"]
        if any(v is not None and float(v) <= 0.0 for v in (ph, pl, pc)) or (
            (ph is not None and po > float(ph))
            or (pl is not None and po < float(pl))
            or (ph is not None and pl is not None and float(pl) > float(ph))
            or (pc is not None and ph is not None and float(pc) > float(ph))
            or (pc is not None and pl is not None and float(pc) < float(pl))
        ):
            return _ValidatedOutcome(
                accepted=False,
                quarantine_code="INVALID_OHLC",
                quarantine_status=LA.STATUS_DISPUTED,
                quarantine_reason="impossible_ohlc_bar",
                listing_date=resolved_ld.isoformat(),
                scheduled_listing_utc=sched_dt.isoformat(),
                outcome_available_utc=avail_dt.isoformat(),
                issue_exchange=issue_ex,
                selected_exchange=effective_ex,
                issue_price=iss_vals[0],
                px_open=po,
                secondary_observations=tuple(secondary_obs),
                candidate_details={"quotes": raw_list},
            )

    # 9. Exact Decimal gain calculation & verified zero classification
    res_iss = float(used_dicts[0]["final_issue_price"])
    res_open = float(used_dicts[0]["px_open"])
    res_high = next((float(d["px_high"]) for d in used_dicts if d["px_high"] is not None), None)
    res_low = next((float(d["px_low"]) for d in used_dicts if d["px_low"] is not None), None)
    res_close = next((float(d["px_close"]) for d in used_dicts if d["px_close"] is not None), None)
    currency = str(used_dicts[0].get("currency") or "INR")

    gain, cat = LA.reconstruct_opening_return(res_open, res_iss)
    if gain is None or cat == "invalid_return":
        return _ValidatedOutcome(
            accepted=False,
            quarantine_code="INVALID_NUMERIC_VALUE",
            quarantine_status=LA.STATUS_DISPUTED,
            quarantine_reason="gain_below_minus_100",
            listing_date=resolved_ld.isoformat(),
            scheduled_listing_utc=sched_dt.isoformat(),
            outcome_available_utc=avail_dt.isoformat(),
            issue_exchange=issue_ex,
            selected_exchange=effective_ex,
            issue_price=res_iss,
            px_open=res_open,
            candidate_details={"quotes": raw_list},
        )

    sources = tuple(sorted({str(d["provider"]) for d in used_dicts if d.get("provider")}))
    is_flat = False
    if cat == "flat":
        has_move = any(
            (d["px_high"] is not None and float(d["px_high"]) > float(d["px_open"]))
            or (d["px_low"] is not None and float(d["px_low"]) < float(d["px_open"]))
            or (d["px_close"] is not None and abs(float(d["px_close"]) - float(d["px_open"])) > 1e-9)
            for d in used_dicts
        )
        all_flat_bar = all(
            d["px_high"] is not None
            and d["px_low"] is not None
            and d["px_close"] is not None
            and float(d["px_high"]) == float(d["px_open"])
            and float(d["px_low"]) == float(d["px_open"])
            and float(d["px_close"]) == float(d["px_open"])
            for d in used_dicts
        )
        has_primary_ohlc_move = has_move and any(
            d["exchange"] in LA.EXCHANGE_PRIORITY and d["exchange"] == sel_ex for d in used_dicts
        )
        if (len(sources) >= 2 and not all_flat_bar) or has_primary_ohlc_move:
            is_flat = True
            label_status = LA.STATUS_VERIFIED_FLAT
            label_reason = "verified_flat_multi_source" if len(sources) >= 2 else "verified_flat_primary_ohlc"
        else:
            q_rsn = "degenerate_all_flat_bar" if all_flat_bar else "uncorroborated_zero_open_return"
            return _ValidatedOutcome(
                accepted=False,
                quarantine_code="PLACEHOLDER_ZERO",
                quarantine_status=LA.STATUS_PLACEHOLDER_ZERO,
                quarantine_reason=q_rsn,
                listing_date=resolved_ld.isoformat(),
                scheduled_listing_utc=sched_dt.isoformat(),
                outcome_available_utc=avail_dt.isoformat(),
                issue_exchange=issue_ex,
                selected_exchange=effective_ex,
                secondary_exchange_excluded=secondary_excluded,
                secondary_observations=tuple(secondary_obs),
                issue_price=res_iss,
                px_open=res_open,
                open_gain_pct=0.0,
                candidate_details={"quotes": raw_list},
            )
    else:
        label_status = LA.STATUS_VALID_NONZERO
        label_reason = "reconstructed"

    c_hash = FL._canon_checksum({
        "canonical_ipo_id": ref.canonical_ipo_id,
        "listing_date": resolved_ld.isoformat(),
        "outcome_available_utc": avail_dt.isoformat(),
        "selected_exchange": effective_ex,
        "issue_price": res_iss,
        "px_open": res_open,
        "px_high": res_high,
        "px_low": res_low,
        "px_close": res_close,
        "currency": currency,
        "open_gain_pct": float(gain),
        "label_status": label_status,
        "sources": list(sources),
        "quotes": used_dicts,
    })

    return _ValidatedOutcome(
        accepted=True,
        state_signal="observed",
        listing_date=resolved_ld.isoformat(),
        scheduled_listing_utc=sched_dt.isoformat(),
        outcome_available_utc=avail_dt.isoformat(),
        provider_published_utc=prov_published_iso,
        first_observed_utc=first_obs_iso,
        observed_at_utc=obs_iso,
        timestamp_provenance=tp_resolved,
        primary_eval_eligible=(not effective_ex.endswith("_fallback") and (tp_resolved in TRUSTED_AVAILABILITY_PROVENANCES or tp_resolved == "multi_source")),
        issue_exchange=issue_ex,
        selected_exchange=effective_ex,
        secondary_exchange_excluded=secondary_excluded,
        secondary_observations=tuple(secondary_obs),
        issue_price=res_iss,
        px_open=res_open,
        px_high=res_high,
        px_low=res_low,
        px_close=res_close,
        currency=currency,
        open_gain_pct=float(gain),
        is_verified_flat=is_flat,
        label_status=label_status,
        label_reason=label_reason,
        sources=sources,
        quotes=tuple(used_dicts),
        content_hash=c_hash,
    )


# ---- Additive SQLite Schema & Audit Helpers ---------------------------------
def _ensure_outcome_tables(conn: sqlite3.Connection) -> None:
    conn.execute("PRAGMA foreign_keys=ON")
    if FL._table_exists(conn, OUTCOME_MIGRATIONS_TABLE):
        row = conn.execute(f"SELECT COALESCE(MAX(version), 0) FROM {OUTCOME_MIGRATIONS_TABLE}").fetchone()
        if row and int(row[0]) >= OUTCOME_SCHEMA_VERSION:
            return
    now_iso = FL._utc_now_iso()
    conn.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {OUTCOME_MIGRATIONS_TABLE} (
            version INTEGER PRIMARY KEY,
            applied_at_utc TEXT NOT NULL,
            description TEXT NOT NULL
        )
        """
    )
    conn.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {OUTCOME_REGISTRY_TABLE} (
            canonical_ipo_id TEXT PRIMARY KEY,
            ipo_id TEXT NOT NULL,
            company_name TEXT NOT NULL,
            market_segment TEXT NOT NULL,
            issue_exchange TEXT NOT NULL,
            symbol TEXT NOT NULL,
            exchange_symbols_json TEXT NOT NULL,
            isin TEXT,
            open_date TEXT,
            close_date TEXT,
            scheduled_listing_date TEXT,
            registered_at_utc TEXT NOT NULL,
            payload_json TEXT NOT NULL,
            record_checksum TEXT NOT NULL
        )
        """
    )
    conn.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {OUTCOME_STATE_EVENTS_TABLE} (
            state_event_id TEXT PRIMARY KEY,
            canonical_ipo_id TEXT NOT NULL,
            state_seq INTEGER NOT NULL,
            state TEXT NOT NULL,
            previous_state TEXT,
            reason TEXT NOT NULL,
            effective_date TEXT,
            recorded_at_utc TEXT NOT NULL,
            payload_json TEXT NOT NULL,
            record_checksum TEXT NOT NULL,
            UNIQUE (canonical_ipo_id, state_seq),
            FOREIGN KEY (canonical_ipo_id) REFERENCES {OUTCOME_REGISTRY_TABLE}(canonical_ipo_id)
        )
        """
    )
    conn.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {OUTCOME_OBSERVATIONS_TABLE} (
            observation_id TEXT PRIMARY KEY,
            canonical_ipo_id TEXT,
            provider TEXT NOT NULL,
            provider_record_id TEXT NOT NULL,
            exchange TEXT NOT NULL,
            symbol TEXT NOT NULL,
            isin TEXT,
            listing_date TEXT,
            final_issue_price REAL,
            px_open REAL,
            px_high REAL,
            px_low REAL,
            px_close REAL,
            currency TEXT NOT NULL,
            source_published_utc TEXT,
            observed_at_utc TEXT,
            ingested_at_utc TEXT NOT NULL,
            timestamp_provenance TEXT NOT NULL,
            obs_fingerprint TEXT NOT NULL UNIQUE,
            payload_json TEXT NOT NULL,
            record_checksum TEXT NOT NULL
        )
        """
    )
    conn.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {OUTCOME_EVENTS_TABLE} (
            outcome_id TEXT PRIMARY KEY,
            canonical_ipo_id TEXT NOT NULL,
            ipo_id TEXT NOT NULL,
            company_name TEXT NOT NULL,
            market_segment TEXT NOT NULL,
            selected_exchange TEXT NOT NULL,
            issue_exchange TEXT NOT NULL,
            symbol TEXT NOT NULL,
            isin TEXT,
            revision_seq INTEGER NOT NULL,
            supersedes_outcome_id TEXT,
            event_kind TEXT NOT NULL,
            revision_reason TEXT,
            idempotency_key TEXT NOT NULL,
            content_hash TEXT NOT NULL,
            listing_date TEXT NOT NULL,
            scheduled_listing_utc TEXT NOT NULL,
            outcome_available_utc TEXT NOT NULL,
            provider_published_utc TEXT,
            first_observed_utc TEXT,
            observed_at_utc TEXT,
            ingested_at_utc TEXT NOT NULL,
            validated_at_utc TEXT NOT NULL,
            committed_at_utc TEXT NOT NULL,
            timestamp_provenance TEXT NOT NULL,
            primary_eval_eligible INTEGER NOT NULL,
            secondary_exchange_excluded INTEGER NOT NULL,
            issue_price REAL NOT NULL,
            px_open REAL NOT NULL,
            px_high REAL,
            px_low REAL,
            px_close REAL,
            currency TEXT NOT NULL,
            open_gain_pct REAL NOT NULL,
            positive_listing INTEGER NOT NULL,
            is_verified_flat INTEGER NOT NULL,
            label_status TEXT NOT NULL,
            label_reason TEXT NOT NULL,
            calculation_policy_version TEXT NOT NULL,
            sources_json TEXT NOT NULL,
            observation_ids_json TEXT NOT NULL,
            payload_json TEXT NOT NULL,
            record_checksum TEXT NOT NULL,
            UNIQUE (canonical_ipo_id, revision_seq),
            UNIQUE (canonical_ipo_id, idempotency_key),
            FOREIGN KEY (supersedes_outcome_id) REFERENCES {OUTCOME_EVENTS_TABLE}(outcome_id)
        )
        """
    )
    conn.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {OUTCOME_LINKS_TABLE} (
            link_id TEXT PRIMARY KEY,
            prediction_id TEXT NOT NULL,
            experiment_id TEXT NOT NULL,
            canonical_ipo_id TEXT NOT NULL,
            market_segment TEXT NOT NULL,
            requested_stage TEXT NOT NULL,
            outcome_id TEXT NOT NULL,
            linked_revision_seq INTEGER NOT NULL,
            forecast_checksum TEXT NOT NULL,
            outcome_checksum TEXT NOT NULL,
            linkage_status TEXT NOT NULL,
            temporal_eligible INTEGER NOT NULL,
            counts_toward_eval_denominator INTEGER NOT NULL,
            counts_toward_paired_eval INTEGER NOT NULL,
            linked_at_utc TEXT NOT NULL,
            payload_json TEXT NOT NULL,
            record_checksum TEXT NOT NULL,
            UNIQUE (prediction_id, outcome_id),
            FOREIGN KEY (prediction_id) REFERENCES {FL.FORECAST_TABLE}(prediction_id),
            FOREIGN KEY (outcome_id) REFERENCES {OUTCOME_EVENTS_TABLE}(outcome_id)
        )
        """
    )
    conn.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {OUTCOME_QUARANTINE_TABLE} (
            quarantine_id TEXT PRIMARY KEY,
            canonical_ipo_id TEXT,
            prediction_id TEXT,
            experiment_id TEXT,
            market_segment TEXT,
            requested_stage TEXT,
            quarantine_hash TEXT NOT NULL UNIQUE,
            quarantine_status TEXT NOT NULL,
            quarantine_reason TEXT NOT NULL,
            quarantine_code TEXT NOT NULL,
            existing_outcome_id TEXT,
            listing_date TEXT,
            selected_exchange TEXT,
            issue_price REAL,
            px_open REAL,
            candidate_open_gain_pct REAL,
            quarantined_at_utc TEXT NOT NULL,
            payload_json TEXT NOT NULL,
            record_checksum TEXT NOT NULL
        )
        """
    )
    conn.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {OUTCOME_QUARANTINE_RES_TABLE} (
            resolution_id TEXT PRIMARY KEY,
            quarantine_id TEXT NOT NULL UNIQUE,
            decision TEXT NOT NULL,
            reviewer TEXT NOT NULL,
            resolution_reason TEXT NOT NULL,
            resulting_outcome_id TEXT,
            reviewed_at_utc TEXT NOT NULL,
            payload_json TEXT NOT NULL,
            record_checksum TEXT NOT NULL,
            FOREIGN KEY (quarantine_id) REFERENCES {OUTCOME_QUARANTINE_TABLE}(quarantine_id)
        )
        """
    )
    conn.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {OUTCOME_AUDIT_TABLE} (
            event_id INTEGER PRIMARY KEY AUTOINCREMENT,
            event_time_utc TEXT NOT NULL,
            event_type TEXT NOT NULL,
            canonical_ipo_id TEXT,
            prediction_id TEXT,
            outcome_id TEXT,
            details_json TEXT NOT NULL,
            event_checksum TEXT NOT NULL
        )
        """
    )
    for tbl in (
        OUTCOME_REGISTRY_TABLE,
        OUTCOME_STATE_EVENTS_TABLE,
        OUTCOME_OBSERVATIONS_TABLE,
        OUTCOME_EVENTS_TABLE,
        OUTCOME_LINKS_TABLE,
        OUTCOME_QUARANTINE_TABLE,
        OUTCOME_QUARANTINE_RES_TABLE,
        OUTCOME_AUDIT_TABLE,
    ):
        conn.execute(
            f"CREATE TRIGGER IF NOT EXISTS {tbl}_no_update BEFORE UPDATE ON {tbl} "
            f"BEGIN SELECT RAISE(ABORT, '{tbl} is immutable'); END"
        )
        conn.execute(
            f"CREATE TRIGGER IF NOT EXISTS {tbl}_no_delete BEFORE DELETE ON {tbl} "
            f"BEGIN SELECT RAISE(ABORT, '{tbl} is immutable'); END"
        )
    conn.execute(
        f"INSERT OR IGNORE INTO {OUTCOME_MIGRATIONS_TABLE} (version, applied_at_utc, description) VALUES (?, ?, ?)",
        (OUTCOME_SCHEMA_VERSION, now_iso, "Task 08C normalized immutable listing outcome ledger, quarantine, and forecast linkage"),
    )


def _append_outcome_audit(
    conn: sqlite3.Connection,
    *,
    event_type: str,
    canonical_ipo_id: str | None = None,
    prediction_id: str | None = None,
    outcome_id: str | None = None,
    details: Mapping[str, Any] | None = None,
    now_iso: str,
) -> None:
    clean = redact_mapping(dict(details or {}))
    djson = json.dumps(clean, sort_keys=True, separators=(",", ":"), default=str)
    ev_p = {
        "event_time_utc": str(now_iso),
        "event_type": str(event_type),
        "canonical_ipo_id": canonical_ipo_id,
        "prediction_id": prediction_id,
        "outcome_id": outcome_id,
        "details_json": djson,
    }
    csum = FL._canon_checksum(ev_p)
    conn.execute(
        f"""
        INSERT INTO {OUTCOME_AUDIT_TABLE} (
            event_time_utc, event_type, canonical_ipo_id, prediction_id, outcome_id, details_json, event_checksum
        ) VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (str(now_iso), str(event_type), canonical_ipo_id, prediction_id, outcome_id, djson, csum),
    )


# ---- Authoritative OutcomeStore --------------------------------------------
class OutcomeStore:
    """Concurrency-safe normalized SQLite store inside `research_ledger.sqlite` for Task 08C outcomes."""

    def __init__(
        self,
        db_path: Path | str | None = None,
        *,
        sleep_fn: Callable[[float], None] | None = None,
        busy_timeout_ms: int = 10000,
    ) -> None:
        self.db_path = Path(db_path or config.RESEARCH_DB)
        self._sleep = sleep_fn or FL.time.sleep
        self._busy_timeout_ms = max(1, int(busy_timeout_ms))
        self.lock_retries_observed = 0
        self.lock_failures_observed = 0
        FL.migrate_ledger(self.db_path)
        self._run_tx(lambda _conn: None)

    def _run_tx(self, fn: Callable[[sqlite3.Connection], Any]) -> Any:
        lock_stats = {"retries": 0, "failures": 0}
        try:
            def _wrapped(conn: sqlite3.Connection) -> Any:
                _ensure_outcome_tables(conn)
                return fn(conn)

            return FL._run_write_tx(
                self.db_path,
                _wrapped,
                sleep_fn=self._sleep,
                lock_stats=lock_stats,
                busy_timeout_ms=self._busy_timeout_ms,
            )
        finally:
            self.lock_retries_observed += lock_stats["retries"]
            self.lock_failures_observed += lock_stats["failures"]

    # ---- Registry & State Progression --------------------------------------
    @staticmethod
    def _ensure_registered_in_tx(
        conn: sqlite3.Connection,
        ref: IssueIdentityRef,
        *,
        initial_state: str = "AWAITING_LISTING",
        reason: str = "registered",
        now_iso: str,
    ) -> tuple[OutcomeRegistryRecord, bool]:
        row = conn.execute(
            f"SELECT payload_json, record_checksum FROM {OUTCOME_REGISTRY_TABLE} WHERE canonical_ipo_id = ?",
            (ref.canonical_ipo_id,),
        ).fetchone()
        if row is not None:
            reg = verify_registry_record_integrity(json.loads(str(row[0])))
            if not hmac.compare_digest(reg.record_checksum, str(row[1])):
                raise OutcomeIntegrityError(f"outcome_registry:{ref.canonical_ipo_id}:column_checksum_mismatch")
            return reg, False

        ex_syms = dict(ref.exchange_symbols or {})
        if ref.symbol and not ex_syms:
            for tk in LA.normalize_exchange_tokens(ref.issue_exchange):
                ex_syms[tk] = ref.symbol.upper()
        payload = {
            "canonical_ipo_id": ref.canonical_ipo_id,
            "ipo_id": ref.ipo_id or ref.canonical_ipo_id,
            "company_name": ref.company_name,
            "market_segment": ref.market_segment,
            "issue_exchange": ",".join(LA.normalize_exchange_tokens(ref.issue_exchange)),
            "symbol": ref.symbol.strip().upper(),
            "exchange_symbols": ex_syms,
            "isin": ref.isin,
            "open_date": cutoffs.coerce_date(ref.open_date).isoformat() if ref.open_date else None,
            "close_date": cutoffs.coerce_date(ref.close_date).isoformat() if ref.close_date else None,
            "scheduled_listing_date": cutoffs.coerce_date(ref.scheduled_listing_date).isoformat() if ref.scheduled_listing_date else None,
            "registered_at_utc": now_iso,
        }
        csum = FL._canon_checksum(_registry_payload(payload))
        reg = OutcomeRegistryRecord(**payload, record_checksum=csum)
        pjson = json.dumps(reg.to_dict(), sort_keys=True, separators=(",", ":"), default=str)
        conn.execute(
            f"""
            INSERT INTO {OUTCOME_REGISTRY_TABLE} (
                canonical_ipo_id, ipo_id, company_name, market_segment, issue_exchange,
                symbol, exchange_symbols_json, isin, open_date, close_date,
                scheduled_listing_date, registered_at_utc, payload_json, record_checksum
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                reg.canonical_ipo_id, reg.ipo_id, reg.company_name, reg.market_segment,
                reg.issue_exchange, reg.symbol,
                json.dumps(reg.exchange_symbols, sort_keys=True, separators=(",", ":")),
                reg.isin, reg.open_date, reg.close_date, reg.scheduled_listing_date,
                reg.registered_at_utc, pjson, reg.record_checksum,
            ),
        )
        OutcomeStore._append_state_in_tx(
            conn,
            canonical_ipo_id=reg.canonical_ipo_id,
            target_state=initial_state,
            reason=reason,
            effective_date=reg.scheduled_listing_date,
            now_iso=now_iso,
        )
        return reg, True

    @staticmethod
    def _latest_state_in_tx(
        conn: sqlite3.Connection, canonical_ipo_id: str, *, as_of_utc: datetime | None = None,
    ) -> OutcomeStateEvent | None:
        rows = conn.execute(
            f"SELECT payload_json, record_checksum FROM {OUTCOME_STATE_EVENTS_TABLE} "
            "WHERE canonical_ipo_id = ? ORDER BY state_seq DESC", (canonical_ipo_id,),
        )
        for payload, checksum in rows:
            ev = verify_state_event_integrity(json.loads(str(payload)))
            if not hmac.compare_digest(ev.record_checksum, str(checksum)):
                raise OutcomeIntegrityError(f"outcome_state:{ev.state_event_id}:column_checksum_mismatch")
            if as_of_utc is None or cutoffs.normalize_utc(ev.recorded_at_utc) <= as_of_utc:
                return ev
        return None

    @staticmethod
    def _append_state_in_tx(
        conn: sqlite3.Connection,
        *,
        canonical_ipo_id: str,
        target_state: str,
        reason: str,
        effective_date: str | None = None,
        details: Mapping[str, Any] | None = None,
        now_iso: str,
    ) -> OutcomeStateEvent:
        prev = OutcomeStore._latest_state_in_tx(conn, canonical_ipo_id)
        if prev is not None:
            validate_reconciliation_transition(prev.state, target_state)
            seq = prev.state_seq + 1
            prev_st = prev.state
        else:
            if target_state not in RECONCILIATION_STATES:
                raise OutcomeStateError(f"unknown reconciliation state {target_state!r}")
            seq = 1
            prev_st = None
        se_id = str(uuid.uuid4())
        payload = {
            "state_event_id": se_id,
            "canonical_ipo_id": canonical_ipo_id,
            "state_seq": seq,
            "state": target_state,
            "previous_state": prev_st,
            "reason": str(reason or target_state),
            "effective_date": effective_date,
            "recorded_at_utc": now_iso,
            "details": redact_mapping(dict(details or {})),
        }
        csum = FL._canon_checksum(_state_event_payload(payload))
        ev = OutcomeStateEvent(**payload, record_checksum=csum)
        pjson = json.dumps(ev.to_dict(), sort_keys=True, separators=(",", ":"), default=str)
        conn.execute(
            f"""
            INSERT INTO {OUTCOME_STATE_EVENTS_TABLE} (
                state_event_id, canonical_ipo_id, state_seq, state, previous_state,
                reason, effective_date, recorded_at_utc, payload_json, record_checksum
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ev.state_event_id, ev.canonical_ipo_id, ev.state_seq, ev.state, ev.previous_state,
                ev.reason, ev.effective_date, ev.recorded_at_utc, pjson, ev.record_checksum,
            ),
        )
        _append_outcome_audit(
            conn,
            event_type="IPO_STATE_CHANGED",
            canonical_ipo_id=canonical_ipo_id,
            details={"from": prev_st, "to": target_state, "reason": ev.reason, "effective_date": effective_date},
            now_iso=now_iso,
        )
        return ev

    def register_ipo(
        self,
        ref: IssueIdentityRef | None = None,
        *,
        canonical_ipo_id: str | None = None,
        ipo_id: str | None = None,
        company_name: str = "",
        market_segment: str = "IN_MAIN",
        issue_exchange: str = "",
        symbol: str = "",
        exchange_symbols: Mapping[str, str] | None = None,
        isin: str | None = None,
        open_date: date | str | None = None,
        close_date: date | str | None = None,
        scheduled_listing_date: date | str | None = None,
        initial_state: str = "AWAITING_LISTING",
        now_utc: datetime | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> OutcomeRegistryRecord:
        if ref is None:
            cid = F.canonical_ipo_id(canonical_ipo_id or ipo_id or "") or str(canonical_ipo_id or ipo_id or "")
            if not cid:
                raise ValueError("canonical_ipo_id or ipo_id is required")
            norm_isin, bad_isin = OS.normalize_isin(isin)
            if bad_isin:
                raise ValueError(f"invalid ISIN format: {isin!r}")
            ref = IssueIdentityRef(
                canonical_ipo_id=cid,
                ipo_id=str(ipo_id or cid),
                company_name=company_name,
                market_segment=market_segment,
                issue_exchange=issue_exchange,
                symbol=symbol.strip().upper(),
                exchange_symbols={k.upper(): v.upper() for k, v in dict(exchange_symbols or {}).items()},
                isin=norm_isin,
                open_date=cutoffs.coerce_date(open_date).isoformat() if open_date else None,
                close_date=cutoffs.coerce_date(close_date).isoformat() if close_date else None,
                scheduled_listing_date=cutoffs.coerce_date(scheduled_listing_date).isoformat() if scheduled_listing_date else None,
            )

        def _tx(conn: sqlite3.Connection) -> OutcomeRegistryRecord:
            now_iso = _utc_now(clock=clock, now_utc=now_utc).isoformat()
            reg, _ = self._ensure_registered_in_tx(conn, ref, initial_state=initial_state, now_iso=now_iso)
            return reg

        return self._run_tx(_tx)

    def update_listing_state(
        self,
        canonical_ipo_id: str,
        target_state: str,
        *,
        reason: str = "",
        effective_date: date | str | None = None,
        details: Mapping[str, Any] | None = None,
        now_utc: datetime | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> OutcomeStateEvent:
        cid = F.canonical_ipo_id(canonical_ipo_id) or str(canonical_ipo_id)
        eff_iso = cutoffs.coerce_date(effective_date).isoformat() if effective_date else None

        def _tx(conn: sqlite3.Connection) -> OutcomeStateEvent:
            row = conn.execute(
                f"SELECT 1 FROM {OUTCOME_REGISTRY_TABLE} WHERE canonical_ipo_id = ?", (cid,)
            ).fetchone()
            if row is None:
                raise OutcomeStateError(f"IPO {cid!r} not registered in outcome registry")
            now_iso = _utc_now(clock=clock, now_utc=now_utc).isoformat()
            return self._append_state_in_tx(
                conn,
                canonical_ipo_id=cid,
                target_state=target_state,
                reason=reason or target_state.lower(),
                effective_date=eff_iso,
                details=details,
                now_iso=now_iso,
            )

        return self._run_tx(_tx)

    # ---- Known Identity Aggregation & Raw Obs Persistence -------------------
    @staticmethod
    def _collect_known_issues_in_tx(
        conn: sqlite3.Connection,
        extra_known: Sequence[IssueIdentityRef] = (),
    ) -> list[IssueIdentityRef]:
        by_cid: dict[str, IssueIdentityRef] = {}
        if FL._table_exists(conn, OUTCOME_REGISTRY_TABLE):
            for r in conn.execute(f"SELECT payload_json, record_checksum FROM {OUTCOME_REGISTRY_TABLE}").fetchall():
                reg = verify_registry_record_integrity(json.loads(str(r[0])))
                if not hmac.compare_digest(reg.record_checksum, str(r[1])):
                    raise OutcomeIntegrityError(f"outcome_registry:{reg.canonical_ipo_id}:checksum_mismatch")
                by_cid[reg.canonical_ipo_id] = IssueIdentityRef(
                    canonical_ipo_id=reg.canonical_ipo_id,
                    ipo_id=reg.ipo_id,
                    company_name=reg.company_name,
                    market_segment=reg.market_segment,
                    issue_exchange=reg.issue_exchange,
                    symbol=reg.symbol,
                    exchange_symbols=dict(reg.exchange_symbols),
                    isin=reg.isin,
                    open_date=reg.open_date,
                    close_date=reg.close_date,
                    scheduled_listing_date=reg.scheduled_listing_date,
                )
        if FL._table_exists(conn, FL.FORECAST_TABLE):
            for (pj, csum) in conn.execute(
                f"SELECT payload_json, record_checksum FROM {FL.FORECAST_TABLE}"
            ).fetchall():
                try:
                    fc = FL.verify_prospective_record_integrity(json.loads(str(pj)))
                    if not hmac.compare_digest(fc.record_checksum, str(csum)):
                        continue
                except Exception:
                    continue
                if fc.canonical_ipo_id not in by_cid:
                    sched_ld = None
                    if fc.outcome_available_utc:
                        sched_ld = cutoffs.normalize_utc(fc.outcome_available_utc).astimezone(cutoffs.IST).date().isoformat()
                    by_cid[fc.canonical_ipo_id] = IssueIdentityRef(
                        canonical_ipo_id=fc.canonical_ipo_id,
                        ipo_id=fc.ipo_id,
                        company_name=fc.company_name,
                        market_segment=fc.market_segment,
                        scheduled_listing_date=sched_ld,
                    )
        for ex in extra_known:
            by_cid[ex.canonical_ipo_id] = ex
        return list(by_cid.values())

    @staticmethod
    def _record_raw_observations_in_tx(
        conn: sqlite3.Connection,
        observations: Sequence[OS.NormalizedOutcomeObservation],
        *,
        canonical_ipo_id: str | None,
        now_iso: str,
    ) -> tuple[tuple[str, ...], int]:
        obs_ids: list[str] = []
        suppressed = 0
        for obs in observations:
            prev = conn.execute(
                f"SELECT observation_id, payload_json, record_checksum FROM {OUTCOME_OBSERVATIONS_TABLE} WHERE obs_fingerprint = ?",
                (obs.obs_fingerprint,),
            ).fetchone()
            if prev is not None:
                suppressed += 1
                obs_ids.append(str(prev[0]))
                _append_outcome_audit(
                    conn,
                    event_type="DUPLICATE_OBSERVATION_SUPPRESSED",
                    canonical_ipo_id=canonical_ipo_id or obs.canonical_ipo_id,
                    details={"observation_id": str(prev[0]), "provider": obs.provider, "obs_fingerprint": obs.obs_fingerprint},
                    now_iso=now_iso,
                )
                continue
            oid = str(uuid.uuid4())
            payload_dict = obs.to_dict()
            rec_dict = {
                "observation_id": oid,
                "canonical_ipo_id": canonical_ipo_id or obs.canonical_ipo_id,
                "provider": obs.provider,
                "provider_record_id": obs.provider_record_id,
                "exchange": obs.exchange,
                "symbol": obs.symbol,
                "isin": obs.isin,
                "listing_date": obs.listing_date,
                "final_issue_price": obs.final_issue_price,
                "px_open": obs.px_open,
                "px_high": obs.px_high,
                "px_low": obs.px_low,
                "px_close": obs.px_close,
                "currency": obs.currency,
                "source_published_utc": obs.source_published_utc,
                "observed_at_utc": obs.observed_at_utc,
                "ingested_at_utc": now_iso,
                "timestamp_provenance": obs.timestamp_provenance,
                "obs_fingerprint": obs.obs_fingerprint,
                "payload": payload_dict,
            }
            csum = FL._canon_checksum(_observation_payload(rec_dict))
            pjson = json.dumps({**rec_dict, "record_checksum": csum}, sort_keys=True, separators=(",", ":"), default=str)
            conn.execute(
                f"""
                INSERT INTO {OUTCOME_OBSERVATIONS_TABLE} (
                    observation_id, canonical_ipo_id, provider, provider_record_id, exchange, symbol, isin,
                    listing_date, final_issue_price, px_open, px_high, px_low, px_close, currency,
                    source_published_utc, observed_at_utc, ingested_at_utc, timestamp_provenance,
                    obs_fingerprint, payload_json, record_checksum
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    oid, rec_dict["canonical_ipo_id"], obs.provider, obs.provider_record_id, obs.exchange,
                    obs.symbol, obs.isin, obs.listing_date, obs.final_issue_price, obs.px_open,
                    obs.px_high, obs.px_low, obs.px_close, obs.currency, obs.source_published_utc,
                    obs.observed_at_utc, now_iso, obs.timestamp_provenance, obs.obs_fingerprint,
                    pjson, csum,
                ),
            )
            obs_ids.append(oid)
        return tuple(obs_ids), suppressed

    @staticmethod
    def _insert_quarantine_in_tx(
        conn: sqlite3.Connection,
        *,
        canonical_ipo_id: str | None,
        prediction_id: str | None,
        experiment_id: str | None,
        market_segment: str | None,
        requested_stage: str | None,
        quarantine_code: str,
        quarantine_status: str,
        quarantine_reason: str,
        existing_outcome_id: str | None,
        listing_date: str | None,
        selected_exchange: str | None,
        issue_price: float | None,
        px_open: float | None,
        candidate_open_gain_pct: float | None,
        observation_ids: Sequence[str],
        candidate_details: Mapping[str, Any],
        now_iso: str,
    ) -> tuple[QuarantinedOutcomeRecord, bool]:
        clean_det = redact_mapping(dict(candidate_details))
        q_hash = FL._canon_checksum({
            "canonical_ipo_id": canonical_ipo_id,
            "prediction_id": prediction_id,
            "quarantine_code": quarantine_code,
            "quarantine_status": quarantine_status,
            "quarantine_reason": quarantine_reason,
            "existing_outcome_id": existing_outcome_id,
            "listing_date": listing_date,
            "selected_exchange": selected_exchange,
            "issue_price": issue_price,
            "px_open": px_open,
            "candidate_open_gain_pct": candidate_open_gain_pct,
            "candidate_details": clean_det,
        })
        prev = conn.execute(
            f"SELECT payload_json, record_checksum FROM {OUTCOME_QUARANTINE_TABLE} WHERE quarantine_hash = ?",
            (q_hash,),
        ).fetchone()
        if prev is not None:
            q_rec = verify_quarantine_record_integrity(json.loads(str(prev[0])))
            if not hmac.compare_digest(q_rec.record_checksum, str(prev[1])):
                raise OutcomeIntegrityError(f"quarantine:{q_rec.quarantine_id}:column_checksum_mismatch")
            return q_rec, False

        qid = str(uuid.uuid4())
        payload = {
            "quarantine_id": qid,
            "canonical_ipo_id": canonical_ipo_id,
            "prediction_id": prediction_id,
            "experiment_id": experiment_id,
            "market_segment": market_segment,
            "requested_stage": requested_stage,
            "quarantine_hash": q_hash,
            "quarantine_status": quarantine_status,
            "quarantine_reason": quarantine_reason,
            "quarantine_code": quarantine_code,
            "existing_outcome_id": existing_outcome_id,
            "listing_date": listing_date,
            "selected_exchange": selected_exchange,
            "issue_price": issue_price,
            "px_open": px_open,
            "candidate_open_gain_pct": candidate_open_gain_pct,
            "quarantined_at_utc": now_iso,
            "observation_ids": tuple(str(x) for x in observation_ids),
            "candidate_details": clean_det,
        }
        csum = FL._canon_checksum(_quarantine_payload(payload))
        q_rec = QuarantinedOutcomeRecord(**payload, record_checksum=csum)
        pjson = json.dumps(q_rec.to_dict(), sort_keys=True, separators=(",", ":"), default=str)
        conn.execute(
            f"""
            INSERT INTO {OUTCOME_QUARANTINE_TABLE} (
                quarantine_id, canonical_ipo_id, prediction_id, experiment_id, market_segment,
                requested_stage, quarantine_hash, quarantine_status, quarantine_reason,
                quarantine_code, existing_outcome_id, listing_date, selected_exchange,
                issue_price, px_open, candidate_open_gain_pct, quarantined_at_utc,
                payload_json, record_checksum
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                q_rec.quarantine_id, q_rec.canonical_ipo_id, q_rec.prediction_id, q_rec.experiment_id,
                q_rec.market_segment, q_rec.requested_stage, q_rec.quarantine_hash, q_rec.quarantine_status,
                q_rec.quarantine_reason, q_rec.quarantine_code, q_rec.existing_outcome_id,
                q_rec.listing_date, q_rec.selected_exchange, q_rec.issue_price, q_rec.px_open,
                q_rec.candidate_open_gain_pct, q_rec.quarantined_at_utc, pjson, q_rec.record_checksum,
            ),
        )
        _append_outcome_audit(
            conn,
            event_type="OUTCOME_QUARANTINED",
            canonical_ipo_id=canonical_ipo_id,
            prediction_id=prediction_id,
            details={"quarantine_id": qid, "quarantine_code": quarantine_code, "reason": quarantine_reason},
            now_iso=now_iso,
        )
        return q_rec, True

    # ---- Forecast Linkage Across Experiments & Stages ----------------------
    @staticmethod
    def _link_event_to_forecasts_in_tx(
        conn: sqlite3.Connection,
        *,
        event: ListingOutcomeEvent,
        target_prediction_ids: Sequence[str] | None = None,
        obs_ids: Sequence[str] = (),
        now_iso: str,
    ) -> tuple[PredictionOutcomeLink, ...]:
        if not FL._table_exists(conn, FL.FORECAST_TABLE):
            return ()
        where = "WHERE canonical_ipo_id = ?"
        params: list[Any] = [event.canonical_ipo_id]
        if target_prediction_ids:
            placeholders = ",".join("?" for _ in target_prediction_ids)
            where += f" AND prediction_id IN ({placeholders})"
            params.extend(str(p) for p in target_prediction_ids)
        rows = conn.execute(
            f"SELECT prediction_id, payload_json, record_checksum FROM {FL.FORECAST_TABLE} {where} ORDER BY predicted_at_utc ASC, prediction_id ASC",
            params,
        ).fetchall()

        exp_statuses = {
            str(r[0]): str(r[1])
            for r in conn.execute(f"SELECT experiment_id, status FROM {FL.EXPERIMENTS_TABLE}").fetchall()
        }
        avail_dt = cutoffs.normalize_utc(event.outcome_available_utc)
        links: list[PredictionOutcomeLink] = []

        for pid, pjson, csum in rows:
            pid_str = str(pid)
            existing_link = conn.execute(
                f"SELECT payload_json, record_checksum FROM {OUTCOME_LINKS_TABLE} WHERE prediction_id = ? AND outcome_id = ?",
                (pid_str, event.outcome_id),
            ).fetchone()
            if existing_link is not None:
                lnk = verify_outcome_link_integrity(json.loads(str(existing_link[0])))
                if not hmac.compare_digest(lnk.record_checksum, str(existing_link[1])):
                    raise OutcomeIntegrityError(f"outcome_link:{lnk.link_id}:column_checksum_mismatch")
                links.append(lnk)
                continue

            try:
                fc = FL.verify_prospective_record_integrity(json.loads(str(pjson)))
                if not hmac.compare_digest(fc.record_checksum, str(csum)):
                    raise OutcomeIntegrityError("column checksum mismatch")
            except Exception as exc:
                OutcomeStore._insert_quarantine_in_tx(
                    conn,
                    canonical_ipo_id=event.canonical_ipo_id,
                    prediction_id=pid_str,
                    experiment_id=None,
                    market_segment=event.market_segment,
                    requested_stage=None,
                    quarantine_code="CORRUPT_FORECAST_RECORD",
                    quarantine_status=LA.STATUS_DISPUTED,
                    quarantine_reason=f"corrupt_forecast_record:{type(exc).__name__}",
                    existing_outcome_id=event.outcome_id,
                    listing_date=event.listing_date,
                    selected_exchange=event.selected_exchange,
                    issue_price=event.issue_price,
                    px_open=event.px_open,
                    candidate_open_gain_pct=event.open_gain_pct,
                    observation_ids=obs_ids,
                    candidate_details={"error": redact_diagnostic(str(exc))},
                    now_iso=now_iso,
                )
                continue

            exp_st = exp_statuses.get(fc.experiment_id, "UNKNOWN")
            pred_dt = max(cutoffs.normalize_utc(fc.predicted_at_utc), cutoffs.normalize_utc(fc.committed_at_utc))
            reasons: list[str] = []

            if fc.market_segment != event.market_segment:
                OutcomeStore._insert_quarantine_in_tx(
                    conn,
                    canonical_ipo_id=event.canonical_ipo_id,
                    prediction_id=fc.prediction_id,
                    experiment_id=fc.experiment_id,
                    market_segment=fc.market_segment,
                    requested_stage=fc.requested_stage,
                    quarantine_code="MARKET_SEGMENT_MISMATCH",
                    quarantine_status=LA.STATUS_DISPUTED,
                    quarantine_reason=f"forecast_segment_{fc.market_segment}_!=_outcome_{event.market_segment}",
                    existing_outcome_id=event.outcome_id,
                    listing_date=event.listing_date,
                    selected_exchange=event.selected_exchange,
                    issue_price=event.issue_price,
                    px_open=event.px_open,
                    candidate_open_gain_pct=event.open_gain_pct,
                    observation_ids=obs_ids,
                    candidate_details={"forecast_segment": fc.market_segment, "outcome_segment": event.market_segment},
                    now_iso=now_iso,
                )
                continue

            # Strict pre-outcome check (`<`, rejecting `==` equality!)
            temp_ok = pred_dt < avail_dt and (fc.temporal_status == "valid_prospective")
            if pred_dt >= avail_dt:
                reasons.append("outcome_available_at_or_before_forecast_created")
                OutcomeStore._insert_quarantine_in_tx(
                    conn,
                    canonical_ipo_id=event.canonical_ipo_id,
                    prediction_id=fc.prediction_id,
                    experiment_id=fc.experiment_id,
                    market_segment=fc.market_segment,
                    requested_stage=fc.requested_stage,
                    quarantine_code="OUTCOME_BEFORE_PREDICTION",
                    quarantine_status=LA.STATUS_DISPUTED,
                    quarantine_reason="forecast_created_at_or_after_outcome_available",
                    existing_outcome_id=event.outcome_id,
                    listing_date=event.listing_date,
                    selected_exchange=event.selected_exchange,
                    issue_price=event.issue_price,
                    px_open=event.px_open,
                    candidate_open_gain_pct=event.open_gain_pct,
                    observation_ids=obs_ids,
                    candidate_details={"predicted_at_utc": fc.predicted_at_utc, "outcome_available_utc": event.outcome_available_utc},
                    now_iso=now_iso,
                )

            counts_denom = not bool(fc.is_reused_estimate)
            if exp_st in INCOMPATIBLE_LINK_EXPERIMENT_STATUSES:
                linkage_status = "EXCLUDED_EXPERIMENT_INCOMPATIBLE"
                counts_paired = False
                counts_denom = False
                reasons.append(f"experiment_status:{exp_st}")
            elif not event.primary_eval_eligible:
                linkage_status = "EXCLUDED_UNKNOWN_OUTCOME_PROVENANCE"
                counts_paired = False
                reasons.append("outcome_primary_eval_ineligible")
            elif not temp_ok:
                linkage_status = "INELIGIBLE_OUTCOME_BEFORE_PREDICTION"
                counts_paired = False
            elif fc.is_reused_estimate:
                linkage_status = "LINKED_REUSED_PRE_LISTING"
                counts_paired = False
                reasons.append("pre_listing_reused_from_close_not_independent_sample")
            elif fc.abstention_reasons or fc.eligibility_status not in ("forecast_generated", "historical_baseline_fallback") or not fc.primary_eval_eligible:
                linkage_status = "LINKED_ABSTENTION_OR_MISSED"
                counts_paired = False
                reasons.append(f"forecast_status:{fc.eligibility_status}")
            else:
                linkage_status = "LINKED_PRIMARY"
                counts_paired = True
                reasons.append("eligible_primary_paired")

            lid = str(uuid.uuid4())
            payload = {
                "link_id": lid,
                "prediction_id": fc.prediction_id,
                "experiment_id": fc.experiment_id,
                "canonical_ipo_id": event.canonical_ipo_id,
                "market_segment": fc.market_segment,
                "requested_stage": fc.requested_stage,
                "outcome_id": event.outcome_id,
                "linked_revision_seq": event.revision_seq,
                "forecast_checksum": fc.record_checksum,
                "outcome_checksum": event.record_checksum,
                "linkage_status": linkage_status,
                "temporal_eligible": temp_ok,
                "counts_toward_eval_denominator": counts_denom,
                "counts_toward_paired_eval": counts_paired,
                "reasons": tuple(reasons),
                "linked_at_utc": now_iso,
            }
            lcsum = FL._canon_checksum(_outcome_link_payload(payload))
            lnk = PredictionOutcomeLink(**payload, record_checksum=lcsum)
            lpjson = json.dumps(lnk.to_dict(), sort_keys=True, separators=(",", ":"), default=str)
            conn.execute(
                f"""
                INSERT INTO {OUTCOME_LINKS_TABLE} (
                    link_id, prediction_id, experiment_id, canonical_ipo_id, market_segment,
                    requested_stage, outcome_id, linked_revision_seq, forecast_checksum,
                    outcome_checksum, linkage_status, temporal_eligible,
                    counts_toward_eval_denominator, counts_toward_paired_eval, linked_at_utc,
                    payload_json, record_checksum
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    lnk.link_id, lnk.prediction_id, lnk.experiment_id, lnk.canonical_ipo_id,
                    lnk.market_segment, lnk.requested_stage, lnk.outcome_id, lnk.linked_revision_seq,
                    lnk.forecast_checksum, lnk.outcome_checksum, lnk.linkage_status,
                    int(lnk.temporal_eligible), int(lnk.counts_toward_eval_denominator),
                    int(lnk.counts_toward_paired_eval), lnk.linked_at_utc, lpjson, lnk.record_checksum,
                ),
            )
            _append_outcome_audit(
                conn,
                event_type="FORECAST_LINKED",
                canonical_ipo_id=event.canonical_ipo_id,
                prediction_id=fc.prediction_id,
                outcome_id=event.outcome_id,
                details={
                    "link_id": lid, "linkage_status": linkage_status,
                    "experiment_id": fc.experiment_id, "stage": fc.requested_stage,
                    "counts_toward_paired_eval": counts_paired,
                },
                now_iso=now_iso,
            )
            links.append(lnk)

        return tuple(links)

    @staticmethod
    def _read_latest_event_in_tx(conn: sqlite3.Connection, canonical_ipo_id: str) -> ListingOutcomeEvent | None:
        row = conn.execute(
            f"SELECT payload_json, record_checksum FROM {OUTCOME_EVENTS_TABLE} WHERE canonical_ipo_id = ? ORDER BY revision_seq DESC LIMIT 1",
            (canonical_ipo_id,),
        ).fetchone()
        if row is None:
            return None
        ev = verify_outcome_event_integrity(json.loads(str(row[0])))
        if not hmac.compare_digest(ev.record_checksum, str(row[1])):
            raise OutcomeIntegrityError(f"outcome:{ev.outcome_id}:column_checksum_mismatch")
        return ev

    # ---- Submission Adapters & Main Pipeline --------------------------------
    @staticmethod
    def _to_observations(
        items: Sequence[OutcomeQuote | OS.NormalizedOutcomeObservation],
        *,
        default_listing_date: date | str | None = None,
        default_issue_exchange: str = "",
        default_cid: str | None = None,
        default_ipo_id: str | None = None,
        default_name: str | None = None,
        default_seg: str | None = None,
        default_symbol: str = "",
        default_isin: str | None = None,
        default_open_date: date | str | None = None,
        default_close_date: date | str | None = None,
        default_observed_at: datetime | str | None = None,
    ) -> tuple[OS.NormalizedOutcomeObservation, ...]:
        out: list[OS.NormalizedOutcomeObservation] = []
        for q in items:
            if isinstance(q, OS.NormalizedOutcomeObservation):
                payload = q.to_dict()
                payload.pop("obs_fingerprint", None)
                payload["extra_quality_flags"] = payload.pop("quality_flags", ())
                out.append(OS.normalize_outcome_observation(**payload))
                continue
            out.append(
                OS.normalize_outcome_observation(
                    provider=q.source,
                    provider_record_id=q.provider_record_id,
                    canonical_ipo_id=q.canonical_ipo_id or default_cid,
                    ipo_id=q.ipo_id or default_ipo_id,
                    company_name=q.company_name or default_name,
                    market_segment=q.market_segment or default_seg,
                    exchange=q.px_exchange,
                    issue_exchange=q.issue_exchange or default_issue_exchange,
                    symbol=q.symbol or default_symbol,
                    isin=q.isin or default_isin,
                    open_date=default_open_date,
                    close_date=default_close_date,
                    listing_date=q.listing_date or default_listing_date,
                    final_issue_price=q.issue_price,
                    px_open=q.px_open,
                    px_high=q.px_high,
                    px_low=q.px_low,
                    px_close=q.px_close,
                    currency=q.currency,
                    price_unit=q.price_unit,
                    listing_state_signal=q.listing_state_signal,
                    source_published_utc=q.source_published_utc,
                    observed_at_utc=q.observed_at_utc or default_observed_at,
                    actual_outcome_available_utc=q.actual_outcome_available_utc,
                    timestamp_provenance=q.timestamp_provenance,
                    source_ref=q.source_ref,
                )
            )
        return tuple(out)

    def _reconcile_core(
        self,
        observations: Sequence[OS.NormalizedOutcomeObservation],
        *,
        known_issues: Sequence[IssueIdentityRef] = (),
        prediction_id: str | None = None,
        hint_canonical_ipo_id: str | None = None,
        supersedes_outcome_id: str | None = None,
        revision_reason: str | None = None,
        is_revision: bool = False,
        idempotency_key: str | None = None,
        allow_listing_date_reschedule: bool = False,
        allow_unverified_secondary_fallback: bool = False,
        now_utc: datetime | None = None,
        clock: Callable[[], datetime] | None = None,
        _conn: sqlite3.Connection | None = None,
    ) -> ReconciliationResult:
        clean_reason = str(revision_reason or "").strip() if is_revision else None
        if is_revision:
            if not supersedes_outcome_id or not str(supersedes_outcome_id).strip():
                raise OutcomeRevisionError("explicit revision requires supersedes_outcome_id")
            if not clean_reason or len(clean_reason) < 3:
                raise OutcomeRevisionError("explicit revision requires non-empty revision_reason (>= 3 chars)")

        def _tx(conn: sqlite3.Connection) -> ReconciliationResult:
            now_dt = _utc_now(clock=clock, now_utc=now_utc)
            now_iso = now_dt.isoformat()

            linked_fc: FL.ProspectiveForecastRecord | None = None
            eff_hint_cid = F.canonical_ipo_id(hint_canonical_ipo_id) if hint_canonical_ipo_id else None
            if prediction_id is not None:
                frow = conn.execute(
                    f"SELECT payload_json, record_checksum FROM {FL.FORECAST_TABLE} WHERE prediction_id = ?",
                    (str(prediction_id),),
                ).fetchone()
                if frow is None:
                    raise OutcomeLinkageError(f"prediction_id {prediction_id!r} not found")
                try:
                    linked_fc = FL.verify_prospective_record_integrity(json.loads(str(frow[0])))
                    if not hmac.compare_digest(linked_fc.record_checksum, str(frow[1])):
                        raise OutcomeIntegrityError("column checksum mismatch")
                except Exception as exc:
                    q_rec, q_cr = self._insert_quarantine_in_tx(
                        conn,
                        canonical_ipo_id=eff_hint_cid,
                        prediction_id=str(prediction_id),
                        experiment_id=None,
                        market_segment=None,
                        requested_stage=None,
                        quarantine_code="CORRUPT_FORECAST_RECORD",
                        quarantine_status=LA.STATUS_DISPUTED,
                        quarantine_reason=f"corrupt_forecast_record:{type(exc).__name__}",
                        existing_outcome_id=None,
                        listing_date=None,
                        selected_exchange=None,
                        issue_price=None,
                        px_open=None,
                        candidate_open_gain_pct=None,
                        observation_ids=(),
                        candidate_details={"error": redact_diagnostic(str(exc))},
                        now_iso=now_iso,
                    )
                    return ReconciliationResult(
                        status="quarantined",
                        created=q_cr,
                        canonical_ipo_id=eff_hint_cid,
                        reconciliation_state=None,
                        quarantine=q_rec,
                        reasons=(q_rec.quarantine_reason,),
                    )
                if eff_hint_cid is None:
                    eff_hint_cid = linked_fc.canonical_ipo_id

            known_list = self._collect_known_issues_in_tx(conn, extra_known=known_issues)
            id_res = resolve_outcome_identity(observations, known_list, hint_canonical_ipo_id=eff_hint_cid)
            obs_ids, dup_sup = self._record_raw_observations_in_tx(
                conn, observations, canonical_ipo_id=id_res.canonical_ipo_id, now_iso=now_iso,
            )

            if not id_res.resolved or id_res.ref is None:
                if is_revision:
                    raise OutcomeRevisionError(f"cannot revise unresolved outcome: {id_res.quarantine_reason}")
                q_rec, q_cr = self._insert_quarantine_in_tx(
                    conn,
                    canonical_ipo_id=id_res.canonical_ipo_id,
                    prediction_id=linked_fc.prediction_id if linked_fc else prediction_id,
                    experiment_id=linked_fc.experiment_id if linked_fc else None,
                    market_segment=linked_fc.market_segment if linked_fc else None,
                    requested_stage=linked_fc.requested_stage if linked_fc else None,
                    quarantine_code=str(id_res.quarantine_code or "UNKNOWN_IPO_IDENTITY"),
                    quarantine_status=LA.STATUS_DISPUTED,
                    quarantine_reason=str(id_res.quarantine_reason or "identity_resolution_failed"),
                    existing_outcome_id=None,
                    listing_date=next((o.listing_date for o in observations if o.listing_date), None),
                    selected_exchange=None,
                    issue_price=None,
                    px_open=None,
                    candidate_open_gain_pct=None,
                    observation_ids=obs_ids,
                    candidate_details={**(id_res.details or {}), "quotes": [o.to_dict() for o in observations]},
                    now_iso=now_iso,
                )
                return ReconciliationResult(
                    status="quarantined",
                    created=q_cr,
                    canonical_ipo_id=id_res.canonical_ipo_id,
                    reconciliation_state=None,
                    quarantine=q_rec,
                    observation_ids=obs_ids,
                    duplicates_suppressed=dup_sup,
                    reasons=(q_rec.quarantine_reason,),
                )

            ref = id_res.ref
            self._ensure_registered_in_tx(conn, ref, now_iso=now_iso)
            latest = self._read_latest_event_in_tx(conn, ref.canonical_ipo_id)

            if is_revision:
                if latest is None:
                    raise OutcomeRevisionError(f"no existing verified outcome event to revise for {ref.canonical_ipo_id!r}")
                # Check revision idempotency replay before rejecting supersedes mismatch
                if idempotency_key:
                    prev_by_idem = conn.execute(
                        f"SELECT payload_json, record_checksum FROM {OUTCOME_EVENTS_TABLE} WHERE canonical_ipo_id = ? AND idempotency_key = ?",
                        (ref.canonical_ipo_id, str(idempotency_key).strip()),
                    ).fetchone()
                    if prev_by_idem is not None:
                        ev_prev = verify_outcome_event_integrity(json.loads(str(prev_by_idem[0])))
                        if not hmac.compare_digest(ev_prev.record_checksum, str(prev_by_idem[1])):
                            raise OutcomeIntegrityError("column checksum mismatch")
                        if ev_prev.supersedes_outcome_id == supersedes_outcome_id:
                            val_chk = validate_outcome_observations(
                                ref,
                                observations,
                                allow_listing_date_reschedule=allow_listing_date_reschedule,
                                allow_unverified_secondary_fallback=allow_unverified_secondary_fallback,
                            )
                            if val_chk.accepted and val_chk.content_hash == ev_prev.content_hash:
                                cur_st = self._latest_state_in_tx(conn, ref.canonical_ipo_id)
                                return ReconciliationResult(
                                    status="idempotent",
                                    created=False,
                                    canonical_ipo_id=ref.canonical_ipo_id,
                                    reconciliation_state=cur_st.state if cur_st else None,
                                    event=ev_prev,
                                    observation_ids=obs_ids,
                                    duplicates_suppressed=dup_sup,
                                    reasons=("idempotent_revision_replay",),
                                )
                if now_dt < cutoffs.normalize_utc(latest.committed_at_utc):
                    raise OutcomeRevisionError("revision cannot be committed before the event it supersedes")
                if latest.outcome_id != supersedes_outcome_id:
                    # Reject stale/out-of-order/cross-IPO/cyclical revision explicitly
                    raise OutcomeRevisionError(
                        f"UNVERIFIED_REVISION: supersedes_outcome_id {supersedes_outcome_id!r} != current authoritative {latest.outcome_id!r}"
                    )

            val_t0 = _utc_now(clock=clock, now_utc=now_utc).isoformat()
            validated = validate_outcome_observations(
                ref,
                observations,
                allow_listing_date_reschedule=allow_listing_date_reschedule,
                allow_unverified_secondary_fallback=allow_unverified_secondary_fallback,
            )

            if validated.accepted and any(
                cutoffs.normalize_utc(value) > now_dt
                for value in (validated.outcome_available_utc, validated.observed_at_utc, validated.provider_published_utc)
                if value is not None
            ):
                validated = _ValidatedOutcome(
                    accepted=False, quarantine_code="UNKNOWN_TIMESTAMP_PROVENANCE",
                    quarantine_status=LA.STATUS_DISPUTED,
                    quarantine_reason="outcome_evidence_after_reconciliation_time",
                    candidate_details={"quotes": [o.to_dict() for o in observations]},
                )

            # Non-price lifecycle states (cancelled, suspended, rescheduled, awaiting_price_discovery, unavailable)
            if not validated.accepted and validated.state_signal != "observed":
                st_map = {
                    "cancelled": "LISTING_CANCELLED",
                    "suspended": "LISTING_SUSPENDED",
                    "rescheduled": "LISTING_RESCHEDULED",
                    "awaiting_price_discovery": "AWAITING_PRICE_DISCOVERY",
                    "unavailable": "OUTCOME_UNAVAILABLE",
                }
                tgt_state = st_map[validated.state_signal]
                se = self._append_state_in_tx(
                    conn,
                    canonical_ipo_id=ref.canonical_ipo_id,
                    target_state=tgt_state,
                    reason=str(validated.quarantine_reason or tgt_state.lower()),
                    effective_date=validated.listing_date,
                    details={"observation_ids": list(obs_ids)},
                    now_iso=now_iso,
                )
                return ReconciliationResult(
                    status="state_updated",
                    created=True,
                    canonical_ipo_id=ref.canonical_ipo_id,
                    reconciliation_state=se.state,
                    observation_ids=obs_ids,
                    duplicates_suppressed=dup_sup,
                    reasons=(se.reason,),
                )

            if not validated.accepted:
                self._append_state_in_tx(
                    conn,
                    canonical_ipo_id=ref.canonical_ipo_id,
                    target_state="OUTCOME_QUARANTINED",
                    reason=str(validated.quarantine_reason or "validation_failed"),
                    effective_date=validated.listing_date,
                    details={"quarantine_code": validated.quarantine_code},
                    now_iso=now_iso,
                )
                q_rec, q_cr = self._insert_quarantine_in_tx(
                    conn,
                    canonical_ipo_id=ref.canonical_ipo_id,
                    prediction_id=linked_fc.prediction_id if linked_fc else prediction_id,
                    experiment_id=linked_fc.experiment_id if linked_fc else None,
                    market_segment=ref.market_segment,
                    requested_stage=linked_fc.requested_stage if linked_fc else None,
                    quarantine_code=str(validated.quarantine_code or "DUPLICATE_CONFLICT"),
                    quarantine_status=str(validated.quarantine_status or LA.STATUS_DISPUTED),
                    quarantine_reason=str(validated.quarantine_reason or "validation_failed"),
                    existing_outcome_id=latest.outcome_id if latest else None,
                    listing_date=validated.listing_date,
                    selected_exchange=validated.selected_exchange,
                    issue_price=validated.issue_price,
                    px_open=validated.px_open,
                    candidate_open_gain_pct=validated.open_gain_pct,
                    observation_ids=obs_ids,
                    candidate_details=validated.candidate_details or {},
                    now_iso=now_iso,
                )
                return ReconciliationResult(
                    status="quarantined",
                    created=q_cr,
                    canonical_ipo_id=ref.canonical_ipo_id,
                    reconciliation_state="OUTCOME_QUARANTINED",
                    event=latest,
                    quarantine=q_rec,
                    observation_ids=obs_ids,
                    duplicates_suppressed=dup_sup,
                    reasons=(q_rec.quarantine_reason,),
                )

            eff_idem = str(idempotency_key).strip() if idempotency_key else validated.content_hash

            if not is_revision:
                by_idem_row = conn.execute(
                    f"SELECT payload_json, record_checksum FROM {OUTCOME_EVENTS_TABLE} WHERE canonical_ipo_id = ? AND idempotency_key = ?",
                    (ref.canonical_ipo_id, eff_idem),
                ).fetchone()
                if by_idem_row is not None:
                    by_idem = verify_outcome_event_integrity(json.loads(str(by_idem_row[0])))
                    if not hmac.compare_digest(by_idem.record_checksum, str(by_idem_row[1])):
                        raise OutcomeIntegrityError("column checksum mismatch")
                    if by_idem.content_hash == validated.content_hash:
                        lnks = self._link_event_to_forecasts_in_tx(
                            conn, event=by_idem, obs_ids=obs_ids, now_iso=now_iso,
                        )
                        cur_st = self._latest_state_in_tx(conn, ref.canonical_ipo_id)
                        return ReconciliationResult(
                            status="idempotent",
                            created=False,
                            canonical_ipo_id=ref.canonical_ipo_id,
                            reconciliation_state=cur_st.state if cur_st else "OUTCOME_VERIFIED",
                            event=by_idem,
                            links=lnks,
                            observation_ids=obs_ids,
                            duplicates_suppressed=dup_sup,
                            reasons=("idempotent_key_match",),
                        )
                    q_rec, q_cr = self._insert_quarantine_in_tx(
                        conn,
                        canonical_ipo_id=ref.canonical_ipo_id,
                        prediction_id=linked_fc.prediction_id if linked_fc else None,
                        experiment_id=linked_fc.experiment_id if linked_fc else None,
                        market_segment=ref.market_segment,
                        requested_stage=linked_fc.requested_stage if linked_fc else None,
                        quarantine_code="DUPLICATE_CONFLICT",
                        quarantine_status=LA.STATUS_DISPUTED,
                        quarantine_reason="idempotency_key_payload_conflict",
                        existing_outcome_id=by_idem.outcome_id,
                        listing_date=validated.listing_date,
                        selected_exchange=validated.selected_exchange,
                        issue_price=validated.issue_price,
                        px_open=validated.px_open,
                        candidate_open_gain_pct=validated.open_gain_pct,
                        observation_ids=obs_ids,
                        candidate_details={
                            "existing_content_hash": by_idem.content_hash,
                            "candidate_content_hash": validated.content_hash,
                        },
                        now_iso=now_iso,
                    )
                    return ReconciliationResult(
                        status="quarantined",
                        created=q_cr,
                        canonical_ipo_id=ref.canonical_ipo_id,
                        reconciliation_state="OUTCOME_QUARANTINED",
                        event=latest,
                        quarantine=q_rec,
                        observation_ids=obs_ids,
                        duplicates_suppressed=dup_sup,
                        reasons=(q_rec.quarantine_reason,),
                    )

                if latest is not None:
                    if latest.content_hash == validated.content_hash:
                        lnks = self._link_event_to_forecasts_in_tx(
                            conn, event=latest, obs_ids=obs_ids, now_iso=now_iso,
                        )
                        cur_st = self._latest_state_in_tx(conn, ref.canonical_ipo_id)
                        return ReconciliationResult(
                            status="idempotent",
                            created=False,
                            canonical_ipo_id=ref.canonical_ipo_id,
                            reconciliation_state=cur_st.state if cur_st else "OUTCOME_VERIFIED",
                            event=latest,
                            links=lnks,
                            observation_ids=obs_ids,
                            duplicates_suppressed=dup_sup,
                            reasons=("idempotent_content_match",),
                        )
                    self._append_state_in_tx(
                        conn,
                        canonical_ipo_id=ref.canonical_ipo_id,
                        target_state="OUTCOME_QUARANTINED",
                        reason="conflicting_submission_for_existing_outcome",
                        effective_date=validated.listing_date,
                        details={"existing_outcome_id": latest.outcome_id},
                        now_iso=now_iso,
                    )
                    q_rec, q_cr = self._insert_quarantine_in_tx(
                        conn,
                        canonical_ipo_id=ref.canonical_ipo_id,
                        prediction_id=linked_fc.prediction_id if linked_fc else None,
                        experiment_id=linked_fc.experiment_id if linked_fc else None,
                        market_segment=ref.market_segment,
                        requested_stage=linked_fc.requested_stage if linked_fc else None,
                        quarantine_code="DUPLICATE_CONFLICT",
                        quarantine_status=LA.STATUS_DISPUTED,
                        quarantine_reason="existing_outcome_conflict",
                        existing_outcome_id=latest.outcome_id,
                        listing_date=validated.listing_date,
                        selected_exchange=validated.selected_exchange,
                        issue_price=validated.issue_price,
                        px_open=validated.px_open,
                        candidate_open_gain_pct=validated.open_gain_pct,
                        observation_ids=obs_ids,
                        candidate_details={
                            "existing_outcome_id": latest.outcome_id,
                            "existing_px_open": latest.px_open,
                            "candidate_px_open": validated.px_open,
                        },
                        now_iso=now_iso,
                    )
                    return ReconciliationResult(
                        status="quarantined",
                        created=q_cr,
                        canonical_ipo_id=ref.canonical_ipo_id,
                        reconciliation_state="OUTCOME_QUARANTINED",
                        event=latest,
                        quarantine=q_rec,
                        observation_ids=obs_ids,
                        duplicates_suppressed=dup_sup,
                        reasons=(q_rec.quarantine_reason,),
                    )
            else:
                assert latest is not None
                if latest.content_hash == validated.content_hash:
                    return ReconciliationResult(
                        status="idempotent",
                        created=False,
                        canonical_ipo_id=ref.canonical_ipo_id,
                        reconciliation_state=(self._latest_state_in_tx(conn, ref.canonical_ipo_id) or OutcomeStateEvent("", "", 0, "OUTCOME_VERIFIED", None, "", None, "", {}, "")).state,
                        event=latest,
                        observation_ids=obs_ids,
                        duplicates_suppressed=dup_sup,
                        reasons=("idempotent_no_op_revision",),
                    )
                if idempotency_key:
                    by_idem_row = conn.execute(
                        f"SELECT payload_json, record_checksum FROM {OUTCOME_EVENTS_TABLE} WHERE canonical_ipo_id = ? AND idempotency_key = ?",
                        (ref.canonical_ipo_id, eff_idem),
                    ).fetchone()
                    if by_idem_row is not None:
                        raise OutcomeRevisionError(
                            f"idempotency_key {eff_idem!r} already committed for a different outcome on {ref.canonical_ipo_id!r}"
                        )

            assert validated.listing_date is not None
            assert validated.scheduled_listing_utc is not None
            assert validated.outcome_available_utc is not None
            assert validated.issue_price is not None
            assert validated.px_open is not None
            assert validated.open_gain_pct is not None
            assert validated.label_status is not None
            assert validated.label_reason is not None

            commit_iso = _utc_now(clock=clock, now_utc=now_utc).isoformat()
            rev_seq = (latest.revision_seq + 1) if (is_revision and latest is not None) else 1
            ev_kind = "revision" if is_revision else "initial"
            oid = str(uuid.uuid4())
            payload = {
                "outcome_id": oid,
                "canonical_ipo_id": ref.canonical_ipo_id,
                "ipo_id": ref.ipo_id,
                "company_name": ref.company_name,
                "market_segment": ref.market_segment,
                "selected_exchange": validated.selected_exchange,
                "issue_exchange": validated.issue_exchange or ref.issue_exchange,
                "symbol": ref.symbol,
                "isin": ref.isin,
                "revision_seq": rev_seq,
                "supersedes_outcome_id": supersedes_outcome_id if is_revision else None,
                "event_kind": ev_kind,
                "revision_reason": clean_reason,
                "idempotency_key": eff_idem,
                "content_hash": validated.content_hash,
                "listing_date": validated.listing_date,
                "scheduled_listing_utc": validated.scheduled_listing_utc,
                "outcome_available_utc": validated.outcome_available_utc,
                "provider_published_utc": validated.provider_published_utc,
                "first_observed_utc": validated.first_observed_utc,
                "observed_at_utc": validated.observed_at_utc,
                "ingested_at_utc": now_iso,
                "validated_at_utc": val_t0,
                "committed_at_utc": commit_iso,
                "timestamp_provenance": validated.timestamp_provenance,
                "primary_eval_eligible": validated.primary_eval_eligible,
                "secondary_exchange_excluded": validated.secondary_exchange_excluded,
                "secondary_observations": list(validated.secondary_observations),
                "issue_price": float(validated.issue_price),
                "px_open": float(validated.px_open),
                "px_high": validated.px_high,
                "px_low": validated.px_low,
                "px_close": validated.px_close,
                "currency": validated.currency,
                "open_gain_pct": float(validated.open_gain_pct),
                "positive_listing": bool(validated.open_gain_pct > 0.0),
                "is_verified_flat": validated.is_verified_flat,
                "label_status": validated.label_status,
                "label_reason": validated.label_reason,
                "calculation_policy_version": CALCULATION_POLICY_VERSION,
                "sources": list(validated.sources),
                "observation_ids": list(obs_ids),
            }
            csum = FL._canon_checksum(_outcome_event_payload(payload))
            ev = ListingOutcomeEvent(
                **{
                    **payload,
                    "secondary_observations": tuple(dict(x) for x in payload["secondary_observations"]),
                    "sources": tuple(payload["sources"]),
                    "observation_ids": tuple(payload["observation_ids"]),
                    "record_checksum": csum,
                }
            )
            pjson = json.dumps(ev.to_dict(), sort_keys=True, separators=(",", ":"), default=str)
            conn.execute(
                f"""
                INSERT INTO {OUTCOME_EVENTS_TABLE} (
                    outcome_id, canonical_ipo_id, ipo_id, company_name, market_segment,
                    selected_exchange, issue_exchange, symbol, isin, revision_seq,
                    supersedes_outcome_id, event_kind, revision_reason, idempotency_key, content_hash,
                    listing_date, scheduled_listing_utc, outcome_available_utc, provider_published_utc,
                    first_observed_utc, observed_at_utc, ingested_at_utc, validated_at_utc, committed_at_utc,
                    timestamp_provenance, primary_eval_eligible, secondary_exchange_excluded,
                    issue_price, px_open, px_high, px_low, px_close, currency, open_gain_pct,
                    positive_listing, is_verified_flat, label_status, label_reason,
                    calculation_policy_version, sources_json, observation_ids_json, payload_json, record_checksum
                ) VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                )
                """,
                (
                    ev.outcome_id, ev.canonical_ipo_id, ev.ipo_id, ev.company_name, ev.market_segment,
                    ev.selected_exchange, ev.issue_exchange, ev.symbol, ev.isin, ev.revision_seq,
                    ev.supersedes_outcome_id, ev.event_kind, ev.revision_reason, ev.idempotency_key,
                    ev.content_hash, ev.listing_date, ev.scheduled_listing_utc, ev.outcome_available_utc,
                    ev.provider_published_utc, ev.first_observed_utc, ev.observed_at_utc,
                    ev.ingested_at_utc, ev.validated_at_utc, ev.committed_at_utc, ev.timestamp_provenance,
                    int(ev.primary_eval_eligible), ev.secondary_exchange_excluded, ev.issue_price,
                    ev.px_open, ev.px_high, ev.px_low, ev.px_close, ev.currency, ev.open_gain_pct,
                    int(ev.positive_listing), int(ev.is_verified_flat), ev.label_status, ev.label_reason,
                    ev.calculation_policy_version,
                    json.dumps(list(ev.sources)),
                    json.dumps(list(ev.observation_ids)),
                    pjson, ev.record_checksum,
                ),
            )
            _append_outcome_audit(
                conn,
                event_type=("OUTCOME_REVISED" if is_revision else "OUTCOME_VERIFIED"),
                canonical_ipo_id=ev.canonical_ipo_id,
                outcome_id=ev.outcome_id,
                details={
                    "revision_seq": ev.revision_seq,
                    "supersedes_outcome_id": ev.supersedes_outcome_id,
                    "revision_reason": ev.revision_reason,
                    "selected_exchange": ev.selected_exchange,
                    "label_status": ev.label_status,
                },
                now_iso=commit_iso,
            )

            next_st = "OUTCOME_REVISED" if is_revision else "OUTCOME_VERIFIED"
            self._append_state_in_tx(
                conn,
                canonical_ipo_id=ev.canonical_ipo_id,
                target_state=next_st,
                reason=ev.revision_reason or ev.label_reason,
                effective_date=ev.listing_date,
                details={"outcome_id": ev.outcome_id},
                now_iso=commit_iso,
            )
            links = self._link_event_to_forecasts_in_tx(
                conn, event=ev, obs_ids=obs_ids, now_iso=commit_iso,
            )
            final_state = next_st
            if links:
                self._append_state_in_tx(
                    conn,
                    canonical_ipo_id=ev.canonical_ipo_id,
                    target_state="FORECAST_LINKED",
                    reason=f"linked_{len(links)}_forecasts",
                    effective_date=ev.listing_date,
                    details={"outcome_id": ev.outcome_id, "linked_count": len(links)},
                    now_iso=commit_iso,
                )
                final_state = "FORECAST_LINKED"

            return ReconciliationResult(
                status=("revised" if is_revision else "accepted"),
                created=True,
                canonical_ipo_id=ev.canonical_ipo_id,
                reconciliation_state=final_state,
                event=ev,
                links=links,
                observation_ids=obs_ids,
                duplicates_suppressed=dup_sup,
                reasons=(ev.label_reason,),
            )

        return _tx(_conn) if _conn is not None else self._run_tx(_tx)

    def reconcile_observations(
        self,
        observations: Sequence[OS.NormalizedOutcomeObservation | OutcomeQuote],
        *,
        known_issues: Sequence[IssueIdentityRef] = (),
        hint_canonical_ipo_id: str | None = None,
        allow_listing_date_reschedule: bool = False,
        allow_unverified_secondary_fallback: bool = False,
        idempotency_key: str | None = None,
        now_utc: datetime | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> ReconciliationResult:
        obs_tuple = self._to_observations(observations, default_cid=hint_canonical_ipo_id)
        return self._reconcile_core(
            obs_tuple,
            known_issues=known_issues,
            hint_canonical_ipo_id=hint_canonical_ipo_id,
            allow_listing_date_reschedule=allow_listing_date_reschedule,
            allow_unverified_secondary_fallback=allow_unverified_secondary_fallback,
            idempotency_key=idempotency_key,
            now_utc=now_utc,
            clock=clock,
        )

    def reconcile_outcome(
        self,
        submission: OutcomeSubmission | None = None,
        *,
        prediction_id: str | None = None,
        quotes: Sequence[OutcomeQuote | OS.NormalizedOutcomeObservation] | None = None,
        listing_date: date | str | None = None,
        issue_price: float | None = None,
        px_open: float | None = None,
        px_high: float | None = None,
        px_low: float | None = None,
        px_close: float | None = None,
        px_exchange: str = "",
        issue_exchange: str = "",
        source: str = "synthetic",
        canonical_ipo_id: str | None = None,
        ipo_id: str | None = None,
        company_name: str | None = None,
        market_segment: str | None = None,
        symbol: str = "",
        isin: str | None = None,
        open_date: date | str | None = None,
        close_date: date | str | None = None,
        observed_at_utc: datetime | str | None = None,
        idempotency_key: str | None = None,
        allow_listing_date_reschedule: bool = False,
        allow_unverified_secondary_fallback: bool = False,
        known_issues: Sequence[IssueIdentityRef] = (),
        reconciled_at_utc: datetime | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> ReconciliationResult:
        if submission is not None:
            q_src = submission.quotes
            eff_pid = submission.prediction_id
            eff_cid = submission.canonical_ipo_id
            eff_ld = submission.listing_date
            eff_ie = submission.issue_exchange
            eff_nm = submission.company_name
            eff_seg = submission.market_segment
            eff_sym = submission.symbol
            eff_isin = submission.isin
            eff_od = submission.open_date
            eff_cd = submission.close_date
            eff_obs = submission.observed_at_utc
            eff_idem = submission.idempotency_key
            eff_resch = submission.allow_listing_date_reschedule
            eff_sec = submission.allow_unverified_secondary_fallback
            eff_ipo_id = submission.ipo_id
        else:
            eff_pid = prediction_id
            eff_cid = canonical_ipo_id
            eff_ld = listing_date
            eff_ie = issue_exchange
            eff_nm = company_name
            eff_seg = market_segment
            eff_sym = symbol
            eff_isin = isin
            eff_od = open_date
            eff_cd = close_date
            eff_obs = observed_at_utc
            eff_idem = idempotency_key
            eff_resch = allow_listing_date_reschedule
            eff_sec = allow_unverified_secondary_fallback
            eff_ipo_id = ipo_id
            q_src = tuple(quotes) if quotes is not None else (
                OutcomeQuote(
                    source=source,
                    issue_price=issue_price,
                    px_open=px_open,
                    px_high=px_high,
                    px_low=px_low,
                    px_close=px_close,
                    px_exchange=px_exchange,
                    issue_exchange=issue_exchange,
                    symbol=symbol,
                    isin=isin,
                    listing_date=listing_date,
                    observed_at_utc=observed_at_utc,
                    canonical_ipo_id=canonical_ipo_id,
                    ipo_id=ipo_id,
                    company_name=company_name,
                    market_segment=market_segment,
                ),
            )
        obs_tuple = self._to_observations(
            q_src,
            default_listing_date=eff_ld,
            default_issue_exchange=eff_ie,
            default_cid=eff_cid,
            default_ipo_id=eff_ipo_id,
            default_name=eff_nm,
            default_seg=eff_seg,
            default_symbol=eff_sym,
            default_isin=eff_isin,
            default_open_date=eff_od,
            default_close_date=eff_cd,
            default_observed_at=eff_obs,
        )
        return self._reconcile_core(
            obs_tuple,
            known_issues=known_issues,
            prediction_id=eff_pid,
            hint_canonical_ipo_id=eff_cid,
            idempotency_key=eff_idem,
            allow_listing_date_reschedule=eff_resch,
            allow_unverified_secondary_fallback=eff_sec,
            now_utc=reconciled_at_utc,
            clock=clock,
        )

    def revise_outcome(
        self,
        observations: Sequence[OS.NormalizedOutcomeObservation | OutcomeQuote],
        *,
        canonical_ipo_id: str,
        supersedes_outcome_id: str,
        revision_reason: str,
        allow_listing_date_reschedule: bool = False,
        allow_unverified_secondary_fallback: bool = False,
        idempotency_key: str | None = None,
        now_utc: datetime | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> ReconciliationResult:
        obs_tuple = self._to_observations(observations, default_cid=canonical_ipo_id)
        return self._reconcile_core(
            obs_tuple,
            hint_canonical_ipo_id=canonical_ipo_id,
            supersedes_outcome_id=supersedes_outcome_id,
            revision_reason=revision_reason,
            is_revision=True,
            idempotency_key=idempotency_key,
            allow_listing_date_reschedule=allow_listing_date_reschedule,
            allow_unverified_secondary_fallback=allow_unverified_secondary_fallback,
            now_utc=now_utc,
            clock=clock,
        )

    def resolve_quarantine(
        self,
        quarantine_id: str,
        *,
        decision: str,
        reviewer: str,
        resolution_reason: str,
        corrected_observations: Sequence[OS.NormalizedOutcomeObservation | OutcomeQuote] = (),
        evidence_refs: Sequence[str] = (),
        allow_listing_date_reschedule: bool = False,
        now_utc: datetime | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> QuarantineResolutionRecord:
        dec = str(decision or "").strip().upper()
        if dec not in ("APPROVE", "REJECT", "SUPERSEDE"):
            raise OutcomeError(f"invalid quarantine resolution decision {decision!r}; expected APPROVE|REJECT|SUPERSEDE")
        if not str(reviewer or "").strip():
            raise OutcomeError("manual quarantine resolution requires reviewer identity")
        if not str(resolution_reason or "").strip() or len(str(resolution_reason).strip()) < 3:
            raise OutcomeError("manual quarantine resolution requires descriptive resolution_reason")

        def _tx(conn: sqlite3.Connection) -> tuple[QuarantinedOutcomeRecord, str]:
            qrow = conn.execute(
                f"SELECT payload_json, record_checksum FROM {OUTCOME_QUARANTINE_TABLE} WHERE quarantine_id = ?",
                (str(quarantine_id),),
            ).fetchone()
            if qrow is None:
                raise OutcomeError(f"quarantine_id {quarantine_id!r} not found")
            qrec = verify_quarantine_record_integrity(json.loads(str(qrow[0])))
            if not hmac.compare_digest(qrec.record_checksum, str(qrow[1])):
                raise OutcomeIntegrityError(f"quarantine:{quarantine_id}:column_checksum_mismatch")
            prev_res = conn.execute(
                f"SELECT 1 FROM {OUTCOME_QUARANTINE_RES_TABLE} WHERE quarantine_id = ?",
                (str(quarantine_id),),
            ).fetchone()
            if prev_res is not None:
                raise OutcomeError(f"quarantine_id {quarantine_id!r} already manually resolved")
            return qrec, _utc_now(clock=clock, now_utc=now_utc).isoformat()

        def _atomic(conn: sqlite3.Connection) -> QuarantineResolutionRecord:
            qrec, ts_iso = _tx(conn)

            resulting_oid: str | None = None
            if dec in ("APPROVE", "SUPERSEDE") and corrected_observations:
                latest = self._read_latest_event_in_tx(conn, qrec.canonical_ipo_id) if qrec.canonical_ipo_id else None
                if latest is not None:
                    r = self._reconcile_core(
                        self._to_observations(corrected_observations, default_cid=latest.canonical_ipo_id),
                        hint_canonical_ipo_id=latest.canonical_ipo_id,
                        supersedes_outcome_id=latest.outcome_id,
                        revision_reason=resolution_reason,
                        is_revision=True,
                        allow_listing_date_reschedule=allow_listing_date_reschedule,
                        now_utc=now_utc, clock=clock, _conn=conn,
                    )
                else:
                    r = self._reconcile_core(
                        self._to_observations(corrected_observations, default_cid=qrec.canonical_ipo_id),
                        hint_canonical_ipo_id=qrec.canonical_ipo_id,
                        allow_listing_date_reschedule=allow_listing_date_reschedule,
                        now_utc=now_utc, clock=clock, _conn=conn,
                    )
                if r.status not in ("accepted", "revised", "idempotent") or r.event is None:
                    raise OutcomeError(f"quarantine resolution failed validation: {r.reasons}")
                resulting_oid = r.event.outcome_id
            elif dec in ("APPROVE", "SUPERSEDE") and not corrected_observations:
                raise OutcomeError(f"{dec} requires verifiable corrected_observations (never auto-approve ambiguous data)")

            def _tx_res(conn: sqlite3.Connection) -> QuarantineResolutionRecord:
                rid = str(uuid.uuid4())
                payload = {
                    "resolution_id": rid,
                    "quarantine_id": str(quarantine_id),
                    "decision": dec,
                    "reviewer": str(reviewer).strip(),
                    "resolution_reason": str(resolution_reason).strip(),
                    "resulting_outcome_id": resulting_oid,
                    "evidence_refs": [str(e) for e in evidence_refs],
                    "reviewed_at_utc": ts_iso,
                }
                csum = FL._canon_checksum(_quarantine_res_payload(payload))
                res_rec = QuarantineResolutionRecord(**{**payload, "evidence_refs": tuple(payload["evidence_refs"]), "record_checksum": csum})
                pjson = json.dumps(res_rec.to_dict(), sort_keys=True, separators=(",", ":"), default=str)
                conn.execute(
                    f"""
                    INSERT INTO {OUTCOME_QUARANTINE_RES_TABLE} (
                        resolution_id, quarantine_id, decision, reviewer, resolution_reason,
                        resulting_outcome_id, reviewed_at_utc, payload_json, record_checksum
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        res_rec.resolution_id, res_rec.quarantine_id, res_rec.decision,
                        res_rec.reviewer, res_rec.resolution_reason, res_rec.resulting_outcome_id,
                        res_rec.reviewed_at_utc, pjson, res_rec.record_checksum,
                    ),
                )
                _append_outcome_audit(
                    conn,
                    event_type="QUARANTINE_RESOLVED",
                    canonical_ipo_id=qrec.canonical_ipo_id,
                    outcome_id=resulting_oid,
                    details={"quarantine_id": quarantine_id, "decision": dec, "reviewer": res_rec.reviewer},
                    now_iso=ts_iso,
                )
                return res_rec

            return _tx_res(conn)

        return self._run_tx(_atomic)

    # ---- Time-Travel & Point-in-Time Query API -----------------------------
    @staticmethod
    def _query_outcome_on_conn(
        conn: sqlite3.Connection,
        canonical_ipo_id: str,
        *,
        resolution_mode: str = "latest",
        as_of_utc: datetime | str | None = None,
    ) -> ListingOutcomeEvent | None:
        if resolution_mode not in ("latest", "as_originally_observed"):
            raise ValueError(f"unsupported resolution_mode {resolution_mode!r}")
        cid = F.canonical_ipo_id(canonical_ipo_id) or str(canonical_ipo_id)
        as_of_dt = cutoffs.normalize_utc(as_of_utc) if as_of_utc is not None else None
        order = "ASC" if resolution_mode == "as_originally_observed" else "DESC"
        rows = conn.execute(
            f"SELECT payload_json, record_checksum FROM {OUTCOME_EVENTS_TABLE} WHERE canonical_ipo_id = ? ORDER BY revision_seq {order}",
            (cid,),
        ).fetchall()
        for pj, csum in rows:
            ev = verify_outcome_event_integrity(json.loads(str(pj)))
            if not hmac.compare_digest(ev.record_checksum, str(csum)):
                raise OutcomeIntegrityError(f"outcome:{ev.outcome_id}:column_checksum_mismatch")
            if as_of_dt is not None and cutoffs.normalize_utc(ev.committed_at_utc) > as_of_dt:
                continue
            if resolution_mode == "as_originally_observed" and ev.revision_seq != 1:
                continue
            return ev
        return None

    def get_outcome(
        self,
        canonical_ipo_id: str,
        *,
        resolution_mode: str = "latest",
        as_of_utc: datetime | str | None = None,
    ) -> ListingOutcomeEvent | None:
        with closing(FL._connect(self.db_path, apply_migrations=True)) as conn:
            _ensure_outcome_tables(conn)
            return self._query_outcome_on_conn(
                conn, canonical_ipo_id, resolution_mode=resolution_mode, as_of_utc=as_of_utc,
            )

    @staticmethod
    def _query_event_on_conn(conn: sqlite3.Connection, outcome_id: str) -> ListingOutcomeEvent | None:
        row = conn.execute(
            f"SELECT payload_json, record_checksum FROM {OUTCOME_EVENTS_TABLE} WHERE outcome_id = ?",
            (str(outcome_id),),
        ).fetchone()
        if row is None:
            return None
        ev = verify_outcome_event_integrity(json.loads(str(row[0])))
        if not hmac.compare_digest(ev.record_checksum, str(row[1])):
            raise OutcomeIntegrityError(f"outcome:{ev.outcome_id}:column_checksum_mismatch")
        return ev

    @staticmethod
    def _query_quarantine_by_id_on_conn(conn: sqlite3.Connection, quarantine_id: str) -> QuarantinedOutcomeRecord | None:
        row = conn.execute(
            f"SELECT payload_json, record_checksum FROM {OUTCOME_QUARANTINE_TABLE} WHERE quarantine_id = ?",
            (str(quarantine_id),),
        ).fetchone()
        if row is None:
            return None
        qr = verify_quarantine_record_integrity(json.loads(str(row[0])))
        if not hmac.compare_digest(qr.record_checksum, str(row[1])):
            raise OutcomeIntegrityError(f"quarantine:{quarantine_id}:column_checksum_mismatch")
        return qr

    def get_event(self, outcome_id: str) -> ListingOutcomeEvent | None:
        with closing(FL._connect(self.db_path, apply_migrations=True)) as conn:
            _ensure_outcome_tables(conn)
            return self._query_event_on_conn(conn, outcome_id)

    def get_outcome_for_prediction(
        self,
        prediction_id: str,
        *,
        resolution_mode: str = "latest",
        as_of_utc: datetime | str | None = None,
    ) -> ListingOutcomeEvent | None:
        links = self.list_links(prediction_id=prediction_id, latest_only=False)
        if not links:
            return None
        return self.get_outcome(links[0].canonical_ipo_id, resolution_mode=resolution_mode, as_of_utc=as_of_utc)

    @staticmethod
    def _query_outcome_history_on_conn(
        conn: sqlite3.Connection, canonical_ipo_id: str,
    ) -> list[ListingOutcomeEvent]:
        cid = F.canonical_ipo_id(canonical_ipo_id) or str(canonical_ipo_id)
        rows = conn.execute(
            f"SELECT payload_json, record_checksum FROM {OUTCOME_EVENTS_TABLE} WHERE canonical_ipo_id = ? ORDER BY revision_seq ASC",
            (cid,),
        ).fetchall()
        out: list[ListingOutcomeEvent] = []
        for pj, csum in rows:
            ev = verify_outcome_event_integrity(json.loads(str(pj)))
            if not hmac.compare_digest(ev.record_checksum, str(csum)):
                raise OutcomeIntegrityError(f"outcome:{ev.outcome_id}:column_checksum_mismatch")
            out.append(ev)
        return out

    def list_outcome_history(self, canonical_ipo_id: str) -> list[ListingOutcomeEvent]:
        with closing(FL._connect(self.db_path, apply_migrations=True)) as conn:
            _ensure_outcome_tables(conn)
            return self._query_outcome_history_on_conn(conn, canonical_ipo_id)

    @staticmethod
    def _query_resolved_outcomes_on_conn(
        conn: sqlite3.Connection,
        *,
        market_segment: str | None = None,
        resolution_mode: str = "latest",
        as_of_utc: datetime | str | None = None,
    ) -> list[ListingOutcomeEvent]:
        if resolution_mode not in ("latest", "as_originally_observed"):
            raise ValueError(f"unsupported resolution_mode {resolution_mode!r}")
        as_of_dt = cutoffs.normalize_utc(as_of_utc) if as_of_utc is not None else None
        clauses = ["market_segment = ?"] if market_segment else []
        params: tuple[Any, ...] = (str(market_segment),) if market_segment else ()
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = conn.execute(
            f"SELECT payload_json, record_checksum FROM {OUTCOME_EVENTS_TABLE} {where} ORDER BY listing_date ASC, canonical_ipo_id ASC, revision_seq ASC",
            params,
        ).fetchall()
        by_cid: dict[str, ListingOutcomeEvent] = {}
        for pj, csum in rows:
            ev = verify_outcome_event_integrity(json.loads(str(pj)))
            if not hmac.compare_digest(ev.record_checksum, str(csum)):
                raise OutcomeIntegrityError(f"outcome:{ev.outcome_id}:column_checksum_mismatch")
            if as_of_dt is not None and cutoffs.normalize_utc(ev.committed_at_utc) > as_of_dt:
                continue
            if resolution_mode == "as_originally_observed":
                if ev.revision_seq == 1:
                    by_cid.setdefault(ev.canonical_ipo_id, ev)
            else:
                by_cid[ev.canonical_ipo_id] = ev
        return sorted(by_cid.values(), key=lambda e: (e.listing_date, e.canonical_ipo_id))

    def list_resolved_outcomes(
        self,
        *,
        market_segment: str | None = None,
        resolution_mode: str = "latest",
        as_of_utc: datetime | str | None = None,
    ) -> list[ListingOutcomeEvent]:
        with closing(FL._connect(self.db_path, apply_migrations=True)) as conn:
            _ensure_outcome_tables(conn)
            return self._query_resolved_outcomes_on_conn(
                conn,
                market_segment=market_segment,
                resolution_mode=resolution_mode,
                as_of_utc=as_of_utc,
            )

    @staticmethod
    def _query_links_on_conn(
        conn: sqlite3.Connection,
        *,
        prediction_id: str | None = None,
        canonical_ipo_id: str | None = None,
        experiment_id: str | None = None,
        latest_only: bool = True,
    ) -> list[PredictionOutcomeLink]:
        clauses: list[str] = []
        params: list[Any] = []
        if prediction_id is not None:
            clauses.append("prediction_id = ?")
            params.append(str(prediction_id))
        if canonical_ipo_id is not None:
            clauses.append("canonical_ipo_id = ?")
            params.append(F.canonical_ipo_id(canonical_ipo_id) or str(canonical_ipo_id))
        if experiment_id is not None:
            clauses.append("experiment_id = ?")
            params.append(str(experiment_id))
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = conn.execute(
            f"SELECT payload_json, record_checksum FROM {OUTCOME_LINKS_TABLE} {where} ORDER BY linked_revision_seq ASC, linked_at_utc ASC",
            params,
        ).fetchall()
        by_pid: dict[str, PredictionOutcomeLink] = {}
        all_links: list[PredictionOutcomeLink] = []
        for pj, csum in rows:
            lnk = verify_outcome_link_integrity(json.loads(str(pj)))
            if not hmac.compare_digest(lnk.record_checksum, str(csum)):
                raise OutcomeIntegrityError(f"outcome_link:{lnk.link_id}:column_checksum_mismatch")
            all_links.append(lnk)
            by_pid[lnk.prediction_id] = lnk
        return list(by_pid.values()) if latest_only else all_links

    def list_links(
        self,
        *,
        prediction_id: str | None = None,
        canonical_ipo_id: str | None = None,
        experiment_id: str | None = None,
        latest_only: bool = True,
    ) -> list[PredictionOutcomeLink]:
        with closing(FL._connect(self.db_path, apply_migrations=True)) as conn:
            _ensure_outcome_tables(conn)
            return self._query_links_on_conn(
                conn,
                prediction_id=prediction_id,
                canonical_ipo_id=canonical_ipo_id,
                experiment_id=experiment_id,
                latest_only=latest_only,
            )

    @staticmethod
    def _query_quarantined_on_conn(
        conn: sqlite3.Connection,
        *,
        canonical_ipo_id: str | None = None,
        prediction_id: str | None = None,
        experiment_id: str | None = None,
        unresolved_only: bool = False,
    ) -> list[QuarantinedOutcomeRecord]:
        clauses: list[str] = []
        params: list[Any] = []
        if canonical_ipo_id is not None:
            clauses.append("canonical_ipo_id = ?")
            params.append(F.canonical_ipo_id(canonical_ipo_id) or str(canonical_ipo_id))
        if prediction_id is not None:
            clauses.append("prediction_id = ?")
            params.append(str(prediction_id))
        if experiment_id is not None:
            clauses.append("experiment_id = ?")
            params.append(str(experiment_id))
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = conn.execute(
            f"SELECT quarantine_id, payload_json, record_checksum FROM {OUTCOME_QUARANTINE_TABLE} {where} ORDER BY quarantined_at_utc ASC",
            params,
        ).fetchall()
        resolved_ids = {str(r[0]) for r in conn.execute(f"SELECT quarantine_id FROM {OUTCOME_QUARANTINE_RES_TABLE}").fetchall()}
        out: list[QuarantinedOutcomeRecord] = []
        for qid, pj, csum in rows:
            if unresolved_only and str(qid) in resolved_ids:
                continue
            qr = verify_quarantine_record_integrity(json.loads(str(pj)))
            if not hmac.compare_digest(qr.record_checksum, str(csum)):
                raise OutcomeIntegrityError(f"quarantine:{qid}:column_checksum_mismatch")
            out.append(qr)
        return out

    def list_quarantined(
        self,
        *,
        canonical_ipo_id: str | None = None,
        prediction_id: str | None = None,
        experiment_id: str | None = None,
        unresolved_only: bool = False,
    ) -> list[QuarantinedOutcomeRecord]:
        with closing(FL._connect(self.db_path, apply_migrations=True)) as conn:
            _ensure_outcome_tables(conn)
            return self._query_quarantined_on_conn(
                conn,
                canonical_ipo_id=canonical_ipo_id,
                prediction_id=prediction_id,
                experiment_id=experiment_id,
                unresolved_only=unresolved_only,
            )

    @staticmethod
    def _query_pending_ipos_on_conn(conn: sqlite3.Connection) -> list[dict[str, Any]]:
        regs = [
            verify_registry_record_integrity(json.loads(str(r[0])))
            for r in conn.execute(f"SELECT payload_json FROM {OUTCOME_REGISTRY_TABLE} ORDER BY registered_at_utc ASC").fetchall()
        ]
        out: list[dict[str, Any]] = []
        for r in regs:
            st = OutcomeStore._latest_state_in_tx(conn, r.canonical_ipo_id)
            cur_state = st.state if st else "AWAITING_LISTING"
            if cur_state in ("AWAITING_LISTING", "LISTING_RESCHEDULED", "AWAITING_PRICE_DISCOVERY", "OUTCOME_OBSERVED"):
                out.append({
                    "canonical_ipo_id": r.canonical_ipo_id,
                    "company_name": r.company_name,
                    "market_segment": r.market_segment,
                    "scheduled_listing_date": r.scheduled_listing_date,
                    "reconciliation_state": cur_state,
                })
        return out

    def list_pending_ipos(self) -> list[dict[str, Any]]:
        with closing(FL._connect(self.db_path, apply_migrations=True)) as conn:
            _ensure_outcome_tables(conn)
            return self._query_pending_ipos_on_conn(conn)

    # ---- Baseline Feedback Bridge (Section 15) -----------------------------
    def build_causal_baseline_history_frame(
        self,
        audited_history: pd.DataFrame | None = None,
        *,
        as_of_utc: datetime | str | None = None,
        resolution_mode: str = "latest",
        require_ingested_before_cutoff: bool = True,
    ) -> pd.DataFrame:
        """Merge unmodified audited history with verified prospective outcomes for causal B1/B2 without duplicates."""
        as_of_dt = cutoffs.normalize_utc(as_of_utc) if as_of_utc is not None else None
        # Review queries are inclusive. At a prediction cutoff, keep the prior
        # revision if a correction was committed exactly at that instant.
        bound = as_of_dt
        if as_of_dt is not None and require_ingested_before_cutoff:
            bound = as_of_dt - timedelta(microseconds=1)
        outcomes = self.list_resolved_outcomes(resolution_mode=resolution_mode, as_of_utc=bound)

        existing_cids: set[str] = set()
        if audited_history is not None and not audited_history.empty:
            hist_copy = audited_history.copy()
            if "ipo_id" in hist_copy.columns:
                existing_cids = {F.canonical_ipo_id(x) for x in hist_copy["ipo_id"] if F.canonical_ipo_id(x)}
        else:
            hist_copy = pd.DataFrame(columns=ALL_COLS)

        prospective_rows: list[dict[str, Any]] = []
        for ev in outcomes:
            if not ev.primary_eval_eligible or ev.label_status not in VALID_OUTCOME_LABEL_STATUSES:
                continue
            if as_of_dt is not None and require_ingested_before_cutoff:
                if cutoffs.normalize_utc(ev.ingested_at_utc) > as_of_dt:
                    continue
            if ev.canonical_ipo_id in existing_cids:
                continue
            existing_cids.add(ev.canonical_ipo_id)
            row = {c: np.nan for c in ALL_COLS}
            row.update({
                "ipo_id": ev.canonical_ipo_id,
                "market": ev.market_segment,
                "country": "IN",
                "exchange": ev.selected_exchange,
                "company": ev.company_name,
                "symbol": ev.symbol,
                "listing_date": pd.Timestamp(ev.listing_date),
                "currency": ev.currency,
                "issue_price": float(ev.issue_price),
                "list_open_gain_pct": float(ev.open_gain_pct),
                "open_label_status": ev.label_status,
                "is_disputed": False,
                "source": f"prospective:{'+'.join(ev.sources)}",
                "n_missing_core": 0,
                "_outcome_id": ev.outcome_id,
                "_revision_seq": ev.revision_seq,
                "_outcome_available_utc": max(
                    cutoffs.normalize_utc(t) for t in
                    (ev.outcome_available_utc, ev.ingested_at_utc, ev.committed_at_utc)
                ).isoformat(),
            })
            prospective_rows.append(row)

        if not prospective_rows:
            return hist_copy
        prosp_df = pd.DataFrame(prospective_rows)
        if hist_copy.empty:
            return prosp_df
        return pd.concat([hist_copy, prosp_df], ignore_index=True, sort=False)

    # ---- Integrity Verification & Aggregate Diagnostics --------------------
    @staticmethod
    def _verify_outcome_only_on_conn(
        conn: sqlite3.Connection,
        *,
        require_tables: bool = True,
    ) -> dict[str, Any]:
        errors: list[str] = []
        counts: dict[str, int] = {
            "outcome_registry": 0,
            "outcome_state_events": 0,
            "outcome_observations": 0,
            "outcome_events": 0,
            "outcome_links": 0,
            "outcome_quarantined": 0,
            "outcome_quarantine_resolutions": 0,
            "outcome_audit_events": 0,
        }

        missing_tbls = [t for t in OUTCOME_ALL_TABLES if not FL._table_exists(conn, t)]
        if missing_tbls:
            if not require_tables and len(missing_tbls) == len(OUTCOME_ALL_TABLES):
                return {
                    "outcome_schema_version": 0,
                    "outcome_checksums_ok": True,
                    "counts": counts,
                    "errors": errors,
                }
            errors.extend(f"missing_outcome_table:{t}" for t in missing_tbls)
            return {
                "outcome_schema_version": 0,
                "outcome_checksums_ok": False,
                "counts": counts,
                "errors": errors,
            }

        for table in OUTCOME_ALL_TABLES:
            if table in (OUTCOME_MIGRATIONS_TABLE, OUTCOME_AUDIT_TABLE):
                continue
            cursor = conn.execute(f"SELECT * FROM {table}")
            columns = [column[0] for column in cursor.description]
            for values in cursor:
                sql_row = dict(zip(columns, values))
                try:
                    payload = json.loads(sql_row["payload_json"])
                    for column, value in sql_row.items():
                        if column == "payload_json":
                            continue
                        key = column[:-5] if column.endswith("_json") else column
                        if key not in payload:
                            continue
                        expected = payload[key]
                        actual = json.loads(value) if column.endswith("_json") else value
                        if actual != expected:
                            errors.append(f"{table}:{column}:column_payload_mismatch")
                except (TypeError, ValueError, KeyError):
                    errors.append(f"{table}:invalid_payload")
        for table in OUTCOME_ALL_TABLES:
            if table == OUTCOME_MIGRATIONS_TABLE:
                continue
            for operation in ("update", "delete"):
                trigger = conn.execute(
                    "SELECT sql FROM sqlite_master WHERE type='trigger' AND name=?",
                    (f"{table}_no_{operation}",),
                ).fetchone()
                if trigger is None:
                    errors.append(f"{table}:missing_immutability_trigger:{operation}")
                elif "RAISE(ABORT" not in str(trigger[0]).upper() or f"BEFORE {operation.upper()}" not in str(trigger[0]).upper():
                    errors.append(f"{table}:invalid_immutability_trigger:{operation}")

        # 1. Registry + state sequences
        reg_ids: set[str] = set()
        for cid, pj, csum in conn.execute(f"SELECT canonical_ipo_id, payload_json, record_checksum FROM {OUTCOME_REGISTRY_TABLE}"):
            counts["outcome_registry"] += 1
            try:
                reg = verify_registry_record_integrity(json.loads(str(pj)))
                if not hmac.compare_digest(reg.record_checksum, str(csum)):
                    errors.append(f"outcome_registry:{cid}:column_checksum_mismatch")
                elif reg.canonical_ipo_id != str(cid):
                    errors.append(f"outcome_registry:{cid}:column_payload_mismatch")
                reg_ids.add(reg.canonical_ipo_id)
            except Exception as exc:
                errors.append(f"outcome_registry:{cid}:{type(exc).__name__}")

        st_chains: dict[str, list[OutcomeStateEvent]] = {}
        for sid, pj, csum in conn.execute(
            f"SELECT state_event_id, payload_json, record_checksum FROM {OUTCOME_STATE_EVENTS_TABLE} ORDER BY canonical_ipo_id ASC, state_seq ASC"
        ):
            counts["outcome_state_events"] += 1
            try:
                se = verify_state_event_integrity(json.loads(str(pj)))
                if not hmac.compare_digest(se.record_checksum, str(csum)):
                    errors.append(f"outcome_state:{sid}:column_checksum_mismatch")
                st_chains.setdefault(se.canonical_ipo_id, []).append(se)
            except Exception as exc:
                errors.append(f"outcome_state:{sid}:{type(exc).__name__}")
        for cid, sev in st_chains.items():
            for idx, se in enumerate(sev, start=1):
                if se.state_seq != idx:
                    errors.append(f"outcome_state_chain:{cid}:non_contiguous_seq:{se.state_seq}!={idx}")
                expected_previous = sev[idx - 2].state if idx > 1 else None
                if se.previous_state != expected_previous:
                    errors.append(f"outcome_state_chain:{cid}:broken_previous_state")
                if idx > 1:
                    try:
                        validate_reconciliation_transition(expected_previous, se.state)
                    except OutcomeStateError:
                        errors.append(f"outcome_state_chain:{cid}:invalid_transition")

        # 2. Observations
        for oid, pj, csum in conn.execute(f"SELECT observation_id, payload_json, record_checksum FROM {OUTCOME_OBSERVATIONS_TABLE}"):
            counts["outcome_observations"] += 1
            try:
                ob = verify_observation_record_integrity(json.loads(str(pj)))
                if not hmac.compare_digest(ob["record_checksum"], str(csum)):
                    errors.append(f"outcome_obs:{oid}:column_checksum_mismatch")
            except Exception as exc:
                errors.append(f"outcome_obs:{oid}:{type(exc).__name__}")

        # 3. Canonical outcome events + revision chain integrity
        chains: dict[str, list[ListingOutcomeEvent]] = {}
        events_by_id: dict[str, ListingOutcomeEvent] = {}
        for (
            oid, pj, csum, sql_cid, sql_seg, sql_ex, sql_rev, sql_gain, sql_lst
        ) in conn.execute(
            f"""
            SELECT outcome_id, payload_json, record_checksum,
                   canonical_ipo_id, market_segment, selected_exchange,
                   revision_seq, open_gain_pct, label_status
            FROM {OUTCOME_EVENTS_TABLE}
            ORDER BY canonical_ipo_id ASC, revision_seq ASC
            """
        ):
            counts["outcome_events"] += 1
            try:
                ev = verify_outcome_event_integrity(json.loads(str(pj)))
                if not hmac.compare_digest(ev.record_checksum, str(csum)):
                    errors.append(f"outcome:{oid}:column_checksum_mismatch")
                elif (
                    ev.canonical_ipo_id != str(sql_cid)
                    or ev.market_segment != str(sql_seg)
                    or ev.selected_exchange != str(sql_ex)
                    or ev.revision_seq != int(sql_rev)
                    or ev.open_gain_pct != float(sql_gain)
                    or ev.label_status != str(sql_lst)
                ):
                    errors.append(f"outcome:{oid}:column_payload_mismatch")
                events_by_id[ev.outcome_id] = ev
                chains.setdefault(ev.canonical_ipo_id, []).append(ev)
            except Exception as exc:
                errors.append(f"outcome:{oid}:{type(exc).__name__}")

        for cid, evs in chains.items():
            seen_ids: set[str] = set()
            for idx, ev in enumerate(evs, start=1):
                if ev.revision_seq != idx:
                    errors.append(f"outcome_chain:{cid}:non_contiguous_revision_seq:{ev.revision_seq}!={idx}")
                if ev.outcome_id in seen_ids:
                    errors.append(f"outcome_chain:{cid}:cycle_detected:{ev.outcome_id}")
                seen_ids.add(ev.outcome_id)
                if idx == 1:
                    if ev.supersedes_outcome_id is not None or ev.event_kind != "initial":
                        errors.append(f"outcome_chain:{cid}:invalid_initial_event")
                else:
                    prev = evs[idx - 2]
                    if ev.supersedes_outcome_id != prev.outcome_id or ev.event_kind != "revision":
                        errors.append(f"outcome_chain:{cid}:broken_supersedes_link:{ev.outcome_id}")
                    if not ev.revision_reason or len(ev.revision_reason.strip()) < 3:
                        errors.append(f"outcome_chain:{cid}:missing_revision_reason:{ev.outcome_id}")

        # 4. Prediction-outcome links + forecast foreign verification
        forecast_csums = {
            str(r[0]): (str(r[1]), str(r[2]))
            for r in conn.execute(f"SELECT prediction_id, canonical_ipo_id, record_checksum FROM {FL.FORECAST_TABLE}").fetchall()
        }
        for lid, pj, csum in conn.execute(f"SELECT link_id, payload_json, record_checksum FROM {OUTCOME_LINKS_TABLE}"):
            counts["outcome_links"] += 1
            try:
                lnk = verify_outcome_link_integrity(json.loads(str(pj)))
                if not hmac.compare_digest(lnk.record_checksum, str(csum)):
                    errors.append(f"outcome_link:{lid}:column_checksum_mismatch")
                fc_meta = forecast_csums.get(lnk.prediction_id)
                ev_ref = events_by_id.get(lnk.outcome_id)
                if fc_meta is None:
                    errors.append(f"outcome_link:{lid}:missing_forecast:{lnk.prediction_id}")
                elif fc_meta[0] != lnk.canonical_ipo_id or not hmac.compare_digest(fc_meta[1], lnk.forecast_checksum):
                    errors.append(f"outcome_link:{lid}:forecast_mismatch")
                if ev_ref is None:
                    errors.append(f"outcome_link:{lid}:missing_outcome:{lnk.outcome_id}")
                elif ev_ref.canonical_ipo_id != lnk.canonical_ipo_id or not hmac.compare_digest(ev_ref.record_checksum, lnk.outcome_checksum):
                    errors.append(f"outcome_link:{lid}:outcome_mismatch")
            except Exception as exc:
                errors.append(f"outcome_link:{lid}:{type(exc).__name__}")

        # 5. Quarantine + manual resolutions
        q_ids: set[str] = set()
        for qid, pj, csum in conn.execute(f"SELECT quarantine_id, payload_json, record_checksum FROM {OUTCOME_QUARANTINE_TABLE}"):
            counts["outcome_quarantined"] += 1
            try:
                qr = verify_quarantine_record_integrity(json.loads(str(pj)))
                if not hmac.compare_digest(qr.record_checksum, str(csum)):
                    errors.append(f"quarantine:{qid}:column_checksum_mismatch")
                q_ids.add(qr.quarantine_id)
            except Exception as exc:
                errors.append(f"quarantine:{qid}:{type(exc).__name__}")

        for rid, pj, csum in conn.execute(f"SELECT resolution_id, payload_json, record_checksum FROM {OUTCOME_QUARANTINE_RES_TABLE}"):
            counts["outcome_quarantine_resolutions"] += 1
            try:
                rr = verify_quarantine_resolution_integrity(json.loads(str(pj)))
                if not hmac.compare_digest(rr.record_checksum, str(csum)):
                    errors.append(f"quarantine_res:{rid}:column_checksum_mismatch")
                if rr.quarantine_id not in q_ids:
                    errors.append(f"quarantine_res:{rid}:missing_quarantine:{rr.quarantine_id}")
            except Exception as exc:
                errors.append(f"quarantine_res:{rid}:{type(exc).__name__}")

        # 6. Outcome audit trail
        for ev_id, ts, etype, cid, pid, oid, dj, csum in conn.execute(
            f"SELECT event_id, event_time_utc, event_type, canonical_ipo_id, prediction_id, outcome_id, details_json, event_checksum FROM {OUTCOME_AUDIT_TABLE}"
        ):
            counts["outcome_audit_events"] += 1
            ev_p = {
                "event_time_utc": ts, "event_type": etype,
                "canonical_ipo_id": cid, "prediction_id": pid, "outcome_id": oid, "details_json": dj,
            }
            if not hmac.compare_digest(FL._canon_checksum(ev_p), str(csum)):
                errors.append(f"outcome_audit:{ev_id}:checksum_mismatch")

        outcome_ok = len(errors) == 0
        return {
            "outcome_schema_version": OUTCOME_SCHEMA_VERSION,
            "outcome_checksums_ok": outcome_ok,
            "counts": counts,
            "errors": errors,
        }

    @staticmethod
    def _verify_integrity_on_conn(
        conn: sqlite3.Connection,
        *,
        require_tables: bool = True,
    ) -> dict[str, Any]:
        ledger_ver = FL.ProspectiveLedgerStore._verify_integrity_on_conn(conn, _include_outcomes=False)
        oc_ver = OutcomeStore._verify_outcome_only_on_conn(conn, require_tables=require_tables)
        errors: list[str] = list(ledger_ver.get("errors", [])) + list(oc_ver.get("errors", []))
        counts = dict(ledger_ver.get("counts", {}))
        counts.update(oc_ver.get("counts", {}))
        return redact_mapping({
            "sqlite_integrity_ok": ledger_ver["sqlite_integrity_ok"],
            "schema_version": ledger_ver["schema_version"],
            "outcome_schema_version": oc_ver["outcome_schema_version"],
            "ledger_verified": ledger_ver["verified"],
            "outcome_checksums_ok": oc_ver["outcome_checksums_ok"],
            "verified": bool(ledger_ver["verified"]) and bool(oc_ver["outcome_checksums_ok"]) and len(errors) == 0,
            "counts": counts,
            "errors": errors,
            "integrity_limitation_note": FL.SQLITE_INTEGRITY_LIMITATION_NOTE,
        })

    def verify_integrity(self) -> dict[str, Any]:
        with closing(FL._connect(self.db_path, apply_migrations=True)) as conn:
            _ensure_outcome_tables(conn)
            return self._verify_integrity_on_conn(conn, require_tables=True)

    @staticmethod
    def inspect_readonly(db_path: Path | str | None = None) -> dict[str, Any]:
        path = Path(db_path or config.RESEARCH_DB)
        if not path.exists():
            return redact_mapping({
                "exists": False,
                "verified": False,
                "outcome_schema_version": 0,
                "counts": {},
                "errors": ["research_ledger_missing"],
            })
        try:
            _, snapshot = _open_readonly_conn(path)
            with closing(snapshot) as conn:
                ver = OutcomeStore._verify_integrity_on_conn(conn, require_tables=False)
        except (sqlite3.Error, OutcomeError, OSError, ValueError, KeyError) as exc:
            return redact_mapping({
                "exists": True,
                "verified": False,
                "sqlite_integrity_ok": False,
                "outcome_schema_version": 0,
                "counts": {},
                "errors": [redact_diagnostic(f"outcome_integrity: {type(exc).__name__}: {exc}")],
            })
        return redact_mapping({"exists": True, **ver})

    @staticmethod
    def _build_diagnostics_on_conn(
        conn: sqlite3.Connection,
        *,
        experiment_id: str | None = None,
        require_tables: bool = True,
    ) -> dict[str, Any]:
        ver = OutcomeStore._verify_integrity_on_conn(conn, require_tables=require_tables)
        regs = [
            verify_registry_record_integrity(json.loads(str(r[0])))
            for r in conn.execute(f"SELECT payload_json FROM {OUTCOME_REGISTRY_TABLE}").fetchall()
        ]
        latest_states: dict[str, str] = {}
        for r in regs:
            st = OutcomeStore._latest_state_in_tx(conn, r.canonical_ipo_id)
            latest_states[r.canonical_ipo_id] = st.state if st else "AWAITING_LISTING"

        fc_where = "WHERE experiment_id = ?" if experiment_id else ""
        fc_params = (str(experiment_id),) if experiment_id else ()
        fc_rows = conn.execute(
            f"SELECT prediction_id, primary_eval_eligible, is_reused_estimate, canonical_ipo_id FROM {FL.FORECAST_TABLE} {fc_where}",
            fc_params,
        ).fetchall()
        eligibility = conn.execute(
            f"SELECT canonical_ipo_id, counts_toward_universe, prediction_id, eligibility_status "
            f"FROM {FL.ELIGIBILITY_TABLE} {fc_where}", fc_params,
        ).fetchall()
        # Outcomes are shared across experiments. Restrict all issue-level
        # counts to this cohort, including windows with no forecast row.
        cids = {row[3] for row in fc_rows} | {row[0] for row in eligibility}
        if experiment_id:
            regs = [r for r in regs if r.canonical_ipo_id in cids]
            latest_states = {cid: state for cid, state in latest_states.items() if cid in cids}
        obs_rows = [
            json.loads(str(payload))
            for cid, payload in conn.execute(f"SELECT canonical_ipo_id, payload_json FROM {OUTCOME_OBSERVATIONS_TABLE}")
            if not experiment_id or cid in cids
        ]
        ev_rows = [
            verify_outcome_event_integrity(json.loads(str(payload)))
            for cid, payload in conn.execute(
                f"SELECT canonical_ipo_id, payload_json FROM {OUTCOME_EVENTS_TABLE} ORDER BY canonical_ipo_id, revision_seq")
            if not experiment_id or cid in cids
        ]
        links = OutcomeStore._query_links_on_conn(conn, experiment_id=experiment_id, latest_only=True)
        quarantined = OutcomeStore._query_quarantined_on_conn(conn)
        if experiment_id:
            quarantined = [q for q in quarantined if q.experiment_id == experiment_id or
                           (q.experiment_id is None and q.canonical_ipo_id in cids)]
        audit_rows = [
            (event,) for cid, event in conn.execute(f"SELECT canonical_ipo_id, event_type FROM {OUTCOME_AUDIT_TABLE}")
            if not experiment_id or cid in cids
        ]
        missing = [row for row in eligibility if row[1] and row[2] is None]
        return OutcomeStore._finalize_diagnostics_payload(
            ver=ver,
            regs=regs,
            latest_states=latest_states,
            obs_rows=obs_rows,
            ev_rows=ev_rows,
            links=links,
            quarantined=quarantined,
            audit_rows=audit_rows,
            fc_rows=fc_rows,
            without_forecast=len(missing),
            missed_windows=sum(row[3] == "missed_prediction_window" for row in missing),
            experiment_id=experiment_id,
        )

    def build_reconciliation_diagnostics(self, *, experiment_id: str | None = None) -> dict[str, Any]:
        """Return redacted aggregate diagnostics across all 16 Section-16 metrics & denominators."""
        with closing(FL._connect(self.db_path, apply_migrations=True)) as conn:
            _ensure_outcome_tables(conn)
            return self._build_diagnostics_on_conn(conn, experiment_id=experiment_id, require_tables=True)

    @staticmethod
    def _finalize_diagnostics_payload(
        *,
        ver: dict[str, Any],
        regs: Sequence[OutcomeRegistryRecord],
        latest_states: Mapping[str, str],
        obs_rows: Sequence[Mapping[str, Any]],
        ev_rows: Sequence[ListingOutcomeEvent],
        links: Sequence[PredictionOutcomeLink],
        quarantined: Sequence[QuarantinedOutcomeRecord],
        audit_rows: Sequence[tuple[Any, ...]],
        fc_rows: Sequence[tuple[Any, ...]],
        without_forecast: int,
        missed_windows: int,
        experiment_id: str | None = None,
    ) -> dict[str, Any]:

        latest_ev_by_cid: dict[str, ListingOutcomeEvent] = {}
        revs_seen: set[str] = set()
        for ev in ev_rows:
            latest_ev_by_cid[ev.canonical_ipo_id] = ev
            if ev.revision_seq > 1:
                revs_seen.add(ev.canonical_ipo_id)

        delays_hours: list[float] = []
        late_obs = 0
        missing_primary_ex = 0
        by_segment: dict[str, int] = {}
        by_source: dict[str, int] = {}
        by_label: dict[str, int] = {}
        for ev in latest_ev_by_cid.values():
            by_segment[ev.market_segment] = by_segment.get(ev.market_segment, 0) + 1
            by_label[ev.label_status] = by_label.get(ev.label_status, 0) + 1
            for s in ev.sources:
                by_source[s] = by_source.get(s, 0) + 1
            avail_dt = cutoffs.normalize_utc(ev.outcome_available_utc)
            ing_dt = cutoffs.normalize_utc(ev.ingested_at_utc)
            d_hr = max(0.0, (ing_dt - avail_dt).total_seconds() / 3600.0)
            delays_hours.append(d_hr)
            if d_hr > 24.0:
                late_obs += 1
            if ev.selected_exchange.endswith("_fallback"):
                missing_primary_ex += 1

        q_missing_primary = sum(1 for q in quarantined if "missing_primary_exchange" in q.quarantine_reason)
        q_disagreements = sum(
            1 for q in quarantined
            if q.quarantine_code in ("CONFLICTING_OPENING_PRICES", "CONFLICTING_ISSUE_PRICES", "EXCHANGE_MISMATCH")
        )
        dup_suppressed = sum(1 for (et,) in audit_rows if str(et) == "DUPLICATE_OBSERVATION_SUPPRESSED")
        state_counts: dict[str, int] = {}
        for st in latest_states.values():
            state_counts[st] = state_counts.get(st, 0) + 1

        denom_total_non_reused = sum(1 for _, _, is_reused, _ in fc_rows if not bool(is_reused))
        linked_paired = sum(1 for l in links if l.counts_toward_paired_eval)
        linked_denom = sum(1 for l in links if l.counts_toward_eval_denominator)
        linked_reused = sum(1 for l in links if l.linkage_status == "LINKED_REUSED_PRE_LISTING")
        denom_base = max(1, len(latest_ev_by_cid) + len(quarantined))

        return redact_mapping({
            "aggregate_only": True,
            "verified": ver["verified"],
            "experiment_id": experiment_id,
            "total_registered_ipos": len(regs),
            "ipos_awaiting_listing": state_counts.get("AWAITING_LISTING", 0) + state_counts.get("LISTING_RESCHEDULED", 0),
            "outcomes_observed_raw": len(obs_rows),
            "outcomes_verified_ipos": len(latest_ev_by_cid),
            "outcomes_quarantined": len(quarantined),
            "outcomes_revised_ipos": len(revs_seen),
            "outcomes_successfully_linked": len(links),
            "missing_or_unavailable_outcomes": (
                state_counts.get("OUTCOME_UNAVAILABLE", 0)
                + state_counts.get("LISTING_CANCELLED", 0)
                + state_counts.get("LISTING_SUSPENDED", 0)
            ),
            "late_observations": late_obs,
            "duplicate_observations_suppressed": dup_suppressed,
            "missing_primary_exchange_observations": missing_primary_ex + q_missing_primary,
            "source_disagreement_rate": round(q_disagreements / denom_base, 4),
            "median_reconciliation_delay_hours": round(float(np.median(delays_hours)), 4) if delays_hours else 0.0,
            "max_reconciliation_delay_hours": round(float(max(delays_hours)), 4) if delays_hours else 0.0,
            "outcomes_by_segment": dict(sorted(by_segment.items())),
            "outcomes_by_source": dict(sorted(by_source.items())),
            "label_status_counts": dict(sorted(by_label.items())),
            "reconciliation_state_counts": dict(sorted(state_counts.items())),
            "denominator_accounting": {
                "committed_forecasts_total": len(fc_rows),
                "universe_total": denom_total_non_reused + without_forecast,
                "without_committed_forecast": without_forecast,
                "missed_prediction_windows": missed_windows,
                "non_reused_universe_forecasts": denom_total_non_reused,
                "linked_universe_forecasts": linked_denom,
                "linked_primary_paired": linked_paired,
                "linked_reused_pre_listing": linked_reused,
                "unresolved_or_pending_universe": max(0, denom_total_non_reused + without_forecast - linked_denom),
            },
        })


def build_causal_baseline_history_frame(
    audited_history: pd.DataFrame | None,
    *,
    outcome_store: OutcomeStore | None = None,
    research_db: Path | str | None = None,
    as_of_utc: datetime | str | None = None,
    resolution_mode: str = "latest",
) -> pd.DataFrame:
    """Module-level helper returning merged audited historical + verified prospective outcome history."""
    store = outcome_store or OutcomeStore(research_db)
    return store.build_causal_baseline_history_frame(
        audited_history, as_of_utc=as_of_utc, resolution_mode=resolution_mode,
    )


_verify_outcome_tables_only_on_conn = OutcomeStore._verify_outcome_only_on_conn


class _SnapshotConnection(sqlite3.Connection):
    _source_path: Path | None = None
    _source_stamp: tuple[Any, ...] | None = None

    def close(self) -> None:
        changed = self._source_path is not None and _database_stamp(self._source_path) != self._source_stamp
        super().close()
        if changed:
            raise OutcomeIntegrityError("database changed during immutable read; retry with a stable snapshot")


def _database_stamp(path: Path) -> tuple[Any, ...]:
    result = []
    for candidate in (path, Path(str(path) + "-wal")):
        try:
            stat = candidate.stat()
            result.append((stat.st_ino, stat.st_size, stat.st_mtime_ns))
        except FileNotFoundError:
            result.append(None)
    return tuple(result)


def _open_readonly_conn(db_path: Path | str | None = None) -> tuple[Path, sqlite3.Connection | None]:
    path = Path(db_path or config.RESEARCH_DB)
    if not path.exists():
        return path, None
    stamp = _database_stamp(path)
    wal = Path(str(path) + "-wal")
    shm = Path(str(path) + "-shm")
    # An active WAL needs its existing shared-memory index. Never create sidecars
    # to inspect a database; callers can retry once its owner has checkpointed it.
    active_wal = wal.exists() and wal.stat().st_size > 0
    if active_wal and not shm.exists():
        raise OutcomeIntegrityError("WAL snapshot has no shared-memory index; checkpoint before inspection")
    uri = path.resolve().as_uri() + ("?mode=ro" if active_wal else "?mode=ro&immutable=1")
    conn = sqlite3.connect(uri, uri=True, factory=_SnapshotConnection)
    try:
        conn.execute("PRAGMA query_only=ON")
        conn.execute("BEGIN")
        conn.execute("SELECT count(*) FROM sqlite_master").fetchone()
        if not active_wal:
            conn._source_path, conn._source_stamp = path, stamp
            if _database_stamp(path) != stamp:
                raise OutcomeIntegrityError("database changed while opening immutable snapshot")
        return path, conn
    except Exception:
        conn.close()
        raise


def _has_outcome_schema(conn: sqlite3.Connection) -> bool:
    return FL._table_exists(conn, OUTCOME_MIGRATIONS_TABLE) and all(
        FL._table_exists(conn, tbl) for tbl in OUTCOME_ALL_TABLES
    )


def summarize_reconciliation_readonly(
    db_path: Path | str | None = None,
    *,
    experiment_id: str | None = None,
) -> dict[str, Any]:
    """Read-only aggregate reconciliation inspection without creating or mutating DB files."""
    try:
        path, conn = _open_readonly_conn(db_path)
        if conn is None:
            return redact_mapping({
                "exists": False,
                "verified": False,
                "outcome_schema_version": 0,
                "aggregate_only": True,
                "total_registered_ipos": 0,
                "outcomes_verified_ipos": 0,
                "outcomes_quarantined": 0,
                "outcomes_successfully_linked": 0,
            })
        with closing(conn):
            if not _has_outcome_schema(conn):
                ro = OutcomeStore._verify_integrity_on_conn(conn, require_tables=False)
                return redact_mapping({
                    "exists": True,
                    "verified": bool(ro.get("verified")),
                    "outcome_schema_version": 0,
                    "aggregate_only": True,
                    "total_registered_ipos": 0,
                    "outcomes_verified_ipos": 0,
                    "outcomes_quarantined": 0,
                    "outcomes_successfully_linked": 0,
                })
            return OutcomeStore._build_diagnostics_on_conn(
                conn, experiment_id=experiment_id, require_tables=False,
            )
    except (sqlite3.Error, OutcomeError, OSError, ValueError, KeyError) as exc:
        return redact_mapping({
            "exists": True,
            "verified": False,
            "outcome_schema_version": 0,
            "aggregate_only": True,
            "errors": [redact_diagnostic(f"outcome_integrity: {type(exc).__name__}: {exc}")],
        })


def list_pending_readonly(db_path: Path | str | None = None) -> dict[str, Any]:
    """Read-only list of awaiting/rescheduled/observed IPOs awaiting verified outcomes."""
    _, conn = _open_readonly_conn(db_path)
    if conn is None:
        return redact_mapping({"exists": False, "outcome_schema_version": 0, "pending": []})
    with closing(conn):
        if not _has_outcome_schema(conn):
            return redact_mapping({"exists": True, "outcome_schema_version": 0, "pending": []})
        pending = OutcomeStore._query_pending_ipos_on_conn(conn)
        return redact_mapping({
            "exists": True,
            "outcome_schema_version": OUTCOME_SCHEMA_VERSION,
            "count": len(pending),
            "pending": pending,
        })


def list_quarantined_readonly(
    db_path: Path | str | None = None,
    *,
    canonical_ipo_id: str | None = None,
    prediction_id: str | None = None,
    experiment_id: str | None = None,
    unresolved_only: bool = False,
) -> dict[str, Any]:
    """Read-only inspection of quarantined outcome submissions."""
    _, conn = _open_readonly_conn(db_path)
    if conn is None:
        return redact_mapping({"exists": False, "outcome_schema_version": 0, "quarantined": []})
    with closing(conn):
        if not _has_outcome_schema(conn):
            return redact_mapping({"exists": True, "outcome_schema_version": 0, "quarantined": []})
        qrecs = OutcomeStore._query_quarantined_on_conn(
            conn,
            canonical_ipo_id=canonical_ipo_id,
            prediction_id=prediction_id,
            experiment_id=experiment_id,
            unresolved_only=unresolved_only,
        )
        return redact_mapping({
            "exists": True,
            "outcome_schema_version": OUTCOME_SCHEMA_VERSION,
            "count": len(qrecs),
            "quarantined": [q.to_dict() for q in qrecs],
        })


def list_outcome_history_readonly(
    db_path: Path | str | None,
    canonical_ipo_id: str,
    *,
    as_of_utc: datetime | str | None = None,
) -> dict[str, Any]:
    """Read-only revision, state, and link history for a canonical IPO identity."""
    cid = F.canonical_ipo_id(canonical_ipo_id) or str(canonical_ipo_id)
    as_of_dt = cutoffs.normalize_utc(as_of_utc) if as_of_utc is not None else None
    _, conn = _open_readonly_conn(db_path)
    if conn is None:
        return redact_mapping({
            "exists": False,
            "canonical_ipo_id": cid,
            "events": [],
            "links": [],
            "quarantined": [],
        })
    with closing(conn):
        if not _has_outcome_schema(conn):
            return redact_mapping({
                "exists": True,
                "canonical_ipo_id": cid,
                "outcome_schema_version": 0,
                "events": [],
                "links": [],
                "quarantined": [],
            })
        evs = OutcomeStore._query_outcome_history_on_conn(conn, cid)
        if as_of_dt is not None:
            evs = [e for e in evs if cutoffs.normalize_utc(e.committed_at_utc) <= as_of_dt]
        links = OutcomeStore._query_links_on_conn(conn, canonical_ipo_id=cid, latest_only=False)
        qrecs = OutcomeStore._query_quarantined_on_conn(conn, canonical_ipo_id=cid)
        if as_of_dt is not None:
            visible_ids = {e.outcome_id for e in evs}
            links = [link for link in links if link.outcome_id in visible_ids
                     and cutoffs.normalize_utc(link.linked_at_utc) <= as_of_dt]
            qrecs = [q for q in qrecs if cutoffs.normalize_utc(q.quarantined_at_utc) <= as_of_dt]
        st = OutcomeStore._latest_state_in_tx(conn, cid, as_of_utc=as_of_dt)
        return redact_mapping({
            "exists": True,
            "canonical_ipo_id": cid,
            "reconciliation_state": st.state if st else None,
            "events": [e.to_dict() for e in evs],
            "links": [l.to_dict() for l in links],
            "quarantined": [q.to_dict() for q in qrecs],
        })


def get_outcome_readonly(
    db_path: Path | str | None,
    identifier: str,
    *,
    resolution_mode: str = "latest",
    as_of_utc: datetime | str | None = None,
) -> dict[str, Any] | None:
    """Read-only lookup of a canonical IPO, specific outcome event ID, or quarantine ID."""
    ident = str(identifier).strip()
    _, conn = _open_readonly_conn(db_path)
    if conn is None:
        return None
    with closing(conn):
        if not _has_outcome_schema(conn):
            return None
        bound = cutoffs.normalize_utc(as_of_utc) if as_of_utc is not None else None
        ev = OutcomeStore._query_event_on_conn(conn, ident)
        by_id = ev is not None
        if ev is None:
            ev = OutcomeStore._query_outcome_on_conn(
                conn, ident, resolution_mode=resolution_mode, as_of_utc=bound,
            )
        if ev is not None:
            if bound is not None and cutoffs.normalize_utc(ev.committed_at_utc) > bound:
                return None
            links = OutcomeStore._query_links_on_conn(conn, canonical_ipo_id=ev.canonical_ipo_id, latest_only=False)
            return redact_mapping({
                "kind": "outcome_event" if by_id else "canonical_outcome",
                **({} if by_id else {"resolution_mode": resolution_mode}),
                "event": ev.to_dict(),
                "links": [link.to_dict() for link in links if link.outcome_id == ev.outcome_id
                          and (bound is None or cutoffs.normalize_utc(link.linked_at_utc) <= bound)],
            })
        qr = OutcomeStore._query_quarantine_by_id_on_conn(conn, ident)
        if qr is not None and (bound is None or cutoffs.normalize_utc(qr.quarantined_at_utc) <= bound):
            return redact_mapping({"kind": "quarantine_record", "quarantine": qr.to_dict()})
        return None


def preview_reconcile_readonly(
    db_path: Path | str | None,
    submissions: Sequence[OutcomeSubmission],
) -> dict[str, Any]:
    """Strictly read-only dry-run reconciliation preview across candidate submissions."""
    _, conn = _open_readonly_conn(db_path)
    known: list[IssueIdentityRef] = []
    has_schema = False
    try:
        if conn is not None:
            has_schema = _has_outcome_schema(conn)
            known = OutcomeStore._collect_known_issues_in_tx(conn)
        previews: list[dict[str, Any]] = []
        for sub in submissions:
            obs = OutcomeStore._to_observations(
                sub.quotes,
                default_listing_date=sub.listing_date,
                default_issue_exchange=sub.issue_exchange,
                default_cid=sub.canonical_ipo_id,
                default_ipo_id=sub.ipo_id,
                default_name=sub.company_name,
                default_seg=sub.market_segment,
                default_symbol=sub.symbol,
                default_isin=sub.isin,
                default_open_date=sub.open_date,
                default_close_date=sub.close_date,
                default_observed_at=sub.observed_at_utc,
            )
            id_res = resolve_outcome_identity(obs, known, hint_canonical_ipo_id=sub.canonical_ipo_id)
            if not id_res.resolved or id_res.ref is None:
                previews.append({
                    "matched": False,
                    "would_action": "quarantine",
                    "quarantine_code": id_res.quarantine_code,
                    "reason": id_res.quarantine_reason,
                    "canonical_ipo_id": id_res.canonical_ipo_id,
                })
                continue
            val = validate_outcome_observations(
                id_res.ref,
                obs,
                allow_listing_date_reschedule=sub.allow_listing_date_reschedule,
                allow_unverified_secondary_fallback=sub.allow_unverified_secondary_fallback,
            )
            if not val.accepted:
                previews.append({
                    "matched": True,
                    "canonical_ipo_id": id_res.ref.canonical_ipo_id,
                    "would_action": "quarantine",
                    "quarantine_code": val.quarantine_code,
                    "reason": val.quarantine_reason,
                })
                continue
            would_action = "commit_initial"
            if conn is not None and has_schema:
                existing = OutcomeStore._query_outcome_on_conn(
                    conn, id_res.ref.canonical_ipo_id, resolution_mode="latest",
                )
                if existing is not None:
                    would_action = (
                        "idempotent_noop"
                        if existing.content_hash == val.content_hash
                        else "quarantine_conflict_or_revision_required"
                    )
            previews.append({
                "matched": True,
                "canonical_ipo_id": id_res.ref.canonical_ipo_id,
                "would_action": would_action,
                "selected_exchange": val.selected_exchange,
                "issue_price": val.issue_price,
                "px_open": val.px_open,
                "open_gain_pct": val.open_gain_pct,
                "label_status": val.label_status,
                "primary_eval_eligible": val.primary_eval_eligible,
                "content_hash": val.content_hash,
            })
        return redact_mapping({
            "dry_run": True,
            "mutated": False,
            "network_calls": 0,
            "db_exists": conn is not None,
            "previews": previews,
        })
    finally:
        if conn is not None:
            conn.close()


def export_reconciliation_aggregate_readonly(
    db_path: Path | str | None = None,
    *,
    experiment_id: str | None = None,
    aggregate_only: bool = True,
) -> dict[str, Any]:
    """Export strictly redacted aggregate outcome reconciliation telemetry (no individual rows)."""
    if not aggregate_only:
        raise ValueError("non-aggregate outcome export is prohibited to preserve private prediction records")
    diag = summarize_reconciliation_readonly(db_path, experiment_id=experiment_id)
    return redact_mapping({
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "aggregate_only": True,
        "network_calls": 0,
        "reconciliation_diagnostics": diag,
    })


def run_outcomes_demo() -> dict[str, Any]:
    """Run a complete offline end-to-end synthetic Task 08C lifecycle inside an isolated TemporaryDirectory."""
    from ipo_radar.live import backup as BK, simulation as SIM, storage as ST
    from ipo_radar.model import research_bundle_07d as RB7
    from ipo_radar.schema import LiveIPO, Sourced

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        priv = root / "private"
        ST.init_storage(config_dir=priv)
        hist, indices = SIM._make_synthetic_history_and_indices(date(2026, 11, 20))
        bdir = SIM._build_lightweight_synthetic_bundle(root / "bundle", hist, indices)
        bundle = RB7.load_and_validate_research_bundle(bdir)

        rdb = priv / "research_ledger.sqlite"
        led = FL.ProspectiveLedgerStore(rdb)
        act_dt = SIM._ist_utc(date(2026, 12, 1), 8, 0)
        exp = PR.build_experiment_from_bundle(
            bundle, experiment_id="DEMO_EXP_08C", name="Task 08C Demo", dataset_sha256="d" * 64, created_at_utc=act_dt - timedelta(hours=1),
        )
        led.register_experiment(exp, allow_existing=False)
        led.transition_experiment_status("DEMO_EXP_08C", "FROZEN", now_utc=act_dt - timedelta(minutes=10))
        led.transition_experiment_status("DEMO_EXP_08C", "ACTIVE", now_utc=act_dt)

        # Predict close + pre_listing reuse BEFORE listing
        open_d, close_d, list_d = date(2026, 12, 1), date(2026, 12, 3), date(2026, 12, 8)
        close_cut = cutoffs.compute_issue_cutoffs(open_d, close_d, list_d)["close"].cutoff_utc
        live_ipo = LiveIPO(
            ipo_id="IN_MAIN:DEMO_SYNTH_8C",
            company="Demo Synth Precision Ltd",
            market="IN_MAIN",
            status="open",
            open_date=open_d,
            close_date=close_d,
            listing_date=list_d,
            symbol="DEMOSYN",
            exchange="NSE,BSE",
            issue_size_m=4200.0,
            price_low=95.0,
            price_high=100.0,
            lot_size=150,
            fresh_issue_pct=85.0,
            sub={
                "sub_total": Sourced(14.5, "nse", close_cut, source_timestamp=close_cut),
                "sub_qib": Sourced(18.0, "nse", close_cut, source_timestamp=close_cut),
                "sub_retail": Sourced(11.2, "nse", close_cut, source_timestamp=close_cut),
            },
        )
        closing_store = FL.SQLiteClosingForecastStore(rdb)
        p_close = RB7.predict_with_research_bundle(
            bundle, live_ipo, requested_stage="close", history=hist, indices=indices,
            closing_store=closing_store, persist_close_record=True,
            prediction_time_utc=close_cut + timedelta(minutes=1),
        )
        r_close, _ = led.record_shadow_prediction(
            experiment_id="DEMO_EXP_08C",
            prediction=p_close,
            company_name=live_ipo.company,
            open_date=open_d,
            close_date=close_d,
            listing_date=list_d,
            scheduled_cutoff_utc=close_cut,
            observation_available_utc=close_cut,
            timestamp_provenance="source_and_observed",
            committed_at_utc=close_cut + timedelta(minutes=2),
        )
        p_pre = RB7.predict_with_research_bundle(
            bundle, live_ipo, requested_stage="pre_listing", history=hist, indices=indices,
            closing_store=closing_store, prediction_time_utc=SIM._ist_utc(list_d, 9, 0),
        )
        r_pre, _ = led.record_shadow_prediction(
            experiment_id="DEMO_EXP_08C",
            prediction=p_pre,
            company_name=live_ipo.company,
            open_date=open_d,
            close_date=close_d,
            listing_date=list_d,
            scheduled_cutoff_utc=SIM._ist_utc(list_d, 9, 0),
            observation_available_utc=close_cut,
            timestamp_provenance="source_and_observed",
            committed_at_utc=SIM._ist_utc(list_d, 9, 1),
        )

        # Register IPO in OutcomeStore, reconcile NSE + BSE quotes (NSE selected, BSE excluded without averaging!)
        ostore = OutcomeStore(rdb)
        ostore.register_ipo(
            canonical_ipo_id="IN_MAIN:DEMO_SYNTH_8C",
            ipo_id="IN_MAIN:DEMO_SYNTH_8C",
            company_name=live_ipo.company,
            market_segment="IN_MAIN",
            issue_exchange="NSE,BSE",
            symbol="DEMOSYN",
            isin="INE000D08C01",
            open_date=open_d,
            close_date=close_d,
            scheduled_listing_date=list_d,
            now_utc=act_dt,
        )
        avail_dt = SIM._ist_utc(list_d, 10, 0)
        nse_obs = OS.normalize_outcome_observation(
            provider="nse", provider_record_id="nse-demo-1", canonical_ipo_id="IN_MAIN:DEMO_SYNTH_8C",
            market_segment="IN_MAIN", exchange="NSE", issue_exchange="NSE,BSE", symbol="DEMOSYN", isin="INE000D08C01",
            listing_date=list_d, final_issue_price=100.0, px_open=122.0, px_high=128.0, px_low=118.0, px_close=124.0,
            source_published_utc=avail_dt, observed_at_utc=avail_dt + timedelta(minutes=2), timestamp_provenance="exchange_timestamp",
        )
        bse_obs = OS.normalize_outcome_observation(
            provider="bse", provider_record_id="bse-demo-1", canonical_ipo_id="IN_MAIN:DEMO_SYNTH_8C",
            market_segment="IN_MAIN", exchange="BSE", issue_exchange="NSE,BSE", symbol="DEMOSYN", isin="INE000D08C01",
            listing_date=list_d, final_issue_price=100.0, px_open=125.0, px_high=129.0, px_low=117.0, px_close=124.5,
            source_published_utc=avail_dt, observed_at_utc=avail_dt + timedelta(minutes=3), timestamp_provenance="exchange_timestamp",
        )
        rec_res = ostore.reconcile_observations([nse_obs, bse_obs], now_utc=avail_dt + timedelta(minutes=5))
        # Append explicit revision preserving original
        rev_obs = OS.normalize_outcome_observation(
            provider="nse", provider_record_id="nse-demo-rev", canonical_ipo_id="IN_MAIN:DEMO_SYNTH_8C",
            market_segment="IN_MAIN", exchange="NSE", issue_exchange="NSE,BSE", symbol="DEMOSYN", isin="INE000D08C01",
            listing_date=list_d, final_issue_price=100.0, px_open=123.0, px_high=128.0, px_low=118.0, px_close=124.0,
            source_published_utc=avail_dt, observed_at_utc=avail_dt + timedelta(hours=1), timestamp_provenance="exchange_timestamp",
        )
        rev_res = ostore.revise_outcome(
            [rev_obs],
            canonical_ipo_id="IN_MAIN:DEMO_SYNTH_8C",
            supersedes_outcome_id=rec_res.event.outcome_id,
            revision_reason="Official exchange auction open price tick correction",
            now_utc=avail_dt + timedelta(hours=1, minutes=5),
        )
        ver = ostore.verify_integrity()
        bak = BK.create_private_backup(config_dir=priv)
        rst = BK.verify_backup_restore(config_dir=priv, backup_bundle=priv / "backups" / bak["bundle_name"])
        diag = ostore.build_reconciliation_diagnostics(experiment_id="DEMO_EXP_08C")

        return redact_mapping({
            "synthetic_demo_only": True,
            "network_calls": 0,
            "integrity_verified": bool(ver["verified"] and rst["verified"]),
            "initial_gain_pct": rec_res.event.open_gain_pct if rec_res.event else None,
            "revised_gain_pct": rev_res.event.open_gain_pct if rev_res.event else None,
            "selected_exchange": rec_res.event.selected_exchange if rec_res.event else None,
            "secondary_exchange_excluded": rec_res.event.secondary_exchange_excluded if rec_res.event else None,
            "history_events": len(ostore.list_outcome_history("IN_MAIN:DEMO_SYNTH_8C")),
            "backup_bundle": bak["bundle_name"],
            "diagnostics": diag,
        })
