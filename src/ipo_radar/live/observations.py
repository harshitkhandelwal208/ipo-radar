"""Independent provider observations; deliberately has no forecasting entry point.

Adapter results are never merged or used to fill another provider's gaps. Only
explicit, fresh provider timestamps qualify; local acquisition time is separate.
"""
from __future__ import annotations

import hashlib
import json
import math
import uuid
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ipo_radar.live import _http, chittorgarh, nse, provider_verify
from ipo_radar.live.collection import LiveCollectionDisabledError
from ipo_radar.model import cutoffs
from ipo_radar.redact import redact_diagnostic
from ipo_radar.schema import LiveIPO, SUB_COLS

PARSER_VERSION = "08g.3-observation-v1"
SCOPES = {"nse": "nse_single_exchange", "chittorgarh": "consolidated"}


def _aware(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("observation timestamps must be timezone-aware")
    return value.astimezone(timezone.utc)


def prepare_provider_rows(
    provider: str, ipos: Sequence[LiveIPO], *, observed_at: datetime,
    stale_threshold_seconds: float = provider_verify.DEFAULT_STALE_OBSERVATION_SECONDS,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Validate each category independently, retaining exact provider identity."""
    now = _aware(observed_at)
    scope = SCOPES[provider]
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    segments = {"IN_MAIN": 0, "IN_SME": 0, "OTHER": 0, "BSE_ONLY": 0}
    for ipo in ipos:
        today = now.astimezone(cutoffs.IST).date()
        is_active = ipo.status == "open" or (
            ipo.open_date is not None and ipo.close_date is not None
            and ipo.open_date <= today <= ipo.close_date)
        segments[ipo.market if ipo.market in segments else "OTHER"] += 1
        if ipo.exchange.strip().upper() == "BSE":
            segments["BSE_ONLY"] += 1
        for category in SUB_COLS:
            value = ipo.sub.get(category)
            reason = ""
            source_time = None
            if not str(ipo.ipo_id).strip() or not ipo.company.strip():
                reason = "missing_identity"
            elif value is None or value.value is None:
                reason = "missing_value"
            elif isinstance(value.value, bool) or not isinstance(value.value, (int, float)) or not math.isfinite(float(value.value)) or float(value.value) < 0:
                reason = "invalid_value"
            elif value.unit != "x":
                reason = "unsupported_unit"
            elif value.source != provider:
                reason = "source_mismatch"
            elif value.source_timestamp is None:
                reason = "missing_source_timestamp"
            else:
                try:
                    source_time = _aware(value.source_timestamp)
                except ValueError:
                    reason = "invalid_source_timestamp"
                if source_time is not None:
                    if source_time > now:
                        reason = "future_source_timestamp"
                    elif (now - source_time).total_seconds() > stale_threshold_seconds:
                        reason = "stale_source_timestamp"
            if reason:
                rejected.append({"ipo_id": ipo.ipo_id, "category": category,
                                 "is_active": is_active, "missing_reason": reason})
                continue
            identity = {"provider": provider, "provider_ipo_id": ipo.ipo_id,
                        "exchange_id": ipo.exchange_id, "exchange": ipo.exchange,
                        "segment": ipo.market, "company": ipo.company,
                        "open_date": ipo.open_date.isoformat() if ipo.open_date else None,
                        "close_date": ipo.close_date.isoformat() if ipo.close_date else None}
            evidence = {"identity": identity, "category": category, "value": value.value,
                        "source_timestamp": value.source_timestamp.isoformat(), "unit": value.unit,
                        "source": value.source, "note": value.note}
            fingerprint = hashlib.sha256(json.dumps(evidence, sort_keys=True).encode()).hexdigest()
            accepted.append({
                "ipo_id": ipo.ipo_id, "provider_ipo_id": ipo.ipo_id,
                "stable_identity": identity, "category": category, "value": float(value.value),
                "source_time": source_time, "original_source_timestamp": value.source_timestamp.isoformat(),
                "available_at_utc": now.isoformat(), "semantic_scope": scope,
                "exchange": ipo.exchange, "exchange_id": ipo.exchange_id, "segment": ipo.market,
                "unit": value.unit, "source": value.source,
                "timestamp_provenance": "provider_explicit", "denominator_scope": "provider_reported_unreconciled",
                "anchor_scope": "unknown", "consolidation_scope": scope,
                "parser_version": PARSER_VERSION, "schema_version": 1,
                "source_fingerprint": fingerprint, "observation_mode": "MODE_C_OBSERVATION_ONLY",
                "payload": {**evidence, "quantity_bid": None, "quantity_offered": None,
                            "quantity_missing_reason": "not_exposed_by_adapter",
                            "metadata": {key: getattr(ipo, key) for key in
                                         ("lot_size", "issue_size_m", "price_low", "price_high", "fresh_issue_pct")}},
                "provenance": dict(ipo.provenance),
            })
    reasons: dict[str, int] = {}
    for row in rejected:
        reasons[row["missing_reason"]] = reasons.get(row["missing_reason"], 0) + 1
    return accepted, {"ipo_count": len(ipos), "accepted_rows": len(accepted),
                      "rejected_rows": len(rejected), "rejection_reasons": reasons,
                      "missing_categories": rejected, "segments": segments,
                      "coverage_scope": scope, "bse_only_supported": provider == "chittorgarh"}


def collect_observations(
    *, live: bool = False, config_dir: Path | str | None = None,
    db_path: Path | str | None = None, provider: str = "all",
    providers: Mapping[str, Callable[[], list[LiveIPO]]] | None = None,
    now_utc: datetime | None = None, clock: Callable[[], datetime] | None = None,
    stale_threshold_seconds: float = provider_verify.DEFAULT_STALE_OBSERVATION_SECONDS,
) -> dict[str, Any]:
    """Collect and persist each source independently under the primary poll lock.

    Supplying providers allows isolated, offline tests. Production networking
    requires explicit live authorization, independently of forecasting readiness.
    """
    from ipo_radar.live import observation_store
    from ipo_radar.live.runtime import SchedulerRuntimeLock, lock_file_path

    if provider not in (*SCOPES, "all"):
        raise ValueError("provider must be nse, chittorgarh, or all")
    if not math.isfinite(stale_threshold_seconds) or stale_threshold_seconds <= 0:
        raise ValueError("stale threshold must be finite and positive")
    if providers is None and not live:
        raise LiveCollectionDisabledError("observation collection requires explicit live authorization")
    read_clock = clock or (lambda: datetime.now(timezone.utc))
    now = _aware(now_utc or read_clock())
    request_count = [0]
    def real_fetch(name: str) -> list[LiveIPO]:
        def counted_request(request: Any) -> None:
            request_count[0] += 1
        with _http.make_client() as client:
            client.event_hooks["request"].append(counted_request)
            if name == "nse":
                return nse.fetch(client=client, today=now.astimezone(cutoffs.IST).date())
            return chittorgarh.fetch(client=client)
    fetchers = dict(providers) if providers is not None else {
        "nse": lambda: real_fetch("nse"), "chittorgarh": lambda: real_fetch("chittorgarh"),
    }
    if set(fetchers) - set(SCOPES):
        raise ValueError("only nse and chittorgarh observation providers are supported")
    if provider != "all":
        fetchers = {provider: fetchers[provider]}
    if not fetchers:
        raise ValueError("at least one observation provider is required")
    if db_path is None and config_dir is not None:
        db_path = Path(config_dir) / "observation_store.sqlite"
    results: dict[str, Any] = {}
    with SchedulerRuntimeLock(lock_file_path(config_dir), worker_label="observations"):
        for name, fetch in fetchers.items():
            failure = ""
            state = "HEALTHY"
            try:
                ipos = fetch()
                observed_at = _aware(now_utc or read_clock())
                rows, coverage = prepare_provider_rows(name, ipos, observed_at=observed_at,
                                                      stale_threshold_seconds=stale_threshold_seconds)
                coverage["acquisition_mode"] = "injected_provider" if providers is not None else "live_http"
                stats = {} if providers is not None else (
                    nse.last_fetch_stats() if name == "nse" else chittorgarh.last_fetch_stats())
                coverage["adapter_stats"] = stats
                problems = {row["missing_reason"] for row in coverage["missing_categories"]
                            if row["is_active"]} - {"missing_value"}
                for row in rows:
                    row["acquisition_mode"] = "injected_provider" if providers is not None else "live_http"
                if "stale_source_timestamp" in problems:
                    state = "STALE"
                elif problems or any(row["is_active"] for row in coverage["missing_categories"]) and not rows:
                    state = "INCOMPLETE"
                if state == "HEALTHY" and any(stats.get(key, 0) for key in ("parser_failures", "skipped_details", "skipped_pages")):
                    state = "INCOMPLETE"
            except Exception as exc:
                observed_at = _aware(now_utc or read_clock())
                status, failure = provider_verify._classify_exception(exc)
                state = status.upper()
                rows, coverage = prepare_provider_rows(name, [], observed_at=observed_at)
                coverage["fetch_failed"] = True
            persisted = observation_store.record_provider_cycle(
                provider=name, fetch_id=uuid.uuid4().hex, observed_at=observed_at,
                rows=rows, provider_state=state, failure_reason=redact_diagnostic(failure),
                db_path=db_path, semantic_scope=SCOPES[name], coverage_details=coverage,
            )
            results[name] = {**persisted, "state": state, "failure_reason": redact_diagnostic(failure),
                             "persisted_coverage": persisted.get("coverage"), "coverage": coverage}
    stored = [row.get("persisted_coverage") or {} for row in results.values()]
    rejected = sum(row["coverage"]["rejected_rows"] for row in results.values())
    errors = [{"provider": name, "reason": row["failure_reason"]} for name, row in results.items()
              if row["failure_reason"]]
    inserted = sum(row.get("inserted_rows", 0) for row in results.values())
    stale = sum(row["coverage"]["rejection_reasons"].get("stale_source_timestamp", 0) for row in results.values())
    missing_ts = sum(row["coverage"]["rejection_reasons"].get("missing_source_timestamp", 0) for row in results.values())
    return {"mode": "MODE_C_OBSERVATION_ONLY", "collection_mode": "MODE_C_OBSERVATION_ONLY",
            "provider": provider, "providers": results,
            "coverage": {name: row["coverage"] for name, row in results.items()},
            "inserted_rows": inserted, "observations_inserted": inserted,
            "observations_received": sum(row["coverage"]["accepted_rows"] + row["coverage"]["rejected_rows"]
                                         - row["coverage"]["rejection_reasons"].get("missing_value", 0)
                                         for row in results.values()),
            "observations_deduplicated": sum(row.get("duplicate_rows", 0) for row in stored),
            "observations_revised": sum(row.get("revision_rows", 0) for row in stored),
            "observations_rejected": rejected, "stale_observations": stale,
            "missing_timestamp_count": missing_ts, "coverage_records_written": len(results),
            "attempted_requests": len(results), "successful_requests": len(results) - len(errors),
            "failed_requests": len(errors), "request_count_scope": "provider_fetch_attempts",
            "network_calls": request_count[0] if providers is None else None,
            "network_calls_basis": "httpx_request_events" if providers is None else "injected_provider_unknown",
            "research_experiment_active": "unknown", "forecasts_generated": 0,
            "promotion_decision": "none", "errors": errors,
            "warnings": ["injected_provider_provenance" ] if providers is not None else [],
            "forecasts_emitted": 0}
