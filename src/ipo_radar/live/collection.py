"""Task 08B.1 — Data collection orchestration, rate-limiting, retry/backoff, coalescing, and snapshot ingestion.

Integrates with existing `live/merge.py`, `live/snapshots.py`, and `live/_http.py`.
In Task 08B.1, genuine network providers remain disabled (`allow_live_network=False` by default);
automated tests and simulations inject synthetic, mock, or historical-replay providers.
"""
from __future__ import annotations

import json
import os
import threading
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import httpx

from ipo_radar import config
from ipo_radar.errors import SourceError
from ipo_radar.live import _http, chittorgarh, merge, nse, snapshots
from ipo_radar.model import cutoffs, scheduler as MS
from ipo_radar.redact import redact_diagnostic, redact_mapping
from ipo_radar.schema import LiveIPO

COLLECTION_ORCHESTRATOR_VERSION = "08b.1-collection-v1"


class LiveCollectionDisabledError(RuntimeError):
    """Raised if live network collection is attempted while `allow_live_network=False`."""


class RateLimitedError(SourceError):
    """Raised when a provider returns HTTP 429 or is within its Retry-After cooldown window."""

    def __init__(self, message: str, *, retry_after_s: float | None = None) -> None:
        super().__init__(message)
        self.retry_after_s = retry_after_s


@dataclass(frozen=True)
class ProviderPolicy:
    """Per-provider rate-limit, retry, and timeout policy."""

    name: str
    min_interval_s: float = 1.0
    max_retries: int = 2
    base_backoff_s: float = 0.25
    max_backoff_s: float = 10.0
    timeout_s: float = 20.0
    is_live_network: bool = False


@dataclass(frozen=True)
class CollectionConfig:
    """Configurable polling cadence, cache/DB targets, and live-network safety guard."""

    active_poll_interval_s: float = 300.0
    idle_poll_interval_s: float = 1800.0
    allow_live_network: bool = False
    skip_when_no_active_ipo: bool = True
    state_db: Path | None = None
    cache_path: Path | None = None
    stale_after_seconds: float = 3600.0


@dataclass
class ProviderFetchResult:
    """Normalized provider fetch payload and parser/observation counts."""

    provider: str
    ipos: list[LiveIPO]
    parser_failures: int = 0
    skipped: int = 0
    rejected_observations: int = 0
    source_times: dict[tuple[str, str], datetime] = field(default_factory=dict)


@runtime_checkable
class DataProvider(Protocol):
    """Abstract provider interface for synthetic, replay, mock, or future authorized live feeds."""

    policy: ProviderPolicy

    def fetch(self, as_of_utc: datetime) -> ProviderFetchResult: ...


class SyntheticDataProvider:
    """Deterministic in-memory / callback provider for offline simulation and unit tests."""

    def __init__(
        self,
        name: str,
        fn: Callable[[datetime], ProviderFetchResult | Sequence[LiveIPO]],
        *,
        policy: ProviderPolicy | None = None,
    ) -> None:
        self.policy = policy or ProviderPolicy(name=name, min_interval_s=0.0, max_retries=2, base_backoff_s=0.0, is_live_network=False)
        self._fn = fn

    def fetch(self, as_of_utc: datetime) -> ProviderFetchResult:
        res = self._fn(as_of_utc)
        if isinstance(res, ProviderFetchResult):
            return res
        return ProviderFetchResult(provider=self.policy.name, ipos=list(res))


class ReplayDataProvider:
    """Historical/snapshot replay provider returning frozen observations <= `as_of_utc`."""

    def __init__(
        self,
        name: str,
        snapshots_db: Path,
        base_ipos: Sequence[LiveIPO],
        *,
        holidays: Sequence[Any] = (),
        policy: ProviderPolicy | None = None,
    ) -> None:
        self.policy = policy or ProviderPolicy(name=name, min_interval_s=0.0, max_retries=0, base_backoff_s=0.0, is_live_network=False)
        self._db = Path(snapshots_db)
        self._base = list(base_ipos)
        self._holidays = tuple(holidays)

    def fetch(self, as_of_utc: datetime) -> ProviderFetchResult:
        events = snapshots.read_events(as_of=as_of_utc, db_path=self._db)
        out: list[LiveIPO] = []
        for ipo in self._base:
            replayed, _ = cutoffs.replay_snapshots_as_of(
                events,
                ipo_id=ipo.ipo_id,
                market=ipo.market,
                company=ipo.company,
                as_of_utc=as_of_utc,
                symbol=ipo.symbol,
                exchange=ipo.exchange,
                open_date=ipo.open_date,
                close_date=ipo.close_date,
                allotment_date=ipo.allotment_date,
                listing_date=ipo.listing_date,
                price_low=ipo.price_low,
                price_high=ipo.price_high,
                issue_price=ipo.issue_price,
                lot_size=ipo.lot_size,
                issue_size_m=ipo.issue_size_m,
                fresh_issue_pct=ipo.fresh_issue_pct,
                holidays=self._holidays,
            )
            out.append(replayed)
        return ProviderFetchResult(provider=self.policy.name, ipos=out)


class HttpLiveProvider:
    """Authorized live provider wrapper for `nse` and `chittorgarh` (blocked unless explicitly enabled)."""

    def __init__(self, name: str, *, policy: ProviderPolicy | None = None) -> None:
        if name not in ("nse", "chittorgarh"):
            raise ValueError(f"unsupported live provider {name!r}; allowed: nse, chittorgarh")
        min_iv = max(1.0, policy.min_interval_s) if policy else max(1.0, float(_http.MIN_INTERVAL_S))
        self.policy = policy or ProviderPolicy(
            name=name,
            min_interval_s=min_iv,
            max_retries=_http.MAX_RETRIES,
            base_backoff_s=_http.RETRY_BACKOFF_S,
            max_backoff_s=_http.MAX_RETRY_AFTER_S,
            timeout_s=_http.TIMEOUT_S,
            is_live_network=True,
        )
        if self.policy.min_interval_s < 1.0:
            raise ValueError(f"live provider {name!r} requires min_interval_s >= 1.0")

    def fetch(self, as_of_utc: datetime) -> ProviderFetchResult:
        if self.policy.name == "nse":
            rows = nse.fetch()
            stats = nse.last_fetch_stats()
        else:
            rows = chittorgarh.fetch()
            stats = chittorgarh.last_fetch_stats()
        return ProviderFetchResult(
            provider=self.policy.name,
            ipos=rows,
            parser_failures=int(stats.get("parser_failures", 0)),
            skipped=int(stats.get("skipped_details", stats.get("skipped_pages", 0))),
        )


@dataclass
class ProviderHealthState:
    """Freshness and error telemetry tracked per provider."""

    name: str
    last_attempt_utc: str | None = None
    last_success_utc: str | None = None
    last_failure_utc: str | None = None
    last_error: str | None = None
    last_latency_ms: float | None = None
    consecutive_failures: int = 0
    total_attempts: int = 0
    total_successes: int = 0
    total_failures: int = 0
    rate_limit_hits: int = 0
    timeout_hits: int = 0
    rate_limited_until_utc: str | None = None
    last_row_count: int = 0
    accepted_observations: int = 0
    rejected_observations: int = 0

    def freshness_age_seconds(self, now_utc: datetime) -> float | None:
        if self.last_success_utc is None:
            return None
        last_dt = cutoffs.normalize_utc(self.last_success_utc)
        return round(max(0.0, (cutoffs.normalize_utc(now_utc) - last_dt).total_seconds()), 3)

    def to_dict(self, now_utc: datetime | None = None) -> dict[str, Any]:
        return {
            "name": self.name,
            "last_attempt_utc": self.last_attempt_utc,
            "last_success_utc": self.last_success_utc,
            "last_failure_utc": self.last_failure_utc,
            "last_error": self.last_error,
            "last_latency_ms": self.last_latency_ms,
            "consecutive_failures": self.consecutive_failures,
            "total_attempts": self.total_attempts,
            "total_successes": self.total_successes,
            "total_failures": self.total_failures,
            "rate_limit_hits": self.rate_limit_hits,
            "timeout_hits": self.timeout_hits,
            "rate_limited_until_utc": self.rate_limited_until_utc,
            "last_row_count": self.last_row_count,
            "accepted_observations": self.accepted_observations,
            "rejected_observations": self.rejected_observations,
            "freshness_age_seconds": self.freshness_age_seconds(now_utc) if now_utc is not None else None,
        }


class ProviderRateLimiter:
    """Thread-safe per-provider minimum interval and 429 cooldown tracker."""

    def __init__(
        self,
        *,
        clock: Callable[[], datetime] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._sleep = sleep_fn or time.sleep
        self._lock = threading.Lock()
        self._last_call_utc: dict[str, datetime] = {}
        self._cooldown_until_utc: dict[str, datetime] = {}

    def set_cooldown(self, provider: str, seconds: float) -> datetime:
        now = cutoffs.normalize_utc(self._clock())
        bounded = max(0.0, min(float(seconds), float(_http.MAX_RETRY_AFTER_S)))
        until = now + timedelta(seconds=bounded)
        with self._lock:
            prev = self._cooldown_until_utc.get(provider)
            if prev is None or until > prev:
                self._cooldown_until_utc[provider] = until
        return until

    def cooldown_remaining(self, provider: str) -> float:
        now = cutoffs.normalize_utc(self._clock())
        with self._lock:
            until = self._cooldown_until_utc.get(provider)
        if until is None:
            return 0.0
        return max(0.0, (until - now).total_seconds())

    def acquire(self, policy: ProviderPolicy) -> None:
        wait_s = 0.0
        with self._lock:
            now = cutoffs.normalize_utc(self._clock())
            cd_until = self._cooldown_until_utc.get(policy.name)
            if cd_until is not None and cd_until > now:
                wait_s = max(wait_s, (cd_until - now).total_seconds())
            last = self._last_call_utc.get(policy.name)
            if last is not None and policy.min_interval_s > 0:
                min_next = last + timedelta(seconds=float(policy.min_interval_s))
                if min_next > now:
                    wait_s = max(wait_s, (min_next - now).total_seconds())
            self._last_call_utc[policy.name] = now + timedelta(seconds=wait_s)
        if wait_s > 0:
            self._sleep(wait_s)


@dataclass
class CollectionCycleResult:
    """Outcome of a single collection orchestration cycle."""

    ok: bool
    skipped: bool
    skip_reason: str | None
    coalesced: bool
    outage_type: str  # none | partial | complete | disabled
    fetch_id: str
    collected_at_utc: str
    ipos: list[LiveIPO]
    snapshots_inserted: int
    accepted_observations: int
    rejected_observations: int
    cache_updated: bool
    cache_stale: bool
    stale_reason: str | None
    provider_metrics: dict[str, dict[str, Any]]
    failures: dict[str, str]
    quarantined_aliases: int = 0
    collection_started_at_utc: str = ""
    collection_completed_at_utc: str = ""

    def to_dict(self) -> dict[str, Any]:
        return redact_mapping({
            "ok": self.ok,
            "skipped": self.skipped,
            "skip_reason": self.skip_reason,
            "coalesced": self.coalesced,
            "outage_type": self.outage_type,
            "fetch_id": self.fetch_id,
            "collected_at_utc": self.collected_at_utc,
            "collection_started_at_utc": self.collection_started_at_utc or self.collected_at_utc,
            "collection_completed_at_utc": self.collection_completed_at_utc or self.collected_at_utc,
            "ipo_count": len(self.ipos),
            "snapshots_inserted": self.snapshots_inserted,
            "accepted_observations": self.accepted_observations,
            "rejected_observations": self.rejected_observations,
            "cache_updated": self.cache_updated,
            "cache_stale": self.cache_stale,
            "stale_reason": self.stale_reason,
            "provider_metrics": self.provider_metrics,
            "failures": self.failures,
            "quarantined_aliases": self.quarantined_aliases,
        })


class _InFlightCall:
    def __init__(self) -> None:
        self.event = threading.Event()
        self.result: CollectionCycleResult | None = None
        self.error: BaseException | None = None


def _count_valid_and_rejected_observations(res: ProviderFetchResult) -> tuple[int, int]:
    accepted = 0
    rejected = int(res.rejected_observations)
    for ipo in res.ipos:
        for reading in (ipo.sub or {}).values():
            if reading is None or reading.value is None:
                rejected += 1
            else:
                accepted += 1
    return accepted, rejected


def _is_timeout_exc(exc: BaseException) -> bool:
    if isinstance(exc, (TimeoutError, httpx.TimeoutException)):
        return True
    return "timeout" in str(exc).lower()


def _retry_after_from_exc(exc: BaseException) -> float | None:
    if isinstance(exc, RateLimitedError):
        return exc.retry_after_s
    if isinstance(exc, _http.HTTPStatusError) and exc.status == 429:
        return float(_http.RETRY_BACKOFF_S)
    msg = str(exc).lower()
    if "429" in msg or "rate limit" in msg:
        return float(_http.RETRY_BACKOFF_S)
    return None


class CollectionOrchestrator:
    """Coordinated, rate-limited, retry-bounded, coalescing collector for shadow inference."""

    def __init__(
        self,
        providers: Sequence[DataProvider],
        *,
        cfg: CollectionConfig | None = None,
        clock: Callable[[], datetime] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
        calendar: MS.MarketCalendar | None = None,
    ) -> None:
        self.providers = list(providers)
        self.cfg = cfg or CollectionConfig()
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._sleep = sleep_fn or time.sleep
        if calendar is not None:
            self.calendar = calendar
        elif self.cfg.state_db is not None and Path(self.cfg.state_db).resolve().parent != Path(config.CONFIG_DIR).resolve():
            self.calendar = MS.load_market_calendar(config_dir=Path(self.cfg.state_db).resolve().parent)
        else:
            self.calendar = MS.load_market_calendar()
        self.rate_limiter = ProviderRateLimiter(clock=self._clock, sleep_fn=self._sleep)
        self.health: dict[str, ProviderHealthState] = {
            p.policy.name: ProviderHealthState(name=p.policy.name) for p in self.providers
        }
        self._inflight_lock = threading.Lock()
        self._inflight: dict[str, _InFlightCall] = {}
        self._cache_lock = threading.Lock()
        self._seq = 0

    def _state_db(self) -> Path:
        return Path(self.cfg.state_db or config.STATE_DB)

    def _cache_path(self) -> Path:
        return Path(self.cfg.cache_path or (config.LIVE_CACHE / "shadow_merged.json"))

    def _next_fetch_id(self, now_utc: datetime) -> str:
        self._seq += 1
        return f"shadow-fetch-{now_utc.strftime('%Y%m%dT%H%M%S%fZ')}-{self._seq}"

    def _read_atomic_cache(self) -> dict[str, Any] | None:
        p = self._cache_path()
        if not p.exists():
            return None
        try:
            payload = json.loads(p.read_text(encoding="utf-8"))
            if not isinstance(payload, dict) or payload.get("schema_version") != merge.CACHE_SCHEMA_VERSION:
                return None
            ipos = [merge._decode(d) for d in payload.get("ipos", [])]
            fetched_at = cutoffs.normalize_utc(payload["fetched_at"]) if payload.get("fetched_at") else None
            return {"ipos": ipos, "fetched_at": fetched_at, "payload": payload}
        except Exception:
            return None

    def _write_atomic_cache(self, ipos: list[LiveIPO], *, fetched_at: datetime, metrics: dict[str, Any]) -> None:
        p = self._cache_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(f".{p.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
        content = merge.to_json(ipos, fetched_at=fetched_at, source_metrics=metrics)
        with self._cache_lock:
            try:
                with tmp.open("w", encoding="utf-8") as handle:
                    handle.write(content)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(tmp, p)
                try:
                    os.chmod(p, 0o600)
                except OSError:
                    pass
            finally:
                if tmp.exists():
                    tmp.unlink(missing_ok=True)

    def _fetch_provider_with_retries(
        self,
        provider: DataProvider,
        *,
        as_of_utc: datetime,
    ) -> tuple[ProviderFetchResult | None, str | None, dict[str, Any]]:
        pol = provider.policy
        st = self.health.setdefault(pol.name, ProviderHealthState(name=pol.name))
        if pol.is_live_network and not self.cfg.allow_live_network:
            raise LiveCollectionDisabledError(
                f"provider {pol.name!r} requires live network access which is disabled (allow_live_network=False)"
            )

        max_attempts = 1 + max(0, int(pol.max_retries))
        last_exc: BaseException | None = None
        first_req_dt: datetime | None = None
        last_req_dt: datetime | None = None
        resp_done_dt: datetime | None = None
        t0 = time.monotonic()

        for attempt in range(max_attempts):
            attempt_dt = cutoffs.normalize_utc(self._clock())
            if first_req_dt is None:
                first_req_dt = attempt_dt
            last_req_dt = attempt_dt
            st.total_attempts += 1
            st.last_attempt_utc = attempt_dt.isoformat()
            self.rate_limiter.acquire(pol)
            try:
                res = provider.fetch(as_of_utc)
                latency_ms = round((time.monotonic() - t0) * 1000.0, 2)
                acc, rej = _count_valid_and_rejected_observations(res)
                done_dt = cutoffs.normalize_utc(self._clock())
                resp_done_dt = done_dt
                st.last_success_utc = done_dt.isoformat()
                st.last_error = None
                st.last_latency_ms = latency_ms
                st.consecutive_failures = 0
                st.total_successes += 1
                st.rate_limited_until_utc = None
                st.last_row_count = len(res.ipos)
                st.accepted_observations += acc
                st.rejected_observations += rej
                return res, None, {
                    "name": pol.name,
                    "ok": True,
                    "attempts": attempt + 1,
                    "latency_ms": latency_ms,
                    "request_started_at_utc": first_req_dt.isoformat(),
                    "last_attempt_started_at_utc": last_req_dt.isoformat(),
                    "response_completed_at_utc": resp_done_dt.isoformat(),
                    "row_count": len(res.ipos),
                    "accepted_observations": acc,
                    "rejected_observations": rej,
                    "parser_failures": res.parser_failures,
                    "error": None,
                }
            except (LiveCollectionDisabledError, AttributeError, TypeError, NameError):
                raise
            except Exception as exc:
                last_exc = exc
                fail_dt = cutoffs.normalize_utc(self._clock())
                resp_done_dt = fail_dt
                st.total_failures += 1
                st.consecutive_failures += 1
                st.last_failure_utc = fail_dt.isoformat()
                st.last_error = redact_diagnostic(f"{type(exc).__name__}: {exc}")

                ra = _retry_after_from_exc(exc)
                if ra is not None:
                    st.rate_limit_hits += 1
                    until_dt = self.rate_limiter.set_cooldown(pol.name, ra)
                    st.rate_limited_until_utc = until_dt.isoformat()
                if _is_timeout_exc(exc):
                    st.timeout_hits += 1

                if attempt < max_attempts - 1:
                    delay = ra if ra is not None else min(float(pol.max_backoff_s), float(pol.base_backoff_s) * (2**attempt))
                    if delay > 0:
                        self._sleep(delay)

        latency_ms = round((time.monotonic() - t0) * 1000.0, 2)
        st.last_latency_ms = latency_ms
        err_msg = redact_diagnostic(f"{type(last_exc).__name__}: {last_exc}") if last_exc is not None else "unknown_error"
        return None, err_msg, {
            "name": pol.name,
            "ok": False,
            "attempts": max_attempts,
            "latency_ms": latency_ms,
            "request_started_at_utc": first_req_dt.isoformat() if first_req_dt else None,
            "last_attempt_started_at_utc": last_req_dt.isoformat() if last_req_dt else None,
            "response_completed_at_utc": resp_done_dt.isoformat() if resp_done_dt else None,
            "row_count": 0,
            "accepted_observations": 0,
            "rejected_observations": 0,
            "parser_failures": 0,
            "error": err_msg,
        }

    def collect(
        self,
        *,
        tracked_resolutions: Sequence[MS.IPOScheduleResolution] = (),
        force: bool = False,
        coalesce_key: str | None = None,
        event_kind: str = "observation",
    ) -> CollectionCycleResult:
        """Execute one coordinated collection cycle with duplicate request coalescing."""
        now_dt = cutoffs.normalize_utc(self._clock())
        key = coalesce_key or f"cycle:{now_dt.strftime('%Y%m%dT%H%M%S')}"

        is_leader = False
        with self._inflight_lock:
            call = self._inflight.get(key)
            if call is None:
                call = _InFlightCall()
                self._inflight[key] = call
                is_leader = True

        if not is_leader:
            call.event.wait(timeout=60.0)
            if call.error is not None:
                raise call.error
            assert call.result is not None
            res = call.result
            return CollectionCycleResult(
                ok=res.ok,
                skipped=res.skipped,
                skip_reason=res.skip_reason,
                coalesced=True,
                outage_type=res.outage_type,
                fetch_id=res.fetch_id,
                collected_at_utc=res.collected_at_utc,
                ipos=list(res.ipos),
                snapshots_inserted=res.snapshots_inserted,
                accepted_observations=res.accepted_observations,
                rejected_observations=res.rejected_observations,
                cache_updated=res.cache_updated,
                cache_stale=res.cache_stale,
                stale_reason=res.stale_reason,
                provider_metrics=dict(res.provider_metrics),
                failures=dict(res.failures),
                quarantined_aliases=res.quarantined_aliases,
                collection_started_at_utc=res.collection_started_at_utc,
                collection_completed_at_utc=res.collection_completed_at_utc,
            )

        try:
            result = self._run_collect_leader(
                now_dt=now_dt,
                tracked_resolutions=tracked_resolutions,
                force=force,
                event_kind=event_kind,
            )
            call.result = result
            return result
        except BaseException as exc:
            call.error = exc
            raise
        finally:
            call.event.set()
            with self._inflight_lock:
                if self._inflight.get(key) is call:
                    self._inflight.pop(key, None)

    def _run_collect_leader(
        self,
        *,
        now_dt: datetime,
        tracked_resolutions: Sequence[MS.IPOScheduleResolution],
        force: bool,
        event_kind: str,
    ) -> CollectionCycleResult:
        now_ist = now_dt.astimezone(cutoffs.IST)
        today_ist = now_ist.date()
        fetch_id = self._next_fetch_id(now_dt)

        if not force and self.cfg.skip_when_no_active_ipo and tracked_resolutions:
            need_poll, reason = MS.should_poll_providers(
                tracked_resolutions,
                self.calendar,
                now_utc=now_dt,
                poll_when_empty=False,
            )
            if not need_poll:
                done_skip_dt = cutoffs.normalize_utc(self._clock())
                cached = self._read_atomic_cache()
                return CollectionCycleResult(
                    ok=True,
                    skipped=True,
                    skip_reason=reason,
                    coalesced=False,
                    outage_type="none",
                    fetch_id=fetch_id,
                    collected_at_utc=done_skip_dt.isoformat(),
                    ipos=list(cached["ipos"]) if cached else [],
                    snapshots_inserted=0,
                    accepted_observations=0,
                    rejected_observations=0,
                    cache_updated=False,
                    cache_stale=False,
                    stale_reason=None,
                    provider_metrics={p.policy.name: self.health[p.policy.name].to_dict(done_skip_dt) for p in self.providers},
                    failures={},
                    collection_started_at_utc=now_dt.isoformat(),
                    collection_completed_at_utc=done_skip_dt.isoformat(),
                )

        provider_results: dict[str, ProviderFetchResult] = {}
        provider_metrics: dict[str, dict[str, Any]] = {}
        failures: dict[str, str] = {}
        all_source_times: dict[tuple[str, str], datetime] = {}
        total_acc = 0
        total_rej = 0

        for prov in self.providers:
            res, err, metric = self._fetch_provider_with_retries(prov, as_of_utc=now_dt)
            provider_metrics[prov.policy.name] = metric
            if res is not None:
                provider_results[prov.policy.name] = res
                all_source_times.update(res.source_times)
                total_acc += int(metric["accepted_observations"])
                total_rej += int(metric["rejected_observations"])
            else:
                failures[prov.policy.name] = err or "provider_failed"

        post_fetch_dt = cutoffs.normalize_utc(self._clock())
        post_fetch_ist_date = post_fetch_dt.astimezone(cutoffs.IST).date()
        db_path = self._state_db()
        # Complete outage across all configured providers
        if not provider_results:
            try:
                snapshots.record_fetch_coverage(
                    [],
                    day=post_fetch_ist_date,
                    taken_at=post_fetch_dt,
                    failures=failures,
                    fetch_id=fetch_id,
                    db_path=db_path,
                    holidays=self.calendar.holidays,
                )
            except Exception:
                pass
            done_out_dt = cutoffs.normalize_utc(self._clock())
            cached = self._read_atomic_cache()
            combined_err = redact_diagnostic("; ".join(f"{k}: {v}" for k, v in sorted(failures.items())))
            return CollectionCycleResult(
                ok=False,
                skipped=False,
                skip_reason=None,
                coalesced=False,
                outage_type="complete",
                fetch_id=fetch_id,
                collected_at_utc=done_out_dt.isoformat(),
                ipos=list(cached["ipos"]) if cached else [],
                snapshots_inserted=0,
                accepted_observations=0,
                rejected_observations=0,
                cache_updated=False,
                cache_stale=True,
                stale_reason=combined_err or "all_providers_failed",
                provider_metrics=provider_metrics,
                failures=failures,
                collection_started_at_utc=now_dt.isoformat(),
                collection_completed_at_utc=done_out_dt.isoformat(),
            )

        # Normalize & merge using existing live/merge.py rules
        nse_rows: list[LiveIPO] = []
        cg_rows: list[LiveIPO] = []
        for pname, pres in provider_results.items():
            if pname == "nse":
                nse_rows.extend(pres.ipos)
            else:
                cg_rows.extend(pres.ipos)

        merged, quarantined = merge.merge_sources_with_diagnostics(
            nse_rows,
            cg_rows,
            failures=failures,
            today=post_fetch_ist_date,
            now=post_fetch_dt,
        )
        inserted = snapshots.record(
            merged,
            day=post_fetch_ist_date,
            taken_at=post_fetch_dt,
            db_path=db_path,
            fetch_id=fetch_id,
            event_kind=event_kind,
            holidays=self.calendar.holidays,
            source_times=all_source_times or None,
        )
        snapshots.record_fetch_coverage(
            merged,
            day=post_fetch_ist_date,
            taken_at=post_fetch_dt,
            failures=failures,
            fetch_id=fetch_id,
            db_path=db_path,
            holidays=self.calendar.holidays,
        )
        merge.apply_own_snapshots(
            merged,
            snapshots.day_figures(merged, db_path=db_path, as_of=post_fetch_dt, holidays=self.calendar.holidays),
        )

        cache_updated = False
        if not failures:
            self._write_atomic_cache(merged, fetched_at=post_fetch_dt, metrics=provider_metrics)
            cache_updated = True

        done_dt = cutoffs.normalize_utc(self._clock())
        outage_type = "partial" if failures else "none"
        stale_reason = redact_diagnostic("; ".join(f"{k}: {v}" for k, v in sorted(failures.items()))) if failures else None
        return CollectionCycleResult(
            ok=True,
            skipped=False,
            skip_reason=None,
            coalesced=False,
            outage_type=outage_type,
            fetch_id=fetch_id,
            collected_at_utc=done_dt.isoformat(),
            ipos=merged,
            snapshots_inserted=inserted,
            accepted_observations=total_acc,
            rejected_observations=total_rej,
            cache_updated=cache_updated,
            cache_stale=bool(failures),
            stale_reason=stale_reason,
            provider_metrics=provider_metrics,
            failures=failures,
            quarantined_aliases=len(quarantined),
            collection_started_at_utc=now_dt.isoformat(),
            collection_completed_at_utc=done_dt.isoformat(),
        )

    def health_report(self, *, now_utc: datetime | None = None) -> dict[str, Any]:
        """Return redacted offline provider freshness & configuration diagnostics (zero network calls)."""
        now_dt = cutoffs.normalize_utc(now_utc) if now_utc is not None else cutoffs.normalize_utc(self._clock())
        db_path = self._state_db()
        cache_p = self._cache_path()
        cached = self._read_atomic_cache()
        cache_age_s: float | None = None
        if cached and cached.get("fetched_at") is not None:
            cache_age_s = round(max(0.0, (now_dt - cached["fetched_at"]).total_seconds()), 3)

        snap_info: dict[str, Any] = {"exists": db_path.exists()}
        if db_path.exists():
            try:
                snap_info["schema_version"] = snapshots.schema_version(db_path)
            except Exception as exc:
                snap_info["error"] = redact_diagnostic(f"{type(exc).__name__}: {exc}")

        return redact_mapping({
            "orchestrator_version": COLLECTION_ORCHESTRATOR_VERSION,
            "offline_only": not self.cfg.allow_live_network,
            "allow_live_network": self.cfg.allow_live_network,
            "network_calls": 0,
            "cadence": {
                "active_poll_interval_s": self.cfg.active_poll_interval_s,
                "idle_poll_interval_s": self.cfg.idle_poll_interval_s,
                "skip_when_no_active_ipo": self.cfg.skip_when_no_active_ipo,
            },
            "providers": [
                {
                    "policy": {
                        "name": p.policy.name,
                        "min_interval_s": p.policy.min_interval_s,
                        "max_retries": p.policy.max_retries,
                        "base_backoff_s": p.policy.base_backoff_s,
                        "max_backoff_s": p.policy.max_backoff_s,
                        "timeout_s": p.policy.timeout_s,
                        "is_live_network": p.policy.is_live_network,
                    },
                    "state": self.health.get(p.policy.name, ProviderHealthState(name=p.policy.name)).to_dict(now_dt),
                }
                for p in self.providers
            ],
            "snapshot_db": snap_info,
            "cache": {
                "exists": cache_p.exists(),
                "valid": cached is not None,
                "age_seconds": cache_age_s,
                "ipo_count": len(cached["ipos"]) if cached else 0,
            },
        })
