"""Task 08C — Listing outcome source abstraction & normalized observation contracts.

Provides a reusable, offline-first outcome provider interface supporting future permitted
integrations (NSE listing information, BSE listing information, official exchange announcements,
authorized historical feeds, and validated local CSV/Parquet imports) plus deterministic
synthetic providers. Live network access remains strictly disabled unless explicitly authorized.

Never reads or derives unofficial GMP listing estimates, and never persists bloated raw payloads.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import pandas as pd

from ipo_radar.data import label_audit as LA
from ipo_radar.errors import SourceError
from ipo_radar.model import cutoffs

_ISIN_RE = re.compile(r"^[A-Z]{2}[A-Z0-9]{10}$")
_VALID_LISTING_SIGNALS = frozenset({
    "observed",
    "awaiting_price_discovery",
    "rescheduled",
    "cancelled",
    "suspended",
    "unavailable",
})
SUPPORTED_LIVE_OUTCOME_CHANNELS = frozenset({
    "nse",
    "bse",
    "exchange_announcements",
    "authorized_historical",
})
ALLOWED_PROVENANCE_TAGS = frozenset({
    "exchange_timestamp",
    "source_and_observed",
    "observed_only",
    "official_announcement",
    "validated_local_import",
    "synthetic",
    "unknown_timestamp_provenance",
    "unknown",
})
_FORBIDDEN_GMP_KEYS = frozenset({"gmp", "gmp_open", "gmp_last", "gmp_pct", "gmp_pct_open", "expected_listing_gmp"})


class OutcomeProviderError(SourceError):
    """Raised on malformed, unauthorized, or policy-violating outcome provider inputs."""


class OutcomeProviderDisabledError(OutcomeProviderError):
    """Raised when a live outcome provider is queried without explicit authorization."""


def parse_strict_numeric(raw: object, field: str) -> tuple[float | None, str | None]:
    """Parse finite numeric prices/fields strictly, separating clean missingness from malformed strings/NaN/inf."""
    if raw is None or raw is pd.NA or raw is pd.NaT:
        return None, None
    if isinstance(raw, bool):
        return None, f"invalid_numeric:{field}:boolean"
    if isinstance(raw, (int, float)):
        val = float(raw)
        if not math.isfinite(val):
            return None, f"invalid_numeric:{field}:non_finite"
        return val, None
    if isinstance(raw, str):
        txt = raw.strip()
        if not txt:
            return None, None
        cleaned = txt.replace(",", "")
        try:
            val = float(cleaned)
        except ValueError:
            return None, f"invalid_numeric:{field}:malformed_string"
        if not math.isfinite(val):
            return None, f"invalid_numeric:{field}:non_finite"
        return val, None
    try:
        val = float(raw)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None, f"invalid_numeric:{field}:unconvertible"
    if not math.isfinite(val):
        return None, f"invalid_numeric:{field}:non_finite"
    return val, None


def normalize_isin(raw: object) -> tuple[str | None, str | None]:
    """Normalize 12-character ISIN string cleanly, flagging malformed non-empty strings."""
    if raw is None:
        return None, None
    txt = str(raw).strip().upper()
    if not txt:
        return None, None
    if not _ISIN_RE.match(txt):
        return txt, "invalid_isin_format"
    return txt, None


def normalize_currency_and_unit(
    currency: object,
    price_unit: object,
    *,
    market_segment: str | None = None,
) -> tuple[str, str, tuple[str, ...]]:
    """Validate currency & unit consistency (India segments enforce INR & INR unit)."""
    flags: list[str] = []
    cur = str(currency or "INR").strip().upper() or "INR"
    unit = str(price_unit or cur).strip().upper() or cur

    if market_segment in ("IN_MAIN", "IN_SME", None, ""):
        if cur != "INR":
            flags.append(f"invalid_currency:{cur}")
        if unit != "INR":
            flags.append(f"inconsistent_price_unit:{unit}")
    elif cur in ("", "UNKNOWN") or unit != cur:
        flags.append(f"invalid_currency_or_unit:{cur}/{unit}")
    return cur, unit, tuple(flags)


def compute_observation_fingerprint(payload: Mapping[str, Any]) -> str:
    """Compute canonical SHA-256 fingerprint over normalized observation attributes."""
    core = {
        "provider": str(payload.get("provider") or "").strip().lower(),
        "provider_record_id": str(payload.get("provider_record_id") or "").strip(),
        "canonical_ipo_id": payload.get("canonical_ipo_id"),
        "ipo_id": payload.get("ipo_id"),
        "company_name": payload.get("company_name"),
        "market_segment": payload.get("market_segment"),
        "exchange": str(payload.get("exchange") or "").strip().upper(),
        "issue_exchange": str(payload.get("issue_exchange") or "").strip().upper(),
        "symbol": str(payload.get("symbol") or "").strip().upper(),
        "exchange_symbols": dict(sorted((payload.get("exchange_symbols") or {}).items())),
        "isin": payload.get("isin"),
        "listing_date": payload.get("listing_date"),
        "final_issue_price": payload.get("final_issue_price"),
        "px_open": payload.get("px_open"),
        "px_high": payload.get("px_high"),
        "px_low": payload.get("px_low"),
        "px_close": payload.get("px_close"),
        "currency": str(payload.get("currency") or "INR").strip().upper(),
        "price_unit": str(payload.get("price_unit") or "INR").strip().upper(),
        "listing_state_signal": str(payload.get("listing_state_signal") or "observed"),
        "source_published_utc": payload.get("source_published_utc"),
        "observed_at_utc": payload.get("observed_at_utc"),
        "actual_outcome_available_utc": payload.get("actual_outcome_available_utc"),
        "timestamp_provenance": str(payload.get("timestamp_provenance") or ""),
        "source_ref": str(payload.get("source_ref") or ""),
        "quality_flags": list(payload.get("quality_flags") or ()),
    }
    blob = json.dumps(core, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


@dataclass(frozen=True)
class NormalizedOutcomeObservation:
    """Canonical provider-neutral listing outcome observation (no bloated raw HTML/JSON blobs)."""

    provider: str
    provider_record_id: str
    canonical_ipo_id: str | None = None
    ipo_id: str | None = None
    company_name: str | None = None
    market_segment: str | None = None
    exchange: str = ""
    issue_exchange: str = ""
    symbol: str = ""
    exchange_symbols: dict[str, str] | None = None
    isin: str | None = None
    open_date: str | None = None
    close_date: str | None = None
    listing_date: str | None = None
    scheduled_listing_utc: str | None = None
    final_issue_price: float | None = None
    px_open: float | None = None
    px_high: float | None = None
    px_low: float | None = None
    px_close: float | None = None
    currency: str = "INR"
    price_unit: str = "INR"
    listing_state_signal: str = "observed"
    source_published_utc: str | None = None
    observed_at_utc: str | None = None
    actual_outcome_available_utc: str | None = None
    timestamp_provenance: str = "source_and_observed"
    source_ref: str = ""
    quality_flags: tuple[str, ...] = ()
    obs_fingerprint: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def normalize_outcome_observation(
    *,
    provider: str,
    provider_record_id: str | None = None,
    canonical_ipo_id: str | None = None,
    ipo_id: str | None = None,
    company_name: str | None = None,
    market_segment: str | None = None,
    exchange: str = "",
    issue_exchange: str = "",
    symbol: str = "",
    exchange_symbols: Mapping[str, str] | None = None,
    isin: object = None,
    open_date: date | str | None = None,
    close_date: date | str | None = None,
    listing_date: date | str | None = None,
    scheduled_listing_utc: datetime | str | None = None,
    final_issue_price: object = None,
    px_open: object = None,
    px_high: object = None,
    px_low: object = None,
    px_close: object = None,
    currency: object = "INR",
    price_unit: object = "INR",
    listing_state_signal: str = "observed",
    source_published_utc: datetime | str | None = None,
    observed_at_utc: datetime | str | None = None,
    actual_outcome_available_utc: datetime | str | None = None,
    timestamp_provenance: str = "source_and_observed",
    source_ref: str = "",
    extra_quality_flags: Sequence[str] = (),
) -> NormalizedOutcomeObservation:
    """Validate and canonicalize raw fields into a deterministic `NormalizedOutcomeObservation`."""
    flags = list(extra_quality_flags)

    f_iss, fl_iss = parse_strict_numeric(final_issue_price, "final_issue_price")
    f_open, fl_open = parse_strict_numeric(px_open, "px_open")
    f_high, fl_high = parse_strict_numeric(px_high, "px_high")
    f_low, fl_low = parse_strict_numeric(px_low, "px_low")
    f_close, fl_close = parse_strict_numeric(px_close, "px_close")
    for fl in (fl_iss, fl_open, fl_high, fl_low, fl_close):
        if fl is not None:
            flags.append(fl)

    clean_isin, isin_flag = normalize_isin(isin)
    if isin_flag:
        flags.append(isin_flag)

    seg = str(market_segment).strip() if market_segment is not None and str(market_segment).strip() else None
    cur, unit, cu_flags = normalize_currency_and_unit(currency, price_unit, market_segment=seg)
    flags.extend(cu_flags)

    ex_toks = LA.normalize_exchange_tokens(exchange)
    ex_norm = ex_toks[0] if ex_toks else ""
    iss_ex_toks = LA.normalize_exchange_tokens(issue_exchange)
    iss_ex_norm = ",".join(iss_ex_toks)

    sym_norm = str(symbol or "").strip().upper()
    ex_syms: dict[str, str] = {}
    if exchange_symbols:
        for k, v in exchange_symbols.items():
            ktoks = LA.normalize_exchange_tokens(k)
            key = ktoks[0] if ktoks else str(k).strip().upper()
            val = str(v).strip().upper()
            if key and val:
                ex_syms[key] = val
    if sym_norm and ex_norm and ex_norm not in ex_syms:
        ex_syms[ex_norm] = sym_norm

    def _fmt_date(val: date | str | None, tag: str) -> str | None:
        if val is None or (isinstance(val, str) and not val.strip()):
            return None
        try:
            d = cutoffs.coerce_date(val)
            return d.isoformat() if d is not None else None
        except Exception:
            flags.append(f"invalid_date:{tag}")
            return None

    def _fmt_utc(val: datetime | str | None, tag: str) -> str | None:
        if val is None or (isinstance(val, str) and not val.strip()):
            return None
        try:
            return cutoffs.normalize_utc(val).isoformat()
        except Exception:
            flags.append(f"invalid_timestamp:{tag}")
            return None

    od_iso = _fmt_date(open_date, "open_date")
    cd_iso = _fmt_date(close_date, "close_date")
    ld_iso = _fmt_date(listing_date, "listing_date")
    sched_iso = _fmt_utc(scheduled_listing_utc, "scheduled_listing_utc")
    pub_iso = _fmt_utc(source_published_utc, "source_published_utc")
    obs_iso = _fmt_utc(observed_at_utc, "observed_at_utc")
    avail_iso = _fmt_utc(actual_outcome_available_utc, "actual_outcome_available_utc")

    sig = str(listing_state_signal or "observed").strip().lower()
    if sig not in _VALID_LISTING_SIGNALS:
        flags.append(f"invalid_listing_state_signal:{sig}")

    prov_name = str(provider or "").strip().lower() or "unknown"
    tp = str(timestamp_provenance or "unknown_timestamp_provenance").strip()
    dedup_flags = tuple(sorted(set(flags)))

    prelim: dict[str, Any] = {
        "provider": prov_name,
        "provider_record_id": str(provider_record_id or "").strip(),
        "canonical_ipo_id": str(canonical_ipo_id).strip() if canonical_ipo_id else None,
        "ipo_id": str(ipo_id).strip() if ipo_id else None,
        "company_name": str(company_name).strip() if company_name else None,
        "market_segment": seg,
        "exchange": ex_norm,
        "issue_exchange": iss_ex_norm,
        "symbol": sym_norm,
        "exchange_symbols": ex_syms or None,
        "isin": clean_isin,
        "open_date": od_iso,
        "close_date": cd_iso,
        "listing_date": ld_iso,
        "scheduled_listing_utc": sched_iso,
        "final_issue_price": f_iss,
        "px_open": f_open,
        "px_high": f_high,
        "px_low": f_low,
        "px_close": f_close,
        "currency": cur,
        "price_unit": unit,
        "listing_state_signal": sig,
        "source_published_utc": pub_iso,
        "observed_at_utc": obs_iso,
        "actual_outcome_available_utc": avail_iso,
        "timestamp_provenance": tp,
        "source_ref": str(source_ref or "").strip(),
        "quality_flags": dedup_flags,
    }
    fp = compute_observation_fingerprint(prelim)
    rec_id = prelim["provider_record_id"] or f"{prov_name}:{fp[:16]}"
    prelim["provider_record_id"] = rec_id
    prelim["obs_fingerprint"] = compute_observation_fingerprint(prelim)
    return NormalizedOutcomeObservation(**prelim)


@runtime_checkable
class ListingOutcomeProvider(Protocol):
    """Reusable outcome source interface separated from SQLite persistence and ML prediction."""

    @property
    def source_name(self) -> str: ...

    def fetch_outcomes(
        self,
        *,
        as_of_utc: datetime | None = None,
        symbols: Sequence[str] | None = None,
    ) -> list[NormalizedOutcomeObservation]: ...


class SyntheticOutcomeProvider:
    """Deterministic offline outcome provider for regression suites and synthetic lifecycle demos."""

    def __init__(
        self,
        source_name: str,
        items: Sequence[NormalizedOutcomeObservation] | Callable[[datetime | None], Sequence[NormalizedOutcomeObservation]],
    ) -> None:
        self._source_name = str(source_name).strip().lower()
        self._items = items

    @property
    def source_name(self) -> str:
        return self._source_name

    def fetch_outcomes(
        self,
        *,
        as_of_utc: datetime | None = None,
        symbols: Sequence[str] | None = None,
    ) -> list[NormalizedOutcomeObservation]:
        rows = list(self._items(as_of_utc)) if callable(self._items) else list(self._items)
        if not symbols:
            return rows
        want = {s.strip().upper() for s in symbols if s.strip()}
        return [
            r for r in rows
            if r.symbol.upper() in want
            or any(sym.upper() in want for sym in (r.exchange_symbols or {}).values())
        ]


class LocalFileOutcomeProvider:
    """Validated local CSV or Parquet outcome importer (never reads GMP estimates)."""

    def __init__(self, path: Path | str, *, source_name: str | None = None) -> None:
        self.path = Path(path)
        self._source_name = str(source_name or ("parquet_import" if self.path.suffix.lower() == ".parquet" else "csv_import")).lower()

    @property
    def source_name(self) -> str:
        return self._source_name

    def fetch_outcomes(
        self,
        *,
        as_of_utc: datetime | None = None,
        symbols: Sequence[str] | None = None,
    ) -> list[NormalizedOutcomeObservation]:
        if not self.path.is_file():
            raise OutcomeProviderError(f"outcome import file not found: {self.path.name}")
        df = pd.read_parquet(self.path) if self.path.suffix.lower() == ".parquet" else pd.read_csv(self.path)
        bad_gmp = sorted(c for c in df.columns if str(c).strip().lower() in _FORBIDDEN_GMP_KEYS)
        if bad_gmp:
            raise OutcomeProviderError(f"refusing outcome import containing unofficial GMP fields: {bad_gmp}")

        out: list[NormalizedOutcomeObservation] = []
        want = {s.strip().upper() for s in symbols if s.strip()} if symbols else None
        for idx, row in df.iterrows():
            rd = {k: (None if pd.isna(v) else v) for k, v in row.to_dict().items()}
            obs = normalize_outcome_observation(
                provider=str(rd.get("provider") or self._source_name),
                provider_record_id=str(rd.get("provider_record_id") or f"{self.path.name}:{idx}"),
                canonical_ipo_id=rd.get("canonical_ipo_id"),
                ipo_id=rd.get("ipo_id"),
                company_name=rd.get("company_name"),
                market_segment=rd.get("market_segment"),
                exchange=str(rd.get("exchange") or rd.get("px_exchange") or ""),
                issue_exchange=str(rd.get("issue_exchange") or ""),
                symbol=str(rd.get("symbol") or ""),
                isin=rd.get("isin"),
                open_date=rd.get("open_date"),
                close_date=rd.get("close_date"),
                listing_date=rd.get("listing_date"),
                scheduled_listing_utc=rd.get("scheduled_listing_utc"),
                final_issue_price=rd.get("final_issue_price") if "final_issue_price" in rd else rd.get("issue_price"),
                px_open=rd.get("px_open"),
                px_high=rd.get("px_high"),
                px_low=rd.get("px_low"),
                px_close=rd.get("px_close"),
                currency=rd.get("currency") or "INR",
                price_unit=rd.get("price_unit") or "INR",
                listing_state_signal=str(rd.get("listing_state_signal") or "observed"),
                source_published_utc=rd.get("source_published_utc"),
                observed_at_utc=rd.get("observed_at_utc"),
                actual_outcome_available_utc=rd.get("actual_outcome_available_utc"),
                timestamp_provenance=str(rd.get("timestamp_provenance") or "validated_local_import"),
                source_ref=str(rd.get("source_ref") or f"file:{self.path.name}#row={idx}"),
            )
            if want and obs.symbol.upper() not in want:
                continue
            if as_of_utc is not None and obs.observed_at_utc is not None:
                if cutoffs.normalize_utc(obs.observed_at_utc) > cutoffs.normalize_utc(as_of_utc):
                    continue
            out.append(obs)
        return out


class LiveExchangeOutcomeProvider:
    """Authorizable interface for NSE/BSE/announcement/historical outcome adapters (offline-disabled by default)."""

    def __init__(
        self,
        channel: str,
        *,
        allow_live_network: bool = False,
        fetch_impl: Callable[[datetime | None, Sequence[str] | None], list[NormalizedOutcomeObservation]] | None = None,
    ) -> None:
        ch = str(channel).strip().lower()
        if ch not in SUPPORTED_LIVE_OUTCOME_CHANNELS:
            raise ValueError(f"unsupported live outcome channel {channel!r}; expected {sorted(SUPPORTED_LIVE_OUTCOME_CHANNELS)}")
        self._channel = ch
        self.allow_live_network = bool(allow_live_network)
        self._fetch_impl = fetch_impl

    @property
    def source_name(self) -> str:
        return self._channel

    def fetch_outcomes(
        self,
        *,
        as_of_utc: datetime | None = None,
        symbols: Sequence[str] | None = None,
    ) -> list[NormalizedOutcomeObservation]:
        if not self.allow_live_network:
            raise OutcomeProviderDisabledError(
                f"live outcome provider {self._channel!r} disabled in offline mode (explicit authorization required)"
            )
        if self._fetch_impl is None:
            raise OutcomeProviderDisabledError(
                f"live outcome provider {self._channel!r} adapter awaiting authorized exchange endpoint integration"
            )
        return list(self._fetch_impl(as_of_utc, symbols))
