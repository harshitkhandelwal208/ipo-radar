"""Task 09A.2 IPO identity reconciliation across exchanges, filings, and legacy datasets.

Separates four distinct identity concepts in :class:`CanonicalIPOIdentity`:
- ``issuer_id``: the underlying legal entity across time and offerings.
- ``security_id``: the tradable instrument (ISIN or exchange-qualified fallback).
- ``event_id``: a specific IPO/FPO offering event (issuer + issue window).
- ``exchange_issue_ids``: exchange-scoped identifiers (NSE symbol/issue id, BSE scrip code/issue id).

Company name alone is never treated as a sufficient verified identity key.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, is_dataclass
from datetime import date, datetime
import re
from typing import Any

from ipo_radar.data.exchange_native.contracts import (
    CODE_VERSION,
    IDENTITY_STATES,
    CanonicalIPOIdentity,
    QuarantineRecord,
    deterministic_content_hash,
    ensure_aware_utc,
)
from ipo_radar.data.india import _name_related
from ipo_radar.live.keys import company_key, same_company

_LEGAL_DROP = frozenset({
    "limited",
    "ltd",
    "pvt",
    "private",
    "llp",
    "inc",
    "corp",
    "corporation",
    "co",
    "company",
    "plc",
    "ipo",
    "fpo",
    "sme",
    "bse",
    "nse",
    "withdrawn",
    "issue",
})

_GENERIC_DESCRIPTORS = frozenset({
    "manufacturing",
    "technologies",
    "technology",
    "tech",
    "businesses",
    "business",
    "solutions",
    "solution",
    "services",
    "service",
    "industries",
    "industry",
    "enterprises",
    "enterprise",
    "holdings",
    "holding",
    "international",
    "global",
    "systems",
    "system",
    "projects",
    "project",
    "infra",
    "infrastructure",
    "healthcare",
    "nutrition",
    "nutritions",
    "foods",
    "food",
    "agro",
})

_NON_ALNUM = re.compile(r"[^0-9a-z]+")
_ISIN_RE = re.compile(r"^[A-Z]{2}[A-Z0-9]{9}[0-9]$")

_SOURCE_PRIORITY = {
    "exchange_filing": 0,
    "nse": 1,
    "bse": 2,
    "audited_parquet": 3,
    "chittorgarh": 4,
    "operator_import": 5,
    "live_snapshot": 6,
}

# Documented aliases used only when caller does not supply an explicit alias table.
DOCUMENTED_ALIASES: tuple[dict[str, Any], ...] = (
    {
        "alias": "OYO",
        "aliases": ("OYO", "Oravel Stays", "PRISMOYO"),
        "canonical_name": "Oravel Stays Limited",
        "nse_symbol": "PRISMOYO",
        "market": "IN_MAIN",
        "available_at_utc": "2026-01-01T00:00:00+00:00",
    },
    {
        "alias": "Zetwerk",
        "aliases": ("Zetwerk", "Zetwerk Manufacturing Business", "Zetwerk Manufacturing Businesses"),
        "canonical_name": "Zetwerk Manufacturing Businesses Limited",
        "nse_symbol": "ZETWERK",
        "market": "IN_MAIN",
        "available_at_utc": "2026-01-01T00:00:00+00:00",
    },
)

POSTPONE_WINDOW_MAX_DAYS = 45
LISTING_DATE_TOLERANCE_DAYS = 1
CLOSE_TO_LISTING_MAX_DAYS = 21


def normalize_legal_name(name: str) -> str:
    """Normalize a company name by stripping legal-form suffixes and offering markers."""
    if not name:
        return ""
    cleaned = name.lower().replace("&", " and ")
    cleaned = re.sub(r"\bissue\s+withdrawn\b", " ", cleaned)
    tokens = [tok for tok in _NON_ALNUM.split(cleaned) if tok and tok not in _LEGAL_DROP]
    return " ".join(tokens)


def _singularize_token(token: str) -> str:
    if len(token) >= 6 and token.endswith("sses"):
        return token[:-2]
    if len(token) >= 6 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) >= 6 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def core_brand_key(name: str) -> str:
    """Fuzzy brand-root key (strips generic descriptors & plural suffixes).

    Used strictly to detect candidate/ambiguous pairs; never sufficient for ``verified``.
    """
    ck = company_key(name)
    if not ck:
        return ""
    tokens = ck.split()
    kept = [_singularize_token(tok) for tok in tokens if tok not in _GENERIC_DESCRIPTORS]
    if not kept:
        kept = [_singularize_token(tok) for tok in tokens]
    return " ".join(kept)


def _slug(text: str, *, default: str = "unknown") -> str:
    s = _NON_ALNUM.sub("_", (text or "").lower()).strip("_")
    return s[:48] if s else default


def _parse_date(val: Any) -> date | None:
    if val is None:
        return None
    if isinstance(val, float) and val != val:  # NaN
        return None
    s_raw = str(val).strip()
    if not s_raw or s_raw.lower() in {"nat", "nan", "none", "null", "<na>"}:
        return None
    if hasattr(val, "to_pydatetime"):
        try:
            dt = val.to_pydatetime()
            return dt.date() if isinstance(dt, datetime) else None
        except Exception:
            return None
    if isinstance(val, datetime):
        return val.date()
    if isinstance(val, date):
        return val
    s = s_raw
    if "T" in s or " " in s:
        head = s.split("T", 1)[0].split(" ", 1)[0]
        try:
            return date.fromisoformat(head)
        except ValueError:
            pass
    for fmt in ("%Y-%m-%d", "%d-%b-%Y", "%d-%B-%Y", "%d-%m-%Y", "%d/%m/%Y", "%Y/%m/%d"):
        try:
            return datetime.strptime(s, fmt).date()
        except ValueError:
            continue
    return None


def _normalize_market(raw: Any) -> str:
    s = str(raw or "").strip().upper()
    if s in {"IN_MAIN", "MAIN", "MAINBOARD", "EQ", "BE"}:
        return "IN_MAIN"
    if s in {"IN_SME", "SME", "SM", "ST", "EMERGE", "BSE SME", "NSE SME"}:
        return "IN_SME"
    return ""


def _parse_exchanges(raw_exchange: Any, raw_exchanges: Any, *, nse_id: str | None, bse_id: str | None) -> tuple[str, ...]:
    found: set[str] = set()
    items: list[Any] = []
    if isinstance(raw_exchanges, (list, tuple, set)):
        items.extend(raw_exchanges)
    elif raw_exchanges:
        items.append(raw_exchanges)
    if raw_exchange:
        items.append(raw_exchange)
    for item in items:
        for part in re.split(r"[,/+|\s]+", str(item).strip().upper()):
            if part in {"NSE", "BSE", "MCX-SX"}:
                found.add(part)
    if nse_id:
        found.add("NSE")
    if bse_id:
        found.add("BSE")
    return tuple(sorted(found))


def _clean_opt(val: Any, *, upper: bool = False) -> str | None:
    if val is None:
        return None
    if isinstance(val, float) and val != val:
        return None
    s = str(val).strip()
    if not s or s.lower() in {"nan", "none", "null", "<na>", "na"}:
        return None
    return s.upper() if upper else s


@dataclass(frozen=True)
class _NormalizedRecord:
    idx: int
    record_id: str
    source: str
    record_kind: str
    isin: str | None
    cin: str | None
    nse_symbol: str | None
    nse_issue_id: str | None
    bse_code: str | None
    bse_issue_id: str | None
    exchanges: tuple[str, ...]
    market: str
    issuer_name: str
    legal_name: str
    ckey: str
    core_key: str
    is_truncated_name: bool
    open_date: date | None
    close_date: date | None
    listing_date: date | None
    status: str
    is_postponed: bool
    is_withdrawn: bool
    is_quarantined_input: bool
    available_at_utc: datetime | None
    legacy_ipo_id: str | None

    @property
    def anchor_date(self) -> date | None:
        return self.open_date or self.listing_date or self.close_date

    @property
    def has_authoritative_id(self) -> bool:
        return bool(
            self.isin
            or self.cin
            or self.nse_symbol
            or self.nse_issue_id
            or self.bse_code
            or self.bse_issue_id
        )


@dataclass(frozen=True)
class _AliasRule:
    rule_id: str
    canonical_name: str
    name_keys: frozenset[str]
    legal_keys: frozenset[str]
    isin: str | None
    cin: str | None
    nse_symbol: str | None
    nse_issue_id: str | None
    bse_code: str | None
    bse_issue_id: str | None
    market: str
    available_at_utc: datetime | None

    @property
    def has_corroborating_id(self) -> bool:
        return bool(
            self.isin or self.cin or self.nse_symbol or self.nse_issue_id or self.bse_code or self.bse_issue_id
        )


def _as_mapping(item: Any) -> Mapping[str, Any]:
    if isinstance(item, Mapping):
        return item
    if is_dataclass(item):
        return asdict(item)
    raise TypeError(f"Expected Mapping or dataclass record, got {type(item).__name__}")


def _normalize_record(raw_item: Any, idx: int) -> _NormalizedRecord:
    rec = _as_mapping(raw_item)
    source = (_clean_opt(rec.get("source")) or _clean_opt(rec.get("provider")) or "unknown").lower()
    if source == "unknown" and isinstance(rec.get("sources"), (list, tuple)) and rec["sources"]:
        source = str(rec["sources"][0]).lower()
    record_kind = (_clean_opt(rec.get("record_kind")) or "issue").lower()
    if rec.get("is_correction"):
        record_kind = "correction"

    isin = _clean_opt(rec.get("isin"), upper=True)
    cin = _clean_opt(rec.get("cin"), upper=True)

    raw_exchange = _clean_opt(rec.get("exchange"), upper=True)
    raw_exchanges = rec.get("exchanges")
    sym = _clean_opt(rec.get("nse_symbol"), upper=True)
    generic_sym = _clean_opt(rec.get("symbol"), upper=True)
    bse_code = _clean_opt(rec.get("bse_code") or rec.get("scrip_code") or rec.get("bse_scrip_code"))

    # Pure numeric symbol on BSE-only rows represents BSE scrip code, not NSE symbol.
    if sym is None and generic_sym is not None:
        if raw_exchange == "BSE" and generic_sym.isdigit():
            if bse_code is None:
                bse_code = generic_sym
        else:
            sym = generic_sym

    nse_issue_id = _clean_opt(rec.get("nse_issue_id"), upper=True)
    bse_issue_id = _clean_opt(rec.get("bse_issue_id"), upper=True)
    ex_issue_id = _clean_opt(rec.get("exchange_issue_id") or rec.get("exchange_id"), upper=True)
    if ex_issue_id:
        if raw_exchange == "BSE" and bse_issue_id is None:
            bse_issue_id = ex_issue_id
        elif raw_exchange == "NSE" and nse_issue_id is None:
            nse_issue_id = ex_issue_id

    exchanges = _parse_exchanges(
        raw_exchange,
        raw_exchanges,
        nse_id=sym or nse_issue_id,
        bse_id=bse_code or bse_issue_id,
    )
    market = _normalize_market(rec.get("market") or rec.get("segment") or rec.get("series"))
    issuer_name = (
        _clean_opt(rec.get("issuer_name"))
        or _clean_opt(rec.get("company"))
        or _clean_opt(rec.get("companyName"))
        or _clean_opt(rec.get("name"))
        or ""
    )
    legal_name = normalize_legal_name(issuer_name)
    ckey = company_key(issuer_name)
    core_key = core_brand_key(issuer_name)
    is_truncated = issuer_name.rstrip().endswith("...")

    open_date = _parse_date(rec.get("open_date") or rec.get("issueStartDate") or rec.get("ipoStartDate"))
    close_date = _parse_date(rec.get("close_date") or rec.get("issueEndDate") or rec.get("ipoEndDate"))
    listing_date = _parse_date(rec.get("listing_date") or rec.get("listing"))
    status = (_clean_opt(rec.get("status") or rec.get("issue_status")) or "").lower()
    is_postponed = bool(rec.get("is_postponed") or rec.get("postponed")) or status in {
        "postponed",
        "rescheduled",
        "revised",
        "deferred",
    }
    is_withdrawn = (
        bool(rec.get("is_withdrawn"))
        or status in {"withdrawn", "cancelled", "canceled"}
        or "withdrawn" in issuer_name.lower()
    )
    is_quarantined_input = bool(rec.get("is_quarantined")) or status == "quarantined"

    ts_raw = rec.get("available_at_utc") or rec.get("decision_timestamp")
    available_at_utc = ensure_aware_utc(ts_raw, name="record.available_at_utc") if ts_raw is not None else None
    legacy_ipo_id = _clean_opt(rec.get("ipo_id"))

    rec_id = _clean_opt(rec.get("record_id"))
    if rec_id is None:
        rec_id = "rec_" + deterministic_content_hash({
            "idx": idx,
            "source": source,
            "isin": isin,
            "nse_symbol": sym,
            "bse_code": bse_code,
            "issuer_name": issuer_name,
            "open_date": open_date,
            "listing_date": listing_date,
            "legacy_ipo_id": legacy_ipo_id,
        })[:12]

    return _NormalizedRecord(
        idx=idx,
        record_id=rec_id,
        source=source,
        record_kind=record_kind,
        isin=isin,
        cin=cin,
        nse_symbol=sym,
        nse_issue_id=nse_issue_id,
        bse_code=bse_code,
        bse_issue_id=bse_issue_id,
        exchanges=exchanges,
        market=market,
        issuer_name=issuer_name,
        legal_name=legal_name,
        ckey=ckey,
        core_key=core_key,
        is_truncated_name=is_truncated,
        open_date=open_date,
        close_date=close_date,
        listing_date=listing_date,
        status=status,
        is_postponed=is_postponed,
        is_withdrawn=is_withdrawn,
        is_quarantined_input=is_quarantined_input,
        available_at_utc=available_at_utc,
        legacy_ipo_id=legacy_ipo_id,
    )


def _normalize_aliases(
    known_aliases: Mapping[str, Any] | Iterable[Mapping[str, Any]] | None,
    as_of_dt: datetime | None,
) -> tuple[list[_AliasRule], int]:
    raw_entries: list[Mapping[str, Any]] = []
    if known_aliases is None:
        raw_entries.extend(DOCUMENTED_ALIASES)
    elif isinstance(known_aliases, Mapping):
        for k, v in sorted(known_aliases.items(), key=lambda kv: str(kv[0])):
            if isinstance(v, Mapping):
                entry = dict(v)
                entry.setdefault("alias", k)
                raw_entries.append(entry)
            else:
                raw_entries.append({"alias": k, "canonical_name": str(v)})
    else:
        for item in known_aliases:
            raw_entries.append(_as_mapping(item))

    active: list[_AliasRule] = []
    filtered = 0
    for i, entry in enumerate(raw_entries):
        ts_raw = entry.get("available_at_utc") or entry.get("decision_timestamp")
        ts = ensure_aware_utc(ts_raw, name="alias.available_at_utc") if ts_raw is not None else None
        if as_of_dt is not None and ts is not None and ts > as_of_dt:
            filtered += 1
            continue

        canonical_name = _clean_opt(entry.get("canonical_name") or entry.get("target_name")) or ""
        names: list[str] = []
        for field_name in ("alias", "source_name", "canonical_name", "target_name"):
            val = _clean_opt(entry.get(field_name))
            if val:
                names.append(val)
        extra = entry.get("aliases")
        if isinstance(extra, (list, tuple, set)):
            for val in extra:
                s = _clean_opt(val)
                if s:
                    names.append(s)

        name_keys = frozenset(k for n in names for k in (company_key(n),) if k)
        legal_keys = frozenset(k for n in names for k in (normalize_legal_name(n),) if k)
        if not canonical_name and names:
            canonical_name = names[-1]

        active.append(
            _AliasRule(
                rule_id=_clean_opt(entry.get("rule_id")) or f"alias_{i}",
                canonical_name=canonical_name,
                name_keys=name_keys,
                legal_keys=legal_keys,
                isin=_clean_opt(entry.get("isin"), upper=True),
                cin=_clean_opt(entry.get("cin"), upper=True),
                nse_symbol=_clean_opt(entry.get("nse_symbol") or entry.get("symbol"), upper=True),
                nse_issue_id=_clean_opt(entry.get("nse_issue_id"), upper=True),
                bse_code=_clean_opt(entry.get("bse_code")),
                bse_issue_id=_clean_opt(entry.get("bse_issue_id"), upper=True),
                market=_normalize_market(entry.get("market")),
                available_at_utc=ts,
            )
        )
    return active, filtered


def _record_matches_alias_rule(rec: _NormalizedRecord, rule: _AliasRule) -> bool:
    if rule.market and rec.market and rule.market != rec.market:
        return False
    if rule.isin and rec.isin and rule.isin == rec.isin:
        return True
    if rule.cin and rec.cin and rule.cin == rec.cin:
        return True
    if rule.nse_issue_id and rec.nse_issue_id and rule.nse_issue_id == rec.nse_issue_id:
        return True
    if rule.bse_issue_id and rec.bse_issue_id and rule.bse_issue_id == rec.bse_issue_id:
        return True
    if rule.nse_symbol and rec.nse_symbol and rule.nse_symbol == rec.nse_symbol:
        return True
    if rule.bse_code and rec.bse_code and rule.bse_code == rec.bse_code:
        return True
    if rec.ckey and rec.ckey in rule.name_keys:
        return True
    if rec.legal_name and rec.legal_name in rule.legal_keys:
        return True
    return False


def _is_distinct_event(a: _NormalizedRecord, b: _NormalizedRecord) -> bool:
    """Return True when two records unambiguously refer to separate offering events."""
    if a.nse_issue_id and b.nse_issue_id and a.nse_issue_id != b.nse_issue_id:
        return True
    if a.bse_issue_id and b.bse_issue_id and a.bse_issue_id != b.bse_issue_id:
        return True

    # Withdrawn issue followed by a non-withdrawn relisting on a different open/anchor date.
    if a.is_withdrawn != b.is_withdrawn:
        if a.open_date and b.open_date and a.open_date != b.open_date:
            return True
        if a.anchor_date and b.anchor_date and a.anchor_date != b.anchor_date:
            return True

    # Already listed before the second offering opened -> distinct FPO / follow-on event.
    if a.listing_date and b.open_date and b.open_date > a.listing_date:
        return True
    if b.listing_date and a.open_date and a.open_date > b.listing_date:
        return True

    da, db = a.anchor_date, b.anchor_date
    if da is not None and db is not None and abs((da - db).days) > POSTPONE_WINDOW_MAX_DAYS:
        return True
    return False


def _window_relation(a: _NormalizedRecord, b: _NormalizedRecord) -> str:
    """Classify date alignment for two records not separated into distinct events.

    Returns one of: ``'exact'``, ``'compatible'``, ``'postponed'``, ``'undated'``, ``'conflict'``.
    """
    if a.anchor_date is None or b.anchor_date is None:
        return "undated"

    if a.open_date and b.open_date:
        if a.open_date == b.open_date:
            if a.listing_date and b.listing_date and abs((a.listing_date - b.listing_date).days) > LISTING_DATE_TOLERANCE_DAYS:
                return "postponed" if (a.is_postponed or b.is_postponed) else "conflict"
            if a.close_date and b.close_date and abs((a.close_date - b.close_date).days) > LISTING_DATE_TOLERANCE_DAYS:
                return "postponed" if (a.is_postponed or b.is_postponed) else "conflict"
            return "exact"
        gap = abs((a.open_date - b.open_date).days)
        if gap <= POSTPONE_WINDOW_MAX_DAYS and (a.is_postponed or b.is_postponed):
            return "postponed"
        return "conflict"

    # At least one side lacks open_date (common in legacy listing-only feeds).
    if a.listing_date and b.listing_date:
        gap = abs((a.listing_date - b.listing_date).days)
        if gap <= LISTING_DATE_TOLERANCE_DAYS:
            return "exact"
        if gap <= POSTPONE_WINDOW_MAX_DAYS and (a.is_postponed or b.is_postponed):
            return "postponed"
        return "conflict"

    # One side has open/close only, the other has listing_date only.
    with_open, with_list = (a, b) if a.open_date and b.listing_date else (b, a)
    if with_open.open_date and with_list.listing_date:
        ref = with_open.close_date or with_open.open_date
        delta = (with_list.listing_date - ref).days
        if 0 <= delta <= CLOSE_TO_LISTING_MAX_DAYS:
            return "compatible"
        return "postponed" if (a.is_postponed or b.is_postponed) else "conflict"

    return "undated"


def _fuzzy_name_match(a: _NormalizedRecord, b: _NormalizedRecord) -> bool:
    if not a.ckey or not b.ckey:
        return False
    if a.ckey == b.ckey:
        return False
    if a.open_date and b.open_date and a.market and b.market:
        if same_company(a.ckey, b.ckey, market_a=a.market, market_b=b.market, open_a=a.open_date, open_b=b.open_date):
            return True
    if _name_related(a.ckey, b.ckey) and (a.open_date == b.open_date or a.listing_date == b.listing_date):
        return True
    if a.core_key and b.core_key and a.core_key == b.core_key:
        tokens = a.core_key.split()
        if len(tokens) >= 2 or (len(tokens) == 1 and len(tokens[0]) >= 5):
            return True
    return False


def _canonical_alias_link(
    a: _NormalizedRecord,
    b: _NormalizedRecord,
    rules: list[_AliasRule],
) -> tuple[_AliasRule | None, bool]:
    for rule in rules:
        if _record_matches_alias_rule(a, rule) and _record_matches_alias_rule(b, rule):
            corroborated = rule.has_corroborating_id and any(
                (
                    (rule.isin and (a.isin == rule.isin or b.isin == rule.isin)),
                    (rule.cin and (a.cin == rule.cin or b.cin == rule.cin)),
                    (rule.nse_symbol and (a.nse_symbol == rule.nse_symbol or b.nse_symbol == rule.nse_symbol)),
                    (rule.bse_code and (a.bse_code == rule.bse_code or b.bse_code == rule.bse_code)),
                )
            )
            return rule, corroborated
    return None, False


def _evaluate_pair(
    a: _NormalizedRecord,
    b: _NormalizedRecord,
    alias_rules: list[_AliasRule],
) -> tuple[int, str, bool, _AliasRule | None] | None:
    """Return ``(tier, method, is_fuzzy, alias_rule)`` if records belong to one event cluster."""
    if _is_distinct_event(a, b):
        return None

    win = _window_relation(a, b)

    # Priority 1: Exact ISIN or CIN match.
    if a.isin and b.isin and a.isin == b.isin:
        method = "isin_postponed_window" if win == "postponed" else "isin"
        return (1, method, False, None)
    if a.cin and b.cin and a.cin == b.cin:
        method = "cin_postponed_window" if win == "postponed" else "cin"
        return (1, method, False, None)

    # Priority 2: Exchange-scoped identifiers.
    if a.nse_issue_id and b.nse_issue_id and a.nse_issue_id == b.nse_issue_id:
        return (2, "nse_issue_id", False, None)
    if a.bse_issue_id and b.bse_issue_id and a.bse_issue_id == b.bse_issue_id:
        return (2, "bse_issue_id", False, None)
    if a.bse_code and b.bse_code and a.bse_code == b.bse_code and win in {"exact", "compatible", "postponed", "conflict"}:
        return (2, "bse_code_open_date" if a.open_date == b.open_date else "bse_code_window", False, None)
    if a.nse_symbol and b.nse_symbol and a.nse_symbol == b.nse_symbol and win in {"exact", "compatible", "postponed", "conflict"}:
        return (2, "nse_symbol_window", False, None)

    # Priority 3: Documented alias map with compatible dates and market.
    rule, corroborated = _canonical_alias_link(a, b, alias_rules)
    if rule is not None and win in {"exact", "compatible", "postponed"}:
        if not (a.market and b.market and a.market != b.market):
            method = "documented_alias_with_id" if corroborated else "documented_alias"
            return (3, method, False, rule)

    # Priority 4: Exact normalized legal name / company_key with compatible dates & market.
    if win in {"exact", "compatible"} and not (a.market and b.market and a.market != b.market):
        if (a.legal_name and a.legal_name == b.legal_name) or (a.ckey and a.ckey == b.ckey):
            return (4, "normalized_name_date", False, None)

    # Priority 5: Fuzzy/prefix/morphological name match with compatible dates & market (never verified).
    if win in {"exact", "compatible"} and not (a.market and b.market and a.market != b.market):
        if _fuzzy_name_match(a, b):
            return (5, "fuzzy_name_date", True, None)

    return None


def _same_issuer_across_events(
    members_a: list[_NormalizedRecord],
    members_b: list[_NormalizedRecord],
    alias_rules: list[_AliasRule],
) -> bool:
    """Return True when two distinct IPO/FPO event clusters belong to the same legal issuer."""
    isins_a = {r.isin for r in members_a if r.isin}
    isins_b = {r.isin for r in members_b if r.isin}
    if isins_a and isins_b:
        if isins_a & isins_b:
            return True
        # Distinct confirmed ISINs can still belong to the same CIN, otherwise distinct securities/issuers.
        cins_a = {r.cin for r in members_a if r.cin}
        cins_b = {r.cin for r in members_b if r.cin}
        return bool(cins_a and cins_b and (cins_a & cins_b))

    cins_a = {r.cin for r in members_a if r.cin}
    cins_b = {r.cin for r in members_b if r.cin}
    if cins_a and cins_b and (cins_a & cins_b):
        return True

    # Shared symbol across years ONLY when issuer name or active alias also agrees (guards reused symbols).
    syms_a = {r.nse_symbol for r in members_a if r.nse_symbol} | {r.bse_code for r in members_a if r.bse_code}
    syms_b = {r.nse_symbol for r in members_b if r.nse_symbol} | {r.bse_code for r in members_b if r.bse_code}
    for ra in members_a:
        for rb in members_b:
            rule, _ = _canonical_alias_link(ra, rb, alias_rules)
            if rule is not None:
                return True
    if syms_a and syms_b and not (syms_a & syms_b):
        return False
    for ra in members_a:
        for rb in members_b:
            if syms_a & syms_b:
                if (ra.ckey and rb.ckey and (ra.ckey == rb.ckey or _name_related(ra.ckey, rb.ckey))) or (
                    ra.core_key and ra.core_key == rb.core_key
                ):
                    return True
                continue
            if ra.is_truncated_name or rb.is_truncated_name:
                continue
            if ra.legal_name and rb.legal_name and ra.legal_name == rb.legal_name and len(ra.legal_name.split()) >= 2:
                if not (ra.market and rb.market and ra.market != rb.market):
                    return True
    return False


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if ra < rb:
            self.parent[rb] = ra
        else:
            self.parent[ra] = rb
        return True


def _pick_preferred_record(members: list[_NormalizedRecord]) -> _NormalizedRecord:
    return min(
        members,
        key=lambda r: (
            _SOURCE_PRIORITY.get(r.source, 99),
            0 if r.isin else 1,
            0 if r.nse_symbol or r.bse_code else 1,
            0 if not r.is_truncated_name else 1,
            r.record_id,
        ),
    )


def _select_schedule(members: list[_NormalizedRecord]) -> tuple[date | None, date | None, date | None, list[dict[str, Any]]]:
    """Select canonical open/close/listing dates, favoring post-postponement updates."""
    non_postponed = [r for r in members if not r.is_postponed]
    pool = non_postponed if non_postponed else members

    def _best_date(getter: Any) -> date | None:
        candidates = sorted(
            [r for r in pool if getter(r) is not None],
            key=lambda r: (
                0 if r.available_at_utc is None else -r.available_at_utc.timestamp(),
                _SOURCE_PRIORITY.get(r.source, 99),
                str(getter(r)),
            ),
        )
        return getter(candidates[0]) if candidates else None

    open_dt = _best_date(lambda r: r.open_date)
    close_dt = _best_date(lambda r: r.close_date)
    list_dt = _best_date(lambda r: r.listing_date)

    history: list[dict[str, Any]] = []
    seen_windows: set[tuple[str, str, str, bool]] = set()
    for r in members:
        key = (
            r.open_date.isoformat() if r.open_date else "",
            r.close_date.isoformat() if r.close_date else "",
            r.listing_date.isoformat() if r.listing_date else "",
            r.is_postponed,
        )
        if any(key[:3]) and key not in seen_windows:
            seen_windows.add(key)
            history.append({
                "open_date": key[0] or None,
                "close_date": key[1] or None,
                "listing_date": key[2] or None,
                "postponed": r.is_postponed,
                "source": r.source,
            })
    return open_dt, close_dt, list_dt, history


def _inspect_cluster_conflicts(
    members: list[_NormalizedRecord],
    edges: list[tuple[int, str, bool, _AliasRule | None]],
) -> tuple[list[str], list[str]]:
    conflicts: list[str] = []
    details: list[str] = []

    isins = sorted({r.isin for r in members if r.isin})
    if len(isins) > 1:
        conflicts.append("conflicting_isin")
        details.append(f"multiple ISINs: {', '.join(isins)}")

    bad_isins = [r.isin for r in members if r.isin and not _ISIN_RE.match(r.isin)]
    if bad_isins:
        conflicts.append("invalid_isin_format")
        details.append(f"malformed ISIN: {', '.join(sorted(set(bad_isins)))}")

    markets = sorted({r.market for r in members if r.market})
    if len(markets) > 1:
        conflicts.append("conflicting_market")
        details.append(f"multiple markets: {', '.join(markets)}")

    nse_syms = sorted({r.nse_symbol for r in members if r.nse_symbol})
    alias_covered_syms = {
        edge[3].nse_symbol for edge in edges if edge[3] is not None and edge[3].nse_symbol
    }
    if len(nse_syms) > 1 and not (set(nse_syms) <= alias_covered_syms):
        conflicts.append("conflicting_symbol")
        details.append(f"multiple NSE symbols: {', '.join(nse_syms)}")

    bse_codes = sorted({r.bse_code for r in members if r.bse_code})
    if len(bse_codes) > 1:
        conflicts.append("conflicting_bse_code")
        details.append(f"multiple BSE codes: {', '.join(bse_codes)}")

    # Date conflicts on non-postponed records in the same cluster.
    non_postponed = [r for r in members if not r.is_postponed]
    open_dates = sorted({r.open_date for r in non_postponed if r.open_date is not None})
    if len(open_dates) > 1:
        conflicts.append("conflicting_dates")
        details.append(f"multiple open_dates: {', '.join(d.isoformat() for d in open_dates)}")

    list_dates = sorted({r.listing_date for r in non_postponed if r.listing_date is not None})
    if len(list_dates) > 1 and (list_dates[-1] - list_dates[0]).days > LISTING_DATE_TOLERANCE_DAYS:
        if "conflicting_dates" not in conflicts:
            conflicts.append("conflicting_dates")
        details.append(f"listing_dates disagree: {', '.join(d.isoformat() for d in list_dates)}")

    return conflicts, details


def reconcile_identities(
    records: Iterable[Mapping[str, Any] | Any],
    *,
    known_aliases: Mapping[str, Any] | Iterable[Mapping[str, Any]] | None = None,
    as_of_utc: datetime | str | None = None,
) -> tuple[list[CanonicalIPOIdentity], list[QuarantineRecord], dict[str, Any]]:
    """Deterministically reconcile raw IPO records into separated issuer/security/event identities.

    Parameters
    ----------
    records:
        Iterable of record mappings or dataclasses (from NSE, BSE, Chittorgarh, filings, or parquet).
    known_aliases:
        Optional alias/correction mapping or sequence. When ``None``, :data:`DOCUMENTED_ALIASES`
        is used. Entries carrying ``available_at_utc`` / ``decision_timestamp`` are filtered strictly
        ``<= as_of_utc``.
    as_of_utc:
        Optional point-in-time cutoff. Records or alias corrections arriving strictly after
        ``as_of_utc`` are excluded so future corrections cannot retroactively alter earlier cutoffs.
    """
    as_of_dt = ensure_aware_utc(as_of_utc, name="as_of_utc") if as_of_utc is not None else None
    alias_rules, filtered_future_aliases = _normalize_aliases(known_aliases, as_of_dt)

    raw_list = list(records)
    normalized_all: list[_NormalizedRecord] = []
    filtered_future_records = 0

    for idx, item in enumerate(raw_list):
        rec = _normalize_record(item, idx)
        if as_of_dt is not None and rec.available_at_utc is not None and rec.available_at_utc > as_of_dt:
            filtered_future_records += 1
            continue
        if rec.record_kind in {"alias", "correction", "alias_correction"}:
            # Alias/correction metadata records passed in stream act as alias rules if not filtered out.
            continue
        normalized_all.append(rec)

    # Sort deterministically so output does not depend on input row order.
    normalized_all.sort(
        key=lambda r: (
            r.open_date.isoformat() if r.open_date else "9999-99-99",
            r.listing_date.isoformat() if r.listing_date else "9999-99-99",
            r.isin or "",
            r.nse_symbol or "",
            r.bse_code or "",
            r.ckey or "",
            _SOURCE_PRIORITY.get(r.source, 99),
            r.record_id,
        )
    )

    n = len(normalized_all)
    uf = _UnionFind(n)
    tier123_edges: list[tuple[int, int, int, str, bool, _AliasRule | None]] = []
    name_edges_raw: list[tuple[int, int, int, str, bool, _AliasRule | None]] = []

    pair_buckets: dict[tuple[str, Any], list[int]] = {}
    for i, r in enumerate(normalized_all):
        for bkey, bval in (
            ("isin", r.isin),
            ("cin", r.cin),
            ("nse_id", r.nse_issue_id),
            ("bse_id", r.bse_issue_id),
            ("bse_code", r.bse_code),
            ("nse_sym", r.nse_symbol),
            ("legal", r.legal_name),
            ("ckey", r.ckey),
            ("core", r.core_key),
            ("open", r.open_date),
            ("list", r.listing_date),
        ):
            if bval:
                pair_buckets.setdefault((bkey, bval), []).append(i)
        if r.ckey:
            toks = r.ckey.split()
            if len(toks) >= 2:
                pair_buckets.setdefault(("prefix2", f"{toks[0]} {toks[1]}"), []).append(i)
            elif len(r.ckey) >= 5:
                pair_buckets.setdefault(("prefix5", r.ckey[:5]), []).append(i)
        for r_idx, rule in enumerate(alias_rules):
            if _record_matches_alias_rule(r, rule):
                pair_buckets.setdefault(("alias", r_idx), []).append(i)

    candidate_pairs: set[tuple[int, int]] = set()
    for idxs in pair_buckets.values():
        k = len(idxs)
        if k < 2:
            continue
        for pos_a in range(k):
            ia = idxs[pos_a]
            for pos_b in range(pos_a + 1, k):
                ib = idxs[pos_b]
                candidate_pairs.add((ia, ib) if ia < ib else (ib, ia))

    undated_fuzzy_indices: set[int] = set()
    for i, j in sorted(candidate_pairs):
        ra, rb = normalized_all[i], normalized_all[j]
        res = _evaluate_pair(ra, rb, alias_rules)
        if res is not None:
            tier, method, is_fuzzy, rule = res
            if tier <= 3:
                tier123_edges.append((tier, i, j, method, is_fuzzy, rule))
            else:
                name_edges_raw.append((tier, i, j, method, is_fuzzy, rule))
        if not (ra.has_authoritative_id and rb.has_authoritative_id):
            if _window_relation(ra, rb) == "undated" and _fuzzy_name_match(ra, rb):
                undated_fuzzy_indices.add(i)
                undated_fuzzy_indices.add(j)

    # First merge exact-ID & documented-alias clusters (Tiers 1-3) so dual-listed NSE+BSE
    # records sharing an ISIN are already one cluster before Tier 4/5 collision checks.
    tier123_edges.sort(key=lambda e: (e[0], e[1], e[2]))
    for tier, i, j, method, is_fuzzy, rule in tier123_edges:
        uf.union(i, j)

    # Detect 1-to-many name collisions across DISTINCT Tier 1-3 target clusters.
    name_candidates: dict[int, list[tuple[int, int, str, bool, _AliasRule | None]]] = {i: [] for i in range(n)}
    for tier, i, j, method, is_fuzzy, rule in name_edges_raw:
        if uf.find(i) == uf.find(j):
            continue
        name_candidates[i].append((j, tier, method, is_fuzzy, rule))
        name_candidates[j].append((i, tier, method, is_fuzzy, rule))

    ambiguous_collision_indices: set[int] = set()
    for i, cands in name_candidates.items():
        if len(cands) > 1:
            target_clusters = {uf.find(j) for j, *_ in cands}
            if len(target_clusters) > 1:
                distinct_auth_ids = {
                    (
                        normalized_all[j].isin or "",
                        normalized_all[j].nse_symbol or "",
                        normalized_all[j].bse_code or "",
                    )
                    for j, *_ in cands
                    if normalized_all[j].has_authoritative_id
                }
                distinct_legal_names = {
                    normalized_all[j].legal_name
                    for j, *_ in cands
                    if normalized_all[j].legal_name
                }
                if len(distinct_auth_ids) > 1 or len(distinct_legal_names) > 1:
                    ambiguous_collision_indices.add(i)

    pair_edges: list[tuple[int, int, int, str, bool, _AliasRule | None]] = list(tier123_edges)
    for tier, i, j, method, is_fuzzy, rule in name_edges_raw:
        if i in ambiguous_collision_indices or j in ambiguous_collision_indices:
            continue
        pair_edges.append((tier, i, j, method, is_fuzzy, rule))
        uf.union(i, j)

    pair_edges.sort(key=lambda e: (e[0], e[1], e[2]))
    cluster_edges_by_root: dict[int, list[tuple[int, str, bool, _AliasRule | None]]] = {}
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(uf.find(i), []).append(i)

    for tier, i, j, method, is_fuzzy, rule in pair_edges:
        root = uf.find(i)
        cluster_edges_by_root.setdefault(root, []).append((tier, method, is_fuzzy, rule))

    # Build issuer-level clustering across event clusters using indexed candidate keys.
    roots = sorted(groups.keys())
    e_count = len(roots)
    issuer_uf = _UnionFind(e_count)
    cluster_members = [[normalized_all[idx] for idx in groups[r]] for r in roots]

    issuer_buckets: dict[tuple[str, Any], list[int]] = {}
    for c_idx, members in enumerate(cluster_members):
        for r in members:
            for bkey, bval in (
                ("isin", r.isin),
                ("cin", r.cin),
                ("nse_sym", r.nse_symbol),
                ("bse_code", r.bse_code),
                ("legal", r.legal_name),
                ("ckey", r.ckey),
                ("core", r.core_key),
            ):
                if bval:
                    issuer_buckets.setdefault((bkey, bval), []).append(c_idx)
            if r.ckey:
                toks = r.ckey.split()
                if len(toks) >= 2:
                    issuer_buckets.setdefault(("prefix2", f"{toks[0]} {toks[1]}"), []).append(c_idx)
            for r_idx, rule in enumerate(alias_rules):
                if _record_matches_alias_rule(r, rule):
                    issuer_buckets.setdefault(("alias", r_idx), []).append(c_idx)

    issuer_pairs: set[tuple[int, int]] = set()
    for c_list in issuer_buckets.values():
        uniq = sorted(set(c_list))
        m = len(uniq)
        if m < 2:
            continue
        for pa in range(m):
            ia = uniq[pa]
            for pb in range(pa + 1, m):
                issuer_pairs.add((ia, uniq[pb]))

    for a_idx, b_idx in sorted(issuer_pairs):
        if _same_issuer_across_events(cluster_members[a_idx], cluster_members[b_idx], alias_rules):
            issuer_uf.union(a_idx, b_idx)

    issuer_groups: dict[int, list[int]] = {}
    for c_idx in range(e_count):
        issuer_groups.setdefault(issuer_uf.find(c_idx), []).append(c_idx)

    # Detect reused exchange symbols across different issuer groups.
    symbol_to_issuers: dict[str, set[int]] = {}
    for iss_root, c_indices in issuer_groups.items():
        for c_idx in c_indices:
            for r in cluster_members[c_idx]:
                if r.nse_symbol:
                    symbol_to_issuers.setdefault(f"NSE:{r.nse_symbol}", set()).add(iss_root)
                if r.bse_code:
                    symbol_to_issuers.setdefault(f"BSE:{r.bse_code}", set()).add(iss_root)
    reused_symbols = {sym for sym, iss_set in symbol_to_issuers.items() if len(iss_set) > 1}

    # Assign deterministic issuer_ids per issuer group.
    issuer_id_for_cluster: dict[int, str] = {}
    for iss_root, c_indices in issuer_groups.items():
        all_recs = [r for c_idx in c_indices for r in cluster_members[c_idx]]
        pref = _pick_preferred_record(all_recs)
        cins = sorted({r.cin for r in all_recs if r.cin})
        isins = sorted({r.isin for r in all_recs if r.isin})
        # Prefer canonical alias name when all records share one alias rule.
        canon_name = pref.legal_name or pref.ckey or pref.issuer_name
        for r in all_recs:
            for rule in alias_rules:
                if _record_matches_alias_rule(r, rule) and rule.canonical_name:
                    canon_name = normalize_legal_name(rule.canonical_name) or canon_name
                    break
        slug = _slug(canon_name, default="issuer")
        if cins:
            issuer_id = f"issuer:cin:{cins[0]}"
        elif isins and len(isins) == 1:
            anchor = deterministic_content_hash({"canon": slug, "isin": isins[0]})[:8]
            issuer_id = f"issuer:{slug}:{anchor}"
        else:
            # Anchor using earliest event date + core identifiers so distinct issuers never collide.
            earliest = min((r.anchor_date.isoformat() for r in all_recs if r.anchor_date), default="undated")
            anchor = deterministic_content_hash({
                "canon": slug,
                "earliest": earliest,
                "syms": sorted({r.nse_symbol or r.bse_code or "" for r in all_recs}),
            })[:8]
            issuer_id = f"issuer:{slug}:{anchor}"
        for c_idx in c_indices:
            issuer_id_for_cluster[c_idx] = issuer_id

    identities: list[CanonicalIPOIdentity] = []
    quarantines: list[QuarantineRecord] = []
    seen_event_ids: set[str] = set()
    decision_ts_default = as_of_dt.isoformat() if as_of_dt is not None else None
    quarantine_ts_default = decision_ts_default or "1970-01-01T00:00:00+00:00"

    for c_idx, root in enumerate(roots):
        members = cluster_members[c_idx]
        member_indices = set(groups[root])
        edges = cluster_edges_by_root.get(root, [])
        pref = _pick_preferred_record(members)
        issuer_id = issuer_id_for_cluster[c_idx]

        conflicts, conflict_details = _inspect_cluster_conflicts(members, edges)
        is_ambiguous_collision = bool(member_indices & ambiguous_collision_indices)
        is_undated_fuzzy = bool(member_indices & undated_fuzzy_indices)
        has_quarantined_input = any(r.is_quarantined_input for r in members)

        open_dt, close_dt, list_dt, schedule_history = _select_schedule(members)
        isins = sorted({r.isin for r in members if r.isin})
        cins = sorted({r.cin for r in members if r.cin})
        nse_syms = sorted({r.nse_symbol for r in members if r.nse_symbol})
        nse_issue_ids = sorted({r.nse_issue_id for r in members if r.nse_issue_id})
        bse_codes = sorted({r.bse_code for r in members if r.bse_code})
        bse_issue_ids = sorted({r.bse_issue_id for r in members if r.bse_issue_id})
        markets = sorted({r.market for r in members if r.market})
        exchanges = tuple(sorted({ex for r in members for ex in r.exchanges}))

        # Apply canonical name from active alias rule if matched via alias.
        alias_canon = next(
            (e[3].canonical_name for e in edges if e[3] is not None and e[3].canonical_name),
            None,
        )
        issuer_name = alias_canon or pref.issuer_name
        normalized_legal = normalize_legal_name(issuer_name) or pref.legal_name
        alternate_names = tuple(
            sorted({r.issuer_name for r in members if r.issuer_name and r.issuer_name != issuer_name})
        )

        # Separated security_id and event_id.
        if len(isins) == 1 and not conflicts:
            security_id = f"sec:isin:{isins[0]}"
        elif len(isins) > 1:
            security_id = f"sec:conflict:{deterministic_content_hash(isins)[:10]}"
        elif len(bse_codes) == 1 and not nse_syms:
            security_id = f"sec:bse:{bse_codes[0]}"
        elif len(nse_syms) == 1:
            mkt_tag = markets[0] if len(markets) == 1 else "UNK"
            sym_hash = deterministic_content_hash({"sym": nse_syms[0], "issuer": issuer_id})[:6]
            security_id = f"sec:nse:{nse_syms[0]}:{mkt_tag}:{sym_hash}"
        else:
            sec_hash = deterministic_content_hash({"issuer": issuer_id, "name": normalized_legal})[:10]
            security_id = f"sec:unverified:{_slug(normalized_legal, default='sec')}:{sec_hash}"

        anchor_str = (
            open_dt.isoformat()
            if open_dt
            else (list_dt.isoformat() if list_dt else (close_dt.isoformat() if close_dt else "undated"))
        )
        evt_tag = "withdrawn" if all(r.is_withdrawn for r in members) else "issue"
        evt_payload = {
            "issuer_id": issuer_id,
            "anchor": anchor_str,
            "tag": evt_tag,
            "nse_issue_id": nse_issue_ids,
            "bse_issue_id": bse_issue_ids,
            "record_ids": [r.record_id for r in members] if anchor_str == "undated" else [],
        }
        evt_hash = deterministic_content_hash(evt_payload)[:10]
        event_id = f"evt:{anchor_str.replace('-', '')}:{evt_tag}:{evt_hash}"
        if event_id in seen_event_ids:
            evt_payload["record_ids"] = [r.record_id for r in members]
            evt_hash = deterministic_content_hash(evt_payload)[:10]
            event_id = f"evt:{anchor_str.replace('-', '')}:{evt_tag}:{evt_hash}"
        seen_event_ids.add(event_id)

        market_out = markets[0] if len(markets) == 1 else ("CONFLICT" if len(markets) > 1 else "IN_MAIN")
        canonical_ipo_id = f"ipo:{market_out}:{_slug(normalized_legal, default='unk')}:{event_id.split(':')[-1]}"

        exchange_issue_ids: dict[str, str] = {}
        if len(nse_syms) == 1:
            exchange_issue_ids["NSE_SYMBOL"] = nse_syms[0]
        if len(nse_issue_ids) == 1:
            exchange_issue_ids["NSE_ISSUE_ID"] = nse_issue_ids[0]
        if len(bse_codes) == 1:
            exchange_issue_ids["BSE_CODE"] = bse_codes[0]
        if len(bse_issue_ids) == 1:
            exchange_issue_ids["BSE_ISSUE_ID"] = bse_issue_ids[0]

        # Determine mapping_method & resolution_state strictly.
        if edges:
            best_edge = min(edges, key=lambda e: (e[0], e[1]))
            mapping_method = best_edge[1]
        elif pref.has_authoritative_id:
            if pref.isin:
                mapping_method = "single_isin"
            elif pref.nse_issue_id or pref.bse_issue_id:
                mapping_method = "single_exchange_issue_id"
            elif pref.bse_code:
                mapping_method = "single_bse_code"
            else:
                mapping_method = "single_nse_symbol"
        elif pref.anchor_date is not None:
            mapping_method = "single_name_date"
        else:
            mapping_method = "single_name_only"

        quarantine_reason: str | None = None
        if conflicts:
            resolution_state = "conflicting"
            confidence = "low"
            quarantine_reason = conflicts[0]
        elif has_quarantined_input:
            resolution_state = "quarantined"
            confidence = "low"
            quarantine_reason = "input_quarantined"
        elif is_ambiguous_collision or is_undated_fuzzy or any(e[2] for e in edges):
            resolution_state = "ambiguous"
            confidence = "low"
            if is_ambiguous_collision:
                quarantine_reason = "ambiguous_name_collision"
        elif edges:
            best_tier = min(e[0] for e in edges)
            if best_tier in {1, 2} or mapping_method == "documented_alias_with_id":
                resolution_state = "verified"
                confidence = "high"
            elif best_tier == 4 and any(r.isin or r.cin for r in members):
                resolution_state = "verified"
                confidence = "high"
            else:
                resolution_state = "candidate"
                confidence = "medium"
        else:
            # Single record cluster.
            if pref.has_authoritative_id and pref.anchor_date is not None:
                resolution_state = "verified"
                confidence = "high"
            elif pref.issuer_name and pref.anchor_date is not None:
                resolution_state = "candidate"
                confidence = "medium"
            else:
                resolution_state = "unmatched"
                confidence = "low"

        assert resolution_state in IDENTITY_STATES

        reused_hits = sorted(
            key
            for key in ([f"NSE:{s}" for s in nse_syms] + [f"BSE:{c}" for c in bse_codes])
            if key in reused_symbols
        )

        rec_timestamps = [r.available_at_utc for r in members if r.available_at_utc is not None]
        decision_ts = (
            max(rec_timestamps).isoformat()
            if rec_timestamps
            else decision_ts_default
        )

        evidence: dict[str, Any] = {
            "record_ids": [r.record_id for r in members],
            "sources": sorted({r.source for r in members}),
            "merged_record_count": len(members),
            "postponed_detected": any(r.is_postponed for r in members) or mapping_method.endswith("postponed_window"),
            "withdrawn_detected": any(r.is_withdrawn for r in members),
            "reused_symbol_detected": bool(reused_hits),
            "reused_symbols": reused_hits,
            "schedule_history": schedule_history,
        }
        if conflict_details:
            evidence["conflict_details"] = conflict_details

        identity = CanonicalIPOIdentity(
            canonical_ipo_id=canonical_ipo_id,
            issuer_id=issuer_id,
            security_id=security_id,
            event_id=event_id,
            exchange_issue_ids=exchange_issue_ids,
            isin=isins[0] if len(isins) == 1 else None,
            cin=cins[0] if len(cins) == 1 else None,
            nse_symbol=nse_syms[0] if len(nse_syms) == 1 else None,
            nse_issue_id=nse_issue_ids[0] if len(nse_issue_ids) == 1 else None,
            bse_code=bse_codes[0] if len(bse_codes) == 1 else None,
            bse_issue_id=bse_issue_ids[0] if len(bse_issue_ids) == 1 else None,
            issuer_name=issuer_name,
            normalized_legal_name=normalized_legal,
            alternate_names=alternate_names,
            open_date=open_dt.isoformat() if open_dt else None,
            close_date=close_dt.isoformat() if close_dt else None,
            listing_date=list_dt.isoformat() if list_dt else None,
            market=market_out,
            exchanges=exchanges,
            resolution_state=resolution_state,
            mapping_method=mapping_method,
            evidence=evidence,
            confidence=confidence,
            decision_timestamp=decision_ts,
            mapping_version=CODE_VERSION,
            quarantine_reason=quarantine_reason,
        )
        identities.append(identity)

        if quarantine_reason is not None:
            q_ts = decision_ts or quarantine_ts_default
            q_id = "q_id_" + deterministic_content_hash({
                "canonical_ipo_id": canonical_ipo_id,
                "reason_code": quarantine_reason,
                "record_ids": evidence["record_ids"],
            })[:12]
            detail_msg = "; ".join(conflict_details) if conflict_details else f"ambiguous/quarantined identity for {issuer_name}"
            quarantines.append(
                QuarantineRecord(
                    record_id=q_id,
                    canonical_ipo_id=canonical_ipo_id,
                    scope="identity",
                    reason_code=quarantine_reason,
                    detail=detail_msg,
                    source=",".join(evidence["sources"]),
                    quarantined_at_utc=q_ts,
                )
            )

    # Summary statistics.
    state_counts = {st: 0 for st in IDENTITY_STATES}
    method_counts: dict[str, int] = {}
    market_counts: dict[str, int] = {}
    exchange_counts: dict[str, int] = {}
    issuer_event_counts: dict[str, int] = {}

    for ident in identities:
        state_counts[ident.resolution_state] = state_counts.get(ident.resolution_state, 0) + 1
        method_counts[ident.mapping_method] = method_counts.get(ident.mapping_method, 0) + 1
        market_counts[ident.market] = market_counts.get(ident.market, 0) + 1
        ex_key = ",".join(ident.exchanges) if ident.exchanges else "unknown"
        exchange_counts[ex_key] = exchange_counts.get(ex_key, 0) + 1
        issuer_event_counts[ident.issuer_id] = issuer_event_counts.get(ident.issuer_id, 0) + 1

    summary: dict[str, Any] = {
        "input_record_count": len(raw_list),
        "considered_record_count": n,
        "filtered_future_records": filtered_future_records,
        "filtered_future_aliases": filtered_future_aliases,
        "active_alias_count": len(alias_rules),
        "resolved_identity_count": len(identities),
        "unique_issuer_count": len({ident.issuer_id for ident in identities}),
        "unique_security_count": len({ident.security_id for ident in identities}),
        "unique_event_count": len({ident.event_id for ident in identities}),
        "duplicate_records_collapsed": n - len(identities),
        "quarantine_count": len(quarantines),
        "state_counts": state_counts,
        "mapping_method_counts": dict(sorted(method_counts.items())),
        "market_counts": dict(sorted(market_counts.items())),
        "exchange_counts": dict(sorted(exchange_counts.items())),
        "reused_symbol_count": len(reused_symbols),
        "reused_symbols": sorted(reused_symbols),
        "multi_event_issuer_count": sum(1 for cnt in issuer_event_counts.values() if cnt > 1),
        "as_of_utc": as_of_dt.isoformat() if as_of_dt is not None else None,
        "content_hash": deterministic_content_hash({
            "identities": [i.to_dict() for i in identities],
            "quarantines": [q.to_dict() for q in quarantines],
        }),
    }
    return identities, quarantines, summary


__all__ = [
    "CLOSE_TO_LISTING_MAX_DAYS",
    "DOCUMENTED_ALIASES",
    "LISTING_DATE_TOLERANCE_DAYS",
    "POSTPONE_WINDOW_MAX_DAYS",
    "core_brand_key",
    "normalize_legal_name",
    "reconcile_identities",
]
