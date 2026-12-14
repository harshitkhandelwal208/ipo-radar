"""Strict offline ingestion of an operator-normalized BSE CSV, never a scraper.

Each file declares exactly one IST source session. Quantities are shares (integers)
and their ratio is recorded without inferring denominator or anchor semantics.
Availability is actual local import time; source timestamps never backdate it.
"""
from __future__ import annotations

import csv
from datetime import date, datetime, timezone
import hashlib
import io
import math
from pathlib import Path
import re
from typing import Any
from zoneinfo import ZoneInfo

from ipo_radar.live import observation_store as store
from ipo_radar.live.filing_import import _read, _source

REQUIRED_COLUMNS = {"ipo_id", "exchange_id", "segment", "category", "source_timestamp",
                    "session_date_ist", "semantic_scope", "quantity_bid", "quantity_offered",
                    "denominator_scope", "anchor_scope", "source_url"}
OPTIONAL_COLUMNS = {"company", "subscription_multiple"}
CATEGORIES = {"qib", "nii", "bnii", "snii", "rii", "total", "employee", "shareholder", "policyholder", "other"}
SCOPES = {"bse_exchange_only", "consolidated", "unknown"}
IST = ZoneInfo("Asia/Kolkata")


class BSEImportError(ValueError):
    """Malformed or unsafe local BSE evidence; the complete file is rejected."""


def _label(value: str, name: str) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > 512 or any(ord(c) < 32 for c in value):
        raise BSEImportError(f"invalid {name}")
    return value.strip()


def _quantity(value: str, name: str, *, positive: bool = False) -> int:
    if not isinstance(value, str) or not re.fullmatch(r"0|[1-9][0-9]*", value):
        raise BSEImportError(f"{name} must be an explicit integer share quantity")
    result = int(value)
    if result > 2**63 - 1 or (positive and result == 0):
        raise BSEImportError(f"{name} out of range")
    return result


def _rows(content: bytes, file_hash: str, received: datetime) -> tuple[list[dict[str, Any]], date]:
    try:
        reader = csv.DictReader(io.StringIO(content.decode("utf-8-sig"), newline=""), strict=True)
        fields = reader.fieldnames
        if not fields or len(fields) != len(set(fields)) or not REQUIRED_COLUMNS <= set(fields) or set(fields) - REQUIRED_COLUMNS - OPTIONAL_COLUMNS:
            raise BSEImportError("CSV headers must match the normalized BSE contract")
        parsed = list(reader)
    except (UnicodeDecodeError, csv.Error) as exc:
        raise BSEImportError("invalid UTF-8 CSV") from exc
    if not parsed:
        raise BSEImportError("CSV must contain at least one row")
    rows, sessions, identities, issue_identities = [], set(), set(), {}
    for number, raw in enumerate(parsed, 2):
        if None in raw or any(v is None for v in raw.values()):
            raise BSEImportError(f"CSV row {number} has missing or excess cells")
        ipo = _label(raw["ipo_id"], "ipo_id")
        exchange_id = _label(raw["exchange_id"], "exchange_id")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}", ipo) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}", exchange_id):
            raise BSEImportError("invalid explicit issue identity")
        segment, category, scope = raw["segment"], raw["category"], raw["semantic_scope"]
        if segment not in {"IN_MAIN", "IN_SME"} or category not in CATEGORIES or scope not in SCOPES:
            raise BSEImportError("invalid segment, category or semantic_scope")
        try:
            source = datetime.fromisoformat(raw["source_timestamp"].replace("Z", "+00:00"))
            if source.tzinfo is None or source.utcoffset() is None or source > received:
                raise ValueError
            session = date.fromisoformat(raw["session_date_ist"])
            if session.isoformat() != raw["session_date_ist"] or source.astimezone(IST).date() != session:
                raise ValueError
        except (ValueError, TypeError) as exc:
            raise BSEImportError("source timestamp must be timezone-aware, not future, and match the IST session") from exc
        sessions.add(session)
        bid = _quantity(raw["quantity_bid"], "quantity_bid")
        offered = _quantity(raw["quantity_offered"], "quantity_offered", positive=True)
        denominator = _label(raw["denominator_scope"], "denominator_scope")
        anchor = _label(raw["anchor_scope"], "anchor_scope")
        source_url = _source(raw["source_url"])
        value = bid / offered
        if raw.get("subscription_multiple", ""):
            try:
                supplied = float(raw["subscription_multiple"])
                if not math.isfinite(supplied) or supplied < 0 or not math.isclose(supplied, value, rel_tol=0.005, abs_tol=0.005):
                    raise ValueError
            except ValueError as exc:
                raise BSEImportError("subscription_multiple must agree with bid/offered quantities") from exc
        issue_identity = (exchange_id, segment)
        if ipo in issue_identities and issue_identities[ipo] != issue_identity:
            raise BSEImportError("inconsistent exchange_id or segment for ipo_id")
        issue_identities[ipo] = issue_identity
        identity = (ipo, category, scope, source.astimezone(timezone.utc).isoformat())
        if identity in identities:
            raise BSEImportError("duplicate issue/category/scope/source timestamp in file")
        identities.add(identity)
        rows.append(dict(ipo_id=ipo, exchange_id=exchange_id, provider_ipo_id=exchange_id,
                         company=_label(raw["company"], "company") if raw.get("company") else "",
                         exchange="BSE", segment=segment, category=category,
                         source_time=source.astimezone(timezone.utc).isoformat(timespec="microseconds"),
                         original_source_timestamp=raw["source_timestamp"], semantic_scope=scope,
                         consolidation_scope=scope, denominator_scope=denominator, anchor_scope=anchor,
                         quantity_bid=bid, quantity_offered=offered, quantity_unit="shares",
                         value=value, unit="x", source_url=source_url,
                         source_fingerprint=file_hash, source_file_sha256=file_hash,
                         acquisition_mode="local_import", parser_version="bse-local-csv-v1",
                         timestamp_provenance="operator_source_timestamp_actual_local_receipt",
                         payload={"quantity_bid": bid, "quantity_offered": offered, "quantity_unit": "shares"},
                         provenance={"operator_transcribed": True, "source_url": source_url,
                                     "source_file_sha256": file_hash}))
    if len(sessions) != 1:
        raise BSEImportError("CSV must contain exactly one IST source session")
    return rows, sessions.pop()


def import_bse(path: Path, *, config_dir: Path, apply: bool = False) -> dict[str, Any]:
    """Validate every CSV row before creating or writing private observation storage."""
    received = datetime.now(timezone.utc)
    content = _read(Path(path))
    file_hash = hashlib.sha256(content).hexdigest()
    rows, session = _rows(content, file_hash, received)
    db = Path(config_dir) / "observation_store.sqlite"
    store._safe_path(db)
    if db.parent.exists() and (not db.parent.is_dir() or db.parent.stat().st_mode & 0o077):
        raise BSEImportError("config directory must be private (0700)")
    if db.exists() and (not db.is_file() or db.stat().st_mode & 0o077):
        raise BSEImportError("observation store must be a private regular file (0600)")
    result = dict(status="dry_run", dry_run=not apply, mutated=False, rows=rows, row_count=len(rows),
                  source_file_sha256=file_hash, session_date_ist=session.isoformat(),
                  received_at_utc=received.isoformat(), acquisition_mode="local_import",
                  network_calls=0, offline_only=True, observation_mode=store.MODE)
    if apply:
        available = datetime.now(timezone.utc)
        collection = store.record_provider_cycle(provider="bse", fetch_id="local_import:" + file_hash,
                observed_at=available, rows=rows, db_path=db, session_date=session, provider_state="LOCAL_IMPORT",
                coverage_details={"acquisition_mode": "local_import", "source_file_sha256": file_hash,
                                  "normalization": "operator_transcribed", "parser_version": "bse-local-csv-v1"})
        result.update(status="duplicate" if collection["deduplicated"] else "imported",
                      mutated=not collection["deduplicated"], collection=collection)
    return result
