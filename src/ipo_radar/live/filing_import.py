"""Offline operator-transcribed prospectus evidence; never feeds live or model stores.

Manifest v1 references a single adjacent PDF by basename. Each issue_terms entry is
{value, unit, page}; page may instead be supplied in page_evidence[term]. PDF bytes
are retained privately with immutable revisions. A checksum establishes local byte
integrity, not independent verification of operator statements against PDF text.
"""
from __future__ import annotations

import hashlib
import ipaddress
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import stat
from contextlib import closing
from datetime import date, datetime, timezone
from typing import Any
from urllib.parse import urlsplit

DB_NAME = "filing_import.sqlite"
FINANCIAL = {"price_band_low", "price_band_high", "issue_price", "issue_size", "fresh_issue", "offer_for_sale", "face_value"}
DATES = {"open_date", "close_date", "listing_date"}
TERMS = FINANCIAL | DATES | {"lot_size"}


class FilingImportError(ValueError):
    """Unsafe or invalid local filing evidence."""


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _safe(path: Path) -> None:
    for item in (path, *path.parents):
        if item.is_symlink():
            raise FilingImportError("symlink paths are refused")
    if path.exists() and hasattr(os, "getuid") and path.stat().st_uid != os.getuid():
        raise FilingImportError("path ownership mismatch")


def _read(path: Path) -> bytes:
    _safe(path)
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
    with os.fdopen(fd, "rb") as handle:
        if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
            raise FilingImportError("expected regular file")
        return handle.read()


def _text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > 512 or any(ord(c) < 32 for c in value):
        raise FilingImportError(f"invalid {label}")
    return value.strip()


def _utc(value: Any) -> str:
    try:
        stamp = datetime.fromisoformat(_text(value, "published_at").replace("Z", "+00:00"))
        if stamp.tzinfo is None or stamp.utcoffset() is None:
            raise ValueError
        return stamp.astimezone(timezone.utc).isoformat(timespec="microseconds")
    except (ValueError, TypeError) as exc:
        raise FilingImportError("published_at must be timezone-aware ISO datetime") from exc


def _source(value: Any) -> str:
    source = _text(value, "source_url")
    try:
        url = urlsplit(source)
        host = url.hostname
        if any(c.isspace() for c in source) or "\\" in source:
            raise ValueError
        if url.scheme not in {"http", "https"} or not host or url.username or url.password or url.query or url.fragment or url.port not in {None, 80, 443}:
            raise ValueError
        try:
            address = ipaddress.ip_address(host)
        except ValueError:
            labels = host.lower().split(".")
            if len(labels) < 2 or labels[-1] in {"localhost", "local", "internal"} or not re.fullmatch(r"[a-z]{2,63}|xn--[a-z0-9-]+", labels[-1]):
                raise ValueError
            if any(not re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", label) for label in labels):
                raise ValueError
        else:
            if not address.is_global:
                raise ValueError
    except ValueError as exc:
        raise FilingImportError("source_url must be a public HTTP(S) URL without credentials or query") from exc
    return source


def _validate(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict) or (type(raw.get("schema_version", 1)) is not int or raw.get("schema_version", 1) != 1):
        raise FilingImportError("expected manifest schema_version 1 object")
    allowed = {"schema_version", "ipo_id", "issuer_name", "filing_type", "source_url", "pdf_path", "sha256", "published_at", "issue_terms", "page_evidence"}
    if raw.keys() - allowed:
        raise FilingImportError("unknown manifest fields")
    ipo_id = _text(raw.get("ipo_id"), "ipo_id")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}", ipo_id):
        raise FilingImportError("invalid ipo_id")
    issuer = _text(raw.get("issuer_name"), "issuer_name")
    if not any(c.isalpha() for c in issuer):
        raise FilingImportError("issuer_name must identify an issuer")
    kind = raw.get("filing_type")
    if kind not in {"DRHP", "RHP", "PROSPECTUS", "ADDENDUM"}:
        raise FilingImportError("invalid filing_type")
    pdf = _text(raw.get("pdf_path"), "pdf_path")
    if pdf in {".", ".."} or "/" in pdf or "\\" in pdf or Path(pdf).suffix.lower() != ".pdf":
        raise FilingImportError("pdf_path must be an adjacent PDF basename")
    sha = raw.get("sha256")
    if not isinstance(sha, str) or not re.fullmatch(r"[a-fA-F0-9]{64}", sha):
        raise FilingImportError("invalid sha256")
    terms, evidence = raw.get("issue_terms"), raw.get("page_evidence", {})
    if not isinstance(terms, dict) or not terms or terms.keys() - TERMS or not isinstance(evidence, dict) or evidence.keys() - terms.keys():
        raise FilingImportError("invalid issue_terms or page_evidence")
    normalized = {}
    for key, item in terms.items():
        if not isinstance(item, dict) or item.keys() - {"value", "unit", "page"}:
            raise FilingImportError(f"{key} requires value, unit and page evidence")
        page = item.get("page", evidence.get(key))
        if type(page) is not int or page <= 0 or (key in evidence and evidence[key] != page):
            raise FilingImportError(f"invalid page evidence for {key}")
        unit, value = item.get("unit"), item.get("value")
        if key in DATES:
            try:
                if unit != "date" or not isinstance(value, str) or date.fromisoformat(value).isoformat() != value:
                    raise ValueError
            except ValueError as exc:
                raise FilingImportError(f"invalid date term {key}") from exc
        else:
            if type(value) not in {int, float} or (isinstance(value, float) and not math.isfinite(value)) or value <= 0:
                raise FilingImportError(f"{key} must be a positive finite number")
            units = {"shares"} if key == "lot_size" else ({"INR"} if key in {"price_band_low", "price_band_high", "issue_price", "face_value"} else {"INR", "INR_crore"})
            if unit not in units or (key == "lot_size" and type(value) is not int):
                raise FilingImportError(f"invalid explicit unit for {key}")
        normalized[key] = {"value": value, "unit": unit, "page": page}
    if {"price_band_low", "price_band_high"} <= normalized.keys() and normalized["price_band_low"]["value"] > normalized["price_band_high"]["value"]:
        raise FilingImportError("price band lower value exceeds upper value")
    for left, right in (("open_date", "close_date"), ("close_date", "listing_date")):
        if left in normalized and right in normalized and normalized[left]["value"] > normalized[right]["value"]:
            raise FilingImportError("issue dates out of order")
    return dict(schema_version=1, ipo_id=ipo_id, issuer_name=issuer, filing_type=kind,
                filing_stage={"DRHP": "draft", "RHP": "red_herring", "PROSPECTUS": "final", "ADDENDUM": "amendment"}[kind],
                source_url=_source(raw.get("source_url")), sha256=sha.lower(),
                published_at=_utc(raw.get("published_at")), issue_terms=normalized)


def _db(config_dir: Path) -> Path:
    path = Path(config_dir) / DB_NAME
    _safe(path)
    if path.exists() and not path.is_file():
        raise FilingImportError("filing store must be a regular file")
    return path


def _history(path: Path, ipo_id: str) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as conn:
        if not conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='filings'").fetchone():
            return []
        return [json.loads(row[0]) for row in conn.execute("SELECT record_json FROM filings WHERE ipo_id=? ORDER BY revision", (ipo_id,))]


def filing_history(*, config_dir: Path, ipo_id: str) -> dict[str, Any]:
    """Read immutable evidence revisions without fetching or initializing storage."""
    ipo_id = _text(ipo_id, "ipo_id")
    records = _history(_db(config_dir).absolute(), ipo_id)
    return dict(ipo_id=ipo_id, records=records, count=len(records), read_only=True, network_calls=0, offline_only=True)


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise FilingImportError("duplicate JSON object key")
        result[key] = value
    return result


def import_filing(path: Path, *, config_dir: Path, apply: bool = False) -> dict[str, Any]:
    """Validate local manifest and PDF; append only when explicitly applied."""
    received = datetime.now(timezone.utc).isoformat(timespec="microseconds")
    path = Path(path)
    try:
        raw = json.loads(_read(path), object_pairs_hook=_unique_object, parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
    except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as exc:
        raise FilingImportError("invalid JSON manifest") from exc
    manifest = _validate(raw)
    pdf = _read(path.parent / raw["pdf_path"])
    if not pdf.startswith(b"%PDF-") or b"%%EOF" not in pdf[-2048:]:
        raise FilingImportError("local file is not a PDF document")
    if hashlib.sha256(pdf).hexdigest() != manifest["sha256"]:
        raise FilingImportError("PDF sha256 mismatch")
    if manifest["published_at"] > received:
        raise FilingImportError("publication cannot be after actual local receipt")
    checksum = hashlib.sha256(_json(manifest).encode()).hexdigest()
    db = _db(config_dir).absolute()
    records = _history(db, manifest["ipo_id"])
    # Only consecutive identical evidence deduplicates: A -> B -> A is a revision.
    def result(previous: list[dict[str, Any]], conn: sqlite3.Connection | None = None) -> dict[str, Any]:
        if previous and previous[-1]["manifest_sha256"] == checksum:
            return dict(status="duplicate", dry_run=not apply, mutated=False, record=previous[-1], network_calls=0, offline_only=True)
        if previous and previous[0]["issuer_name"].casefold() != manifest["issuer_name"].casefold():
            raise FilingImportError("issuer identity conflicts with existing ipo_id")
        available = max(received, datetime.now(timezone.utc).isoformat(timespec="microseconds"))
        record = dict(manifest, revision=len(previous) + 1, manifest_sha256=checksum,
                      received_at=received, available_at=available,
                      transcription="operator_transcribed", pdf_contents_independently_verified=False,
                      acquisition_mode="local_operator_import")
        if conn is not None:
            conn.execute("INSERT INTO filings(ipo_id,revision,record_json,pdf) VALUES(?,?,?,?)", (manifest["ipo_id"], record["revision"], _json(record), pdf))
        return dict(status="imported" if apply else "dry_run", dry_run=not apply, mutated=bool(conn), record=record, network_calls=0, offline_only=True)
    if not apply:
        return result(records)
    db.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if db.parent.stat().st_mode & 0o077:
        raise FilingImportError("config directory must be private (0700)")
    if not db.exists():
        os.close(os.open(db, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
    if db.stat().st_mode & 0o077:
        raise FilingImportError("filing store must be private (0600)")
    with closing(sqlite3.connect(db)) as conn:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute("CREATE TABLE IF NOT EXISTS filings(ipo_id TEXT NOT NULL,revision INTEGER NOT NULL,record_json TEXT NOT NULL,pdf BLOB NOT NULL, PRIMARY KEY(ipo_id,revision))")
        for action in ("UPDATE", "DELETE"):
            conn.execute(f"CREATE TRIGGER IF NOT EXISTS filings_no_{action.lower()} BEFORE {action} ON filings BEGIN SELECT RAISE(ABORT, 'immutable filing ledger'); END")
        previous = [json.loads(row[0]) for row in conn.execute("SELECT record_json FROM filings WHERE ipo_id=? ORDER BY revision", (manifest["ipo_id"],))]
        output = result(previous, conn)
        conn.commit()
        return output
